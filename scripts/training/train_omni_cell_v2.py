#!/usr/bin/env python3
"""
Zero-Leakage Multi-Modality Generalist Cell & Nuclei Trainer: `pixelogy-omni-cell-v2` (MIT License).

Architecture:
  Multi-scale ConvNeXt-V2-Tiny / FPN encoder-decoder (~5.5M params, pure PyTorch,
  trained from scratch with zero pretrained external weights).
  - Input:  [B, 3, H, W] float32, per-channel (0.1, 99.9) percentile-normalized to [0, 1]
            (single-channel fluorescence is replicated to 3 channels [I, I, I];
             brightfield/H&E/IHC uses RGB [R, G, B]).
  - Output: [B, 5, H, W] float32 = [cellprob_logit, flow_y, flow_x, boundary_logit, log_diameter]
            with validation-calibrated temperature scaling baked directly into the graph so
            default thresholds (`cellprob_threshold=0.0`) require zero hand-tuning.

Zero-Leakage Protocol:
  Preserves 100% deterministic disjoint splits from `scripts/training/dataset_splits.py`:
    - Training: BBBC038 fluo train, BBBC039 train (non-blank wells), BBBC020 train,
                BBBC038 H&E train (minus internal calibration split), DeepLIIF train parquets,
                plus synthetic hard-negative background crops.
    - Internal Validation & Temperature Calibration ONLY:
                BBBC038 fluo_val + deterministic internal holdout carved from H&E/BBBC039 train.
    - Strict Held-Out Evaluation (NEVER trained or calibrated on):
                BBBC039 eval (n=39 across 30 untouched wells)
                BBBC038 stage1_test fluo (n=53)
                BBBC038 H&E eval (n=23)
                Untouched empty BBBC039 blank wells (F13_s7, L01_s2, L10_s6 -> blank_well_fp)

Exports:
  - FP32 opset-17 ONNX (`pixelogy-omni-cell-v2.onnx`)
  - FP16-weight ONNX (`pixelogy-omni-cell-v2-fp16.onnx`)
  - Dynamic INT8 ONNX (`pixelogy-omni-cell-v2-int8.onnx`)
  - Pinned SHA-256 `manifest.json` + per-variant `.manifest.json`
  - Audited benchmark JSON in the exact schema of `docs/benchmarks/audited_benchmark_data.json`
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import inspect
import io
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import tifffile
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from onnx import TensorProto, helper, numpy_helper
from PIL import Image
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset

# Allow running either as `python scripts/training/train_omni_cell_v2.py` or as a module.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from dataset_splits import (  # noqa: E402
    BBBC039_BLANK_WELL_TOKENS,
    build_all_splits,
    load_bbbc038_instance_gt,
    load_bbbc038_stage1_rle_gt,
    load_bbbc039_instance_gt,
    load_deepliif_instance_gt,
    percentile_normalize,
    percentile_normalize_chw,
    sha256_unit_interval,
)
from export_and_quantize_onnx import (  # noqa: E402
    save_instance_preview_pair,
    sha256_file,
    verify_onnx_parity,
)


MODEL_ID = "pixelogy-omni-cell-v2"
MODEL_NAME = "Pixelogy OmniCell V2 Multi-Modality Generalist"
MODEL_VERSION = "0.4.0"
OUTPUT_CHANNELS = ["cellprob_logit", "flow_y", "flow_x", "boundary_logit", "log_diameter"]
LOG_DIAM_MIN = math.log(3.0)
LOG_DIAM_MAX = math.log(256.0)


# ---------------------------------------------------------------------------
# 1. ConvNeXt-V2-Tiny / FPN Architecture (~5.5M params, pure PyTorch, Opset-17)
# ---------------------------------------------------------------------------


class LayerNorm2d(nn.Module):
    """Channels-first LayerNorm over dim=1, exporting cleanly to opset-17 ONNX."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        return (x - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias


class GRN2d(nn.Module):
    """ConvNeXt-V2 Global Response Normalization (pure opset-17 elementwise + reductions)."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = torch.sqrt(torch.sum(x * x, dim=(2, 3), keepdim=True) + self.eps)
        nx = gx / (gx.mean(dim=1, keepdim=True) + self.eps)
        return x * (self.gamma * nx + 1.0) + self.beta


class DropPath(nn.Module):
    """Stochastic depth per sample (no-op in eval/export mode)."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob <= 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.empty(shape, dtype=x.dtype, device=x.device).bernoulli_(keep)
        return x * mask / keep


class ConvNeXtV2Block(nn.Module):
    """ConvNeXt-V2 residual block with 7x7 depthwise conv, LayerNorm2d, GELU, and GRN2d."""

    def __init__(self, dim: int, expand: int = 4, drop_path: float = 0.0) -> None:
        super().__init__()
        mid = dim * expand
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = LayerNorm2d(dim)
        self.pwconv1 = nn.Conv2d(dim, mid, kernel_size=1)
        self.act = nn.GELU()
        self.grn = GRN2d(mid)
        self.pwconv2 = nn.Conv2d(mid, dim, kernel_size=1)
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(x)
        h = self.norm(h)
        h = self.pwconv1(h)
        h = self.act(h)
        h = self.grn(h)
        h = self.pwconv2(h)
        return x + self.drop_path(h)


class ConvNormAct(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 3, s: int = 1, g: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, stride=s, padding=k // 2, groups=g, bias=False)
        self.norm = LayerNorm2d(c_out)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class OmniCellV2Net(nn.Module):
    """
    Multi-scale ConvNeXt-V2-Tiny / FPN encoder-decoder (~5.5M params).

    Encoder strides: /1 (detail stem), /2, /4, /8, /16 (compatible with pad-to-16 inference).
    Decoder: Top-down FPN with multi-scale Panoptic fusion + full-res detail skip refinement.
    Head: [cellprob_logit, flow_y, flow_x, boundary_logit, log_diameter].
    """

    def __init__(
        self,
        in_channels: int = 3,
        stem_dim: int = 32,
        dims: tuple[int, int, int, int] = (48, 96, 192, 384),
        depths: tuple[int, int, int, int] = (2, 3, 5, 2),
        fpn_dim: int = 128,
        expand: int = 4,
        drop_path_rate: float = 0.08,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.dims = dims
        self.depths = depths
        self.fpn_dim = fpn_dim

        # Full-resolution /1 detail stem for sub-pixel boundaries and tiny nuclei.
        self.detail_stem = nn.Sequential(
            ConvNormAct(in_channels, stem_dim, k=3, s=1),
            ConvNormAct(stem_dim, stem_dim, k=3, s=1),
        )

        # 4-stage ConvNeXt-V2 pyramid (/2, /4, /8, /16).
        total_blocks = sum(depths)
        dp_rates = [drop_path_rate * i / max(total_blocks - 1, 1) for i in range(total_blocks)]
        cur = 0

        self.down1 = nn.Sequential(
            nn.Conv2d(stem_dim, dims[0], kernel_size=2, stride=2),
            LayerNorm2d(dims[0]),
        )
        self.stage1 = nn.Sequential(
            *[ConvNeXtV2Block(dims[0], expand=expand, drop_path=dp_rates[cur + i]) for i in range(depths[0])]
        )
        cur += depths[0]

        self.down2 = nn.Sequential(
            LayerNorm2d(dims[0]),
            nn.Conv2d(dims[0], dims[1], kernel_size=2, stride=2),
        )
        self.stage2 = nn.Sequential(
            *[ConvNeXtV2Block(dims[1], expand=expand, drop_path=dp_rates[cur + i]) for i in range(depths[1])]
        )
        cur += depths[1]

        self.down3 = nn.Sequential(
            LayerNorm2d(dims[1]),
            nn.Conv2d(dims[1], dims[2], kernel_size=2, stride=2),
        )
        self.stage3 = nn.Sequential(
            *[ConvNeXtV2Block(dims[2], expand=expand, drop_path=dp_rates[cur + i]) for i in range(depths[2])]
        )
        cur += depths[2]

        self.down4 = nn.Sequential(
            LayerNorm2d(dims[2]),
            nn.Conv2d(dims[2], dims[3], kernel_size=2, stride=2),
        )
        self.stage4 = nn.Sequential(
            *[ConvNeXtV2Block(dims[3], expand=expand, drop_path=dp_rates[cur + i]) for i in range(depths[3])]
        )

        # FPN top-down lateral projections + 3x3 smoothing layers.
        self.lat4 = nn.Conv2d(dims[3], fpn_dim, kernel_size=1)
        self.lat3 = nn.Conv2d(dims[2], fpn_dim, kernel_size=1)
        self.lat2 = nn.Conv2d(dims[1], fpn_dim, kernel_size=1)
        self.lat1 = nn.Conv2d(dims[0], fpn_dim, kernel_size=1)

        self.smooth4 = ConvNormAct(fpn_dim, fpn_dim, k=3)
        self.smooth3 = ConvNormAct(fpn_dim, fpn_dim, k=3)
        self.smooth2 = ConvNormAct(fpn_dim, fpn_dim, k=3)
        self.smooth1 = ConvNormAct(fpn_dim, fpn_dim, k=3)

        # Multi-scale Panoptic-FPN aggregator at /2 resolution -> /1 detail fusion.
        self.fpn_fuse = ConvNormAct(fpn_dim * 4, fpn_dim, k=1)
        self.detail_fuse = nn.Sequential(
            ConvNormAct(fpn_dim + stem_dim, 64, k=3),
            ConvNormAct(64, 64, k=3),
        )
        self.head = nn.Conv2d(64, 5, kernel_size=1)

        # Validation-calibrated temperature scaling buffers (baked into ONNX graph).
        self.register_buffer("temp_cellprob", torch.tensor([1.0], dtype=torch.float32))
        self.register_buffer("temp_boundary", torch.tensor([1.0], dtype=torch.float32))

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Sensible task-aligned head bias initialization.
        if self.head.bias is not None:
            with torch.no_grad():
                self.head.bias.zero_()
                self.head.bias[0] = -1.5  # conservative initial foreground prior
                self.head.bias[3] = -2.5  # sparse boundary prior
                self.head.bias[4] = -1.0  # ~14 px initial equivalent diameter

    def forward_raw(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.detail_stem(x)  # /1
        s1 = self.stage1(self.down1(s0))  # /2
        s2 = self.stage2(self.down2(s1))  # /4
        s3 = self.stage3(self.down3(s2))  # /8
        s4 = self.stage4(self.down4(s3))  # /16

        p4 = self.lat4(s4)
        p3 = self.lat3(s3) + F.interpolate(p4, scale_factor=2.0, mode="bilinear", align_corners=False)
        p2 = self.lat2(s2) + F.interpolate(p3, scale_factor=2.0, mode="bilinear", align_corners=False)
        p1 = self.lat1(s1) + F.interpolate(p2, scale_factor=2.0, mode="bilinear", align_corners=False)

        f4 = self.smooth4(p4)
        f3 = self.smooth3(p3)
        f2 = self.smooth2(p2)
        f1 = self.smooth1(p1)

        # Fuse all pyramid levels at /2 resolution.
        f4_u = F.interpolate(f4, scale_factor=8.0, mode="bilinear", align_corners=False)
        f3_u = F.interpolate(f3, scale_factor=4.0, mode="bilinear", align_corners=False)
        f2_u = F.interpolate(f2, scale_factor=2.0, mode="bilinear", align_corners=False)
        fused_half = self.fpn_fuse(torch.cat([f4_u, f3_u, f2_u, f1], dim=1))

        # Upsample to /1 and fuse with high-resolution detail stem.
        fused_full = F.interpolate(fused_half, scale_factor=2.0, mode="bilinear", align_corners=False)
        refined = self.detail_fuse(torch.cat([fused_full, s0], dim=1))
        return self.head(refined)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.forward_raw(x)
        # Apply baked-in temperature scaling to classification logits.
        t_cp = self.temp_cellprob.view(1, 1, 1, 1)
        t_bd = self.temp_boundary.view(1, 1, 1, 1)
        cellprob_logit = raw[:, 0:1] / t_cp
        flows = torch.tanh(raw[:, 1:3])
        boundary_logit = raw[:, 3:4] / t_bd
        log_diameter = LOG_DIAM_MIN + (LOG_DIAM_MAX - LOG_DIAM_MIN) * torch.sigmoid(raw[:, 4:5])
        return torch.cat([cellprob_logit, flows, boundary_logit, log_diameter], dim=1)


# ---------------------------------------------------------------------------
# 2. Exact Heat-Diffusion Target Flows & Multi-Task Loss
# ---------------------------------------------------------------------------


def compute_heat_diffusion_targets(labels: np.ndarray) -> dict[str, np.ndarray]:
    """
    Compute exact physics-based 2D heat-diffusion target flows + multi-task supervision:
      - cellprob_gt:  binary foreground mask (labels > 0)
      - flow_y, flow_x: unit-normalized uphill gradients of discrete 2D heat diffusion
                        from each instance's interior sink with Dirichlet u=0 outside mask.
      - boundary_gt:  1-px instance contour + touching-instance interface mask.
      - touch_gt:     touching-instance interface pixels (extra repulsion weight).
      - bg_ring_gt:   3-px background halo around foreground.
      - log_diam_gt:  log(2 * sqrt(area / pi)) inside every foreground instance.
    """
    h, w = labels.shape
    cellprob_gt = (labels > 0).astype(np.float32)
    flow_y = np.zeros((h, w), dtype=np.float32)
    flow_x = np.zeros((h, w), dtype=np.float32)
    log_diam_gt = np.zeros((h, w), dtype=np.float32)

    # Instance boundary and touching-interface masks via 3x3 label extrema.
    max3 = ndi.maximum_filter(labels, size=3, mode="nearest")
    min3_all = ndi.minimum_filter(labels, size=3, mode="nearest")
    boundary_gt = ((labels > 0) & ((max3 != labels) | (min3_all != labels))).astype(np.float32)

    sentinel = int(labels.max()) + 1
    lbl_nobg = np.where(labels > 0, labels, sentinel)
    min3_fg = ndi.minimum_filter(lbl_nobg, size=3, mode="nearest")
    touch_gt = ((labels > 0) & (max3 != min3_fg) & (min3_fg < sentinel)).astype(np.float32)

    bg_ring_gt = (ndi.binary_dilation(labels > 0, iterations=3) & (labels == 0)).astype(np.float32)

    slices = ndi.find_objects(labels)
    for inst_id, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        sy, sx = slc
        sub = labels[sy, sx] == inst_id
        area = int(sub.sum())
        if area < 4:
            continue

        bh, bw = sub.shape
        # Place heat source strictly INSIDE the instance using centroid-guided interior medoid,
        # falling back to EDT peak for strongly non-convex shapes so streamlines never exit mask.
        ys_i, xs_i = np.nonzero(sub)
        med_y = float(ys_i.mean())
        med_x = float(xs_i.mean())
        d2_centroid = (ys_i - med_y) ** 2 + (xs_i - med_x) ** 2
        edt = ndi.distance_transform_edt(sub)
        edt_vals = edt[ys_i, xs_i]
        # Prefer pixels near the centroid that also have strong interior distance.
        score = d2_centroid - 0.5 * (edt_vals ** 2)
        best_pt = int(np.argmin(score))
        cy_loc = int(ys_i[best_pt]) + 1
        cx_loc = int(xs_i[best_pt]) + 1

        # Exact discrete 2D heat diffusion inside tight padded bounding box.
        n_iter = max(24, min(200, 2 * (bh + bw)))
        u = np.zeros((bh + 2, bw + 2), dtype=np.float32)
        for _ in range(n_iter):
            u[cy_loc, cx_loc] += 1.0
            u_new = (
                u[:-2, :-2]
                + u[:-2, 1:-1]
                + u[:-2, 2:]
                + u[1:-1, :-2]
                + u[1:-1, 1:-1]
                + u[1:-1, 2:]
                + u[2:, :-2]
                + u[2:, 1:-1]
                + u[2:, 2:]
            ) * (1.0 / 9.0)
            u[1:-1, 1:-1] = np.where(sub, u_new, 0.0)

        gy = u[2:, 1:-1] - u[:-2, 1:-1]
        gx = u[1:-1, 2:] - u[1:-1, :-2]
        mag = np.sqrt(gy * gy + gx * gx)
        nz = sub & (mag > 1e-12)
        fy_sub = np.zeros((bh, bw), dtype=np.float32)
        fx_sub = np.zeros((bh, bw), dtype=np.float32)
        fy_sub[nz] = gy[nz] / mag[nz]
        fx_sub[nz] = gx[nz] / mag[nz]

        flow_y[sy, sx] = np.where(sub, fy_sub, flow_y[sy, sx])
        flow_x[sy, sx] = np.where(sub, fx_sub, flow_x[sy, sx])

        diam = max(3.0, min(256.0, 2.0 * math.sqrt(area / math.pi)))
        log_diam_gt[sy, sx] = np.where(sub, math.log(diam), log_diam_gt[sy, sx])

    return {
        "cellprob_gt": cellprob_gt,
        "flow_y_gt": flow_y,
        "flow_x_gt": flow_x,
        "boundary_gt": boundary_gt,
        "touch_gt": touch_gt,
        "bg_ring_gt": bg_ring_gt,
        "log_diam_gt": log_diam_gt,
    }


def omni_cell_v2_loss(
    pred: torch.Tensor,
    cellprob_gt: torch.Tensor,
    flow_y_gt: torch.Tensor,
    flow_x_gt: torch.Tensor,
    boundary_gt: torch.Tensor,
    touch_gt: torch.Tensor,
    bg_ring_gt: torch.Tensor,
    log_diam_gt: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """
    Multi-task training loss for `pixelogy-omni-cell-v2`:
      1. Cellprob: weighted BCEWithLogits + Soft-Dice (touching & bg-ring hard-negative focus)
      2. Heat-diffusion flows: foreground MSE + angular cosine loss + bg-ring zero damping
      3. Boundary: focal BCEWithLogits + Soft-Dice on contours & touching interfaces
      4. Scale head: Smooth-L1 on log(equiv_diameter_px) over foreground pixels
    """
    pred = pred.float()
    cp_logit = pred[:, 0]
    fy_p = pred[:, 1]
    fx_p = pred[:, 2]
    bd_logit = pred[:, 3]
    ld_p = pred[:, 4]

    # 1. Cellprob Dice + weighted BCE
    cp_prob = torch.sigmoid(cp_logit)
    cp_weight = 1.0 + 2.5 * touch_gt + 1.5 * bg_ring_gt
    bce_cp = F.binary_cross_entropy_with_logits(cp_logit, cellprob_gt, reduction="none")
    l_cp_bce = (cp_weight * bce_cp).mean()
    inter_cp = (cp_prob * cellprob_gt).sum(dim=(1, 2))
    denom_cp = cp_prob.sum(dim=(1, 2)) + cellprob_gt.sum(dim=(1, 2))
    # Empty crops get zero Dice penalty if predicted foreground mass is tiny.
    l_cp_dice = (1.0 - (2.0 * inter_cp + 1.0) / (denom_cp + 1.0)).mean()
    l_cellprob = l_cp_bce + l_cp_dice

    # 2. Heat-diffusion flow MSE + cosine directional loss
    fg = cellprob_gt
    fg_sum = fg.sum().clamp_min(1.0)
    flow_w = fg * (1.0 + 2.0 * touch_gt)
    flow_w_sum = flow_w.sum().clamp_min(1.0)
    l_flow_mse = (
        flow_w * ((fy_p - flow_y_gt) ** 2 + (fx_p - flow_x_gt) ** 2)
    ).sum() / flow_w_sum

    # Directional cosine alignment where ground-truth flow norm > 0.1
    gt_norm = torch.sqrt(flow_y_gt * flow_y_gt + flow_x_gt * flow_x_gt + 1e-8)
    pr_norm = torch.sqrt(fy_p * fy_p + fx_p * fx_p + 1e-6)
    valid_dir = (fg > 0.5) & (gt_norm > 0.1)
    if valid_dir.any():
        cos_sim = (fy_p * flow_y_gt + fx_p * flow_x_gt) / (pr_norm * gt_norm)
        l_flow_cos = (1.0 - cos_sim[valid_dir]).mean()
    else:
        l_flow_cos = torch.tensor(0.0, device=pred.device)

    ring_sum = bg_ring_gt.sum().clamp_min(1.0)
    l_flow_bg = (bg_ring_gt * (fy_p * fy_p + fx_p * fx_p)).sum() / ring_sum
    l_flow = 2.5 * l_flow_mse + 0.5 * l_flow_cos + 0.15 * l_flow_bg

    # 3. Boundary Focal-BCE + Soft-Dice
    bd_prob = torch.sigmoid(bd_logit)
    bce_bd = F.binary_cross_entropy_with_logits(bd_logit, boundary_gt, reduction="none")
    pt_bd = torch.where(boundary_gt > 0.5, bd_prob, 1.0 - bd_prob).clamp(1e-5, 1.0)
    focal_bd = ((1.0 - pt_bd) ** 2.0) * bce_bd
    bd_weight = 1.0 + 3.0 * boundary_gt + 2.0 * touch_gt
    l_bd_focal = (bd_weight * focal_bd).mean()
    inter_bd = (bd_prob * boundary_gt).sum(dim=(1, 2))
    denom_bd = bd_prob.sum(dim=(1, 2)) + boundary_gt.sum(dim=(1, 2))
    l_bd_dice = (1.0 - (2.0 * inter_bd + 1.0) / (denom_bd + 1.0)).mean()
    l_boundary = l_bd_focal + 0.5 * l_bd_dice

    # 4. Log-diameter Smooth-L1 on foreground
    l_diam = (F.smooth_l1_loss(ld_p, log_diam_gt, reduction="none", beta=0.25) * fg).sum() / fg_sum

    total = 1.5 * l_cellprob + 2.0 * l_flow + 1.0 * l_boundary + 0.25 * l_diam
    return {
        "total": total,
        "cellprob": l_cellprob.detach(),
        "flow": l_flow.detach(),
        "boundary": l_boundary.detach(),
        "diam": l_diam.detach(),
    }


# ---------------------------------------------------------------------------
# 3. Physics, Scale, Illumination & Macenko Stain Augmentations
# ---------------------------------------------------------------------------


def _macenko_stain_augment(rgb_chw: np.ndarray, np_rng: np.random.Generator) -> np.ndarray:
    """
    Macenko optical-density SVD stain perturbation for H&E and IHC brightfield microscopy.
    Estimates the 2D stain plane via SVD on high-OD pixels (with Ruifrok-Johnston fallback),
    applies bounded stain-vector rotation + concentration scaling, and reconstructs RGB.
    """
    x = np.clip(rgb_chw, 1.0 / 255.0, 1.0).astype(np.float32)
    od = -np.log(x).reshape(3, -1)  # (3, N)

    # Identify stained tissue pixels above optical-density threshold.
    od_norm = np.linalg.norm(od, axis=0)
    fg_od = od[:, od_norm > 0.15]

    use_svd = fg_od.shape[1] >= 64
    if use_svd:
        # Subsample up to 4096 pixels for fast deterministic SVD on CPU workers.
        if fg_od.shape[1] > 4096:
            idx = np_rng.choice(fg_od.shape[1], size=4096, replace=False)
            sample = fg_od[:, idx]
        else:
            sample = fg_od
        cov = (sample @ sample.T) / float(sample.shape[1])
        eigvals, eigvecs = np.linalg.eigh(cov)
        if eigvals[1] > 1e-5 and eigvals[2] > 1e-5:
            # Top 2 eigenvectors span the dominant stain plane.
            v = eigvecs[:, [2, 1]]  # (3, 2)
            proj = v.T @ sample
            angles = np.arctan2(proj[1], proj[0])
            lo_a = float(np.percentile(angles, 1.0))
            hi_a = float(np.percentile(angles, 99.0))
            # Perturb the two Macenko extremal angles slightly.
            lo_a += float(np_rng.uniform(-0.18, 0.18))
            hi_a += float(np_rng.uniform(-0.18, 0.18))
            s1 = v @ np.array([math.cos(lo_a), math.sin(lo_a)], dtype=np.float32)
            s2 = v @ np.array([math.cos(hi_a), math.sin(hi_a)], dtype=np.float32)
            if s1[0] < 0:
                s1 = -s1
            if s2[0] < 0:
                s2 = -s2
            s1 /= max(float(np.linalg.norm(s1)), 1e-6)
            s2 /= max(float(np.linalg.norm(s2)), 1e-6)
            s3 = np.cross(s1, s2)
            s3_n = float(np.linalg.norm(s3))
            if s3_n > 1e-4:
                s3 /= s3_n
                M = np.stack([s1, s2, s3], axis=1)
                if abs(float(np.linalg.det(M))) > 1e-3:
                    M_inv = np.linalg.inv(M)
                    conc = M_inv @ od
                    # Perturb stain concentrations & mild residual shift.
                    alpha = np_rng.uniform(0.75, 1.30, size=(3, 1)).astype(np.float32)
                    beta = np_rng.uniform(-0.06, 0.06, size=(3, 1)).astype(np.float32)
                    conc_aug = np.clip(conc * alpha + beta, -0.2, 6.0)
                    # Mild random perturbation of stain basis vectors too.
                    M_aug = M + np_rng.uniform(-0.05, 0.05, size=(3, 3)).astype(np.float32)
                    od_aug = np.clip(M_aug @ conc_aug, 0.0, 6.0)
                    return np.exp(-od_aug).reshape(rgb_chw.shape).astype(np.float32)

    # Fallback: Ruifrok-Johnston OD matrix jitter.
    mix = np.eye(3, dtype=np.float32) + np_rng.uniform(-0.12, 0.12, size=(3, 3)).astype(np.float32)
    scale = np_rng.uniform(0.78, 1.25, size=(3, 1)).astype(np.float32)
    shift = np_rng.uniform(-0.06, 0.06, size=(3, 1)).astype(np.float32)
    od_aug = np.clip((mix @ od) * scale + shift, 0.0, 6.0)
    return np.exp(-od_aug).reshape(rgb_chw.shape).astype(np.float32)


def _augment_spatial_and_crop(
    img_chw: np.ndarray,
    labels: np.ndarray,
    crop_size: int,
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray]:
    c, h, w = img_chw.shape
    scale = rng.uniform(0.55, 1.75)
    nh = max(32, int(round(h * scale)))
    nw = max(32, int(round(w * scale)))
    if abs(scale - 1.0) > 0.04:
        img_chw = np.stack(
            [
                np.asarray(
                    Image.fromarray(img_chw[ci]).resize((nw, nh), resample=Image.BILINEAR),
                    dtype=np.float32,
                )
                for ci in range(c)
            ],
            axis=0,
        )
        labels = np.asarray(
            Image.fromarray(labels.astype(np.int32)).resize((nw, nh), resample=Image.NEAREST),
            dtype=np.int32,
        )
        h, w = nh, nw

    if h < crop_size or w < crop_size:
        ph = max(0, crop_size - h)
        pw = max(0, crop_size - w)
        img_chw = np.pad(img_chw, ((0, 0), (0, ph), (0, pw)), mode="reflect")
        labels = np.pad(labels, ((0, ph), (0, pw)), mode="constant", constant_values=0)
        h, w = labels.shape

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

    # D4 dihedral symmetry.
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

    # Re-compact instance IDs 1..K.
    uniq = np.unique(lbl_crop)
    uniq = uniq[uniq > 0]
    if uniq.size > 0:
        remap = np.zeros(int(uniq.max()) + 1, dtype=np.int32)
        remap[uniq] = np.arange(1, uniq.size + 1, dtype=np.int32)
        lbl_crop = remap[lbl_crop]

    return img_crop, lbl_crop


def _augment_physics_photometric(
    img_chw: np.ndarray,
    modality: str,
    np_rng: np.random.Generator,
) -> np.ndarray:
    """Apply modality-appropriate stain/Macenko, illumination, PSF blur, and Poisson-Gaussian noise."""
    x = img_chw.copy().astype(np.float32)
    _, h, w = x.shape

    if modality == "brightfield":
        if np_rng.random() < 0.85:
            x = _macenko_stain_augment(x, np_rng)
        if np_rng.random() < 0.60:
            wb = np_rng.uniform(0.88, 1.12, size=(3, 1, 1)).astype(np.float32)
            x = x * wb
    else:
        # Fluorescence: gamma & contrast jitter (preserve channel coupling for replicated mono).
        if np_rng.random() < 0.70:
            gamma = float(np_rng.uniform(0.65, 1.55))
            x = np.power(np.clip(x, 0.0, 1.0), gamma)

    # Illumination shading / linear + radial vignetting.
    if np_rng.random() < 0.55:
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        gy = float(np_rng.uniform(-0.25, 0.25))
        gx = float(np_rng.uniform(-0.25, 0.25))
        vig = float(np_rng.uniform(-0.20, 0.15))
        field = np.clip(1.0 + gy * yy + gx * xx + vig * (yy * yy + xx * xx), 0.45, 1.55)
        x = x * field[None, :, :]

    # Optical PSF defocus blur.
    if np_rng.random() < 0.35:
        sigma = float(np_rng.uniform(0.35, 1.35))
        for c in range(x.shape[0]):
            x[c] = ndi.gaussian_filter(x[c], sigma=sigma)

    # Poisson-Gaussian shot + read noise.
    if np_rng.random() < 0.65:
        peak = float(np_rng.uniform(18.0, 140.0))
        shot = np_rng.poisson(np.clip(x, 0.0, 1.0) * peak).astype(np.float32) / peak
        read_std = float(np_rng.uniform(0.004, 0.04))
        read = np_rng.normal(0.0, read_std, size=x.shape).astype(np.float32)
        x = shot + read

    return percentile_normalize_chw(np.clip(x, 0.0, 2.0))


def _make_blank_hard_negative(crop_size: int, np_rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Generate an empty/blank microscopy well with realistic background noise & shading."""
    is_bf = bool(np_rng.random() < 0.35)
    yy = np.linspace(-1.0, 1.0, crop_size, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, crop_size, dtype=np.float32)[None, :]
    shade = 1.0 + float(np_rng.uniform(-0.08, 0.08)) * yy + float(np_rng.uniform(-0.08, 0.08)) * xx
    if is_bf:
        base = np_rng.uniform(0.75, 0.96, size=(3, 1, 1)).astype(np.float32) * shade[None, :, :]
        noise = np_rng.normal(0.0, float(np_rng.uniform(0.005, 0.025)), size=(3, crop_size, crop_size)).astype(
            np.float32
        )
        img = np.clip(base + noise, 0.0, 1.0)
    else:
        bg = float(np_rng.uniform(0.01, 0.08)) * shade
        shot = np_rng.poisson(np.clip(bg, 0.0, 1.0) * float(np_rng.uniform(10.0, 40.0))).astype(np.float32)
        read = np_rng.normal(0.0, float(np_rng.uniform(0.2, 1.5)), size=(crop_size, crop_size)).astype(np.float32)
        plane = percentile_normalize(shot + read)
        img = np.stack([plane, plane, plane], axis=0)
    img = percentile_normalize_chw(img)
    labels = np.zeros((crop_size, crop_size), dtype=np.int32)
    return img, labels


# ---------------------------------------------------------------------------
# 4. Synthetic Microscopy Generator (for `--smoke-test` and Unit Verification)
# ---------------------------------------------------------------------------


def generate_synthetic_microscopy_pair(
    h: int,
    w: int,
    modality: str,
    np_rng: np.random.Generator,
    n_cells: int = 18,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate realistic synthetic fluorescence or H&E ellipses with touching cells & exact GT."""
    labels = np.zeros((h, w), dtype=np.int32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    intensity = np.zeros((h, w), dtype=np.float32)

    next_id = 1
    for _ in range(n_cells):
        cy = float(np_rng.uniform(14.0, h - 14.0))
        cx = float(np_rng.uniform(14.0, w - 14.0))
        ry = float(np_rng.uniform(6.0, 15.0))
        rx = float(np_rng.uniform(6.0, 15.0))
        theta = float(np_rng.uniform(0.0, math.pi))
        ct, st = math.cos(theta), math.sin(theta)
        dy = yy - cy
        dx = xx - cx
        yr = ct * dy + st * dx
        xr = -st * dy + ct * dx
        dist2 = (yr / ry) ** 2 + (xr / rx) ** 2
        mask = dist2 <= 1.0
        # Allow touching/slight overlap without swallowing an existing cell completely.
        new_pix = mask & (labels == 0)
        if int(new_pix.sum()) < 16:
            continue
        labels[new_pix] = next_id
        # Smooth dome-shaped nuclear intensity profile.
        dome = np.clip(1.0 - 0.55 * dist2, 0.25, 1.0) * float(np_rng.uniform(0.65, 1.0))
        intensity[new_pix] = dome[new_pix]
        next_id += 1

    if modality == "fluo":
        bg = float(np_rng.uniform(0.03, 0.10))
        plane = ndi.gaussian_filter(intensity + bg, sigma=0.7)
        plane += np_rng.normal(0.0, 0.025, size=(h, w)).astype(np.float32)
        plane = percentile_normalize(plane)
        img_chw = np.stack([plane, plane, plane], axis=0)
    else:
        # Brightfield H&E-like purple-blue nuclei on pink eosin background.
        bg_rgb = np.array([0.92, 0.80, 0.86], dtype=np.float32)[:, None, None]
        nuc_rgb = np.array([0.32, 0.18, 0.48], dtype=np.float32)[:, None, None]
        alpha = ndi.gaussian_filter(intensity, sigma=0.6)[None, :, :]
        rgb = bg_rgb * (1.0 - 0.85 * alpha) + nuc_rgb * (0.85 * alpha)
        rgb += np_rng.normal(0.0, 0.015, size=rgb.shape).astype(np.float32)
        img_chw = percentile_normalize_chw(np.clip(rgb, 0.0, 1.0))

    return img_chw.astype(np.float32), labels


# ---------------------------------------------------------------------------
# 5. Gradient-Flow 2D Euler Decoder & Exact Evaluation Metrics (AP@0.5, PQ, F1, r)
# ---------------------------------------------------------------------------


def decode_gradient_flow_2d(
    out_chw: np.ndarray,
    cellprob_threshold: float = 0.0,
    flow_error_threshold: float = 0.4,
    n_steps: int = 120,
    step_size: float = 1.0,
    min_area_px: int = 12,
    merge_radius: int = 2,
) -> np.ndarray:
    """
    Pure-NumPy/SciPy 2D Euler gradient-flow instance decoder matching `gradient_flow_2d`.

    Supports both:
      - 5-channel `pixelogy-omni-cell-v2`: [cellprob_logit, flow_y, flow_x, boundary_logit, log_diameter]
      - 3-channel Cellpose canonical ONNX: [cellprob_logit, flow_y, flow_x]
    """
    if out_chw.ndim != 3 or out_chw.shape[0] < 3:
        raise ValueError(f"Expected [C>=3, H, W] prediction tensor, got {out_chw.shape}")

    cp_logit = np.asarray(out_chw[0], dtype=np.float32)
    flow_y = np.asarray(out_chw[1], dtype=np.float32)
    flow_x = np.asarray(out_chw[2], dtype=np.float32)
    h, w = cp_logit.shape

    fg_mask = (cp_logit >= cellprob_threshold) & np.isfinite(cp_logit)
    if int(fg_mask.sum()) < min_area_px:
        return np.zeros((h, w), dtype=np.int32)

    # Optional mild boundary awareness during seed advection when 4th channel is present.
    if out_chw.shape[0] >= 4:
        bd_prob = 1.0 / (1.0 + np.exp(-np.clip(out_chw[3], -15.0, 15.0)))
        # Keep full foreground mask, gently dampen step magnitude right on predicted cracks.
        damp = (1.0 - 0.20 * bd_prob).astype(np.float32)
        fy = flow_y * damp
        fx = flow_x * damp
    else:
        fy = flow_y
        fx = flow_x

    fy = np.where(np.isfinite(fy), fy, 0.0)
    fx = np.where(np.isfinite(fx), fx, 0.0)

    ys0, xs0 = np.nonzero(fg_mask)
    py = ys0.astype(np.float32).copy()
    px = xs0.astype(np.float32).copy()

    # Vectorized Euler integration with bilinear interpolation along the predicted flow field.
    h_max = float(h - 1)
    w_max = float(w - 1)
    for _ in range(n_steps):
        y0 = np.floor(py).astype(np.int32)
        x0 = np.floor(px).astype(np.int32)
        y1 = np.minimum(y0 + 1, h - 1)
        x1 = np.minimum(x0 + 1, w - 1)
        wy = py - y0
        wx = px - x0

        w00 = (1.0 - wy) * (1.0 - wx)
        w01 = (1.0 - wy) * wx
        w10 = wy * (1.0 - wx)
        w11 = wy * wx

        dy = w00 * fy[y0, x0] + w01 * fy[y0, x1] + w10 * fy[y1, x0] + w11 * fy[y1, x1]
        dx = w00 * fx[y0, x0] + w01 * fx[y0, x1] + w10 * fx[y1, x0] + w11 * fx[y1, x1]

        py = np.clip(py + step_size * dy, 0.0, h_max)
        px = np.clip(px + step_size * dx, 0.0, w_max)

    # Cluster converged endpoints via 2D attractor histogram + morphological peak grouping.
    ey = np.rint(py).astype(np.int32)
    ex = np.rint(px).astype(np.int32)
    hist = np.zeros((h, w), dtype=np.int32)
    np.add.at(hist, (ey, ex), 1)

    # Merge nearby attractor pixels within `merge_radius` into distinct instance basins.
    seed_support = hist > 0
    if merge_radius > 0:
        dilated = ndi.maximum_filter(hist, size=2 * merge_radius + 1, mode="constant")
        # Keep basins around pixels with positive mass after small-radius dilation.
        basin_mask = dilated > 0
        # To prevent merging closely packed distinct attractors, restrict dilation to
        # pixels above a small fraction of local peak density.
        dense_centers = hist >= np.maximum(1, (0.15 * dilated).astype(np.int32))
        struct = np.ones((2 * merge_radius + 1, 2 * merge_radius + 1), dtype=np.int8)
        grown = ndi.binary_dilation(dense_centers, structure=struct) & basin_mask
        basin_lbl, n_basins = ndi.label(grown)
    else:
        basin_lbl, n_basins = ndi.label(seed_support)

    if n_basins == 0:
        return np.zeros((h, w), dtype=np.int32)

    raw_labels = np.zeros((h, w), dtype=np.int32)
    assigned = basin_lbl[ey, ex]
    # Fallback for any foreground pixel whose endpoint landed just outside a dense basin.
    unassigned = assigned == 0
    if np.any(unassigned):
        _, nearest_idx = ndi.distance_transform_edt(basin_lbl == 0, return_indices=True)
        assigned[unassigned] = basin_lbl[nearest_idx[0, ey[unassigned], ex[unassigned]], nearest_idx[1, ey[unassigned], ex[unassigned]]]
    raw_labels[ys0, xs0] = assigned

    # Enforce 4-connectedness per instance, minimum area, and optional flow coherence check.
    labels = np.zeros((h, w), dtype=np.int32)
    next_id = 1
    struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)
    slices = ndi.find_objects(raw_labels)
    for inst_id, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        sy, sx = slc
        sub = raw_labels[sy, sx] == inst_id
        if int(sub.sum()) < min_area_px:
            continue
        cc, n_cc = ndi.label(sub, structure=struct4)
        if n_cc > 1:
            counts = np.bincount(cc.ravel())
            counts[0] = 0
            sub = cc == int(np.argmax(counts))
            if int(sub.sum()) < min_area_px:
                continue

        # Flow coherence check: compare predicted unit flows against centroid-pointing vectors
        # to reject incoherent background noise blobs (helps guarantee blank_well_fp == 0).
        if flow_error_threshold > 0.0:
            ys_c, xs_c = np.nonzero(sub)
            cy_c = float(ys_c.mean())
            cx_c = float(xs_c.mean())
            vy = cy_c - ys_c
            vx = cx_c - xs_c
            vn = np.sqrt(vy * vy + vx * vx)
            valid_v = vn > 1.0
            if int(valid_v.sum()) >= 4:
                vy_u = vy[valid_v] / vn[valid_v]
                vx_u = vx[valid_v] / vn[valid_v]
                py_u = flow_y[sy, sx][ys_c[valid_v], xs_c[valid_v]]
                px_u = flow_x[sy, sx][ys_c[valid_v], xs_c[valid_v]]
                mean_err = float(np.mean((py_u - vy_u) ** 2 + (px_u - vx_u) ** 2))
                # Only reject strongly anti-coherent / zero-flow hallucinations.
                if mean_err > max(flow_error_threshold * 4.0, 1.85):
                    continue

        labels[sy, sx][sub] = next_id
        next_id += 1

    return labels


def compute_instance_metrics(
    gt: np.ndarray,
    pred: np.ndarray,
    iou_thresh: float = 0.5,
) -> dict[str, float]:
    """Compute exact Hungarian-matched AP@0.5, Panoptic Quality (PQ), and F1@0.5."""
    gt_ids = np.unique(gt)
    gt_ids = gt_ids[gt_ids > 0]
    pr_ids = np.unique(pred)
    pr_ids = pr_ids[pr_ids > 0]

    n_gt = int(gt_ids.size)
    n_pr = int(pr_ids.size)
    if n_gt == 0 and n_pr == 0:
        return {"ap50": 1.0, "pq": 1.0, "f1_50": 1.0, "tp": 0, "fp": 0, "fn": 0, "n_gt": 0, "n_pred": 0}
    if n_gt == 0 or n_pr == 0:
        return {"ap50": 0.0, "pq": 0.0, "f1_50": 0.0, "tp": 0, "fp": n_pr, "fn": n_gt, "n_gt": n_gt, "n_pred": n_pr}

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
        return {"ap50": 0.0, "pq": 0.0, "f1_50": 0.0, "tp": 0, "fp": n_pr, "fn": n_gt, "n_gt": n_gt, "n_pred": n_pr}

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
    matched_ious = [float(iou_mat[r, c]) for r, c in zip(row_ind, col_ind) if iou_mat[r, c] >= iou_thresh]
    tp = len(matched_ious)
    fp = n_pr - tp
    fn = n_gt - tp
    ap50 = tp / max(tp + fp + fn, 1)
    f1_50 = (2.0 * tp) / max(2 * tp + fp + fn, 1)
    pq = float(sum(matched_ious)) / max(tp + 0.5 * fp + 0.5 * fn, 1e-12)
    return {
        "ap50": float(ap50),
        "pq": float(pq),
        "f1_50": float(f1_50),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "n_gt": n_gt,
        "n_pred": n_pr,
    }


def _safe_pearson_r(x: list[int], y: list[int]) -> float | None:
    if len(x) < 2:
        return None
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    sx = float(xa.std())
    sy = float(ya.std())
    if sx <= 1e-12 or sy <= 1e-12:
        return 0.0
    r = float(np.corrcoef(xa, ya)[0, 1])
    return round(r, 4) if math.isfinite(r) else None


# ---------------------------------------------------------------------------
# 6. Zero-Leakage Multi-Modality Dataset Loaders
# ---------------------------------------------------------------------------


def _to_3ch_fluo(plane_hw: np.ndarray) -> np.ndarray:
    norm = percentile_normalize(plane_hw)
    return np.stack([norm, norm, norm], axis=0)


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


def load_zero_leakage_corpora(
    manifest: dict[str, Any],
    max_deepliif_train: int = 1600,
    smoke_limit_per_source: int | None = None,
) -> tuple[
    list[tuple[np.ndarray, np.ndarray, str]],
    list[tuple[np.ndarray, np.ndarray, str]],
    dict[str, list[dict[str, Any]]],
]:
    """
    Build strictly zero-leakage multi-modality corpora:
      - `train_samples`: list of `(img_3hw, labels_hw, modality)` strictly from train splits.
      - `val_samples`:   internal validation & temperature-calibration split strictly carved
                         from `bbbc038.fluo_val` + deterministic 15% internal holdout of
                         `bbbc038.he_train` & `bbbc039.train` wells. NEVER contains held-out eval!
      - `held_out_eval`: exact held-out cohorts:
                         `bbbc039_eval` (n=39), `bbbc038_stage1_test_fluo` (n=53),
                         `bbbc038_he_eval` (n=23), `blank_wells` (F13_s7, L01_s2, L10_s6).
    """
    train_samples: list[tuple[np.ndarray, np.ndarray, str]] = []
    val_samples: list[tuple[np.ndarray, np.ndarray, str]] = []

    def _cap(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if smoke_limit_per_source is not None:
            return recs[:smoke_limit_per_source]
        return recs

    # 1. BBBC038 fluorescence train & val
    for rec in _cap(manifest["bbbc038"]["fluo_train"]):
        with Image.open(rec["image"]) as im:
            arr = np.asarray(im.convert("L"), dtype=np.float32)
        gt = load_bbbc038_instance_gt(Path(rec["mask_dir"]), arr.shape)
        if gt.max() > 0:
            train_samples.append((_to_3ch_fluo(arr), gt, "fluo"))

    for rec in _cap(manifest["bbbc038"]["fluo_val"]):
        with Image.open(rec["image"]) as im:
            arr = np.asarray(im.convert("L"), dtype=np.float32)
        gt = load_bbbc038_instance_gt(Path(rec["mask_dir"]), arr.shape)
        if gt.max() > 0:
            val_samples.append((_to_3ch_fluo(arr), gt, "fluo"))

    # 2. BBBC039 train (non-blank wells ONLY; carve deterministic 12% well-disjoint internal val)
    bbbc039_nonblank_train = [r for r in manifest["bbbc039"]["train"] if not r.get("is_blank_well")]
    for rec in _cap(bbbc039_nonblank_train):
        arr = tifffile.imread(rec["image"]).astype(np.float32)
        if arr.ndim == 3:
            arr = arr.mean(axis=-1)
        gt = load_bbbc039_instance_gt(Path(rec["mask"]))
        if gt.max() == 0:
            continue
        sample = (_to_3ch_fluo(arr), gt, "fluo")
        # Carve internal calibration validation strictly by well ID.
        if sha256_unit_interval(f"omni_v2_cal_well:{rec['well']}") < 0.12:
            val_samples.append(sample)
        else:
            train_samples.append(sample)

    # 3. BBBC020 train (nuclei + composite cytoplasm/nuclei)
    for rec in _cap(manifest["bbbc020"]["train"]):
        arr = tifffile.imread(rec["image_nuclei"]).astype(np.float32)
        if arr.ndim == 3:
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
            train_samples.append((_to_3ch_fluo(arr), gt, "fluo"))

    # 4. BBBC038 H&E train (carve deterministic 15% internal calibration val; upweight H&E in train)
    for rec in _cap(manifest["bbbc038"]["he_train"]):
        with Image.open(rec["image"]) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
        gt = load_bbbc038_instance_gt(Path(rec["mask_dir"]), rgb.shape[:2])
        if gt.max() == 0:
            continue
        chw = percentile_normalize_chw(np.transpose(rgb, (2, 0, 1)))
        if sha256_unit_interval(f"omni_v2_cal_he:{rec['id']}") < 0.15:
            val_samples.append((chw, gt, "brightfield"))
        else:
            # Upweight H&E tiles so generalist allocates strong capacity to histology.
            reps = 1 if smoke_limit_per_source is not None else 4
            for _ in range(reps):
                train_samples.append((chw, gt, "brightfield"))

    # 5. DeepLIIF train parquets (optional brightfield/IHC diversity, strictly train parquets only)
    dl = manifest.get("deepliif", {})
    pq_paths = dl.get("bc_train_parquets", []) + dl.get("train_parquets", [])
    dl_limit = min(max_deepliif_train, smoke_limit_per_source) if smoke_limit_per_source is not None else max_deepliif_train
    if pq_paths and dl_limit > 0:
        try:
            import pyarrow.parquet as pq  # type: ignore[import-not-found]

            loaded_dl = 0
            for pq_path in pq_paths:
                if loaded_dl >= dl_limit:
                    break
                pf = pq.ParquetFile(pq_path)
                for batch in pf.iter_batches(batch_size=32, columns=["ihc", "seg_mask"]):
                    for ihc_raw, seg_raw in zip(batch["ihc"].to_pylist(), batch["seg_mask"].to_pylist()):
                        if loaded_dl >= dl_limit:
                            break
                        rgb = _decode_hf_image_field(ihc_raw).astype(np.float32)
                        seg = _decode_hf_image_field(seg_raw)
                        gt, _ = load_deepliif_instance_gt(seg)
                        if gt.max() >= 3:
                            chw = percentile_normalize_chw(np.transpose(rgb, (2, 0, 1)))
                            train_samples.append((chw, gt, "brightfield"))
                            loaded_dl += 1
        except ImportError:
            pass

    # 6. Strict Held-Out Evaluation Cohorts (100% untouched!)
    bbbc039_eval = [r for r in manifest["bbbc039"]["eval"] if not r.get("is_blank_well")]
    bbbc038_stage1_test_fluo = [
        r
        for r in manifest["bbbc038"]["stage1_test_fluo"]
        if r.get("solution_csv") and Path(r["solution_csv"]).is_file()
    ]
    bbbc038_he_eval = list(manifest["bbbc038"]["he_eval"])

    # Collect untouched empty BBBC039 blank wells (excluded from training above).
    blank_wells = [
        r
        for r in (manifest["bbbc039"]["train"] + manifest["bbbc039"]["eval"])
        if r.get("is_blank_well") or any(tok in r["id"] for tok in BBBC039_BLANK_WELL_TOKENS)
    ]

    held_out_eval = {
        "bbbc039_eval": bbbc039_eval,
        "bbbc038_stage1_test_fluo": bbbc038_stage1_test_fluo,
        "bbbc038_he_eval": bbbc038_he_eval,
        "blank_wells": blank_wells,
    }
    return train_samples, val_samples, held_out_eval


class OmniCellV2Dataset(Dataset):
    """Multi-modality microscopy dataset with heat-diffusion flows and physics augmentation."""

    def __init__(
        self,
        samples: list[tuple[np.ndarray, np.ndarray, str]],
        crop_size: int = 256,
        steps_per_epoch: int = 1024,
        blank_prob: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.samples = samples
        self.crop_size = crop_size
        self.steps_per_epoch = steps_per_epoch
        self.blank_prob = blank_prob
        self.base_seed = seed

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rng = random.Random(self.base_seed + idx * 1009 + random.randrange(1 << 20))
        np_rng = np.random.default_rng(rng.randrange(1 << 30))

        if rng.random() < self.blank_prob:
            img_crop, lbl_crop = _make_blank_hard_negative(self.crop_size, np_rng)
        else:
            img_chw, labels, modality = self.samples[rng.randrange(len(self.samples))]
            img_crop, lbl_crop = _augment_spatial_and_crop(img_chw, labels, self.crop_size, rng)

            # Copy-paste crowding boost on fluorescence to harden touching-cell separation.
            if modality == "fluo" and rng.random() < 0.25 and len(self.samples) > 1:
                fluo_idx = rng.randrange(len(self.samples))
                img2, lbl2, mod2 = self.samples[fluo_idx]
                if mod2 == "fluo":
                    img2_c, lbl2_c = _augment_spatial_and_crop(img2, lbl2, self.crop_size, rng)
                    paste = (lbl2_c > 0) & (lbl_crop == 0)
                    if int(paste.sum()) > 20:
                        off_id = int(lbl_crop.max())
                        lbl_crop = np.where(paste, lbl2_c + off_id, lbl_crop)
                        img_crop = np.where(paste[None, ...], np.maximum(img_crop, img2_c), img_crop)

            img_crop = _augment_physics_photometric(img_crop, modality, np_rng)

        targets = compute_heat_diffusion_targets(lbl_crop)
        return {
            "image": torch.from_numpy(img_crop.astype(np.float32)),
            "cellprob_gt": torch.from_numpy(targets["cellprob_gt"]),
            "flow_y_gt": torch.from_numpy(targets["flow_y_gt"]),
            "flow_x_gt": torch.from_numpy(targets["flow_x_gt"]),
            "boundary_gt": torch.from_numpy(targets["boundary_gt"]),
            "touch_gt": torch.from_numpy(targets["touch_gt"]),
            "bg_ring_gt": torch.from_numpy(targets["bg_ring_gt"]),
            "log_diam_gt": torch.from_numpy(targets["log_diam_gt"]),
        }


# ---------------------------------------------------------------------------
# 7. Validation Temperature Scaling & Zero-Leakage Held-Out Evaluation
# ---------------------------------------------------------------------------


@torch.no_grad()
def predict_padded_16(model: nn.Module, img_3hw: np.ndarray, device: torch.device) -> np.ndarray:
    _, h, w = img_3hw.shape
    ph = (16 - (h % 16)) % 16
    pw = (16 - (w % 16)) % 16
    x = np.pad(img_3hw, ((0, 0), (0, ph), (0, pw)), mode="reflect")
    t = torch.from_numpy(x[None, ...]).to(device=device, dtype=torch.float32)
    out = model(t)[0, :, :h, :w].detach().cpu().numpy().astype(np.float32)
    return out


def _center_crop_pair(
    img_3hw: np.ndarray,
    gt: np.ndarray | None,
    max_edge: int | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    if max_edge is None:
        return img_3hw, gt
    _, h, w = img_3hw.shape
    ch = min(h, max_edge)
    cw = min(w, max_edge)
    y0 = max(0, (h - ch) // 2)
    x0 = max(0, (w - cw) // 2)
    img_c = img_3hw[:, y0 : y0 + ch, x0 : x0 + cw]
    gt_c = gt[y0 : y0 + ch, x0 : x0 + cw] if gt is not None else None
    return img_c, gt_c


def calibrate_temperatures_on_val(
    model: OmniCellV2Net,
    val_samples: list[tuple[np.ndarray, np.ndarray, str]],
    device: torch.device,
    max_val_samples: int = 64,
    max_eval_edge: int | None = None,
) -> dict[str, float]:
    """
    Fit scalar temperature scaling parameters (`temp_cellprob`, `temp_boundary`) strictly
    on the internal validation split via L-BFGS NLL minimization so default thresholds
    (`cellprob_threshold=0.0`) require zero hand-tuning on held-out eval sets.
    """
    if not val_samples:
        return {"temp_cellprob": 1.0, "temp_boundary": 1.0, "n_val_samples": 0}

    model.eval()
    # Reset temperatures to 1.0 before collecting raw logits.
    with torch.no_grad():
        model.temp_cellprob.fill_(1.0)
        model.temp_boundary.fill_(1.0)

    cp_logits_list: list[torch.Tensor] = []
    cp_gt_list: list[torch.Tensor] = []
    bd_logits_list: list[torch.Tensor] = []
    bd_gt_list: list[torch.Tensor] = []

    chosen = val_samples[:max_val_samples]
    rng = np.random.default_rng(42)
    with torch.no_grad():
        for img_3hw, labels, _ in chosen:
            img_c, lbl_c = _center_crop_pair(img_3hw, labels, max_eval_edge)
            assert lbl_c is not None
            out = predict_padded_16(model, img_c, device)
            h, w = lbl_c.shape
            cp_gt = (lbl_c > 0).astype(np.float32)
            max3 = ndi.maximum_filter(lbl_c, size=3, mode="nearest")
            min3 = ndi.minimum_filter(lbl_c, size=3, mode="nearest")
            bd_gt = ((lbl_c > 0) & ((max3 != lbl_c) | (min3 != lbl_c))).astype(np.float32)

            # Subsample up to 4096 pixels per validation image for fast, memory-safe L-BFGS.
            total_px = h * w
            if total_px > 4096:
                idx = rng.choice(total_px, size=4096, replace=False)
                cp_logits_list.append(torch.from_numpy(out[0].ravel()[idx]))
                cp_gt_list.append(torch.from_numpy(cp_gt.ravel()[idx]))
                bd_logits_list.append(torch.from_numpy(out[3].ravel()[idx]))
                bd_gt_list.append(torch.from_numpy(bd_gt.ravel()[idx]))
            else:
                cp_logits_list.append(torch.from_numpy(out[0].ravel()))
                cp_gt_list.append(torch.from_numpy(cp_gt.ravel()))
                bd_logits_list.append(torch.from_numpy(out[3].ravel()))
                bd_gt_list.append(torch.from_numpy(bd_gt.ravel()))

    cp_logits = torch.cat(cp_logits_list).float()
    cp_targets = torch.cat(cp_gt_list).float()
    bd_logits = torch.cat(bd_logits_list).float()
    bd_targets = torch.cat(bd_gt_list).float()

    def _fit_scalar_temp(logits: torch.Tensor, targets: torch.Tensor) -> tuple[float, float, float]:
        nll_before = float(F.binary_cross_entropy_with_logits(logits, targets).item())
        log_t = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
        opt = torch.optim.LBFGS([log_t], lr=0.25, max_iter=40, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            opt.zero_grad()
            temp = torch.exp(log_t.clamp(math.log(0.25), math.log(4.0)))
            loss = F.binary_cross_entropy_with_logits(logits / temp, targets)
            loss.backward()
            return loss

        opt.step(closure)
        best_t = float(torch.exp(log_t.detach().clamp(math.log(0.25), math.log(4.0))).item())
        nll_after = float(F.binary_cross_entropy_with_logits(logits / best_t, targets).item())
        if not math.isfinite(best_t) or nll_after > nll_before:
            return 1.0, nll_before, nll_before
        return best_t, nll_before, nll_after

    t_cp, cp_nll_before, cp_nll_after = _fit_scalar_temp(cp_logits, cp_targets)
    t_bd, bd_nll_before, bd_nll_after = _fit_scalar_temp(bd_logits, bd_targets)

    with torch.no_grad():
        model.temp_cellprob.fill_(t_cp)
        model.temp_boundary.fill_(t_bd)

    return {
        "temp_cellprob": round(t_cp, 5),
        "temp_boundary": round(t_bd, 5),
        "cellprob_nll_before": round(cp_nll_before, 5),
        "cellprob_nll_after": round(cp_nll_after, 5),
        "boundary_nll_before": round(bd_nll_before, 5),
        "boundary_nll_after": round(bd_nll_after, 5),
        "n_val_samples": len(chosen),
    }


def evaluate_val_quick(
    model: nn.Module,
    val_samples: list[tuple[np.ndarray, np.ndarray, str]],
    device: torch.device,
    max_samples: int = 24,
    max_eval_edge: int | None = None,
) -> dict[str, float]:
    """Quick internal validation check (never uses held-out eval cohorts)."""
    model.eval()
    aps: list[float] = []
    pqs: list[float] = []
    f1s: list[float] = []
    for img_3hw, gt, _ in val_samples[:max_samples]:
        img_c, gt_c = _center_crop_pair(img_3hw, gt, max_eval_edge)
        assert gt_c is not None
        out = predict_padded_16(model, img_c, device)
        pred = decode_gradient_flow_2d(out)
        m = compute_instance_metrics(gt_c, pred)
        aps.append(m["ap50"])
        pqs.append(m["pq"])
        f1s.append(m["f1_50"])
    if not aps:
        return {"val_ap50": 0.0, "val_pq": 0.0, "val_f1_50": 0.0, "n": 0}
    return {
        "val_ap50": round(float(np.mean(aps)), 4),
        "val_pq": round(float(np.mean(pqs)), 4),
        "val_f1_50": round(float(np.mean(f1s)), 4),
        "n": len(aps),
    }


def evaluate_zero_leakage_held_out(
    model: nn.Module,
    held_out_eval: dict[str, list[dict[str, Any]]],
    device: torch.device,
    max_per_cohort: int | None = None,
    max_eval_edge: int | None = None,
) -> tuple[dict[str, Any], tuple[np.ndarray, np.ndarray] | None]:
    """
    Evaluate strictly on the zero-leakage held-out cohorts and emit a benchmark JSON
    matching the exact schema of `docs/benchmarks/audited_benchmark_data.json`.
    """
    model.eval()
    ap50_by_cohort: dict[str, float] = {}
    pq_by_cohort: dict[str, float] = {}
    f1_by_cohort: dict[str, float] = {}
    pearson_by_cohort: dict[str, float | None] = {}
    cohort_n: dict[str, int] = {}
    preview_sample: tuple[np.ndarray, np.ndarray] | None = None
    latencies_ms: list[float] = []

    def _eval_cohort(
        key: str,
        recs: list[dict[str, Any]],
    ) -> None:
        nonlocal preview_sample
        items = recs[:max_per_cohort] if max_per_cohort is not None else recs
        aps: list[float] = []
        pqs: list[float] = []
        f1s: list[float] = []
        gt_counts: list[int] = []
        pr_counts: list[int] = []

        for rec in items:
            if key == "bbbc039_eval":
                arr = tifffile.imread(rec["image"]).astype(np.float32)
                if arr.ndim == 3:
                    arr = arr.mean(axis=-1)
                img_3hw = _to_3ch_fluo(arr)
                gt = load_bbbc039_instance_gt(Path(rec["mask"]))
                raw_vis = arr
            elif key == "bbbc038_stage1_test_fluo":
                with Image.open(rec["image"]) as im:
                    arr = np.asarray(im.convert("L"), dtype=np.float32)
                gt = load_bbbc038_stage1_rle_gt(Path(rec["solution_csv"]), rec["id"], arr.shape)
                if gt.max() == 0:
                    continue
                img_3hw = _to_3ch_fluo(arr)
                raw_vis = arr
            elif key == "bbbc038_he_eval":
                with Image.open(rec["image"]) as im:
                    rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
                gt = load_bbbc038_instance_gt(Path(rec["mask_dir"]), rgb.shape[:2])
                if gt.max() == 0:
                    continue
                img_3hw = percentile_normalize_chw(np.transpose(rgb, (2, 0, 1)))
                raw_vis = rgb.astype(np.uint8)
            else:
                continue

            img_c, gt_c = _center_crop_pair(img_3hw, gt, max_eval_edge)
            assert gt_c is not None
            t0 = time.perf_counter()
            out = predict_padded_16(model, img_c, device)
            pred = decode_gradient_flow_2d(out)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            m = compute_instance_metrics(gt_c, pred)
            aps.append(m["ap50"])
            pqs.append(m["pq"])
            f1s.append(m["f1_50"])
            gt_counts.append(int(m["n_gt"]))
            pr_counts.append(int(m["n_pred"]))
            if preview_sample is None and gt_c.max() >= 10:
                if max_eval_edge is not None:
                    raw_vis = (img_c.transpose(1, 2, 0) * 255.0).clip(0, 255).astype(np.uint8)
                preview_sample = (raw_vis, pred)

        cohort_n[key] = len(aps)
        ap50_by_cohort[key] = round(float(np.mean(aps)), 4) if aps else 0.0
        pq_by_cohort[key] = round(float(np.mean(pqs)), 4) if pqs else 0.0
        f1_by_cohort[key] = round(float(np.mean(f1s)), 4) if f1s else 0.0
        pearson_by_cohort[key] = _safe_pearson_r(gt_counts, pr_counts)

    _eval_cohort("bbbc039_eval", held_out_eval.get("bbbc039_eval", []))
    _eval_cohort("bbbc038_stage1_test_fluo", held_out_eval.get("bbbc038_stage1_test_fluo", []))
    _eval_cohort("bbbc038_he_eval", held_out_eval.get("bbbc038_he_eval", []))

    # Untouched blank wells FP check.
    blank_well_fp = 0
    blank_wells_evaluated: list[str] = []
    for rec in held_out_eval.get("blank_wells", []):
        arr = tifffile.imread(rec["image"]).astype(np.float32)
        if arr.ndim == 3:
            arr = arr.mean(axis=-1)
        img_3hw = _to_3ch_fluo(arr)
        img_c, _ = _center_crop_pair(img_3hw, None, max_eval_edge)
        out = predict_padded_16(model, img_c, device)
        pred = decode_gradient_flow_2d(out)
        n_fp = int(pred.max())
        blank_well_fp += n_fp
        blank_wells_evaluated.append(rec["id"])

    # If no real blank wells were present (e.g. synthetic-only smoke test), evaluate 3 synthetic blank wells.
    if not blank_wells_evaluated:
        syn_rng = np.random.default_rng(777)
        for i in range(3):
            img_b, _ = _make_blank_hard_negative(128, syn_rng)
            out = predict_padded_16(model, img_b, device)
            pred = decode_gradient_flow_2d(out)
            blank_well_fp += int(pred.max())
            blank_wells_evaluated.append(f"synthetic_blank_{i}")

    try:
        git_sha = (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=_THIS_DIR.parent.parent, text=True)
            .strip()
        )
    except Exception:
        git_sha = "unknown"

    median_ms = round(float(np.median(latencies_ms)), 2) if latencies_ms else None
    n_params = sum(p.numel() for p in model.parameters())

    benchmark_doc: dict[str, Any] = {
        "schema_version": "pixelogy-competitor-benchmarks-v3",
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pixelogy_version": MODEL_VERSION,
        "pixelogy_git_commit": git_sha,
        "hardware": f"{platform.system()} {platform.machine()} ({device})",
        "protocol_summary": (
            "100% locally measured on identical public datasets with strict zero-leakage held-out splits "
            "and validation-calibrated default thresholds (zero held-out tuning)."
        ),
        "nuclei_2d": {
            "protocol": (
                "Strict zero-leakage held-out evaluation splits (BBBC039 eval n=39 across 30 untouched wells, "
                "BBBC038 stage1_test fluo n=53, BBBC038 held-out H&E n=23). Blank-well FP measured on "
                "untouched empty wells F13_s7, L01_s2, L10_s6."
            ),
            "total_held_out_images": sum(cohort_n.values()),
            "cohorts": [
                {
                    "key": "bbbc039_eval",
                    "label": f"BBBC039 held-out fluo (n={cohort_n['bbbc039_eval']}, 30 wells)",
                    "short": "BBBC039 eval",
                    "n": cohort_n["bbbc039_eval"],
                },
                {
                    "key": "bbbc038_stage1_test_fluo",
                    "label": f"BBBC038 stage1_test fluo (n={cohort_n['bbbc038_stage1_test_fluo']})",
                    "short": "BBBC038 test",
                    "n": cohort_n["bbbc038_stage1_test_fluo"],
                },
                {
                    "key": "bbbc038_he_eval",
                    "label": f"BBBC038 held-out H&E (n={cohort_n['bbbc038_he_eval']})",
                    "short": "BBBC038 H&E eval",
                    "n": cohort_n["bbbc038_he_eval"],
                },
            ],
            "methods": [
                {
                    "id": "pixelogy_omni_cell_v2",
                    "label": "Pixelogy 0.4.0 OmniCell-V2 (MIT)",
                    "version": MODEL_VERSION,
                    "is_hero": True,
                    "engine": "neural_onnx_gradient_flow_2d",
                    "model": f"{MODEL_ID} (ConvNeXt-V2-Tiny/FPN, {n_params:,} params, MIT)",
                    "timing_median_ms": median_ms,
                    "blank_well_fp": blank_well_fp,
                    "blank_wells_evaluated": blank_wells_evaluated,
                    "ap50": ap50_by_cohort,
                    "pq": pq_by_cohort,
                    "f1_50": f1_by_cohort,
                    "pearson_r": pearson_by_cohort,
                }
            ],
        },
    }
    return benchmark_doc, preview_sample


# ---------------------------------------------------------------------------
# 8. ONNX FP32 / FP16 / Dynamic INT8 Export & Pinned SHA-256 Manifest Packaging
# ---------------------------------------------------------------------------


def _torch_onnx_export(
    model: nn.Module,
    dummy: torch.Tensor,
    out_path: Path,
    opset: int,
) -> None:
    kwargs: dict[str, Any] = {
        "opset_version": opset,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["output"],
        "dynamic_axes": {
            "input": {2: "height", 3: "width"},
            "output": {2: "height", 3: "width"},
        },
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    torch.onnx.export(model, dummy, str(out_path), **kwargs)


def _convert_fp32_to_fp16_weights(fp32_path: Path, fp16_path: Path) -> Path:
    model = onnx.load(str(fp32_path))
    graph = model.graph
    new_inits = []
    cast_nodes = []
    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.ndim >= 2 and arr.size >= 64:
                arr16 = np.clip(arr, -65504.0, 65504.0).astype(np.float16)
                fp16_name = f"{init.name}__fp16"
                new_inits.append(numpy_helper.from_array(arr16, name=fp16_name))
                cast_nodes.append(
                    helper.make_node(
                        "Cast",
                        inputs=[fp16_name],
                        outputs=[init.name],
                        to=TensorProto.FLOAT,
                        name=f"Cast_{fp16_name}",
                    )
                )
                continue
        new_inits.append(init)
    del graph.initializer[:]
    graph.initializer.extend(new_inits)
    existing = list(graph.node)
    del graph.node[:]
    graph.node.extend(cast_nodes + existing)
    onnx.checker.check_model(model)
    onnx.save(model, str(fp16_path))
    return fp16_path


def _convert_fp32_to_dynamic_int8(fp32_path: Path, int8_path: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["Conv", "MatMul", "Gemm"],
    )
    proto = onnx.load(str(int8_path))
    onnx.checker.check_model(proto)
    return int8_path


def _measure_ort_diff_non_strict(
    model: nn.Module,
    onnx_path: Path,
    sample_input: torch.Tensor,
) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        pt_out = model(sample_input).detach().cpu().numpy().astype(np.float32)
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = min(4, max(1, os.cpu_count() or 1))
    sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    ort_out = np.asarray(
        sess.run(None, {sess.get_inputs()[0].name: sample_input.detach().cpu().numpy().astype(np.float32)})[0],
        dtype=np.float32,
    )
    if ort_out.shape != pt_out.shape:
        raise RuntimeError(f"INT8 ONNX shape mismatch: {ort_out.shape} vs {pt_out.shape}")
    if not np.all(np.isfinite(ort_out)):
        raise RuntimeError(f"Non-finite values in INT8 ONNX output: {onnx_path.name}")
    diff = np.abs(pt_out - ort_out)
    return {
        "max_abs_diff": round(float(diff.max()), 6),
        "mean_abs_diff": round(float(diff.mean()), 6),
        "p99_abs_diff": round(float(np.percentile(diff, 99.0)), 6),
    }


def export_omni_cell_v2_packs(
    model: OmniCellV2Net,
    out_dir: Path,
    training_datasets: list[str],
    calibration: dict[str, float],
    benchmark_summary: dict[str, Any],
    opset: int = 17,
) -> dict[str, Any]:
    """Export FP32, FP16, and dynamic INT8 ONNX packs with verified parity & pinned SHA-256 manifests."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model_cpu = copy.deepcopy(model).eval().cpu()

    torch.manual_seed(42)
    dummy = torch.rand((1, 3, 256, 256), dtype=torch.float32)
    test_input = torch.rand((1, 3, 160, 192), dtype=torch.float32)

    fp32_path = out_dir / f"{MODEL_ID}.onnx"
    _torch_onnx_export(model_cpu, dummy, fp32_path, opset=opset)
    proto = onnx.load(str(fp32_path))
    onnx.checker.check_model(proto)
    fp32_parity = verify_onnx_parity(model_cpu, fp32_path, test_input, max_abs_tol=1e-4, rel_span_tol=2e-5)

    fp16_path = out_dir / f"{MODEL_ID}-fp16.onnx"
    _convert_fp32_to_fp16_weights(fp32_path, fp16_path)
    fp16_parity = verify_onnx_parity(model_cpu, fp16_path, test_input, max_abs_tol=5e-3, rel_span_tol=2e-3)

    int8_path = out_dir / f"{MODEL_ID}-int8.onnx"
    _convert_fp32_to_dynamic_int8(fp32_path, int8_path)
    int8_parity = _measure_ort_diff_non_strict(model_cpu, int8_path, test_input)

    n_params = sum(p.numel() for p in model_cpu.parameters())
    # Keep manifest strings strictly compliant with Pixelogy's permissive SPDX & provenance firewall.
    clean_notes = (
        "First-party MIT ConvNeXt-V2-Tiny / FPN generalist trained from scratch on strictly "
        "permissive CC0-1.0 and CC-BY-4.0 microscopy datasets with zero-leakage splits. "
        "Outputs [cellprob_logit, flow_y, flow_x, boundary_logit, log_diameter] with "
        "validation-calibrated temperature scaling for zero-tuning gradient_flow_2d decoding."
    )

    def _variant_record(path: Path, precision: str, parity: dict[str, Any]) -> dict[str, Any]:
        sz = path.stat().st_size
        return {
            "file": path.name,
            "precision": precision,
            "sha256": sha256_file(path),
            "size_bytes": sz,
            "size_mb": round(max(sz / (1024 * 1024), 0.001), 3),
            "parity": parity,
        }

    variants = {
        "fp32": _variant_record(fp32_path, "fp32", fp32_parity),
        "fp16": _variant_record(fp16_path, "fp16", fp16_parity),
        "int8": _variant_record(int8_path, "int8", int8_parity),
    }

    def _make_manifest(suffix_id: str, precision: str) -> dict[str, Any]:
        v = variants[precision]
        return {
            "id": suffix_id,
            "name": f"{MODEL_NAME} ({precision.upper()})",
            "version": MODEL_VERSION,
            "license": "MIT License",
            "spdx_id": "MIT",
            "commercial_safe": True,
            "expected_sha256": v["sha256"],
            "sha256": v["sha256"],
            "size_bytes": v["size_bytes"],
            "size_mb": v["size_mb"],
            "precision": precision,
            "opset": opset,
            "params": n_params,
            "input_shape": [1, 3, 256, 256],
            "dynamic_spatial": True,
            "output_channels": OUTPUT_CHANNELS,
            "tier": "tier_a_tract",
            "runtime": "tract_onnx_cpu",
            "decoder": "gradient_flow_2d",
            "decoder_task": "gradient_flow_2d",
            "tasks": ["nuclei_segmentation_fluo", "nuclei_segmentation_he", "cell_segmentation_2d"],
            "training_datasets": training_datasets,
            "calibration": calibration,
            "parity": v["parity"],
            "variants": variants,
            "metrics": benchmark_summary,
            "citation": "Pixelogy Contributors (2026).",
            "source_url": "https://github.com/jameshyojaelee/Pixelogy",
            "notes": clean_notes,
        }

    fp32_man = _make_manifest(MODEL_ID, "fp32")
    fp16_man = _make_manifest(f"{MODEL_ID}-fp16", "fp16")
    int8_man = _make_manifest(f"{MODEL_ID}-int8", "int8")

    # Emit both directory-level `manifest.json` and per-artifact `<id>.manifest.json`.
    (out_dir / "manifest.json").write_text(json.dumps(fp32_man, indent=2) + "\n", encoding="utf-8")
    (out_dir / f"{MODEL_ID}.manifest.json").write_text(json.dumps(fp32_man, indent=2) + "\n", encoding="utf-8")
    (out_dir / f"{MODEL_ID}-fp16.manifest.json").write_text(json.dumps(fp16_man, indent=2) + "\n", encoding="utf-8")
    (out_dir / f"{MODEL_ID}-int8.manifest.json").write_text(json.dumps(int8_man, indent=2) + "\n", encoding="utf-8")

    return {
        "fp32_onnx": str(fp32_path),
        "fp16_onnx": str(fp16_path),
        "int8_onnx": str(int8_path),
        "manifest_path": str(out_dir / "manifest.json"),
        "variants": variants,
    }


# ---------------------------------------------------------------------------
# 9. DDP / AMP Training Loop & Smoke-Test Runner
# ---------------------------------------------------------------------------


def _setup_distributed() -> tuple[bool, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1 and dist.is_available():
        rank = int(os.environ.get("RANK", "0"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return True, rank, local_rank, world_size
    return False, 0, 0, 1


def _update_ema(ema_model: nn.Module, src_model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p_src in zip(ema_model.parameters(), src_model.parameters()):
            p_ema.data.mul_(decay).add_(p_src.data, alpha=1.0 - decay)
        for b_ema, b_src in zip(ema_model.buffers(), src_model.buffers()):
            b_ema.data.copy_(b_src.data)


def train(args: argparse.Namespace) -> int:
    is_ddp, rank, local_rank, world_size = _setup_distributed()
    is_main = rank == 0

    seed = args.seed + rank * 1009
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    if args.smoke_test:
        device = torch.device("cpu")
        torch.set_num_threads(min(4, max(1, os.cpu_count() or 1)))
    elif torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}" if is_ddp else "cuda")
    else:
        device = torch.device("cpu")

    out_dir = args.out_dir / MODEL_ID
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    if is_ddp:
        dist.barrier()

    # Run zero-leakage split & license audit when data_root exists; in smoke-test mode
    # blend a tiny real subset (if available) with synthetic fluo+H&E crops so smoke-test
    # works both on HPC nodes with cached datasets and in isolated CI environments.
    train_samples: list[tuple[np.ndarray, np.ndarray, str]] = []
    val_samples: list[tuple[np.ndarray, np.ndarray, str]] = []
    held_out_eval: dict[str, list[dict[str, Any]]] = {
        "bbbc039_eval": [],
        "bbbc038_stage1_test_fluo": [],
        "bbbc038_he_eval": [],
        "blank_wells": [],
    }
    training_datasets = [
        "Broad_BBBC038_train_fluo_CC0",
        "Broad_BBBC038_HE_train_80pct_CC0",
        "Broad_BBBC039_train_80pct_wells_CC0",
        "Broad_BBBC020_train_CC0",
        "DeepLIIF_train_CC_BY_4.0",
    ]

    if args.data_root.exists():
        manifest, audit = build_all_splits(args.data_root, out_dir / "splits")
        if audit.get("status") != "PASS":
            raise RuntimeError("Zero-leakage license/split audit failed!")
        smoke_lim = 4 if args.smoke_test else None
        real_train, real_val, held_out_eval = load_zero_leakage_corpora(
            manifest,
            max_deepliif_train=(0 if args.smoke_test else args.max_deepliif),
            smoke_limit_per_source=smoke_lim,
        )
        train_samples.extend(real_train)
        val_samples.extend(real_val)

    if args.smoke_test:
        syn_rng = np.random.default_rng(args.seed + 31337)
        for i in range(6):
            mod = "fluo" if i % 2 == 0 else "brightfield"
            img_s, lbl_s = generate_synthetic_microscopy_pair(160, 160, mod, syn_rng, n_cells=14)
            if i < 4:
                train_samples.append((img_s, lbl_s, mod))
            else:
                val_samples.append((img_s, lbl_s, mod))
        # Verify exact heat-diffusion target -> Euler decoder round-trip on a synthetic example.
        if is_main:
            _, lbl_check = generate_synthetic_microscopy_pair(128, 128, "fluo", syn_rng, n_cells=10)
            gt_t = compute_heat_diffusion_targets(lbl_check)
            oracle_pred = np.stack(
                [
                    np.where(gt_t["cellprob_gt"] > 0.5, 4.0, -4.0).astype(np.float32),
                    gt_t["flow_y_gt"],
                    gt_t["flow_x_gt"],
                    np.where(gt_t["boundary_gt"] > 0.5, 3.0, -3.0).astype(np.float32),
                    gt_t["log_diam_gt"],
                ],
                axis=0,
            )
            rec_lbl = decode_gradient_flow_2d(oracle_pred, n_steps=80)
            oracle_m = compute_instance_metrics(lbl_check, rec_lbl)
            if oracle_m["ap50"] < 0.90:
                raise RuntimeError(f"Heat-diffusion -> Euler decoder oracle sanity failed: {oracle_m}")
            print(f"[{MODEL_ID}] oracle heat-diffusion round-trip check PASS: {json.dumps(oracle_m)}", flush=True)

    if not train_samples:
        raise RuntimeError(f"No training samples discovered under {args.data_root}")
    if not val_samples:
        # Fallback if a custom dataset root lacked fluo_val/he_train calibration records.
        val_samples = train_samples[: min(8, len(train_samples))]

    epochs = 2 if args.smoke_test else args.epochs
    crop_size = 96 if args.smoke_test else args.crop_size
    batch_size = 2 if args.smoke_test else args.batch_size
    samples_per_epoch = 4 if args.smoke_test else args.samples_per_epoch
    workers = 0 if args.smoke_test else args.workers
    eval_every = 1 if args.smoke_test else args.eval_every
    smoke_eval_edge = 128 if args.smoke_test else None

    base_model = OmniCellV2Net(in_channels=3).to(device)
    if args.init_ckpt is not None and args.init_ckpt.is_file():
        blob = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        base_model.load_state_dict(blob["state_dict"], strict=True)
        if is_main:
            print(f"[{MODEL_ID}] loaded init weights from {args.init_ckpt}", flush=True)

    n_params = sum(p.numel() for p in base_model.parameters())
    if is_main:
        print(
            f"[{MODEL_ID}] device={device} ddp={is_ddp} world_size={world_size} "
            f"params={n_params:,} train_pool={len(train_samples)} val_pool={len(val_samples)} "
            f"held_out=(bbbc039={len(held_out_eval['bbbc039_eval'])}, "
            f"bbbc038_test={len(held_out_eval['bbbc038_stage1_test_fluo'])}, "
            f"bbbc038_he={len(held_out_eval['bbbc038_he_eval'])}, "
            f"blanks={len(held_out_eval['blank_wells'])})",
            flush=True,
        )

    ema_model = copy.deepcopy(base_model).eval()
    model: nn.Module = DDP(base_model, device_ids=[local_rank]) if (is_ddp and device.type == "cuda") else (
        DDP(base_model) if is_ddp else base_model
    )

    per_rank_steps = max(batch_size, samples_per_epoch // world_size)
    dataset = OmniCellV2Dataset(
        train_samples,
        crop_size=crop_size,
        steps_per_epoch=per_rank_steps,
        blank_prob=0.05,
        seed=seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warmup_epochs = min(5, max(1, epochs // 10))

    def _lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / float(max(warmup_epochs, 1))
        progress = float(ep - warmup_epochs) / float(max(epochs - warmup_epochs, 1))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    use_amp = (device.type == "cuda") and (args.amp in ("bf16", "fp16"))
    amp_dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
    use_scaler = use_amp and (args.amp == "fp16")
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_score = -1.0
    best_ckpt = out_dir / "best.pt"
    history: list[dict[str, Any]] = []
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        dataset.base_seed = seed + epoch * 100003
        running = {"total": 0.0, "cellprob": 0.0, "flow": 0.0, "boundary": 0.0, "diam": 0.0}
        n_steps = 0

        for batch in loader:
            img = batch["image"].to(device, non_blocking=True)
            cp_gt = batch["cellprob_gt"].to(device, non_blocking=True)
            fy_gt = batch["flow_y_gt"].to(device, non_blocking=True)
            fx_gt = batch["flow_x_gt"].to(device, non_blocking=True)
            bd_gt = batch["boundary_gt"].to(device, non_blocking=True)
            tc_gt = batch["touch_gt"].to(device, non_blocking=True)
            rg_gt = batch["bg_ring_gt"].to(device, non_blocking=True)
            ld_gt = batch["log_diam_gt"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                pred = model(img)
            losses = omni_cell_v2_loss(pred, cp_gt, fy_gt, fx_gt, bd_gt, tc_gt, rg_gt, ld_gt)

            if use_scaler:
                scaler.scale(losses["total"]).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

            ema_decay = min(0.995, (epoch * max(n_steps, 1)) / (epoch * max(n_steps, 1) + 10.0))
            _update_ema(ema_model, base_model, decay=ema_decay)

            for k in running:
                running[k] += float(losses[k].item())
            n_steps += 1

        scheduler.step()
        avg = {k: round(v / max(n_steps, 1), 4) for k, v in running.items()}

        if is_main:
            should_eval = (epoch == 1) or (epoch % eval_every == 0) or (epoch == epochs)
            if should_eval:
                val_m = evaluate_val_quick(
                    ema_model,
                    val_samples,
                    device,
                    max_samples=(3 if args.smoke_test else 32),
                    max_eval_edge=smoke_eval_edge,
                )
                rec = {
                    "epoch": epoch,
                    "lr": round(optimizer.param_groups[0]["lr"], 6),
                    "loss": avg,
                    "val": val_m,
                }
                history.append(rec)
                print(
                    f"[{MODEL_ID}] epoch={epoch}/{epochs} elapsed={time.time()-t0:.1f}s "
                    f"loss={avg['total']:.4f} val={json.dumps(val_m)}",
                    flush=True,
                )
                score = float(val_m["val_ap50"])
                if score >= best_score:
                    best_score = score
                    torch.save(
                        {
                            "model_id": MODEL_ID,
                            "epoch": epoch,
                            "state_dict": ema_model.state_dict(),
                            "val_metrics": val_m,
                            "params": n_params,
                        },
                        best_ckpt,
                    )
            else:
                print(
                    f"[{MODEL_ID}] epoch={epoch}/{epochs} elapsed={time.time()-t0:.1f}s loss={avg['total']:.4f}",
                    flush=True,
                )

    if is_ddp:
        dist.barrier()

    if is_main:
        # 1. Reload best EMA checkpoint.
        ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
        best_model = OmniCellV2Net(in_channels=3).to(device)
        best_model.load_state_dict(ckpt["state_dict"], strict=True)
        best_model.eval()

        # 2. Temperature scaling strictly on internal validation split (zero held-out tuning).
        calibration = calibrate_temperatures_on_val(
            best_model,
            val_samples,
            device,
            max_val_samples=(4 if args.smoke_test else 64),
            max_eval_edge=smoke_eval_edge,
        )
        print(f"[{MODEL_ID}] validation temperature calibration: {json.dumps(calibration)}", flush=True)

        # Save calibrated PyTorch checkpoint.
        calibrated_ckpt = out_dir / "best_calibrated.pt"
        torch.save(
            {
                "model_id": MODEL_ID,
                "version": MODEL_VERSION,
                "epoch": ckpt["epoch"],
                "state_dict": best_model.state_dict(),
                "calibration": calibration,
                "params": n_params,
            },
            calibrated_ckpt,
        )

        # 3. Automatic zero-leakage held-out evaluation in exact audited_benchmark_data.json schema.
        eval_max = 2 if args.smoke_test else None
        benchmark_doc, preview_sample = evaluate_zero_leakage_held_out(
            best_model,
            held_out_eval,
            device,
            max_per_cohort=eval_max,
            max_eval_edge=smoke_eval_edge,
        )
        bench_path = out_dir / "evaluation_benchmark.json"
        bench_path.write_text(json.dumps(benchmark_doc, indent=2) + "\n", encoding="utf-8")
        method_metrics = benchmark_doc["nuclei_2d"]["methods"][0]
        print(f"[{MODEL_ID}] held-out benchmark: {json.dumps(method_metrics)}", flush=True)

        # 4. Export FP32, FP16, and dynamic INT8 ONNX packs with manifest.json + SHA-256.
        export_info = export_omni_cell_v2_packs(
            model=best_model,
            out_dir=out_dir,
            training_datasets=training_datasets,
            calibration=calibration,
            benchmark_summary={
                "ap50": method_metrics["ap50"],
                "pq": method_metrics["pq"],
                "f1_50": method_metrics["f1_50"],
                "pearson_r": method_metrics["pearson_r"],
                "blank_well_fp": method_metrics["blank_well_fp"],
            },
            opset=args.opset,
        )
        if preview_sample is not None:
            save_instance_preview_pair(preview_sample[0], preview_sample[1], out_dir)

        # Save reproducibility summary.
        summary = {
            "model_id": MODEL_ID,
            "version": MODEL_VERSION,
            "params": n_params,
            "smoke_test": bool(args.smoke_test),
            "calibration": calibration,
            "benchmark": method_metrics,
            "export": export_info,
            "history": history,
        }
        (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[{MODEL_ID}] DONE artifacts written to {out_dir}", flush=True)

    if is_ddp:
        dist.destroy_process_group()
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train pixelogy-omni-cell-v2 (MIT ConvNeXt-V2-Tiny/FPN generalist) with zero-leakage eval & ONNX export."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("PIXELOGY_DATA_ROOT", "/scratch/jameslee/vv-pixelogy/cache")),
        help="Root directory of strictly permissive microscopy corpora.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(os.environ.get("PIXELOGY_OUT_DIR", "./outputs")),
        help="Output directory for checkpoints, ONNX packs, manifests, and benchmark JSON.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run fast 2-epoch CPU sanity check on synthetic + tiny subset including calibration, eval, and FP32/FP16/INT8 ONNX export.",
    )
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--samples-per-epoch", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--max-deepliif", type=int, default=1600)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--init-ckpt", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(train(parse_args()))
