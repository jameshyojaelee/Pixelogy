#!/usr/bin/env python3
"""
Zero-Leakage Compact 2D Specialist Model Trainers (MIT License).

Trains 4 compact MIT MobileUNetV2 models (3-8 MB ONNX each) matching Pixelogy's
exact pure-Rust/ONNX runtime contracts:

  --model cells_2d_dual    -> pixelogy-cells-2d-dual
      Input:  [1, 3, H, W] RGB fluorescence (cell/cytoplasm + nuclei)
      Output: [1, 8, H, W] dual-head InstanSeg [nuclei(4), cell(4)]
      Data:   BBBC020 train 80% + physics-based synthetic paired cells+nuclei

  --model scratch_2d       -> pixelogy-scratch-2d
      Input:  [1, 1, H, W] phase-contrast grayscale
      Output: [1, 1, H, W] sigmoid wound-gap probability (1=wound, 0=cells)
      Data:   ScratchSeg train 80% (stratified across 4 cell lines), eval on held-out 20%

  --model virtual_dapi_2d  -> pixelogy-virtual-dapi-2d
      Input:  [1, 3, H, W] RGB brightfield / IHC / H&E
      Output: [1, 1, H, W] sigmoid virtual DAPI nuclear fluorescence map
      Data:   DeepLIIF bc_train + train paired (ihc -> dapi), eval on held-out bc_validation

  --model gel_bands_2d     -> pixelogy-gel-bands-2d
      Input:  [1, 1, H, W] grayscale Western blot or agarose DNA gel
      Output: [1, 2, H, W] [band_fg_prob, band_boundary_prob] (boundary_watershed_2d)
      Data:   Physics-based curved/smiling/noisy/doublet synthetic blot+gel generator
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
from skimage.segmentation import watershed
from torch.utils.data import DataLoader, Dataset

from dataset_splits import (
    build_all_splits,
    percentile_normalize,
    percentile_normalize_chw,
)
from export_and_quantize_onnx import (
    export_and_package,
    save_heatmap_preview_pair,
    save_instance_preview_pair,
)
from train_nuclei_2d import (
    MobileUNetV2,
    _decode_hf_image_field,
    build_instanseg_targets,
    compute_instance_ap50_f1,
    decode_instanseg_2d_np,
    instanseg_multi_task_loss,
    predict_padded_16,
)


# ---------------------------------------------------------------------------
# 1. Dual-Head Cells + Nuclei 2D (`pixelogy-cells-2d-dual`)
# ---------------------------------------------------------------------------


def _generate_synthetic_dual_cells(crop_size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate realistic paired 3-channel (R/G=cytoplasm+membrane, B=DAPI nuclei) 2D clusters."""
    h = w = crop_size
    nuc_lbl = np.zeros((h, w), dtype=np.int32)
    cell_lbl = np.zeros((h, w), dtype=np.int32)
    cyto_img = np.zeros((h, w), dtype=np.float32)
    nuc_img = np.zeros((h, w), dtype=np.float32)

    n_cells = int(rng.integers(10, 28))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    centers: list[tuple[float, float, float]] = []

    for cid in range(1, n_cells + 1):
        rc = float(rng.uniform(14.0, 28.0))
        placed = False
        for _ in range(20):
            cy = float(rng.uniform(12, h - 12))
            cx = float(rng.uniform(12, w - 12))
            if all((cy - oy) ** 2 + (cx - ox) ** 2 >= (0.65 * (rc + orc)) ** 2 for oy, ox, orc in centers):
                placed = True
                break
        if not placed:
            continue
        centers.append((cy, cx, rc))

        # Elongated, slightly irregular cell cytoplasm
        ang = float(rng.uniform(0, math.pi))
        ca, sa = math.cos(ang), math.sin(ang)
        dy = (yy - cy) * ca + (xx - cx) * sa
        dx = -(yy - cy) * sa + (xx - cx) * ca
        aspect = float(rng.uniform(0.65, 1.45))
        r_cell = np.sqrt((dy / rc) ** 2 + (dx / (rc * aspect)) ** 2)
        theta = np.arctan2(dy, dx)
        wobble = 1.0 + float(rng.uniform(0.05, 0.22)) * np.cos(
            int(rng.integers(2, 5)) * theta + float(rng.uniform(0, 6.28))
        )
        c_mask = (r_cell <= wobble) & (cell_lbl == 0)
        if c_mask.sum() < 40:
            continue
        cell_lbl[c_mask] = cid

        # Cytoplasm + bright membrane rim signal
        amp_c = float(rng.uniform(0.45, 1.0))
        rim = np.exp(-((r_cell - 0.85 * wobble) ** 2) / 0.06)
        fill = amp_c * (0.45 + 0.55 * rim)
        cyto_img = np.where(c_mask, np.maximum(cyto_img, fill), cyto_img)

        # Nucleus inside cell
        rn = rc * float(rng.uniform(0.35, 0.52))
        ncy = cy + float(rng.uniform(-0.2, 0.2)) * rc
        ncx = cx + float(rng.uniform(-0.2, 0.2)) * rc
        r_nuc = np.sqrt(((yy - ncy) / rn) ** 2 + ((xx - ncx) / (rn * float(rng.uniform(0.75, 1.25)))) ** 2)
        n_mask = (r_nuc <= 1.0) & c_mask
        if n_mask.sum() >= 12:
            nuc_lbl[n_mask] = cid
            amp_n = float(rng.uniform(0.6, 1.0))
            nuc_img = np.where(n_mask, amp_n * (1.0 - 0.35 * np.clip(r_nuc, 0.0, 1.0)), nuc_img)

    cyto_img = ndi.gaussian_filter(cyto_img, sigma=float(rng.uniform(0.6, 1.5)))
    nuc_img = ndi.gaussian_filter(nuc_img, sigma=float(rng.uniform(0.6, 1.4)))
    cyto_img += rng.normal(0.03, float(rng.uniform(0.01, 0.04)), size=(h, w)).astype(np.float32)
    nuc_img += rng.normal(0.02, float(rng.uniform(0.01, 0.04)), size=(h, w)).astype(np.float32)

    # Match BBBC020 RGB composite layout: R=cyto, G=cyto*(0.8..1.0), B=nuclei
    rgb = np.stack([cyto_img, cyto_img * float(rng.uniform(0.85, 1.0)), nuc_img], axis=0)
    return percentile_normalize_chw(np.clip(rgb, 0.0, 2.0)), nuc_lbl, cell_lbl


def _load_bbbc020_dual_sample(rec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if rec.get("image_composite") and Path(rec["image_composite"]).is_file():
        rgb = tifffile.imread(rec["image_composite"]).astype(np.float32)
        if rgb.ndim == 2:
            rgb = np.stack([rgb, rgb, rgb], axis=-1)
    else:
        c5 = tifffile.imread(rec["image_nuclei"]).astype(np.float32)
        c1 = tifffile.imread(rec["image_cells"]).astype(np.float32) if rec.get("image_cells") else np.zeros_like(c5)
        b = c5.max(axis=-1) if c5.ndim == 3 else c5
        rg = c1.max(axis=-1) if c1.ndim == 3 else c1
        rgb = np.stack([rg, rg, b], axis=-1)
    h, w = rgb.shape[:2]

    nuc_lbl = np.zeros((h, w), dtype=np.int32)
    nid = 1
    for mp in rec["nuclei_masks"]:
        if Path(mp).stat().st_size == 0:
            continue
        m = tifffile.imread(mp)
        m = (m.max(axis=-1) if m.ndim == 3 else m) > 0
        if m.shape == (h, w) and np.any(m):
            nuc_lbl[m] = nid
            nid += 1

    cell_lbl = np.zeros((h, w), dtype=np.int32)
    cid = 1
    for mp in rec["cell_masks"]:
        if Path(mp).stat().st_size == 0:
            continue
        m = tifffile.imread(mp)
        m = (m.max(axis=-1) if m.ndim == 3 else m) > 0
        if m.shape == (h, w) and np.any(m):
            cell_lbl[m] = cid
            cid += 1

    chw = percentile_normalize_chw(np.transpose(rgb[..., :3], (2, 0, 1)))
    return chw, nuc_lbl, cell_lbl


class DualCellDataset(Dataset):
    def __init__(
        self,
        real_samples: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        crop_size: int = 320,
        steps_per_epoch: int = 768,
        seed: int = 42,
    ) -> None:
        # Pre-downsample BBBC020 2x (520x694) so whole-cell radii (~27-58 px) match
        # the evaluation scale and fit cleanly inside crops with full spatial context.
        self.real_samples = [
            (img[:, ::2, ::2].copy(), n[::2, ::2].copy(), c[::2, ::2].copy())
            for img, n, c in real_samples
        ]
        self.crop_size = crop_size
        self.steps_per_epoch = steps_per_epoch
        self.base_seed = seed

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rng = np.random.default_rng(self.base_seed + idx * 4099 + random.randrange(1 << 20))
        if not self.real_samples or rng.random() < 0.30:
            img, n_lbl, c_lbl = _generate_synthetic_dual_cells(self.crop_size, rng)
        else:
            src_img, src_n, src_c = self.real_samples[int(rng.integers(0, len(self.real_samples)))]
            # Mild multi-scale jitter [0.75, 1.25] around 2x scale
            scale = float(rng.uniform(0.75, 1.25))
            _, h0, w0 = src_img.shape
            nh, nw = max(64, int(round(h0 * scale))), max(64, int(round(w0 * scale)))
            if abs(scale - 1.0) > 0.05:
                src_img = np.stack(
                    [
                        np.asarray(Image.fromarray(src_img[ci]).resize((nw, nh), Image.BILINEAR), dtype=np.float32)
                        for ci in range(src_img.shape[0])
                    ],
                    axis=0,
                )
                src_n = np.asarray(Image.fromarray(src_n.astype(np.int32)).resize((nw, nh), Image.NEAREST), dtype=np.int32)
                src_c = np.asarray(Image.fromarray(src_c.astype(np.int32)).resize((nw, nh), Image.NEAREST), dtype=np.int32)
            _, h, w = src_img.shape
            cs = self.crop_size
            if h < cs or w < cs:
                ph, pw = max(0, cs - h), max(0, cs - w)
                src_img = np.pad(src_img, ((0, 0), (0, ph), (0, pw)), mode="reflect")
                src_n = np.pad(src_n, ((0, ph), (0, pw)), mode="constant")
                src_c = np.pad(src_c, ((0, ph), (0, pw)), mode="constant")
                h, w = src_n.shape
            fg_ys, fg_xs = np.nonzero(src_c > 0)
            if fg_ys.size > 0 and rng.random() < 0.85:
                p = int(rng.integers(0, fg_ys.size))
                y0 = int(np.clip(fg_ys[p] - cs // 2 + rng.integers(-48, 49), 0, h - cs))
                x0 = int(np.clip(fg_xs[p] - cs // 2 + rng.integers(-48, 49), 0, w - cs))
            else:
                y0 = int(rng.integers(0, h - cs + 1))
                x0 = int(rng.integers(0, w - cs + 1))
            img = src_img[:, y0 : y0 + cs, x0 : x0 + cs].copy()
            n_lbl = src_n[y0 : y0 + cs, x0 : x0 + cs].copy()
            c_lbl = src_c[y0 : y0 + cs, x0 : x0 + cs].copy()

            k = int(rng.integers(0, 4))
            if k > 0:
                img = np.rot90(img, k, axes=(1, 2)).copy()
                n_lbl = np.rot90(n_lbl, k).copy()
                c_lbl = np.rot90(c_lbl, k).copy()
            if rng.random() < 0.5:
                img, n_lbl, c_lbl = img[:, :, ::-1].copy(), n_lbl[:, ::-1].copy(), c_lbl[:, ::-1].copy()

            # Photometric channel jitter
            if rng.random() < 0.65:
                gammas = rng.uniform(0.7, 1.45, size=(3, 1, 1)).astype(np.float32)
                img = np.power(np.clip(img, 0.0, 1.0), gammas)
            if rng.random() < 0.5:
                img = img + rng.normal(0.0, float(rng.uniform(0.005, 0.03)), size=img.shape).astype(np.float32)
            img = percentile_normalize_chw(np.clip(img, 0.0, 1.5))

            # Compact IDs
            for arr in (n_lbl, c_lbl):
                u = np.unique(arr)
                u = u[u > 0]
                if u.size > 0:
                    rm = np.zeros(int(u.max()) + 1, dtype=np.int32)
                    rm[u] = np.arange(1, u.size + 1, dtype=np.int32)
                    arr[:] = rm[arr]

        tn = build_instanseg_targets(n_lbl)
        tc = build_instanseg_targets(c_lbl)
        return {
            "image": torch.from_numpy(img.astype(np.float32)),
            "n_lbl": torch.from_numpy(n_lbl),
            "c_lbl": torch.from_numpy(c_lbl),
            "tn": tn,
            "tc": tc,
        }


def _collate_dual(batch: list[dict[str, Any]]) -> dict[str, Any]:
    def _pack(key: str) -> dict[str, Any]:
        return {
            "seed_map": torch.stack([torch.from_numpy(b[key]["seed_map"]) for b in batch]),
            "off_y": torch.stack([torch.from_numpy(b[key]["off_y"]) for b in batch]),
            "off_x": torch.stack([torch.from_numpy(b[key]["off_x"]) for b in batch]),
            "fg_mask": torch.stack([torch.from_numpy(b[key]["fg_mask"]) for b in batch]),
            "touch_mask": torch.stack([torch.from_numpy(b[key]["touch_mask"]) for b in batch]),
            "bg_ring": torch.stack([torch.from_numpy(b[key]["bg_ring"]) for b in batch]),
            "instances": [b[key]["instances"] for b in batch],
        }

    return {
        "image": torch.stack([b["image"] for b in batch]),
        "n_lbl": torch.stack([b["n_lbl"] for b in batch]),
        "c_lbl": torch.stack([b["c_lbl"] for b in batch]),
        "tn": _pack("tn"),
        "tc": _pack("tc"),
    }


def train_cells_2d_dual(args: argparse.Namespace, manifest: dict[str, Any], device: torch.device) -> int:
    model_id = "pixelogy-cells-2d-dual"
    out_dir = args.out_dir / model_id
    out_dir.mkdir(parents=True, exist_ok=True)

    train_samples = [_load_bbbc020_dual_sample(r) for r in manifest["bbbc020"]["train"]]
    eval_samples = [_load_bbbc020_dual_sample(r) for r in manifest["bbbc020"]["eval"]]

    model = MobileUNetV2(in_channels=3, out_channels=8, head_mode="instanseg_2head").to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{model_id}] device={device} params={n_params:,} train={len(train_samples)} eval={len(eval_samples)}", flush=True)

    ds = DualCellDataset(train_samples, crop_size=320, steps_per_epoch=args.samples_per_epoch, seed=args.seed)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=_collate_dual,
        drop_last=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_score = -1.0
    best_metrics: dict[str, Any] = {}
    best_preview: tuple[np.ndarray, np.ndarray] | None = None
    best_ckpt = out_dir / "best.pt"
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ds.base_seed = args.seed + epoch * 100003
        run_loss = 0.0
        steps = 0
        for b in loader:
            img = b["image"].to(device, non_blocking=True)
            n_lbl = b["n_lbl"].to(device, non_blocking=True)
            c_lbl = b["c_lbl"].to(device, non_blocking=True)
            tn = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in b["tn"].items()}
            tc = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in b["tc"].items()}

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pred = model(img)
            ln = instanseg_multi_task_loss(
                pred[:, 0:4],
                n_lbl,
                tn["seed_map"],
                tn["off_y"],
                tn["off_x"],
                tn["fg_mask"],
                tn["touch_mask"],
                tn["bg_ring"],
                tn["instances"],
                max_target_sigma=10.0,
            )
            lc = instanseg_multi_task_loss(
                pred[:, 4:8],
                c_lbl,
                tc["seed_map"],
                tc["off_y"],
                tc["off_x"],
                tc["fg_mask"],
                tc["touch_mask"],
                tc["bg_ring"],
                tc["instances"],
                max_target_sigma=18.0,
            )
            loss = ln["total"] + 1.5 * lc["total"]
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            run_loss += float(loss.item())
            steps += 1
        sched.step()

        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            model.eval()
            nuc_aps, cell_aps = [], []
            prev = None
            for img_chw, n_gt, c_gt in eval_samples:
                # Evaluate at 2x downsampled scale matching training field scale
                im_ds = img_chw[:, ::2, ::2]
                n_ds, c_ds = n_gt[::2, ::2], c_gt[::2, ::2]
                out = predict_padded_16(model, im_ds, device)
                pn = decode_instanseg_2d_np(out[0:4], min_area_px=8)
                pc = decode_instanseg_2d_np(out[4:8], min_area_px=20, max_cluster_radius_px=64)
                nuc_aps.append(compute_instance_ap50_f1(n_ds, pn)["ap50"])
                if c_ds.max() > 0:
                    cell_aps.append(compute_instance_ap50_f1(c_ds, pc)["ap50"])
                if prev is None:
                    prev = (np.transpose(im_ds, (1, 2, 0)), pc)
            m = {
                "bbbc020_eval_nuclei_ap50": round(float(np.mean(nuc_aps)) if nuc_aps else 0.0, 4),
                "bbbc020_eval_cells_ap50": round(float(np.mean(cell_aps)) if cell_aps else 0.0, 4),
                "bbbc020_eval_n": len(eval_samples),
            }
            m["primary_score"] = round(0.5 * m["bbbc020_eval_nuclei_ap50"] + 0.5 * m["bbbc020_eval_cells_ap50"], 4)
            print(f"[{model_id}] epoch={epoch}/{args.epochs} elapsed={time.time()-t0:.0f}s loss={run_loss/max(steps,1):.4f} eval={json.dumps(m)}", flush=True)
            if m["primary_score"] >= best_score:
                best_score = m["primary_score"]
                best_metrics = m
                best_preview = prev
                torch.save({"state_dict": model.state_dict(), "metrics": m}, best_ckpt)
        else:
            print(f"[{model_id}] epoch={epoch}/{args.epochs} elapsed={time.time()-t0:.0f}s loss={run_loss/max(steps,1):.4f}", flush=True)

    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    export_info = export_and_package(
        model=model.eval().cpu(),
        model_id=model_id,
        name="Pixelogy Dual-Head Cells & Nuclei 2D",
        out_dir=out_dir,
        dummy_shape=(1, 3, 256, 256),
        decoder_task="instanseg_2d",
        tasks=["multiplex_if_cell_segmentation", "nuclei_segmentation_fluo"],
        training_datasets=["Broad_BBBC020_train_80pct_CC0", "Physics_Synthetic_Dual_Cells_MIT"],
        notes="Dual-head [1, 8, H, W] output (nuclei [0..4] + whole-cell [4..8]) matching Pixelogy decode_instanseg_2d_dual_head.",
        metrics=best_metrics,
    )
    if best_preview is not None:
        save_instance_preview_pair(best_preview[0], best_preview[1], out_dir)
    (out_dir / "metrics.json").write_text(json.dumps({"model_id": model_id, "params": n_params, "best_metrics": best_metrics, "export": export_info}, indent=2) + "\n")
    return 0


# ---------------------------------------------------------------------------
# 2. Scratch / Wound Healing 2D (`pixelogy-scratch-2d`)
# ---------------------------------------------------------------------------


class ScratchDataset(Dataset):
    def __init__(self, pairs: list[tuple[np.ndarray, np.ndarray]], img_size: int = 384, augment: bool = True, seed: int = 42) -> None:
        self.pairs = pairs
        self.img_size = img_size
        self.augment = augment
        self.base_seed = seed

    def __len__(self) -> int:
        return len(self.pairs) * (4 if self.augment else 1)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.base_seed + idx * 7919 + (random.randrange(1 << 20) if self.augment else 0))
        img, msk = self.pairs[idx % len(self.pairs)]
        img = img.copy()
        msk = msk.copy()

        if self.augment:
            # Random scale/crop around 384x384
            if rng.random() < 0.7:
                s = float(rng.uniform(0.75, 1.0))
                h, w = img.shape
                ch, cw = max(64, int(round(h * s))), max(64, int(round(w * s)))
                y0 = int(rng.integers(0, h - ch + 1))
                x0 = int(rng.integers(0, w - cw + 1))
                img = np.asarray(Image.fromarray(img[y0 : y0 + ch, x0 : x0 + cw]).resize((self.img_size, self.img_size), Image.BILINEAR), dtype=np.float32)
                msk = np.asarray(Image.fromarray((msk[y0 : y0 + ch, x0 : x0 + cw] * 255).astype(np.uint8)).resize((self.img_size, self.img_size), Image.NEAREST), dtype=np.float32) / 255.0
            k = int(rng.integers(0, 4))
            if k > 0:
                img, msk = np.rot90(img, k).copy(), np.rot90(msk, k).copy()
            if rng.random() < 0.5:
                img, msk = img[:, ::-1].copy(), msk[:, ::-1].copy()
            if rng.random() < 0.5:
                img, msk = img[::-1, :].copy(), msk[::-1, :].copy()
            # Phase-contrast lighting / contrast / gamma / blur / noise
            if rng.random() < 0.75:
                img = np.power(np.clip(img, 0.0, 1.0), float(rng.uniform(0.65, 1.5)))
            if rng.random() < 0.5:
                yy = np.linspace(-1.0, 1.0, self.img_size, dtype=np.float32)[:, None]
                xx = np.linspace(-1.0, 1.0, self.img_size, dtype=np.float32)[None, :]
                img = img + float(rng.uniform(-0.15, 0.15)) * yy + float(rng.uniform(-0.15, 0.15)) * xx
            if rng.random() < 0.35:
                img = ndi.gaussian_filter(img, sigma=float(rng.uniform(0.4, 1.3)))
            if rng.random() < 0.5:
                img = img + rng.normal(0.0, float(rng.uniform(0.005, 0.035)), size=img.shape).astype(np.float32)
            img = percentile_normalize(np.clip(img, 0.0, 1.5))

        return torch.from_numpy(img[None, ...].astype(np.float32)), torch.from_numpy((msk > 0.5).astype(np.float32)[None, ...])


def train_scratch_2d(args: argparse.Namespace, manifest: dict[str, Any], device: torch.device) -> int:
    model_id = "pixelogy-scratch-2d"
    out_dir = args.out_dir / model_id
    out_dir.mkdir(parents=True, exist_ok=True)
    img_size = 384

    def _load_pairs(recs: list[dict[str, Any]]) -> list[tuple[np.ndarray, np.ndarray]]:
        out = []
        for r in recs:
            with Image.open(r["image"]) as im:
                g = np.asarray(im.convert("L").resize((img_size, img_size), Image.BILINEAR), dtype=np.float32)
            with Image.open(r["mask"]) as mm:
                m = (np.asarray(mm.convert("L").resize((img_size, img_size), Image.NEAREST)) > 127).astype(np.float32)
            out.append((percentile_normalize(g), m))
        return out

    train_pairs = _load_pairs(manifest["scratchseg"]["train"])
    eval_pairs = _load_pairs(manifest["scratchseg"]["eval"])
    if not train_pairs:
        raise RuntimeError("No ScratchSeg training images discovered.")

    model = MobileUNetV2(in_channels=1, out_channels=1, widths=(24, 48, 88, 128, 176), head_mode="sigmoid").to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{model_id}] device={device} params={n_params:,} train={len(train_pairs)} eval={len(eval_pairs)}", flush=True)

    ds = ScratchDataset(train_pairs, img_size=img_size, augment=True, seed=args.seed)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=(device.type == "cuda"), drop_last=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_iou = -1.0
    best_metrics: dict[str, Any] = {}
    best_preview: tuple[np.ndarray, np.ndarray] | None = None
    best_ckpt = out_dir / "best.pt"
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ds.base_seed = args.seed + epoch * 100003
        run_loss = 0.0
        steps = 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                p = model(x)
            p = p.float().clamp(1e-6, 1.0 - 1e-6)
            bce = -(y * torch.log(p) + (1.0 - y) * torch.log(1.0 - p)).mean()
            inter = (p * y).sum(dim=(1, 2, 3))
            union = (p + y - p * y).sum(dim=(1, 2, 3))
            soft_iou = 1.0 - ((inter + 1.0) / (union + 1.0)).mean()
            loss = bce + 1.5 * soft_iou
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            run_loss += float(loss.item())
            steps += 1
        sched.step()

        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            model.eval()
            ious, dices = [], []
            prev = None
            with torch.no_grad():
                for g, m_gt in eval_pairs:
                    t = torch.from_numpy(g[None, None, ...]).to(device)
                    prob = model(t)[0, 0].cpu().numpy()
                    pred_b = prob >= 0.5
                    gt_b = m_gt > 0.5
                    inter = float(np.logical_and(pred_b, gt_b).sum())
                    union = float(np.logical_or(pred_b, gt_b).sum())
                    iou = inter / union if union > 0 else 1.0
                    dice = (2.0 * inter) / max(float(pred_b.sum() + gt_b.sum()), 1.0)
                    ious.append(iou)
                    dices.append(dice)
                    if prev is None and 0.15 < gt_b.mean() < 0.7:
                        prev = (g, prob)
            m = {
                "scratchseg_eval_iou": round(float(np.mean(ious)), 4),
                "scratchseg_eval_dice": round(float(np.mean(dices)), 4),
                "scratchseg_eval_n": len(eval_pairs),
                "primary_score": round(float(np.mean(ious)), 4),
            }
            print(f"[{model_id}] epoch={epoch}/{args.epochs} elapsed={time.time()-t0:.0f}s loss={run_loss/max(steps,1):.4f} eval={json.dumps(m)}", flush=True)
            if m["scratchseg_eval_iou"] >= best_iou:
                best_iou = m["scratchseg_eval_iou"]
                best_metrics = m
                best_preview = prev
                torch.save({"state_dict": model.state_dict(), "metrics": m}, best_ckpt)

    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    export_info = export_and_package(
        model=model.eval().cpu(),
        model_id=model_id,
        name="Pixelogy Scratch Assay Wound 2D",
        out_dir=out_dir,
        dummy_shape=(1, 1, 384, 384),
        decoder_task="image_to_image_2d",
        tasks=["scratch_wound_segmentation_2d"],
        training_datasets=["ScratchSeg_train_80pct_CC_BY_4.0"],
        notes="Phase-contrast scratch/wound gap probability map (1=wound, 0=cell sheet), stratified 80/20 zero-leakage split.",
        metrics=best_metrics,
    )
    if best_preview is not None:
        save_heatmap_preview_pair(best_preview[0], best_preview[1], out_dir, crop_size=384, tint_rgb=(244, 114, 182))
    (out_dir / "metrics.json").write_text(json.dumps({"model_id": model_id, "params": n_params, "best_metrics": best_metrics, "export": export_info}, indent=2) + "\n")
    return 0


# ---------------------------------------------------------------------------
# 3. Brightfield -> Virtual DAPI 2D (`pixelogy-virtual-dapi-2d`)
# ---------------------------------------------------------------------------


def _ssim_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mu_x = F.avg_pool2d(pred, 5, stride=1, padding=2)
    mu_y = F.avg_pool2d(target, 5, stride=1, padding=2)
    sig_x = F.avg_pool2d(pred * pred, 5, stride=1, padding=2) - mu_x * mu_x
    sig_y = F.avg_pool2d(target * target, 5, stride=1, padding=2) - mu_y * mu_y
    sig_xy = F.avg_pool2d(pred * target, 5, stride=1, padding=2) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    ssim = ((2 * mu_x * mu_y + c1) * (2 * sig_xy + c2)) / ((mu_x * mu_x + mu_y * mu_y + c1) * (sig_x + sig_y + c2) + 1e-6)
    return (1.0 - ssim).mean()


class VirtualDapiDataset(Dataset):
    def __init__(self, pairs: list[tuple[np.ndarray, np.ndarray]], crop_size: int = 256, steps_per_epoch: int = 1024, seed: int = 42) -> None:
        self.pairs = pairs
        self.crop_size = crop_size
        self.steps_per_epoch = steps_per_epoch
        self.base_seed = seed

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.base_seed + idx * 6151 + random.randrange(1 << 20))
        rgb, dapi = self.pairs[int(rng.integers(0, len(self.pairs)))]
        _, h, w = rgb.shape
        cs = self.crop_size
        y0 = int(rng.integers(0, max(1, h - cs + 1)))
        x0 = int(rng.integers(0, max(1, w - cs + 1)))
        x = rgb[:, y0 : y0 + cs, x0 : x0 + cs].copy()
        y = dapi[y0 : y0 + cs, x0 : x0 + cs].copy()

        k = int(rng.integers(0, 4))
        if k > 0:
            x, y = np.rot90(x, k, axes=(1, 2)).copy(), np.rot90(y, k).copy()
        if rng.random() < 0.5:
            x, y = x[:, :, ::-1].copy(), y[:, ::-1].copy()
        if rng.random() < 0.65:
            wb = rng.uniform(0.88, 1.12, size=(3, 1, 1)).astype(np.float32)
            x = percentile_normalize_chw(np.clip(x * wb, 0.0, 1.5))
        return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y[None, ...].astype(np.float32))


def train_virtual_dapi_2d(args: argparse.Namespace, manifest: dict[str, Any], device: torch.device) -> int:
    import pyarrow.parquet as pq  # type: ignore[import-not-found]

    model_id = "pixelogy-virtual-dapi-2d"
    out_dir = args.out_dir / model_id
    out_dir.mkdir(parents=True, exist_ok=True)
    dl = manifest["deepliif"]

    def _load_pq(paths: list[str], limit: int) -> list[tuple[np.ndarray, np.ndarray]]:
        out = []
        for p in paths:
            if len(out) >= limit or not p or not Path(p).is_file():
                continue
            pf = pq.ParquetFile(p)
            for batch in pf.iter_batches(batch_size=64, columns=["ihc", "dapi"]):
                for ihc_raw, dapi_raw in zip(batch["ihc"].to_pylist(), batch["dapi"].to_pylist()):
                    if len(out) >= limit:
                        break
                    ihc_rgb = _decode_hf_image_field(ihc_raw).astype(np.float32)
                    dapi_rgb = _decode_hf_image_field(dapi_raw).astype(np.float32)
                    dapi_gray = dapi_rgb.max(axis=-1)
                    if dapi_gray.max() < 5.0:
                        continue
                    out.append(
                        (
                            percentile_normalize_chw(np.transpose(ihc_rgb, (2, 0, 1))),
                            percentile_normalize(dapi_gray),
                        )
                    )
        return out

    train_pairs = _load_pq(dl.get("bc_train_parquets", []) + dl.get("train_parquets", []), limit=1000)
    eval_pairs = _load_pq([dl["bc_validation_parquet"]] if dl.get("bc_validation_parquet") else [], limit=100)
    if not train_pairs:
        raise RuntimeError("No paired DeepLIIF (ihc -> dapi) training parquets discovered.")

    model = MobileUNetV2(in_channels=3, out_channels=1, widths=(24, 48, 88, 128, 176), head_mode="sigmoid").to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{model_id}] device={device} params={n_params:,} train={len(train_pairs)} eval={len(eval_pairs)}", flush=True)

    ds = VirtualDapiDataset(train_pairs, crop_size=256, steps_per_epoch=args.samples_per_epoch, seed=args.seed)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=(device.type == "cuda"), drop_last=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_r = -1.0
    best_metrics: dict[str, Any] = {}
    best_preview: tuple[np.ndarray, np.ndarray] | None = None
    best_ckpt = out_dir / "best.pt"
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ds.base_seed = args.seed + epoch * 100003
        run_loss = 0.0
        steps = 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                p = model(x)
            p = p.float()
            l1 = F.l1_loss(p, y)
            ssim = _ssim_loss(p, y)
            # Gradient-edge loss preserves sharp nuclear outlines
            gx_p, gy_p = p[:, :, :, 1:] - p[:, :, :, :-1], p[:, :, 1:, :] - p[:, :, :-1, :]
            gx_y, gy_y = y[:, :, :, 1:] - y[:, :, :, :-1], y[:, :, 1:, :] - y[:, :, :-1, :]
            edge = F.l1_loss(gx_p, gx_y) + F.l1_loss(gy_p, gy_y)
            loss = l1 + 0.4 * ssim + 0.5 * edge
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            run_loss += float(loss.item())
            steps += 1
        sched.step()

        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            model.eval()
            psnrs, rs = [], []
            prev = None
            with torch.no_grad():
                for rgb, dapi in eval_pairs:
                    pred = predict_padded_16(model, rgb, device)[0]
                    mse = float(np.mean((pred - dapi) ** 2))
                    psnr = 10.0 * math.log10(1.0 / max(mse, 1e-8))
                    r_val = float(np.corrcoef(pred.ravel(), dapi.ravel())[0, 1]) if pred.std() > 1e-6 else 0.0
                    psnrs.append(psnr)
                    rs.append(r_val)
                    if prev is None:
                        prev = (np.transpose(rgb, (1, 2, 0)), pred)
            m = {
                "deepliif_bc_val_psnr_db": round(float(np.mean(psnrs)) if psnrs else 0.0, 3),
                "deepliif_bc_val_pearson_r": round(float(np.mean(rs)) if rs else 0.0, 4),
                "deepliif_bc_val_n": len(eval_pairs),
                "primary_score": round(float(np.mean(rs)) if rs else 0.0, 4),
            }
            print(f"[{model_id}] epoch={epoch}/{args.epochs} elapsed={time.time()-t0:.0f}s loss={run_loss/max(steps,1):.4f} eval={json.dumps(m)}", flush=True)
            if m["primary_score"] >= best_r:
                best_r = m["primary_score"]
                best_metrics = m
                best_preview = prev
                torch.save({"state_dict": model.state_dict(), "metrics": m}, best_ckpt)

    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    export_info = export_and_package(
        model=model.eval().cpu(),
        model_id=model_id,
        name="Pixelogy Virtual DAPI 2D",
        out_dir=out_dir,
        dummy_shape=(1, 3, 256, 256),
        decoder_task="image_to_image_2d",
        tasks=["virtual_staining_dapi_2d"],
        training_datasets=["DeepLIIF_bc_train_CC_BY_4.0", "DeepLIIF_train_CC_BY_4.0"],
        notes="Translates brightfield/IHC RGB tiles into virtual DAPI nuclear fluorescence intensity maps [0, 1].",
        metrics=best_metrics,
    )
    if best_preview is not None:
        save_heatmap_preview_pair(best_preview[0], best_preview[1], out_dir, crop_size=256, tint_rgb=(56, 189, 248))
    (out_dir / "metrics.json").write_text(json.dumps({"model_id": model_id, "params": n_params, "best_metrics": best_metrics, "export": export_info}, indent=2) + "\n")
    return 0


# ---------------------------------------------------------------------------
# 4. Western Blot & DNA Gel Band Instance Segmentation (`pixelogy-gel-bands-2d`)
# ---------------------------------------------------------------------------


def generate_synthetic_gel_image(
    h: int,
    w: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Physics-based Western blot (dark-on-light) & agarose DNA gel (light-on-dark) generator:
      - Curved/smiling lanes, uneven background gradients, vertical smears
      - Faint, crisp, saturated, and closely spaced doublet/merged bands
      - Returns (img_norm, fg_mask, boundary_mask, instance_labels)
    """
    n_lanes = int(rng.integers(5, 13))
    margin_x = int(rng.uniform(0.06, 0.12) * w)
    lane_pitch = (w - 2 * margin_x) / float(n_lanes)
    lane_width = lane_pitch * float(rng.uniform(0.50, 0.76))

    # Global smiling/frowning gel warp y_shift(x)
    smile_amp = float(rng.uniform(-14.0, 14.0))
    tilt_amp = float(rng.uniform(-8.0, 8.0))
    xx_1d = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    y_warp = smile_amp * (xx_1d**2 - 0.5) + tilt_amp * xx_1d

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    signal = np.zeros((h, w), dtype=np.float32)
    labels = np.zeros((h, w), dtype=np.int32)
    next_id = 1

    for li in range(n_lanes):
        cx = margin_x + (li + 0.5) * lane_pitch + float(rng.uniform(-0.08, 0.08) * lane_pitch)
        # Optional faint vertical lane smear
        if rng.random() < 0.45:
            smear_amp = float(rng.uniform(0.03, 0.12))
            smear_profile = np.exp(-0.5 * ((xx - cx) / (0.45 * lane_width)) ** 2)
            signal += smear_amp * smear_profile * np.linspace(0.3, 1.0, h, dtype=np.float32)[:, None]

        # Place 2-9 bands per lane including closely spaced doublets
        n_bands = int(rng.integers(2, 9))
        band_ys = sorted(rng.uniform(0.08 * h, 0.90 * h, size=n_bands).tolist())
        # Inject occasional doublet (6-11 px spacing)
        if rng.random() < 0.55 and band_ys:
            by0 = band_ys[int(rng.integers(0, len(band_ys)))]
            by1 = by0 + float(rng.uniform(6.5, 11.5))
            if by1 < 0.94 * h:
                band_ys.append(by1)
                band_ys.sort()

        placed_ys: list[float] = []
        for by in band_ys:
            if any(abs(by - py) < 5.5 for py in placed_ys):
                continue
            placed_ys.append(by)
            bh = float(rng.uniform(2.2, 6.0))
            bw = lane_width * float(rng.uniform(0.75, 1.12))
            amp = float(rng.uniform(0.22, 1.05))
            # Super-Gaussian horizontal shape (flat-top gel band) + Gaussian vertical profile
            local_y = yy - (by + y_warp[None, :])
            local_x = (xx - cx) / max(0.5 * bw, 2.0)
            prof_x = np.exp(-0.5 * np.power(np.abs(local_x), float(rng.uniform(2.4, 5.0))))
            prof_y = np.exp(-0.5 * (local_y / bh) ** 2)
            band_val = amp * prof_x * prof_y
            signal = np.maximum(signal, band_val)

            bmask = (prof_x >= 0.42) & (prof_y >= 0.42)
            # Keep distinct non-overlapping label masks for closely spaced doublets
            write = bmask & (labels == 0)
            if write.sum() >= 15:
                labels[write] = next_id
                next_id += 1

    # Optical blur + uneven background gradient + blot/gel polarity
    signal = ndi.gaussian_filter(signal, sigma=(float(rng.uniform(0.5, 1.4)), float(rng.uniform(0.6, 1.8))))
    bg_grad = (
        float(rng.uniform(0.05, 0.20))
        + float(rng.uniform(-0.08, 0.08)) * (yy / h - 0.5)
        + float(rng.uniform(-0.08, 0.08)) * (xx / w - 0.5)
    )
    img = bg_grad + signal
    img += rng.normal(0.0, float(rng.uniform(0.015, 0.065)), size=(h, w)).astype(np.float32)

    # 50% Western blot (dark bands on light membrane), 50% fluorescence DNA gel (bright bands on dark)
    if rng.random() < 0.5:
        img = 1.0 - percentile_normalize(img)
    else:
        img = percentile_normalize(img)

    fg = (labels > 0).astype(np.float32)
    bnd = np.zeros((h, w), dtype=np.bool_)
    bnd[1:, :] |= (labels[1:, :] > 0) & (labels[1:, :] != labels[:-1, :])
    bnd[:-1, :] |= (labels[:-1, :] > 0) & (labels[:-1, :] != labels[1:, :])
    bnd[:, 1:] |= (labels[:, 1:] > 0) & (labels[:, 1:] != labels[:, :-1])
    bnd[:, :-1] |= (labels[:, :-1] > 0) & (labels[:, :-1] != labels[:, 1:])
    return img.astype(np.float32), fg, bnd.astype(np.float32), labels


class GelBandsDataset(Dataset):
    def __init__(self, steps_per_epoch: int = 1024, seed: int = 42) -> None:
        self.steps_per_epoch = steps_per_epoch
        self.base_seed = seed

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.base_seed + idx * 8191 + random.randrange(1 << 20))
        img, fg, bnd, _ = generate_synthetic_gel_image(256, 256, rng)
        return (
            torch.from_numpy(img[None, ...]),
            torch.from_numpy(fg[None, ...]),
            torch.from_numpy(bnd[None, ...]),
        )


def _decode_boundary_watershed_2d(fg_p: np.ndarray, bnd_p: np.ndarray, min_area: int = 15) -> np.ndarray:
    fg_mask = fg_p >= 0.5
    if not np.any(fg_mask):
        return np.zeros(fg_p.shape, dtype=np.int32)
    interior = (fg_p * np.clip(1.0 - 0.9 * bnd_p, 0.0, 1.0)) >= 0.45
    markers, n = ndi.label(interior)
    if n == 0:
        markers, n = ndi.label(fg_mask)
    labels = watershed(bnd_p - 0.4 * fg_p, markers=markers, mask=fg_mask).astype(np.int32)
    counts = np.bincount(labels.ravel())
    keep = np.zeros_like(counts, dtype=np.int32)
    nid = 1
    for cid in range(1, counts.size):
        if counts[cid] >= min_area:
            keep[cid] = nid
            nid += 1
    return keep[labels]


def train_gel_bands_2d(args: argparse.Namespace, device: torch.device) -> int:
    model_id = "pixelogy-gel-bands-2d"
    out_dir = args.out_dir / model_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # Deterministic held-out synthetic gel benchmark (separate seed domain)
    eval_rng = np.random.default_rng(999991)
    eval_suite = [generate_synthetic_gel_image(256, 256, eval_rng) for _ in range(40)]

    model = MobileUNetV2(in_channels=1, out_channels=2, widths=(24, 48, 88, 128, 176), head_mode="sigmoid").to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{model_id}] device={device} params={n_params:,} eval_suite={len(eval_suite)}", flush=True)

    ds = GelBandsDataset(steps_per_epoch=args.samples_per_epoch, seed=args.seed)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=(device.type == "cuda"), drop_last=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_f1 = -1.0
    best_metrics: dict[str, Any] = {}
    best_preview: tuple[np.ndarray, np.ndarray] | None = None
    best_ckpt = out_dir / "best.pt"
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ds.base_seed = args.seed + epoch * 100003
        run_loss = 0.0
        steps = 0
        for x, fg_t, bnd_t in loader:
            x = x.to(device, non_blocking=True)
            fg_t = fg_t.to(device, non_blocking=True)
            bnd_t = bnd_t.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                p = model(x)
            p = p.float().clamp(1e-6, 1.0 - 1e-6)
            pf, pb = p[:, 0:1], p[:, 1:2]
            bce_f = -(fg_t * torch.log(pf) + (1.0 - fg_t) * torch.log(1.0 - pf)).mean()
            dice_f = 1.0 - (2.0 * (pf * fg_t).sum() + 1.0) / (pf.sum() + fg_t.sum() + 1.0)
            w_b = 1.0 + 4.0 * bnd_t
            bce_b = -(w_b * (bnd_t * torch.log(pb) + (1.0 - bnd_t) * torch.log(1.0 - pb))).mean()
            dice_b = 1.0 - (2.0 * (pb * bnd_t).sum() + 1.0) / (pb.sum() + bnd_t.sum() + 1.0)
            loss = bce_f + dice_f + 1.5 * (bce_b + dice_b)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            run_loss += float(loss.item())
            steps += 1
        sched.step()

        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            model.eval()
            f1s, cnt_errs = [], []
            prev = None
            with torch.no_grad():
                for img, _, _, gt_lbl in eval_suite:
                    out = model(torch.from_numpy(img[None, None, ...]).to(device))[0].cpu().numpy()
                    pred = _decode_boundary_watershed_2d(out[0], out[1])
                    res = compute_instance_ap50_f1(gt_lbl, pred)
                    f1s.append(res["f1_50"])
                    cnt_errs.append(abs(int(pred.max()) - int(gt_lbl.max())))
                    if prev is None:
                        prev = (img, pred)
            m = {
                "synthetic_gel_eval_f1_50": round(float(np.mean(f1s)), 4),
                "synthetic_gel_band_count_mae": round(float(np.mean(cnt_errs)), 3),
                "synthetic_gel_eval_n": len(eval_suite),
                "primary_score": round(float(np.mean(f1s)), 4),
            }
            print(f"[{model_id}] epoch={epoch}/{args.epochs} elapsed={time.time()-t0:.0f}s loss={run_loss/max(steps,1):.4f} eval={json.dumps(m)}", flush=True)
            if m["primary_score"] >= best_f1:
                best_f1 = m["primary_score"]
                best_metrics = m
                best_preview = prev
                torch.save({"state_dict": model.state_dict(), "metrics": m}, best_ckpt)

    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    export_info = export_and_package(
        model=model.eval().cpu(),
        model_id=model_id,
        name="Pixelogy Western Blot & Gel Bands 2D",
        out_dir=out_dir,
        dummy_shape=(1, 1, 256, 256),
        decoder_task="boundary_watershed_2d",
        tasks=["gel_band_segmentation_2d", "western_blot_densitometry"],
        training_datasets=["Physics_Synthetic_Western_Blot_DNA_Gel_MIT"],
        notes="Outputs [band_fg_prob, band_boundary_prob] matching Pixelogy boundary_watershed_2d across dark-on-light blots and bright-on-dark gels.",
        metrics=best_metrics,
    )
    if best_preview is not None:
        save_instance_preview_pair(best_preview[0], best_preview[1], out_dir)
    (out_dir / "metrics.json").write_text(json.dumps({"model_id": model_id, "params": n_params, "best_metrics": best_metrics, "export": export_info}, indent=2) + "\n")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Pixelogy 2D Specialist Models (MIT).")
    parser.add_argument(
        "--model",
        choices=["cells_2d_dual", "scratch_2d", "virtual_dapi_2d", "gel_bands_2d"],
        required=True,
    )
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("PIXELOGY_DATA_ROOT", "./data")))
    parser.add_argument("--out-dir", type=Path, default=Path(os.environ.get("PIXELOGY_OUT_DIR", "./outputs")))
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--samples-per-epoch", type=int, default=768)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.model == "gel_bands_2d":
        return train_gel_bands_2d(args, device)

    manifest, _ = build_all_splits(args.data_root, args.out_dir / f"splits_{args.model}")
    if args.model == "cells_2d_dual":
        return train_cells_2d_dual(args, manifest, device)
    if args.model == "scratch_2d":
        return train_scratch_2d(args, manifest, device)
    if args.model == "virtual_dapi_2d":
        return train_virtual_dapi_2d(args, manifest, device)
    raise ValueError(f"Unsupported specialist model: {args.model}")


if __name__ == "__main__":
    raise SystemExit(main())
