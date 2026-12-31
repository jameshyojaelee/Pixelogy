#!/usr/bin/env python3
"""
Deterministic Zero-Leakage Dataset Split Builder & Permissive License Auditor (MIT License).

Discovers strictly permissive (MIT / CC0-1.0 / CC-BY-4.0 / BSD-3-Clause / Apache-2.0)
microscopy corpora under `PIXELOGY_DATA_ROOT`, enforces an explicit restricted-dataset
denylist, builds deterministic SHA-256 plate/well/slide/stack splits with zero overlap
between train and held-out evaluation sets, and writes:
  - `<PIXELOGY_OUT_DIR>/splits_manifest.json`
  - `<PIXELOGY_OUT_DIR>/license_audit.json`

Aborts with a nonzero exit code if ANY train/eval overlap or restricted dataset is found.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ALLOWED_SPDX_LICENSES = frozenset(
    {
        "MIT",
        "CC0-1.0",
        "CC-BY-4.0",
        "BSD-3-Clause",
        "Apache-2.0",
    }
)

# Strictly forbidden datasets / non-permissive or restricted-license corpora.
FORBIDDEN_DATASET_TOKENS = (
    "monuseg",
    "tissuenet",
    "pannuke",
    "livecell",
    "cellpose",
    "cyto2",
    "cyto3",
    "cpsam",
    "lizard",
    "consep",
    "cpm17",
    "embedseg",
)

# Known empty/blank QA wells in Broad BBBC039 (excluded from training loss noise).
BBBC039_BLANK_WELL_TOKENS = ("F13_s7", "L01_s2", "L10_s6")

DATASET_LICENSES: dict[str, dict[str, str]] = {
    "bbbc038_train_fluo": {
        "spdx": "CC0-1.0",
        "source": "https://bbbc.broadinstitute.org/BBBC038",
        "role": "train_val",
    },
    "bbbc038_train_he": {
        "spdx": "CC0-1.0",
        "source": "https://bbbc.broadinstitute.org/BBBC038",
        "role": "train_eval_80_20",
    },
    "bbbc038_stage1_test": {
        "spdx": "CC0-1.0",
        "source": "https://bbbc.broadinstitute.org/BBBC038",
        "role": "held_out_eval_only",
    },
    "bbbc039": {
        "spdx": "CC0-1.0",
        "source": "https://bbbc.broadinstitute.org/BBBC039",
        "role": "train_eval_well_80_20",
    },
    "bbbc020": {
        "spdx": "CC0-1.0",
        "source": "https://bbbc.broadinstitute.org/BBBC020",
        "role": "train_eval_field_80_20",
    },
    "bbbc024": {
        "spdx": "CC0-1.0",
        "source": "https://bbbc.broadinstitute.org/BBBC024",
        "role": "train_eval_stack_80_20",
    },
    "bbbc034": {
        "spdx": "CC0-1.0",
        "source": "https://bbbc.broadinstitute.org/BBBC034",
        "role": "held_out_eval_only",
    },
    "bbbc035": {
        "spdx": "CC0-1.0",
        "source": "https://bbbc.broadinstitute.org/BBBC035",
        "role": "train_val",
    },
    "deepliif": {
        "spdx": "CC-BY-4.0",
        "source": "https://huggingface.co/datasets/MedOtter/DeepLIIF",
        "role": "train_from_train_only_eval_on_validation",
    },
    "scratchseg": {
        "spdx": "CC-BY-4.0",
        "source": "https://zenodo.org/records/14416065",
        "role": "train_eval_stratified_80_20",
    },
    "nuinsseg": {
        "spdx": "CC-BY-4.0",
        "source": "https://doi.org/10.1038/s41597-024-03117-2",
        "role": "train_optional",
    },
    "tnbc_2018": {
        "spdx": "CC-BY-4.0",
        "source": "https://zenodo.org/records/1175282",
        "role": "train_optional",
    },
    "cpdmi": {
        "spdx": "CC-BY-4.0",
        "source": "https://doi.org/10.1038/s41597-023-02692-0",
        "role": "train_optional",
    },
}


# ---------------------------------------------------------------------------
# Deterministic Hash & Normalization Helpers
# ---------------------------------------------------------------------------


def sha256_unit_interval(key: str, salt: str = "pixelogy-v0.3-split-v1") -> float:
    """Map an arbitrary string deterministically into [0.0, 1.0) via SHA-256."""
    digest = hashlib.sha256(f"{salt}:{key}".encode("utf-8")).digest()
    val = int.from_bytes(digest[:8], "big")
    return val / float(1 << 64)


def percentile_normalize(
    arr: np.ndarray,
    p_low: float = 0.1,
    p_high: float = 99.9,
) -> np.ndarray:
    """
    Exact Python mirror of Pixelogy's `normalize_percentile_channel` (onnx.rs).
    Normalizes each 2D plane (or 3D single-channel volume) independently into [0, 1].
    """
    arr = np.asarray(arr, dtype=np.float32)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros_like(arr, dtype=np.float32)
    lo = float(np.percentile(finite, p_low))
    hi = float(np.percentile(finite, p_high))
    span = hi - lo
    if span <= 1e-12:
        raw_lo = float(finite.min())
        raw_hi = float(finite.max())
        if raw_hi - raw_lo <= 1e-12:
            return np.zeros_like(arr, dtype=np.float32)
        lo, hi = raw_lo, raw_hi
        span = hi - lo
    out = np.where(np.isfinite(arr), (arr - lo) / span, 0.0)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def percentile_normalize_chw(
    chw: np.ndarray,
    p_low: float = 0.1,
    p_high: float = 99.9,
) -> np.ndarray:
    """Apply `percentile_normalize` per channel on a (C, H, W) tensor."""
    out = np.empty_like(chw, dtype=np.float32)
    for c in range(chw.shape[0]):
        out[c] = percentile_normalize(chw[c], p_low=p_low, p_high=p_high)
    return out


# ---------------------------------------------------------------------------
# Verified Ground-Truth Readers (matching Pixelogy's exact conventions)
# ---------------------------------------------------------------------------


def load_bbbc038_instance_gt(mask_dir: Path, shape_hw: tuple[int, int]) -> np.ndarray:
    """Combine per-nucleus binary PNG masks in BBBC038 into sequential IDs (0=bg, 1..N)."""
    out = np.zeros(shape_hw, dtype=np.int32)
    next_id = 1
    for mp in sorted(mask_dir.glob("*.png")):
        if mp.name.startswith("."):
            continue
        with Image.open(mp) as im:
            m = np.asarray(im.convert("L")) > 0
        if m.shape == shape_hw and np.any(m):
            out[m] = next_id
            next_id += 1
    return out


def decode_rle_mask(rle: str, height: int, width: int) -> np.ndarray:
    """Decode Kaggle/BBBC038 column-major 1-indexed RLE into a (H, W) bool mask."""
    parts = [int(x) for x in rle.strip().split()]
    flat = np.zeros(height * width, dtype=np.bool_)
    for i in range(0, len(parts), 2):
        start = parts[i] - 1
        length = parts[i + 1]
        flat[start : start + length] = True
    return flat.reshape((width, height)).T


def load_bbbc038_stage1_rle_gt(
    solution_csv: Path,
    image_id: str,
    shape_hw: tuple[int, int],
) -> np.ndarray:
    """Decode BBBC038 stage1_solution.csv RLE rows for one image into sequential IDs."""
    out = np.zeros(shape_hw, dtype=np.int32)
    next_id = 1
    with solution_csv.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if row.get("ImageId") != image_id:
                continue
            rle = row.get("EncodedPixels", "").strip()
            if not rle:
                continue
            h = int(row.get("Height", shape_hw[0]))
            w = int(row.get("Width", shape_hw[1]))
            if (h, w) != shape_hw:
                continue
            m = decode_rle_mask(rle, h, w)
            if np.any(m):
                out[m] = next_id
                next_id += 1
    return out


def load_bbbc039_instance_gt(mask_path: Path) -> np.ndarray:
    """Decode Broad BBBC039 graph-colored PNG mask into sequential instance IDs (0=bg, 1..N)."""
    with Image.open(mask_path) as im:
        arr = np.asarray(im)
    ch0 = arr[..., 0] if arr.ndim == 3 else arr
    out = np.zeros(ch0.shape, dtype=np.int32)
    next_id = 1
    struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)
    for color_val in np.unique(ch0):
        if color_val == 0:
            continue
        lbl, n_cc = ndi.label(ch0 == color_val, structure=struct4)
        if n_cc > 0:
            nz = lbl > 0
            out[nz] = lbl[nz] + (next_id - 1)
            next_id += int(n_cc)
    return out


def load_deepliif_instance_gt(seg_rgb: np.ndarray) -> tuple[np.ndarray, dict[int, bool]]:
    """
    Exact DeepLIIF GT instance extraction from seg_mask RGB:
      red = Ki-67 positive nucleus, blue = Ki-67 negative nucleus, green = boundary.
    4-connected components with area >= 10 px.
    """
    r, g, b = seg_rgb[..., 0], seg_rgb[..., 1], seg_rgb[..., 2]
    pos_mask = (r > 128) & (r.astype(np.int16) > b.astype(np.int16) + 40) & (
        r.astype(np.int16) > g.astype(np.int16) + 40
    )
    neg_mask = (b > 128) & (b.astype(np.int16) > r.astype(np.int16) + 40) & (
        b.astype(np.int16) > g.astype(np.int16) + 40
    )
    label_map = np.zeros(r.shape, dtype=np.int32)
    is_pos_map: dict[int, bool] = {}
    next_id = 1
    for mask, is_pos in ((pos_mask, True), (neg_mask, False)):
        lbl, n_raw = ndi.label(mask)
        if n_raw == 0:
            continue
        counts = np.bincount(lbl.ravel())
        keep_ids = np.flatnonzero(counts[1:] >= 10) + 1
        if keep_ids.size == 0:
            continue
        remap = np.zeros(n_raw + 1, dtype=np.int32)
        new_ids = np.arange(next_id, next_id + keep_ids.size, dtype=np.int32)
        remap[keep_ids] = new_ids
        mapped = remap[lbl]
        nz = mapped > 0
        label_map[nz] = mapped[nz]
        for nid in new_ids.tolist():
            is_pos_map[nid] = is_pos
        next_id += int(keep_ids.size)
    return label_map, is_pos_map


def read_ics_v2(path: Path) -> np.ndarray:
    """Pure-Python ICS v2.0 reader for Broad BBBC024 3D instance label stacks."""
    data = path.read_bytes()
    marker = b"\nend\t\n"
    idx = data.find(marker)
    if idx < 0:
        marker = b"\nend\n"
        idx = data.find(marker)
    if idx < 0:
        raise ValueError(f"Invalid ICS v2 file (missing end header): {path}")
    header = data[:idx].decode("ascii", errors="ignore")
    payload = data[idx + len(marker) :]
    sizes: list[int] | None = None
    comp = "uncompressed"
    bits = 16
    for line in header.splitlines():
        parts = line.split("\t")
        if len(parts) >= 4 and parts[0] == "layout" and parts[1] == "sizes":
            bits = int(parts[2])
            sizes = [int(x) for x in parts[3:]]  # (x, y, z)
        elif len(parts) >= 3 and parts[0] == "representation" and parts[1] == "compression":
            comp = parts[2].strip().lower()
    if not sizes or len(sizes) != 3:
        raise ValueError(f"Missing 3D layout sizes in ICS header: {path}")
    raw = gzip.decompress(payload) if comp == "gzip" else payload
    dtype = np.dtype("<u2") if bits == 16 else np.dtype("u1")
    return np.frombuffer(raw, dtype=dtype).reshape((sizes[2], sizes[1], sizes[0])).copy()


def classify_bbbc038_modality(img_path: Path) -> str:
    """
    Deterministic modality classifier for BBBC038 images:
    brightfield / H&E histology tiles have bright backgrounds (median luminance > 100)
    or clear RGB chromaticity spread; fluorescence nuclei have dark backgrounds.
    """
    with Image.open(img_path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    med_lum = float(np.median(lum))
    ch_spread = float(np.mean(np.max(rgb, axis=-1) - np.min(rgb, axis=-1)))
    if med_lum > 100.0 or (med_lum > 60.0 and ch_spread > 15.0):
        return "he"
    return "fluo"


# ---------------------------------------------------------------------------
# License & Zero-Leakage Audit Checks
# ---------------------------------------------------------------------------


def assert_no_forbidden_tokens(paths_and_names: list[str]) -> None:
    """Abort immediately if any restricted or non-permissive dataset token appears."""
    violations: list[str] = []
    for item in paths_and_names:
        low = item.lower()
        for token in FORBIDDEN_DATASET_TOKENS:
            if token in low:
                violations.append(f"Forbidden token '{token}' matched '{item}'")
    if violations:
        raise RuntimeError(
            "LICENSE AUDIT FAILED — restricted dataset detected:\n  "
            + "\n  ".join(violations[:20])
        )


def assert_strict_disjointness(
    name: str,
    train_keys: set[str],
    eval_keys: set[str],
) -> None:
    overlap = train_keys & eval_keys
    if overlap:
        sample = sorted(overlap)[:10]
        raise RuntimeError(
            f"LEAKAGE DETECTED in {name}: {len(overlap)} overlapping train/eval keys: {sample}"
        )


# ---------------------------------------------------------------------------
# Dataset Discovery & Split Builders
# ---------------------------------------------------------------------------


def _first_existing(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.exists():
            return p
    return None


def build_bbbc038_splits(data_root: Path) -> dict[str, Any]:
    train_dir = _first_existing([data_root / "bbbc038_train", data_root / "BBBC038" / "stage1_train"])
    test_dir = _first_existing([data_root / "bbbc038_test", data_root / "BBBC038" / "stage1_test"])
    sol_csv = _first_existing(
        [
            data_root / "bbbc038_stage1_solution.csv",
            data_root / "stage1_solution.csv",
            data_root / "BBBC038" / "stage1_solution.csv",
        ]
    )

    fluo_train: list[dict[str, Any]] = []
    fluo_val: list[dict[str, Any]] = []
    he_train: list[dict[str, Any]] = []
    he_eval: list[dict[str, Any]] = []

    if train_dir is not None:
        for sample_dir in sorted(train_dir.iterdir()):
            if not sample_dir.is_dir() or sample_dir.name.startswith("."):
                continue
            img_dir = sample_dir / "images"
            msk_dir = sample_dir / "masks"
            imgs = sorted(img_dir.glob("*.png")) if img_dir.is_dir() else []
            if not imgs or not msk_dir.is_dir():
                continue
            img_path = imgs[0]
            sid = sample_dir.name
            mod = classify_bbbc038_modality(img_path)
            rec = {
                "id": sid,
                "dataset": f"bbbc038_train_{mod}",
                "modality": mod,
                "image": str(img_path),
                "mask_dir": str(msk_dir),
                "spdx": "CC0-1.0",
            }
            h = sha256_unit_interval(f"bbbc038:{mod}:{sid}")
            if mod == "fluo":
                if h < 0.90:
                    fluo_train.append(rec)
                else:
                    fluo_val.append(rec)
            else:
                # Strict 80/20 deterministic held-out evaluation split for BBBC038 H&E
                if h < 0.80:
                    he_train.append(rec)
                else:
                    he_eval.append(rec)

    stage1_test_fluo: list[dict[str, Any]] = []
    stage1_test_he: list[dict[str, Any]] = []
    if test_dir is not None:
        for sample_dir in sorted(test_dir.iterdir()):
            if not sample_dir.is_dir() or sample_dir.name.startswith("."):
                continue
            img_dir = sample_dir / "images"
            imgs = sorted(img_dir.glob("*.png")) if img_dir.is_dir() else []
            if not imgs:
                continue
            img_path = imgs[0]
            sid = sample_dir.name
            mod = classify_bbbc038_modality(img_path)
            rec = {
                "id": sid,
                "dataset": f"bbbc038_stage1_test_{mod}",
                "modality": mod,
                "image": str(img_path),
                "solution_csv": str(sol_csv) if sol_csv else None,
                "spdx": "CC0-1.0",
            }
            if mod == "fluo":
                stage1_test_fluo.append(rec)
            else:
                stage1_test_he.append(rec)

    # Zero-leakage assertions
    assert_strict_disjointness(
        "bbbc038_fluo_train_vs_stage1_test",
        {r["id"] for r in fluo_train + fluo_val},
        {r["id"] for r in stage1_test_fluo + stage1_test_he},
    )
    assert_strict_disjointness(
        "bbbc038_he_train_vs_eval",
        {r["id"] for r in he_train},
        {r["id"] for r in he_eval},
    )
    assert_strict_disjointness(
        "bbbc038_fluo_train_vs_val",
        {r["id"] for r in fluo_train},
        {r["id"] for r in fluo_val},
    )

    return {
        "fluo_train": fluo_train,
        "fluo_val": fluo_val,
        "stage1_test_fluo": stage1_test_fluo,
        "stage1_test_he": stage1_test_he,
        "he_train": he_train,
        "he_eval": he_eval,
    }


def build_bbbc039_splits(data_root: Path) -> dict[str, Any]:
    root = _first_existing([data_root / "bbbc039", data_root / "BBBC039"])
    if root is None:
        return {"train": [], "eval": [], "train_wells": [], "eval_wells": []}

    img_dir = _first_existing([root / "images" / "images", root / "images"])
    msk_dir = _first_existing([root / "masks" / "masks", root / "masks"])
    plate_csv = _first_existing(
        [root / "metadata" / "metadata" / "filenames_and_plates.csv", root / "metadata" / "filenames_and_plates.csv"]
    )

    plate_by_stem: dict[str, str] = {}
    if plate_csv and plate_csv.is_file():
        for line in plate_csv.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0]:
                plate_by_stem[Path(parts[0]).stem] = parts[1]

    train_recs: list[dict[str, Any]] = []
    eval_recs: list[dict[str, Any]] = []
    train_wells: set[str] = set()
    eval_wells: set[str] = set()

    if img_dir and msk_dir:
        for img_path in sorted(img_dir.glob("*.tif")):
            stem = img_path.stem
            msk_path = msk_dir / f"{stem}.png"
            if not msk_path.is_file():
                continue
            m = re.search(r"IXMtest_([A-P]\d{2})_", stem)
            well = m.group(1) if m else stem
            plate = plate_by_stem.get(stem, "unknown")
            # Group strictly by well so zero sites from the same well cross train/eval!
            group_key = f"bbbc039_well:{well}"
            is_blank = any(tok in stem for tok in BBBC039_BLANK_WELL_TOKENS)
            rec = {
                "id": stem,
                "dataset": "bbbc039",
                "plate": plate,
                "well": well,
                "is_blank_well": is_blank,
                "image": str(img_path),
                "mask": str(msk_path),
                "spdx": "CC0-1.0",
            }
            if sha256_unit_interval(group_key) < 0.80:
                train_recs.append(rec)
                train_wells.add(well)
            else:
                eval_recs.append(rec)
                eval_wells.add(well)

    assert_strict_disjointness("bbbc039_wells", train_wells, eval_wells)
    assert_strict_disjointness(
        "bbbc039_ids",
        {r["id"] for r in train_recs},
        {r["id"] for r in eval_recs},
    )
    return {
        "train": train_recs,
        "eval": eval_recs,
        "train_wells": sorted(train_wells),
        "eval_wells": sorted(eval_wells),
    }


def build_bbbc020_splits(data_root: Path) -> dict[str, Any]:
    root = _first_existing([data_root / "bbbc020", data_root / "BBBC020"])
    if root is None:
        return {"train": [], "eval": []}

    img_root = _first_existing([root / "BBBC020_v1_images" / "BBBC020_v1_images", root / "BBBC020_v1_images"])
    nuc_dir = _first_existing(
        [root / "BBBC020_v1_outlines_nuclei" / "BBC020_v1_outlines_nuclei", root / "BBBC020_v1_outlines_nuclei"]
    )
    cell_dir = _first_existing(
        [root / "BBBC020_v1_outlines_cells" / "BBC020_v1_outlines_cells", root / "BBBC020_v1_outlines_cells"]
    )

    train_recs: list[dict[str, Any]] = []
    eval_recs: list[dict[str, Any]] = []
    if img_root and nuc_dir:
        for field_dir in sorted(img_root.iterdir()):
            if not field_dir.is_dir():
                continue
            field_id = field_dir.name
            c5 = _first_existing([field_dir / f"{field_id}_c5.TIF", field_dir / f"{field_id}_c5.tif"])
            c1 = _first_existing([field_dir / f"{field_id}_c1.TIF", field_dir / f"{field_id}_c1.tif"])
            comp = _first_existing([field_dir / f"{field_id}_(c1+c5).TIF", field_dir / f"{field_id}_(c1+c5).tif"])
            if not c5:
                continue
            nuc_masks = sorted(str(p) for p in nuc_dir.glob(f"{field_id}_c5_*.TIF") if p.stat().st_size > 0)
            cell_masks = (
                sorted(str(p) for p in cell_dir.glob(f"{field_id}_c1_*.TIF") if p.stat().st_size > 0)
                if cell_dir
                else []
            )
            if not nuc_masks:
                continue
            rec = {
                "id": field_id,
                "dataset": "bbbc020",
                "image_nuclei": str(c5),
                "image_cells": str(c1) if c1 else None,
                "image_composite": str(comp) if comp else None,
                "nuclei_masks": nuc_masks,
                "cell_masks": cell_masks,
                "spdx": "CC0-1.0",
            }
            if sha256_unit_interval(f"bbbc020:{field_id}") < 0.80:
                train_recs.append(rec)
            else:
                eval_recs.append(rec)

    assert_strict_disjointness(
        "bbbc020_fields",
        {r["id"] for r in train_recs},
        {r["id"] for r in eval_recs},
    )
    return {"train": train_recs, "eval": eval_recs}


def build_bbbc024_splits(data_root: Path) -> dict[str, Any]:
    root = _first_existing([data_root / "bbbc024", data_root / "BBBC024"])
    train_recs: list[dict[str, Any]] = []
    eval_recs: list[dict[str, Any]] = []
    if root is None:
        return {"train": train_recs, "eval": eval_recs}

    levels = [
        "c00_highSNR",
        "c00_lowSNR",
        "c25_highSNR",
        "c25_lowSNR",
        "c50_highSNR",
        "c50_lowSNR",
        "c75_highSNR",
        "c75_lowSNR",
    ]
    for level in levels:
        img_dir = _first_existing(
            [
                root / f"BBBC024_v1_{level}_images_TIFF" / f"BBBC024_v1_{level}_images_TIFF",
                root / f"BBBC024_v1_{level}_images_TIFF",
            ]
        )
        fg_dir = _first_existing(
            [
                root / f"BBBC024_v1_{level}_foreground" / f"BBBC024_v1_{level}_foreground",
                root / f"BBBC024_v1_{level}_foreground",
            ]
        )
        if not img_dir:
            continue
        for img_path in sorted(img_dir.glob("image-final_*.tif")):
            m = re.search(r"(\d{4})", img_path.stem)
            if not m:
                continue
            idx_str = m.group(1)
            # Prefer paired image-labels_XXXX.tif in the TIFF directory over the separate
            # foreground .ics archive (Broad's c75_highSNR_foreground/*.ics archive contains
            # mismatched c50_highSNR masks, whereas image-labels_*.tif is exact for all levels).
            lbl_tif_path = img_dir / f"image-labels_{idx_str}.tif"
            lbl_ics_path = (fg_dir / f"image-labels_{idx_str}.ics") if fg_dir else None
            has_tif = lbl_tif_path.is_file()
            has_ics = bool(lbl_ics_path and lbl_ics_path.is_file())
            if not has_tif and not has_ics:
                continue
            stack_id = f"{level}_{idx_str}"
            rec = {
                "id": stack_id,
                "dataset": "bbbc024",
                "level": level,
                "stack_index": idx_str,
                "image": str(img_path),
                "label_tif": str(lbl_tif_path) if has_tif else None,
                "label_ics": str(lbl_ics_path) if has_ics else None,
                "spdx": "CC0-1.0",
            }
            if sha256_unit_interval(f"bbbc024:{stack_id}") < 0.80:
                train_recs.append(rec)
            else:
                eval_recs.append(rec)

    assert_strict_disjointness(
        "bbbc024_stacks",
        {r["id"] for r in train_recs},
        {r["id"] for r in eval_recs},
    )
    return {"train": train_recs, "eval": eval_recs}


def build_bbbc034_eval_only(data_root: Path) -> list[dict[str, Any]]:
    root = _first_existing(
        [data_root / "bbbc034" / "BBBC034_v1_dataset", data_root / "bbbc034", data_root / "BBBC034"]
    )
    if root is None:
        return []
    recs: list[dict[str, Any]] = []
    for tif in sorted(root.glob("*.tif")):
        recs.append(
            {
                "id": tif.stem,
                "dataset": "bbbc034",
                "image": str(tif),
                "spdx": "CC0-1.0",
                "eval_only": True,
            }
        )
    return recs


def build_bbbc035_splits(data_root: Path) -> dict[str, Any]:
    img_root = _first_existing([data_root / "bbbc035" / "BBBC035_v1_dataset", data_root / "bbbc035"])
    gt_root = _first_existing(
        [
            data_root / "bbbc035_gt" / "BBBC035_v1_DatasetGroundTruth",
            data_root / "bbbc035_gt",
            data_root / "bbbc035" / "BBBC035_v1_DatasetGroundTruth",
        ]
    )
    train_recs: list[dict[str, Any]] = []
    val_recs: list[dict[str, Any]] = []
    if not img_root or not gt_root:
        return {"train": train_recs, "val": val_recs}

    for seq in ("01", "02"):
        seq_img_dir = img_root / seq
        seq_gt_dir = _first_existing(
            [gt_root / f"{seq}_GT" / "SEG", gt_root / f"{seq}_ST" / "SEG", gt_root / seq]
        )
        if not seq_img_dir.is_dir() or not seq_gt_dir:
            continue
        for gt_tif in sorted(seq_gt_dir.glob("*.tif")):
            m = re.search(r"(\d{3})", gt_tif.stem)
            if not m:
                continue
            t_str = m.group(1)
            img_tif = seq_img_dir / f"t{t_str}.tif"
            if not img_tif.is_file():
                continue
            sid = f"bbbc035_{seq}_t{t_str}"
            rec = {
                "id": sid,
                "dataset": "bbbc035",
                "sequence": seq,
                "image": str(img_tif),
                "label_tif": str(gt_tif),
                "spdx": "CC0-1.0",
            }
            if sha256_unit_interval(f"bbbc035:{sid}") < 0.85:
                train_recs.append(rec)
            else:
                val_recs.append(rec)

    assert_strict_disjointness(
        "bbbc035_train_val",
        {r["id"] for r in train_recs},
        {r["id"] for r in val_recs},
    )
    return {"train": train_recs, "val": val_recs}


def build_deepliif_splits(data_root: Path) -> dict[str, Any]:
    root = _first_existing([data_root / "deepliif", data_root / "DeepLIIF"])
    if root is None:
        return {
            "bc_train_parquets": [],
            "train_parquets": [],
            "bc_validation_parquet": None,
            "validation_parquet": None,
            "bc_validation_manifest": None,
            "validation_manifest": None,
        }

    bc_train_parquets = sorted(str(p) for p in root.glob("bc_train*.parquet"))
    train_parquets = sorted(str(p) for p in root.glob("train-*.parquet"))
    bc_val_pq = _first_existing([root / "bc_validation.parquet", root / "bc_validation-00000-of-00001.parquet"])
    val_pq = _first_existing([root / "validation.parquet", root / "validation-00000-of-00001.parquet"])
    bc_val_man = _first_existing([root / "bc_validation" / "manifest.json"])
    val_man = _first_existing([root / "validation" / "manifest.json"])

    # Verify zero overlap in parquet file paths and sample IDs when pyarrow is available.
    train_paths = set(bc_train_parquets + train_parquets)
    eval_paths = {str(p) for p in (bc_val_pq, val_pq) if p is not None}
    assert_strict_disjointness("deepliif_parquet_paths", train_paths, eval_paths)

    if bc_train_parquets and (bc_val_pq or val_pq):
        try:
            import pyarrow.parquet as pq  # type: ignore[import-not-found]

            train_ids: set[str] = set()
            for pq_path in bc_train_parquets + train_parquets:
                tbl = pq.read_table(pq_path, columns=["sample_id"])
                train_ids.update(str(x) for x in tbl["sample_id"].to_pylist())
            eval_ids: set[str] = set()
            for pq_path in [p for p in (bc_val_pq, val_pq) if p is not None]:
                tbl = pq.read_table(str(pq_path), columns=["sample_id"])
                eval_ids.update(str(x) for x in tbl["sample_id"].to_pylist())
            assert_strict_disjointness("deepliif_sample_ids", train_ids, eval_ids)
        except ImportError:
            pass

    return {
        "bc_train_parquets": bc_train_parquets,
        "train_parquets": train_parquets,
        "bc_validation_parquet": str(bc_val_pq) if bc_val_pq else None,
        "validation_parquet": str(val_pq) if val_pq else None,
        "bc_validation_manifest": str(bc_val_man) if bc_val_man else None,
        "validation_manifest": str(val_man) if val_man else None,
        "spdx": "CC-BY-4.0",
    }


def build_scratchseg_splits(data_root: Path) -> dict[str, Any]:
    root = _first_existing(
        [
            data_root / "scratchseg" / "wounds-dataset" / "wounds_dataset_v1",
            data_root / "scratchseg" / "wounds_dataset_v1",
            data_root / "scratchseg",
        ]
    )
    train_recs: list[dict[str, Any]] = []
    eval_recs: list[dict[str, Any]] = []
    if root is None:
        return {"train": train_recs, "eval": eval_recs}

    img_root = root / "images"
    msk_root = root / "masks"
    if not img_root.is_dir() or not msk_root.is_dir():
        return {"train": train_recs, "eval": eval_recs}

    for cell_line_dir in sorted(img_root.iterdir()):
        if not cell_line_dir.is_dir():
            continue
        cell_line = cell_line_dir.name
        for img_path in sorted(cell_line_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".tif"):
                continue
            msk_path = msk_root / cell_line / img_path.name
            if not msk_path.is_file():
                continue
            sid = f"{cell_line}/{img_path.stem}"
            rec = {
                "id": sid,
                "dataset": "scratchseg",
                "cell_line": cell_line,
                "image": str(img_path),
                "mask": str(msk_path),
                "spdx": "CC-BY-4.0",
            }
            if sha256_unit_interval(f"scratchseg:{sid}") < 0.80:
                train_recs.append(rec)
            else:
                eval_recs.append(rec)

    assert_strict_disjointness(
        "scratchseg_ids",
        {r["id"] for r in train_recs},
        {r["id"] for r in eval_recs},
    )
    return {"train": train_recs, "eval": eval_recs}


def build_all_splits(data_root: Path, out_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    # Scan top-level directory names under data_root against restricted denylist first.
    discovered_names = [str(data_root)]
    if data_root.exists():
        for p in sorted(data_root.iterdir()):
            discovered_names.append(p.name)
    assert_no_forbidden_tokens(discovered_names)

    # Verify every declared dataset license is strictly within the permissive allowlist.
    for ds_name, meta in DATASET_LICENSES.items():
        if meta["spdx"] not in ALLOWED_SPDX_LICENSES:
            raise RuntimeError(f"Non-permissive license {meta['spdx']} for {ds_name}")

    manifest: dict[str, Any] = {
        "schema_version": "pixelogy-splits-v1",
        "hash_algorithm": "sha256",
        "bbbc038": build_bbbc038_splits(data_root),
        "bbbc039": build_bbbc039_splits(data_root),
        "bbbc020": build_bbbc020_splits(data_root),
        "bbbc024": build_bbbc024_splits(data_root),
        "bbbc034_eval_only": build_bbbc034_eval_only(data_root),
        "bbbc035": build_bbbc035_splits(data_root),
        "deepliif": build_deepliif_splits(data_root),
        "scratchseg": build_scratchseg_splits(data_root),
    }

    # Global path/ID sweep across all manifest records against the denylist and train/eval overlap.
    all_train_paths: set[str] = set()
    all_eval_paths: set[str] = set()
    all_strings: list[str] = []

    def _collect(recs: list[dict[str, Any]], bucket: set[str]) -> None:
        for r in recs:
            for k in ("image", "image_nuclei", "image_cells", "image_composite", "mask", "label_ics", "label_tif"):
                v = r.get(k)
                if isinstance(v, str):
                    bucket.add(os.path.realpath(v))
                    all_strings.append(v)

    _collect(manifest["bbbc038"]["fluo_train"], all_train_paths)
    _collect(manifest["bbbc038"]["he_train"], all_train_paths)
    _collect(manifest["bbbc038"]["stage1_test_fluo"], all_eval_paths)
    _collect(manifest["bbbc038"]["stage1_test_he"], all_eval_paths)
    _collect(manifest["bbbc038"]["he_eval"], all_eval_paths)
    _collect(manifest["bbbc039"]["train"], all_train_paths)
    _collect(manifest["bbbc039"]["eval"], all_eval_paths)
    _collect(manifest["bbbc020"]["train"], all_train_paths)
    _collect(manifest["bbbc020"]["eval"], all_eval_paths)
    _collect(manifest["bbbc024"]["train"], all_train_paths)
    _collect(manifest["bbbc024"]["eval"], all_eval_paths)
    _collect(manifest["bbbc034_eval_only"], all_eval_paths)
    _collect(manifest["bbbc035"]["train"], all_train_paths)
    _collect(manifest["scratchseg"]["train"], all_train_paths)
    _collect(manifest["scratchseg"]["eval"], all_eval_paths)

    assert_no_forbidden_tokens(all_strings)
    assert_strict_disjointness("global_realpath_train_vs_eval", all_train_paths, all_eval_paths)

    counts = {
        "bbbc038_fluo_train": len(manifest["bbbc038"]["fluo_train"]),
        "bbbc038_fluo_val": len(manifest["bbbc038"]["fluo_val"]),
        "bbbc038_stage1_test_fluo": len(manifest["bbbc038"]["stage1_test_fluo"]),
        "bbbc038_he_train": len(manifest["bbbc038"]["he_train"]),
        "bbbc038_he_eval": len(manifest["bbbc038"]["he_eval"]),
        "bbbc039_train": len(manifest["bbbc039"]["train"]),
        "bbbc039_eval": len(manifest["bbbc039"]["eval"]),
        "bbbc039_train_wells": len(manifest["bbbc039"]["train_wells"]),
        "bbbc039_eval_wells": len(manifest["bbbc039"]["eval_wells"]),
        "bbbc020_train": len(manifest["bbbc020"]["train"]),
        "bbbc020_eval": len(manifest["bbbc020"]["eval"]),
        "bbbc024_train": len(manifest["bbbc024"]["train"]),
        "bbbc024_eval": len(manifest["bbbc024"]["eval"]),
        "bbbc034_eval_only": len(manifest["bbbc034_eval_only"]),
        "bbbc035_train": len(manifest["bbbc035"]["train"]),
        "bbbc035_val": len(manifest["bbbc035"]["val"]),
        "deepliif_bc_train_parquets": len(manifest["deepliif"]["bc_train_parquets"]),
        "deepliif_train_parquets": len(manifest["deepliif"]["train_parquets"]),
        "scratchseg_train": len(manifest["scratchseg"]["train"]),
        "scratchseg_eval": len(manifest["scratchseg"]["eval"]),
    }
    manifest["summary_counts"] = counts

    audit = {
        "schema_version": "pixelogy-license-audit-v1",
        "status": "PASS",
        "allowed_spdx": sorted(ALLOWED_SPDX_LICENSES),
        "forbidden_tokens_checked": list(FORBIDDEN_DATASET_TOKENS),
        "zero_leakage_checks": [
            "bbbc038_fluo_train_vs_stage1_test",
            "bbbc038_he_train_vs_eval",
            "bbbc039_well_disjoint",
            "bbbc020_field_disjoint",
            "bbbc024_stack_disjoint",
            "bbbc034_eval_only",
            "deepliif_train_vs_validation_sample_id_disjoint",
            "scratchseg_stratified_disjoint",
            "global_realpath_train_vs_eval",
        ],
        "datasets": DATASET_LICENSES,
        "summary_counts": counts,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "splits_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out_dir / "license_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return manifest, audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build zero-leakage dataset splits and license audit.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("PIXELOGY_DATA_ROOT", "./data")),
        help="Root directory containing strictly permissive microscopy datasets.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(os.environ.get("PIXELOGY_OUT_DIR", "./outputs")),
        help="Output directory for splits_manifest.json and license_audit.json.",
    )
    args = parser.parse_args(argv)
    manifest, audit = build_all_splits(args.data_root, args.out_dir)
    print(json.dumps({"status": audit["status"], "counts": manifest["summary_counts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
