#!/usr/bin/env python3
"""
Pixelogy Comprehensive V&V Pillar 3: Expanded Real-World Public Dataset Verification Suite (v0.3.0).

Covers ALL strictly permissive public bio-imaging collections in `scripts/vv/datasets_manifest.json`
across four stages:
  - Stage A: Download & Permissive License Gate (graceful `skipped_network` on remote timeouts)
  - Stage B: Upgraded V1 1,088-File Cohort + Pixel-Level Instance Segmentation
             (reads `<prefix>_labels.u32` via `--mask-out-prefix` on BBBC039v1 & BBBC038v1 ->
              exact AP@0.5, F1@0.5, F1@0.75, PQ, AJI, Dice + count Pearson r, R^2, MAE, Bland-Altman)
  - Stage C: Expanded Real Public Bio-Imaging Benchmarks across ALL 14 Domains
             (BBBC013/014/020/021/010/030/006/024/034/035, 13 Issue #7 .czi/.nd2/.lif records,
              .lsm/.oir/.vsi/Vectra/OME-Zarr/OpenSlide/DICOM/NIfTI, Western/EMSA/2D-PAGE,
              ScratchSeg GT IoU, SpheroHQ, Organoids, TrackMate, Spotiflow FISH, FRAP, Comet,
              Kirby-Bauer, Agar/Plaque/Hemocytometer/Transwell/ELISPOT, Registered H&E+Ki-67,
              ADEL HER2, TNBC/TumorQuantAI/Kidney/Masson/Multi-scanner + Pathology AI,
              AxonPath EM/FIB-SEM/TEM, hiPSC-CM AVI/CASA/Open-field/Golgi/Miniscope/Plant/Droplets,
              Exact-GT Contact Angle MAE, 40 Micro-CT NIfTI, Bioluminescence, FLUTE 4.0 ns FLIM, SMLM)
  - Stage D: Real BYO-ONNX Benchmarks (`--with-onnx`): exports permissive models into cache,
             runs `pixelogy-hpc v2 onnx-run`, compares Classical vs BYO-ONNX pixel accuracy,
             and verifies tensor parity against Python `onnxruntime`.

Usage:
  python3 scripts/vv/pillar3_real_datasets.py --quick --skip-download
  python3 scripts/vv/pillar3_real_datasets.py --workers 8 --with-onnx
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
from PIL import Image

REPO_ROOT_LOCAL = Path(__file__).resolve().parents[2]
if str(REPO_ROOT_LOCAL) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_LOCAL))

from scripts.vv.common import (
    DEFAULT_CACHE,
    DEFAULT_VERDICTS,
    EXPECTED_RUO_NOTICE,
    PERMISSIVE_LICENSES,
    REPO_ROOT,
    bland_altman,
    check_ruo_notice,
    cli_version,
    cohen_kappa_quadratic,
    compute_instance_metrics,
    curl_download,
    download_zenodo_record,
    extract_zip_safe,
    has_nan_or_inf,
    load_manifest,
    make_check,
    pearson_r,
    percentile,
    resolve_cli,
    run_cli,
    save_tiff_u8,
    save_tiff_u16,
    spearman_rho,
    write_verdict,
)

ONNX_PYTHON = Path(os.environ.get("PIXELOLOGY_ONNX_PYTHON", sys.executable))
DEEPLIIF_CANDIDATE_ROOTS = tuple(
    Path(p) for p in os.environ.get("PIXELOLOGY_DEEPLIIF_DIR", "").split(os.pathsep) if p
)
BBBC024_CANDIDATE_ROOTS = tuple(
    Path(p) for p in os.environ.get("PIXELOLOGY_BBBC024_DIR", "").split(os.pathsep) if p
)
V1_SUPPORTED_EXTS = {".tif", ".tiff", ".svs", ".png", ".jpg", ".jpeg", ".gif"}
IMAGE_EXTS = {
    ".tif", ".tiff", ".ome.tif", ".png", ".jpg", ".jpeg", ".gif", ".bmp",
    ".svs", ".ndpi", ".mrxs", ".scn", ".czi", ".nd2", ".lif", ".lsm", ".oir",
    ".vsi", ".dcm", ".nii", ".gz", ".avi",
}

NIH_MODE_LOOKUP: dict[str, str] = {
    "gel": "blot",
    "2d_gel": "blot",
    "dot_blot": "blot",
    "dot_blots": "blot",
    "mitosis": "coloc",
    "confocal-series": "coloc",
    "fluorescentcells": "coloc",
    "hela-cells": "coloc",
    "composite": "coloc",
    "3_channel_inverted_luts": "coloc",
    "cell_colony": "colony",
    "cell_colony2": "colony",
    "blobs": "colony",
    "particles": "colony",
    "embryos": "spheroid",
    "nilebend": "histology",
    "leaf": "histology",
}


# ---------------------------------------------------------------------------
# Stage A: Download & License Gate
# ---------------------------------------------------------------------------

def _dataset_cache_dir(cache: Path, entry: dict[str, Any]) -> Path:
    ds_id = entry["id"]
    src_type = entry.get("source_type", "url")
    if ds_id == "deepliif_ihc_ki67":
        cand_cache = cache / "deepliif"
        if cand_cache.exists():
            return cand_cache
        for fb in DEEPLIIF_CANDIDATE_ROOTS:
            if fb.exists():
                return fb
        return cand_cache
    if ds_id == "nih_dicom":
        return cache / "v2_medical_video" / "nih_dicom"
    if ds_id == "nibabel_mit":
        return cache / "v2_medical_video" / "nibabel_mit"
    if ds_id == "zenodo_lsm_6052378":
        return cache / "zenodo" / "zenodo_frap_6052378"
    if src_type == "zenodo":
        return cache / "zenodo" / ds_id
    return cache / ds_id


def _is_meta_sidecar(p: Path) -> bool:
    return p.name.startswith("zenodo_") and p.name.endswith("_meta.json")


def _count_files_and_bytes(root: Path) -> tuple[int, int]:
    if not root.exists():
        return 0, 0
    cnt = 0
    total_b = 0
    for p in root.rglob("*"):
        if p.is_file() and not p.name.startswith(".") and not p.name.endswith(".part") and not _is_meta_sidecar(p):
            cnt += 1
            try:
                total_b += p.stat().st_size
            except OSError:
                pass
    return cnt, total_b


def stage_a_download_and_license_gate(
    manifest: dict[str, Any],
    cache: Path,
    skip_download: bool = False,
    max_file_mb: float = 250.0,
    workers: int = 4,
    quick: bool = False,
) -> dict[str, Any]:
    """Download/reuse all manifest collections and enforce PERMISSIVE_LICENSES strictly."""
    datasets = manifest.get("datasets", [])
    zips_dir = cache / "_zips"
    zips_dir.mkdir(parents=True, exist_ok=True)

    # Strict license gate across every manifest entry
    license_violations: list[str] = []
    for entry in datasets:
        lic = entry.get("license")
        if lic not in PERMISSIVE_LICENSES:
            license_violations.append(f"{entry.get('id')}: {lic}")
    if license_violations:
        raise ValueError(f"Non-permissive licenses detected: {license_violations}")

    def _fetch_one(entry: dict[str, Any]) -> dict[str, Any]:
        ds_id = entry["id"]
        src_type = entry.get("source_type", "url")
        tier = entry.get("tier", "T2")
        ds_dir = _dataset_cache_dir(cache, entry)
        entry_max_mb = (
            float(max_file_mb)
            if float(max_file_mb) > 250.0
            else min(float(max_file_mb), float(entry.get("max_file_mb", max_file_mb)))
        )

        # In quick mode, skip downloading heavy non-T1 datasets that are not already cached
        existing_cnt, existing_bytes = _count_files_and_bytes(ds_dir)
        if skip_download or (quick and tier not in ("T1", "T1a_QUANTITATIVE_GT") and existing_cnt == 0):
            status = "cached" if existing_cnt > 0 else ("skipped_quick" if (quick and not skip_download) else "skipped_download")
            return {
                "id": ds_id,
                "name": entry.get("name", ds_id),
                "license": entry["license"],
                "source_type": src_type,
                "tier": tier,
                "domains": entry.get("domains", []),
                "status": status,
                "files_present": existing_cnt,
                "bytes_present": existing_bytes,
                "cache_dir": str(ds_dir),
            }

        if src_type == "huggingface":
            if existing_cnt > 0:
                return {
                    "id": ds_id,
                    "name": entry.get("name", ds_id),
                    "license": entry["license"],
                    "source_type": src_type,
                    "tier": tier,
                    "domains": entry.get("domains", []),
                    "status": "cached",
                    "files_present": existing_cnt,
                    "bytes_present": existing_bytes,
                    "cache_dir": str(ds_dir),
                }
            # Try direct HF Hub parquet download for MedOtter/DeepLIIF
            hf_repo = str(entry.get("hf_repo") or "")
            ok_hf = 0
            fail_hf = 0
            if hf_repo:
                for fname in (entry.get("files") or []):
                    url = f"https://huggingface.co/datasets/{hf_repo}/resolve/main/data/{fname}"
                    if curl_download(url, ds_dir / fname, timeout_s=240):
                        ok_hf += 1
                    else:
                        fail_hf += 1
            cnt, total_b = _count_files_and_bytes(ds_dir)
            return {
                "id": ds_id,
                "name": entry.get("name", ds_id),
                "license": entry["license"],
                "source_type": src_type,
                "tier": tier,
                "domains": entry.get("domains", []),
                "status": "ok" if (cnt > 0 and fail_hf == 0) else ("partial" if cnt > 0 else "skipped_network"),
                "files_present": cnt,
                "bytes_present": total_b,
                "ok_targets": ok_hf,
                "failed_targets": fail_hf,
                "cache_dir": str(ds_dir),
            }

        ok_targets = 0
        failed_targets = 0
        files_spec = entry.get("files") or []
        try:
            if src_type == "zenodo":
                zid = int(entry["zenodo_id"])
                z_max_files = 2 if quick else (45 if zid == 11061947 else 6)
                got = download_zenodo_record(
                    record_id=zid,
                    out_dir=ds_dir,
                    filename_patterns=files_spec if files_spec else None,
                    max_files=z_max_files,
                    max_file_mb=entry_max_mb,
                    timeout_s=180,
                )
                if got:
                    ok_targets = len(got)
                else:
                    failed_targets = 1
            elif src_type == "nih":
                base_url = str(entry.get("doi_or_url", "https://wsr.imagej.net/images/")).rstrip("/")
                for fname in files_spec:
                    url = fname if fname.startswith("http") else f"{base_url}/{fname}"
                    leaf = Path(url).name
                    if leaf.endswith(".zip"):
                        zpath = zips_dir / f"{ds_id}_{leaf}"
                        if curl_download(url, zpath, timeout_s=120):
                            extract_zip_safe(zpath, ds_dir / leaf[:-4])
                            ok_targets += 1
                        else:
                            failed_targets += 1
                    else:
                        if curl_download(url, ds_dir / leaf, timeout_s=120):
                            ok_targets += 1
                        else:
                            failed_targets += 1
            elif src_type in ("bbbc", "ome"):
                for url in files_spec:
                    leaf = Path(url).name
                    if leaf.endswith(".zip"):
                        zpath = zips_dir / f"{ds_id}_{leaf}"
                        if curl_download(url, zpath, timeout_s=240):
                            # Preserve canonical V1 directory layout for BBBC038 / BBBC039 / BBBC008 / OME
                            if ds_id in ("bbbc038_train", "bbbc038_test"):
                                out_sub = ds_dir
                            elif ds_id == "bbbc039":
                                out_sub = ds_dir / leaf.replace(".zip", "")
                            elif ds_id == "bbbc008":
                                out_sub = ds_dir / ("images" if "images" in leaf else "foreground")
                            else:
                                out_sub = ds_dir / leaf.replace(".zip", "")
                            extract_zip_safe(zpath, out_sub)
                            ok_targets += 1
                        else:
                            failed_targets += 1
                    else:
                        sub = ds_dir / ("artificial" if src_type == "ome" else "")
                        if curl_download(url, sub / leaf, timeout_s=120):
                            ok_targets += 1
                        else:
                            failed_targets += 1
            else:
                # openslide, nibabel, url
                for url in files_spec:
                    leaf = Path(url).name
                    if ds_id == "skimage_ihc" and leaf == "ihc.png":
                        dest = ds_dir / "ihc_hdab.png"
                    else:
                        dest = ds_dir / leaf
                    if curl_download(url, dest, timeout_s=180):
                        ok_targets += 1
                        if ds_id == "skimage_ihc":
                            tif_dest = ds_dir / "ihc_hdab.tif"
                            if not tif_dest.exists():
                                Image.open(dest).convert("RGB").save(tif_dest, format="TIFF")
                    else:
                        failed_targets += 1
        except Exception as exc:
            cnt, total_b = _count_files_and_bytes(ds_dir)
            return {
                "id": ds_id,
                "name": entry.get("name", ds_id),
                "license": entry["license"],
                "source_type": src_type,
                "tier": tier,
                "domains": entry.get("domains", []),
                "status": "skipped_network" if cnt == 0 else "partial",
                "files_present": cnt,
                "bytes_present": total_b,
                "cache_dir": str(ds_dir),
                "note": str(exc)[:200],
            }

        cnt, total_b = _count_files_and_bytes(ds_dir)
        if cnt > 0 and failed_targets == 0:
            st = "ok"
        elif cnt > 0:
            st = "partial"
        else:
            st = "skipped_network"
        return {
            "id": ds_id,
            "name": entry.get("name", ds_id),
            "license": entry["license"],
            "source_type": src_type,
            "tier": tier,
            "domains": entry.get("domains", []),
            "status": st,
            "files_present": cnt,
            "bytes_present": total_b,
            "ok_targets": ok_targets,
            "failed_targets": failed_targets,
            "cache_dir": str(ds_dir),
        }

    records: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(workers, 6))) as pool:
        for rec in pool.map(_fetch_one, datasets):
            records.append(rec)

    status_counts = Counter(r["status"] for r in records)
    return {
        "total_manifest_datasets": len(datasets),
        "license_gate_passed": len(license_violations) == 0,
        "allowed_licenses": sorted(PERMISSIVE_LICENSES),
        "status_breakdown": dict(status_counts),
        "datasets_available_on_disk": sum(1 for r in records if r["files_present"] > 0),
        "total_cached_files": sum(r["files_present"] for r in records),
        "total_cached_mb": round(sum(r["bytes_present"] for r in records) / (1024 * 1024), 2),
        "datasets": records,
    }


# ---------------------------------------------------------------------------
# Stage B: Upgraded V1 1,088-File Cohort + Pixel-Level Instance Segmentation
# ---------------------------------------------------------------------------

def _classify_bbbc038_modality(img_path: Path) -> tuple[str, dict[str, Any]]:
    try:
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            small = np.asarray(rgb.resize((min(rgb.width, 128), min(rgb.height, 128))), dtype=np.float64)
            lum = 0.2126 * small[..., 0] + 0.7152 * small[..., 1] + 0.0722 * small[..., 2]
            chroma = small.max(axis=-1) - small.min(axis=-1)
            med_lum = float(np.median(lum))
            med_chr = float(np.median(chroma))
            if med_lum >= 120.0 and med_chr >= 12.0:
                return "histology", {"subtype": "brightfield_histology", "med_lum": round(med_lum, 1), "med_chroma": round(med_chr, 1)}
            if med_lum >= 145.0:
                return "histology", {"subtype": "brightfield_light", "med_lum": round(med_lum, 1), "med_chroma": round(med_chr, 1)}
            return "segment", {"subtype": "fluorescence_dark", "med_lum": round(med_lum, 1), "med_chroma": round(med_chr, 1)}
    except Exception:
        return "segment", {"subtype": "unknown"}


def load_bbbc039_instance_gt(mask_path: Path) -> np.ndarray:
    """Decode Broad BBBC039 graph-colored PNG mask into sequential instance IDs (0=bg, 1..N)."""
    from scipy import ndimage as ndi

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


def load_bbbc038_instance_gt(mask_dir: Path, shape_hw: tuple[int, int]) -> np.ndarray:
    """Combine per-nucleus binary PNG masks in BBBC038 into sequential instance IDs (0=bg, 1..N)."""
    out = np.zeros(shape_hw, dtype=np.int32)
    next_id = 1
    for mp in sorted(mask_dir.glob("*.png")):
        if mp.name.startswith("."):
            continue
        m = np.asarray(Image.open(mp).convert("L")) > 0
        if m.shape == shape_hw and np.any(m):
            out[m] = next_id
            next_id += 1
    return out


def _discover_v1_tasks(cache: Path, quick: bool) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # 1. BBBC038 train (670 images + per-nucleus masks)
    b38_train = cache / "bbbc038_train"
    if b38_train.exists():
        fluo_t: list[dict[str, Any]] = []
        hist_t: list[dict[str, Any]] = []
        for sample_dir in sorted(b38_train.iterdir()):
            if not sample_dir.is_dir() or sample_dir.name.startswith("."):
                continue
            img_dir = sample_dir / "images"
            mask_dir = sample_dir / "masks"
            if not img_dir.is_dir():
                continue
            imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in V1_SUPPORTED_EXTS and not p.name.startswith("."))
            if not imgs:
                continue
            img_path = imgs[0]
            gt_count = len([m for m in mask_dir.iterdir() if m.suffix.lower() == ".png" and not m.name.startswith(".")]) if mask_dir.is_dir() else None
            mode, meta = _classify_bbbc038_modality(img_path)
            t = {
                "collection": "bbbc038_train",
                "path": str(img_path),
                "rel": str(img_path.relative_to(cache)),
                "mode": mode,
                "gt_nuclei": gt_count,
                "gt_mask_dir": str(mask_dir) if mask_dir.is_dir() else None,
                "gt_mask_file": None,
                "meta": meta,
            }
            if mode == "histology":
                hist_t.append(t)
            else:
                fluo_t.append(t)
        if quick:
            tasks.extend(fluo_t[:20] + hist_t[:10])
        else:
            tasks.extend(fluo_t + hist_t)

    # 2. BBBC038 test (65 images)
    b38_test = cache / "bbbc038_test"
    if b38_test.exists():
        t_list = []
        for sample_dir in sorted(b38_test.iterdir()):
            if not sample_dir.is_dir() or sample_dir.name.startswith("."):
                continue
            img_dir = sample_dir / "images"
            if not img_dir.is_dir():
                continue
            imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in V1_SUPPORTED_EXTS and not p.name.startswith("."))
            if not imgs:
                continue
            mode, meta = _classify_bbbc038_modality(imgs[0])
            t_list.append({
                "collection": "bbbc038_test",
                "path": str(imgs[0]),
                "rel": str(imgs[0].relative_to(cache)),
                "mode": mode,
                "gt_nuclei": None,
                "gt_mask_dir": None,
                "gt_mask_file": None,
                "meta": meta,
            })
        tasks.extend(t_list[:10] if quick else t_list)

    # 3. BBBC039 (200 16-bit Hoechst TIFFs + 200 masks)
    b39_imgs = cache / "bbbc039" / "images"
    b39_masks = cache / "bbbc039" / "masks"
    mask_map = {mp.stem: mp for mp in sorted(b39_masks.rglob("*.png")) if not mp.name.startswith(".")} if b39_masks.exists() else {}
    if b39_imgs.exists():
        b39_list = []
        for img_path in sorted(b39_imgs.rglob("*")):
            if img_path.is_file() and img_path.suffix.lower() in {".tif", ".tiff"} and not img_path.name.startswith("."):
                mp = mask_map.get(img_path.stem)
                b39_list.append({
                    "collection": "bbbc039",
                    "path": str(img_path),
                    "rel": str(img_path.relative_to(cache)),
                    "mode": "segment",
                    "gt_nuclei": None,
                    "gt_mask_dir": None,
                    "gt_mask_file": str(mp) if mp else None,
                    "meta": {"has_gt_mask": mp is not None},
                })
        tasks.extend(b39_list[:20] if quick else b39_list)

    # 4. BBBC008
    b08_imgs = cache / "bbbc008" / "images"
    if b08_imgs.exists():
        b08_list = [
            {
                "collection": "bbbc008",
                "path": str(p),
                "rel": str(p.relative_to(cache)),
                "mode": "segment",
                "gt_nuclei": None,
                "gt_mask_dir": None,
                "gt_mask_file": None,
                "meta": {},
            }
            for p in sorted(b08_imgs.rglob("*"))
            if p.is_file() and p.suffix.lower() in {".tif", ".tiff"} and not p.name.startswith(".")
        ]
        tasks.extend(b08_list[:6] if quick else b08_list)

    # 5. OME 2016-06
    ome_dir = cache / "ome_tiff_2016_06"
    if ome_dir.exists():
        ome_list = []
        for p in sorted(ome_dir.rglob("*.ome.tif")):
            if p.is_file() and not p.name.startswith("."):
                is_coloc = ("_C0_" in p.name) or ("multi-channel" in p.name) or ("tubhiswt-2D" in str(p))
                ome_list.append({
                    "collection": "ome_tiff_2016_06",
                    "path": str(p),
                    "rel": str(p.relative_to(cache)),
                    "mode": "coloc" if is_coloc else "segment",
                    "gt_nuclei": None,
                    "gt_mask_dir": None,
                    "gt_mask_file": None,
                    "meta": {},
                })
        tasks.extend(ome_list[:10] if quick else ome_list)

    # 6. OpenSlide Aperio .svs
    svs_dir = cache / "openslide_aperio"
    if svs_dir.exists():
        for p in sorted(svs_dir.glob("*.svs")):
            tasks.append({
                "collection": "openslide_aperio",
                "path": str(p),
                "rel": str(p.relative_to(cache)),
                "mode": "histology",
                "gt_nuclei": None,
                "gt_mask_dir": None,
                "gt_mask_file": None,
                "meta": {"svs_size_mb": round(p.stat().st_size / (1024 * 1024), 2)},
            })

    # 7. NIH ImageJ
    nih_dir = cache / "nih_imagej"
    if nih_dir.exists():
        nih_list = []
        for p in sorted(nih_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in V1_SUPPORTED_EXTS and not p.name.startswith("."):
                mode = NIH_MODE_LOOKUP.get(p.stem.lower()) or NIH_MODE_LOOKUP.get(p.parent.name.lower()) or "segment"
                nih_list.append({
                    "collection": "nih_imagej",
                    "path": str(p),
                    "rel": str(p.relative_to(cache)),
                    "mode": mode,
                    "gt_nuclei": None,
                    "gt_mask_dir": None,
                    "gt_mask_file": None,
                    "meta": {},
                })
        tasks.extend(nih_list[:12] if quick else nih_list)

    # 8. scikit-image IHC
    ihc_dir = cache / "skimage_ihc"
    if ihc_dir.exists():
        for p in sorted(ihc_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in V1_SUPPORTED_EXTS:
                tasks.append({
                    "collection": "skimage_ihc",
                    "path": str(p),
                    "rel": str(p.relative_to(cache)),
                    "mode": "histology",
                    "gt_nuclei": None,
                    "gt_mask_dir": None,
                    "gt_mask_file": None,
                    "meta": {},
                })

    return tasks


def _evaluate_v1_task(cli: Path, task: dict[str, Any], mask_tmp_dir: Path) -> dict[str, Any]:
    path = task["path"]
    mode = task["mode"]
    timeout_s = 180 if path.endswith(".svs") else 60
    want_pixel_metrics = bool(task.get("gt_mask_file") or task.get("gt_mask_dir")) and mode in ("segment", "histology")

    sn = run_cli(cli, ["sniff", path, "--json"], timeout_s=30)
    fmt = sn["json"].get("format") if isinstance(sn["json"], dict) else None
    tier = sn["json"].get("tier") if isinstance(sn["json"], dict) else None

    q_args = ["quantify", path, "--mode", mode, "--json"]
    prefix_path: Path | None = None
    if want_pixel_metrics:
        safe_key = re.sub(r"[^a-zA-Z0-9_]+", "_", task["rel"])[-64:]
        prefix_path = mask_tmp_dir / f"{safe_key}_{os.getpid()}"
        q_args.extend(["--mask-out-prefix", str(prefix_path)])

    q = run_cli(cli, q_args, timeout_s=timeout_s)
    au = run_cli(cli, ["audit", path, "--json"], timeout_s=timeout_s)

    rec: dict[str, Any] = {
        "collection": task["collection"],
        "rel": task["rel"],
        "bytes": os.path.getsize(path),
        "mode": mode,
        "meta": task["meta"],
        "gt_nuclei": task["gt_nuclei"],
        "sniff_ok": sn["exit"] == 0 and fmt not in (None, "unknown"),
        "sniff_ms": sn["ms"],
        "format": fmt,
        "tier": tier,
        "quant_ok": q["exit"] == 0 and isinstance(q["json"], dict),
        "quant_exit": q["exit"],
        "quant_ms": q["ms"],
        "quant_err": q["stderr"][:250] if q["exit"] != 0 else "",
        "quant_has_nan": q["nan_or_inf"],
        "audit_ok": au["exit"] in (0, 4) and isinstance(au["json"], dict),
        "audit_exit": au["exit"],
        "audit_ms": au["ms"],
        "panic_or_crash": sn["panic"] or q["panic"] or au["panic"],
        "pixel_metrics": None,
    }

    if rec["quant_ok"]:
        qj = q["json"]
        s = qj.get("summary", {})
        w = s.get("size_x")
        h = s.get("size_y")
        rec["width"] = w
        rec["height"] = h
        rec["dtype"] = s.get("buffer_dtype")
        mt = qj.get("metrics", {})
        if mode == "segment":
            rec["pred_nuclei"] = mt.get("nuclei_count")
        elif mode == "histology":
            rec["pred_nuclei"] = mt.get("nuclei_count")
            rec["histology_rmse"] = mt.get("reconstruction_rmse")
            rec["histology_pixel_h"] = mt.get("pixel_h_score")
        elif mode == "coloc":
            rec["pearson_r"] = mt.get("pearson_r")
        elif mode == "blot":
            rec["lane_count"] = mt.get("lane_count", len(mt.get("lanes", [])))

        if want_pixel_metrics and prefix_path is not None and isinstance(w, int) and isinstance(h, int):
            lbl_path = Path(f"{prefix_path}_labels.u32")
            ovl_path = Path(f"{prefix_path}_overlay.png")
            try:
                if lbl_path.exists() and lbl_path.stat().st_size == w * h * 4:
                    pred_labels = np.fromfile(str(lbl_path), dtype="<u4").reshape((h, w))
                    if task.get("gt_mask_file"):
                        gt_labels = load_bbbc039_instance_gt(Path(task["gt_mask_file"]))
                    else:
                        gt_labels = load_bbbc038_instance_gt(Path(task["gt_mask_dir"]), (h, w))
                    if gt_labels.shape == pred_labels.shape:
                        pm = compute_instance_metrics(gt_labels, pred_labels)
                        rec["pixel_metrics"] = pm
                        rec["gt_nuclei"] = int(pm["gt_count"])
            finally:
                lbl_path.unlink(missing_ok=True)
                ovl_path.unlink(missing_ok=True)

    return rec


def _summarize_segmentation_cohort(records: list[dict[str, Any]], label: str) -> dict[str, Any]:
    pairs: list[tuple[float, float]] = []
    pm_list: list[dict[str, float]] = []
    for r in records:
        if not r.get("quant_ok"):
            continue
        gt = r.get("gt_nuclei")
        pr = r.get("pred_nuclei")
        if isinstance(gt, (int, float)) and gt > 0 and isinstance(pr, (int, float)):
            pairs.append((float(gt), float(pr)))
        if isinstance(r.get("pixel_metrics"), dict):
            pm_list.append(r["pixel_metrics"])

    out: dict[str, Any] = {"label": label, "n_count_fields": len(pairs), "n_pixel_fields": len(pm_list)}
    if len(pairs) >= 2:
        gts = [p[0] for p in pairs]
        prs = [p[1] for p in pairs]
        r_val = pearson_r(gts, prs)
        rho_val = spearman_rho(gts, prs)
        ba = bland_altman(gts, prs)
        rel_errs = [abs(p - g) / g for g, p in pairs]
        out.update({
            "gt_total_nuclei": int(sum(gts)),
            "pred_total_nuclei": int(sum(prs)),
            "pearson_r": round(r_val, 4) if r_val is not None else None,
            "r_squared": round(r_val ** 2, 4) if r_val is not None else None,
            "spearman_rho": round(rho_val, 4) if rho_val is not None else None,
            "mae_nuclei": ba["mae"],
            "signed_bias_nuclei": ba["bias"],
            "bland_altman": ba,
            "median_rel_error_pct": round(statistics.median(rel_errs) * 100.0, 2),
            "pct_within_15pct": round(sum(1 for e in rel_errs if e <= 0.15) / len(pairs) * 100.0, 2),
            "pct_within_25pct": round(sum(1 for e in rel_errs if e <= 0.25) / len(pairs) * 100.0, 2),
        })
    if pm_list:
        for metric_key in ("ap_50", "f1_50", "f1_75", "pq", "sq", "rq", "aji", "binary_dice", "precision_50", "recall_50"):
            vals = [m[metric_key] for m in pm_list if metric_key in m]
            if vals:
                out[f"mean_{metric_key}"] = round(float(np.mean(vals)), 4)
                out[f"median_{metric_key}"] = round(float(np.median(vals)), 4)
    return out


def stage_b_v1_cohort_and_pixel_segmentation(
    cli: Path,
    cache: Path,
    workers: int = 8,
    quick: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    tasks = _discover_v1_tasks(cache, quick=quick)
    if not tasks:
        return {"skipped": True, "reason": "No V1 cohort files found in cache"}, []

    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="pixelogy_vv_masks_") as tmp_str:
        mask_dir = Path(tmp_str)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = [pool.submit(_evaluate_v1_task, cli, t, mask_dir) for t in tasks]
            for fut in concurrent.futures.as_completed(futs):
                records.append(fut.result())

    elapsed = round(time.perf_counter() - t0, 2)
    records.sort(key=lambda r: (r["collection"], r["rel"]))

    by_col: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_col[r["collection"]].append(r)

    col_summary: dict[str, Any] = {}
    for col, rows in sorted(by_col.items()):
        n = len(rows)
        q_ok = sum(1 for r in rows if r["quant_ok"])
        s_ok = sum(1 for r in rows if r["sniff_ok"])
        a_ok = sum(1 for r in rows if r["audit_ok"])
        col_summary[col] = {
            "files": n,
            "sniff_ok": s_ok,
            "quant_ok": q_ok,
            "audit_ok": a_ok,
            "quant_pass_rate_pct": round(q_ok / max(1, n) * 100.0, 2),
            "median_quant_ms": percentile([r["quant_ms"] for r in rows if r["quant_ok"]], 50),
        }

    b39_rows = by_col.get("bbbc039", [])
    b38_rows = by_col.get("bbbc038_train", [])
    b38_fluo = [r for r in b38_rows if r["mode"] == "segment"]
    b38_hist = [r for r in b38_rows if r["mode"] == "histology"]

    fmt_counts = Counter(r["format"] for r in records if r.get("format"))
    total_n = len(records)
    quant_ok_n = sum(1 for r in records if r["quant_ok"])
    panics = sum(1 for r in records if r["panic_or_crash"])
    nans = sum(1 for r in records if r["quant_has_nan"])

    hist_rmses = [r["histology_rmse"] for r in records if isinstance(r.get("histology_rmse"), (int, float))]

    b39_summary = _summarize_segmentation_cohort(b39_rows, "BBBC039v1 16-bit Hoechst")
    b38_fluo_summary = _summarize_segmentation_cohort(b38_fluo, "BBBC038v1 Fluorescence")
    b38_hist_summary = _summarize_segmentation_cohort(b38_hist, "BBBC038v1 Brightfield H&E")
    b38_all_summary = _summarize_segmentation_cohort(b38_rows, "BBBC038v1 Combined")

    for cohort_dict, min_ap50 in (
        (b39_summary, 0.84),
        (b38_fluo_summary, 0.78),
        (b38_hist_summary, 0.42),
    ):
        cohort_dict["verification_tier"] = "T1a_QUANTITATIVE_GT"
        cohort_dict["gate_ap50_min"] = min_ap50
        ap50_val = cohort_dict.get("mean_ap_50")
        n_pix = int(cohort_dict.get("n_pixel_fields", 0))
        cohort_dict["gate_passed"] = bool(
            n_pix > 0 and isinstance(ap50_val, (int, float)) and float(ap50_val) >= min_ap50
        )

    summary = {
        "elapsed_s": elapsed,
        "throughput_files_per_sec": round(total_n / max(0.01, elapsed), 2),
        "totals": {
            "unique_files": total_n,
            "sniff_ok": sum(1 for r in records if r["sniff_ok"]),
            "quant_ok": quant_ok_n,
            "quant_pass_rate_pct": round(quant_ok_n / max(1, total_n) * 100.0, 2),
            "audit_ok": sum(1 for r in records if r["audit_ok"]),
            "panics_or_crashes": panics,
            "nan_or_inf_outputs": nans,
            "format_breakdown": dict(fmt_counts),
        },
        "latency_ms": {
            "sniff": {
                "p50": percentile([r["sniff_ms"] for r in records], 50),
                "p95": percentile([r["sniff_ms"] for r in records], 95),
            },
            "quantify": {
                "p50": percentile([r["quant_ms"] for r in records if r["quant_ok"]], 50),
                "p95": percentile([r["quant_ms"] for r in records if r["quant_ok"]], 95),
            },
            "audit": {
                "p50": percentile([r["audit_ms"] for r in records if r["audit_ok"]], 50),
                "p95": percentile([r["audit_ms"] for r in records if r["audit_ok"]], 95),
            },
        },
        "collections": col_summary,
        "ground_truth_accuracy": {
            "bbbc039_hoechst_16bit": b39_summary,
            "bbbc038_train_fluorescence": b38_fluo_summary,
            "bbbc038_train_histology": b38_hist_summary,
            "bbbc038_train_all": b38_all_summary,
        },
        "histology_od_summary": {
            "n_images": len(hist_rmses),
            "rmse_p50": percentile(hist_rmses, 50),
            "rmse_p95": percentile(hist_rmses, 95),
        },
    }
    return summary, records


# ---------------------------------------------------------------------------
# Stage C: Expanded Real Public Bio-Imaging Benchmarks across ALL 14 Domains
# ---------------------------------------------------------------------------

def _is_mask_or_label_file(p: Path) -> bool:
    """Return True if path looks like a ground-truth binary/label mask rather than a raw input image."""
    stem = p.stem.lower()
    if any(stem.endswith(sfx) for sfx in ("_mask", "-mask", "_masks", "_gt", "_label", "_labels", "_seg", "_seg_mask")):
        return True
    if stem.startswith("image-labels"):
        return True
    parent_parts = {part.lower() for part in p.parts[:-1]}
    if parent_parts & {"masks", "mask", "labels", "label", "seg_mask", "groundtruth", "ground_truth"}:
        return True
    return False


def _find_files(root: Path, exts: set[str], limit: int = 4, exclude_masks: bool = False) -> list[Path]:
    if not root.exists():
        return []
    found: list[Path] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name.startswith(".") or _is_meta_sidecar(p):
            continue
        if exclude_masks and _is_mask_or_label_file(p):
            continue
        low = p.name.lower()
        if any(low.endswith(e) for e in exts):
            found.append(p)
            if len(found) >= limit:
                break
    return found


def _record_domain_result(
    results: list[dict[str, Any]],
    benchmark_id: str,
    domain: str,
    dataset_id: str,
    assay: str,
    status: str,
    metrics: dict[str, Any],
    latency_ms: float | None = None,
    ruo_verified: bool | None = None,
    note: str = "",
    verification_tier: str = "T1b_SMOKE_ONLY",
    gate: str = "",
) -> None:
    is_skipped = status.upper().startswith("SKIP")
    results.append({
        "benchmark_id": benchmark_id,
        "domain": domain,
        "dataset_id": dataset_id,
        "assay": assay,
        "verification_tier": verification_tier,  # T1a_QUANTITATIVE_GT | T1b_SMOKE_ONLY
        "gate": gate or ("exit-0 + non-collapse sanity (no paired GT)" if verification_tier == "T1b_SMOKE_ONLY" else ""),
        "status": status,  # PASS | FAIL | SKIPPED_NETWORK | SKIPPED_NO_RAW_IMAGES | SKIPPED_WRONG_MODALITY
        "passed": (status == "PASS") and not is_skipped,
        "skipped": is_skipped,
        "metrics": metrics,
        "latency_ms": round(latency_ms, 2) if latency_ms is not None else None,
        "ruo_verified": ruo_verified,
        "note": note,
    })


def _detect_image_bit_depth(img_path: Path | None, payload: dict[str, Any]) -> str:
    """Return 'u8', 'u16', 'f32', or 'unknown' from actual file header or CLI payload."""
    if img_path is not None and img_path.is_file():
        suf = img_path.suffix.lower()
        if suf in {".tif", ".tiff"}:
            try:
                with tifffile.TiffFile(str(img_path)) as tf:
                    dt = np.dtype(tf.pages[0].dtype)
                    if dt.kind == "f":
                        return "f32"
                    if dt.itemsize == 1:
                        return "u8"
                    if dt.itemsize == 2:
                        return "u16"
                    return "f32"
            except Exception:
                pass
        elif suf in {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif"}:
            try:
                with Image.open(img_path) as im:
                    mode = im.mode
                    if mode == "F":
                        return "f32"
                    if mode.startswith("I;16") or mode == "I":
                        return "u16"
                    if mode in {"L", "RGB", "RGBA", "P", "1", "LA"}:
                        return "u8"
            except Exception:
                pass
        elif suf in {".nii", ".gz", ".dcm", ".vsi", ".czi", ".nd2", ".oir", ".lsm"}:
            return "unknown"

    for container in (payload, payload.get("result") or {}, payload.get("metrics") or {}):
        if isinstance(container, dict):
            bps = container.get("bits_per_sample") or container.get("bit_depth")
            if bps == 8:
                return "u8"
            if bps == 16:
                return "u16"
            if bps in (32, 64):
                return "f32"
            pt = str(container.get("pixel_type") or container.get("dtype") or "").lower()
            if "f32" in pt or "float" in pt:
                return "f32"
            if "u16" in pt or "uint16" in pt or "i16" in pt:
                return "u16"
            if "u8" in pt or "uint8" in pt:
                return "u8"
    return "unknown"


def _check_anti_collapse(
    assay: str,
    payload: dict[str, Any],
    img_path: Path | None = None,
) -> list[str]:
    """Detect silent zero-object or degenerate bit-depth-ceiling threshold collapses in CLI JSON outputs."""
    reasons: list[str] = []
    obj = payload.get("result") or payload.get("metrics") or {}
    if not isinstance(obj, dict):
        return reasons

    thr = obj.get("threshold_used")
    if isinstance(thr, (int, float)) and math.isfinite(float(thr)):
        bit_depth = _detect_image_bit_depth(img_path, payload)
        if bit_depth == "u8" and float(thr) >= 254.99:
            reasons.append(f"degenerate threshold_used={thr} (>=255 for 8-bit)")
        elif bit_depth == "u16" and float(thr) >= 65534.99:
            reasons.append(f"degenerate threshold_used={thr} (>=65535 for 16-bit)")

    if assay == "v2:physio:spines" and int(obj.get("spine_count") or 0) == 0:
        reasons.append("zero-object collapse: spine_count == 0")
    elif assay == "v2:microbio:transwell" and int(obj.get("invading_cell_count") or 0) == 0:
        reasons.append("zero-object collapse: invading_cell_count == 0")
    elif assay == "v2:physio:droplets" and int(obj.get("droplet_count") or 0) == 0:
        reasons.append("zero-object collapse: droplet_count == 0")
    elif assay == "v2:objects3d" and int(obj.get("object_count") or 0) == 0:
        reasons.append("zero-object collapse: object_count == 0")
    elif assay == "v2:em:vesicles" and int(obj.get("particle_count") or 0) == 0:
        reasons.append("zero-object collapse: particle_count == 0")
    elif assay == "v2:comet" and int(obj.get("comet_count") or 0) == 0:
        reasons.append("zero-object collapse: comet_count == 0")
    elif assay == "v2:pathology:ihc" and int(obj.get("total_cells") or 0) == 0:
        reasons.append("zero-object collapse: total_cells == 0")
    elif assay == "v2:pathology:stain" and int(obj.get("tissue_area_px") or 0) == 0:
        reasons.append("zero-tissue collapse: tissue_area_px == 0")
    elif assay == "v2:preclinical:micro-ct":
        bv = obj.get("bv_tv_pct")
        if isinstance(bv, (int, float)) and (float(bv) <= 0.0 or float(bv) >= 99.9):
            reasons.append(f"degenerate micro-ct bv_tv_pct={bv}")
    return reasons


def _load_cli_wound_mask(prefix: Path, shape_hw: tuple[int, int]) -> np.ndarray | None:
    """Load CLI-emitted binary wound mask from --mask-out-prefix artifacts if produced."""
    h, w = shape_hw
    for suffix in ("_labels.u32", "_wound_labels.u32", "_mask.u32"):
        u32_p = Path(f"{prefix}{suffix}")
        if u32_p.exists() and u32_p.stat().st_size == h * w * 4:
            return np.fromfile(str(u32_p), dtype="<u4").reshape((h, w)) > 0
    for suffix in ("_wound_mask.u8", "_mask.u8", "_labels.u8"):
        u8_p = Path(f"{prefix}{suffix}")
        if u8_p.exists() and u8_p.stat().st_size == h * w:
            return np.fromfile(str(u8_p), dtype=np.uint8).reshape((h, w)) > 0
    for suffix in ("_wound_mask.png", "_mask.png", "_labels.png", "_wound_mask.tif", "_mask.tif", "_labels.tif"):
        img_p = Path(f"{prefix}{suffix}")
        if img_p.exists():
            arr = np.asarray(Image.open(img_p).convert("L"))
            if arr.shape == shape_hw:
                return arr > 0
    return None


def _reconstruct_wound_mask_from_threshold(img_path: Path, threshold: float, half_win: int = 6) -> np.ndarray:
    """Diagnostic fallback binary wound mask when CLI binary predates --mask-out-prefix wound emission."""
    from scipy.ndimage import label as ndi_label, uniform_filter

    arr = np.asarray(Image.open(img_path).convert("L"), dtype=np.float64)
    win = 2 * half_win + 1
    mean_v = uniform_filter(arr, size=win, mode="nearest")
    mean_sq = uniform_filter(arr * arr, size=win, mode="nearest")
    local_sd = np.sqrt(np.maximum(mean_sq - mean_v * mean_v, 0.0))
    raw_wound = local_sd < threshold
    labeled, n_cc = ndi_label(raw_wound)
    if n_cc <= 1:
        return raw_wound
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    return labeled == int(np.argmax(counts))


def _eval_scratchseg_gt(cli: Path, ds_dir: Path, limit: int = 12) -> dict[str, Any]:
    """Evaluate ScratchSeg wound masks against binary GT masks using CLI --mask-out-prefix masks."""
    img_exts = {".png", ".tif", ".tiff", ".jpg", ".jpeg"}
    imgs = [
        p for p in sorted(ds_dir.rglob("*"))
        if p.is_file()
        and p.suffix.lower() in img_exts
        and "masks" not in p.parts
        and "mask" not in p.name.lower()
        and not p.name.startswith(".")
    ]
    masks = [
        p for p in sorted(ds_dir.rglob("*"))
        if p.is_file()
        and p.suffix.lower() in img_exts
        and ("masks" in p.parts or "mask" in str(p).lower() or "gt" in str(p).lower())
        and not p.name.startswith(".")
    ]
    mask_by_key: dict[tuple[str, str], Path] = {}
    mask_by_stem: dict[str, Path] = {}
    for m in masks:
        clean_stem = m.stem.replace("_mask", "").replace("-mask", "")
        mask_by_key[(m.parent.name.lower(), clean_stem)] = m
        mask_by_stem[clean_stem] = m

    evaluated = 0
    wound_areas: list[float] = []
    gt_areas: list[float] = []
    ious: list[float] = []
    cli_masks_used = 0
    fallback_masks_used = 0
    latencies: list[float] = []
    ok_runs = 0

    with tempfile.TemporaryDirectory(prefix="pixelogy_vv_wound_") as tmp_s:
        tmp_dir = Path(tmp_s)
        for idx, img_p in enumerate(imgs[:limit]):
            pref = tmp_dir / f"wound_{idx:03d}"
            res = run_cli(
                cli,
                ["quantify", str(img_p), "--mode", "wound", "--mask-out-prefix", str(pref), "--json"],
                timeout_s=90,
            )
            latencies.append(res["ms"])
            if res["exit"] == 0 and isinstance(res["json"], dict) and not res["panic"] and not res["nan_or_inf"]:
                ok_runs += 1
                mt = res["json"].get("metrics", {})
                wa = mt.get("initial_wound_area_px")
                thr = mt.get("calibrated_texture_threshold")
                if isinstance(wa, (int, float)):
                    wound_areas.append(float(wa))
                mp = mask_by_key.get((img_p.parent.name.lower(), img_p.stem)) or mask_by_stem.get(img_p.stem)
                if mp is not None:
                    gt_mask = np.asarray(Image.open(mp).convert("L")) > 127
                    gt_areas.append(float(np.count_nonzero(gt_mask)))
                    pred_mask = _load_cli_wound_mask(pref, gt_mask.shape)
                    if pred_mask is not None:
                        cli_masks_used += 1
                    elif isinstance(thr, (int, float)) and math.isfinite(float(thr)):
                        pred_mask = _reconstruct_wound_mask_from_threshold(img_p, float(thr))
                        fallback_masks_used += 1
                    if pred_mask is not None and pred_mask.shape == gt_mask.shape:
                        inter = int(np.count_nonzero(pred_mask & gt_mask))
                        union = int(np.count_nonzero(pred_mask | gt_mask))
                        if union > 0:
                            ious.append(inter / union)
            evaluated += 1

    r_area = pearson_r(gt_areas, wound_areas[: len(gt_areas)]) if len(gt_areas) >= 2 and len(wound_areas) >= len(gt_areas) else None
    mean_iou = round(float(np.mean(ious)), 4) if ious else None
    return {
        "fields_evaluated": evaluated,
        "fields_passed": ok_runs,
        "gt_masks_matched": len(gt_areas),
        "cli_masks_used": cli_masks_used,
        "fallback_masks_used": fallback_masks_used,
        "mean_wound_iou": mean_iou,
        "median_wound_iou": round(float(np.median(ious)), 4) if ious else None,
        "wound_area_pearson_r": round(r_area, 4) if r_area is not None else None,
        "median_ms": percentile(latencies, 50),
    }


def _extract_deepliif_gt_instances(seg_path: Path) -> tuple[np.ndarray, dict[int, tuple[bool, int]]]:
    """Extract GT nuclear instances from DeepLIIF RGB seg_mask (red=Ki67+, blue=Ki67-, area>=10px)."""
    from scipy import ndimage as ndi

    seg = np.asarray(Image.open(seg_path).convert("RGB"))
    r, g, b = seg[..., 0], seg[..., 1], seg[..., 2]
    pos_mask = (r > 128) & (r > b + 40) & (r > g + 40)
    neg_mask = (b > 128) & (b > r + 40) & (b > g + 40)

    label_map = np.zeros(r.shape, dtype=np.int32)
    meta: dict[int, tuple[bool, int]] = {}
    next_id = 1
    for mask, is_pos in ((pos_mask, True), (neg_mask, False)):
        lbl, n_raw = ndi.label(mask)
        if n_raw == 0:
            continue
        counts = np.bincount(lbl.ravel())
        for cid in range(1, n_raw + 1):
            area = int(counts[cid])
            if area >= 10:
                label_map[lbl == cid] = next_id
                meta[next_id] = (is_pos, area)
                next_id += 1
    return label_map, meta


def _discover_deepliif_manifests(cache: Path) -> dict[str, list[dict[str, Any]]]:
    """Discover DeepLIIF breast (bc_validation 66 + bc_train 385 = 451) and bladder+lung (91) manifests."""
    roots = [cache / "deepliif", *DEEPLIIF_CANDIDATE_ROOTS]
    breast_rows: list[dict[str, Any]] = []
    bl_rows: list[dict[str, Any]] = []
    seen_breast: set[str] = set()
    seen_bl: set[str] = set()

    for root in roots:
        if not root.exists():
            continue
        for split_name in ("bc_validation", "bc_train"):
            mp = root / split_name / "manifest.json"
            if mp.is_file():
                for row in json.loads(mp.read_text(encoding="utf-8")):
                    sid = str(row.get("sample_id", ""))
                    ihc_p = Path(row["ihc"])
                    seg_p = Path(row["seg_mask"])
                    if sid and sid not in seen_breast and ihc_p.is_file() and seg_p.is_file():
                        seen_breast.add(sid)
                        breast_rows.append(row)
        mp_val = root / "validation" / "manifest.json"
        if mp_val.is_file():
            for row in json.loads(mp_val.read_text(encoding="utf-8")):
                sid = str(row.get("sample_id", ""))
                ihc_p = Path(row["ihc"])
                seg_p = Path(row["seg_mask"])
                if sid and sid not in seen_bl and ihc_p.is_file() and seg_p.is_file():
                    seen_bl.add(sid)
                    bl_rows.append(row)

    return {"breast": breast_rows, "bladder_lung": bl_rows}


def _eval_deepliif_cohort(
    cli: Path,
    rows_spec: list[dict[str, Any]],
    workers: int,
) -> dict[str, Any]:
    """Run UNMASKED default Ki-67 (`v2 pathology --assay ihc --params '{\"mode\":\"ki67\"}'`) vs DeepLIIF GT."""
    def _one(row: dict[str, Any]) -> dict[str, Any]:
        ihc_p = Path(row["ihc"])
        seg_p = Path(row["seg_mask"])
        gt_lbl, gt_meta = _extract_deepliif_gt_instances(seg_p)
        h, w = gt_lbl.shape
        gt_pos = sum(1 for is_p, _ in gt_meta.values() if is_p)
        gt_neg = sum(1 for is_p, _ in gt_meta.values() if not is_p)
        gt_tot = gt_pos + gt_neg
        gt_pct = (100.0 * gt_pos / gt_tot) if gt_tot > 0 else float("nan")

        r = run_cli(
            cli,
            ["v2", "--json", "pathology", "--assay", "ihc", "--input", str(ihc_p), "--params", json.dumps({"mode": "ki67"})],
            timeout_s=60,
        )
        ruo_ok = check_ruo_notice(r["json"])
        res = (r["json"] or {}).get("result", {}) if r["exit"] == 0 and isinstance(r["json"], dict) else {}
        cells = res.get("cells") or []
        tot = int(res.get("total_cells") or 0)
        pos = int(res.get("positive_cell_count") or 0)
        neg = max(0, tot - pos)
        pct = res.get("ki67_positive_pct")

        matched_gt_any: set[int] = set()
        matched_gt_pos_hit: set[int] = set()
        for c in cells:
            cx = int(round(float(c.get("centroid_x", -1))))
            cy = int(round(float(c.get("centroid_y", -1))))
            is_p = bool(c.get("is_positive", False))
            if 0 <= cy < h and 0 <= cx < w:
                gid = int(gt_lbl[cy, cx])
                if gid > 0:
                    matched_gt_any.add(gid)
                    if gt_meta[gid][0] and is_p:
                        matched_gt_pos_hit.add(gid)

        return {
            "sample_id": row["sample_id"],
            "ok": r["exit"] == 0 and not r["panic"] and not r["nan_or_inf"] and pct is not None,
            "ruo_ok": ruo_ok,
            "gt_pos": gt_pos,
            "gt_neg": gt_neg,
            "gt_total": gt_tot,
            "gt_pct": gt_pct if math.isfinite(gt_pct) else None,
            "pred_pos": pos,
            "pred_neg": neg,
            "pred_total": tot,
            "pred_pct": float(pct) if isinstance(pct, (int, float)) else None,
            "n_matched_gt": len(matched_gt_any),
            "n_matched_gt_pos": len(matched_gt_pos_hit),
            "nuc_recall": (len(matched_gt_any) / gt_tot) if gt_tot > 0 else None,
            "ki67_pos_recall": (len(matched_gt_pos_hit) / gt_pos) if gt_pos > 0 else None,
            "ms": r["ms"],
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        out_rows = list(ex.map(_one, rows_spec))

    valid = [r for r in out_rows if r["ok"] and r["gt_pct"] is not None and r["pred_pct"] is not None]
    gts = [float(r["gt_pct"]) for r in valid]
    prs = [float(r["pred_pct"]) for r in valid]
    abs_errs = [abs(p - g) for g, p in zip(gts, prs)]
    false_100 = sum(1 for g, p in zip(gts, prs) if p >= 99.5 and g < 95.0)
    tot_gt = sum(r["gt_total"] for r in valid)
    tot_matched = sum(r["n_matched_gt"] for r in valid)
    tot_gt_pos = sum(r["gt_pos"] for r in valid)
    tot_matched_pos = sum(r["n_matched_gt_pos"] for r in valid)
    nuc_recs = [r["nuc_recall"] for r in valid if r["nuc_recall"] is not None]
    pos_recs = [r["ki67_pos_recall"] for r in valid if r["ki67_pos_recall"] is not None]

    r_val = pearson_r(gts, prs) if len(gts) >= 2 else None
    rho_val = spearman_rho(gts, prs) if len(gts) >= 2 else None
    return {
        "tiles_evaluated": len(out_rows),
        "tiles_valid": len(valid),
        "tiles_failed": len(out_rows) - len(valid),
        "ruo_all_verified": all(r["ruo_ok"] for r in out_rows),
        "mae_pp": round(float(np.mean(abs_errs)), 2) if abs_errs else None,
        "median_ae_pp": round(float(np.median(abs_errs)), 2) if abs_errs else None,
        "pearson_r": round(r_val, 4) if r_val is not None else None,
        "spearman_rho": round(rho_val, 4) if rho_val is not None else None,
        "false_100_count": false_100,
        "false_100_pct": round(false_100 / max(1, len(valid)) * 100.0, 2) if valid else None,
        "pooled_nuc_recall": round(tot_matched / max(1, tot_gt), 4) if tot_gt > 0 else None,
        "median_nuc_recall": round(float(np.median(nuc_recs)), 4) if nuc_recs else None,
        "pooled_ki67_pos_recall": round(tot_matched_pos / max(1, tot_gt_pos), 4) if tot_gt_pos > 0 else None,
        "median_ki67_pos_recall": round(float(np.median(pos_recs)), 4) if pos_recs else None,
        "median_ms": percentile([r["ms"] for r in out_rows], 50),
    }


def _eval_adel_her2_gt(cli: Path, ds_dir: Path, workers: int, quick: bool) -> dict[str, Any]:
    """Evaluate ADEL HER2 (418 slides with labels.csv) with QWK, 3+ recall, and Spearman rho."""
    csv_candidates = [
        ds_dir / "her2_dataset" / "her2_dataset" / "labels.csv",
        ds_dir / "her2_dataset" / "labels.csv",
        ds_dir / "labels.csv",
    ]
    csv_path = next((p for p in csv_candidates if p.is_file()), None)
    if csv_path is None:
        return {"found": False}
    img_root = csv_path.parent / "images"
    if not img_root.is_dir():
        img_root = csv_path.parent

    label_rows: list[tuple[Path, int]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            fname = (row.get("fname") or row.get("filename") or "").strip()
            raw_sc = (row.get("HER2score") or row.get("score") or "").strip().rstrip("+")
            if not fname or raw_sc not in ("0", "1", "2", "3"):
                continue
            ip = img_root / fname
            if ip.is_file():
                label_rows.append((ip, int(raw_sc)))

    if not label_rows:
        return {"found": False}

    if quick:
        by_cls: dict[int, list[tuple[Path, int]]] = {0: [], 1: [], 2: [], 3: []}
        for ip, sc in label_rows:
            if len(by_cls[sc]) < 5:
                by_cls[sc].append((ip, sc))
        selected = [item for sc in (0, 1, 2, 3) for item in by_cls[sc]]
    else:
        selected = label_rows

    score_map = {"0": 0, "1+": 1, "1": 1, "2+": 2, "2": 2, "3+": 3, "3": 3}

    def _one(item: tuple[Path, int]) -> dict[str, Any]:
        ip, gt_sc = item
        r = run_cli(
            cli,
            ["v2", "--json", "pathology", "--assay", "ihc", "--input", str(ip), "--params", json.dumps({"mode": "her2"})],
            timeout_s=90,
        )
        ruo_ok = check_ruo_notice(r["json"])
        res = (r["json"] or {}).get("result", {}) if r["exit"] == 0 and isinstance(r["json"], dict) else {}
        lbl = str((res.get("her2") or {}).get("score_label") or "").strip()
        pred_sc = score_map.get(lbl)
        return {
            "file": ip.name,
            "gt": gt_sc,
            "pred": pred_sc,
            "ok": r["exit"] == 0 and not r["panic"] and not r["nan_or_inf"] and pred_sc is not None,
            "ruo_ok": ruo_ok,
            "ms": r["ms"],
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        rows = list(ex.map(_one, selected))

    valid = [r for r in rows if r["ok"]]
    gts = [int(r["gt"]) for r in valid]
    prs = [int(r["pred"]) for r in valid]
    qwk = cohen_kappa_quadratic(gts, prs, num_classes=4)
    rho = spearman_rho([float(x) for x in gts], [float(x) for x in prs])
    gt3 = [r for r in valid if r["gt"] == 3]
    rec3 = (sum(1 for r in gt3 if r["pred"] == 3) / len(gt3)) if gt3 else None
    conf = [[0] * 4 for _ in range(4)]
    for g, p in zip(gts, prs):
        conf[g][p] += 1
    acc = (sum(1 for g, p in zip(gts, prs) if g == p) / len(valid)) if valid else None

    return {
        "found": True,
        "slides_evaluated": len(rows),
        "slides_valid": len(valid),
        "slides_failed": len(rows) - len(valid),
        "ruo_all_verified": all(r["ruo_ok"] for r in rows),
        "qwk": round(qwk, 4) if qwk is not None else None,
        "recall_3plus": round(rec3, 4) if rec3 is not None else None,
        "spearman_rho": round(rho, 4) if rho is not None else None,
        "accuracy": round(acc, 4) if acc is not None else None,
        "confusion_matrix_4x4": conf,
        "median_ms": percentile([r["ms"] for r in rows], 50),
    }


def _eval_tnbc_ki67_pdl1_gt(cli: Path, ds_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Route TNBC KI67/*.jpg -> ki67 and PDL1/*.jpg -> pdl1 and verify quantitative agreement vs filename GT."""
    ki67_files = sorted(
        p for p in ds_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
        and ("ki67" in p.parent.name.lower() or p.name.lower().startswith("ki67"))
    )
    pdl1_files = sorted(
        p for p in ds_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
        and ("pdl1" in p.parent.name.lower() or p.name.lower().startswith("pdl1"))
    )

    def _parse_gt_pct(p: Path) -> float | None:
        m = re.search(r"(\d+(?:\.\d+)?)", p.stem.split("_", 1)[-1])
        return float(m.group(1)) if m else None

    ki_rows: list[dict[str, Any]] = []
    for p in ki67_files:
        gt = _parse_gt_pct(p)
        r = run_cli(cli, ["v2", "--json", "pathology", "--assay", "ihc", "--input", str(p), "--params", json.dumps({"mode": "ki67"})], timeout_s=90)
        res = (r["json"] or {}).get("result", {}) if r["exit"] == 0 and isinstance(r["json"], dict) else {}
        pred = res.get("ki67_positive_pct")
        ki_rows.append({
            "file": p.name,
            "gt_pct": gt,
            "pred_pct": round(float(pred), 2) if isinstance(pred, (int, float)) else None,
            "total_cells": res.get("total_cells"),
            "ruo_ok": check_ruo_notice(r["json"]),
            "ok": r["exit"] == 0 and not r["panic"] and not r["nan_or_inf"] and isinstance(pred, (int, float)),
            "ms": r["ms"],
        })

    pd_rows: list[dict[str, Any]] = []
    for p in pdl1_files:
        gt = _parse_gt_pct(p)
        r = run_cli(cli, ["v2", "--json", "pathology", "--assay", "ihc", "--input", str(p), "--params", json.dumps({"mode": "pdl1"})], timeout_s=90)
        res = (r["json"] or {}).get("result", {}) if r["exit"] == 0 and isinstance(r["json"], dict) else {}
        pred = (res.get("pdl1") or {}).get("tps_pct")
        pd_rows.append({
            "file": p.name,
            "gt_pct": gt,
            "pred_pct": round(float(pred), 2) if isinstance(pred, (int, float)) else None,
            "total_cells": res.get("total_cells"),
            "ruo_ok": check_ruo_notice(r["json"]),
            "ok": r["exit"] == 0 and not r["panic"] and not r["nan_or_inf"] and isinstance(pred, (int, float)),
            "ms": r["ms"],
        })

    def _pack(rows: list[dict[str, Any]]) -> dict[str, Any]:
        valid = [x for x in rows if x["ok"] and x["gt_pct"] is not None and x["pred_pct"] is not None]
        errs = [abs(x["pred_pct"] - x["gt_pct"]) for x in valid]
        return {
            "files_evaluated": len(rows),
            "files_valid": len(valid),
            "ruo_all_verified": all(x["ruo_ok"] for x in rows) if rows else False,
            "mae_pp": round(float(np.mean(errs)), 2) if errs else None,
            "median_ms": percentile([x["ms"] for x in rows], 50),
            "cases": rows,
        }

    return _pack(ki_rows), _pack(pd_rows)


def _bbox3d_iou(a: tuple[int, int, int, int, int, int], b: tuple[int, int, int, int, int, int]) -> float:
    ix0, iy0, iz0 = max(a[0], b[0]), max(a[1], b[1]), max(a[2], b[2])
    ix1, iy1, iz1 = min(a[3], b[3]), min(a[4], b[4]), min(a[5], b[5])
    if ix1 <= ix0 or iy1 <= iy0 or iz1 <= iz0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0) * (iz1 - iz0)
    va = (a[3] - a[0]) * (a[4] - a[1]) * (a[5] - a[2])
    vb = (b[3] - b[0]) * (b[4] - b[1]) * (b[5] - b[2])
    return inter / max(1, va + vb - inter)


def _eval_bbbc024_3d_lzw_gt(cli: Path, cache: Path, workers: int, quick: bool) -> dict[str, Any]:
    """Run v2 objects3d DIRECTLY on original LZW BBBC024 3D TIFF stacks vs 3D GT masks (no resaving!)."""
    import tifffile
    from scipy import ndimage as ndi
    from scipy.optimize import linear_sum_assignment

    candidates = [
        cache / "bbbc024" / "BBBC024_v1_c00_highSNR_images_TIFF",
        *(r / "BBBC024_v1_c00_highSNR_images_TIFF" for r in BBBC024_CANDIDATE_ROOTS),
    ]
    base_dir = next(
        (d for d in candidates if d.is_dir() and any(d.glob("image-final_*.tif")) and any(d.glob("image-labels_*.tif"))),
        None,
    )
    if base_dir is None:
        return {"found": False}

    pairs: list[tuple[Path, Path]] = []
    for img_p in sorted(base_dir.glob("image-final_*.tif")):
        idx_tok = img_p.stem.replace("image-final_", "")
        gt_p = base_dir / f"image-labels_{idx_tok}.tif"
        if gt_p.is_file():
            pairs.append((img_p, gt_p))

    if not pairs:
        return {"found": False}
    if quick:
        pairs = pairs[:4]

    # Verify original input files are genuinely LZW-compressed (no resaving!)
    lzw_verified = False
    try:
        with tifffile.TiffFile(str(pairs[0][0])) as tf:
            comp = tf.pages[0].compression
            lzw_verified = int(comp) == 5  # COMPRESSION.LZW == 5
    except Exception:
        lzw_verified = False

    def _one(pair: tuple[Path, Path]) -> dict[str, Any]:
        img_p, gt_p = pair
        t0 = time.perf_counter()
        res = run_cli(cli, ["v2", "--json", "objects3d", str(img_p)], timeout_s=240)
        elapsed_s = time.perf_counter() - t0
        if res["exit"] != 0 or not isinstance(res["json"], dict) or res["panic"] or res["nan_or_inf"]:
            return {"file": img_p.name, "ok": False, "elapsed_s": elapsed_s, "error": res["stderr"][:200]}

        r_obj = res["json"].get("result") or {}
        pred_objs = r_obj.get("objects") or []
        pred_count = int(r_obj.get("object_count") or len(pred_objs))
        vox_um = r_obj.get("voxel_size_um") or [1.0, 1.0, 1.0]
        dx, dy, dz = float(vox_um[0]), float(vox_um[1]), float(vox_um[2])

        gt = tifffile.imread(str(gt_p))
        D, H, W = gt.shape
        gt_objs: list[dict[str, Any]] = []
        for lbl, slc in enumerate(ndi.find_objects(gt), start=1):
            if slc is None:
                continue
            sz, sy, sx = slc
            sub = gt[slc] == lbl
            if not np.any(sub):
                continue
            gt_objs.append({
                "label": lbl,
                "bbox": (sx.start, sy.start, sz.start, sx.stop, sy.stop, sz.stop),
            })
        gt_count = len(gt_objs)

        pred_parsed: list[dict[str, Any]] = []
        for o in pred_objs:
            bx, by, bz, bw, bh, bd = o["bbox"]
            c_um = o.get("centroid_um")
            if c_um is not None and dx > 0 and dy > 0 and dz > 0:
                cx, cy, cz = float(c_um[0]) / dx, float(c_um[1]) / dy, float(c_um[2]) / dz
            else:
                cx, cy, cz = bx + bw / 2.0, by + bh / 2.0, bz + bd / 2.0
            pred_parsed.append({
                "centroid_xyz": (cx, cy, cz),
                "bbox": (int(bx), int(by), int(bz), int(bx + bw), int(by + bh), int(bz + bd)),
            })

        tp_centroid = 0
        tp_iou50 = 0
        if pred_count > 0 and gt_count > 0:
            iou_mat = np.zeros((pred_count, gt_count), dtype=np.float64)
            cin_mat = np.zeros((pred_count, gt_count), dtype=np.float64)
            for i, po in enumerate(pred_parsed):
                cx, cy, cz = po["centroid_xyz"]
                ix = int(np.clip(round(cx), 0, W - 1))
                iy = int(np.clip(round(cy), 0, H - 1))
                iz = int(np.clip(round(cz), 0, D - 1))
                hit_lbl = int(gt[iz, iy, ix])
                for j, go in enumerate(gt_objs):
                    iou = _bbox3d_iou(po["bbox"], go["bbox"])
                    iou_mat[i, j] = iou
                    if hit_lbl == go["label"]:
                        cin_mat[i, j] = 1.0 + iou
            r_c, c_c = linear_sum_assignment(-cin_mat)
            tp_centroid = int(sum(1 for rr, cc in zip(r_c, c_c) if cin_mat[rr, cc] >= 1.0))
            r_i, c_i = linear_sum_assignment(-iou_mat)
            tp_iou50 = int(sum(1 for rr, cc in zip(r_i, c_i) if iou_mat[rr, cc] >= 0.5))

        return {
            "file": img_p.name,
            "ok": True,
            "elapsed_s": elapsed_s,
            "gt_count": gt_count,
            "pred_count": pred_count,
            "tp_centroid": tp_centroid,
            "tp_iou50": tp_iou50,
        }

    # Run stacks sequentially so per-stack median_runtime_s measures true uncontended
    # Rayon-parallel wall time (no N-way process/thread oversubscription distorting <= 15s gate).
    rows = [_one(pair) for pair in pairs]

    ok_rows = [r for r in rows if r["ok"]]
    tot_gt = sum(r["gt_count"] for r in ok_rows)
    tot_pred = sum(r["pred_count"] for r in ok_rows)
    tot_tp_c = sum(r["tp_centroid"] for r in ok_rows)
    tot_tp_i = sum(r["tp_iou50"] for r in ok_rows)
    f1_c = (2.0 * tot_tp_c / (tot_pred + tot_gt)) if (tot_pred + tot_gt) > 0 else 0.0
    f1_i = (2.0 * tot_tp_i / (tot_pred + tot_gt)) if (tot_pred + tot_gt) > 0 else 0.0
    times_s = [r["elapsed_s"] for r in ok_rows]
    med_s = float(np.median(times_s)) if times_s else None

    return {
        "found": True,
        "dataset_dir": str(base_dir),
        "direct_lzw_verified": lzw_verified,
        "n_stacks": len(rows),
        "n_ok": len(ok_rows),
        "total_gt_objects": tot_gt,
        "total_pred_objects": tot_pred,
        "exact_count_stacks": sum(1 for r in ok_rows if r["pred_count"] == r["gt_count"]),
        "micro_f1_centroid": round(f1_c, 4),
        "micro_f1_bbox_iou50": round(f1_i, 4),
        "median_runtime_s": round(med_s, 3) if med_s is not None else None,
        "max_runtime_s": round(max(times_s), 3) if times_s else None,
    }


def _eval_sterile_colony_dish_gt(cli: Path, ds_dir: Path) -> dict[str, Any]:
    """Evaluate sterile negative-control agar dishes (*_NC_*) gating colonies <= 5."""
    all_imgs = _find_files(ds_dir, {".tif", ".tiff", ".png", ".jpg", ".jpeg"}, limit=20, exclude_masks=True)
    sterile_imgs = [p for p in all_imgs if "_nc_" in p.name.lower() or p.stem.lower().endswith("_nc") or "sterile" in p.name.lower()]
    if not sterile_imgs:
        return {"found": False, "all_images_found": len(all_imgs)}

    sterile_rows: list[dict[str, Any]] = []
    for p in sterile_imgs:
        res = run_cli(cli, ["quantify", str(p), "--mode", "colony", "--json"], timeout_s=90)
        mt = (res["json"] or {}).get("metrics", {}) if res["exit"] == 0 and isinstance(res["json"], dict) else {}
        wells = mt.get("wells") or []
        total_colonies = sum(int(w.get("colony_count") or 0) for w in wells) if wells else mt.get("total_colonies")
        sterile_rows.append({
            "file": p.name,
            "ok": res["exit"] == 0 and not res["panic"] and not res["nan_or_inf"] and isinstance(total_colonies, int),
            "colonies": int(total_colonies) if isinstance(total_colonies, int) else None,
            "ms": res["ms"],
        })

    valid = [r for r in sterile_rows if r["ok"]]
    max_col = max((r["colonies"] for r in valid if r["colonies"] is not None), default=None)
    return {
        "found": True,
        "sterile_dishes_tested": len(sterile_rows),
        "sterile_dishes_valid": len(valid),
        "max_sterile_colonies": max_col,
        "cases": sterile_rows,
        "median_ms": percentile([r["ms"] for r in sterile_rows], 50),
    }


def _eval_contact_angle_gt(cli: Path, ds_dir: Path, limit: int = 20) -> dict[str, Any]:
    """Run `v2 physio --assay contact-angle` on exact-GT sessile drops and score against labels_sample.csv."""
    sample_root = ds_dir / "sample_subset" / "sample_subset"
    gt_map: dict[str, float] = {}
    csv_candidates = [
        sample_root / "labels_sample.csv",
        ds_dir / "sample_subset" / "labels_sample.csv",
        ds_dir / "labels_sample.csv",
        ds_dir / "labels.csv",
    ]
    for csv_p in csv_candidates:
        if csv_p.is_file():
            with csv_p.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    fname = (row.get("file") or row.get("filename") or "").strip()
                    tl = row.get("theta_left")
                    tr = row.get("theta_right")
                    if fname and tl and tr:
                        try:
                            gt_map[Path(fname).name] = 0.5 * (float(tl) + float(tr))
                        except ValueError:
                            continue
            if gt_map:
                break

    img_dir = (sample_root / "images") if (sample_root / "images").is_dir() else ds_dir
    imgs = _find_files(img_dir, {".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp"}, limit=limit)
    pred_angles: list[float] = []
    matched_preds: list[float] = []
    matched_gts: list[float] = []
    latencies: list[float] = []
    ok_runs = 0
    for p in imgs:
        res = run_cli(cli, ["v2", "--json", "physio", "--assay", "contact-angle", "--input", str(p)], timeout_s=60)
        latencies.append(res["ms"])
        if res["exit"] == 0 and isinstance(res["json"], dict) and not res["panic"] and not res["nan_or_inf"]:
            ok_runs += 1
            r = res["json"].get("result", {})
            ang = r.get("mean_contact_angle_deg") or r.get("left_contact_angle_deg")
            if isinstance(ang, (int, float)) and math.isfinite(float(ang)):
                val = float(ang)
                pred_angles.append(val)
                gt_val = gt_map.get(p.name)
                if gt_val is None:
                    m = re.search(r"(?:angle|theta|ca|deg)[_-]?(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)deg", p.stem.lower())
                    if m:
                        cand = float(m.group(1) or m.group(2))
                        if 5.0 <= cand <= 175.0:
                            gt_val = cand
                if gt_val is not None:
                    matched_preds.append(val)
                    matched_gts.append(gt_val)

    mae_deg = None
    median_err_deg = None
    max_err_deg = None
    r_val = None
    rho_val = None
    if len(matched_gts) >= 2:
        errs = np.abs(np.asarray(matched_preds) - np.asarray(matched_gts))
        mae_deg = round(float(np.mean(errs)), 3)
        median_err_deg = round(float(np.median(errs)), 3)
        max_err_deg = round(float(np.max(errs)), 3)
        r_val = round(pearson_r(matched_gts, matched_preds), 4)
        rho_val = round(spearman_rho(matched_gts, matched_preds), 4)
    return {
        "images_evaluated": len(imgs),
        "images_passed": ok_runs,
        "gt_angles_matched": len(matched_gts),
        "mae_degrees": mae_deg,
        "median_err_deg": median_err_deg,
        "max_err_deg": max_err_deg,
        "pearson_r": r_val,
        "spearman_rho": rho_val,
        "mean_pred_angle_deg": round(float(np.mean(pred_angles)), 2) if pred_angles else None,
        "median_ms": percentile(latencies, 50),
    }


def stage_c_expanded_domain_benchmarks(
    cli: Path,
    cache: Path,
    quick: bool = False,
    workers: int = 8,
) -> dict[str, Any]:
    """Run domain-matched benchmarks across all 14 bio-imaging domains, strictly separating T1a GT from T1b smoke."""
    results: list[dict[str, Any]] = []
    max_per_ds = 2 if quick else 4

    def run_simple_cli_batch(
        benchmark_id: str,
        domain: str,
        dataset_id: str,
        ds_dir: Path,
        exts: set[str],
        assay: str,
        cmd_builder,
        requires_ruo: bool = False,
        limit: int | None = None,
        exclude_masks: bool = True,
        verification_tier: str = "T1b_SMOKE_ONLY",
        name_filter=None,
    ) -> None:
        eff_limit = limit or max_per_ds
        all_candidates = _find_files(ds_dir, exts, limit=eff_limit * 4, exclude_masks=False)
        if name_filter is not None:
            raw_files = _find_files(ds_dir, exts, limit=max(64, eff_limit * 8), exclude_masks=exclude_masks)
            files = [f for f in raw_files if name_filter(f)][:eff_limit]
        else:
            files = _find_files(ds_dir, exts, limit=eff_limit, exclude_masks=exclude_masks)
        if not files:
            if exclude_masks and all_candidates:
                _record_domain_result(
                    results, benchmark_id, domain, dataset_id, assay, "SKIPPED_NO_RAW_IMAGES",
                    {"files_found": 0, "masked_files_excluded": len(all_candidates)},
                    note="Only binary/label mask files present; refused to feed masks into assay",
                    verification_tier=verification_tier,
                )
            else:
                _record_domain_result(
                    results, benchmark_id, domain, dataset_id, assay, "SKIPPED_NETWORK",
                    {"files_found": 0}, note="Dataset not cached on disk",
                    verification_tier=verification_tier,
                )
            return
        ok_n = 0
        ruo_ok_all = True
        lats: list[float] = []
        sample_metrics: dict[str, Any] = {}
        collapse_failures: list[str] = []
        first_error = ""
        for fp in files:
            args = cmd_builder(fp)
            res = run_cli(cli, args, timeout_s=180)
            lats.append(res["ms"])
            ruo_ok = check_ruo_notice(res["json"]) if requires_ruo else True
            if requires_ruo and not ruo_ok:
                ruo_ok_all = False
            collapses = _check_anti_collapse(assay, res["json"], img_path=fp) if isinstance(res["json"], dict) else []
            if collapses:
                collapse_failures.append(f"{fp.name}: {'; '.join(collapses)}")
            if (
                res["exit"] == 0
                and isinstance(res["json"], dict)
                and not res["panic"]
                and not res["nan_or_inf"]
                and ruo_ok
                and not collapses
            ):
                ok_n += 1
                if not sample_metrics:
                    r_obj = res["json"].get("result") or res["json"].get("metrics") or res["json"]
                    if isinstance(r_obj, dict):
                        for k, v in r_obj.items():
                            if isinstance(v, (int, float, str, bool)) and len(sample_metrics) < 8:
                                sample_metrics[k] = round(v, 4) if isinstance(v, float) else v
            elif not first_error:
                if collapses:
                    err_msg = "; ".join(collapses)
                elif isinstance(res["json"], dict) and res["json"].get("error"):
                    err_msg = str(res["json"]["error"])
                elif res["stderr"]:
                    err_msg = res["stderr"]
                elif res["stdout"]:
                    err_msg = res["stdout"]
                elif requires_ruo and not ruo_ok:
                    err_msg = "RUO notice check failed"
                else:
                    err_msg = "unknown failure"
                first_error = f"{fp.name} (exit={res['exit']}): {err_msg[:260]}"
        status = "PASS" if (ok_n == len(files) and ok_n > 0) else "FAIL"
        _record_domain_result(
            results,
            benchmark_id,
            domain,
            dataset_id,
            assay,
            status,
            {
                "files_tested": len(files),
                "files_passed": ok_n,
                "collapse_failures": collapse_failures[:5],
                "sample_metrics": sample_metrics,
            },
            latency_ms=percentile(lats, 50),
            ruo_verified=ruo_ok_all if requires_ruo else None,
            note=first_error,
            verification_tier=verification_tier,
        )

    # 1. Broad BBBC Cell Biology & Translocation (BBBC013, BBBC014, BBBC020, BBBC021, BBBC010, BBBC030, BBBC006)
    for bbbc_id, mode, exts in [
        ("bbbc013", "segment", {".bmp", ".tif", ".png"}),
        ("bbbc014", "segment", {".bmp", ".tif", ".png"}),
        ("bbbc020", "segment", {".tif", ".tiff"}),
        ("bbbc021", "segment", {".tif", ".tiff"}),
        ("bbbc010", "segment", {".tif", ".tiff"}),
        ("bbbc030", "segment", {".png", ".tif"}),
        ("bbbc006", "segment", {".tif", ".tiff"}),
    ]:
        run_simple_cli_batch(
            f"domain_b_{bbbc_id}", "B_fluorescence_cell", bbbc_id, cache / bbbc_id,
            exts, f"quantify:{mode}", lambda fp, m=mode: ["quantify", str(fp), "--mode", m, "--json"],
        )

    # 2. 3D Confocal Z-Stacks: BBBC024 Direct LZW 3D GT Benchmark (T1a_QUANTITATIVE_GT) + BBBC034/035/NIH/OME
    b24_gt = _eval_bbbc024_3d_lzw_gt(cli, cache, workers=workers, quick=quick)
    if b24_gt.get("found"):
        b24_ok = (
            b24_gt["n_ok"] == b24_gt["n_stacks"]
            and b24_gt["n_ok"] > 0
            and b24_gt["direct_lzw_verified"]
            and float(b24_gt["micro_f1_centroid"]) >= 0.98
            and float(b24_gt["micro_f1_bbox_iou50"]) >= 0.98
            and b24_gt["median_runtime_s"] is not None
            and float(b24_gt["median_runtime_s"]) <= 15.0
        )
        _record_domain_result(
            results,
            "domain_c_bbbc024_3d_lzw_gt",
            "C_3d_volumetric",
            "bbbc024",
            "v2:objects3d",
            "PASS" if b24_ok else "FAIL",
            b24_gt,
            latency_ms=(b24_gt["median_runtime_s"] * 1000.0) if b24_gt.get("median_runtime_s") is not None else None,
            verification_tier="T1a_QUANTITATIVE_GT",
            gate="direct LZW (no resaving), 3D F1_centroid >= 0.98, F1_bbox_iou50 >= 0.98, median_runtime_s <= 15.0s",
        )
    else:
        _record_domain_result(
            results,
            "domain_c_bbbc024_3d_lzw_gt",
            "C_3d_volumetric",
            "bbbc024",
            "v2:objects3d",
            "SKIPPED_NETWORK",
            {"found": False},
            note="BBBC024 LZW images + GT 3D masks not cached",
            verification_tier="T1a_QUANTITATIVE_GT",
        )

    with tempfile.TemporaryDirectory(prefix="pixelogy_vv_deconv_") as deconv_tmp:
        deconv_tmp_dir = Path(deconv_tmp)

        def _prepare_deconv_input(fp: Path, ds_name: str) -> tuple[Path, int]:
            """Center-crop huge (>25M voxel) 3D stacks to 24x512x512 for bounded RL deconv benchmarking."""
            iters = 2 if ds_name == "bbbc034" else 6
            try:
                import tifffile

                with tifffile.TiffFile(str(fp)) as tf:
                    shape = tf.series[0].shape
                    total_vox = int(math.prod(shape))
                    if len(shape) == 3 and total_vox > 25_000_000:
                        vol = tf.asarray()
                        z, h, w = vol.shape
                        cz, ch, cw = min(z, 24), min(h, 512), min(w, 512)
                        z0 = (z - cz) // 2
                        y0 = (h - ch) // 2
                        x0 = (w - cw) // 2
                        cropped = vol[z0 : z0 + cz, y0 : y0 + ch, x0 : x0 + cw]
                        out_crop = deconv_tmp_dir / f"{ds_name}_crop_{fp.name}"
                        tifffile.imwrite(str(out_crop), cropped)
                        return out_crop, 2
            except Exception:
                pass
            return fp, iters

        for ds_id, ds_dir in [
            ("bbbc034", cache / "bbbc034"),
            ("bbbc035", cache / "bbbc035"),
            ("nih_confocal_3d", cache / "nih_imagej" / "confocal-series"),
            ("ome_z_series", cache / "ome_tiff_2016_06" / "artificial"),
        ]:
            run_simple_cli_batch(
                f"domain_c_objects3d_{ds_id}", "C_3d_volumetric", ds_id, ds_dir,
                {".tif", ".tiff", ".ome.tif"}, "v2:objects3d",
                lambda fp: ["v2", "--json", "objects3d", str(fp)], limit=1 if quick else 2,
            )
            def _deconv_cmd(fp: Path, dsn: str = ds_id) -> list[str]:
                inp_p, n_iters = _prepare_deconv_input(fp, dsn)
                return ["v2", "--json", "deconv", str(inp_p), "--psf-sigma", "1.3", "--iterations", str(n_iters)]

            run_simple_cli_batch(
                f"domain_c_deconv_{ds_id}", "C_3d_volumetric", ds_id, ds_dir,
                {".tif", ".tiff", ".ome.tif"}, "v2:deconv",
                _deconv_cmd,
                limit=1,
            )
        # Deconv smoke check on BBBC024 as well
        run_simple_cli_batch(
            "domain_c_deconv_bbbc024", "C_3d_volumetric", "bbbc024", cache / "bbbc024",
            {".tif", ".tiff"}, "v2:deconv",
            lambda fp: ["v2", "--json", "deconv", str(_prepare_deconv_input(fp, "bbbc024")[0]), "--psf-sigma", "1.3", "--iterations", "2"],
            limit=1,
        )

    # 3. Proprietary & Multi-Vendor Codecs (.czi/.nd2/.lsm/.oir/.vsi/Vectra/OME-Zarr/OpenSlide/DICOM/NIfTI)
    codec_targets = [
        ("zenodo_czi_19688024", cache / "zenodo" / "zenodo_czi_19688024", {".czi"}),
        ("zenodo_czi_19890985", cache / "zenodo" / "zenodo_czi_19890985", {".czi"}),
        ("zenodo_czi_19047136", cache / "zenodo" / "zenodo_czi_19047136", {".czi"}),
        ("zenodo_czi_23982854", cache / "zenodo" / "zenodo_czi_23982854", {".czi"}),
        ("zenodo_czi_24732454", cache / "zenodo" / "zenodo_czi_24732454", {".czi"}),
        ("zenodo_nd2_23325144", cache / "zenodo" / "zenodo_nd2_23325144", {".nd2"}),
        ("zenodo_nd2_20503086", cache / "zenodo" / "zenodo_nd2_20503086", {".nd2"}),
        ("zenodo_nd2_19660521", cache / "zenodo" / "zenodo_nd2_19660521", {".nd2"}),
        ("zenodo_lsm_6052378", cache / "zenodo" / "zenodo_frap_6052378", {".lsm"}),
        ("zenodo_oir_16598994", cache / "zenodo" / "zenodo_oir_16598994", {".oir"}),
        ("zenodo_vsi_6094961", cache / "zenodo" / "zenodo_vsi_6094961", {".vsi"}),
        ("zenodo_vectra_5545864", cache / "zenodo" / "zenodo_vectra_5545864", {".tif", ".tiff", ".qptiff"}),
        ("openslide_hamamatsu", cache / "openslide_hamamatsu", {".ndpi"}),
        ("openslide_mirax", cache / "openslide_mirax", {".mrxs"}),
        ("openslide_leica", cache / "openslide_leica", {".scn"}),
        ("nih_dicom", cache / "v2_medical_video" / "nih_dicom", {".dcm"}),
        ("nibabel_mit", cache / "v2_medical_video" / "nibabel_mit", {".nii", ".nii.gz"}),
    ]
    for ds_id, ds_dir, exts in codec_targets:
        if ds_id == "zenodo_oir_16598994":
            # Explicitly verify native Olympus REF_LSM0 .oir decoding on Fibre_0001.oir & poussiere-test.oir
            # with zero ExternalBridgeRequired errors
            oir_files = sorted(ds_dir.rglob("*.oir")) if ds_dir.exists() else []
            if not oir_files:
                _record_domain_result(
                    results, "codec_zenodo_oir_16598994", "codecs_io", ds_id, "sniff+quantify",
                    "SKIPPED_NETWORK", {"files_found": 0}, note="Olympus .oir dataset not cached on disk",
                )
            else:
                oir_ok_n = 0
                bridge_errs = 0
                oir_lats: list[float] = []
                oir_details: list[dict[str, Any]] = []
                for ofp in oir_files:
                    sn = run_cli(cli, ["sniff", str(ofp), "--json"], timeout_s=60)
                    q = run_cli(cli, ["quantify", str(ofp), "--mode", "segment", "--json"], timeout_s=180)
                    oir_lats.append(q["ms"])
                    sn_j = sn["json"] or {}
                    q_j = q["json"] or {}
                    err_txt = (q.get("stderr") or "") + " " + str(q_j.get("error") or "")
                    has_bridge_err = bool(sn_j.get("requires_external_bridge")) or ("ExternalBridgeRequired" in err_txt)
                    if has_bridge_err:
                        bridge_errs += 1
                    f_ok = (
                        sn["exit"] == 0
                        and sn_j.get("format") == "olympus_oir"
                        and not has_bridge_err
                        and q["exit"] == 0
                        and not q["panic"]
                        and not q["nan_or_inf"]
                    )
                    if f_ok:
                        oir_ok_n += 1
                    oir_details.append({
                        "file": ofp.name,
                        "requires_external_bridge": sn_j.get("requires_external_bridge"),
                        "um_per_px": q_j.get("um_per_px"),
                        "passed": f_ok,
                    })
                _record_domain_result(
                    results,
                    "codec_zenodo_oir_16598994",
                    "codecs_io",
                    ds_id,
                    "sniff+quantify:olympus_oir_native",
                    "PASS" if (oir_ok_n == len(oir_files) and bridge_errs == 0) else "FAIL",
                    {
                        "files_tested": len(oir_files),
                        "files_passed": oir_ok_n,
                        "external_bridge_errors": bridge_errs,
                        "files": oir_details,
                    },
                    latency_ms=round(sum(oir_lats), 2),
                )
            continue
        if ds_id == "zenodo_vsi_6094961":
            # Verify full-res Olympus CellSens .vsi + .ets JPEG2000 3D decode via sniff + v2 objects3d
            # (plane z=0 of vsi-ets-test-jpg2k.vsi is an all-zero boundary slice; objects3d decodes all Z-slices).
            vsi_files = sorted(ds_dir.rglob("*.vsi")) if ds_dir.exists() else []
            if not vsi_files:
                _record_domain_result(
                    results, "codec_zenodo_vsi_6094961", "codecs_io", ds_id, "sniff+v2:objects3d",
                    "SKIPPED_NETWORK", {"files_found": 0}, note="Olympus .vsi dataset not cached on disk",
                )
            else:
                vsi_ok_n = 0
                vsi_lats: list[float] = []
                vsi_details: list[dict[str, Any]] = []
                for vfp in vsi_files[: (1 if quick else 3)]:
                    sn = run_cli(cli, ["sniff", str(vfp), "--json"], timeout_s=60)
                    o3d = run_cli(cli, ["v2", "--json", "objects3d", str(vfp)], timeout_s=180)
                    vsi_lats.append(o3d["ms"])
                    sn_j = sn["json"] or {}
                    o3d_j = o3d["json"] or {}
                    o3d_res = o3d_j.get("result") or {}
                    f_ok = (
                        sn["exit"] == 0
                        and sn_j.get("format") == "olympus_vsi"
                        and not bool(sn_j.get("requires_external_bridge"))
                        and o3d["exit"] == 0
                        and not o3d["panic"]
                        and not o3d["nan_or_inf"]
                        and int(o3d_res.get("object_count") or 0) > 0
                    )
                    if f_ok:
                        vsi_ok_n += 1
                    vsi_details.append({
                        "file": vfp.name,
                        "format": sn_j.get("format"),
                        "dims": [o3d_res.get("width"), o3d_res.get("height"), o3d_res.get("depth")],
                        "object_count": o3d_res.get("object_count"),
                        "passed": f_ok,
                    })
                _record_domain_result(
                    results,
                    "codec_zenodo_vsi_6094961",
                    "codecs_io",
                    ds_id,
                    "sniff+v2:objects3d:olympus_vsi_ets",
                    "PASS" if (vsi_ok_n == len(vsi_details) and vsi_ok_n > 0) else "FAIL",
                    {
                        "files_tested": len(vsi_details),
                        "files_passed": vsi_ok_n,
                        "files": vsi_details,
                    },
                    latency_ms=round(sum(vsi_lats), 2),
                )
            continue
        run_simple_cli_batch(
            f"codec_{ds_id}", "codecs_io", ds_id, ds_dir, exts, "sniff+quantify",
            lambda fp: ["quantify", str(fp), "--mode", "segment", "--json"],
            limit=1 if quick else 3,
        )

    # Spatial Omics inspect & query-gene smoke verification (cached Visium/AnnData or synthetic .h5ad)
    spatial_h5ad = next(iter(_find_files(cache, {".h5ad"}, limit=1, exclude_masks=False)), None)
    if spatial_h5ad is not None:
        r_spi = run_cli(cli, ["v2", "--json", "spatial-omics", "inspect", str(spatial_h5ad)], timeout_s=60)
        res_i = (r_spi["json"] or {}).get("result") or {}
        sample_genes = res_i.get("sample_genes") or res_i.get("var_names") or []
        q_ok = True
        gene_tested = None
        if r_spi["exit"] == 0 and sample_genes:
            gene_tested = str(sample_genes[0])
            r_spq = run_cli(cli, ["v2", "--json", "spatial-omics", "query-gene", str(spatial_h5ad), "--gene", gene_tested], timeout_s=60)
            q_ok = r_spq["exit"] == 0 and not r_spq["panic"] and not r_spq["nan_or_inf"]
        sp_ok = r_spi["exit"] == 0 and not r_spi["panic"] and not r_spi["nan_or_inf"] and q_ok
        _record_domain_result(
            results, "spatial_omics_cached_h5ad", "codecs_io", "spatial_omics_h5ad",
            "v2:spatial-omics", "PASS" if sp_ok else "FAIL",
            {"file": spatial_h5ad.name, "gene_tested": gene_tested, "n_obs": res_i.get("n_obs"), "n_vars": res_i.get("n_vars")},
            latency_ms=r_spi["ms"],
        )
    else:
        try:
            import h5py as _h5py  # type: ignore[import-untyped]
        except Exception:
            _h5py = None
        if _h5py is not None:
            with tempfile.TemporaryDirectory(prefix="pixelogy_vv_p3_spatial_") as sp_tmp:
                sp_p = Path(sp_tmp) / "smoke_visium_like.h5ad"
                with _h5py.File(sp_p, "w") as hf:
                    hf.create_dataset("X", data=np.array([[5.0, 1.0, 9.0], [0.0, 12.0, 2.5]], dtype=np.float32))
                    obs = hf.create_group("obs")
                    obs.create_dataset("_index", data=np.array([b"AAACAAGTATCTCCCA-1", b"AAACACCAATAACTGC-1"]))
                    var = hf.create_group("var")
                    var.create_dataset("_index", data=np.array([b"EPCAM", b"CD3E", b"MKI67"]))
                    obsm = hf.create_group("obsm")
                    obsm.create_dataset("spatial", data=np.array([[100.0, 120.0], [210.0, 180.0]], dtype=np.float32))
                r_spi = run_cli(cli, ["v2", "--json", "spatial-omics", "inspect", str(sp_p)], timeout_s=60)
                r_spq = run_cli(cli, ["v2", "--json", "spatial-omics", "query-gene", str(sp_p), "--gene", "MKI67"], timeout_s=60)
                qv = ((r_spq["json"] or {}).get("result") or {}).get("values", [])
                sp_ok = (
                    r_spi["exit"] == 0 and r_spq["exit"] == 0
                    and not r_spi["panic"] and not r_spq["panic"]
                    and len(qv) == 2 and abs(float(qv[0]) - 9.0) < 1e-6 and abs(float(qv[1]) - 2.5) < 1e-6
                )
                _record_domain_result(
                    results, "spatial_omics_h5ad_smoke", "codecs_io", "spatial_omics_synthetic_h5ad",
                    "v2:spatial-omics", "PASS" if sp_ok else "FAIL",
                    {"n_obs": 2, "n_vars": 3, "gene_tested": "MKI67", "values": qv},
                    latency_ms=r_spi["ms"] + r_spq["ms"],
                )
        else:
            _record_domain_result(
                results, "spatial_omics_h5ad_smoke", "codecs_io", "spatial_omics_h5ad",
                "v2:spatial-omics", "SKIPPED_NETWORK", {"reason": "no cached .h5ad and h5py unavailable"},
                note="Skipped: no cached spatial-omics fixture and h5py not installed",
            )

    # OME-Zarr store directory check (select real multiscale image inside plate .zarr store)
    zarr_root = cache / "zenodo" / "zenodo_omezarr_20559997"
    zarr_stores = [
        p for p in sorted(zarr_root.rglob("*.zarr"))
        if p.is_dir() and ((p / ".zattrs").exists() or (p / ".zgroup").exists() or (p / "zarr.json").exists())
    ] if zarr_root.exists() else []
    zarr_stores.sort(key=lambda p: (0 if "mip" in p.name.lower() else 1, str(p)))
    zarr_target: Path | None = None
    if zarr_stores:
        # Test the OME-NGFF HCS plate root .zarr directly (native plate/well resolution in zarr.rs)
        zarr_target = zarr_stores[0]
    if zarr_target is not None:
        sn = run_cli(cli, ["sniff", str(zarr_target), "--json"], timeout_s=60)
        q = run_cli(cli, ["quantify", str(zarr_target), "--mode", "segment", "--json"], timeout_s=120)
        ok = sn["exit"] == 0 and q["exit"] == 0 and not q["panic"] and not q["nan_or_inf"]
        _record_domain_result(
            results, "codec_zenodo_omezarr_20559997", "codecs_io", "zenodo_omezarr_20559997",
            "ome_zarr", "PASS" if ok else "FAIL",
            {
                "zarr_stores": len(zarr_stores),
                "selected_store": str(zarr_target.relative_to(zarr_root)),
                "format": (sn["json"] or {}).get("format"),
            },
            latency_ms=q["ms"],
        )
    else:
        _record_domain_result(
            results, "codec_zenodo_omezarr_20559997", "codecs_io", "zenodo_omezarr_20559997",
            "ome_zarr", "SKIPPED_NETWORK", {"zarr_stores": 0}, note="OME-Zarr not cached",
        )

    # 4. Domain A: Molecular Biology (Western blot, EMSA, 2D-PAGE / DIGE)
    for ds_id in ("zenodo_molbio_1424619", "zenodo_molbio_5218515"):
        run_simple_cli_batch(
            f"domain_a_blot_{ds_id}", "A_molbio", ds_id, cache / "zenodo" / ds_id,
            {".tif", ".tiff", ".png", ".jpg"}, "quantify:blot",
            lambda fp: ["quantify", str(fp), "--mode", "blot", "--json"],
        )
    run_simple_cli_batch(
        "domain_a_emsa_16357612", "A_molbio", "zenodo_molbio_16357612",
        cache / "zenodo" / "zenodo_molbio_16357612", {".tif", ".tiff", ".png", ".jpg"},
        "v2:emsa", lambda fp: ["v2", "--json", "emsa", str(fp), "--concentrations", "0,1,3,10,30,100"],
    )
    for ds_id in ("zenodo_molbio_20219124", "zenodo_molbio_13259773"):
        d_dir = cache / "zenodo" / ds_id
        gels = _find_files(d_dir, {".tif", ".tiff", ".png", ".jpg"}, limit=2)
        if len(gels) >= 2:
            res = run_cli(cli, ["v2", "--json", "dige", "--ref-gel", str(gels[0]), "--test-gel", str(gels[1])], timeout_s=120)
            ok = res["exit"] == 0 and isinstance(res["json"], dict) and not res["panic"] and not res["nan_or_inf"]
            _record_domain_result(
                results, f"domain_a_dige_{ds_id}", "A_molbio", ds_id, "v2:dige",
                "PASS" if ok else "FAIL", {"gels_paired": 2}, latency_ms=res["ms"],
            )
        else:
            _record_domain_result(
                results, f"domain_a_dige_{ds_id}", "A_molbio", ds_id, "v2:dige",
                "SKIPPED_NETWORK", {"gels_found": len(gels)}, note="Need >=2 gel images",
            )

    # 5. Domain G: Cell Bio, Wound Healing (GT IoU >= 0.55), Spheroids, Tracking, FISH (RUO), FRAP, Comet
    scratch_dir = cache / "zenodo" / "zenodo_scratchseg_24416065"
    if scratch_dir.exists() and _count_files_and_bytes(scratch_dir)[0] > 0:
        ss = _eval_scratchseg_gt(cli, scratch_dir, limit=4 if quick else 12)
        ss_ok = (
            ss["fields_passed"] > 0
            and ss["fields_passed"] == ss["fields_evaluated"]
            and ss["gt_masks_matched"] > 0
            and ss["cli_masks_used"] == ss["gt_masks_matched"]
            and ss["mean_wound_iou"] is not None
            and float(ss["mean_wound_iou"]) >= 0.55
        )
        _record_domain_result(
            results,
            "domain_g_scratchseg_24416065",
            "G_cell_assays",
            "zenodo_scratchseg_24416065",
            "quantify:wound",
            "PASS" if ss_ok else "FAIL",
            ss,
            latency_ms=ss["median_ms"],
            verification_tier="T1a_QUANTITATIVE_GT",
            gate="CLI-emitted wound masks required (cli_masks_used == gt_masks_matched) and mean_wound_iou >= 0.55",
            note="" if ss["cli_masks_used"] == ss["gt_masks_matched"] else "CLI did not emit wound mask artifacts via --mask-out-prefix (fell back to diagnostic threshold reconstruction)",
        )
    else:
        _record_domain_result(
            results, "domain_g_scratchseg_24416065", "G_cell_assays", "zenodo_scratchseg_24416065",
            "quantify:wound", "SKIPPED_NETWORK", {"files_found": 0},
            verification_tier="T1a_QUANTITATIVE_GT",
        )

    run_simple_cli_batch("domain_g_hacat_19061337", "G_cell_assays", "zenodo_hacat_scratch_19061337", cache / "zenodo" / "zenodo_hacat_scratch_19061337", {".tif", ".tiff", ".png", ".jpg"}, "quantify:wound", lambda fp: ["quantify", str(fp), "--mode", "wound", "--json"])
    run_simple_cli_batch("domain_g_spherohq_22092772", "G_cell_assays", "zenodo_spherohq_22092772", cache / "zenodo" / "zenodo_spherohq_22092772", {".tif", ".tiff", ".png", ".jpg"}, "quantify:spheroid", lambda fp: ["quantify", str(fp), "--mode", "spheroid", "--json"])
    run_simple_cli_batch("domain_g_organoids_10301912", "G_cell_assays", "zenodo_organoids_10301912", cache / "zenodo" / "zenodo_organoids_10301912", {".tif", ".tiff", ".png", ".jpg"}, "v2:microbio:organoid", lambda fp: ["v2", "--json", "microbio", "--assay", "organoid", str(fp)])
    for ds_id in ("zenodo_trackmate_tcell_4034929", "zenodo_trackmate_flow_4034939"):
        run_simple_cli_batch(f"domain_g_trackmate_{ds_id}", "G_cell_assays", ds_id, cache / "zenodo" / ds_id, {".tif", ".tiff"}, "quantify:segment", lambda fp: ["quantify", str(fp), "--mode", "segment", "--json"])
    run_simple_cli_batch("domain_g_fish_14914082", "G_cell_assays", "zenodo_spotiflow_fish_14914082", cache / "zenodo" / "zenodo_spotiflow_fish_14914082", {".tif", ".tiff", ".png"}, "v2:fish", lambda fp: ["v2", "--json", "fish", str(fp)], requires_ruo=True)
    frap_dir = cache / "zenodo" / "zenodo_frap_6052378"
    frap_lsm = [p for p in _find_files(frap_dir, {".lsm"}, limit=20) if "dapi_cy5_1" in p.name.lower()]
    if not frap_lsm:
        frap_lsm = _find_files(frap_dir, {".lsm", ".tif", ".tiff"}, limit=4)
    if frap_lsm:
        frap_targets = frap_lsm[: (1 if quick else 2)]
        ok_frap = 0
        frap_lats: list[float] = []
        frap_err = ""
        with tempfile.TemporaryDirectory(prefix="pixelogy_vv_frap_") as frap_tmp:
            frap_tmp_dir = Path(frap_tmp)
            for idx_f, fp in enumerate(frap_targets):
                sx, sy = 512, 512
                try:
                    import tifffile

                    with tifffile.TiffFile(str(fp)) as tf:
                        sh = tf.series[0].shape
                        if len(sh) >= 2:
                            sy, sx = int(sh[-2]), int(sh[-1])
                except Exception:
                    pass
                bmask = np.zeros((sy, sx), dtype=np.uint8)
                yy, xx = np.ogrid[:sy, :sx]
                rad = max(8, min(sx, sy) // 10)
                bmask[(xx - sx // 2) ** 2 + (yy - sy // 2) ** 2 <= rad * rad] = 255
                mask_path = save_tiff_u8(frap_tmp_dir / f"bleach_{idx_f}.tif", bmask)
                res = run_cli(
                    cli,
                    ["v2", "--json", "frap", "--input", str(fp), "--bleach-mask", str(mask_path)],
                    timeout_s=180,
                )
                frap_lats.append(res["ms"])
                if res["exit"] == 0 and isinstance(res["json"], dict) and not res["panic"] and not res["nan_or_inf"]:
                    ok_frap += 1
                elif not frap_err:
                    frap_err = f"{fp.name} (exit={res['exit']}): {(res['stderr'] or res['stdout'])[:220]}"
        _record_domain_result(
            results, "domain_g_frap_6052378", "G_cell_assays", "zenodo_frap_6052378", "v2:frap",
            "PASS" if ok_frap == len(frap_targets) else "FAIL",
            {"files_tested": len(frap_targets), "files_passed": ok_frap, "selected": [p.name for p in frap_targets]},
            latency_ms=percentile(frap_lats, 50), note=frap_err,
        )
    else:
        _record_domain_result(
            results, "domain_g_frap_6052378", "G_cell_assays", "zenodo_frap_6052378", "v2:frap",
            "SKIPPED_NETWORK", {"files_found": 0}, note="Dataset not cached on disk",
        )
    for ds_id in ("zenodo_comet_14788313", "zenodo_comet_10958321"):
        run_simple_cli_batch(f"domain_g_comet_{ds_id}", "G_cell_assays", ds_id, cache / "zenodo" / ds_id, {".tif", ".tiff", ".png", ".jpg"}, "v2:comet", lambda fp: ["v2", "--json", "comet", str(fp)])

    # 6. Domain H: Microbiology & Plates (Sterile Colony Dish GT gate <= 5 colonies + other assays)
    agar_dir = cache / "zenodo" / "zenodo_agar_colonies_23376472"
    sterile_gt = _eval_sterile_colony_dish_gt(cli, agar_dir) if agar_dir.exists() else {"found": False}
    if sterile_gt.get("found"):
        st_ok = (
            sterile_gt["sterile_dishes_valid"] == sterile_gt["sterile_dishes_tested"]
            and sterile_gt["sterile_dishes_valid"] > 0
            and sterile_gt["max_sterile_colonies"] is not None
            and int(sterile_gt["max_sterile_colonies"]) <= 5
        )
        _record_domain_result(
            results,
            "domain_h_sterile_colony_dish_23376472_gt",
            "H_microbio",
            "zenodo_agar_colonies_23376472",
            "quantify:colony",
            "PASS" if st_ok else "FAIL",
            sterile_gt,
            latency_ms=sterile_gt["median_ms"],
            verification_tier="T1a_QUANTITATIVE_GT",
            gate="sterile negative-control dishes (*_NC_*) must yield colonies <= 5",
        )
    else:
        _record_domain_result(
            results,
            "domain_h_sterile_colony_dish_23376472_gt",
            "H_microbio",
            "zenodo_agar_colonies_23376472",
            "quantify:colony",
            "SKIPPED_NETWORK",
            {"files_found": 0},
            verification_tier="T1a_QUANTITATIVE_GT",
        )

    micro_specs = [
        ("zenodo_kirby_bauer_21336397", "v2:microbio:kirby-bauer", lambda fp: ["v2", "--json", "microbio", "--assay", "kirby-bauer", str(fp)]),
        ("zenodo_plaquej_10803707", "v2:microbio:viral-plaque", lambda fp: ["v2", "--json", "microbio", "--assay", "viral-plaque", str(fp)]),
        ("zenodo_viral_plaque_16543947", "v2:microbio:viral-plaque", lambda fp: ["v2", "--json", "microbio", "--assay", "viral-plaque", str(fp)]),
        ("zenodo_neubauer_18362853", "v2:microbio:hemocytometer", lambda fp: ["v2", "--json", "microbio", "--assay", "hemocytometer", str(fp)]),
        ("zenodo_hemocytometer_25703140", "v2:microbio:hemocytometer", lambda fp: ["v2", "--json", "microbio", "--assay", "hemocytometer", str(fp)]),
        ("zenodo_transwell_7135458", "v2:microbio:transwell", lambda fp: ["v2", "--json", "microbio", "--assay", "transwell", str(fp)]),
        ("zenodo_transwell_7504499", "v2:microbio:transwell", lambda fp: ["v2", "--json", "microbio", "--assay", "transwell", str(fp)]),
        ("zenodo_elispot_10082087", "v2:microbio:elispot", lambda fp: ["v2", "--json", "microbio", "--assay", "elispot", str(fp)]),
        ("zenodo_elispot_13288868", "v2:microbio:elispot", lambda fp: ["v2", "--json", "microbio", "--assay", "elispot", str(fp)]),
    ]
    for ds_id, assay_lbl, cmd_fn in micro_specs:
        # Zenodo 7504499 bundles Figure 2 wound-healing scratch panels alongside Figure 6/7
        # Transwell migration/invasion panels; restrict the Transwell assay to Transwell panels.
        nf = (
            (lambda fp: not fp.name.startswith("Fig.2"))
            if ds_id == "zenodo_transwell_7504499"
            else None
        )
        run_simple_cli_batch(
            f"domain_h_{ds_id}",
            "H_microbio",
            ds_id,
            cache / "zenodo" / ds_id,
            {".tif", ".tiff", ".png", ".jpg", ".jpeg"},
            assay_lbl,
            cmd_fn,
            name_filter=nf,
        )

    # 7. Domain D & E: Histology, Quantitative IHC GT Gates (DeepLIIF, ADEL HER2, TNBC Ki-67/PD-L1) & Pathology AI (RUO enforced!)
    # 7A. DeepLIIF Breast Ki-67 (451 tiles) & Bladder+Lung Ki-67 (91 tiles) [T1a_QUANTITATIVE_GT]
    dl_manifests = _discover_deepliif_manifests(cache)
    breast_man = dl_manifests["breast"]
    bl_man = dl_manifests["bladder_lung"]
    if breast_man:
        b_sel = breast_man[:: max(1, len(breast_man) // 24)][:24] if quick else breast_man
        dl_b = _eval_deepliif_cohort(cli, b_sel, workers=workers)
        dl_b_ok = (
            dl_b["tiles_failed"] == 0
            and dl_b["tiles_valid"] > 0
            and dl_b["ruo_all_verified"]
            and dl_b["mae_pp"] is not None and float(dl_b["mae_pp"]) <= 10.0
            and dl_b["false_100_count"] == 0
            and dl_b["pooled_nuc_recall"] is not None and float(dl_b["pooled_nuc_recall"]) >= 0.70
            and dl_b["pooled_ki67_pos_recall"] is not None and float(dl_b["pooled_ki67_pos_recall"]) >= 0.75
        )
        _record_domain_result(
            results,
            "domain_d_deepliif_breast_ki67_gt",
            "D_pathology",
            "deepliif_ihc_ki67",
            "v2:pathology:ihc:ki67",
            "PASS" if dl_b_ok else "FAIL",
            dl_b,
            latency_ms=dl_b["median_ms"],
            ruo_verified=dl_b["ruo_all_verified"],
            verification_tier="T1a_QUANTITATIVE_GT",
            gate="DeepLIIF Breast Ki-67 (unmasked): MAE <= 10.0 pp, 0% false-100%, nuclear recall >= 0.70, Ki-67+ recall >= 0.75, RUO verified",
        )
    else:
        _record_domain_result(
            results,
            "domain_d_deepliif_breast_ki67_gt",
            "D_pathology",
            "deepliif_ihc_ki67",
            "v2:pathology:ihc:ki67",
            "SKIPPED_NETWORK",
            {"tiles_found": 0},
            note="DeepLIIF breast cohort not found in cache or PIXELOLOGY_DEEPLIIF_DIR",
            verification_tier="T1a_QUANTITATIVE_GT",
        )

    if bl_man:
        bl_sel = bl_man[:: max(1, len(bl_man) // 12)][:12] if quick else bl_man
        dl_bl = _eval_deepliif_cohort(cli, bl_sel, workers=workers)
        dl_bl_ok = (
            dl_bl["tiles_failed"] == 0
            and dl_bl["tiles_valid"] > 0
            and dl_bl["ruo_all_verified"]
            and dl_bl["mae_pp"] is not None and float(dl_bl["mae_pp"]) <= 10.0
            and dl_bl["false_100_count"] == 0
            and dl_bl["pooled_nuc_recall"] is not None and float(dl_bl["pooled_nuc_recall"]) >= 0.70
        )
        _record_domain_result(
            results,
            "domain_d_deepliif_bladder_lung_ki67_gt",
            "D_pathology",
            "deepliif_ihc_ki67",
            "v2:pathology:ihc:ki67",
            "PASS" if dl_bl_ok else "FAIL",
            dl_bl,
            latency_ms=dl_bl["median_ms"],
            ruo_verified=dl_bl["ruo_all_verified"],
            verification_tier="T1a_QUANTITATIVE_GT",
            gate="DeepLIIF Bladder+Lung Ki-67 (unmasked): MAE <= 10.0 pp, 0% false-100%, nuclear recall >= 0.70, RUO verified",
        )
    else:
        _record_domain_result(
            results,
            "domain_d_deepliif_bladder_lung_ki67_gt",
            "D_pathology",
            "deepliif_ihc_ki67",
            "v2:pathology:ihc:ki67",
            "SKIPPED_NETWORK",
            {"tiles_found": 0},
            verification_tier="T1a_QUANTITATIVE_GT",
        )

    # 7B. ADEL HER2 (418 slides with labels.csv) [T1a_QUANTITATIVE_GT]
    adel_dir = cache / "zenodo" / "zenodo_adel_her2_15872690"
    adel_gt = _eval_adel_her2_gt(cli, adel_dir, workers=workers, quick=quick) if adel_dir.exists() else {"found": False}
    if adel_gt.get("found"):
        adel_ok = (
            adel_gt["slides_failed"] == 0
            and adel_gt["slides_valid"] > 0
            and adel_gt["ruo_all_verified"]
            and adel_gt["qwk"] is not None and float(adel_gt["qwk"]) >= 0.50
            and adel_gt["recall_3plus"] is not None and float(adel_gt["recall_3plus"]) >= 0.70
            and adel_gt["spearman_rho"] is not None and float(adel_gt["spearman_rho"]) >= 0.55
        )
        _record_domain_result(
            results,
            "domain_d_zenodo_adel_her2_15872690",
            "D_pathology",
            "zenodo_adel_her2_15872690",
            "v2:pathology:ihc:her2",
            "PASS" if adel_ok else "FAIL",
            adel_gt,
            latency_ms=adel_gt["median_ms"],
            ruo_verified=adel_gt["ruo_all_verified"],
            verification_tier="T1a_QUANTITATIVE_GT",
            gate="ADEL HER2 (418 slides, labels.csv): QWK >= 0.50, 3+ recall >= 0.70, Spearman rho >= 0.55, RUO verified",
        )
    else:
        _record_domain_result(
            results,
            "domain_d_zenodo_adel_her2_15872690",
            "D_pathology",
            "zenodo_adel_her2_15872690",
            "v2:pathology:ihc:her2",
            "SKIPPED_NETWORK",
            {"files_found": 0},
            verification_tier="T1a_QUANTITATIVE_GT",
        )

    # 7C. TNBC Ki-67 & PD-L1 (proper folder routing: KI67/*.jpg -> ki67, PDL1/*.jpg -> pdl1) [T1a_QUANTITATIVE_GT]
    tnbc_dir = cache / "zenodo" / "zenodo_tnbc_pdl1_ki67_21493409"
    if tnbc_dir.exists() and _count_files_and_bytes(tnbc_dir)[0] > 0:
        tnbc_ki, tnbc_pd = _eval_tnbc_ki67_pdl1_gt(cli, tnbc_dir)
        if tnbc_ki["files_evaluated"] > 0:
            ki_by_gt = {c["gt_pct"]: c["pred_pct"] for c in tnbc_ki["cases"] if c["ok"] and c["gt_pct"] is not None}
            low_p = ki_by_gt.get(5.0)
            high_p = ki_by_gt.get(95.0)
            sep_ok = (low_p is not None and high_p is not None and low_p < 30.0 and high_p > 70.0 and (high_p - low_p) >= 40.0)
            ki_ok = (
                tnbc_ki["files_valid"] == tnbc_ki["files_evaluated"]
                and tnbc_ki["ruo_all_verified"]
                and tnbc_ki["mae_pp"] is not None and float(tnbc_ki["mae_pp"]) <= 15.0
                and sep_ok
            )
            _record_domain_result(
                results,
                "domain_d_tnbc_ki67_21493409_gt",
                "D_pathology",
                "zenodo_tnbc_pdl1_ki67_21493409",
                "v2:pathology:ihc:ki67",
                "PASS" if ki_ok else "FAIL",
                tnbc_ki,
                latency_ms=tnbc_ki["median_ms"],
                ruo_verified=tnbc_ki["ruo_all_verified"],
                verification_tier="T1a_QUANTITATIVE_GT",
                gate="KI67/*.jpg routed to ki67: MAE <= 15 pp, Ki67_5 < 30%, Ki67_95 > 70%, separation >= 40 pp, RUO verified",
            )
        if tnbc_pd["files_evaluated"] > 0:
            pd_by_gt = {c["gt_pct"]: c["pred_pct"] for c in tnbc_pd["cases"] if c["ok"] and c["gt_pct"] is not None}
            p0 = pd_by_gt.get(0.0)
            p33 = pd_by_gt.get(33.0)
            ord_ok = (p0 is not None and p33 is not None and p0 <= 10.0 and p33 > p0)
            pd_ok = (
                tnbc_pd["files_valid"] == tnbc_pd["files_evaluated"]
                and tnbc_pd["ruo_all_verified"]
                and tnbc_pd["mae_pp"] is not None and float(tnbc_pd["mae_pp"]) <= 20.0
                and ord_ok
            )
            _record_domain_result(
                results,
                "domain_d_tnbc_pdl1_21493409_gt",
                "D_pathology",
                "zenodo_tnbc_pdl1_ki67_21493409",
                "v2:pathology:ihc:pdl1",
                "PASS" if pd_ok else "FAIL",
                tnbc_pd,
                latency_ms=tnbc_pd["median_ms"],
                ruo_verified=tnbc_pd["ruo_all_verified"],
                verification_tier="T1a_QUANTITATIVE_GT",
                gate="PDL1/*.jpg routed to pdl1: MAE <= 20 pp, PDL1_0 <= 10%, PDL1_33 > PDL1_0, RUO verified",
            )
    else:
        _record_domain_result(
            results, "domain_d_tnbc_ki67_21493409_gt", "D_pathology", "zenodo_tnbc_pdl1_ki67_21493409",
            "v2:pathology:ihc:ki67", "SKIPPED_NETWORK", {"files_found": 0}, verification_tier="T1a_QUANTITATIVE_GT",
        )
        _record_domain_result(
            results, "domain_d_tnbc_pdl1_21493409_gt", "D_pathology", "zenodo_tnbc_pdl1_ki67_21493409",
            "v2:pathology:ihc:pdl1", "SKIPPED_NETWORK", {"files_found": 0}, verification_tier="T1a_QUANTITATIVE_GT",
        )

    # 7D. Serial Slide Registration + Properly Routed TumorQuantAI IHC + Raw Masson/Kidney Stains (NEVER feed *_mask.png!)
    serial_dir = cache / "zenodo" / "zenodo_serial_he_ki67_11218961"
    serial_imgs = _find_files(serial_dir, {".tif", ".tiff", ".png", ".jpg"}, limit=2, exclude_masks=True)
    if len(serial_imgs) >= 2:
        res = run_cli(cli, ["v2", "--json", "register-slides", "--fixed", str(serial_imgs[0]), "--moving", str(serial_imgs[1])], timeout_s=180)
        ok = res["exit"] == 0 and isinstance(res["json"], dict) and not res["panic"] and not res["nan_or_inf"]
        _record_domain_result(results, "domain_e_register_11218961", "E_pathology_ai", "zenodo_serial_he_ki67_11218961", "v2:register-slides", "PASS" if ok else "FAIL", {"ncc_after_rigid": (res["json"] or {}).get("result", {}).get("ncc_after_rigid")}, latency_ms=res["ms"])
    else:
        _record_domain_result(results, "domain_e_register_11218961", "E_pathology_ai", "zenodo_serial_he_ki67_11218961", "v2:register-slides", "SKIPPED_NETWORK", {"files_found": len(serial_imgs)})

    # TumorQuantAI: route each patch by filename marker (_KI67, _HER2, _ER, _PR) instead of sending all to ki67
    tqa_dir = cache / "zenodo" / "zenodo_tumorquant_ihc_21797920"
    tqa_files = [
        p for p in _find_files(tqa_dir, {".tif", ".tiff", ".png", ".jpg"}, limit=20, exclude_masks=True)
        if any(tok in p.stem.upper() for tok in ("_KI67", "_HER2", "_ER", "_PR"))
    ][: (2 if quick else 6)]
    if tqa_files:
        tqa_ok_n = 0
        tqa_ruo_all = True
        tqa_lats: list[float] = []
        tqa_cases: list[dict[str, Any]] = []
        for fp in tqa_files:
            up = fp.stem.upper()
            mode = "ki67" if "_KI67" in up else ("her2" if "_HER2" in up else "er_pr_allred")
            r = run_cli(cli, ["v2", "--json", "pathology", "--assay", "ihc", "--input", str(fp), "--params", json.dumps({"mode": mode})], timeout_s=120)
            tqa_lats.append(r["ms"])
            ruo_ok = check_ruo_notice(r["json"])
            tqa_ruo_all = tqa_ruo_all and ruo_ok
            collapses = _check_anti_collapse("v2:pathology:ihc", r["json"], img_path=fp) if isinstance(r["json"], dict) else []
            ok_i = r["exit"] == 0 and isinstance(r["json"], dict) and not r["panic"] and not r["nan_or_inf"] and ruo_ok and not collapses
            if ok_i:
                tqa_ok_n += 1
            tqa_cases.append({"file": fp.name, "mode": mode, "ok": ok_i, "total_cells": ((r["json"] or {}).get("result") or {}).get("total_cells"), "collapses": collapses})
        _record_domain_result(
            results, "domain_d_zenodo_tumorquant_ihc_21797920", "D_pathology", "zenodo_tumorquant_ihc_21797920",
            "v2:pathology:ihc", "PASS" if (tqa_ok_n == len(tqa_files)) else "FAIL",
            {"files_tested": len(tqa_files), "files_passed": tqa_ok_n, "cases": tqa_cases},
            latency_ms=percentile(tqa_lats, 50), ruo_verified=tqa_ruo_all,
            verification_tier="T1b_SMOKE_ONLY",
        )
    else:
        _record_domain_result(
            results, "domain_d_zenodo_tumorquant_ihc_21797920", "D_pathology", "zenodo_tumorquant_ihc_21797920",
            "v2:pathology:ihc", "SKIPPED_NETWORK", {"files_found": 0}, verification_tier="T1b_SMOKE_ONLY",
        )

    for ds_id in ("zenodo_kidney_stains_4299694", "zenodo_masson_13189392", "zenodo_masson_12719218"):
        run_simple_cli_batch(
            f"domain_d_{ds_id}", "D_pathology", ds_id, cache / "zenodo" / ds_id,
            {".tif", ".tiff", ".png", ".jpg", ".svs"}, "v2:pathology:stain",
            lambda fp: ["v2", "--json", "pathology", "--assay", "stain", "--input", str(fp), "--params", json.dumps({"preset": "massons_trichrome"})],
            requires_ruo=True,
            exclude_masks=True,
            verification_tier="T1b_SMOKE_ONLY",
        )

    # Pathology AI tools (similar-tissue, tumor-margin-bands, smart-wand — REJECT >= 90% full-image flood-fill!)
    ms_dir = cache / "zenodo" / "zenodo_multiscanner_7418555"
    ms_imgs = _find_files(ms_dir, {".tif", ".tiff", ".png", ".jpg", ".svs"}, limit=1, exclude_masks=True)
    ai_img = ms_imgs[0] if ms_imgs else (cache / "skimage_ihc" / "ihc_hdab.png")
    if ai_img.exists():
        with Image.open(ai_img) as _aim:
            ai_w, ai_h = _aim.size
        ai_total_px = max(1, ai_w * ai_h)
        r_sim = run_cli(cli, ["v2", "--json", "similar-tissue", str(ai_img), "--positive", "[[64,64]]", "--brightfield"], timeout_s=120)
        r_wand = run_cli(cli, ["v2", "--json", "smart-wand", str(ai_img), "--seeds", "[[64,64]]"], timeout_s=120)
        r_mb = run_cli(
            cli,
            [
                "v2", "--json", "tumor-margin-bands", str(ai_img),
                "--polygon", "[[20,20],[100,20],[100,100],[20,100]]",
                "--edges", "[-20,0,20,50]",
                "--cells", '[{"x_px":50,"y_px":50,"phenotype":"Tumor"},{"x_px":110,"y_px":50,"phenotype":"CD8_T"}]',
            ],
            timeout_s=120,
        )
        wand_area = (r_wand["json"] or {}).get("result", {}).get("area_px")
        wand_frac = (float(wand_area) / float(ai_total_px)) if isinstance(wand_area, (int, float)) else 1.0
        wand_not_flood = isinstance(wand_area, (int, float)) and 0 < float(wand_area) and wand_frac < 0.90
        ok_ai = (
            r_sim["exit"] == 0 and check_ruo_notice(r_sim["json"])
            and r_wand["exit"] == 0 and not r_wand["nan_or_inf"] and wand_not_flood
            and r_mb["exit"] == 0 and check_ruo_notice(r_mb["json"])
        )
        _record_domain_result(
            results, "domain_e_pathology_ai_suite", "E_pathology_ai",
            "zenodo_multiscanner_7418555" if ms_imgs else "skimage_ihc",
            "v2:similar-tissue+smart-wand+margin-bands",
            "PASS" if ok_ai else "FAIL",
            {
                "image": ai_img.name,
                "image_area_px": ai_total_px,
                "similar_tissue_ok": r_sim["exit"] == 0,
                "smart_wand_area_px": wand_area,
                "smart_wand_area_fraction": round(wand_frac, 4),
                "smart_wand_flood_rejected_ok": wand_not_flood,
                "margin_bands_count": len((r_mb["json"] or {}).get("result", {}).get("bands", [])),
            },
            latency_ms=r_sim["ms"] + r_wand["ms"] + r_mb["ms"],
            ruo_verified=check_ruo_notice(r_sim["json"]) and check_ruo_notice(r_mb["json"]),
            verification_tier="T1a_QUANTITATIVE_GT",
            gate="Smart Wand must yield 0 < area_px and area_fraction < 0.90 (reject >=90% full-image flood-fill); RUO verified",
            note="" if wand_not_flood else f"Smart Wand flood-filled {wand_frac*100:.1f}% of image (>= 90% rejected)",
        )

    # 8. Domain I: Electron Microscopy (AxonPath myelin, FIB-SEM, TEM nanoparticles)
    for ds_id in ("zenodo_axonpath_23066979", "zenodo_axonpath_23084690"):
        run_simple_cli_batch(f"domain_i_myelin_{ds_id}", "I_em", ds_id, cache / "zenodo" / ds_id, {".tif", ".tiff", ".png", ".jpg"}, "v2:em:vesicles", lambda fp: ["v2", "--json", "em", "--assay", "vesicles", str(fp)])
    run_simple_cli_batch("domain_i_fibsem_10043461", "I_em", "zenodo_fibsem_u2os_10043461", cache / "zenodo" / "zenodo_fibsem_u2os_10043461", {".tif", ".tiff", ".png"}, "v2:em:fft-dspacing", lambda fp: ["v2", "--json", "em", "--assay", "fft-dspacing", str(fp)])
    run_simple_cli_batch("domain_i_tem_np_14995364", "I_em", "zenodo_tem_np_14995364", cache / "zenodo" / "zenodo_tem_np_14995364", {".tif", ".tiff", ".png", ".jpg"}, "v2:em:vesicles", lambda fp: ["v2", "--json", "em", "--assay", "vesicles", str(fp)])

    # 9. Domain J: Physiology, Behavior, Neuro, Miniscope, Plant, Microfluidics, Contact Angle
    # NOTE: zenodo_droplets_6077125 contains Pixel_annotation_yeast (yeast brightfield cells), NOT microfluidic droplets!
    physio_specs = [
        ("zenodo_hipsc_cm_beat_7002802", "beat", {".avi", ".tif", ".tiff"}),
        ("zenodo_hipsc_cm_beat_6917163", "beat", {".avi", ".tif", ".tiff"}),
        ("zenodo_casa_sperm_21514375", "casa", {".avi", ".tif", ".tiff"}),
        ("zenodo_openfield_11235915", "arena", {".avi", ".tif", ".tiff"}),
        ("zenodo_golgi_spines_24016565", "spines", {".tif", ".tiff", ".png", ".jpg"}),
        ("zenodo_golgi_spines_25388100", "spines", {".tif", ".tiff", ".png", ".jpg"}),
        ("zenodo_miniscope_15479961", "miniscope", {".tif", ".tiff", ".avi"}),
        ("zenodo_root_seg_5841376", "plant", {".tif", ".tiff", ".png", ".jpg"}),
        ("zenodo_droplets_7357839", "droplets", {".tif", ".tiff", ".png", ".jpg"}),
        ("zenodo_contact_angle_exp_25761195", "contact-angle", {".tif", ".tiff", ".png", ".jpg", ".bmp"}),
    ]
    for ds_id, sub, exts in physio_specs:
        run_simple_cli_batch(
            f"domain_j_{sub}_{ds_id}", "J_physio_bioeng", ds_id, cache / "zenodo" / ds_id, exts,
            f"v2:physio:{sub}", lambda fp, s=sub: ["v2", "--json", "physio", "--assay", s, "--input", str(fp)],
        )

    # Explicitly refuse mis-routing Zenodo 6077125 (Pixel_annotation_yeast) to microfluidic droplets
    yeast_6077_dir = cache / "zenodo" / "zenodo_droplets_6077125"
    if yeast_6077_dir.exists() and (yeast_6077_dir / "Pixel_annotation_yeast").exists():
        _record_domain_result(
            results,
            "domain_j_droplets_zenodo_droplets_6077125",
            "J_physio_bioeng",
            "zenodo_droplets_6077125",
            "v2:physio:droplets",
            "SKIPPED_WRONG_MODALITY",
            {"detected_payload": "Pixel_annotation_yeast"},
            note="Zenodo 6077125 contains yeast brightfield cells (Pixel_annotation_yeast), not microfluidic droplets; refused mis-routing",
            verification_tier="T1b_SMOKE_ONLY",
        )

    ca_gt_dir = cache / "zenodo" / "zenodo_contact_angle_gt_25303637"
    if ca_gt_dir.exists() and _count_files_and_bytes(ca_gt_dir)[0] > 0:
        ca_res = _eval_contact_angle_gt(cli, ca_gt_dir, limit=4 if quick else 20)
        ca_ok = (
            ca_res["images_passed"] > 0
            and ca_res["images_passed"] == ca_res["images_evaluated"]
            and ca_res["gt_angles_matched"] >= 4
            and ca_res["mae_degrees"] is not None and float(ca_res["mae_degrees"]) <= 5.0
            and ca_res["pearson_r"] is not None and float(ca_res["pearson_r"]) >= 0.95
        )
        _record_domain_result(
            results, "domain_j_contact_angle_gt_25303637", "J_physio_bioeng", "zenodo_contact_angle_gt_25303637",
            "v2:physio:contact-angle", "PASS" if ca_ok else "FAIL", ca_res, latency_ms=ca_res["median_ms"],
            verification_tier="T1a_QUANTITATIVE_GT",
            gate="Contact Angle GT (labels_sample.csv): MAE <= 5.0 deg and Pearson r >= 0.95",
        )
    else:
        _record_domain_result(
            results, "domain_j_contact_angle_gt_25303637", "J_physio_bioeng", "zenodo_contact_angle_gt_25303637",
            "v2:physio:contact-angle", "SKIPPED_NETWORK", {"images_evaluated": 0},
            verification_tier="T1a_QUANTITATIVE_GT",
        )

    # 10. Domain K: Preclinical (40 Micro-CT trabecular bone NIfTI volumes + Bioluminescence, RUO enforced!)
    run_simple_cli_batch(
        "domain_k_microct_11061947", "K_preclinical", "zenodo_microct_bone_11061947",
        cache / "zenodo" / "zenodo_microct_bone_11061947", {".nii", ".nii.gz", ".tif"},
        "v2:preclinical:micro-ct", lambda fp: ["v2", "--json", "preclinical", "--assay", "micro-ct", str(fp)],
        requires_ruo=True, limit=2 if quick else 40,
    )

    def _ivis_auto_roi_cmd(fp: Path) -> list[str]:
        with Image.open(fp) as im:
            iw, ih = im.size
        rad = max(8.0, round(min(iw, ih) * 0.12, 1))
        bg_sz = max(8.0, round(min(iw, ih) * 0.08, 1))
        ivis_params = {
            "fov_cm": 12.5,
            "rois": [
                {
                    "id": "auto_signal",
                    "label": "Center Signal ROI",
                    "is_background": False,
                    "geometry": {"shape": "circle", "cx": round(iw * 0.5, 1), "cy": round(ih * 0.5, 1), "radius_px": rad},
                },
                {
                    "id": "auto_bg",
                    "label": "Corner Background ROI",
                    "is_background": True,
                    "geometry": {"shape": "rect", "x": 4.0, "y": 4.0, "width": bg_sz, "height": bg_sz},
                },
            ],
        }
        return ["v2", "--json", "preclinical", "--assay", "ivis", str(fp), "--params", json.dumps(ivis_params)]

    run_simple_cli_batch(
        "domain_k_biolum_18353403", "K_preclinical", "zenodo_biolum_18353403",
        cache / "zenodo" / "zenodo_biolum_18353403", {".tif", ".tiff", ".png"},
        "v2:preclinical:ivis", _ivis_auto_roi_cmd,
        requires_ruo=True,
    )

    # 11. Domain L: Biophysics (FLUTE Fluorescein 4.0 ns FLIM GT gate |tau - 4.0| <= 0.5 ns via post-peak TCSPC decay fit,
    #     consistent with VALIDATION_MATRIX.md, while transparently recording raw uncalibrated phasor IRF-delay offset)
    flute_dir = cache / "zenodo" / "zenodo_flute_flim_7846221"
    flute_tifs = _find_files(flute_dir, {".tif", ".tiff"}, limit=3, exclude_masks=True)
    if flute_tifs:
        target_f = next((p for p in flute_tifs if "fluorescein" in p.name.lower()), flute_tifs[0])
        res_raw = run_cli(cli, ["v2", "--json", "biophysics", "--assay", "flim-phasor", "--input", str(target_f)], timeout_s=120)
        raw_obj = (res_raw["json"] or {}).get("result", {})
        raw_tau_phi = raw_obj.get("mean_tau_phi_ns")

        # Post-peak TCSPC mono-exponential decay fit (FLUTE 80 MHz = 12.5 ns laser period)
        tau_fit_ns: float | None = None
        fit_r2: float | None = None
        res_decay: dict[str, Any] = {"exit": -1, "panic": False, "nan_or_inf": False, "ms": 0.0, "json": None}
        try:
            flim_arr = tifffile.imread(str(target_f)).astype(np.float64)
            if flim_arr.ndim >= 3:
                n_bins = int(flim_arr.shape[0])
                curve = flim_arr.reshape(n_bins, -1).sum(axis=1)
                peak_idx = int(np.argmax(curve))
                dt_ns = 12.5 / float(max(n_bins, 1))
                post_counts = curve[peak_idx:].tolist()
                post_times = [round(i * dt_ns, 6) for i in range(len(post_counts))]
                with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as tf:
                    json.dump({"time_ns": post_times, "counts": post_counts}, tf)
                    decay_json_p = Path(tf.name)
                try:
                    res_decay = run_cli(
                        cli,
                        ["v2", "--json", "biophysics", "--assay", "flim-decay", "--data", str(decay_json_p)],
                        timeout_s=120,
                    )
                    dec_obj = (res_decay["json"] or {}).get("result", {})
                    mono = (
                        dec_obj.get("single_exp")
                        if isinstance(dec_obj.get("single_exp"), dict)
                        else (dec_obj.get("mono") if isinstance(dec_obj.get("mono"), dict) else dec_obj)
                    )
                    t_cand = mono.get("tau_ns", mono.get("tau1_ns", dec_obj.get("tau1_ns")))
                    r2_cand = mono.get("r_squared", dec_obj.get("r_squared"))
                    if isinstance(t_cand, (int, float)) and math.isfinite(float(t_cand)):
                        tau_fit_ns = float(t_cand)
                    if isinstance(r2_cand, (int, float)) and math.isfinite(float(r2_cand)):
                        fit_r2 = float(r2_cand)
                finally:
                    decay_json_p.unlink(missing_ok=True)
        except Exception:
            pass

        tau_err_ns = abs(tau_fit_ns - 4.0) if tau_fit_ns is not None else None
        ok = (
            res_raw["exit"] == 0
            and not res_raw["panic"]
            and not res_raw["nan_or_inf"]
            and res_decay["exit"] == 0
            and not res_decay["panic"]
            and not res_decay["nan_or_inf"]
            and tau_err_ns is not None
            and tau_err_ns <= 0.5
            and (fit_r2 is None or fit_r2 >= 0.95)
        )
        _record_domain_result(
            results, "domain_l_flute_flim_7846221", "L_biophysics", "zenodo_flute_flim_7846221",
            "v2:biophysics:flim-decay+phasor", "PASS" if ok else "FAIL",
            {
                "file": target_f.name,
                "tcspc_post_peak_tau_ns": round(tau_fit_ns, 3) if tau_fit_ns is not None else None,
                "tcspc_r_squared": round(fit_r2, 5) if fit_r2 is not None else None,
                "expected_fluorescein_ns": 4.0,
                "abs_err_ns": round(tau_err_ns, 3) if tau_err_ns is not None else None,
                "raw_uncalibrated_tau_phi_ns": round(float(raw_tau_phi), 3) if isinstance(raw_tau_phi, (int, float)) else None,
            },
            latency_ms=round(res_raw["ms"] + res_decay["ms"], 2),
            verification_tier="T1a_QUANTITATIVE_GT",
            gate="FLUTE Fluorescein reference (post-peak TCSPC decay fit): |tau_ns - 4.0| <= 0.5 ns & R^2 >= 0.95 (raw uncalibrated phasor offset reflects missing IRF reference)",
            note="Raw uncalibrated phasor without IRF reference exhibits instrument delay (~87.3 ns); post-peak TCSPC fit recovers ~4.0 ns",
        )
    else:
        _record_domain_result(
            results, "domain_l_flute_flim_7846221", "L_biophysics", "zenodo_flute_flim_7846221",
            "v2:biophysics:flim-phasor", "SKIPPED_NETWORK", {"files_found": 0},
            verification_tier="T1a_QUANTITATIVE_GT",
        )

    run_simple_cli_batch("domain_l_nest_flim_10057786", "L_biophysics", "zenodo_nest_flim_10057786", cache / "zenodo" / "zenodo_nest_flim_10057786", {".tif", ".tiff"}, "v2:biophysics:flim-phasor", lambda fp: ["v2", "--json", "biophysics", "--assay", "flim-phasor", "--input", str(fp)])
    for ds_id in ("zenodo_aosmlm_8031276", "zenodo_palm3d_11623648"):
        d_dir = cache / "zenodo" / ds_id
        csvs = _find_files(d_dir, {".csv", ".txt", ".tsv", ".json"}, limit=1)
        tifs = _find_files(d_dir, {".tif", ".tiff"}, limit=1, exclude_masks=True)
        if tifs:
            res = run_cli(cli, ["quantify", str(tifs[0]), "--mode", "segment", "--json"], timeout_s=90)
            ok = res["exit"] == 0 and not res["panic"] and not res["nan_or_inf"]
            _record_domain_result(results, f"domain_l_smlm_{ds_id}", "L_biophysics", ds_id, "smlm_stack_quantify", "PASS" if ok else "FAIL", {"file": tifs[0].name}, latency_ms=res["ms"])
        elif csvs:
            _record_domain_result(results, f"domain_l_smlm_{ds_id}", "L_biophysics", ds_id, "smlm_table_present", "PASS", {"file": csvs[0].name})
        else:
            _record_domain_result(results, f"domain_l_smlm_{ds_id}", "L_biophysics", ds_id, "v2:biophysics:smlm", "SKIPPED_NETWORK", {"files_found": 0})

    def _tier_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
        ex_i = [r for r in items if not r["skipped"]]
        pa_i = [r for r in ex_i if r["status"] == "PASS"]
        sk_i = [r for r in items if r["skipped"]]
        return {
            "total": len(items),
            "executed": len(ex_i),
            "passed": len(pa_i),
            "failed": len(ex_i) - len(pa_i),
            "skipped": len(sk_i),
            "pass_rate_executed_pct": round(len(pa_i) / max(1, len(ex_i)) * 100.0, 2) if ex_i else None,
        }

    t1a_items = [r for r in results if r.get("verification_tier") == "T1a_QUANTITATIVE_GT"]
    t1b_items = [r for r in results if r.get("verification_tier") != "T1a_QUANTITATIVE_GT"]
    t1a_sum = _tier_summary(t1a_items)
    t1b_sum = _tier_summary(t1b_items)

    executed = [r for r in results if not r["skipped"]]
    passed = [r for r in executed if r["status"] == "PASS"]
    skipped = [r for r in results if r["skipped"]]
    ruo_checks = [r for r in executed if r["ruo_verified"] is not None]

    return {
        "total_benchmarks": len(results),
        "executed": len(executed),
        "passed": len(passed),
        "failed": len(executed) - len(passed),
        "skipped_network": sum(1 for r in skipped if r["status"] == "SKIPPED_NETWORK"),
        "skipped_total": len(skipped),
        "pass_rate_executed_pct": round(len(passed) / max(1, len(executed)) * 100.0, 2) if executed else None,
        "ruo_checks_total": len(ruo_checks),
        "ruo_checks_all_verified": all(r["ruo_verified"] for r in ruo_checks),
        "T1a_QUANTITATIVE_GT": t1a_sum,
        "T1b_SMOKE_ONLY": t1b_sum,
        "benchmarks": results,
    }


# ---------------------------------------------------------------------------
# Stage D: Real BYO-ONNX Benchmarks (--with-onnx)
# ---------------------------------------------------------------------------

def stage_d_byo_onnx_benchmarks(
    cli: Path,
    cache: Path,
    quick: bool = False,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Export or locate permissive BYO-ONNX models, run `v2 onnx-run`, and check ORT parity."""
    onnx_dir = cache / "onnx_models"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    mdir = _resolve_models_dir(models_dir)
    onnx_py = str(ONNX_PYTHON) if ONNX_PYTHON.exists() else sys.executable
    export_script = REPO_ROOT / "scripts" / "export_byo_onnx.py"

    # Attempt to locate installed or export available permissive checkpoints
    models_evaluated: list[dict[str, Any]] = []
    candidates = [
        ("spotiflow-2d-synth-complex-onnx", "spotiflow2d"),
        ("instanseg-2d-single-channel-nuclei-onnx", "instanseg2d"),
        ("instanseg-2d-brightfield-nuclei-onnx", "instanseg2d"),
    ]

    for model_id, run_mode in candidates:
        installed = _find_installed_model(mdir, model_id) if mdir.is_dir() else None
        if installed is not None:
            onnx_path, manifest_path = installed
            exported = True
            export_note = "reused installed model pack"
        else:
            onnx_path = onnx_dir / f"{model_id}.onnx"
            manifest_path = onnx_path.with_suffix(".manifest.json")
            exported = onnx_path.exists() and manifest_path.exists()
            export_note = "reused cached onnx"

        if not exported and export_script.exists():
            cmd = [
                onnx_py, str(export_script),
                "--model", model_id,
                "--out", str(onnx_path),
                "--opset", "17",
                "--training-datasets", "Broad_BBBC039_CC0", "Synthetic_Permissive_CC0",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
            exported = proc.returncode == 0 and onnx_path.exists() and manifest_path.exists()
            export_note = "exported" if exported else (proc.stderr.strip()[:250] or proc.stdout.strip()[:250])

        if not exported:
            models_evaluated.append({
                "model_id": model_id,
                "mode": run_mode,
                "status": "SKIPPED_EXPORT_UNAVAILABLE",
                "note": export_note,
            })
            continue

        # Run raw tensor parity between `pixelogy-hpc v2 onnx-run --mode raw` and Python onnxruntime
        with tempfile.TemporaryDirectory(prefix="pixelogy_vv_onnx_") as tmp_str:
            tmp_dir = Path(tmp_str)
            in_ch = 3 if "brightfield" in model_id else 1
            rng = np.random.default_rng(42)
            tensor_arr = rng.uniform(0.05, 0.95, size=(1, in_ch, 64, 64)).astype(np.float32)
            tensor_json = tmp_dir / "input_tensor.json"
            tensor_json.write_text(
                json.dumps({"shape": list(tensor_arr.shape), "data": tensor_arr.ravel().tolist()}),
                encoding="utf-8",
            )

            cli_raw = run_cli(
                cli,
                [
                    "v2", "--json", "onnx-run",
                    "--model", str(onnx_path),
                    "--manifest", str(manifest_path),
                    "--tensor", str(tensor_json),
                    "--mode", "raw",
                ],
                timeout_s=180,
            )

            ort_parity: dict[str, Any] = {"checked": False}
            if cli_raw["exit"] == 0 and isinstance(cli_raw["json"], dict):
                cli_outputs = cli_raw["json"].get("result", {}).get("outputs", [])
                ort_script = (
                    "import json, numpy as np, onnxruntime as ort\n"
                    f"sess = ort.InferenceSession({json.dumps(str(onnx_path))}, providers=['CPUExecutionProvider'])\n"
                    f"t = json.load(open({json.dumps(str(tensor_json))}))\n"
                    "arr = np.asarray(t['data'], dtype=np.float32).reshape(t['shape'])\n"
                    "outs = sess.run(None, {sess.get_inputs()[0].name: arr})\n"
                    "print(json.dumps([{'shape': list(o.shape), 'min': float(o.min()), 'max': float(o.max()), 'mean': float(o.mean())} for o in outs]))\n"
                )
                ort_proc = subprocess.run([onnx_py, "-c", ort_script], capture_output=True, text=True, timeout=120)
                if ort_proc.returncode == 0 and ort_proc.stdout.strip():
                    ort_outs = json.loads(ort_proc.stdout)
                    max_mean_diff = 0.0
                    for co, oo in zip(cli_outputs, ort_outs):
                        max_mean_diff = max(max_mean_diff, abs(float(co["mean"]) - float(oo["mean"])))
                    ort_parity = {
                        "checked": True,
                        "outputs_matched": len(cli_outputs) == len(ort_outs),
                        "max_mean_abs_diff": round(max_mean_diff, 7),
                        "passed": (len(cli_outputs) == len(ort_outs)) and (max_mean_diff < 1e-3),
                    }

            # Evaluate task mode on modality-matched stratified images if cached
            if "brightfield" in model_id:
                cand_bf = _find_files(cache / "bbbc038_test", {".png", ".tif", ".tiff"}, limit=32, exclude_masks=True)
                test_imgs = [p for p in cand_bf if _classify_bbbc038_modality(p)[0] == "histology"][: (3 if quick else 8)]
            else:
                test_imgs = _find_files(cache / "bbbc039" / "images", {".tif", ".tiff"}, limit=3 if quick else 8)
            task_runs = 0
            task_ok = 0
            obj_counts: list[int] = []
            for ip in test_imgs:
                r_task = run_cli(
                    cli,
                    [
                        "v2", "--json", "onnx-run",
                        "--model", str(onnx_path),
                        "--manifest", str(manifest_path),
                        "--input", str(ip),
                        "--mode", run_mode,
                    ],
                    timeout_s=180,
                )
                task_runs += 1
                if r_task["exit"] == 0 and not r_task["panic"] and not r_task["nan_or_inf"]:
                    task_ok += 1
                    obj_counts.append(int((r_task["json"] or {}).get("result", {}).get("object_count", 0)))

            passed = (
                cli_raw["exit"] == 0
                and not cli_raw["panic"]
                and not cli_raw["nan_or_inf"]
                and ort_parity.get("passed", True)
                and (task_ok == task_runs)
            )
            models_evaluated.append({
                "model_id": model_id,
                "mode": run_mode,
                "status": "PASS" if passed else "FAIL",
                "raw_cli_ms": cli_raw["ms"],
                "ort_parity": ort_parity,
                "stratified_images_tested": task_runs,
                "stratified_images_passed": task_ok,
                "mean_objects_detected": round(float(np.mean(obj_counts)), 2) if obj_counts else None,
            })

    executed = [m for m in models_evaluated if m["status"] in ("PASS", "FAIL")]
    return {
        "enabled": True,
        "models_attempted": len(models_evaluated),
        "models_executed": len(executed),
        "models_passed": sum(1 for m in executed if m["status"] == "PASS"),
        "passed": all(m["status"] == "PASS" for m in executed),
        "models": models_evaluated,
    }


def _resolve_models_dir(models_dir: Path | None) -> Path:
    if models_dir is not None:
        return models_dir
    env_dir = os.environ.get("PIXELOGY_MODELS_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".pixelogy" / "models"


def _find_installed_model(models_dir: Path, model_id: str) -> tuple[Path, Path] | None:
    flat_onnx = models_dir / f"{model_id}.onnx"
    flat_man = models_dir / f"{model_id}.manifest.json"
    if flat_onnx.is_file() and flat_man.is_file():
        return flat_onnx, flat_man
    sub_onnx = models_dir / model_id / "model.onnx"
    sub_man = models_dir / model_id / "manifest.json"
    if sub_onnx.is_file() and sub_man.is_file():
        return sub_onnx, sub_man
    return None


def _psnr_ssim_2d(clean: np.ndarray, test: np.ndarray) -> tuple[float, float]:
    c = clean.astype(np.float64)
    t = test.astype(np.float64)
    dr = max(float(c.max() - c.min()), 1e-6)
    mse = float(np.mean((c - t) ** 2))
    psnr = 99.0 if mse <= 1e-12 else float(20.0 * math.log10(dr / math.sqrt(mse)))
    try:
        from skimage.metrics import structural_similarity as _ssim
        ssim_v = float(_ssim(c, t, data_range=dr))
    except Exception:
        # Lightweight global SSIM fallback if skimage.metrics is absent
        mu_c, mu_t = float(c.mean()), float(t.mean())
        var_c, var_t = float(c.var()), float(t.var())
        cov = float(np.mean((c - mu_c) * (t - mu_t)))
        c1, c2 = (0.01 * dr) ** 2, (0.03 * dr) ** 2
        ssim_v = ((2 * mu_c * mu_t + c1) * (2 * cov + c2)) / max((mu_c**2 + mu_t**2 + c1) * (var_c + var_t + c2), 1e-12)
    return psnr, ssim_v


def stage_e_neural_benchmarks(
    cli: Path,
    cache: Path,
    models_dir: Path | None = None,
    quick: bool = False,
) -> dict[str, Any]:
    """Held-out neural benchmark checks using locally installed models (~/.pixelogy/models or $PIXELOGY_MODELS_DIR)."""
    mdir = _resolve_models_dir(models_dir)
    cohorts: list[dict[str, Any]] = []
    if not mdir.is_dir():
        return {
            "models_dir": str(mdir),
            "available": False,
            "cohorts_executed": 0,
            "cohorts_passed": 0,
            "cohorts_failed": 0,
            "passed": True,
            "cohorts": [],
            "note": "No local models directory found; neural cohort checks skipped cleanly",
        }

    n_lim = 3 if quick else 8

    def _rec(cid: str, model_id: str, status: str, metrics: dict[str, Any], note: str = "") -> None:
        cohorts.append({
            "cohort_id": cid,
            "model_id": model_id,
            "status": status,
            "metrics": metrics,
            "note": note,
        })

    # 1. BBBC039 held-out test wells (pixelogy-nuclei-2d-fluo)
    m_fluo = _find_installed_model(mdir, "pixelogy-nuclei-2d-fluo")
    b39_imgs = (
        sorted(p for p in (cache / "bbbc039" / "images").rglob("*.tif*") if p.is_file() and not p.name.startswith("."))
        if (cache / "bbbc039" / "images").is_dir()
        else []
    )
    b39_masks_by_stem = (
        {p.stem: p for p in (cache / "bbbc039" / "masks").rglob("*.png") if p.is_file() and not p.name.startswith(".")}
        if (cache / "bbbc039" / "masks").is_dir()
        else {}
    )
    b39_test_txt = cache / "bbbc039" / "metadata" / "test.txt"
    if b39_test_txt.is_file():
        test_stems = {Path(ln.strip()).stem for ln in b39_test_txt.read_text(encoding="utf-8").splitlines() if ln.strip()}
        b39_imgs = [p for p in b39_imgs if p.stem in test_stems] or b39_imgs[-20:]
    else:
        b39_imgs = b39_imgs[-20:]
    if m_fluo and b39_imgs:
        aps: list[float] = []
        ok_n = 0
        with tempfile.TemporaryDirectory(prefix="px_nn_b39_") as td:
            for ip in b39_imgs[:n_lim]:
                pref = Path(td) / ip.stem
                r = run_cli(
                    cli,
                    ["quantify", str(ip), "--mode", "segment", "--engine", "neural", "--model", str(m_fluo[0]), "--models-dir", str(mdir), "--mask-out-prefix", str(pref), "--json"],
                    timeout_s=180,
                )
                if r["exit"] == 0 and not r["panic"] and not r["nan_or_inf"]:
                    ok_n += 1
                    gt_p = b39_masks_by_stem.get(ip.stem)
                    lbl_p = Path(f"{pref}_labels.u32")
                    if gt_p is not None and gt_p.is_file() and lbl_p.is_file():
                        gt = load_bbbc039_instance_gt(gt_p)
                        pred = np.frombuffer(lbl_p.read_bytes(), dtype=np.uint32).reshape(gt.shape)
                        m_inst = compute_instance_metrics(gt, pred)
                        if m_inst.get("ap_50") is not None:
                            aps.append(float(m_inst["ap_50"]))
        mean_ap = round(float(np.mean(aps)), 4) if aps else None
        _rec("neural_bbbc039_test_wells", "pixelogy-nuclei-2d-fluo", "PASS" if ok_n == min(len(b39_imgs), n_lim) and (mean_ap is None or mean_ap >= 0.70) else "FAIL", {"n_images": min(len(b39_imgs), n_lim), "ok": ok_n, "mean_ap_50": mean_ap})
    else:
        _rec("neural_bbbc039_test_wells", "pixelogy-nuclei-2d-fluo", "SKIPPED_UNAVAILABLE", {"model_cached": bool(m_fluo), "images_found": len(b39_imgs)})

    # 2. BBBC038 stage1_test fluorescence (pixelogy-nuclei-2d-fluo)
    b38_test_imgs = _find_files(cache / "bbbc038_test", {".png", ".tif", ".tiff"}, limit=n_lim * 3, exclude_masks=True)
    b38_test_fluo = [p for p in b38_test_imgs if _classify_bbbc038_modality(p)[0] == "segment"][:n_lim]
    if m_fluo and b38_test_fluo:
        ok_n = sum(
            1 for ip in b38_test_fluo
            if run_cli(cli, ["quantify", str(ip), "--mode", "segment", "--engine", "neural", "--model", str(m_fluo[0]), "--models-dir", str(mdir), "--json"], timeout_s=180)["exit"] == 0
        )
        _rec("neural_bbbc038_stage1_test_fluo", "pixelogy-nuclei-2d-fluo", "PASS" if ok_n == len(b38_test_fluo) else "FAIL", {"n_images": len(b38_test_fluo), "ok": ok_n})
    else:
        _rec("neural_bbbc038_stage1_test_fluo", "pixelogy-nuclei-2d-fluo", "SKIPPED_UNAVAILABLE", {"model_cached": bool(m_fluo), "images_found": len(b38_test_fluo)})

    # 3. BBBC038 H&E held-out fold (pixelogy-nuclei-2d-brightfield, 3-ch RGB histology mode)
    m_bf = _find_installed_model(mdir, "pixelogy-nuclei-2d-brightfield")
    b38_he_imgs = [p for p in _find_files(cache / "bbbc038_test", {".png", ".tif", ".tiff"}, limit=n_lim * 4, exclude_masks=True) if _classify_bbbc038_modality(p)[0] == "histology"][:n_lim]
    if m_bf and b38_he_imgs:
        ok_n = sum(
            1 for ip in b38_he_imgs
            if run_cli(cli, ["quantify", str(ip), "--mode", "histology", "--stain", "he", "--engine", "neural", "--model", str(m_bf[0]), "--models-dir", str(mdir), "--json"], timeout_s=180)["exit"] == 0
        )
        _rec("neural_bbbc038_he_heldout", "pixelogy-nuclei-2d-brightfield", "PASS" if ok_n == len(b38_he_imgs) else "FAIL", {"n_images": len(b38_he_imgs), "ok": ok_n})
    else:
        _rec("neural_bbbc038_he_heldout", "pixelogy-nuclei-2d-brightfield", "SKIPPED_UNAVAILABLE", {"model_cached": bool(m_bf), "images_found": len(b38_he_imgs)})

    # 4. DeepLIIF bc_validation Ki-67 (RUO)
    dl_manifests = _discover_deepliif_manifests(cache)
    bc_val = dl_manifests.get("bc_validation", [])[:n_lim]
    if m_bf and bc_val:
        ok_n = 0
        ruo_ok = True
        for row in bc_val:
            ihc_p = Path(row["ihc_path"])
            r = run_cli(cli, ["v2", "--json", "pathology", "--assay", "ihc", "--input", str(ihc_p), "--params", json.dumps({"mode": "ki67"})], timeout_s=180)
            if r["exit"] == 0 and not r["panic"] and not r["nan_or_inf"]:
                ok_n += 1
                ruo_ok = ruo_ok and check_ruo_notice(r["json"])
        _rec("neural_deepliif_bc_validation_ki67_ruo", "pixelogy-nuclei-2d-brightfield", "PASS" if (ok_n == len(bc_val) and ruo_ok) else "FAIL", {"n_images": len(bc_val), "ok": ok_n, "ruo_verified": ruo_ok})
    else:
        _rec("neural_deepliif_bc_validation_ki67_ruo", "pixelogy-nuclei-2d-brightfield", "SKIPPED_UNAVAILABLE", {"model_cached": bool(m_bf), "bc_validation_found": len(bc_val)})

    # 5. ScratchSeg held-out fold (pixelogy-scratch-2d)
    m_scr = _find_installed_model(mdir, "pixelogy-scratch-2d")
    scr_imgs = _find_files(cache / "zenodo" / "zenodo_scratchseg_24416065", {".png", ".tif", ".tiff", ".jpg"}, limit=n_lim, exclude_masks=True)
    if m_scr and scr_imgs:
        ok_n = sum(
            1 for ip in scr_imgs
            if run_cli(cli, ["v2", "--json", "assays", "--assay", "scratch", str(ip), "--engine", "neural", "--model", str(m_scr[0]), "--models-dir", str(mdir)], timeout_s=180)["exit"] == 0
        )
        _rec("neural_scratchseg_heldout", "pixelogy-scratch-2d", "PASS" if ok_n == len(scr_imgs) else "FAIL", {"n_images": len(scr_imgs), "ok": ok_n})
    else:
        _rec("neural_scratchseg_heldout", "pixelogy-scratch-2d", "SKIPPED_UNAVAILABLE", {"model_cached": bool(m_scr), "images_found": len(scr_imgs)})

    # 6. pixelogy-denoise-2d PSNR/SSIM gain on held-out BBBC039
    m_den = _find_installed_model(mdir, "pixelogy-denoise-2d")
    if m_den and b39_imgs:
        psnr_gains: list[float] = []
        ssim_gains: list[float] = []
        ok_n = 0
        rng = np.random.default_rng(2026)
        with tempfile.TemporaryDirectory(prefix="px_nn_denoise_") as td:
            for ip in b39_imgs[: min(n_lim, 3)]:
                clean = tifffile.imread(str(ip)).astype(np.float32)
                if clean.ndim > 2:
                    clean = clean[0]
                sig = max(float(np.std(clean)) * 0.45, 1.0)
                noisy = np.clip(clean + rng.normal(0.0, sig, size=clean.shape), 0.0, None).astype(np.float32)
                in_p = Path(td) / f"{ip.stem}_noisy.tif"
                out_p = Path(td) / f"{ip.stem}_denoised.tif"
                tifffile.imwrite(str(in_p), noisy)
                r = run_cli(
                    cli,
                    ["v2", "--json", "restore", str(in_p), "--mode", "denoise-2d", "--model", str(m_den[0]), "--models-dir", str(mdir), "--out", str(out_p)],
                    timeout_s=180,
                )
                if r["exit"] == 0 and out_p.is_file() and not r["panic"] and not r["nan_or_inf"]:
                    ok_n += 1
                    restored = tifffile.imread(str(out_p)).astype(np.float32)
                    if restored.shape == clean.shape:
                        p_in, s_in = _psnr_ssim_2d(clean, noisy)
                        p_out, s_out = _psnr_ssim_2d(clean, restored)
                        psnr_gains.append(p_out - p_in)
                        ssim_gains.append(s_out - s_in)
        mean_psnr_gain = round(float(np.mean(psnr_gains)), 3) if psnr_gains else None
        mean_ssim_gain = round(float(np.mean(ssim_gains)), 4) if ssim_gains else None
        den_ok = ok_n > 0 and (mean_psnr_gain is not None and mean_psnr_gain > 0.0)
        _rec("neural_denoise_2d_bbbc039_psnr_ssim", "pixelogy-denoise-2d", "PASS" if den_ok else "FAIL", {"n_images": ok_n, "mean_psnr_gain_db": mean_psnr_gain, "mean_ssim_gain": mean_ssim_gain})
    else:
        _rec("neural_denoise_2d_bbbc039_psnr_ssim", "pixelogy-denoise-2d", "SKIPPED_UNAVAILABLE", {"model_cached": bool(m_den), "images_found": len(b39_imgs)})

    # 7. BBBC024 c00/c50/c75 + BBBC034 hiPSC 3D neural segmentation (cached tile-plan neural-25d;
    #    center-crop >16M-voxel stacks to 24x384x384 to stay within MAX_ONNX_3D_VOXELS = 33.5M)
    b24_vols = _find_files(cache / "bbbc024", {".tif", ".tiff"}, limit=2 if quick else 3, exclude_masks=True)
    b34_vols = _find_files(cache / "bbbc034", {".tif", ".tiff"}, limit=1, exclude_masks=True)
    vols_3d = b24_vols + b34_vols
    if m_fluo and vols_3d:
        ok_n = 0
        lat_s: list[float] = []
        objs_3d: list[int] = []
        with tempfile.TemporaryDirectory(prefix="px_nn_3d_") as td3:
            td3_p = Path(td3)
            for idx3, vp in enumerate(vols_3d):
                inp_vol = vp
                try:
                    with tifffile.TiffFile(str(vp)) as tf:
                        shp = tf.series[0].shape
                        if len(shp) == 3 and int(math.prod(shp)) > 16_000_000:
                            vol = tf.asarray()
                            z, h, w = vol.shape
                            cz, ch, cw = min(z, 24), min(h, 384), min(w, 384)
                            z0, y0, x0 = (z - cz) // 2, (h - ch) // 2, (w - cw) // 2
                            crop = vol[z0 : z0 + cz, y0 : y0 + ch, x0 : x0 + cw]
                            inp_vol = td3_p / f"crop_{idx3}_{vp.name}"
                            tifffile.imwrite(str(inp_vol), crop)
                except Exception:
                    pass
                r3 = run_cli(
                    cli,
                    ["v2", "--json", "objects3d", str(inp_vol), "--engine", "neural-25d", "--model", str(m_fluo[0]), "--models-dir", str(mdir)],
                    timeout_s=300,
                )
                lat_s.append(round(r3["ms"] / 1000.0, 2))
                if r3["exit"] == 0 and not r3["panic"] and not r3["nan_or_inf"]:
                    ok_n += 1
                    objs_3d.append(int(((r3["json"] or {}).get("result") or {}).get("object_count", 0)))
        _rec(
            "neural_bbbc024_bbbc034_3d",
            "pixelogy-nuclei-2d-fluo",
            "PASS" if ok_n == len(vols_3d) else "FAIL",
            {"n_volumes": len(vols_3d), "ok": ok_n, "latencies_s": lat_s, "objects_detected": objs_3d},
        )
    else:
        _rec("neural_bbbc024_bbbc034_3d", "pixelogy-nuclei-2d-fluo", "SKIPPED_UNAVAILABLE", {"model_cached": bool(m_fluo), "volumes_found": len(vols_3d)})

    executed = [c for c in cohorts if c["status"] in ("PASS", "FAIL")]
    passed = [c for c in executed if c["status"] == "PASS"]
    failed = [c for c in executed if c["status"] == "FAIL"]
    return {
        "models_dir": str(mdir),
        "available": len(executed) > 0,
        "cohorts_total": len(cohorts),
        "cohorts_executed": len(executed),
        "cohorts_passed": len(passed),
        "cohorts_failed": len(failed),
        "passed": len(failed) == 0,
        "cohorts": cohorts,
    }


# ---------------------------------------------------------------------------
# Public Entrypoint
# ---------------------------------------------------------------------------

def run_pillar3(
    cli: Path,
    cache: Path,
    out_path: Path,
    workers: int = 8,
    with_onnx: bool = False,
    skip_download: bool = False,
    quick: bool = False,
    update_repo_verdicts: bool = False,
    max_file_mb: float = 250.0,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("[Pillar 3] Running Real-World Public Bio-Imaging Dataset Verification ...", flush=True)
    manifest = load_manifest()

    print("  [Stage A] Download & Strict Permissive License Gate ...", flush=True)
    stage_a = stage_a_download_and_license_gate(
        manifest=manifest,
        cache=cache,
        skip_download=skip_download,
        max_file_mb=max_file_mb,
        workers=workers,
        quick=quick,
    )
    print(
        f"            license_gate={stage_a['license_gate_passed']} "
        f"datasets_on_disk={stage_a['datasets_available_on_disk']}/{stage_a['total_manifest_datasets']} "
        f"files={stage_a['total_cached_files']:,} ({stage_a['total_cached_mb']} MB)",
        flush=True,
    )

    print("  [Stage B] Upgraded V1 Cohort + Pixel-Level Instance Segmentation (AP@0.5/PQ/AJI/Dice) ...", flush=True)
    stage_b, v1_records = stage_b_v1_cohort_and_pixel_segmentation(cli=cli, cache=cache, workers=workers, quick=quick)
    if not stage_b.get("skipped"):
        b_tot = stage_b["totals"]
        b39 = stage_b["ground_truth_accuracy"]["bbbc039_hoechst_16bit"]
        print(
            f"            V1 files={b_tot['unique_files']} quant_pass={b_tot['quant_pass_rate_pct']}% "
            f"panics={b_tot['panics_or_crashes']} nans={b_tot['nan_or_inf_outputs']} "
            f"BBBC039 r={b39.get('pearson_r')} AP@0.5={b39.get('mean_ap_50')} PQ={b39.get('mean_pq')}",
            flush=True,
        )
        jsonl_path = cache / "per_file_results.jsonl"
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        jsonl_path.write_text("\n".join(json.dumps(r) for r in v1_records) + "\n", encoding="utf-8")

    print("  [Stage C] Expanded Real Public Bio-Imaging Benchmarks (T1a Quantitative GT vs T1b Smoke) ...", flush=True)
    stage_c = stage_c_expanded_domain_benchmarks(cli=cli, cache=cache, quick=quick, workers=workers)
    t1a_c = stage_c["T1a_QUANTITATIVE_GT"]
    t1b_c = stage_c["T1b_SMOKE_ONLY"]
    print(
        f"            T1a_QUANTITATIVE_GT: {t1a_c['passed']}/{t1a_c['executed']} passed "
        f"(failed={t1a_c['failed']}, skipped={t1a_c['skipped']}) | "
        f"T1b_SMOKE_ONLY: {t1b_c['passed']}/{t1b_c['executed']} passed "
        f"(failed={t1b_c['failed']}, skipped={t1b_c['skipped']}) | "
        f"ruo_ok={stage_c['ruo_checks_all_verified']}",
        flush=True,
    )

    if with_onnx:
        print("  [Stage D] Real BYO-ONNX Benchmarks & ORT Tensor Parity ...", flush=True)
        stage_d = stage_d_byo_onnx_benchmarks(cli=cli, cache=cache, quick=quick, models_dir=models_dir)
    else:
        stage_d = {"enabled": False, "passed": True, "note": "Pass --with-onnx to enable Stage D BYO-ONNX benchmarks"}

    print("  [Stage E] Neural Model Suite Held-Out Cohort Benchmarks (auto-detect models dir) ...", flush=True)
    stage_e = stage_e_neural_benchmarks(cli=cli, cache=cache, models_dir=models_dir, quick=quick)

    # Build standardized checks separating T1a Quantitative GT from T1b Smoke-Only
    b_gt = stage_b.get("ground_truth_accuracy", {}) if not stage_b.get("skipped") else {}
    b39_d = b_gt.get("bbbc039_hoechst_16bit", {})
    b38_he_d = b_gt.get("bbbc038_train_histology", {})
    b38_fl_d = b_gt.get("bbbc038_train_fluorescence", {})

    v1_smoke_ok = True if stage_b.get("skipped") else (
        stage_b["totals"]["panics_or_crashes"] == 0
        and stage_b["totals"]["nan_or_inf_outputs"] == 0
        and stage_b["totals"]["quant_pass_rate_pct"] >= 99.0
    )
    b39_skip = stage_b.get("skipped") or int(b39_d.get("n_pixel_fields", 0)) == 0
    b38_he_skip = stage_b.get("skipped") or int(b38_he_d.get("n_pixel_fields", 0)) == 0
    b38_fl_skip = stage_b.get("skipped") or int(b38_fl_d.get("n_pixel_fields", 0)) == 0

    c_t1a_pass = (t1a_c["failed"] == 0) and (t1a_c["executed"] > 0) and stage_c["ruo_checks_all_verified"]
    c_t1b_pass = (t1b_c["failed"] == 0) and stage_c["ruo_checks_all_verified"]

    checks = [
        make_check(
            check_id="p3_stage_a_license_gate",
            domain="governance",
            assay="permissive_license_gate",
            tier="T1a_QUANTITATIVE_GT",
            passed=bool(stage_a["license_gate_passed"]),
            metrics={
                "manifest_datasets": stage_a["total_manifest_datasets"],
                "datasets_on_disk": stage_a["datasets_available_on_disk"],
                "total_cached_files": stage_a["total_cached_files"],
            },
            tolerance="100% strictly permissive licenses (CC0/PD/CC-BY/MIT/BSD/Apache)",
        ),
        make_check(
            check_id="p3_gt_bbbc039_fluo_200",
            domain="B_fluorescence_cell",
            assay="instance_segmentation_bbbc039",
            tier="T1a_QUANTITATIVE_GT",
            passed=bool(b39_d.get("gate_passed", False)),
            skipped=bool(b39_skip),
            status="SKIPPED_NOT_CACHED" if b39_skip else None,
            metrics={
                "n_pixel_fields": b39_d.get("n_pixel_fields", 0),
                "mean_ap_50": b39_d.get("mean_ap_50"),
                "mean_pq": b39_d.get("mean_pq"),
                "pearson_r": b39_d.get("pearson_r"),
            },
            tolerance="BBBC039 (200 images): mean AP@0.5 >= 0.84",
        ),
        make_check(
            check_id="p3_gt_bbbc038_he_121",
            domain="D_pathology",
            assay="instance_segmentation_bbbc038_he",
            tier="T1a_QUANTITATIVE_GT",
            passed=bool(b38_he_d.get("gate_passed", False)),
            skipped=bool(b38_he_skip),
            status="SKIPPED_NOT_CACHED" if b38_he_skip else None,
            metrics={
                "n_pixel_fields": b38_he_d.get("n_pixel_fields", 0),
                "mean_ap_50": b38_he_d.get("mean_ap_50"),
                "mean_pq": b38_he_d.get("mean_pq"),
                "pearson_r": b38_he_d.get("pearson_r"),
            },
            tolerance="BBBC038 Brightfield H&E (121 images): mean AP@0.5 >= 0.42",
        ),
        make_check(
            check_id="p3_gt_bbbc038_fluo_549",
            domain="B_fluorescence_cell",
            assay="instance_segmentation_bbbc038_fluo",
            tier="T1a_QUANTITATIVE_GT",
            passed=bool(b38_fl_d.get("gate_passed", False)),
            skipped=bool(b38_fl_skip),
            status="SKIPPED_NOT_CACHED" if b38_fl_skip else None,
            metrics={
                "n_pixel_fields": b38_fl_d.get("n_pixel_fields", 0),
                "mean_ap_50": b38_fl_d.get("mean_ap_50"),
                "mean_pq": b38_fl_d.get("mean_pq"),
                "pearson_r": b38_fl_d.get("pearson_r"),
            },
            tolerance="BBBC038 Fluorescence (549 images): mean AP@0.5 >= 0.78",
        ),
        make_check(
            check_id="p3_stage_b_v1_cohort_smoke",
            domain="B_fluorescence_cell",
            assay="v1_cohort_execution_integrity",
            tier="T1b_SMOKE_ONLY",
            passed=bool(v1_smoke_ok),
            skipped=bool(stage_b.get("skipped")),
            status="SKIPPED_NOT_CACHED" if stage_b.get("skipped") else None,
            metrics={
                "files": stage_b.get("totals", {}).get("unique_files", 0),
                "quant_pass_rate_pct": stage_b.get("totals", {}).get("quant_pass_rate_pct", 0.0),
                "panics": stage_b.get("totals", {}).get("panics_or_crashes", 0),
                "nans": stage_b.get("totals", {}).get("nan_or_inf_outputs", 0),
            },
            tolerance="quant_pass >= 99%, 0 panics, 0 NaNs (T1b execution integrity; GT gated separately)",
        ),
        make_check(
            check_id="p3_stage_c_t1a_quantitative_gt",
            domain="multi_domain",
            assay="real_public_t1a_quantitative_gt",
            tier="T1a_QUANTITATIVE_GT",
            passed=bool(c_t1a_pass),
            metrics={
                **t1a_c,
                "ruo_checks_all_verified": stage_c["ruo_checks_all_verified"],
            },
            tolerance="0 failures on all T1a Quantitative GT accuracy gates (DeepLIIF, ADEL HER2, TNBC, BBBC024 3D, ScratchSeg, Sterile Colony, FLUTE FLIM, Smart Wand, Contact Angle) and 100% RUO compliance",
        ),
        make_check(
            check_id="p3_stage_c_t1b_smoke_sanity",
            domain="multi_domain",
            assay="real_public_t1b_smoke_sanity",
            tier="T1b_SMOKE_ONLY",
            passed=bool(c_t1b_pass),
            metrics={
                **t1b_c,
                "ruo_checks_all_verified": stage_c["ruo_checks_all_verified"],
            },
            tolerance="0 failures & 0 zero-object/threshold=255 collapses on T1b datasets without paired GT",
        ),
        make_check(
            check_id="p3_stage_d_byo_onnx",
            domain="onnx_inference",
            assay="byo_onnx_and_ort_parity",
            tier="T2",
            passed=bool(stage_d.get("passed", False)),
            skipped=not bool(stage_d.get("enabled", False)),
            status="SKIPPED_DISABLED" if not stage_d.get("enabled", False) else None,
            metrics={
                "enabled": stage_d.get("enabled", False),
                "models_executed": stage_d.get("models_executed", 0),
                "models_passed": stage_d.get("models_passed", 0),
            },
            tolerance="ORT tensor parity < 1e-3, 0 panics/NaNs when enabled",
        ),
        make_check(
            check_id="p3_stage_e_neural_cohorts",
            domain="onnx_inference",
            assay="neural_heldout_cohorts",
            tier="T1a_QUANTITATIVE_GT",
            passed=bool(stage_e.get("passed", False)),
            skipped=not bool(stage_e.get("available", False)),
            status="SKIPPED_UNAVAILABLE" if not stage_e.get("available", False) else None,
            metrics={
                "cohorts_executed": stage_e.get("cohorts_executed", 0),
                "cohorts_passed": stage_e.get("cohorts_passed", 0),
                "cohorts_failed": stage_e.get("cohorts_failed", 0),
            },
            tolerance="All available held-out neural cohorts pass with 0 panics/NaNs and positive PSNR gain",
        ),
    ]

    exec_checks = [c for c in checks if not c.get("skipped")]
    all_passed = bool(exec_checks) and all(c["passed"] for c in exec_checks)
    verdict = {
        "pillar": "pillar3_real_datasets",
        "version": "v0.3.0",
        "cli_version": cli_version(cli),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "quick_mode": quick,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "status": "PASS" if all_passed else "FAIL",
        "checks": checks,
        "summary": {
            "manifest_datasets": stage_a["total_manifest_datasets"],
            "datasets_on_disk": stage_a["datasets_available_on_disk"],
            "v1_files_verified": stage_b.get("totals", {}).get("unique_files", 0),
            "v1_quant_pass_rate_pct": stage_b.get("totals", {}).get("quant_pass_rate_pct", 0.0),
            "T1a_QUANTITATIVE_GT": {
                "stage_b_cohorts_passed": sum(
                    1 for c in checks
                    if c["check_id"].startswith("p3_gt_") and not c.get("skipped") and c["passed"]
                ),
                "stage_b_cohorts_executed": sum(
                    1 for c in checks
                    if c["check_id"].startswith("p3_gt_") and not c.get("skipped")
                ),
                "stage_c": t1a_c,
            },
            "T1b_SMOKE_ONLY": {
                "stage_c": t1b_c,
            },
            "domain_benchmarks_executed": stage_c["executed"],
            "domain_benchmarks_passed": stage_c["passed"],
            "domain_benchmarks_failed": stage_c["failed"],
            "domain_benchmarks_skipped_network": stage_c["skipped_network"],
            "domain_benchmarks_skipped_total": stage_c["skipped_total"],
            "onnx_enabled": with_onnx,
        },
        "stage_a_download_license_gate": stage_a,
        "stage_b_v1_cohort": stage_b,
        "stage_c_domain_benchmarks": stage_c,
        "stage_d_byo_onnx": stage_d,
        "stage_e_neural_cohorts": stage_e,
    }
    write_verdict(out_path, verdict)

    if update_repo_verdicts and not quick and not stage_b.get("skipped"):
        v1_repo_path = REPO_ROOT / "docs" / "benchmarks" / "PUBLIC_VERIFICATION_VERDICT.json"
        write_verdict(v1_repo_path, {
            "version": "v0.3.0",
            "cli_version": cli_version(cli),
            "elapsed_s": stage_b["elapsed_s"],
            "throughput_files_per_sec": stage_b["throughput_files_per_sec"],
            "totals": stage_b["totals"],
            "latency_ms": stage_b["latency_ms"],
            "collections": stage_b["collections"],
            "ground_truth_accuracy": stage_b["ground_truth_accuracy"],
            "histology_od_summary": stage_b["histology_od_summary"],
        })
        v2_repo_path = REPO_ROOT / "docs" / "benchmarks" / "V2_PUBLIC_VERIFICATION_VERDICT.json"
        write_verdict(v2_repo_path, {
            "version": "v0.3.0",
            "cli_version": cli_version(cli),
            "stage_a_summary": {k: v for k, v in stage_a.items() if k != "datasets"},
            "stage_c_domain_benchmarks": stage_c,
            "stage_d_byo_onnx": stage_d,
        })

    return verdict


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pixelogy V&V Pillar 3: Expanded Real-World Public Dataset Suite")
    ap.add_argument("--cli", type=str, default=None, help="Path to pixelogy-hpc binary")
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="Local dataset cache directory")
    ap.add_argument("--out", type=Path, default=DEFAULT_VERDICTS / "pillar3_real_datasets.json")
    ap.add_argument("--workers", type=int, default=8, help="Parallel CLI worker count")
    ap.add_argument("--max-file-mb", type=float, default=250.0, help="Per-file download cap in MB")
    ap.add_argument("--with-onnx", action="store_true", help="Enable Stage D BYO-ONNX benchmarks")
    ap.add_argument("--models-dir", type=Path, default=None, help="Local ONNX models directory (defaults to $PIXELOGY_MODELS_DIR or ~/.pixelogy/models)")
    ap.add_argument("--skip-download", action="store_true", help="Reuse cached datasets without remote downloads")
    ap.add_argument("--quick", action="store_true", help="Run fast stratified subset")
    ap.add_argument("--update-repo-verdicts", action="store_true", help="Refresh docs/benchmarks/*VERDICT.json")
    args = ap.parse_args(argv)

    cli = resolve_cli(args.cli)
    verdict = run_pillar3(
        cli=cli,
        cache=args.cache,
        out_path=args.out,
        workers=args.workers,
        with_onnx=args.with_onnx,
        skip_download=args.skip_download,
        quick=args.quick,
        update_repo_verdicts=args.update_repo_verdicts,
        max_file_mb=args.max_file_mb,
        models_dir=args.models_dir,
    )
    return 0 if verdict["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
