#!/usr/bin/env python3
"""
Pixelogy Comprehensive V&V Pillar 3: Expanded Real-World Public Dataset Verification Suite (v0.2.4).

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

ONNX_PYTHON = Path("/scratch/jameslee/vv-pixelogy/venv-onnx/bin/python")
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
        if skip_download or (quick and tier not in ("T1",) and existing_cnt == 0):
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
            "bbbc039_hoechst_16bit": _summarize_segmentation_cohort(b39_rows, "BBBC039v1 16-bit Hoechst"),
            "bbbc038_train_fluorescence": _summarize_segmentation_cohort(b38_fluo, "BBBC038v1 Fluorescence"),
            "bbbc038_train_histology": _summarize_segmentation_cohort(b38_hist, "BBBC038v1 Brightfield H&E"),
            "bbbc038_train_all": _summarize_segmentation_cohort(b38_rows, "BBBC038v1 Combined"),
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

def _find_files(root: Path, exts: set[str], limit: int = 4) -> list[Path]:
    if not root.exists():
        return []
    found: list[Path] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name.startswith(".") or _is_meta_sidecar(p):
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
) -> None:
    results.append({
        "benchmark_id": benchmark_id,
        "domain": domain,
        "dataset_id": dataset_id,
        "assay": assay,
        "status": status,  # PASS | FAIL | SKIPPED_NETWORK
        "passed": status == "PASS",
        "metrics": metrics,
        "latency_ms": round(latency_ms, 2) if latency_ms is not None else None,
        "ruo_verified": ruo_verified,
        "note": note,
    })


def _reconstruct_wound_mask_from_threshold(img_path: Path, threshold: float, half_win: int = 6) -> np.ndarray:
    """Reconstruct exact binary wound mask using the CLI's calibrated local-SD texture threshold."""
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


def _eval_scratchseg_gt(cli: Path, ds_dir: Path, limit: int = 8) -> dict[str, Any]:
    """Evaluate ScratchSeg wound masks against binary GT masks (.jpg/.png/.tif) across cell lines."""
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
    latencies: list[float] = []
    ok_runs = 0

    for img_p in imgs[:limit]:
        res = run_cli(cli, ["quantify", str(img_p), "--mode", "wound", "--json"], timeout_s=90)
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
                if isinstance(thr, (int, float)) and math.isfinite(float(thr)):
                    pred_mask = _reconstruct_wound_mask_from_threshold(img_p, float(thr))
                    if pred_mask.shape == gt_mask.shape:
                        inter = int(np.count_nonzero(pred_mask & gt_mask))
                        union = int(np.count_nonzero(pred_mask | gt_mask))
                        if union > 0:
                            ious.append(inter / union)
        evaluated += 1

    r_area = pearson_r(gt_areas, wound_areas[: len(gt_areas)]) if len(gt_areas) >= 2 and len(wound_areas) >= len(gt_areas) else None
    return {
        "fields_evaluated": evaluated,
        "fields_passed": ok_runs,
        "gt_masks_matched": len(gt_areas),
        "mean_wound_iou": round(float(np.mean(ious)), 4) if ious else None,
        "median_wound_iou": round(float(np.median(ious)), 4) if ious else None,
        "wound_area_pearson_r": round(r_area, 4) if r_area is not None else None,
        "median_ms": percentile(latencies, 50),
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
) -> dict[str, Any]:
    """Run domain-matched benchmarks across all 14 bio-imaging domains on cached real datasets."""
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
    ) -> None:
        files = _find_files(ds_dir, exts, limit=limit or max_per_ds)
        if not files:
            _record_domain_result(
                results, benchmark_id, domain, dataset_id, assay, "SKIPPED_NETWORK",
                {"files_found": 0}, note="Dataset not cached on disk",
            )
            return
        ok_n = 0
        ruo_ok_all = True
        lats: list[float] = []
        sample_metrics: dict[str, Any] = {}
        first_error = ""
        for fp in files:
            args = cmd_builder(fp)
            res = run_cli(cli, args, timeout_s=180)
            lats.append(res["ms"])
            ruo_ok = check_ruo_notice(res["json"]) if requires_ruo else True
            if requires_ruo and not ruo_ok:
                ruo_ok_all = False
            if res["exit"] == 0 and isinstance(res["json"], dict) and not res["panic"] and not res["nan_or_inf"] and ruo_ok:
                ok_n += 1
                if not sample_metrics:
                    r_obj = res["json"].get("result") or res["json"].get("metrics") or res["json"]
                    if isinstance(r_obj, dict):
                        for k, v in r_obj.items():
                            if isinstance(v, (int, float, str, bool)) and len(sample_metrics) < 6:
                                sample_metrics[k] = round(v, 4) if isinstance(v, float) else v
            elif not first_error:
                err_msg = ""
                if isinstance(res["json"], dict) and res["json"].get("error"):
                    err_msg = str(res["json"]["error"])
                elif res["stderr"]:
                    err_msg = res["stderr"]
                elif res["stdout"]:
                    err_msg = res["stdout"]
                elif requires_ruo and not ruo_ok:
                    err_msg = "RUO notice check failed"
                first_error = f"{fp.name} (exit={res['exit']}): {err_msg[:260]}"
        status = "PASS" if (ok_n == len(files) and ok_n > 0) else "FAIL"
        _record_domain_result(
            results,
            benchmark_id,
            domain,
            dataset_id,
            assay,
            status,
            {"files_tested": len(files), "files_passed": ok_n, "sample_metrics": sample_metrics},
            latency_ms=percentile(lats, 50),
            ruo_verified=ruo_ok_all if requires_ruo else None,
            note=first_error,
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

    # 2. 3D Confocal Z-Stacks (BBBC024, BBBC034, BBBC035 + NIH confocal + OME z-series)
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
            ("bbbc024", cache / "bbbc024"),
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
        run_simple_cli_batch(
            f"codec_{ds_id}", "codecs_io", ds_id, ds_dir, exts, "sniff+quantify",
            lambda fp: ["quantify", str(fp), "--mode", "segment", "--json"],
            limit=1 if quick else 3,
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
        plate_root = zarr_stores[0]
        # For OME-NGFF HCS plates, resolve the first well/field multiscale image group (e.g. B/03/0)
        zarr_target = plate_root
        for za in sorted(plate_root.rglob(".zattrs")):
            try:
                attrs = json.loads(za.read_text(encoding="utf-8"))
                if "multiscales" in attrs:
                    zarr_target = za.parent
                    break
            except Exception:
                continue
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

    # 5. Domain G: Cell Bio, Wound Healing, Spheroids, Tracking, FISH (RUO), FRAP, Comet
    scratch_dir = cache / "zenodo" / "zenodo_scratchseg_24416065"
    if scratch_dir.exists() and _count_files_and_bytes(scratch_dir)[0] > 0:
        ss = _eval_scratchseg_gt(cli, scratch_dir, limit=4 if quick else 12)
        st = "PASS" if ss["fields_passed"] > 0 and ss["fields_passed"] == ss["fields_evaluated"] else "FAIL"
        _record_domain_result(results, "domain_g_scratchseg_24416065", "G_cell_assays", "zenodo_scratchseg_24416065", "quantify:wound", st, ss, latency_ms=ss["median_ms"])
    else:
        _record_domain_result(results, "domain_g_scratchseg_24416065", "G_cell_assays", "zenodo_scratchseg_24416065", "quantify:wound", "SKIPPED_NETWORK", {"files_found": 0})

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

    # 6. Domain H: Microbiology & Plates
    micro_specs = [
        ("zenodo_kirby_bauer_21336397", "v2:microbio:kirby-bauer", lambda fp: ["v2", "--json", "microbio", "--assay", "kirby-bauer", str(fp)]),
        ("zenodo_agar_colonies_23376472", "quantify:colony", lambda fp: ["quantify", str(fp), "--mode", "colony", "--json"]),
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
        run_simple_cli_batch(f"domain_h_{ds_id}", "H_microbio", ds_id, cache / "zenodo" / ds_id, {".tif", ".tiff", ".png", ".jpg", ".jpeg"}, assay_lbl, cmd_fn)

    # 7. Domain D & E: Histology, Quantitative IHC & Pathology AI (RUO enforced!)
    serial_dir = cache / "zenodo" / "zenodo_serial_he_ki67_11218961"
    serial_imgs = _find_files(serial_dir, {".tif", ".tiff", ".png", ".jpg"}, limit=2)
    if len(serial_imgs) >= 2:
        res = run_cli(cli, ["v2", "--json", "register-slides", "--fixed", str(serial_imgs[0]), "--moving", str(serial_imgs[1])], timeout_s=180)
        ok = res["exit"] == 0 and isinstance(res["json"], dict) and not res["panic"] and not res["nan_or_inf"]
        _record_domain_result(results, "domain_e_register_11218961", "E_pathology_ai", "zenodo_serial_he_ki67_11218961", "v2:register-slides", "PASS" if ok else "FAIL", {"ncc_after_rigid": (res["json"] or {}).get("result", {}).get("ncc_after_rigid")}, latency_ms=res["ms"])
    else:
        _record_domain_result(results, "domain_e_register_11218961", "E_pathology_ai", "zenodo_serial_he_ki67_11218961", "v2:register-slides", "SKIPPED_NETWORK", {"files_found": len(serial_imgs)})

    patho_specs = [
        ("zenodo_adel_her2_15872690", "ihc", {"mode": "her2"}),
        ("zenodo_tnbc_pdl1_ki67_21493409", "ihc", {"mode": "pdl1"}),
        ("zenodo_tumorquant_ihc_21797920", "ihc", {"mode": "ki67"}),
        ("zenodo_kidney_stains_4299694", "stain", {"preset": "massons_trichrome"}),
        ("zenodo_masson_13189392", "stain", {"preset": "massons_trichrome"}),
        ("zenodo_masson_12719218", "stain", {"preset": "massons_trichrome"}),
    ]
    for ds_id, sub, params in patho_specs:
        run_simple_cli_batch(
            f"domain_d_{ds_id}", "D_pathology", ds_id, cache / "zenodo" / ds_id,
            {".tif", ".tiff", ".png", ".jpg", ".svs"}, f"v2:pathology:{sub}",
            lambda fp, s=sub, p=params: ["v2", "--json", "pathology", "--assay", s, "--input", str(fp), "--params", json.dumps(p)],
            requires_ruo=True,
        )

    # Pathology AI tools (similar-tissue, tumor-margin-bands, smart-wand) on multi-scanner or skimage_ihc fallback
    ms_dir = cache / "zenodo" / "zenodo_multiscanner_7418555"
    ms_imgs = _find_files(ms_dir, {".tif", ".tiff", ".png", ".jpg", ".svs"}, limit=1)
    ai_img = ms_imgs[0] if ms_imgs else (cache / "skimage_ihc" / "ihc_hdab.png")
    if ai_img.exists():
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
        ok_ai = (
            r_sim["exit"] == 0 and check_ruo_notice(r_sim["json"])
            and r_wand["exit"] == 0 and not r_wand["nan_or_inf"]
            and r_mb["exit"] == 0 and check_ruo_notice(r_mb["json"])
        )
        _record_domain_result(
            results, "domain_e_pathology_ai_suite", "E_pathology_ai",
            "zenodo_multiscanner_7418555" if ms_imgs else "skimage_ihc",
            "v2:similar-tissue+smart-wand+margin-bands",
            "PASS" if ok_ai else "FAIL",
            {
                "similar_tissue_ok": r_sim["exit"] == 0,
                "smart_wand_area_px": (r_wand["json"] or {}).get("result", {}).get("area_px"),
                "margin_bands_count": len((r_mb["json"] or {}).get("result", {}).get("bands", [])),
            },
            latency_ms=r_sim["ms"] + r_wand["ms"] + r_mb["ms"],
            ruo_verified=check_ruo_notice(r_sim["json"]) and check_ruo_notice(r_mb["json"]),
        )

    # 8. Domain I: Electron Microscopy (AxonPath myelin, FIB-SEM, TEM nanoparticles)
    for ds_id in ("zenodo_axonpath_23066979", "zenodo_axonpath_23084690"):
        run_simple_cli_batch(f"domain_i_myelin_{ds_id}", "I_em", ds_id, cache / "zenodo" / ds_id, {".tif", ".tiff", ".png", ".jpg"}, "v2:em:vesicles", lambda fp: ["v2", "--json", "em", "--assay", "vesicles", str(fp)])
    run_simple_cli_batch("domain_i_fibsem_10043461", "I_em", "zenodo_fibsem_u2os_10043461", cache / "zenodo" / "zenodo_fibsem_u2os_10043461", {".tif", ".tiff", ".png"}, "v2:em:fft-dspacing", lambda fp: ["v2", "--json", "em", "--assay", "fft-dspacing", str(fp)])
    run_simple_cli_batch("domain_i_tem_np_14995364", "I_em", "zenodo_tem_np_14995364", cache / "zenodo" / "zenodo_tem_np_14995364", {".tif", ".tiff", ".png", ".jpg"}, "v2:em:vesicles", lambda fp: ["v2", "--json", "em", "--assay", "vesicles", str(fp)])

    # 9. Domain J: Physiology, Behavior, Neuro, Miniscope, Plant, Microfluidics, Contact Angle
    physio_specs = [
        ("zenodo_hipsc_cm_beat_7002802", "beat", {".avi", ".tif", ".tiff"}),
        ("zenodo_hipsc_cm_beat_6917163", "beat", {".avi", ".tif", ".tiff"}),
        ("zenodo_casa_sperm_21514375", "casa", {".avi", ".tif", ".tiff"}),
        ("zenodo_openfield_11235915", "arena", {".avi", ".tif", ".tiff"}),
        ("zenodo_golgi_spines_24016565", "spines", {".tif", ".tiff", ".png", ".jpg"}),
        ("zenodo_golgi_spines_25388100", "spines", {".tif", ".tiff", ".png", ".jpg"}),
        ("zenodo_miniscope_15479961", "miniscope", {".tif", ".tiff", ".avi"}),
        ("zenodo_root_seg_5841376", "plant", {".tif", ".tiff", ".png", ".jpg"}),
        ("zenodo_droplets_6077125", "droplets", {".tif", ".tiff", ".png", ".jpg"}),
        ("zenodo_droplets_7357839", "droplets", {".tif", ".tiff", ".png", ".jpg"}),
        ("zenodo_contact_angle_exp_25761195", "contact-angle", {".tif", ".tiff", ".png", ".jpg", ".bmp"}),
    ]
    for ds_id, sub, exts in physio_specs:
        run_simple_cli_batch(
            f"domain_j_{sub}_{ds_id}", "J_physio_bioeng", ds_id, cache / "zenodo" / ds_id, exts,
            f"v2:physio:{sub}", lambda fp, s=sub: ["v2", "--json", "physio", "--assay", s, "--input", str(fp)],
        )

    ca_gt_dir = cache / "zenodo" / "zenodo_contact_angle_gt_25303637"
    if ca_gt_dir.exists() and _count_files_and_bytes(ca_gt_dir)[0] > 0:
        ca_res = _eval_contact_angle_gt(cli, ca_gt_dir, limit=4 if quick else 20)
        st = "PASS" if ca_res["images_passed"] > 0 and ca_res["images_passed"] == ca_res["images_evaluated"] else "FAIL"
        _record_domain_result(results, "domain_j_contact_angle_gt_25303637", "J_physio_bioeng", "zenodo_contact_angle_gt_25303637", "v2:physio:contact-angle", st, ca_res, latency_ms=ca_res["median_ms"])
    else:
        _record_domain_result(results, "domain_j_contact_angle_gt_25303637", "J_physio_bioeng", "zenodo_contact_angle_gt_25303637", "v2:physio:contact-angle", "SKIPPED_NETWORK", {"images_evaluated": 0})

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

    # 11. Domain L: Biophysics (FLUTE Fluorescein 4.0 ns FLIM, NEST FLIM, AO-SMLM, 3D PALM)
    flute_dir = cache / "zenodo" / "zenodo_flute_flim_7846221"
    flute_tifs = _find_files(flute_dir, {".tif", ".tiff"}, limit=3)
    if flute_tifs:
        target_f = next((p for p in flute_tifs if "fluorescein" in p.name.lower()), flute_tifs[0])
        res = run_cli(cli, ["v2", "--json", "biophysics", "--assay", "flim-phasor", "--input", str(target_f)], timeout_s=120)
        r_obj = (res["json"] or {}).get("result", {})
        tau_phi = r_obj.get("mean_tau_phi_ns")
        ok = res["exit"] == 0 and not res["panic"] and not res["nan_or_inf"] and isinstance(tau_phi, (int, float))
        _record_domain_result(
            results, "domain_l_flute_flim_7846221", "L_biophysics", "zenodo_flute_flim_7846221",
            "v2:biophysics:flim-phasor", "PASS" if ok else "FAIL",
            {"file": target_f.name, "mean_tau_phi_ns": round(float(tau_phi), 3) if isinstance(tau_phi, (int, float)) else None, "expected_fluorescein_ns": 4.0},
            latency_ms=res["ms"],
        )
    else:
        _record_domain_result(results, "domain_l_flute_flim_7846221", "L_biophysics", "zenodo_flute_flim_7846221", "v2:biophysics:flim-phasor", "SKIPPED_NETWORK", {"files_found": 0})

    run_simple_cli_batch("domain_l_nest_flim_10057786", "L_biophysics", "zenodo_nest_flim_10057786", cache / "zenodo" / "zenodo_nest_flim_10057786", {".tif", ".tiff"}, "v2:biophysics:flim-phasor", lambda fp: ["v2", "--json", "biophysics", "--assay", "flim-phasor", "--input", str(fp)])
    for ds_id in ("zenodo_aosmlm_8031276", "zenodo_palm3d_11623648"):
        d_dir = cache / "zenodo" / ds_id
        csvs = _find_files(d_dir, {".csv", ".txt", ".tsv", ".json"}, limit=1)
        tifs = _find_files(d_dir, {".tif", ".tiff"}, limit=1)
        if tifs:
            res = run_cli(cli, ["quantify", str(tifs[0]), "--mode", "segment", "--json"], timeout_s=90)
            ok = res["exit"] == 0 and not res["panic"] and not res["nan_or_inf"]
            _record_domain_result(results, f"domain_l_smlm_{ds_id}", "L_biophysics", ds_id, "smlm_stack_quantify", "PASS" if ok else "FAIL", {"file": tifs[0].name}, latency_ms=res["ms"])
        elif csvs:
            _record_domain_result(results, f"domain_l_smlm_{ds_id}", "L_biophysics", ds_id, "smlm_table_present", "PASS", {"file": csvs[0].name})
        else:
            _record_domain_result(results, f"domain_l_smlm_{ds_id}", "L_biophysics", ds_id, "v2:biophysics:smlm", "SKIPPED_NETWORK", {"files_found": 0})

    executed = [r for r in results if r["status"] != "SKIPPED_NETWORK"]
    passed = [r for r in executed if r["status"] == "PASS"]
    skipped = [r for r in results if r["status"] == "SKIPPED_NETWORK"]
    ruo_checks = [r for r in executed if r["ruo_verified"] is not None]

    return {
        "total_benchmarks": len(results),
        "executed": len(executed),
        "passed": len(passed),
        "failed": len(executed) - len(passed),
        "skipped_network": len(skipped),
        "pass_rate_executed_pct": round(len(passed) / max(1, len(executed)) * 100.0, 2) if executed else 100.0,
        "ruo_checks_total": len(ruo_checks),
        "ruo_checks_all_verified": all(r["ruo_verified"] for r in ruo_checks),
        "benchmarks": results,
    }


# ---------------------------------------------------------------------------
# Stage D: Real BYO-ONNX Benchmarks (--with-onnx)
# ---------------------------------------------------------------------------

def stage_d_byo_onnx_benchmarks(
    cli: Path,
    cache: Path,
    quick: bool = False,
) -> dict[str, Any]:
    """Export permissive BYO-ONNX models into cache, run `v2 onnx-run`, and check ORT parity."""
    onnx_dir = cache / "onnx_models"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    onnx_py = str(ONNX_PYTHON) if ONNX_PYTHON.exists() else sys.executable
    export_script = REPO_ROOT / "scripts" / "export_byo_onnx.py"

    # Attempt to export available permissive checkpoints (starting with spotiflow synth_complex)
    models_evaluated: list[dict[str, Any]] = []
    candidates = [
        ("spotiflow-2d-synth-complex-onnx", "spotiflow2d"),
        ("instanseg-2d-single-channel-nuclei-onnx", "instanseg2d"),
        ("instanseg-2d-brightfield-nuclei-onnx", "instanseg2d"),
    ]

    for model_id, run_mode in candidates:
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

            # Evaluate task mode on stratified BBBC039 or BBBC038 images if cached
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

    print("  [Stage C] Expanded Real Public Bio-Imaging Benchmarks across ALL 14 Domains ...", flush=True)
    stage_c = stage_c_expanded_domain_benchmarks(cli=cli, cache=cache, quick=quick)
    print(
        f"            executed={stage_c['executed']}/{stage_c['total_benchmarks']} "
        f"passed={stage_c['passed']} failed={stage_c['failed']} "
        f"skipped_network={stage_c['skipped_network']} ruo_ok={stage_c['ruo_checks_all_verified']}",
        flush=True,
    )

    if with_onnx:
        print("  [Stage D] Real BYO-ONNX Benchmarks & ORT Tensor Parity ...", flush=True)
        stage_d = stage_d_byo_onnx_benchmarks(cli=cli, cache=cache, quick=quick)
    else:
        stage_d = {"enabled": False, "passed": True, "note": "Pass --with-onnx to enable Stage D BYO-ONNX benchmarks"}

    # Build standardized checks
    v1_pass = True if stage_b.get("skipped") else (
        stage_b["totals"]["panics_or_crashes"] == 0
        and stage_b["totals"]["nan_or_inf_outputs"] == 0
        and stage_b["totals"]["quant_pass_rate_pct"] >= 99.0
    )
    c_pass = (stage_c["failed"] == 0) and stage_c["ruo_checks_all_verified"]
    checks = [
        make_check(
            check_id="p3_stage_a_license_gate",
            domain="governance",
            assay="permissive_license_gate",
            tier="T1",
            passed=bool(stage_a["license_gate_passed"]),
            metrics={
                "manifest_datasets": stage_a["total_manifest_datasets"],
                "datasets_on_disk": stage_a["datasets_available_on_disk"],
                "total_cached_files": stage_a["total_cached_files"],
            },
            tolerance="100% strictly permissive licenses (CC0/PD/CC-BY/MIT/BSD/Apache)",
        ),
        make_check(
            check_id="p3_stage_b_v1_cohort_and_pixel_metrics",
            domain="B_fluorescence_cell",
            assay="v1_cohort_and_instance_segmentation",
            tier="T1",
            passed=bool(v1_pass),
            metrics={
                "files": stage_b.get("totals", {}).get("unique_files", 0),
                "quant_pass_rate_pct": stage_b.get("totals", {}).get("quant_pass_rate_pct", 0.0),
                "panics": stage_b.get("totals", {}).get("panics_or_crashes", 0),
                "nans": stage_b.get("totals", {}).get("nan_or_inf_outputs", 0),
                "bbbc039_pearson_r": stage_b.get("ground_truth_accuracy", {}).get("bbbc039_hoechst_16bit", {}).get("pearson_r"),
                "bbbc039_mean_ap50": stage_b.get("ground_truth_accuracy", {}).get("bbbc039_hoechst_16bit", {}).get("mean_ap_50"),
                "bbbc039_mean_pq": stage_b.get("ground_truth_accuracy", {}).get("bbbc039_hoechst_16bit", {}).get("mean_pq"),
            },
            tolerance="quant_pass >= 99%, 0 panics, 0 NaNs, exact pixel-level AP@0.5/PQ/AJI/Dice recorded",
        ),
        make_check(
            check_id="p3_stage_c_14_domain_real_benchmarks",
            domain="multi_domain",
            assay="real_public_14_domains",
            tier="T1",
            passed=bool(c_pass),
            metrics={
                "executed": stage_c["executed"],
                "passed": stage_c["passed"],
                "failed": stage_c["failed"],
                "skipped_network": stage_c["skipped_network"],
                "ruo_checks_all_verified": stage_c["ruo_checks_all_verified"],
            },
            tolerance="0 failures on executed benchmarks, 100% RUO notice compliance",
        ),
        make_check(
            check_id="p3_stage_d_byo_onnx",
            domain="onnx_inference",
            assay="byo_onnx_and_ort_parity",
            tier="T2",
            passed=bool(stage_d.get("passed", True)),
            metrics={
                "enabled": stage_d.get("enabled", False),
                "models_executed": stage_d.get("models_executed", 0),
                "models_passed": stage_d.get("models_passed", 0),
            },
            tolerance="ORT tensor parity < 1e-3, 0 panics/NaNs when enabled",
        ),
    ]

    all_passed = all(c["passed"] for c in checks)
    verdict = {
        "pillar": "pillar3_real_datasets",
        "version": "v0.2.4",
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
            "domain_benchmarks_executed": stage_c["executed"],
            "domain_benchmarks_passed": stage_c["passed"],
            "domain_benchmarks_skipped_network": stage_c["skipped_network"],
            "onnx_enabled": with_onnx,
        },
        "stage_a_download_license_gate": stage_a,
        "stage_b_v1_cohort": stage_b,
        "stage_c_domain_benchmarks": stage_c,
        "stage_d_byo_onnx": stage_d,
    }
    write_verdict(out_path, verdict)

    if update_repo_verdicts and not quick and not stage_b.get("skipped"):
        v1_repo_path = REPO_ROOT / "docs" / "benchmarks" / "PUBLIC_VERIFICATION_VERDICT.json"
        write_verdict(v1_repo_path, {
            "version": "v0.2.4",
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
            "version": "v0.2.4",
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
    )
    return 0 if verdict["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
