#!/usr/bin/env python3
"""
Pixelogy Large-Scale Public Bio-Imaging Benchmark & Verification Suite (>= 1,000 Real Files).

Downloads ONLY license-cleared Public Domain / CC0 1.0 / CC-BY-4.0 datasets into a
local cache directory (default: /tmp/pixelogy-public-benchmark — never inside the git repo),
runs parallel `pixelogy-hpc` (`sniff`, mode-matched `quantify`, `audit`) across every file,
evaluates nuclear-count accuracy against Broad BBBC039 (200 GT masks) and BBBC038 (670 GT
mask sets), optionally runs a stratified 20+ file Playwright Web Studio drop test, and writes:
  - <cache-dir>/per_file_results.jsonl
  - docs/benchmarks/PUBLIC_VERIFICATION_VERDICT.json

Usage:
  python3 scripts/verify_public_datasets.py
  python3 scripts/verify_public_datasets.py --workers 8 --skip-web
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE = Path("/tmp/pixelogy-public-benchmark")
DEFAULT_VERDICT = REPO_ROOT / "docs" / "benchmarks" / "PUBLIC_VERIFICATION_VERDICT.json"
DEFAULT_CLI = Path.home() / ".cargo" / "bin" / "pixelogy-hpc"

COLLECTIONS_META: dict[str, dict[str, str]] = {
    "bbbc038_train": {
        "name": "Broad BBBC038v1 (2018 Data Science Bowl Nuclei — Stage 1 Train)",
        "license": "CC0 1.0",
        "url": "https://data.broadinstitute.org/bbbc/BBBC038/stage1_train.zip",
        "modality": "Fluorescence DAPI + Brightfield H&E / Histology + Tissue (with GT masks)",
    },
    "bbbc038_test": {
        "name": "Broad BBBC038v1 (2018 Data Science Bowl Nuclei — Stage 1 Test)",
        "license": "CC0 1.0",
        "url": "https://data.broadinstitute.org/bbbc/BBBC038/stage1_test.zip",
        "modality": "Diverse Multi-Modal Microscopy",
    },
    "bbbc039": {
        "name": "Broad BBBC039v1 (U2OS Hoechst 16-bit Fluorescence Nuclei + Masks)",
        "license": "CC0 1.0",
        "url": "https://data.broadinstitute.org/bbbc/BBBC039/images.zip",
        "modality": "16-bit Fluorescence Microscopy (with 200 GT instance masks)",
    },
    "bbbc008": {
        "name": "Broad BBBC008v1 (Human HT29 Colon-Cancer Multi-Channel Fluorescence)",
        "license": "CC0 1.0",
        "url": "https://data.broadinstitute.org/bbbc/BBBC008/BBBC008_v1_images.zip",
        "modality": "Multi-Channel Fluorescence (DNA + Actin)",
    },
    "ome_tiff_2016_06": {
        "name": "OME 2016-06 Official Sample OME-TIFFs (tubhiswt-4D/3D/2D + Artificial)",
        "license": "CC-BY-4.0",
        "url": "https://downloads.openmicroscopy.org/images/OME-TIFF/2016-06/",
        "modality": "4D/5D Companion & Multi-Channel OME-TIFF Hyperstacks",
    },
    "nih_imagej": {
        "name": "NIH ImageJ Official Sample Library (30+ Bio-Imaging Samples)",
        "license": "Public Domain (NIH / US Gov)",
        "url": "https://wsr.imagej.net/images/",
        "modality": "Blots, Gels, 5D Confocal, Fluorescence, Colonies, Spheroids, Brightfield",
    },
    "openslide_aperio": {
        "name": "OpenSlide Aperio .svs Digital Pathology Test Suite",
        "license": "CC0 1.0",
        "url": "https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/",
        "modality": "Whole-Slide H&E Pathology (JPEG/RGB & JPEG2000 33003)",
    },
    "skimage_ihc": {
        "name": "scikit-image Immunohistochemistry (H-DAB Brightfield)",
        "license": "CC0 / BSD-3-Clause",
        "url": "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.21.0/skimage/data/ihc.png",
        "modality": "Brightfield H-DAB Immunohistochemistry",
    },
}

NIH_SAMPLES: list[tuple[str, str]] = [
    # (filename on wsr.imagej.net/images/, default_mode)
    ("gel.gif", "blot"),
    ("2D_Gel.jpg", "blot"),
    ("Dot_Blot.jpg", "blot"),
    ("Dot_Blots.jpg", "blot"),
    ("mitosis.tif", "coloc"),
    ("confocal-series.zip", "coloc"),
    ("FluorescentCells.jpg", "coloc"),
    ("FluorescentCells.zip", "coloc"),
    ("hela-cells.zip", "coloc"),
    ("Composite.tif", "coloc"),
    ("3_channel_inverted_luts.tif", "coloc"),
    ("Spindly-GFP.zip", "segment"),
    ("Rat_Hippocampal_Neuron.zip", "segment"),
    ("Fibroblast_Cell_Nucleus.jpg", "segment"),
    ("m51.tif", "segment"),
    ("t1-head.zip", "segment"),
    ("flybrain.zip", "segment"),
    ("mri-stack.zip", "segment"),
    ("organ-of-corti.zip", "segment"),
    ("Cell_Colony.jpg", "colony"),
    ("Cell_Colony2.jpg", "colony"),
    ("blobs.gif", "colony"),
    ("particles.gif", "colony"),
    ("embryos.jpg", "spheroid"),
    ("Diatoms.jpg", "segment"),
    ("TEM_filter_sample.jpg", "segment"),
    ("NileBend.jpg", "histology"),
    ("leaf.jpg", "histology"),
    ("AuPbSn40.jpg", "segment"),
    ("Tree_Rings.jpg", "segment"),
    ("SmartSEMSample.tif", "segment"),
    ("PET_Scan.gif", "segment"),
]

SUPPORTED_EXTS = {".tif", ".tiff", ".svs", ".png", ".jpg", ".jpeg", ".gif"}


def curl_download(url: str, dest: Path, timeout_s: int = 120) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return True
    tmp = dest.with_suffix(dest.suffix + ".part")
    cmd = [
        "curl",
        "-fsSL",
        "--retry",
        "2",
        "--connect-timeout",
        "12",
        "--max-time",
        str(timeout_s),
        "-o",
        str(tmp),
        url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
        tmp.rename(dest)
        return True
    if tmp.exists():
        tmp.unlink()
    return False


def extract_zip(zip_path: Path, out_dir: Path, marker_name: str = ".extracted") -> bool:
    marker = out_dir / marker_name
    if marker.exists():
        return True
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                # Strict path traversal guard & skip macOS resource forks
                name = member.filename
                if name.startswith("/") or ".." in Path(name).parts or "__MACOSX" in Path(name).parts:
                    continue
                if Path(name).name.startswith("._"):
                    continue
                zf.extract(member, out_dir)
        marker.write_text("ok\n")
        return True
    except Exception as exc:
        print(f"  WARN failed extracting {zip_path.name}: {exc}", file=sys.stderr)
        return False


def download_all(cache: Path, max_svs_mb: int = 80) -> None:
    print(f"[1/4] Downloading license-cleared public datasets into {cache} ...")
    zips = cache / "_zips"
    zips.mkdir(parents=True, exist_ok=True)

    # 1. Broad BBBC038 (CC0 1.0)
    for split, fname in [("train", "stage1_train.zip"), ("test", "stage1_test.zip")]:
        z = zips / f"bbbc038_{fname}"
        url = f"https://data.broadinstitute.org/bbbc/BBBC038/{fname}"
        if curl_download(url, z, timeout_s=180):
            extract_zip(z, cache / f"bbbc038_{split}")
            print(f"  OK bbbc038_{split}")
        else:
            print(f"  FAIL {url}")

    # 2. Broad BBBC039 (CC0 1.0)
    for part in ("images.zip", "masks.zip"):
        z = zips / f"bbbc039_{part}"
        url = f"https://data.broadinstitute.org/bbbc/BBBC039/{part}"
        if curl_download(url, z, timeout_s=180):
            extract_zip(z, cache / "bbbc039" / part.replace(".zip", ""))
            print(f"  OK bbbc039/{part}")
        else:
            print(f"  FAIL {url}")

    # 3. Broad BBBC008 (CC0 1.0)
    for part in ("BBBC008_v1_images.zip", "BBBC008_v1_foreground.zip"):
        z = zips / part
        url = f"https://data.broadinstitute.org/bbbc/BBBC008/{part}"
        if curl_download(url, z, timeout_s=120):
            extract_zip(z, cache / "bbbc008" / ("images" if "images" in part else "foreground"))
            print(f"  OK bbbc008/{part}")
        else:
            print(f"  FAIL {url}")

    # 4. OME 2016-06 (CC-BY-4.0)
    ome_dir = cache / "ome_tiff_2016_06"
    for zname in ("tubhiswt-4D.zip", "tubhiswt-3D.zip", "tubhiswt-2D.zip"):
        z = zips / zname
        url = f"https://downloads.openmicroscopy.org/images/OME-TIFF/2016-06/{zname}"
        if curl_download(url, z, timeout_s=180):
            extract_zip(z, ome_dir / zname.replace(".zip", ""))
            print(f"  OK ome/{zname}")
        else:
            print(f"  FAIL {url}")
    for art in ("multi-channel-4D-series.ome.tif", "multi-channel-z-series.ome.tif", "multi-channel.ome.tif"):
        url = f"https://downloads.openmicroscopy.org/images/OME-TIFF/2016-06/bioformats-artificial/{art}"
        if curl_download(url, ome_dir / "artificial" / art, timeout_s=60):
            print(f"  OK ome/{art}")

    # 5. OpenSlide Aperio .svs (CC0 1.0)
    svs_dir = cache / "openslide_aperio"
    svs_targets = [
        ("CMU-1-Small-Region.svs", 2),
        ("JP2K-33003-1.svs", 64),
    ]
    for sname, approx_mb in svs_targets:
        if approx_mb > max_svs_mb:
            continue
        url = f"https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/{sname}"
        if curl_download(url, svs_dir / sname, timeout_s=180):
            print(f"  OK openslide/{sname}")
        else:
            print(f"  FAIL {url}")

    # 6. NIH ImageJ Samples (Public Domain)
    nih_dir = cache / "nih_imagej"
    nih_ok = 0
    for fname, _mode in NIH_SAMPLES:
        url = f"https://wsr.imagej.net/images/{fname}"
        if fname.endswith(".zip"):
            z = zips / f"nih_{fname}"
            if curl_download(url, z, timeout_s=90):
                extract_zip(z, nih_dir / fname.replace(".zip", ""))
                nih_ok += 1
        else:
            if curl_download(url, nih_dir / fname, timeout_s=90):
                nih_ok += 1
    print(f"  OK nih_imagej ({nih_ok}/{len(NIH_SAMPLES)} targets)")

    # 7. scikit-image H-DAB IHC (CC0 / BSD-3-Clause)
    ihc_dir = cache / "skimage_ihc"
    ihc_png = ihc_dir / "ihc_hdab.png"
    if curl_download(
        "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.21.0/skimage/data/ihc.png",
        ihc_png,
        timeout_s=60,
    ):
        ihc_tif = ihc_dir / "ihc_hdab.tif"
        if Image is not None and not ihc_tif.exists():
            Image.open(ihc_png).convert("RGB").save(ihc_tif, format="TIFF")
        print("  OK skimage_ihc")


def classify_bbbc038_modality(img_path: Path) -> tuple[str, dict[str, Any]]:
    """Inspect median luminance & chroma to route BBBC038 to fluorescence `segment` vs brightfield `histology`."""
    if Image is None:
        return "segment", {"subtype": "unknown"}
    try:
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            # Fast subsampled stats
            small = rgb.resize((min(w, 128), min(h, 128)))
            px = list(small.getdata())
            lums = [0.2126 * r + 0.7152 * g + 0.0722 * b for r, g, b in px]
            chromas = [max(r, g, b) - min(r, g, b) for r, g, b in px]
            med_lum = statistics.median(lums)
            med_chr = statistics.median(chromas)
            if med_lum >= 120.0 and med_chr >= 12.0:
                return "histology", {"subtype": "brightfield_histology", "med_lum": round(med_lum, 1), "med_chroma": round(med_chr, 1)}
            if med_lum >= 145.0:
                return "histology", {"subtype": "brightfield_light", "med_lum": round(med_lum, 1), "med_chroma": round(med_chr, 1)}
            return "segment", {"subtype": "fluorescence_dark", "med_lum": round(med_lum, 1), "med_chroma": round(med_chr, 1)}
    except Exception:
        return "segment", {"subtype": "unknown"}


def count_bbbc039_gt_nuclei(mask_path: Path) -> int | None:
    """Count exact ground-truth nuclei in a Broad BBBC039 mask PNG.

    BBBC039 masks use a graph-colored encoding in channel 0 (typically values 1..3/4 so
    touching nuclei have distinct colors). Each 4-connected component of identical non-zero
    channel-0 value is one ground-truth nucleus instance.
    """
    if Image is None or not mask_path.exists():
        return None
    try:
        with Image.open(mask_path) as im:
            ch0 = im.split()[0] if im.mode in ("RGB", "RGBA") else im.convert("L")
            w, h = ch0.size
            data = ch0.tobytes()
            visited = bytearray(w * h)
            count = 0
            for idx, val in enumerate(data):
                if val == 0 or visited[idx]:
                    continue
                count += 1
                stack = [idx]
                visited[idx] = 1
                while stack:
                    cur = stack.pop()
                    x = cur % w
                    if x > 0:
                        nb = cur - 1
                        if not visited[nb] and data[nb] == val:
                            visited[nb] = 1
                            stack.append(nb)
                    if x + 1 < w:
                        nb = cur + 1
                        if not visited[nb] and data[nb] == val:
                            visited[nb] = 1
                            stack.append(nb)
                    if cur >= w:
                        nb = cur - w
                        if not visited[nb] and data[nb] == val:
                            visited[nb] = 1
                            stack.append(nb)
                    if cur + w < len(data):
                        nb = cur + w
                        if not visited[nb] and data[nb] == val:
                            visited[nb] = 1
                            stack.append(nb)
            return count
    except Exception:
        return None


def discover_tasks(cache: Path) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # 1. BBBC038 train (670 images + GT mask dirs)
    b38_train = cache / "bbbc038_train"
    if b38_train.exists():
        for sample_dir in sorted(b38_train.iterdir()):
            if not sample_dir.is_dir() or sample_dir.name.startswith("."):
                continue
            img_dir = sample_dir / "images"
            mask_dir = sample_dir / "masks"
            if not img_dir.is_dir():
                continue
            imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in SUPPORTED_EXTS and not p.name.startswith("."))
            if not imgs:
                continue
            img_path = imgs[0]
            gt_count = len([m for m in mask_dir.iterdir() if m.suffix.lower() == ".png" and not m.name.startswith(".")]) if mask_dir.is_dir() else None
            mode, meta = classify_bbbc038_modality(img_path)
            tasks.append({
                "collection": "bbbc038_train",
                "path": str(img_path),
                "rel": str(img_path.relative_to(cache)),
                "mode": mode,
                "gt_nuclei": gt_count,
                "meta": meta,
            })

    # 2. BBBC038 test (65 images)
    b38_test = cache / "bbbc038_test"
    if b38_test.exists():
        for sample_dir in sorted(b38_test.iterdir()):
            if not sample_dir.is_dir() or sample_dir.name.startswith("."):
                continue
            img_dir = sample_dir / "images"
            if not img_dir.is_dir():
                continue
            imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in SUPPORTED_EXTS and not p.name.startswith("."))
            if not imgs:
                continue
            img_path = imgs[0]
            mode, meta = classify_bbbc038_modality(img_path)
            tasks.append({
                "collection": "bbbc038_test",
                "path": str(img_path),
                "rel": str(img_path.relative_to(cache)),
                "mode": mode,
                "gt_nuclei": None,
                "meta": meta,
            })

    # 3. BBBC039 (200 16-bit Hoechst TIFFs + 200 GT masks)
    b39_imgs = cache / "bbbc039" / "images"
    b39_masks = cache / "bbbc039" / "masks"
    mask_map: dict[str, Path] = {}
    if b39_masks.exists():
        for mp in b39_masks.rglob("*.png"):
            if not mp.name.startswith("."):
                mask_map[mp.stem] = mp
    if b39_imgs.exists():
        for img_path in sorted(b39_imgs.rglob("*")):
            if img_path.is_file() and img_path.suffix.lower() in {".tif", ".tiff"} and not img_path.name.startswith("."):
                mp = mask_map.get(img_path.stem)
                gt_count = count_bbbc039_gt_nuclei(mp) if mp else None
                tasks.append({
                    "collection": "bbbc039",
                    "path": str(img_path),
                    "rel": str(img_path.relative_to(cache)),
                    "mode": "segment",
                    "gt_nuclei": gt_count,
                    "meta": {"has_gt_mask": mp is not None},
                })

    # 4. BBBC008 (24 HT29 fluorescence TIFFs)
    b08_imgs = cache / "bbbc008" / "images"
    if b08_imgs.exists():
        for img_path in sorted(b08_imgs.rglob("*")):
            if img_path.is_file() and img_path.suffix.lower() in {".tif", ".tiff"} and not img_path.name.startswith("."):
                tasks.append({
                    "collection": "bbbc008",
                    "path": str(img_path),
                    "rel": str(img_path.relative_to(cache)),
                    "mode": "segment",
                    "gt_nuclei": None,
                    "meta": {},
                })

    # 5. OME-TIFF 2016-06 (86+ companion 4D/3D/2D + artificial OME-TIFFs)
    ome_dir = cache / "ome_tiff_2016_06"
    if ome_dir.exists():
        for img_path in sorted(ome_dir.rglob("*.ome.tif")):
            if img_path.is_file() and not img_path.name.startswith("."):
                # Run coloc on C0 files (tests companion auto-loading!) and multi-channel artificial, segment on C1
                is_coloc = ("_C0_" in img_path.name) or ("multi-channel" in img_path.name) or ("tubhiswt-2D" in str(img_path))
                tasks.append({
                    "collection": "ome_tiff_2016_06",
                    "path": str(img_path),
                    "rel": str(img_path.relative_to(cache)),
                    "mode": "coloc" if is_coloc else "segment",
                    "gt_nuclei": None,
                    "meta": {},
                })

    # 6. OpenSlide Aperio .svs
    svs_dir = cache / "openslide_aperio"
    if svs_dir.exists():
        for img_path in sorted(svs_dir.glob("*.svs")):
            tasks.append({
                "collection": "openslide_aperio",
                "path": str(img_path),
                "rel": str(img_path.relative_to(cache)),
                "mode": "histology",
                "gt_nuclei": None,
                "meta": {"svs_size_mb": round(img_path.stat().st_size / (1024 * 1024), 2)},
            })

    # 7. NIH ImageJ samples
    nih_mode_lookup = {Path(fn).stem.lower(): m for fn, m in NIH_SAMPLES}
    nih_dir = cache / "nih_imagej"
    if nih_dir.exists():
        for img_path in sorted(nih_dir.rglob("*")):
            if img_path.is_file() and img_path.suffix.lower() in SUPPORTED_EXTS and not img_path.name.startswith("."):
                stem = img_path.stem.lower()
                parent = img_path.parent.name.lower()
                mode = nih_mode_lookup.get(stem) or nih_mode_lookup.get(parent) or "segment"
                tasks.append({
                    "collection": "nih_imagej",
                    "path": str(img_path),
                    "rel": str(img_path.relative_to(cache)),
                    "mode": mode,
                    "gt_nuclei": None,
                    "meta": {},
                })

    # 8. scikit-image H-DAB IHC
    ihc_dir = cache / "skimage_ihc"
    if ihc_dir.exists():
        for img_path in sorted(ihc_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in SUPPORTED_EXTS:
                tasks.append({
                    "collection": "skimage_ihc",
                    "path": str(img_path),
                    "rel": str(img_path.relative_to(cache)),
                    "mode": "histology",
                    "gt_nuclei": None,
                    "meta": {},
                })

    return tasks


def has_nan_or_inf(obj: Any) -> bool:
    if isinstance(obj, float):
        return math.isnan(obj) or math.isinf(obj)
    if isinstance(obj, dict):
        return any(has_nan_or_inf(v) for v in obj.values())
    if isinstance(obj, list):
        return any(has_nan_or_inf(v) for v in obj)
    return False


def run_cli(cli: Path, args: list[str], timeout_s: int = 90) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        p = subprocess.run([str(cli)] + args, capture_output=True, text=True, timeout=timeout_s)
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        parsed = None
        if p.stdout.strip():
            try:
                parsed = json.loads(p.stdout)
            except Exception:
                parsed = None
        return {
            "exit": p.returncode,
            "ms": ms,
            "json": parsed,
            "stderr": p.stderr.strip()[:300],
            "timeout": False,
        }
    except subprocess.TimeoutExpired:
        return {
            "exit": -1,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "json": None,
            "stderr": f"TIMEOUT after {timeout_s}s",
            "timeout": True,
        }


def evaluate_file(cli: Path, task: dict[str, Any]) -> dict[str, Any]:
    path = task["path"]
    mode = task["mode"]
    # Large SVS slides get a longer timeout (180s)
    timeout_s = 180 if path.endswith(".svs") else 60

    sn = run_cli(cli, ["sniff", path, "--json"], timeout_s=30)
    fmt = sn["json"].get("format") if isinstance(sn["json"], dict) else None
    tier = sn["json"].get("tier") if isinstance(sn["json"], dict) else None

    q = run_cli(cli, ["quantify", path, "--mode", mode, "--json"], timeout_s=timeout_s)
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
        "quant_err": q["stderr"] if q["exit"] != 0 else "",
        "quant_has_nan": False,
        "audit_ok": au["exit"] in (0, 4) and isinstance(au["json"], dict),
        "audit_exit": au["exit"],
        "audit_ms": au["ms"],
        "audit_err": au["stderr"] if au["exit"] not in (0, 4) else "",
        "panic_or_crash": (sn["exit"] < 0 or q["exit"] < 0 or au["exit"] < 0 or "panic" in (sn["stderr"] + q["stderr"] + au["stderr"]).lower()),
    }

    if rec["quant_ok"]:
        qj = q["json"]
        rec["quant_has_nan"] = has_nan_or_inf(qj)
        s = qj.get("summary", {})
        rec["width"] = s.get("size_x")
        rec["height"] = s.get("size_y")
        rec["size_c"] = s.get("size_c")
        rec["size_z"] = s.get("size_z")
        rec["size_t"] = s.get("size_t")
        rec["dtype"] = s.get("buffer_dtype")
        rec["sat_px"] = qj.get("plane0_saturation", {}).get("saturated_pixel_count")
        mt = qj.get("metrics", {})
        if mode == "segment":
            rec["pred_nuclei"] = mt.get("nuclei_count")
        elif mode == "histology":
            rec["pred_nuclei"] = mt.get("nuclei_count")
            rec["histology_rmse"] = mt.get("reconstruction_rmse")
            rec["histology_pos_pct"] = mt.get("positive_area_pct", mt.get("pct_positive_area"))
            rec["histology_pixel_h"] = mt.get("pixel_h_score")
            rec["histology_nuclear_h"] = mt.get("nuclear_h_score")
            rec["histology_allred"] = mt.get("allred_score")
            rec["histology_tissue_pct"] = mt.get("tissue_area_pct", mt.get("tissue_fraction"))
        elif mode == "coloc":
            rec["pearson_r"] = mt.get("pearson_r")
            rec["costes_p"] = mt.get("costes_p_value")
        elif mode == "blot":
            rec["lane_count"] = mt.get("lane_count", len(mt.get("lanes", [])))
            rec["light_background"] = mt.get("light_background")
        elif mode == "colony":
            wells = mt.get("wells", [])
            rec["colony_count"] = sum(w.get("colony_count", 0) for w in wells) if wells else None
        elif mode == "spheroid":
            rec["spheroid_area_px"] = mt.get("area_px")
            rec["spheroid_circularity"] = mt.get("circularity")

    if rec["audit_ok"]:
        rep = au["json"].get("report", {})
        rec["audit_passed"] = rep.get("passed")
        rec["audit_errors"] = [
            f.get("rule_id")
            for f in rep.get("findings", [])
            if str(f.get("severity", "")).lower() == "error"
        ]

    return rec


def percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = (p / 100.0) * (len(s) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(s[lo], 2)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 2)


def compute_gt_accuracy(records: list[dict[str, Any]], label: str) -> dict[str, Any]:
    pairs: list[tuple[int, int, str]] = []
    for r in records:
        gt = r.get("gt_nuclei")
        pred = r.get("pred_nuclei")
        if r.get("quant_ok") and isinstance(gt, int) and gt > 0 and isinstance(pred, int):
            pairs.append((gt, pred, r["rel"]))
    if len(pairs) < 2:
        return {"label": label, "n": len(pairs)}

    gts = [p[0] for p in pairs]
    preds = [p[1] for p in pairs]
    n = len(pairs)
    mean_g = sum(gts) / n
    mean_p = sum(preds) / n
    cov = sum((g - mean_g) * (p - mean_p) for g, p in zip(gts, preds))
    var_g = sum((g - mean_g) ** 2 for g in gts)
    var_p = sum((p - mean_p) ** 2 for p in preds)
    pearson_r = cov / math.sqrt(var_g * var_p) if var_g > 0 and var_p > 0 else 0.0
    mae = sum(abs(p - g) for g, p in zip(gts, preds)) / n
    signed_bias = sum(p - g for g, p in zip(gts, preds)) / n
    rel_errs = [abs(p - g) / g for g, p in zip(gts, preds)]
    med_rel_err = statistics.median(rel_errs)
    within_15 = sum(1 for e in rel_errs if e <= 0.15) / n * 100.0
    within_25 = sum(1 for e in rel_errs if e <= 0.25) / n * 100.0
    within_50 = sum(1 for e in rel_errs if e <= 0.50) / n * 100.0

    # Worst 5 outliers by absolute error
    outliers = sorted(pairs, key=lambda t: abs(t[1] - t[0]), reverse=True)[:5]
    return {
        "label": label,
        "n": n,
        "gt_total_nuclei": sum(gts),
        "pred_total_nuclei": sum(preds),
        "pearson_r": round(pearson_r, 4),
        "r_squared": round(pearson_r ** 2, 4),
        "mae_nuclei": round(mae, 2),
        "signed_bias_nuclei": round(signed_bias, 2),
        "median_rel_error_pct": round(med_rel_err * 100.0, 2),
        "pct_within_15pct": round(within_15, 2),
        "pct_within_25pct": round(within_25, 2),
        "pct_within_50pct": round(within_50, 2),
        "top_outliers": [{"rel": rel, "gt": g, "pred": p} for g, p, rel in outliers],
    }


def run_web_stratified_batch(cache: Path, records: list[dict[str, Any]]) -> dict[str, Any]:
    """Drop a stratified 22-file sample across ALL collections into live `apps/web/dist` via Playwright."""
    web_dir = REPO_ROOT / "apps" / "web"
    if not (web_dir / "dist" / "index.html").exists():
        return {"skipped": True, "reason": "apps/web/dist not built"}

    # Select stratified representative sample across collections & formats
    by_col: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r["sniff_ok"]:
            by_col[r["collection"]].append(r)

    chosen: list[dict[str, Any]] = []
    # 5 BBBC038 (3 fluorescence + 2 histology)
    b38_fluo = [r for r in by_col["bbbc038_train"] if r["mode"] == "segment"][:3]
    b38_hist = [r for r in by_col["bbbc038_train"] if r["mode"] == "histology"][:2]
    chosen.extend(b38_fluo + b38_hist)
    # 3 BBBC039 16-bit Hoechst TIFFs
    chosen.extend(by_col["bbbc039"][:3])
    # 2 BBBC008 HT29 TIFFs
    chosen.extend(by_col["bbbc008"][:2])
    # 2 OME-TIFFs (companion 4D + multi-channel)
    ome_c0 = [r for r in by_col["ome_tiff_2016_06"] if "_C0_TP0" in r["rel"]][:1]
    ome_art = [r for r in by_col["ome_tiff_2016_06"] if "artificial" in r["rel"]][:1]
    chosen.extend(ome_c0 + ome_art)
    # All OpenSlide .svs (including JPEG & JP2K-33003!) — cap at <= 70 MB for browser memory
    chosen.extend([r for r in by_col["openslide_aperio"] if r["bytes"] <= 70 * 1024 * 1024][:2])
    # 6 diverse NIH ImageJ samples (blot, 5D mitosis, hela, fluorescent cells, colony, blobs)
    nih_wants = ["gel.gif", "mitosis.tif", "hela-cells.tif", "FluorescentCells.jpg", "Cell_Colony.jpg", "blobs.gif", "embryos.jpg"]
    for want in nih_wants:
        m = [r for r in by_col["nih_imagej"] if r["rel"].endswith(want)]
        if m:
            chosen.append(m[0])
    # 1 scikit-image H-DAB PNG
    chosen.extend([r for r in by_col["skimage_ihc"] if r["rel"].endswith(".png")][:1])

    manifest_path = cache / "web_batch_manifest.json"
    out_path = cache / "web_batch_results.json"
    runner_path = cache / "run_web_batch.mjs"

    manifest = [{"collection": r["collection"], "rel": r["rel"], "path": str(cache / r["rel"]), "cli_mode": r["mode"]} for r in chosen]
    manifest_path.write_text(json.dumps(manifest, indent=2))

    runner_path.write_text(
        f"""import fs from 'node:fs'
import {{ createRequire }} from 'node:module'
const require = createRequire({json.dumps(str(web_dir / 'package.json'))})
const {{ chromium }} = require('playwright')

const URL = 'http://127.0.0.1:5498'
const manifest = JSON.parse(fs.readFileSync({json.dumps(str(manifest_path))}, 'utf8'))
const browser = await chromium.launch({{ channel: 'chrome', args: ['--enable-unsafe-swiftshader'] }})
const page = await browser.newPage({{ viewport: {{ width: 1280, height: 720 }} }})
const results = []

for (const item of manifest) {{
  const pageErrors = []
  const onErr = (e) => pageErrors.push(String(e))
  page.on('pageerror', onErr)
  await page.goto(URL, {{ waitUntil: 'networkidle' }})
  await page.waitForTimeout(350)
  const t0 = performance.now()
  await page.locator('input[type=file]').first().setInputFiles(item.path)
  let loaded = false
  let toast = ''
  const maxPolls = item.rel.endsWith('.svs') ? 180 : 50
  for (let i = 0; i < maxPolls; i++) {{
    await page.waitForTimeout(250)
    if (await page.locator('.engine').isVisible().catch(() => false)) {{ loaded = true; break }}
    const t = (await page.locator('.toast, [role="status"], [role="alert"]').allInnerTexts().catch(() => [])).join(' | ').trim()
    if (t && !/opening/i.test(t) && i > 4) {{ toast = t; break }}
  }}
  const ms = Math.round(performance.now() - t0)
  let detectedMode = null, engine = null
  if (loaded) {{
    await page.waitForTimeout(600)
    engine = (await page.locator('.engine').innerText().catch(() => '')).trim()
    detectedMode = await page.evaluate(() => [...document.querySelectorAll('nav button')].find(b => b.className.includes('current'))?.textContent?.trim() || null)
  }}
  page.off('pageerror', onErr)
  results.push({{ ...item, loaded, ms, detectedMode, engine, toast, pageErrors }})
  console.log(`  WEB [${{loaded ? 'OK  ' : 'FAIL'}}] ${{item.rel}} (${{ms}}ms) mode=${{detectedMode || '-'}} eng=${{engine || '-'}} ${{toast ? 'toast=' + toast : ''}}`)
}}
await browser.close()
fs.writeFileSync({json.dumps(str(out_path))}, JSON.stringify(results, null, 2))
"""
    )

    print(f"[4/4] Running Playwright Web Studio stratified batch ({len(manifest)} diverse real files) ...")
    srv = subprocess.Popen(
        ["npx", "vite", "preview", "--host", "127.0.0.1", "--port", "5498", "--strictPort"],
        cwd=str(web_dir),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        # Wait for preview server
        for _ in range(40):
            if subprocess.run(["curl", "-fsS", "http://127.0.0.1:5498"], capture_output=True).returncode == 0:
                break
            time.sleep(0.25)
        proc = subprocess.run(["node", str(runner_path)], capture_output=False, text=True, timeout=600)
        if proc.returncode != 0 or not out_path.exists():
            return {"error": f"Playwright batch exited {proc.returncode}", "tested": len(manifest)}
        rows = json.loads(out_path.read_text())
        passed = sum(1 for r in rows if r["loaded"] and not r["pageErrors"])
        return {
            "tested": len(rows),
            "passed": passed,
            "failed": len(rows) - passed,
            "pass_rate_pct": round(passed / max(1, len(rows)) * 100.0, 2),
            "median_load_ms": percentile([r["ms"] for r in rows if r["loaded"]], 50),
            "p95_load_ms": percentile([r["ms"] for r in rows if r["loaded"]], 95),
            "files": rows,
        }
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except Exception:
            srv.kill()


def main() -> int:
    ap = argparse.ArgumentParser(description="Pixelogy 1,000+ Public Bio-Imaging Dataset Verification Suite")
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--cli", type=Path, default=DEFAULT_CLI)
    ap.add_argument("--verdict", type=Path, default=DEFAULT_VERDICT)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--max-svs-mb", type=int, default=80)
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--skip-web", action="store_true")
    args = ap.parse_args()

    if not args.cli.exists():
        print(f"ERROR: pixelogy-hpc binary not found at {args.cli}", file=sys.stderr)
        return 1

    if not args.skip_download:
        download_all(args.cache_dir, max_svs_mb=args.max_svs_mb)

    tasks = discover_tasks(args.cache_dir)
    print(f"[2/4] Discovered {len(tasks)} unique real public bio-imaging files across {len({t['collection'] for t in tasks})} collections.")
    if not tasks:
        print("ERROR: zero files discovered!", file=sys.stderr)
        return 1

    print(f"[3/4] Running parallel pixelogy-hpc (sniff + quantify + audit) with {args.workers} workers ...")
    t_start = time.perf_counter()
    records: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(evaluate_file, args.cli, t) for t in tasks]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            records.append(rec)
            done += 1
            if done % 100 == 0 or done == len(tasks):
                elapsed = time.perf_counter() - t_start
                q_ok = sum(1 for r in records if r["quant_ok"])
                print(f"  progress: {done}/{len(tasks)} ({q_ok} quant OK, {elapsed:.1f}s)")
    total_wall_s = round(time.perf_counter() - t_start, 2)
    records.sort(key=lambda r: (r["collection"], r["rel"]))

    # Save full per-file JSONL in cache dir
    jsonl_path = args.cache_dir / "per_file_results.jsonl"
    with jsonl_path.open("w") as jf:
        for r in records:
            jf.write(json.dumps(r) + "\n")

    # Aggregate statistics
    n_total = len(records)
    n_sniff_ok = sum(1 for r in records if r["sniff_ok"])
    n_quant_ok = sum(1 for r in records if r["quant_ok"])
    n_audit_ok = sum(1 for r in records if r["audit_ok"])
    n_panics = sum(1 for r in records if r["panic_or_crash"])
    n_nans = sum(1 for r in records if r["quant_has_nan"])
    total_mb = round(sum(r["bytes"] for r in records) / (1024 * 1024), 2)

    by_collection: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_collection[r["collection"]].append(r)

    collection_summary: dict[str, Any] = {}
    for cname, recs in sorted(by_collection.items()):
        c_n = len(recs)
        c_sn = sum(1 for r in recs if r["sniff_ok"])
        c_q = sum(1 for r in recs if r["quant_ok"])
        c_au = sum(1 for r in recs if r["audit_ok"])
        c_pan = sum(1 for r in recs if r["panic_or_crash"])
        c_nan = sum(1 for r in recs if r["quant_has_nan"])
        fmts = dict(Counter(r["format"] or "unknown" for r in recs))
        modes = dict(Counter(r["mode"] for r in recs))
        q_ms = [r["quant_ms"] for r in recs if r["quant_ok"]]
        collection_summary[cname] = {
            **COLLECTIONS_META.get(cname, {"name": cname, "license": "Unknown"}),
            "files": c_n,
            "total_mb": round(sum(r["bytes"] for r in recs) / (1024 * 1024), 2),
            "sniff_ok": c_sn,
            "quant_ok": c_q,
            "audit_ok": c_au,
            "quant_pass_rate_pct": round(c_q / max(1, c_n) * 100.0, 2),
            "panics_or_crashes": c_pan,
            "nan_or_inf_outputs": c_nan,
            "formats": fmts,
            "modes": modes,
            "quant_ms_p50": percentile(q_ms, 50),
            "quant_ms_p95": percentile(q_ms, 95),
            "quant_ms_p99": percentile(q_ms, 99),
        }

    # Histology OD RMSE summary across all histology-routed images
    hist_rmses = [r["histology_rmse"] for r in records if r.get("histology_rmse") is not None]
    hist_summary = {
        "n_images": len(hist_rmses),
        "rmse_p50": percentile(hist_rmses, 50),
        "rmse_p95": percentile(hist_rmses, 95),
        "rmse_max": round(max(hist_rmses), 4) if hist_rmses else None,
    }

    # Ground-truth nuclear count evaluations
    gt_evals = {
        "bbbc039_200_hoechst_16bit": compute_gt_accuracy(by_collection.get("bbbc039", []), "BBBC039 (200 16-bit Hoechst TIFFs)"),
        "bbbc038_train_fluorescence": compute_gt_accuracy(
            [r for r in by_collection.get("bbbc038_train", []) if r["mode"] == "segment"],
            "BBBC038 Train — Fluorescence Subset",
        ),
        "bbbc038_train_histology": compute_gt_accuracy(
            [r for r in by_collection.get("bbbc038_train", []) if r["mode"] == "histology"],
            "BBBC038 Train — Brightfield Histology Subset",
        ),
        "bbbc038_train_all": compute_gt_accuracy(by_collection.get("bbbc038_train", []), "BBBC038 Train — Combined (670)"),
    }

    # Collect ALL failures cleanly (honest reporting!)
    failures = [
        {
            "collection": r["collection"],
            "rel": r["rel"],
            "mode": r["mode"],
            "format": r["format"],
            "sniff_ok": r["sniff_ok"],
            "quant_exit": r["quant_exit"],
            "quant_err": r["quant_err"],
            "audit_exit": r["audit_exit"],
            "audit_err": r["audit_err"],
        }
        for r in records
        if not (r["sniff_ok"] and r["quant_ok"] and r["audit_ok"]) or r["panic_or_crash"] or r["quant_has_nan"]
    ]

    web_batch = {"skipped": True} if args.skip_web else run_web_stratified_batch(args.cache_dir, records)

    cli_ver = subprocess.run([str(args.cli), "--version"], capture_output=True, text=True).stdout.strip()
    verdict = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cli_binary": args.cli.name,
        "cli_version": cli_ver,
        "workers": args.workers,
        "total_wall_seconds": total_wall_s,
        "throughput_files_per_sec": round(n_total / max(0.001, total_wall_s), 2),
        "license_policy": "Strictly Public Domain / CC0 1.0 / CC-BY-4.0 / BSD-3-Clause only (ZERO CC-BY-NC or restricted datasets)",
        "totals": {
            "unique_files": n_total,
            "total_mb": total_mb,
            "sniff_ok": n_sniff_ok,
            "sniff_pass_rate_pct": round(n_sniff_ok / max(1, n_total) * 100.0, 2),
            "quant_ok": n_quant_ok,
            "quant_pass_rate_pct": round(n_quant_ok / max(1, n_total) * 100.0, 2),
            "audit_ok": n_audit_ok,
            "audit_pass_rate_pct": round(n_audit_ok / max(1, n_total) * 100.0, 2),
            "panics_or_crashes": n_panics,
            "nan_or_inf_outputs": n_nans,
            "format_breakdown": dict(Counter(r["format"] or "unknown" for r in records)),
            "mode_breakdown": dict(Counter(r["mode"] for r in records)),
        },
        "latency_ms": {
            "sniff": {
                "p50": percentile([r["sniff_ms"] for r in records], 50),
                "p95": percentile([r["sniff_ms"] for r in records], 95),
                "p99": percentile([r["sniff_ms"] for r in records], 99),
            },
            "quantify": {
                "p50": percentile([r["quant_ms"] for r in records if r["quant_ok"]], 50),
                "p95": percentile([r["quant_ms"] for r in records if r["quant_ok"]], 95),
                "p99": percentile([r["quant_ms"] for r in records if r["quant_ok"]], 99),
            },
            "audit": {
                "p50": percentile([r["audit_ms"] for r in records if r["audit_ok"]], 50),
                "p95": percentile([r["audit_ms"] for r in records if r["audit_ok"]], 95),
                "p99": percentile([r["audit_ms"] for r in records if r["audit_ok"]], 99),
            },
        },
        "collections": collection_summary,
        "ground_truth_accuracy": gt_evals,
        "histology_od_summary": hist_summary,
        "web_studio_stratified_batch": web_batch,
        "failures_count": len(failures),
        "failures": failures[:100],
        "per_file_jsonl": str(jsonl_path),
    }

    args.verdict.parent.mkdir(parents=True, exist_ok=True)
    args.verdict.write_text(json.dumps(verdict, indent=2) + "\n")

    print("\n================ PIXELOGY PUBLIC BENCHMARK VERDICT ================")
    print(f"Total unique real files : {n_total} ({total_mb} MB) in {total_wall_s}s ({verdict['throughput_files_per_sec']} files/s)")
    print(f"Sniff PASS              : {n_sniff_ok}/{n_total} ({verdict['totals']['sniff_pass_rate_pct']}%)")
    print(f"Quantify PASS           : {n_quant_ok}/{n_total} ({verdict['totals']['quant_pass_rate_pct']}%)")
    print(f"Audit PASS (0 or 4)     : {n_audit_ok}/{n_total} ({verdict['totals']['audit_pass_rate_pct']}%)")
    print(f"Panics / Crashes / NaNs : {n_panics} crashes, {n_nans} NaN/Inf")
    print(f"Latency p50 / p95 (ms)  : sniff {verdict['latency_ms']['sniff']['p50']}/{verdict['latency_ms']['sniff']['p95']} | quant {verdict['latency_ms']['quantify']['p50']}/{verdict['latency_ms']['quantify']['p95']} | audit {verdict['latency_ms']['audit']['p50']}/{verdict['latency_ms']['audit']['p95']}")
    for k, v in gt_evals.items():
        if v.get("n", 0) >= 2:
            print(f"GT [{k}]: n={v['n']} r={v['pearson_r']} R2={v['r_squared']} MAE={v['mae_nuclei']} medRelErr={v['median_rel_error_pct']}% <=15%:{v['pct_within_15pct']}% <=25%:{v['pct_within_25pct']}%")
    if isinstance(web_batch, dict) and not web_batch.get("skipped"):
        print(f"Web Studio Batch        : {web_batch.get('passed')}/{web_batch.get('tested')} PASS ({web_batch.get('pass_rate_pct')}%)")
    print(f"Failures ({len(failures)} total) — saved verdict to {args.verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
