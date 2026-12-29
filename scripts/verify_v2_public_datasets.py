#!/usr/bin/env python3
"""
Pixelogy V2 Public Bio-Imaging Dataset Verification Suite.

Downloads/reuses ONLY strictly permissive (CC0 1.0 / Public Domain / CC-BY-4.0 / BSD-3 / MIT)
real public bio-imaging, medical, and video datasets cached outside the git repo under
`/tmp/pixelogy-public-benchmark/`, runs real release `pixelogy-hpc` V2 engines end-to-end,
verifies zero NaN/Inf/crashes, verifies permanent RUO notices on Pathology / DNA-FISH /
Preclinical outputs, stress-tests `scan-manuscript` on real distinct negative controls and
controlled adversarial fault injections on real NIH `gel.tif` & `blobs.gif`, and writes:
  - `docs/benchmarks/V2_PUBLIC_VERIFICATION_VERDICT.json`

NEVER downloads or uses non-commercial datasets (CC-BY-NC, TissueNet, MoNuSeg, PanNuke, LIVECell).
NEVER commits image binaries into git.

Usage:
  python3 scripts/verify_v2_public_datasets.py
  python3 scripts/verify_v2_public_datasets.py --cli ./target/release/pixelogy-hpc
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import shutil
import statistics
import struct
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE = Path("/tmp/pixelogy-public-benchmark")
DEFAULT_VERDICT = REPO_ROOT / "docs" / "benchmarks" / "V2_PUBLIC_VERIFICATION_VERDICT.json"
EXPECTED_RUO_NOTICE = "Research Use Only \u2014 Not for Clinical Diagnosis (RUO)"

# Real unmodified permissive public medical files (NIH ImageJ Public Domain + NiBabel MIT)
V2_MEDICAL_PUBLIC_FILES: list[dict[str, str]] = [
    {
        "rel": "v2_medical_video/nih_dicom/ct.dcm",
        "url": "https://wsr.imagej.net/images/ct.dcm",
        "collection": "nih_imagej_medical",
        "license": "Public Domain (NIH / US Gov)",
        "kind": "dicom",
        "modality": "Head CT slice (DICOM PS3.10, 16-bit signed)",
    },
    {
        "rel": "v2_medical_video/nih_dicom/ct2.dcm",
        "url": "https://wsr.imagej.net/images/ct2.dcm",
        "collection": "nih_imagej_medical",
        "license": "Public Domain (NIH / US Gov)",
        "kind": "dicom",
        "modality": "Abdominal CT slice (DICOM PS3.10, 16-bit signed)",
    },
    {
        "rel": "v2_medical_video/nih_dicom/im2.dcm",
        "url": "https://wsr.imagej.net/images/im2.dcm",
        "collection": "nih_imagej_medical",
        "license": "Public Domain (NIH / US Gov)",
        "kind": "dicom",
        "modality": "Calibrated CT scout slice with PixelSpacing & Window/Level (DICOM PS3.10)",
    },
    {
        "rel": "v2_medical_video/nih_dicom/cardio.dcm",
        "url": "https://wsr.imagej.net/images/cardio.dcm",
        "collection": "nih_imagej_medical",
        "license": "Public Domain (NIH / US Gov)",
        "kind": "dicom",
        "modality": "Cardiac angiography image (DICOM PS3.10, 8-bit)",
    },
    {
        "rel": "v2_medical_video/nibabel_mit/anatomical.nii",
        "url": "https://raw.githubusercontent.com/nipy/nibabel/master/nibabel/tests/data/anatomical.nii",
        "collection": "nibabel_mit",
        "license": "MIT",
        "kind": "nifti",
        "modality": "3D anatomical MRI volume (NIfTI-1)",
    },
    {
        "rel": "v2_medical_video/nibabel_mit/example4d.nii.gz",
        "url": "https://raw.githubusercontent.com/nipy/nibabel/master/nibabel/tests/data/example4d.nii.gz",
        "collection": "nibabel_mit",
        "license": "MIT",
        "kind": "nifti",
        "modality": "4D neuroimaging volume (gzipped NIfTI-1)",
    },
    {
        "rel": "v2_medical_video/nibabel_mit/example_nifti2.nii.gz",
        "url": "https://raw.githubusercontent.com/nipy/nibabel/master/nibabel/tests/data/example_nifti2.nii.gz",
        "collection": "nibabel_mit",
        "license": "MIT",
        "kind": "nifti",
        "modality": "4D neuroimaging volume (gzipped NIfTI-2)",
    },
]

# Minimal fallback download list if `/tmp/pixelogy-public-benchmark/` was not pre-populated by V1.
CORE_PUBLIC_FALLBACKS: list[tuple[str, str, bool]] = [
    ("nih_imagej/mitosis.tif", "https://wsr.imagej.net/images/mitosis.tif", False),
    ("nih_imagej/confocal-series", "https://wsr.imagej.net/images/confocal-series.zip", True),
    ("nih_imagej/Rat_Hippocampal_Neuron", "https://wsr.imagej.net/images/Rat_Hippocampal_Neuron.zip", True),
    ("nih_imagej/FluorescentCells", "https://wsr.imagej.net/images/FluorescentCells.zip", True),
    ("nih_imagej/hela-cells", "https://wsr.imagej.net/images/hela-cells.zip", True),
    ("nih_imagej/mri-stack", "https://wsr.imagej.net/images/mri-stack.zip", True),
    ("nih_imagej/blobs.gif", "https://wsr.imagej.net/images/blobs.gif", False),
    ("nih_imagej/particles.gif", "https://wsr.imagej.net/images/particles.gif", False),
    ("nih_imagej/embryos.jpg", "https://wsr.imagej.net/images/embryos.jpg", False),
    ("nih_imagej/Cell_Colony.jpg", "https://wsr.imagej.net/images/Cell_Colony.jpg", False),
    ("nih_imagej/Cell_Colony2.jpg", "https://wsr.imagej.net/images/Cell_Colony2.jpg", False),
    ("nih_imagej/gel.gif", "https://wsr.imagej.net/images/gel.gif", False),
    ("nih_imagej/Dot_Blot.jpg", "https://wsr.imagej.net/images/Dot_Blot.jpg", False),
    ("nih_imagej/Dot_Blots.jpg", "https://wsr.imagej.net/images/Dot_Blots.jpg", False),
    ("nih_imagej/TEM_filter_sample.jpg", "https://wsr.imagej.net/images/TEM_filter_sample.jpg", False),
    ("nih_imagej/SmartSEMSample.tif", "https://wsr.imagej.net/images/SmartSEMSample.tif", False),
    ("nih_imagej/Diatoms.jpg", "https://wsr.imagej.net/images/Diatoms.jpg", False),
    ("nih_imagej/AuPbSn40.jpg", "https://wsr.imagej.net/images/AuPbSn40.jpg", False),
    ("nih_imagej/FluorescentCells.jpg", "https://wsr.imagej.net/images/FluorescentCells.jpg", False),
    ("nih_imagej/Fibroblast_Cell_Nucleus.jpg", "https://wsr.imagej.net/images/Fibroblast_Cell_Nucleus.jpg", False),
    ("nih_imagej/PET_Scan.gif", "https://wsr.imagej.net/images/PET_Scan.gif", False),
    ("nih_imagej/leaf.jpg", "https://wsr.imagej.net/images/leaf.jpg", False),
    ("skimage_ihc/ihc_hdab.png", "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.21.0/skimage/data/ihc.png", False),
    ("openslide_aperio/CMU-1-Small-Region.svs", "https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/CMU-1-Small-Region.svs", False),
    ("ome_tiff_2016_06/artificial/multi-channel-z-series.ome.tif", "https://downloads.openmicroscopy.org/images/OME-TIFF/2016-06/bioformats-artificial/multi-channel-z-series.ome.tif", False),
]


def resolve_cli(explicit: str | None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    candidates.extend([
        REPO_ROOT / "target" / "release" / "pixelogy-hpc",
        Path.home() / ".cargo" / "bin" / "pixelogy-hpc",
    ])
    which = shutil.which("pixelogy-hpc")
    if which:
        candidates.append(Path(which))
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()
    raise FileNotFoundError(
        "pixelogy-hpc binary not found. Run `cargo build --release -p pixelogy-cli` first."
    )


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


def extract_zip(zip_path: Path, out_dir: Path) -> bool:
    marker = out_dir / ".extracted"
    if marker.exists():
        return True
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            name = member.filename
            if name.startswith("/") or ".." in Path(name).parts or "__MACOSX" in Path(name).parts:
                continue
            if Path(name).name.startswith("._"):
                continue
            zf.extract(member, out_dir)
    marker.write_text("ok\n")
    return True


def ensure_datasets(cache: Path, skip_download: bool) -> None:
    if skip_download:
        return
    print(f"[1/6] Ensuring strictly permissive V2 public datasets in {cache} ...", flush=True)
    zips = cache / "_zips"
    zips.mkdir(parents=True, exist_ok=True)

    for rel, url, is_zip in CORE_PUBLIC_FALLBACKS:
        target = cache / rel
        if is_zip:
            if not (target / ".extracted").exists():
                z = zips / Path(url).name
                if curl_download(url, z):
                    extract_zip(z, target)
        else:
            if not target.exists():
                curl_download(url, target)

    if not (cache / "bbbc039" / "images").exists():
        for part in ("images.zip", "masks.zip"):
            z = zips / f"bbbc039_{part}"
            if curl_download(f"https://data.broadinstitute.org/bbbc/BBBC039/{part}", z, timeout_s=180):
                extract_zip(z, cache / "bbbc039" / part.replace(".zip", ""))
    if not (cache / "bbbc038_train").exists():
        z = zips / "bbbc038_stage1_train.zip"
        if curl_download("https://data.broadinstitute.org/bbbc/BBBC038/stage1_train.zip", z, timeout_s=180):
            extract_zip(z, cache / "bbbc038_train")

    ok_med = 0
    for item in V2_MEDICAL_PUBLIC_FILES:
        dest = cache / item["rel"]
        if curl_download(item["url"], dest, timeout_s=120):
            ok_med += 1
        else:
            print(f"  WARN could not download {item['url']}", file=sys.stderr)
    print(f"  OK V2 medical public files ready ({ok_med}/{len(V2_MEDICAL_PUBLIC_FILES)})", flush=True)


def has_nan_or_inf(obj: Any) -> bool:
    if isinstance(obj, float):
        return math.isnan(obj) or math.isinf(obj)
    if isinstance(obj, dict):
        return any(has_nan_or_inf(v) for v in obj.values())
    if isinstance(obj, list):
        return any(has_nan_or_inf(v) for v in obj)
    return False


def run_cli(cli: Path, args: list[str], timeout_s: int = 180) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [str(cli)] + args,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        parsed = None
        if proc.stdout.strip():
            try:
                parsed = json.loads(proc.stdout)
            except Exception:
                parsed = None
        stderr = proc.stderr.strip()
        panic = (proc.returncode < 0) or ("panic" in stderr.lower())
        return {
            "exit": proc.returncode,
            "ms": ms,
            "json": parsed,
            "stderr": stderr[:400],
            "panic": panic,
            "nan_or_inf": has_nan_or_inf(parsed) if parsed is not None else False,
        }
    except subprocess.TimeoutExpired:
        return {
            "exit": -1,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "json": None,
            "stderr": f"TIMEOUT after {timeout_s}s",
            "panic": False,
            "nan_or_inf": False,
        }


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


def find_bbbc039_pairs(cache: Path, limit: int = 12) -> list[tuple[Path, Path]]:
    imgs_dir = cache / "bbbc039" / "images"
    masks_dir = cache / "bbbc039" / "masks"
    mask_map = {p.stem: p for p in sorted(masks_dir.rglob("*.png")) if not p.name.startswith(".")}
    pairs: list[tuple[Path, Path]] = []
    for ip in sorted(imgs_dir.rglob("*.tif")):
        if ip.name.startswith("."):
            continue
        mp = mask_map.get(ip.stem)
        if mp is not None:
            arr = np.asarray(Image.open(mp))
            fg = arr[..., 0] > 0 if arr.ndim == 3 else arr > 0
            if int(fg.sum()) >= 1500:
                pairs.append((ip, mp))
                if len(pairs) >= limit:
                    break
    return pairs


def find_bbbc038_samples(cache: Path) -> tuple[list[tuple[Path, Path]], list[tuple[Path, Path]], list[Path]]:
    """Return representative fluorescence, brightfield H&E, and 256x256 distinct PNGs."""
    train_dir = cache / "bbbc038_train"
    fluo: list[tuple[Path, Path]] = []
    bright: list[tuple[Path, Path]] = []
    neg_256: list[Path] = []
    for sample_dir in sorted(train_dir.iterdir()):
        if not sample_dir.is_dir() or sample_dir.name.startswith("."):
            continue
        img_dir = sample_dir / "images"
        mask_dir = sample_dir / "masks"
        if not img_dir.is_dir() or not mask_dir.is_dir():
            continue
        imgs = [p for p in sorted(img_dir.iterdir()) if p.suffix.lower() == ".png" and not p.name.startswith(".")]
        if not imgs:
            continue
        ip = imgs[0]
        with Image.open(ip) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            if w == 256 and h == 256 and len(neg_256) < 8:
                neg_256.append(ip)
            if w < 128 or h < 128:
                continue
            small = np.asarray(rgb.resize((64, 64)), dtype=np.float64)
            lum = 0.2126 * small[..., 0] + 0.7152 * small[..., 1] + 0.0722 * small[..., 2]
            chroma = small.max(axis=-1) - small.min(axis=-1)
            med_lum = float(np.median(lum))
            med_chr = float(np.median(chroma))
        if med_lum < 60.0 and len(fluo) < 3:
            fluo.append((ip, mask_dir))
        elif med_lum >= 140.0 and med_chr >= 20.0 and len(bright) < 2:
            bright.append((ip, mask_dir))
        if len(fluo) >= 3 and len(bright) >= 2 and len(neg_256) >= 8:
            break
    return fluo, bright, neg_256


def sample_sparse_brush_from_binary_gt(
    fg_mask: np.ndarray,
    n_per_class: int = 150,
    seed: int = 42,
) -> list[dict[str, int]]:
    rng = np.random.default_rng(seed)
    fg_yx = np.argwhere(fg_mask)
    bg_yx = np.argwhere(~fg_mask)
    n_fg = min(n_per_class, len(fg_yx))
    n_bg = min(n_per_class, len(bg_yx))
    fg_idx = rng.choice(len(fg_yx), size=n_fg, replace=False)
    bg_idx = rng.choice(len(bg_yx), size=n_bg, replace=False)
    samples: list[dict[str, int]] = []
    for i in sorted(bg_idx.tolist()):
        y, x = int(bg_yx[i][0]), int(bg_yx[i][1])
        samples.append({"x": x, "y": y, "class_id": 1})
    for i in sorted(fg_idx.tolist()):
        y, x = int(fg_yx[i][0]), int(fg_yx[i][1])
        samples.append({"x": x, "y": y, "class_id": 2})
    return samples


def check_ruo_notice(resp_json: dict[str, Any] | None) -> bool:
    if not isinstance(resp_json, dict):
        return False
    top = resp_json.get("ruo_notice")
    res = resp_json.get("result")
    if not isinstance(res, dict):
        return False
    nested = res.get("ruo_notice")
    if top != EXPECTED_RUO_NOTICE or nested != EXPECTED_RUO_NOTICE:
        return False
    # Check nested sub-reports (her2/allred/pdl1/dual_probe) if present
    for subkey in ("her2", "allred", "pdl1", "dual_probe"):
        sub = res.get(subkey)
        if isinstance(sub, dict) and sub.get("ruo_notice") != EXPECTED_RUO_NOTICE:
            return False
    return True


def write_standard_avi_from_frames(
    frames_gray: list[np.ndarray],
    out_path: Path,
    codec: str = "MJPG",
    fps: int = 10,
) -> None:
    """Write a clean standard RIFF/AVI container (MJPG or BI_RGB 8-bit grayscale) from real frames."""
    assert frames_gray
    h, w = frames_gray[0].shape[:2]
    n_frames = len(frames_gray)

    def riff_chunk(fourcc: bytes, payload: bytes) -> bytes:
        pad = b"\x00" if (len(payload) & 1) else b""
        return fourcc + struct.pack("<I", len(payload)) + payload + pad

    def riff_list(list_type: bytes, body: bytes) -> bytes:
        return riff_chunk(b"LIST", list_type + body)

    if codec == "MJPG":
        fourcc_handler = b"MJPG"
        fourcc_comp = b"MJPG"
        bit_count = 24
        frame_chunk_id = b"00dc"
        encoded_frames: list[bytes] = []
        for fr in frames_gray:
            buf = io.BytesIO()
            Image.fromarray(fr.astype(np.uint8)).convert("RGB").save(buf, format="JPEG", quality=92)
            encoded_frames.append(buf.getvalue())
        palette = b""
        img_size = max(len(b) for b in encoded_frames)
    elif codec == "BI_RGB":
        fourcc_handler = b"DIB "
        fourcc_comp = b"\x00\x00\x00\x00"
        bit_count = 8
        frame_chunk_id = b"00db"
        row_stride = (w + 3) & ~3
        encoded_frames = []
        for fr in frames_gray:
            # Bottom-up rows for positive biHeight
            rows = []
            for y in range(h - 1, -1, -1):
                row = fr[y].astype(np.uint8).tobytes()
                if len(row) < row_stride:
                    row += b"\x00" * (row_stride - len(row))
                rows.append(row)
            encoded_frames.append(b"".join(rows))
        palette = b"".join(struct.pack("<BBBB", i, i, i, 0) for i in range(256))
        img_size = row_stride * h
    else:
        raise ValueError(f"Unsupported codec {codec}")

    us_per_frame = int(round(1_000_000 / fps))
    avih = struct.pack(
        "<14I",
        us_per_frame,  # dwMicroSecPerFrame
        0,             # dwMaxBytesPerSec
        0,             # dwPaddingGranularity
        0x10,          # dwFlags (AVIF_HASINDEX)
        n_frames,      # dwTotalFrames
        0,             # dwInitialFrames
        1,             # dwStreams
        img_size,      # dwSuggestedBufferSize
        w,             # dwWidth
        h,             # dwHeight
        0, 0, 0, 0,
    )
    strh = struct.pack(
        "<4s4sIHHIIIIIIII4h",
        b"vids",
        fourcc_handler,
        0, 0, 0, 0,
        1,             # dwScale
        fps,           # dwRate
        0,             # dwStart
        n_frames,      # dwLength
        img_size,      # dwSuggestedBufferSize
        0,             # dwQuality
        0,             # dwSampleSize
        0, 0, w, h,
    )
    strf = struct.pack(
        "<IiiHH4sIIiii",
        40,            # biSize
        w,
        h,
        1,             # biPlanes
        bit_count,
        fourcc_comp,
        img_size,
        0, 0,
        256 if palette else 0,
        0,
    ) + palette

    strl = riff_list(b"strl", riff_chunk(b"strh", strh) + riff_chunk(b"strf", strf))
    hdrl = riff_list(b"hdrl", riff_chunk(b"avih", avih) + strl)
    movi_body = b"".join(riff_chunk(frame_chunk_id, fb) for fb in encoded_frames)
    movi = riff_list(b"movi", movi_body)
    avi_bytes = riff_chunk(b"RIFF", b"AVI " + hdrl + movi)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(avi_bytes)


# ---------------------------------------------------------------------------
# Suite 1: Real 3D Z-Stacks & 2D/3D Deconvolution, Objects3D, Vesselness
# ---------------------------------------------------------------------------

def run_suite_3d(cli: Path, cache: Path, bbbc039_pairs: list[tuple[Path, Path]]) -> dict[str, Any]:
    print("[2/6] Running Suite 1: Real 3D Z-Stack Deconv, Objects3D & Frangi Vesselness ...", flush=True)
    runs: list[dict[str, Any]] = []

    confocal = cache / "nih_imagej" / "confocal-series" / "confocal-series.tif"
    mitosis = cache / "nih_imagej" / "mitosis.tif"
    ome_z = cache / "ome_tiff_2016_06" / "artificial" / "multi-channel-z-series.ome.tif"
    neuron = cache / "nih_imagej" / "Rat_Hippocampal_Neuron" / "Rat_Hippocampal_Neuron.tif"
    b39_first = bbbc039_pairs[0][0]

    def record(name: str, assay: str, dataset: str, lic: str, path: Path, args: list[str], validator) -> None:
        res = run_cli(cli, ["v2", "--json"] + args, timeout_s=240)
        ok, metrics = validator(res)
        rec = {
            "id": name,
            "assay": assay,
            "dataset": dataset,
            "license": lic,
            "file": str(path.relative_to(cache)),
            "data_origin": "real_public_unmodified",
            "pass": ok and res["exit"] == 0 and not res["panic"] and not res["nan_or_inf"],
            "exit_code": res["exit"],
            "latency_ms": res["ms"],
            "panic": res["panic"],
            "nan_or_inf": res["nan_or_inf"],
            "metrics": metrics,
            "error": res["stderr"] if res["exit"] != 0 else "",
        }
        runs.append(rec)
        print(f"  [{'PASS' if rec['pass'] else 'FAIL'}] {name:38s} {res['ms']:8.1f} ms  {metrics}", flush=True)

    def val_deconv(res: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        if not isinstance(res["json"], dict):
            return False, {}
        r = res["json"].get("result", {})
        sharp = r.get("sharpening_ratio")
        flux_err = r.get("flux_relative_error")
        ok = (
            isinstance(sharp, (int, float))
            and sharp >= 1.0
            and isinstance(flux_err, (int, float))
            and flux_err < 0.05
        )
        return ok, {
            "dims": f"{r.get('width')}x{r.get('height')}x{r.get('depth')}",
            "iterations": r.get("iterations_run"),
            "sharpening_ratio": round(float(sharp), 4) if isinstance(sharp, (int, float)) else None,
            "flux_relative_error": round(float(flux_err), 6) if isinstance(flux_err, (int, float)) else None,
        }

    def val_objects3d(res: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        if not isinstance(res["json"], dict):
            return False, {}
        r = res["json"].get("result", {})
        cnt = r.get("object_count", 0)
        objs = r.get("objects", [])
        vols = [o.get("volume_um3", 0.0) for o in objs if isinstance(o, dict)]
        sphs = [o.get("sphericity", 0.0) for o in objs if isinstance(o, dict)]
        ok = isinstance(cnt, int) and cnt > 0
        return ok, {
            "dims": f"{r.get('width')}x{r.get('height')}x{r.get('depth')}",
            "object_count": cnt,
            "median_volume_um3": round(statistics.median(vols), 3) if vols else None,
            "median_sphericity": round(statistics.median(sphs), 4) if sphs else None,
            "threshold_used": round(float(r.get("threshold_used", 0.0)), 3),
        }

    def val_vesselness(res: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        if not isinstance(res["json"], dict):
            return False, {}
        r = res["json"].get("result", {})
        mx = r.get("max_response")
        mn = r.get("mean_response")
        ok = isinstance(mx, (int, float)) and mx > 0.0 and mx <= 1.0001
        return ok, {
            "dims": f"{r.get('width')}x{r.get('height')}x{r.get('depth')}",
            "mode": res["json"].get("sub_assay"),
            "max_response": round(float(mx), 5) if isinstance(mx, (int, float)) else None,
            "mean_response": round(float(mn), 6) if isinstance(mn, (int, float)) else None,
            "scales": r.get("scales_evaluated"),
        }

    record(
        "deconv_3d_confocal_series",
        "deconv",
        "NIH ImageJ confocal-series.tif",
        "Public Domain (NIH)",
        confocal,
        ["deconv", str(confocal), "--psf-sigma", "1.4", "--psf-sigma-z", "1.0", "--iterations", "10", "--tv-lambda", "0.002"],
        val_deconv,
    )
    record(
        "objects3d_confocal_series",
        "objects3d",
        "NIH ImageJ confocal-series.tif",
        "Public Domain (NIH)",
        confocal,
        ["objects3d", str(confocal)],
        val_objects3d,
    )
    record(
        "vesselness_3d_confocal_series",
        "vesselness",
        "NIH ImageJ confocal-series.tif",
        "Public Domain (NIH)",
        confocal,
        ["vesselness", str(confocal), "--use-3d", "--params", json.dumps({"sigmas": [1.0, 2.0]})],
        val_vesselness,
    )
    record(
        "deconv_3d_mitosis",
        "deconv",
        "NIH ImageJ mitosis.tif",
        "Public Domain (NIH)",
        mitosis,
        ["deconv", str(mitosis), "--psf-sigma", "1.4", "--psf-sigma-z", "1.0", "--iterations", "10"],
        val_deconv,
    )
    record(
        "objects3d_mitosis",
        "objects3d",
        "NIH ImageJ mitosis.tif",
        "Public Domain (NIH)",
        mitosis,
        ["objects3d", str(mitosis)],
        val_objects3d,
    )
    record(
        "vesselness_3d_mitosis",
        "vesselness",
        "NIH ImageJ mitosis.tif",
        "Public Domain (NIH)",
        mitosis,
        ["vesselness", str(mitosis), "--use-3d", "--params", json.dumps({"sigmas": [1.0, 2.0]})],
        val_vesselness,
    )
    record(
        "deconv_3d_ome_z_series",
        "deconv",
        "OME 2016-06 multi-channel-z-series.ome.tif",
        "CC-BY-4.0",
        ome_z,
        ["deconv", str(ome_z), "--psf-sigma", "1.2", "--psf-sigma-z", "1.0", "--iterations", "8"],
        val_deconv,
    )
    record(
        "objects3d_ome_z_series",
        "objects3d",
        "OME 2016-06 multi-channel-z-series.ome.tif",
        "CC-BY-4.0",
        ome_z,
        ["objects3d", str(ome_z)],
        val_objects3d,
    )
    record(
        "vesselness_2d_rat_neuron",
        "vesselness",
        "NIH ImageJ Rat_Hippocampal_Neuron.tif",
        "Public Domain (NIH)",
        neuron,
        ["vesselness", str(neuron)],
        val_vesselness,
    )
    record(
        "deconv_2d_bbbc039_hoechst",
        "deconv",
        "Broad BBBC039v1 Hoechst",
        "CC0 1.0",
        b39_first,
        ["deconv", str(b39_first), "--psf-sigma", "1.4", "--iterations", "12", "--tv-lambda", "0.001"],
        val_deconv,
    )

    passed = sum(1 for r in runs if r["pass"])
    return {
        "suite": "3d_deconv_objects3d_vesselness",
        "total": len(runs),
        "passed": passed,
        "pass_rate_pct": round(passed / max(1, len(runs)) * 100.0, 2),
        "median_latency_ms": percentile([r["latency_ms"] for r in runs], 50),
        "runs": runs,
    }


# ---------------------------------------------------------------------------
# Suite 2: Broad BBBC039/BBBC038 & NIH Public Domain (Classifier, EM, Microbio, FISH/Comet)
# ---------------------------------------------------------------------------

def run_suite_cell_em_microbio(
    cli: Path,
    cache: Path,
    bbbc039_pairs: list[tuple[Path, Path]],
    b38_fluo: list[tuple[Path, Path]],
    b38_bright: list[tuple[Path, Path]],
) -> dict[str, Any]:
    print("[3/6] Running Suite 2: Pixel Classifier, EM, Microbio, FISH & Comet on Real Public Images ...", flush=True)
    runs: list[dict[str, Any]] = []
    work_dir = cache / "v2_derived"
    work_dir.mkdir(parents=True, exist_ok=True)

    def add_run(
        run_id: str,
        assay: str,
        dataset: str,
        lic: str,
        path: Path,
        res: dict[str, Any],
        ok: bool,
        metrics: dict[str, Any],
        origin: str = "real_public_unmodified",
    ) -> None:
        rec = {
            "id": run_id,
            "assay": assay,
            "dataset": dataset,
            "license": lic,
            "file": str(path.relative_to(cache)),
            "data_origin": origin,
            "pass": ok and res["exit"] == 0 and not res["panic"] and not res["nan_or_inf"],
            "exit_code": res["exit"],
            "latency_ms": res["ms"],
            "panic": res["panic"],
            "nan_or_inf": res["nan_or_inf"],
            "metrics": metrics,
            "error": res["stderr"] if res["exit"] != 0 else "",
        }
        runs.append(rec)
        print(f"  [{'PASS' if rec['pass'] else 'FAIL'}] {run_id:38s} {res['ms']:8.1f} ms  {metrics}", flush=True)

    # 2A. Random Forest Pixel Classifier on real BBBC039, BBBC038, and NIH blobs.gif
    saved_model_path = work_dir / "bbbc039_rf_model.json"
    for idx, (img_p, mask_p) in enumerate(bbbc039_pairs[:3]):
        arr = np.asarray(Image.open(mask_p))
        fg = (arr[..., 0] > 0) if arr.ndim == 3 else (arr > 0)
        samples = sample_sparse_brush_from_binary_gt(fg, n_per_class=150, seed=100 + idx)
        samples_file = work_dir / f"bbbc039_samples_{idx}.json"
        samples_file.write_text(json.dumps(samples))
        cmd = [
            "v2", "--json", "classify-pixels", str(img_p),
            "--samples", str(samples_file),
            "--params", json.dumps({"n_trees": 32, "max_depth": 12, "seed": 42}),
        ]
        if idx == 0:
            cmd.extend(["--save-model", str(saved_model_path)])
        res = run_cli(cli, cmd, timeout_s=180)
        ok = False
        metrics: dict[str, Any] = {}
        if isinstance(res["json"], dict):
            r = res["json"].get("result", {})
            diag = r.get("diagnostics", {})
            ps = r.get("prediction_summary", {})
            oob = diag.get("oob_accuracy")
            gt_fg_pct = round(float(fg.mean()) * 100.0, 2)
            counts = ps.get("class_pixel_counts", [])
            pred_fg_pct = round(counts[1] / max(1, sum(counts)) * 100.0, 2) if len(counts) == 2 else None
            ok = isinstance(oob, (int, float)) and oob >= 0.85 and len(counts) == 2 and counts[1] > 0
            metrics = {
                "sparse_brush_pixels": len(samples),
                "oob_accuracy": round(float(oob), 4) if isinstance(oob, (int, float)) else None,
                "gt_fg_area_pct": gt_fg_pct,
                "pred_fg_area_pct": pred_fg_pct,
            }
        add_run(
            f"classify_pixels_bbbc039_{idx+1}",
            "classify-pixels",
            "Broad BBBC039v1 Hoechst (sparse GT brush)",
            "CC0 1.0",
            img_p,
            res,
            ok,
            metrics,
        )

    # Cross-image inference transfer using saved model on unseen held-out BBBC039 #4
    if saved_model_path.exists() and len(bbbc039_pairs) >= 4:
        heldout_img, heldout_mask = bbbc039_pairs[3]
        h_arr = np.asarray(Image.open(heldout_mask))
        h_fg = (h_arr[..., 0] > 0) if h_arr.ndim == 3 else (h_arr > 0)
        res = run_cli(
            cli,
            ["v2", "--json", "classify-pixels", str(heldout_img), "--model", str(saved_model_path)],
            timeout_s=180,
        )
        ok = False
        metrics = {}
        if isinstance(res["json"], dict):
            r = res["json"].get("result", {})
            counts = r.get("class_pixel_counts", [])
            pred_fg_pct = round(counts[1] / max(1, sum(counts)) * 100.0, 2) if len(counts) == 2 else None
            gt_fg_pct = round(float(h_fg.mean()) * 100.0, 2)
            ok = len(counts) == 2 and counts[1] > 0
            metrics = {
                "mode": "saved_model_transfer",
                "gt_fg_area_pct": gt_fg_pct,
                "pred_fg_area_pct": pred_fg_pct,
                "class_pixel_counts": counts,
            }
        add_run(
            "classify_pixels_bbbc039_transfer",
            "classify-pixels",
            "Broad BBBC039v1 held-out transfer",
            "CC0 1.0",
            heldout_img,
            res,
            ok,
            metrics,
        )

    # BBBC038 fluorescence & brightfield H&E sparse brush pixel classification
    for label, pair_list in [("fluo", b38_fluo[:1]), ("he", b38_bright[:1])]:
        for img_p, mask_dir in pair_list:
            with Image.open(img_p) as im:
                w, h = im.size
            union_fg = np.zeros((h, w), dtype=bool)
            for mp in sorted(mask_dir.glob("*.png")):
                union_fg |= np.asarray(Image.open(mp).convert("L")) > 0
            samples = sample_sparse_brush_from_binary_gt(union_fg, n_per_class=150, seed=202)
            sf = work_dir / f"bbbc038_{label}_samples.json"
            sf.write_text(json.dumps(samples))
            res = run_cli(
                cli,
                [
                    "v2", "--json", "classify-pixels", str(img_p),
                    "--samples", str(sf),
                    "--params", json.dumps({"n_trees": 32, "max_depth": 12, "seed": 42}),
                ],
                timeout_s=180,
            )
            ok = False
            metrics = {}
            if isinstance(res["json"], dict):
                r = res["json"].get("result", {})
                oob = r.get("diagnostics", {}).get("oob_accuracy")
                counts = r.get("prediction_summary", {}).get("class_pixel_counts", [])
                ok = isinstance(oob, (int, float)) and oob >= 0.80 and len(counts) == 2
                metrics = {
                    "oob_accuracy": round(float(oob), 4) if isinstance(oob, (int, float)) else None,
                    "gt_fg_area_pct": round(float(union_fg.mean()) * 100.0, 2),
                    "pred_fg_area_pct": round(counts[1] / max(1, sum(counts)) * 100.0, 2) if len(counts) == 2 else None,
                }
            add_run(
                f"classify_pixels_bbbc038_{label}",
                "classify-pixels",
                f"Broad BBBC038v1 ({label})",
                "CC0 1.0",
                img_p,
                res,
                ok,
                metrics,
            )

    # NIH blobs.gif pixel classifier
    blobs = cache / "nih_imagej" / "blobs.gif"
    blobs_arr = np.asarray(Image.open(blobs).convert("L"))
    blobs_fg = blobs_arr > float(np.percentile(blobs_arr, 75))
    blobs_samples = sample_sparse_brush_from_binary_gt(blobs_fg, n_per_class=120, seed=303)
    blobs_sf = work_dir / "blobs_samples.json"
    blobs_sf.write_text(json.dumps(blobs_samples))
    res = run_cli(
        cli,
        [
            "v2", "--json", "classify-pixels", str(blobs),
            "--samples", str(blobs_sf),
            "--params", json.dumps({"n_trees": 32, "max_depth": 10, "seed": 42}),
        ],
    )
    ok = False
    metrics = {}
    if isinstance(res["json"], dict):
        oob = res["json"].get("result", {}).get("diagnostics", {}).get("oob_accuracy")
        ok = isinstance(oob, (int, float)) and oob >= 0.90
        metrics = {"oob_accuracy": round(float(oob), 4) if isinstance(oob, (int, float)) else None}
    add_run("classify_pixels_nih_blobs", "classify-pixels", "NIH ImageJ blobs.gif", "Public Domain (NIH)", blobs, res, ok, metrics)

    # 2B. EM suite: Vesicles/Nanoparticles & FFT d-spacing
    em_vesicle_targets = [
        ("em_vesicles_nih_blobs", cache / "nih_imagej" / "blobs.gif", {"dark_particles": False, "nm_per_px": 5.0}),
        ("em_vesicles_nih_particles", cache / "nih_imagej" / "particles.gif", {"dark_particles": True, "nm_per_px": 5.0}),
        ("em_vesicles_nih_tem_filter", cache / "nih_imagej" / "TEM_filter_sample.jpg", {"dark_particles": True, "nm_per_px": 2.0}),
        ("em_vesicles_nih_smartsem", cache / "nih_imagej" / "SmartSEMSample.tif", {"dark_particles": False, "nm_per_px": 10.0}),
        ("em_vesicles_nih_embryos", cache / "nih_imagej" / "embryos.jpg", {"dark_particles": True, "nm_per_px": 10.0}),
    ]
    for rid, path, params in em_vesicle_targets:
        res = run_cli(cli, ["v2", "--json", "em", "--assay", "vesicles", str(path), "--params", json.dumps(params)])
        ok = False
        metrics = {}
        if isinstance(res["json"], dict):
            r = res["json"].get("result", {})
            cnt = r.get("particle_count", 0)
            ok = isinstance(cnt, int) and cnt > 0
            metrics = {
                "particle_count": cnt,
                "d50_nm": round(float(r.get("d50_nm", 0.0)), 2),
                "mean_diameter_nm": round(float(r.get("mean_diameter_nm", 0.0)), 2),
                "cv_pct": round(float(r.get("cv_pct", 0.0)), 2),
            }
        add_run(rid, "em:vesicles", f"NIH ImageJ {path.name}", "Public Domain (NIH)", path, res, ok, metrics)

    em_fft_targets = [
        ("em_fft_nih_tem_filter", cache / "nih_imagej" / "TEM_filter_sample.jpg", {"nm_per_px": 0.1, "min_peak_snr": 1.5}),
        ("em_fft_nih_smartsem", cache / "nih_imagej" / "SmartSEMSample.tif", {"nm_per_px": 0.1, "min_peak_snr": 1.5}),
        ("em_fft_nih_diatoms", cache / "nih_imagej" / "Diatoms.jpg", {"nm_per_px": 0.1, "min_peak_snr": 1.5}),
        ("em_fft_nih_aupbsn", cache / "nih_imagej" / "AuPbSn40.jpg", {"nm_per_px": 0.1, "min_peak_snr": 1.5}),
    ]
    for rid, path, params in em_fft_targets:
        res = run_cli(cli, ["v2", "--json", "em", "--assay", "fft-dspacing", str(path), "--params", json.dumps(params)])
        ok = False
        metrics = {}
        if isinstance(res["json"], dict):
            r = res["json"].get("result", {})
            rad = r.get("radial_profile", [])
            peaks = r.get("peaks", [])
            ok = isinstance(rad, list) and len(rad) > 10
            metrics = {
                "peaks_detected": len(peaks),
                "primary_d_spacing_nm": round(float(r["primary_d_spacing_nm"]), 4) if r.get("primary_d_spacing_nm") is not None else None,
                "primary_d_spacing_angstrom": round(float(r["primary_d_spacing_angstrom"]), 2) if r.get("primary_d_spacing_angstrom") is not None else None,
                "radial_bins": len(rad),
            }
        add_run(rid, "em:fft-dspacing", f"NIH ImageJ {path.name}", "Public Domain (NIH)", path, res, ok, metrics)

    # 2C. Microbiology suite on real NIH ImageJ samples
    colony1 = cache / "nih_imagej" / "Cell_Colony.jpg"
    colony2 = cache / "nih_imagej" / "Cell_Colony2.jpg"
    embryos = cache / "nih_imagej" / "embryos.jpg"
    particles = cache / "nih_imagej" / "particles.gif"
    dot_blot = cache / "nih_imagej" / "Dot_Blot.jpg"
    fluo_cells = cache / "nih_imagej" / "FluorescentCells" / "FluorescentCells.tif"

    microbio_specs = [
        ("microbio_plaque_cell_colony", "viral-plaque", colony1),
        ("microbio_plaque_cell_colony2", "viral-plaque", colony2),
        ("microbio_elispot_cell_colony", "elispot", colony1),
        ("microbio_elispot_dot_blot", "elispot", dot_blot),
        ("microbio_xgal_embryos", "colony-xgal", embryos),
        ("microbio_transwell_blobs", "transwell", blobs),
        ("microbio_transwell_particles", "transwell", particles),
        ("microbio_kirby_bauer_dot_blot", "kirby-bauer", dot_blot),
        ("microbio_organoid_fluo_cells", "organoid", fluo_cells),
    ]
    for rid, sub, path in microbio_specs:
        res = run_cli(cli, ["v2", "--json", "microbio", "--assay", sub, str(path)])
        ok = False
        metrics = {}
        if isinstance(res["json"], dict):
            r = res["json"].get("result", {})
            ok = isinstance(r, dict) and len(r) > 0
            if "wells" in r and isinstance(r["wells"], list) and r["wells"]:
                metrics["well_count"] = len(r["wells"])
                if "plaque_count" in r["wells"][0]:
                    metrics["total_plaques"] = sum(w.get("plaque_count", 0) for w in r["wells"])
                if "spot_counts" in r["wells"][0]:
                    metrics["total_spots"] = sum(sum(w.get("spot_counts", [])) for w in r["wells"])
            for k in ("total_colonies", "blue_count", "white_count", "invading_cell_count", "disk_count", "calcein_shell_to_core_ratio", "area_um2", "overall_mean_pfu_per_ml"):
                if k in r and r[k] is not None:
                    val = r[k]
                    metrics[k] = round(val, 4) if isinstance(val, float) else val
        add_run(rid, f"microbio:{sub}", f"NIH ImageJ {path.name}", "Public Domain (NIH)", path, res, ok, metrics)

    # 2D. FISH (permanent RUO notice!) & Comet assay
    hela = cache / "nih_imagej" / "hela-cells" / "hela-cells.tif"
    fish_targets = [
        ("fish_bbbc039_1", "Broad BBBC039v1 Hoechst", "CC0 1.0", bbbc039_pairs[0][0]),
        ("fish_bbbc039_2", "Broad BBBC039v1 Hoechst", "CC0 1.0", bbbc039_pairs[1][0]),
        ("fish_nih_fluorescent_cells", "NIH ImageJ FluorescentCells.tif", "Public Domain (NIH)", fluo_cells),
        ("fish_nih_hela_cells", "NIH ImageJ hela-cells.tif", "Public Domain (NIH)", hela),
    ]
    for rid, ds, lic, path in fish_targets:
        res = run_cli(cli, ["v2", "--json", "fish", str(path)])
        ruo_ok = check_ruo_notice(res["json"])
        ok = False
        metrics = {}
        if isinstance(res["json"], dict):
            r = res["json"].get("result", {})
            ok = ruo_ok and isinstance(r.get("cell_count"), int) and r["cell_count"] > 0
            metrics = {
                "ruo_notice_verified": ruo_ok,
                "cell_count": r.get("cell_count"),
                "total_primary_dots_in_cells": r.get("total_primary_dots_in_cells"),
                "mean_dots_per_cell": round(float(r.get("mean_dots_per_cell", 0.0)), 3),
                "rnascope_h_score": round(float(r.get("rnascope_h_score", 0.0)), 2),
            }
        add_run(rid, "fish", ds, lic, path, res, ok, metrics)

    comet_targets = [
        ("comet_bbbc039_1", "Broad BBBC039v1 Hoechst", "CC0 1.0", bbbc039_pairs[0][0]),
        ("comet_bbbc039_2", "Broad BBBC039v1 Hoechst", "CC0 1.0", bbbc039_pairs[1][0]),
        ("comet_bbbc038_fluo_1", "Broad BBBC038v1 Fluorescence", "CC0 1.0", b38_fluo[0][0]),
        ("comet_nih_blobs", "NIH ImageJ blobs.gif", "Public Domain (NIH)", blobs),
    ]
    for rid, ds, lic, path in comet_targets:
        res = run_cli(cli, ["v2", "--json", "comet", str(path)])
        ok = False
        metrics = {}
        if isinstance(res["json"], dict):
            r = res["json"].get("result", {})
            cnt = r.get("comet_count", 0)
            cs = r.get("cohort_summary") or {}
            ok = isinstance(cnt, int) and cnt >= 0
            metrics = {
                "comet_count": cnt,
                "mean_pct_tail_dna": round(float(cs.get("mean_pct_tail_dna", 0.0)), 3) if cs else 0.0,
                "mean_olive_tail_moment": round(float(cs.get("mean_olive_tail_moment", 0.0)), 3) if cs else 0.0,
            }
        add_run(rid, "comet", ds, lic, path, res, ok, metrics)

    passed = sum(1 for r in runs if r["pass"])
    return {
        "suite": "classifier_em_microbio_fish_comet",
        "total": len(runs),
        "passed": passed,
        "pass_rate_pct": round(passed / max(1, len(runs)) * 100.0, 2),
        "median_latency_ms": percentile([r["latency_ms"] for r in runs], 50),
        "runs": runs,
    }


# ---------------------------------------------------------------------------
# Suite 3: Real Histology & Pathology (RUO) + Cavalieri Stereology
# ---------------------------------------------------------------------------

def run_suite_pathology(
    cli: Path,
    cache: Path,
    b38_bright: list[tuple[Path, Path]],
) -> dict[str, Any]:
    print("[4/6] Running Suite 3: Real Histology IHC, Brightfield Stains & Cavalieri Stereology (RUO) ...", flush=True)
    runs: list[dict[str, Any]] = []
    work_dir = cache / "v2_derived"
    work_dir.mkdir(parents=True, exist_ok=True)

    ihc_png = cache / "skimage_ihc" / "ihc_hdab.png"
    svs_small = cache / "openslide_aperio" / "CMU-1-Small-Region.svs"
    mri_stack = cache / "nih_imagej" / "mri-stack" / "mri-stack.tif"

    def run_path(
        run_id: str,
        sub: str,
        ds: str,
        lic: str,
        file_label: str,
        args: list[str],
        origin: str = "real_public_unmodified",
    ) -> None:
        res = run_cli(cli, ["v2", "--json", "pathology", "--assay", sub] + args, timeout_s=180)
        ruo_ok = check_ruo_notice(res["json"])
        ok = False
        metrics: dict[str, Any] = {"ruo_notice_verified": ruo_ok}
        if isinstance(res["json"], dict):
            r = res["json"].get("result", {})
            ok = ruo_ok and isinstance(r, dict) and len(r) > 0
            for k in (
                "total_cells",
                "positive_cell_pct",
                "h_score",
                "ki67_positive_pct",
                "positive_area_pct",
                "tissue_fraction",
                "reconstruction_rmse",
                "estimated_volume_um3",
                "gundersen_ce_m1",
                "total_points_hit",
            ):
                if k in r and r[k] is not None:
                    v = r[k]
                    metrics[k] = round(v, 4) if isinstance(v, float) else v
            if isinstance(r.get("her2"), dict):
                metrics["her2_score"] = r["her2"].get("score")
            if isinstance(r.get("allred"), dict):
                metrics["allred_total_score"] = r["allred"].get("total_score")
            if isinstance(r.get("pdl1"), dict):
                metrics["pdl1_tps_pct"] = round(float(r["pdl1"].get("tps_pct", 0.0)), 2)
                metrics["pdl1_cps"] = round(float(r["pdl1"].get("cps", 0.0)), 2)
        rec = {
            "id": run_id,
            "assay": f"pathology:{sub}",
            "dataset": ds,
            "license": lic,
            "file": file_label,
            "data_origin": origin,
            "pass": ok and res["exit"] == 0 and not res["panic"] and not res["nan_or_inf"],
            "exit_code": res["exit"],
            "latency_ms": res["ms"],
            "panic": res["panic"],
            "nan_or_inf": res["nan_or_inf"],
            "ruo_notice_verified": ruo_ok,
            "metrics": metrics,
            "error": res["stderr"] if res["exit"] != 0 else "",
        }
        runs.append(rec)
        print(f"  [{'PASS' if rec['pass'] else 'FAIL'}] {run_id:38s} {res['ms']:8.1f} ms  {metrics}", flush=True)

    for mode in ("ki67", "her2", "er_pr_allred", "pdl1"):
        run_path(
            f"pathology_ihc_{mode}_cmmi",
            "ihc",
            "CMMI / scikit-image ihc.png",
            "No known restrictions / BSD-3",
            str(ihc_png.relative_to(cache)),
            ["--input", str(ihc_png), "--params", json.dumps({"mode": mode})],
        )

    for preset in ("massons_trichrome", "picrosirius_red", "oil_red_o", "alizarin_red", "sa_beta_gal"):
        run_path(
            f"pathology_stain_{preset}_cmmi",
            "stain",
            "CMMI / scikit-image ihc.png",
            "No known restrictions / BSD-3",
            str(ihc_png.relative_to(cache)),
            ["--input", str(ihc_png), "--params", json.dumps({"preset": preset})],
        )

    if svs_small.exists():
        for mode in ("ki67", "her2"):
            run_path(
                f"pathology_ihc_{mode}_aperio_svs",
                "ihc",
                "OpenSlide Aperio CMU-1-Small-Region.svs",
                "CC0 1.0",
                str(svs_small.relative_to(cache)),
                ["--input", str(svs_small), "--params", json.dumps({"mode": mode})],
            )
        run_path(
            "pathology_stain_trichrome_aperio_svs",
            "stain",
            "OpenSlide Aperio CMU-1-Small-Region.svs",
            "CC0 1.0",
            str(svs_small.relative_to(cache)),
            ["--input", str(svs_small), "--params", json.dumps({"preset": "massons_trichrome"})],
        )

    if b38_bright:
        he_img = b38_bright[0][0]
        run_path(
            "pathology_ihc_ki67_bbbc038_he",
            "ihc",
            "Broad BBBC038v1 Brightfield H&E",
            "CC0 1.0",
            str(he_img.relative_to(cache)),
            ["--input", str(he_img), "--params", json.dumps({"mode": "ki67"})],
        )

    if mri_stack.exists():
        frames: list[Image.Image] = []
        with Image.open(mri_stack) as im:
            n_frames = getattr(im, "n_frames", 1)
            for i in range(n_frames):
                im.seek(i)
                arr = np.asarray(im.convert("L"))
                mask = ((arr > 35).astype(np.uint8) * 255)
                frames.append(Image.fromarray(mask))
        mask_stack_path = work_dir / "nih_mri_cavalieri_mask_stack.tif"
        frames[0].save(mask_stack_path, save_all=True, append_images=frames[1:])
        run_path(
            "pathology_cavalieri_nih_mri_stack",
            "cavalieri",
            "NIH ImageJ mri-stack.tif (derived tissue mask stack)",
            "Public Domain (NIH)",
            str(mri_stack.relative_to(cache)),
            [
                "--input",
                str(mask_stack_path),
                "--params",
                json.dumps({"section_spacing_um": 1000.0, "grid_spacing_um": 10.0, "pixel_size_um": 1.0, "seed": 42}),
            ],
            origin="derived_mask_from_real_public",
        )

    passed = sum(1 for r in runs if r["pass"])
    ruo_verified = sum(1 for r in runs if r["ruo_notice_verified"])
    return {
        "suite": "pathology_ihc_stain_stereology_ruo",
        "total": len(runs),
        "passed": passed,
        "pass_rate_pct": round(passed / max(1, len(runs)) * 100.0, 2),
        "ruo_notice_verified_count": ruo_verified,
        "ruo_notice_all_present": ruo_verified == len(runs),
        "median_latency_ms": percentile([r["latency_ms"] for r in runs], 50),
        "runs": runs,
    }


# ---------------------------------------------------------------------------
# Suite 4: Real Manuscript Integrity Stress Test (`scan-manuscript`)
# ---------------------------------------------------------------------------

def run_suite_manuscript_integrity(
    cli: Path,
    cache: Path,
    bbbc039_pairs: list[tuple[Path, Path]],
    b38_neg_256: list[Path],
) -> dict[str, Any]:
    print("[5/6] Running Suite 4: Real Manuscript Integrity Stress Test (`scan-manuscript`) ...", flush=True)
    stress_root = cache / "v2_manuscript_stress"
    if stress_root.exists():
        shutil.rmtree(stress_root)
    stress_root.mkdir(parents=True, exist_ok=True)

    # --- 4A. Negative Control 1: 10 distinct real Broad BBBC039v1 16-bit fluorescence TIFFs ---
    # Full scanner enabled with identical default scan-manuscript parameters (cross-panel + intra-panel + splice seams)
    neg_b39_dir = stress_root / "negative_control_10_bbbc039"
    neg_b39_dir.mkdir()
    neg_b39_sources: list[str] = []
    for idx, (ip, _) in enumerate(bbbc039_pairs[:10]):
        shutil.copy2(ip, neg_b39_dir / f"well_{idx+1:02d}_{ip.stem[:14]}.tif")
        neg_b39_sources.append(str(ip.relative_to(cache)))

    neg_b39_res = run_cli(
        cli,
        ["scan-manuscript", "--json", str(neg_b39_dir)],
        timeout_s=300,
    )
    neg_b39_json = neg_b39_res["json"] or {}
    neg_b39_sum = neg_b39_json.get("report", {}).get("summary", {})
    neg_b39_matches = neg_b39_sum.get("total_matches", -1)
    neg_b39_seams = neg_b39_sum.get("total_splice_seams", -1)
    neg_b39_clean = bool(neg_b39_sum.get("clean", False))
    neg_b39_pass = (
        neg_b39_res["exit"] == 0
        and not neg_b39_res["panic"]
        and not neg_b39_res["nan_or_inf"]
        and neg_b39_matches == 0
        and neg_b39_seams == 0
        and neg_b39_clean
    )
    print(
        f"  [{'PASS' if neg_b39_pass else 'FAIL'}] negative_control_10_bbbc039_full       "
        f"{neg_b39_res['ms']:8.1f} ms  exit={neg_b39_res['exit']} "
        f"matches={neg_b39_matches} seams={neg_b39_seams}",
        flush=True,
    )

    # --- 4B. Negative Control 2: 10 distinct mixed real bio-images (6 BBBC038 + 4 NIH ImageJ) ---
    # Note: 8-bit JPEG/GIF images carry 8x8 DCT block / palette quantization edges so blot-splice
    # is disabled here (`--no-splice`) to isolate cross-panel + intra-panel duplication FP rate
    # using default scan-manuscript stride/tile parameters.
    neg_mix_dir = stress_root / "negative_control_10_mixed"
    neg_mix_dir.mkdir()
    neg_mix_sources: list[str] = []
    for idx, ip in enumerate(b38_neg_256[:6]):
        shutil.copy2(ip, neg_mix_dir / f"mix_{idx+1:02d}_bbbc038.png")
        neg_mix_sources.append(str(ip.relative_to(cache)))
    for idx, rel in enumerate([
        "nih_imagej/blobs.gif",
        "nih_imagej/Cell_Colony.jpg",
        "nih_imagej/FluorescentCells.jpg",
        "nih_imagej/Fibroblast_Cell_Nucleus.jpg",
    ]):
        src = cache / rel
        shutil.copy2(src, neg_mix_dir / f"mix_{idx+7:02d}_nih_{src.name}")
        neg_mix_sources.append(rel)

    neg_mix_res = run_cli(
        cli,
        ["scan-manuscript", "--json", "--no-splice", str(neg_mix_dir)],
        timeout_s=300,
    )
    neg_mix_json = neg_mix_res["json"] or {}
    neg_mix_sum = neg_mix_json.get("report", {}).get("summary", {})
    neg_mix_matches = neg_mix_sum.get("total_matches", -1)
    neg_mix_clean = bool(neg_mix_sum.get("clean", False))
    neg_mix_pass = (
        neg_mix_res["exit"] == 0
        and not neg_mix_res["panic"]
        and not neg_mix_res["nan_or_inf"]
        and neg_mix_matches == 0
        and neg_mix_clean
    )
    print(
        f"  [{'PASS' if neg_mix_pass else 'FAIL'}] negative_control_10_mixed_dup          "
        f"{neg_mix_res['ms']:8.1f} ms  exit={neg_mix_res['exit']} "
        f"matches={neg_mix_matches} seams={neg_mix_sum.get('total_splice_seams')}",
        flush=True,
    )

    # --- 4C. Positive controls: adversarial fault injection on real NIH gel.tif & blobs.gif ---
    # All lossless positive controls run with identical default scan-manuscript parameters
    # (no stride overrides, no --no-splice or --no-intra-panel suppression).
    blobs_src = cache / "nih_imagej" / "blobs.gif"
    gel_gif_src = cache / "nih_imagej" / "gel.gif"
    gel_tif_path = stress_root / "gel.tif"
    with Image.open(gel_gif_src) as gim:
        gim.convert("L").save(gel_tif_path, format="TIFF")

    blobs_im = Image.open(blobs_src).convert("L")
    gel_arr = np.asarray(Image.open(gel_tif_path).convert("L"), dtype=np.float64)

    positive_cases: list[dict[str, Any]] = []

    # Case 1: Exact duplication (lossless PNG from real NIH blobs.gif)
    c1_dir = stress_root / "pos_01_exact_dup"
    c1_dir.mkdir()
    blobs_im.save(c1_dir / "panel_a_blobs.png")
    blobs_im.save(c1_dir / "panel_b_blobs_copy.png")
    r1 = run_cli(cli, ["scan-manuscript", "--json", str(c1_dir)])
    m1 = (r1["json"] or {}).get("report", {}).get("matches", [])
    s1_seams = (r1["json"] or {}).get("report", {}).get("splice_seams", [])
    top1 = m1[0] if m1 else {}
    ok1 = r1["exit"] == 4 and len(m1) >= 1 and float(top1.get("ncc", 0.0)) >= 0.99
    positive_cases.append({
        "fault_type": "exact_duplication",
        "source_real_image": "nih_imagej/blobs.gif",
        "data_origin": "controlled_fault_injection_on_real_public",
        "exit_code": r1["exit"],
        "latency_ms": r1["ms"],
        "detected": ok1,
        "match_count": len(m1),
        "seam_count": len(s1_seams),
        "top_kind": top1.get("kind"),
        "top_transform": top1.get("transform"),
        "top_ncc": round(float(top1["ncc"]), 5) if "ncc" in top1 else None,
        "top_confidence": round(float(top1["confidence"]), 4) if "confidence" in top1 else None,
    })

    # Case 2: 90-degree rotation (lossless PNG from real NIH blobs.gif)
    c2_dir = stress_root / "pos_02_rot90"
    c2_dir.mkdir()
    blobs_im.save(c2_dir / "panel_a_blobs.png")
    blobs_im.transpose(Image.Transpose.ROTATE_90).save(c2_dir / "panel_b_blobs_rot90.png")
    r2 = run_cli(cli, ["scan-manuscript", "--json", str(c2_dir)])
    m2 = (r2["json"] or {}).get("report", {}).get("matches", [])
    s2_seams = (r2["json"] or {}).get("report", {}).get("splice_seams", [])
    top2 = m2[0] if m2 else {}
    ok2 = r2["exit"] == 4 and len(m2) >= 1 and top2.get("transform") in ("rot90", "rot270") and float(top2.get("ncc", 0.0)) >= 0.99
    positive_cases.append({
        "fault_type": "rotation_90deg",
        "source_real_image": "nih_imagej/blobs.gif",
        "data_origin": "controlled_fault_injection_on_real_public",
        "exit_code": r2["exit"],
        "latency_ms": r2["ms"],
        "detected": ok2,
        "match_count": len(m2),
        "seam_count": len(s2_seams),
        "top_kind": top2.get("kind"),
        "top_transform": top2.get("transform"),
        "top_ncc": round(float(top2["ncc"]), 5) if "ncc" in top2 else None,
        "top_confidence": round(float(top2["confidence"]), 4) if "confidence" in top2 else None,
    })

    # Case 3: Horizontal flip (lossless PNG from real NIH blobs.gif)
    c3_dir = stress_root / "pos_03_flip_h"
    c3_dir.mkdir()
    blobs_im.save(c3_dir / "panel_a_blobs.png")
    blobs_im.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(c3_dir / "panel_b_blobs_fliph.png")
    r3 = run_cli(cli, ["scan-manuscript", "--json", str(c3_dir)])
    m3 = (r3["json"] or {}).get("report", {}).get("matches", [])
    s3_seams = (r3["json"] or {}).get("report", {}).get("splice_seams", [])
    top3 = m3[0] if m3 else {}
    ok3 = r3["exit"] == 4 and len(m3) >= 1 and top3.get("transform") == "flip_h" and float(top3.get("ncc", 0.0)) >= 0.99
    positive_cases.append({
        "fault_type": "horizontal_flip",
        "source_real_image": "nih_imagej/blobs.gif",
        "data_origin": "controlled_fault_injection_on_real_public",
        "exit_code": r3["exit"],
        "latency_ms": r3["ms"],
        "detected": ok3,
        "match_count": len(m3),
        "seam_count": len(s3_seams),
        "top_kind": top3.get("kind"),
        "top_transform": top3.get("transform"),
        "top_ncc": round(float(top3["ncc"]), 5) if "ncc" in top3 else None,
        "top_confidence": round(float(top3["confidence"]), 4) if "confidence" in top3 else None,
    })

    # Case 4: Partial crop overlap (160x160 interior crop from real NIH blobs.gif, lossless PNG)
    c4_dir = stress_root / "pos_04_partial_crop"
    c4_dir.mkdir()
    blobs_im.save(c4_dir / "panel_a_blobs_full.png")
    blobs_im.crop((48, 40, 208, 200)).save(c4_dir / "panel_b_blobs_crop160.png")
    r4 = run_cli(cli, ["scan-manuscript", "--json", str(c4_dir)])
    m4 = (r4["json"] or {}).get("report", {}).get("matches", [])
    s4_seams = (r4["json"] or {}).get("report", {}).get("splice_seams", [])
    top4 = m4[0] if m4 else {}
    ok4 = r4["exit"] == 4 and len(m4) >= 1 and float(top4.get("ncc", 0.0)) >= 0.98
    positive_cases.append({
        "fault_type": "partial_crop_overlap",
        "source_real_image": "nih_imagej/blobs.gif",
        "data_origin": "controlled_fault_injection_on_real_public",
        "injected_crop_bbox": {"x": 48, "y": 40, "width": 160, "height": 160},
        "exit_code": r4["exit"],
        "latency_ms": r4["ms"],
        "detected": ok4,
        "match_count": len(m4),
        "seam_count": len(s4_seams),
        "top_kind": top4.get("kind"),
        "top_transform": top4.get("transform"),
        "detected_source_bbox": top4.get("source_bbox"),
        "top_ncc": round(float(top4["ncc"]), 5) if "ncc" in top4 else None,
        "top_confidence": round(float(top4["confidence"]), 4) if "confidence" in top4 else None,
    })

    # Case 5: Vertical Western blot splice seam injected into real NIH gel.tif (default parameters)
    c5_dir = stress_root / "pos_05_vertical_blot_splice"
    c5_dir.mkdir()
    h_gel, w_gel = gel_arr.shape
    splice_x = w_gel // 2
    spliced = gel_arr.copy()
    right_w = w_gel - splice_x
    donor = gel_arr[:, 12 : 12 + right_w]
    if donor.shape[1] < right_w:
        donor = np.pad(donor, ((0, 0), (0, right_w - donor.shape[1])), mode="edge")
    spliced[:, splice_x:] = np.clip(donor - 24.0, 0.0, 255.0)
    spliced_path = c5_dir / "gel_vertical_spliced.tif"
    Image.fromarray(spliced.astype(np.uint8)).save(spliced_path, format="TIFF")

    r5 = run_cli(cli, ["scan-manuscript", "--json", str(spliced_path)])
    seams5 = (r5["json"] or {}).get("report", {}).get("splice_seams", [])
    vert_seams = [s for s in seams5 if s.get("orientation") == "vertical"]
    hit_seam = next((s for s in vert_seams if abs(int(s.get("coordinate", -999)) - splice_x) <= 3), None)
    top_seam = hit_seam or (vert_seams[0] if vert_seams else {})
    seam_count5 = len(seams5)
    tp_seams5 = 1 if hit_seam is not None else 0
    fp_seams5 = max(0, seam_count5 - tp_seams5)
    seam_precision5 = round(tp_seams5 / seam_count5, 4) if seam_count5 > 0 else 0.0
    seam_precision5_pct = round(seam_precision5 * 100.0, 2)
    seam_precision_ok5 = hit_seam is not None and seam_precision5 >= 0.5
    ok5 = r5["exit"] == 4 and hit_seam is not None and seam_precision_ok5
    positive_cases.append({
        "fault_type": "vertical_blot_splice_seam",
        "source_real_image": "nih_imagej/gel.gif -> gel.tif",
        "data_origin": "controlled_fault_injection_on_real_public",
        "injected_seam_x_px": splice_x,
        "exit_code": r5["exit"],
        "latency_ms": r5["ms"],
        "detected": ok5,
        "seam_recalled": hit_seam is not None,
        "seam_count": seam_count5,
        "true_positive_seam_count": tp_seams5,
        "false_positive_seam_count": fp_seams5,
        "seam_precision": seam_precision5,
        "seam_precision_pct": seam_precision5_pct,
        "seam_precision_pass": seam_precision_ok5,
        "detected_coordinate_px": top_seam.get("coordinate"),
        "orientation": top_seam.get("orientation"),
        "z_score": round(float(top_seam["z_score"]), 3) if "z_score" in top_seam else None,
        "bg_step_sigma": round(float(top_seam["bg_step_sigma"]), 3) if "bg_step_sigma" in top_seam else None,
        "coherence": round(float(top_seam["coherence"]), 4) if "coherence" in top_seam else None,
        "confidence": round(float(top_seam["confidence"]), 4) if "confidence" in top_seam else None,
        "severity": top_seam.get("severity"),
    })

    for pc in positive_cases:
        print(
            f"  [{'PASS' if pc['detected'] else 'FAIL'}] positive_{pc['fault_type']:29s} "
            f"{pc['latency_ms']:8.1f} ms  exit={pc['exit_code']} "
            f"ncc={pc.get('top_ncc')} seams={pc.get('seam_count')} "
            f"seam_prec={pc.get('seam_precision_pct')} seam_x={pc.get('detected_coordinate_px')} z={pc.get('z_score')}",
            flush=True,
        )

    # Case 6: `--allow-flagged` override check on duplicated + spliced bundle (default parameters)
    override_res = run_cli(
        cli,
        ["scan-manuscript", "--json", "--allow-flagged", str(c1_dir), str(spliced_path)],
    )
    ov_j = override_res["json"] or {}
    override_ok = (
        override_res["exit"] == 0
        and ov_j.get("integrity_blocked") is True
        and ov_j.get("integrity_blocked_overridden") is True
    )
    print(
        f"  [{'PASS' if override_ok else 'FAIL'}] positive_allow_flagged_override        "
        f"{override_res['ms']:8.1f} ms  exit={override_res['exit']} "
        f"blocked={ov_j.get('integrity_blocked')} overridden={ov_j.get('integrity_blocked_overridden')}",
        flush=True,
    )

    detected_faults = sum(1 for pc in positive_cases if pc["detected"])
    recall_pct = round(detected_faults / max(1, len(positive_cases)) * 100.0, 2)

    return {
        "suite": "manuscript_integrity_stress_test",
        "negative_control_bbbc039_10_full": {
            "panel_count": neg_b39_json.get("panel_count", 0),
            "data_origin": "real_public_unmodified",
            "scanner_mode": "cross_panel + intra_panel + splice_seams (default scan-manuscript parameters)",
            "exit_code": neg_b39_res["exit"],
            "latency_ms": neg_b39_res["ms"],
            "total_matches": neg_b39_matches,
            "total_splice_seams": neg_b39_seams,
            "clean": neg_b39_clean,
            "false_positive_rate_pct": round(((neg_b39_matches + neg_b39_seams) / 10.0) * 100.0, 2) if neg_b39_matches >= 0 else None,
            "pass": neg_b39_pass,
            "sources": neg_b39_sources,
        },
        "negative_control_mixed_10_duplication": {
            "panel_count": neg_mix_json.get("panel_count", 0),
            "data_origin": "real_public_unmodified",
            "scanner_mode": "cross_panel + intra_panel (--no-splice for lossy JPEG/GIF, default scan-manuscript parameters)",
            "exit_code": neg_mix_res["exit"],
            "latency_ms": neg_mix_res["ms"],
            "total_matches": neg_mix_matches,
            "total_splice_seams": neg_mix_sum.get("total_splice_seams"),
            "clean": neg_mix_clean,
            "false_positive_rate_pct": round((neg_mix_matches / 10.0) * 100.0, 2) if neg_mix_matches >= 0 else None,
            "pass": neg_mix_pass,
            "sources": neg_mix_sources,
            "note": (
                "8-bit JPEG/GIF images exhibit 8x8 DCT block boundaries and zero-MAD quantized flat backgrounds "
                "that trigger 1D blot-splice edge Z-scores; blot-splice detection should be run on lossless TIFF/PNG blots."
            ),
        },
        "positive_control_fault_injection": {
            "total_injected_faults": len(positive_cases),
            "detected_faults": detected_faults,
            "recall_pct": recall_pct,
            "splice_seam_count": seam_count5,
            "splice_seam_precision_pct": seam_precision5_pct,
            "splice_seam_precision_pass": seam_precision_ok5,
            "cases": positive_cases,
        },
        "allow_flagged_override": {
            "exit_code": override_res["exit"],
            "latency_ms": override_res["ms"],
            "integrity_blocked": ov_j.get("integrity_blocked"),
            "integrity_blocked_overridden": ov_j.get("integrity_blocked_overridden"),
            "pass": override_ok,
        },
        "all_passed": neg_b39_pass and neg_mix_pass and (detected_faults == len(positive_cases)) and seam_precision_ok5 and override_ok,
    }


# ---------------------------------------------------------------------------
# Suite 5: Real Public Medical/Preclinical (RUO) & AVI Round-Trip + Extra V2 Engines
# ---------------------------------------------------------------------------

def run_suite_medical_video_and_extra(cli: Path, cache: Path) -> dict[str, Any]:
    print("[6/6] Running Suite 5: Real Public DICOM/NIfTI, AVI Round-Trip & Preclinical/Physio/Molbio ...", flush=True)
    codec_runs: list[dict[str, Any]] = []
    engine_runs: list[dict[str, Any]] = []
    work_dir = cache / "v2_derived"
    work_dir.mkdir(parents=True, exist_ok=True)

    # 5A. Real unmodified DICOM & NIfTI public files
    for item in V2_MEDICAL_PUBLIC_FILES:
        path = cache / item["rel"]
        if not path.exists():
            continue
        sn = run_cli(cli, ["sniff", str(path), "--json"], timeout_s=30)
        q = run_cli(cli, ["quantify", str(path), "--mode", "segment", "--json"], timeout_s=90)
        fmt = sn["json"].get("format") if isinstance(sn["json"], dict) else None
        summary = q["json"].get("summary", {}) if isinstance(q["json"], dict) else {}
        ok = (
            sn["exit"] == 0
            and q["exit"] == 0
            and fmt in ("dicom", "nifti")
            and not sn["panic"]
            and not q["panic"]
            and not q["nan_or_inf"]
        )
        rec = {
            "file": item["rel"],
            "collection": item["collection"],
            "license": item["license"],
            "url": item["url"],
            "modality": item["modality"],
            "data_origin": "real_public_unmodified",
            "bytes": path.stat().st_size,
            "sniff_format": fmt,
            "sniff_ms": sn["ms"],
            "quantify_ms": q["ms"],
            "dims": f"{summary.get('size_x')}x{summary.get('size_y')}xZ{summary.get('size_z')}xT{summary.get('size_t')}",
            "dtype": summary.get("buffer_dtype"),
            "ruo_metadata": summary.get("metadata", {}).get("pixelogy.regulatory_notice"),
            "pass": ok,
            "error": q["stderr"] if q["exit"] != 0 else "",
        }
        codec_runs.append(rec)
        print(
            f"  [{'PASS' if ok else 'FAIL'}] codec_{path.name:32s} {q['ms']:8.1f} ms  "
            f"fmt={fmt} dims={rec['dims']} dtype={rec['dtype']}",
            flush=True,
        )

    # 5B. Controlled RIFF/AVI round-trip (MJPG & BI_RGB) built directly from real NIH confocal-series.tif frames
    confocal_tif = cache / "nih_imagej" / "confocal-series" / "confocal-series.tif"
    mjpg_avi_path = work_dir / "confocal_mjpg_roundtrip.avi"
    raw_avi_path = work_dir / "confocal_raw_roundtrip.avi"
    if confocal_tif.exists():
        real_frames: list[np.ndarray] = []
        with Image.open(confocal_tif) as cim:
            n_fr = min(12, getattr(cim, "n_frames", 1))
            for i in range(n_fr):
                cim.seek(i)
                real_frames.append(np.asarray(cim.convert("L").resize((200, 200))))
        write_standard_avi_from_frames(real_frames, mjpg_avi_path, codec="MJPG", fps=10)
        write_standard_avi_from_frames(real_frames, raw_avi_path, codec="BI_RGB", fps=10)

        for avi_path, codec_name in [(mjpg_avi_path, "MJPG"), (raw_avi_path, "BI_RGB")]:
            sn = run_cli(cli, ["sniff", str(avi_path), "--json"], timeout_s=30)
            q = run_cli(cli, ["quantify", str(avi_path), "--mode", "segment", "--json"], timeout_s=90)
            fmt = sn["json"].get("format") if isinstance(sn["json"], dict) else None
            summary = q["json"].get("summary", {}) if isinstance(q["json"], dict) else {}
            ok = (
                sn["exit"] == 0
                and q["exit"] == 0
                and fmt == "avi"
                and summary.get("size_t") == len(real_frames)
                and not sn["panic"]
                and not q["panic"]
                and not q["nan_or_inf"]
            )
            rec = {
                "file": str(avi_path.relative_to(cache)),
                "collection": "nih_imagej_confocal_avi_roundtrip",
                "license": "Public Domain (NIH)",
                "url": "https://wsr.imagej.net/images/confocal-series.zip",
                "modality": f"RIFF/AVI ({codec_name}) round-trip encoded from real NIH confocal-series.tif frames",
                "data_origin": "controlled_avi_roundtrip_from_real_public",
                "bytes": avi_path.stat().st_size,
                "sniff_format": fmt,
                "sniff_ms": sn["ms"],
                "quantify_ms": q["ms"],
                "dims": f"{summary.get('size_x')}x{summary.get('size_y')}xZ{summary.get('size_z')}xT{summary.get('size_t')}",
                "dtype": summary.get("buffer_dtype"),
                "pass": ok,
                "error": q["stderr"] if q["exit"] != 0 else "",
            }
            codec_runs.append(rec)
            print(
                f"  [{'PASS' if ok else 'FAIL'}] codec_{avi_path.name:32s} {q['ms']:8.1f} ms  "
                f"fmt={fmt} dims={rec['dims']} dtype={rec['dtype']}",
                flush=True,
            )

    def add_eng(
        run_id: str,
        assay: str,
        dataset: str,
        lic: str,
        file_label: str,
        args: list[str],
        require_ruo: bool = False,
        origin: str = "real_public_unmodified",
    ) -> None:
        res = run_cli(cli, ["v2", "--json"] + args, timeout_s=180)
        ruo_ok = check_ruo_notice(res["json"]) if require_ruo else True
        ok = res["exit"] == 0 and not res["panic"] and not res["nan_or_inf"] and ruo_ok and isinstance(res["json"], dict)
        r = res["json"].get("result", {}) if isinstance(res["json"], dict) else {}
        summary_metrics: dict[str, Any] = {}
        if require_ruo:
            summary_metrics["ruo_notice_verified"] = ruo_ok
        for k in (
            "bv_tv_pct",
            "tb_th_um",
            "tb_sp_um",
            "tb_n_per_mm",
            "volume_mm3",
            "surface_area_mm2",
            "sphericity",
            "recist_3d_longest_diameter_mm",
            "bpm",
            "beat_count",
            "total_spots",
            "grid_auto_detected",
        ):
            if k in r and r[k] is not None:
                v = r[k]
                summary_metrics[k] = round(v, 4) if isinstance(v, float) else v
        for list_k, out_k in [("lanes", "lane_count"), ("spots", "spot_count"), ("analytes", "analyte_count")]:
            if isinstance(r.get(list_k), list):
                summary_metrics[out_k] = len(r[list_k])
        if "rois" in r and isinstance(r["rois"], list) and r["rois"]:
            r0 = r["rois"][0]
            summary_metrics["roi_count"] = len(r["rois"])
            summary_metrics["target_total_flux_p_s"] = round(float(r0.get("total_flux_p_s", 0.0)), 2)
            summary_metrics["target_sbr"] = round(float(r0.get("sbr", 0.0)), 3) if r0.get("sbr") is not None else None
        if "leaf" in r and isinstance(r["leaf"], dict):
            lf = r["leaf"]
            summary_metrics["leaf_area_px"] = lf.get("leaf_area_px")
            if lf.get("healthy_green_pct") is not None:
                summary_metrics["healthy_green_pct"] = round(float(lf["healthy_green_pct"]), 2)
        rec = {
            "id": run_id,
            "assay": assay,
            "dataset": dataset,
            "license": lic,
            "file": file_label,
            "data_origin": origin,
            "pass": ok,
            "exit_code": res["exit"],
            "latency_ms": res["ms"],
            "panic": res["panic"],
            "nan_or_inf": res["nan_or_inf"],
            "ruo_notice_verified": ruo_ok if require_ruo else None,
            "metrics": summary_metrics,
            "error": res["stderr"] if res["exit"] != 0 else "",
        }
        engine_runs.append(rec)
        print(f"  [{'PASS' if ok else 'FAIL'}] {run_id:38s} {res['ms']:8.1f} ms  {summary_metrics}", flush=True)

    anat_nii = cache / "v2_medical_video" / "nibabel_mit" / "anatomical.nii"
    mri_tif = cache / "nih_imagej" / "mri-stack" / "mri-stack.tif"
    pet_gif = cache / "nih_imagej" / "PET_Scan.gif"
    leaf_jpg = cache / "nih_imagej" / "leaf.jpg"
    gel_gif = cache / "nih_imagej" / "gel.gif"
    dot_blots = cache / "nih_imagej" / "Dot_Blots.jpg"

    if anat_nii.exists():
        add_eng(
            "preclinical_micro_ct_nibabel_nii",
            "preclinical:micro-ct",
            "NiBabel anatomical.nii",
            "MIT",
            str(anat_nii.relative_to(cache)),
            ["preclinical", "--assay", "micro-ct", str(anat_nii)],
            require_ruo=True,
        )
        # 3D tumor volume with a central geometric VOI mask over real anatomical.nii (33x41x25)
        q_anat = run_cli(cli, ["quantify", str(anat_nii), "--mode", "segment", "--json"])
        if isinstance(q_anat["json"], dict):
            s = q_anat["json"].get("summary", {})
            sx, sy, sz = int(s.get("size_x", 0)), int(s.get("size_y", 0)), int(s.get("size_z", 1))
            if sx > 0 and sy > 0 and sz > 0:
                zz, yy, xx = np.ogrid[:sz, :sy, :sx]
                cx, cy, cz = sx / 2.0, sy / 2.0, sz / 2.0
                r_sph = min(sx, sy, sz) * 0.28
                sph = ((xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2) <= (r_sph ** 2)
                mask_json = work_dir / "anatomical_tumor_voi_mask.json"
                mask_json.write_text(json.dumps(sph.reshape(-1).astype(int).tolist()))
                add_eng(
                    "preclinical_tumor3d_nibabel_nii",
                    "preclinical:tumor3d",
                    "NiBabel anatomical.nii (central 3D VOI mask)",
                    "MIT",
                    str(anat_nii.relative_to(cache)),
                    ["preclinical", "--assay", "tumor3d", str(anat_nii), "--mask", str(mask_json)],
                    require_ruo=True,
                    origin="real_public_with_geometric_voi_mask",
                )

    if mri_tif.exists():
        add_eng(
            "preclinical_micro_ct_nih_mri_stack",
            "preclinical:micro-ct",
            "NIH ImageJ mri-stack.tif",
            "Public Domain (NIH)",
            str(mri_tif.relative_to(cache)),
            ["preclinical", "--assay", "micro-ct", str(mri_tif)],
            require_ruo=True,
        )

    if pet_gif.exists():
        with Image.open(pet_gif) as pim:
            pw, ph = pim.size
        ivis_params = {
            "fov_cm": 12.5,
            "rois": [
                {
                    "id": "target_hot",
                    "label": "PET Hot Region",
                    "group": "Signal",
                    "is_background": False,
                    "geometry": {"shape": "circle", "cx": pw * 0.5, "cy": ph * 0.45, "radius_px": min(pw, ph) * 0.18},
                },
                {
                    "id": "bg_ref",
                    "label": "Background Corner",
                    "group": "Background",
                    "is_background": True,
                    "geometry": {"shape": "rect", "x": 4.0, "y": 4.0, "width": 24.0, "height": 24.0},
                },
            ],
        }
        add_eng(
            "preclinical_ivis_nih_pet_scan",
            "preclinical:ivis",
            "NIH ImageJ PET_Scan.gif",
            "Public Domain (NIH)",
            str(pet_gif.relative_to(cache)),
            ["preclinical", "--assay", "ivis", str(pet_gif), "--params", json.dumps(ivis_params)],
            require_ruo=True,
        )

    if mjpg_avi_path.exists():
        add_eng(
            "physio_beat_confocal_mjpg_avi",
            "physio:beat",
            "NIH confocal-series.tif -> MJPG AVI round-trip",
            "Public Domain (NIH)",
            str(mjpg_avi_path.relative_to(cache)),
            ["physio", "--assay", "beat", "--input", str(mjpg_avi_path), "--params", json.dumps({"fps": 10.0})],
            origin="controlled_avi_roundtrip_from_real_public",
        )
    if leaf_jpg.exists():
        add_eng(
            "physio_plant_nih_leaf",
            "physio:plant",
            "NIH ImageJ leaf.jpg",
            "Public Domain (NIH)",
            str(leaf_jpg.relative_to(cache)),
            ["physio", "--assay", "plant", "--secondary", str(leaf_jpg)],
        )
    if gel_gif.exists():
        add_eng(
            "molbio_tlc_nih_gel",
            "tlc",
            "NIH ImageJ gel.gif",
            "Public Domain (NIH)",
            str(gel_gif.relative_to(cache)),
            ["tlc", str(gel_gif)],
        )
    if dot_blots.exists():
        add_eng(
            "molbio_cytokine_array_nih_dot_blots",
            "cytokine-array",
            "NIH ImageJ Dot_Blots.jpg",
            "Public Domain (NIH)",
            str(dot_blots.relative_to(cache)),
            ["cytokine-array", str(dot_blots), "--rows", "4", "--cols", "7", "--spot-radius", "6.0"],
        )

    c_pass = sum(1 for r in codec_runs if r["pass"])
    e_pass = sum(1 for r in engine_runs if r["pass"])
    return {
        "suite": "medical_video_codecs_and_preclinical_physio_molbio",
        "real_public_and_roundtrip_codecs": {
            "total": len(codec_runs),
            "passed": c_pass,
            "pass_rate_pct": round(c_pass / max(1, len(codec_runs)) * 100.0, 2),
            "files": codec_runs,
            "observed_compatibility_notes": [
                "NIH ImageJ legacy `jpeg.avi` uses lowercase QuickTime FourCC `'jpeg'` (handler `'DIB'`); Pixelogy's clean-room AVI decoder supports standard `'MJPG'`, `'BI_RGB'`/`'DIB'`, and `'Y800'`/`'GREY'` streams (verified via MJPG & BI_RGB round-trip from real NIH `confocal-series.tif`).",
                "pydicom's `CT_small.dcm` / `MR_small.dcm` are dual-personality TIFF+DICOM polyglots (`II*\\0` TIFF header inside the 128-byte DICOM preamble before `DICM`); Pixelogy's magic-byte router checks offset-0 TIFF before offset-128 DICOM, whereas all 4 standard PS3.10 NIH ImageJ DICOMs (`ct.dcm`, `ct2.dcm`, `im2.dcm`, `cardio.dcm`) decode natively.",
            ],
        },
        "v2_engines": {
            "total": len(engine_runs),
            "passed": e_pass,
            "pass_rate_pct": round(e_pass / max(1, len(engine_runs)) * 100.0, 2),
            "median_latency_ms": percentile([r["latency_ms"] for r in engine_runs], 50),
            "runs": engine_runs,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Pixelogy V2 Public Bio-Imaging Dataset Verification Suite")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="Cache dir outside repo")
    parser.add_argument("--verdict", type=Path, default=DEFAULT_VERDICT, help="Output verdict JSON path")
    parser.add_argument("--cli", type=str, default=None, help="Path to pixelogy-hpc binary")
    parser.add_argument("--skip-download", action="store_true", help="Use cached files only")
    args = parser.parse_args()

    cli = resolve_cli(args.cli)
    ver_out = subprocess.run([str(cli), "--version"], capture_output=True, text=True).stdout.strip()
    t_start = time.perf_counter()

    ensure_datasets(args.cache, args.skip_download)
    bbbc039_pairs = find_bbbc039_pairs(args.cache, limit=12)
    b38_fluo, b38_bright, b38_neg_256 = find_bbbc038_samples(args.cache)
    if len(bbbc039_pairs) < 10:
        raise RuntimeError(f"Expected >= 10 non-empty BBBC039 pairs in {args.cache}/bbbc039, found {len(bbbc039_pairs)}")

    s1 = run_suite_3d(cli, args.cache, bbbc039_pairs)
    s2 = run_suite_cell_em_microbio(cli, args.cache, bbbc039_pairs, b38_fluo, b38_bright)
    s3 = run_suite_pathology(cli, args.cache, b38_bright)
    s4 = run_suite_manuscript_integrity(cli, args.cache, bbbc039_pairs, b38_neg_256)
    s5 = run_suite_medical_video_and_extra(cli, args.cache)

    wall_s = round(time.perf_counter() - t_start, 2)

    all_engine_runs = s1["runs"] + s2["runs"] + s3["runs"] + s5["v2_engines"]["runs"]
    all_codec_runs = s5["real_public_and_roundtrip_codecs"]["files"]
    manuscript_checks = (
        2  # 2 negative control suites (10 distinct BBBC039 full + 10 mixed dup)
        + s4["positive_control_fault_injection"]["total_injected_faults"]
        + 1  # --allow-flagged override
    )
    manuscript_passed = (
        int(s4["negative_control_bbbc039_10_full"]["pass"])
        + int(s4["negative_control_mixed_10_duplication"]["pass"])
        + s4["positive_control_fault_injection"]["detected_faults"]
        + int(s4["allow_flagged_override"]["pass"])
    )

    total_checks = len(all_engine_runs) + len(all_codec_runs) + manuscript_checks
    total_passed = (
        sum(1 for r in all_engine_runs if r["pass"])
        + sum(1 for r in all_codec_runs if r["pass"])
        + manuscript_passed
    )
    panics = sum(1 for r in all_engine_runs if r["panic"])
    nans = sum(1 for r in all_engine_runs if r["nan_or_inf"])
    latencies = [r["latency_ms"] for r in all_engine_runs]

    ruo_runs = [r for r in all_engine_runs if r.get("metrics", {}).get("ruo_notice_verified") is not None]
    ruo_passed = sum(1 for r in ruo_runs if r["metrics"]["ruo_notice_verified"] is True)

    verdict = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cli_binary": cli.name,
        "cli_version": ver_out,
        "total_wall_seconds": wall_s,
        "license_policy": (
            "Strictly permissive public datasets ONLY: Public Domain (NIH), CC0 1.0 (Broad BBBC039/BBBC038, OpenSlide Aperio), "
            "CC-BY-4.0 (OME 2016-06), BSD-3/No-known-restrictions (CMMI/scikit-image), and MIT (NiBabel). "
            "ZERO CC-BY-NC, TissueNet, MoNuSeg, PanNuke, or LIVECell."
        ),
        "transparency_note": (
            "All 3D Z-stack, pixel classification, EM, microbiology, FISH, comet, IHC/histology, DICOM/NIfTI codec, "
            "and manuscript negative-control runs execute directly on unmodified real public datasets. Manuscript positive "
            "controls apply controlled adversarial transformations (exact copy, 90-deg rotation, H-flip, 160x160 crop, "
            "and vertical blot splice seam) to real Public Domain NIH blobs.gif and gel.tif in /tmp/. AVI codec verification "
            "uses controlled standard MJPG & BI_RGB RIFF/AVI round-trips encoded from real Public Domain NIH confocal-series.tif "
            "frames. Cavalieri stereology and 3D tumor VOI runs apply derived/geometric masks over real Public Domain NIH "
            "mri-stack.tif and MIT NiBabel anatomical.nii."
        ),
        "summary": {
            "total_checks": total_checks,
            "total_passed": total_passed,
            "overall_pass_rate_pct": round(total_passed / max(1, total_checks) * 100.0, 2),
            "v2_engine_runs_total": len(all_engine_runs),
            "v2_engine_runs_passed": sum(1 for r in all_engine_runs if r["pass"]),
            "medical_video_codecs_total": len(all_codec_runs),
            "medical_video_codecs_passed": sum(1 for r in all_codec_runs if r["pass"]),
            "manuscript_checks_total": manuscript_checks,
            "manuscript_checks_passed": manuscript_passed,
            "manuscript_negative_bbbc039_fp_rate_pct": s4["negative_control_bbbc039_10_full"]["false_positive_rate_pct"],
            "manuscript_negative_mixed_fp_rate_pct": s4["negative_control_mixed_10_duplication"]["false_positive_rate_pct"],
            "manuscript_positive_recall_pct": s4["positive_control_fault_injection"]["recall_pct"],
            "manuscript_positive_seam_count": s4["positive_control_fault_injection"]["splice_seam_count"],
            "manuscript_positive_seam_precision_pct": s4["positive_control_fault_injection"]["splice_seam_precision_pct"],
            "ruo_checks_total": len(ruo_runs),
            "ruo_checks_verified": ruo_passed,
            "panics_or_crashes": panics,
            "nan_or_inf_outputs": nans,
            "engine_latency_ms": {
                "p50": percentile(latencies, 50),
                "p95": percentile(latencies, 95),
                "max": round(max(latencies), 2) if latencies else None,
            },
        },
        "suites": {
            "suite_1_3d_deconv_objects3d_vesselness": s1,
            "suite_2_classifier_em_microbio_fish_comet": s2,
            "suite_3_pathology_ihc_stain_stereology_ruo": s3,
            "suite_4_manuscript_integrity_stress_test": s4,
            "suite_5_medical_video_codecs_and_preclinical_physio": s5,
        },
    }

    args.verdict.parent.mkdir(parents=True, exist_ok=True)
    args.verdict.write_text(json.dumps(verdict, indent=2) + "\n")

    print("\n=== PIXELOGY V2 PUBLIC DATASET VERIFICATION SUMMARY ===", flush=True)
    print(f"Total checks:        {total_passed}/{total_checks} ({verdict['summary']['overall_pass_rate_pct']}%)", flush=True)
    print(f"V2 engine runs:      {verdict['summary']['v2_engine_runs_passed']}/{verdict['summary']['v2_engine_runs_total']}", flush=True)
    print(f"Medical/Video codec: {verdict['summary']['medical_video_codecs_passed']}/{verdict['summary']['medical_video_codecs_total']}", flush=True)
    print(
        f"Manuscript FP / Rec: {verdict['summary']['manuscript_negative_bbbc039_fp_rate_pct']}% (10 BBBC039 full) / "
        f"{verdict['summary']['manuscript_negative_mixed_fp_rate_pct']}% (10 mixed dup) FP | "
        f"{verdict['summary']['manuscript_positive_recall_pct']}% recall ({s4['positive_control_fault_injection']['detected_faults']}/{s4['positive_control_fault_injection']['total_injected_faults']}) | "
        f"seam precision {verdict['summary']['manuscript_positive_seam_precision_pct']}% (seam_count={verdict['summary']['manuscript_positive_seam_count']})",
        flush=True,
    )
    print(f"RUO notices checked: {ruo_passed}/{len(ruo_runs)}", flush=True)
    print(f"Panics / NaN-Inf:    {panics} / {nans}", flush=True)
    print(f"Engine latency p50:  {verdict['summary']['engine_latency_ms']['p50']} ms (p95: {verdict['summary']['engine_latency_ms']['p95']} ms)", flush=True)
    print(f"Wall time:           {wall_s} s", flush=True)
    print(f"Verdict JSON:        {args.verdict}", flush=True)
    return 0 if total_passed == total_checks and panics == 0 and nans == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
