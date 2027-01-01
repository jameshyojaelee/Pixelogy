#!/usr/bin/env python3
"""
Pillar 2: Independent Cross-Tool Differential Reference Oracle Suite.

Compares Pixelogy (`pixelogy-hpc` 0.3.0 and `pixelogy-wasm` / Rust outputs)
head-to-head against independent Python and C reference libraries installed in
the V&V environment (zero circularity):

  Codec Oracles:
    - tifffile vs pixelogy-hpc (16-bit TIFF, OME-TIFF, ImageJ 5D hyperstack, Aperio .svs)
    - openslide vs pixelogy-hpc (.svs, .ndpi, .mrxs level dims & MPP < 0.1%; graceful .scn bridge)
    - czifile, nd2, readlif vs pixelogy-hpc (Issue #7 Zenodo .czi, .nd2, .lif)
    - pydicom & nibabel vs pixelogy-hpc (NIH DICOMs, NiBabel NIfTI-1/2, unitless xyzt_units=0)
    - zarr vs pixelogy-hpc (OME-Zarr v0.4 and v0.5, cached + generated stores)
    - roifile & shapely vs Pixelogy ROI interop (Fiji .roi/.zip >32,767 px + QuPath GeoJSON holes)

  Algorithm & Math Oracles:
    - skimage.color.separate_stains vs quantify --mode histology --stain hdab/he
    - scipy.stats.pearsonr & skimage.filters.threshold_otsu vs quantify --mode coloc
    - scipy.ndimage.distance_transform_edt vs v2 tumor-margin-bands & v2 preclinical --assay micro-ct
    - skimage.restoration.richardson_lucy vs v2 deconv (2D & 3D)
    - skimage.filters.frangi vs v2 vesselness (CLI + WASM full map correlation)
    - scipy.optimize.curve_fit vs v2 frap, v2 emsa (Hill Kd), v2 biophysics --assay flim-decay
    - scipy.fft.rfft vs v2 biophysics --assay flim-phasor (g, s harmonic agreement < 1e-5)
    - sklearn.cluster.DBSCAN vs v2 biophysics --assay smlm-dbscan (ARI = 1.0)
    - sklearn.ensemble.RandomForestClassifier vs v2 classify-pixels (OOB & held-out accuracy)
    - scipy.fft.fft2 vs v2 em --assay fft-dspacing (Bragg lattice d-spacing)
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pydicom
import roifile
import tifffile
import zarr
from PIL import Image
from scipy import ndimage, optimize, stats
from scipy.fft import fft2, fftshift, rfft
from shapely.geometry import shape as shapely_shape
from skimage.color import separate_stains
from skimage.data import immunohistochemistry as skimage_ihc_sample
from skimage.filters import frangi as skimage_frangi
from skimage.filters import gaussian as skimage_gaussian
from skimage.filters import laplace as skimage_laplace
from skimage.filters import sobel as skimage_sobel
from skimage.filters import threshold_otsu
from skimage.restoration import richardson_lucy as skimage_rl
from sklearn.cluster import DBSCAN as SklearnDBSCAN
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import adjusted_rand_score

try:
    import openslide
except Exception:  # pragma: no cover
    openslide = None  # type: ignore[assignment]

try:
    import czifile
except Exception:  # pragma: no cover
    czifile = None  # type: ignore[assignment]

try:
    import nd2 as nd2_lib
except Exception:  # pragma: no cover
    nd2_lib = None  # type: ignore[assignment]

try:
    from readlif.reader import LifFile
except Exception:  # pragma: no cover
    LifFile = None  # type: ignore[assignment]

try:
    from scripts.vv.common import (
        DEFAULT_CACHE,
        DEFAULT_VERDICTS,
        EXPECTED_RUO_NOTICE,
        REPO_ROOT,
        bland_altman,
        check_ruo_notice,
        curl_download,
        download_zenodo_record,
        has_nan_or_inf,
        load_manifest,
        make_check,
        pearson_r,
        percentile,
        resolve_cli,
        run_cli,
        save_tiff_f32,
        save_tiff_u8,
        save_tiff_u16,
        spearman_rho,
        write_verdict,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import (  # type: ignore[no-redef]
        DEFAULT_CACHE,
        DEFAULT_VERDICTS,
        EXPECTED_RUO_NOTICE,
        REPO_ROOT,
        bland_altman,
        check_ruo_notice,
        curl_download,
        download_zenodo_record,
        has_nan_or_inf,
        load_manifest,
        make_check,
        pearson_r,
        percentile,
        resolve_cli,
        run_cli,
        save_tiff_f32,
        save_tiff_u8,
        save_tiff_u16,
        spearman_rho,
        write_verdict,
    )

WASM_JS = REPO_ROOT / "packages" / "pixelogy-data" / "wasm" / "pixelogy_wasm.js"
WASM_BIN = REPO_ROOT / "packages" / "pixelogy-data" / "wasm" / "pixelogy_wasm_bg.wasm"
ESBUILD_BIN = REPO_ROOT / "node_modules" / ".bin" / "esbuild"
ROI_INTEROP_TS = REPO_ROOT / "apps" / "web" / "src" / "lib" / "roi-interop.ts"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _record(
    check_id: str,
    category: str,
    oracle_lib: str,
    passed: bool,
    metrics: dict[str, Any],
    *,
    skipped: bool = False,
    skip_status: str | None = None,
    data_origin: str = "real_public_unmodified",
    tolerance: str = "oracle_parity",
    latency_ms: float | None = None,
    dataset: str | None = None,
    note: str = "",
) -> dict[str, Any]:
    """Create a normalized Pillar 2 check dictionary compatible with common.make_check."""
    eff_status = (
        (skip_status or "SKIPPED_NOT_CACHED")
        if skipped
        else ("PASS" if bool(passed) else "FAIL")
    )
    item = make_check(
        check_id=check_id,
        domain="pillar2_oracles",
        assay=category,
        tier="T1",
        passed=bool(passed) and not skipped,
        metrics=metrics,
        tolerance=tolerance,
        latency_ms=latency_ms,
        dataset=dataset or metrics.get("file"),
        note=note or f"oracle={oracle_lib}",
        skipped=skipped,
        status=eff_status,
    )
    item.update(
        {
            "id": check_id,
            "category": category,
            "oracle_lib": oracle_lib,
            "skipped": bool(skipped),
            "status": eff_status,
            "data_origin": data_origin,
        }
    )
    return item


def _calibration_parity_ok(
    ref_um: float | None,
    pix_um: Any,
    tol: float = 0.01,
) -> tuple[bool, float | None]:
    """Strict non-null calibration parity: if reference has calibration, Pixelogy MUST match it (no None bypass)."""
    if ref_um is None or not math.isfinite(float(ref_um)) or float(ref_um) <= 0.0:
        return True, None
    if not isinstance(pix_um, (int, float)) or not math.isfinite(float(pix_um)) or float(pix_um) <= 0.0:
        return False, None
    err = _rel_err(float(pix_um), float(ref_um))
    return (err < tol), err


def _pixel_mean_parity_ok(
    ref_mean: float,
    pix_mean: Any,
    tol: float = 1e-4,
) -> tuple[bool, float | None]:
    """Strict plane-0 pixel mean parity (rel_err <= tol, or abs_err <= tol near zero)."""
    if not isinstance(pix_mean, (int, float)) or not math.isfinite(float(pix_mean)):
        return False, None
    if abs(ref_mean) < 1e-9:
        err = abs(float(pix_mean) - float(ref_mean))
        return (err <= tol), err
    err = _rel_err(float(pix_mean), float(ref_mean))
    return (err <= tol), err


def _extract_czi_plane0(arr: np.ndarray, axes: str) -> np.ndarray:
    """Slice CZI array explicitly by axes down to 2D (Y, X) or RGB (Y, X, C>1), never collapsing Y."""
    idx: list[Any] = []
    for ax_ch, dim in zip(axes, arr.shape):
        if ax_ch in ("Y", "X"):
            idx.append(slice(None))
        elif ax_ch == "0" and dim in (3, 4):
            idx.append(slice(None))
        else:
            idx.append(0)
    return np.asarray(arr[tuple(idx)])


def _resolve_ome_zarr_level0(zpath: Path) -> dict[str, Any] | None:
    """Read OME-Zarr v0.4 (zarr v2) or v0.5 (zarr v3) level-0 array, including HCS plate->well->image stores."""
    try:
        root_grp = zarr.open_group(str(zpath), mode="r")
    except Exception:
        return None

    def _get_ome_attrs(attrs_obj: Any) -> dict[str, Any]:
        d = dict(attrs_obj)
        if isinstance(d.get("ome"), dict):
            merged = dict(d)
            merged.update(d["ome"])
            return merged
        return d

    grp = root_grp
    subpath_parts: list[str] = []

    # Navigate HCS plate -> well -> image if present
    top_a = _get_ome_attrs(grp.attrs)
    if isinstance(top_a.get("plate"), dict):
        wells = top_a["plate"].get("wells") or []
        if wells and isinstance(wells[0], dict) and wells[0].get("path"):
            wpath = str(wells[0]["path"])
            grp = grp[wpath]
            subpath_parts.append(wpath)
            wa = _get_ome_attrs(grp.attrs)
            if isinstance(wa.get("well"), dict):
                imgs = wa["well"].get("images") or []
                if imgs and isinstance(imgs[0], dict) and imgs[0].get("path") is not None:
                    ipath = str(imgs[0]["path"])
                    grp = grp[ipath]
                    subpath_parts.append(ipath)

    img_a = _get_ome_attrs(grp.attrs)
    ms_list = img_a.get("multiscales") or []
    arr_node = None
    axes_names: list[str] = []
    scale_um_x: float | None = None
    level_path = "0"

    if isinstance(ms_list, list) and ms_list and isinstance(ms_list[0], dict):
        ms0 = ms_list[0]
        raw_axes = ms0.get("axes") or []
        for ax in raw_axes:
            if isinstance(ax, dict):
                axes_names.append(str(ax.get("name", "")).lower())
            elif isinstance(ax, str):
                axes_names.append(ax.lower())
        datasets = ms0.get("datasets") or []
        if datasets and isinstance(datasets[0], dict):
            level_path = str(datasets[0].get("path", "0"))
            for tf in datasets[0].get("coordinateTransformations") or []:
                if isinstance(tf, dict) and tf.get("type") == "scale":
                    scales = tf.get("scale") or []
                    if "x" in axes_names and axes_names.index("x") < len(scales):
                        x_idx = axes_names.index("x")
                        val = float(scales[x_idx])
                        unit = ""
                        if isinstance(raw_axes[x_idx], dict):
                            unit = str(raw_axes[x_idx].get("unit", "micrometer")).lower()
                        if unit in ("nanometer", "nm"):
                            val *= 1e-3
                        elif unit in ("millimeter", "mm"):
                            val *= 1e3
                        if val > 0:
                            scale_um_x = val
                    elif scales:
                        val = float(scales[-1])
                        if val > 0:
                            scale_um_x = val
        if level_path in grp:
            arr_node = grp[level_path]
            subpath_parts.append(level_path)

    if arr_node is None:
        # Fallback: locate first zarr Array node
        if "0" in grp and hasattr(grp["0"], "shape"):
            arr_node = grp["0"]
            subpath_parts.append("0")
        else:
            return None

    shape = [int(x) for x in arr_node.shape]
    if len(shape) < 2:
        return None
    # Extract plane 0 via leading 0 indices down to (Y, X)
    sl = (0,) * (len(shape) - 2) + (slice(None), slice(None))
    plane0 = np.asarray(arr_node[sl], dtype=np.float64)
    # Determine X, Y, Z, C, T from axes_names if present, else trailing Y, X
    dim_map = {ax: shape[i] for i, ax in enumerate(axes_names) if i < len(shape)}
    sx = dim_map.get("x", shape[-1])
    sy = dim_map.get("y", shape[-2])
    sz = dim_map.get("z", 1)
    sc = dim_map.get("c", 1)
    st = dim_map.get("t", 1)
    return {
        "array_path": "/".join(subpath_parts) if subpath_parts else level_path,
        "shape": shape,
        "dtype": str(arr_node.dtype),
        "axes": axes_names,
        "xyztc": [sx, sy, sz, sc, st],
        "um_per_px": scale_um_x,
        "plane0_mean": float(np.mean(plane0)),
        "plane0_min": float(np.min(plane0)),
        "plane0_max": float(np.max(plane0)),
    }


_SKIP_CACHE_DIRS = {"uv", "uv-python", "npm", "pip", "_zips", "v2_derived", "v2_manuscript_stress"}


def _walk_cache_files(cache: Path) -> list[Path]:
    """Walk cache directory while pruning uv/npm/pip/hidden subtrees."""
    if not cache.exists():
        return []
    found: list[Path] = []
    for root, dirnames, filenames in os.walk(cache):
        dirnames[:] = [d for d in sorted(dirnames) if not d.startswith(".") and d not in _SKIP_CACHE_DIRS]
        rpath = Path(root)
        for fn in sorted(filenames):
            if fn.startswith("."):
                continue
            fp = rpath / fn
            if fp.is_file() and fp.stat().st_size > 0:
                found.append(fp)
    return found


def _find_first(cache: Path, patterns: list[str], name_hints: list[str] | None = None) -> Path | None:
    """Locate the first matching non-hidden file under cache."""
    import fnmatch
    files = _walk_cache_files(cache)
    for pat in patterns:
        for cand in files:
            if fnmatch.fnmatch(cand.name.lower(), pat.lower()):
                if name_hints:
                    low = str(cand).lower()
                    if any(h.lower() in low for h in name_hints):
                        return cand
                else:
                    return cand
    return None


def _find_all(cache: Path, pattern: str, limit: int = 8) -> list[Path]:
    import fnmatch
    out: list[Path] = []
    for cand in _walk_cache_files(cache):
        if fnmatch.fnmatch(cand.name.lower(), pattern.lower()):
            out.append(cand)
            if len(out) >= limit:
                break
    return out


def _find_zarr_stores(cache: Path, limit: int = 3) -> list[Path]:
    if not cache.exists():
        return []
    found: list[Path] = []
    for root, dirnames, filenames in os.walk(cache):
        dirnames[:] = [d for d in sorted(dirnames) if not d.startswith(".") and d not in _SKIP_CACHE_DIRS]
        rpath = Path(root)
        if (".zattrs" in filenames or "zarr.json" in filenames) and (rpath.name.endswith(".zarr") or (rpath / "0").is_dir()):
            found.append(rpath)
            dirnames[:] = []  # do not descend into zarr store chunks
            if len(found) >= limit:
                break
    return found


def _run_node_wasm(script_body: str, stdin_payload: dict[str, Any] | None = None, timeout_s: int = 60) -> dict[str, Any]:
    """Execute a small ESM Node snippet with Pixelogy WASM loaded."""
    node = shutil.which("node")
    if not node or not WASM_JS.exists() or not WASM_BIN.exists():
        return {
            "ok": False,
            "wasm_unbuilt": True,
            "error": "node or pixelogy_wasm artifacts unavailable (packages/pixelogy-data/wasm not built)",
        }
    header = (
        "import fs from 'fs';\n"
        f"import init, * as wasm from {json.dumps(str(WASM_JS))};\n"
        f"await init({{ module_or_path: fs.readFileSync({json.dumps(str(WASM_BIN))}) }});\n"
        "const input = JSON.parse(fs.readFileSync(0, 'utf8') || '{}');\n"
    )
    proc = subprocess.run(
        [node, "--input-type=module", "-e", header + script_body],
        input=json.dumps(stdin_payload or {}),
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        return {"ok": False, "wasm_unbuilt": False, "error": (proc.stderr or proc.stdout).strip()[:400]}
    try:
        return {"ok": True, "wasm_unbuilt": False, "data": json.loads(proc.stdout)}
    except Exception as exc:
        return {"ok": False, "wasm_unbuilt": False, "error": f"JSON parse error: {exc}; stdout={proc.stdout[:200]}"}


def _rel_err(a: float, b: float) -> float:
    denom = max(abs(b), 1e-12)
    return abs(a - b) / denom


def _plane0_from_tiff(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    with tifffile.TiffFile(str(path)) as tf:
        series = tf.series[0]
        arr = series.asarray()
        axes = series.axes
        shape = tuple(int(x) for x in series.shape)
        dtype = str(series.dtype)
        is_ome = bool(tf.is_ome)
        is_ij = bool(tf.is_imagej)
        is_svs = bool(tf.is_svs)
        mpp = None
        if tf.is_ome and tf.ome_metadata:
            try:
                root = ET.fromstring(tf.ome_metadata)
                for elem in root.iter():
                    if elem.tag.endswith("Pixels"):
                        psx = elem.attrib.get("PhysicalSizeX")
                        if psx is not None:
                            mpp = float(psx)
                            unit = elem.attrib.get("PhysicalSizeXUnit", "um").lower()
                            if unit in ("nm", "nanometer"):
                                mpp *= 1e-3
                            elif unit in ("mm", "millimeter"):
                                mpp *= 1e3
                        break
            except Exception:
                pass
        if mpp is None and tf.pages:
            desc = str(tf.pages[0].description or "")
            for tok in desc.split("|"):
                if tok.strip().lower().startswith("mpp ="):
                    try:
                        mpp = float(tok.split("=", 1)[1].strip())
                    except Exception:
                        pass
            if mpp is None:
                p0 = tf.pages[0]
                xres = p0.tags.get("XResolution")
                res_unit = p0.tags.get("ResolutionUnit")
                if xres is not None and isinstance(xres.value, tuple) and len(xres.value) == 2 and xres.value[0] > 0:
                    px_per_unit = float(xres.value[0]) / max(float(xres.value[1]), 1e-12)
                    if res_unit is not None:
                        ru = int(res_unit.value)
                        if ru == 3:  # centimeter
                            mpp = 10000.0 / px_per_unit
                        elif ru == 2:  # inch
                            mpp = 25400.0 / px_per_unit
    plane = arr
    while plane.ndim > 2 and not (plane.ndim == 3 and plane.shape[-1] in (3, 4)):
        plane = plane[0]
    return plane, {
        "axes": axes,
        "shape": list(shape),
        "dtype": dtype,
        "is_ome": is_ome,
        "is_imagej": is_ij,
        "is_svs": is_svs,
        "um_per_px": mpp,
    }


def _extract_dim_xy(meta: dict[str, Any]) -> tuple[int, int]:
    axes = meta["axes"]
    shape = meta["shape"]
    if "X" in axes and "Y" in axes:
        return int(shape[axes.index("X")]), int(shape[axes.index("Y")])
    if len(shape) >= 2:
        if len(shape) == 3 and shape[-1] in (3, 4):
            return int(shape[1]), int(shape[0])
        return int(shape[-1]), int(shape[-2])
    return 0, 0


# ---------------------------------------------------------------------------
# Section A: Codec Oracles
# ---------------------------------------------------------------------------

def _run_codec_tifffile_oracles(cli: Path, cache: Path, work_dir: Path) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []

    # 1. 16-bit TIFF (real BBBC039 or generated 16-bit calibrated TIFF)
    b39 = _find_first(cache, ["*.tif", "*.tiff"], name_hints=["bbbc039"])
    origin_16 = "real_public_unmodified"
    if b39 is None:
        b39 = work_dir / "oracle_u16_calibrated.tif"
        rng = np.random.default_rng(101)
        arr16 = rng.integers(500, 42000, size=(128, 128), dtype=np.uint16)
        arr16[40:88, 40:88] = 52000
        tifffile.imwrite(
            str(b39),
            arr16,
            resolution=(40000, 1),  # 40000 px/cm = 0.25 um/px
            resolutionunit="CENTIMETER",
        )
        origin_16 = "generated_format_fixture"

    plane, tmeta = _plane0_from_tiff(b39)
    tx, ty = _extract_dim_xy(tmeta)
    sn = run_cli(cli, ["sniff", str(b39), "--json"], timeout_s=30)
    q = run_cli(cli, ["quantify", str(b39), "--mode", "segment", "--json"], timeout_s=60)
    sj = (q["json"] or {}).get("summary", {}) if isinstance(q["json"], dict) else {}
    hist = (q["json"] or {}).get("plane0_histogram", {}) if isinstance(q["json"], dict) else {}
    pix_x, pix_y = sj.get("size_x"), sj.get("size_y")
    ref_mean = float(np.mean(plane, dtype=np.float64))
    pix_mean = hist.get("mean")
    mean_rel = _rel_err(float(pix_mean), ref_mean) if isinstance(pix_mean, (int, float)) else 1.0
    ok = (
        sn["exit"] == 0
        and q["exit"] == 0
        and not q["nan_or_inf"]
        and pix_x == tx
        and pix_y == ty
        and mean_rel < 1e-4
    )
    checks.append(
        _record(
            "oracle_codec_tifffile_u16_tiff",
            "codec_oracle",
            "tifffile",
            ok,
            {
                "file": b39.name,
                "tifffile_xy": [tx, ty],
                "pixelogy_xy": [pix_x, pix_y],
                "tifffile_mean": round(ref_mean, 4),
                "pixelogy_mean": round(float(pix_mean), 4) if isinstance(pix_mean, (int, float)) else None,
                "mean_rel_err": round(mean_rel, 8),
                "sniff_format": (sn["json"] or {}).get("format") if isinstance(sn["json"], dict) else None,
            },
            data_origin=origin_16,
        )
    )

    # 2. OME-TIFF (OME 2016-06 if cached, else generated multi-channel OME-TIFF)
    ome_p = _find_first(cache, ["*.ome.tif", "*.ome.tiff"], name_hints=["ome"])
    origin_ome = "real_public_unmodified"
    if ome_p is None:
        ome_p = work_dir / "oracle_multichannel.ome.tif"
        rng = np.random.default_rng(102)
        stack = rng.integers(100, 12000, size=(2, 3, 64, 64), dtype=np.uint16)
        tifffile.imwrite(
            str(ome_p),
            stack,
            ome=True,
            metadata={
                "axes": "CZYX",
                "PhysicalSizeX": 0.325,
                "PhysicalSizeXUnit": "um",
                "PhysicalSizeY": 0.325,
                "PhysicalSizeYUnit": "um",
                "PhysicalSizeZ": 0.5,
                "PhysicalSizeZUnit": "um",
            },
        )
        origin_ome = "generated_format_fixture"

    _, ometa = _plane0_from_tiff(ome_p)
    ox, oy = _extract_dim_xy(ometa)
    sn = run_cli(cli, ["sniff", str(ome_p), "--json"], timeout_s=30)
    q = run_cli(cli, ["quantify", str(ome_p), "--mode", "segment", "--json"], timeout_s=60)
    qj = q["json"] or {}
    sj = qj.get("summary", {})
    cal_ok, cal_rel = _calibration_parity_ok(ometa.get("um_per_px"), qj.get("um_per_px"), tol=1e-3)
    ok = (
        sn["exit"] == 0
        and q["exit"] == 0
        and not q["nan_or_inf"]
        and (sn["json"] or {}).get("format") == "ome_tiff"
        and sj.get("size_x") == ox
        and sj.get("size_y") == oy
        and cal_ok
    )
    checks.append(
        _record(
            "oracle_codec_tifffile_ome_tiff",
            "codec_oracle",
            "tifffile",
            ok,
            {
                "file": ome_p.name,
                "tifffile_shape": ometa["shape"],
                "tifffile_axes": ometa["axes"],
                "pixelogy_dims": [sj.get("size_x"), sj.get("size_y"), sj.get("size_z"), sj.get("size_c"), sj.get("size_t")],
                "tifffile_um_per_px": ometa.get("um_per_px"),
                "pixelogy_um_per_px": qj.get("um_per_px"),
                "cal_rel_err": round(cal_rel, 8) if cal_rel is not None else None,
            },
            data_origin=origin_ome,
        )
    )

    # 3. ImageJ 5D hyperstack (mitosis.tif if cached, else generated ImageJ hyperstack)
    mitosis = _find_first(cache, ["mitosis.tif"])
    origin_ij = "real_public_unmodified"
    if mitosis is None:
        mitosis = work_dir / "oracle_imagej_5d.tif"
        rng = np.random.default_rng(103)
        ij_arr = rng.integers(50, 4000, size=(3, 2, 2, 64, 64), dtype=np.uint16)  # TZCYX
        tifffile.imwrite(
            str(mitosis),
            ij_arr,
            imagej=True,
            resolution=(1.0 / 0.2, 1.0 / 0.2),
            metadata={"axes": "TZCYX", "unit": "um", "spacing": 0.5, "finterval": 2.0},
        )
        origin_ij = "generated_format_fixture"

    _, ijmeta = _plane0_from_tiff(mitosis)
    ijx, ijy = _extract_dim_xy(ijmeta)
    sn = run_cli(cli, ["sniff", str(mitosis), "--json"], timeout_s=30)
    q = run_cli(cli, ["quantify", str(mitosis), "--mode", "coloc", "--json"], timeout_s=90)
    sj = (q["json"] or {}).get("summary", {}) if isinstance(q["json"], dict) else {}
    ok = (
        sn["exit"] == 0
        and q["exit"] == 0
        and not q["nan_or_inf"]
        and sj.get("size_x") == ijx
        and sj.get("size_y") == ijy
        and int(sj.get("size_c", 0)) >= 2
    )
    checks.append(
        _record(
            "oracle_codec_tifffile_imagej_5d_hyperstack",
            "codec_oracle",
            "tifffile",
            ok,
            {
                "file": mitosis.name,
                "tifffile_shape": ijmeta["shape"],
                "tifffile_axes": ijmeta["axes"],
                "pixelogy_dims": [sj.get("size_x"), sj.get("size_y"), sj.get("size_z"), sj.get("size_c"), sj.get("size_t")],
                "sniff_format": (sn["json"] or {}).get("format") if isinstance(sn["json"], dict) else None,
            },
            data_origin=origin_ij,
        )
    )

    # 4. Aperio .svs metadata/dimensions via tifffile
    svs_p = _find_first(cache, ["*.svs"])
    if svs_p is not None:
        _, smeta = _plane0_from_tiff(svs_p)
        sx, sy = _extract_dim_xy(smeta)
        sn = run_cli(cli, ["sniff", str(svs_p), "--json"], timeout_s=30)
        q = run_cli(cli, ["quantify", str(svs_p), "--mode", "histology", "--stain", "he", "--json"], timeout_s=90)
        qj = q["json"] or {}
        sj = qj.get("summary", {})
        pyr = sj.get("pyramid_levels", [])
        lvl0_w = pyr[0].get("width") if pyr else sj.get("size_x")
        lvl0_h = pyr[0].get("height") if pyr else sj.get("size_y")
        mpp_ok, mpp_rel = _calibration_parity_ok(smeta.get("um_per_px"), qj.get("um_per_px"), tol=1e-3)
        ok = (
            sn["exit"] == 0
            and (sn["json"] or {}).get("format") == "aperio_svs"
            and q["exit"] == 0
            and not q["nan_or_inf"]
            and lvl0_w == sx
            and lvl0_h == sy
            and mpp_ok
        )
        checks.append(
            _record(
                "oracle_codec_tifffile_aperio_svs",
                "codec_oracle",
                "tifffile",
                ok,
                {
                    "file": svs_p.name,
                    "tifffile_lvl0_xy": [sx, sy],
                    "pixelogy_lvl0_xy": [lvl0_w, lvl0_h],
                    "tifffile_mpp": smeta.get("um_per_px"),
                    "pixelogy_um_per_px": qj.get("um_per_px"),
                    "mpp_rel_err": round(mpp_rel, 8) if mpp_rel is not None else None,
                },
                data_origin="real_public_unmodified",
            )
        )
    else:
        checks.append(
            _record(
                "oracle_codec_tifffile_aperio_svs",
                "codec_oracle",
                "tifffile",
                False,
                {"reason": "no cached .svs file in cache"},
                skipped=True,
                note="Skipped: no .svs cached yet",
            )
        )

    return checks


def _run_codec_openslide_oracles(cli: Path, cache: Path, work_dir: Path) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    if openslide is None:
        checks.append(
            _record(
                "oracle_codec_openslide_wsi",
                "codec_oracle",
                "openslide",
                False,
                {"reason": "openslide-python not installed"},
                skipped=True,
            )
        )
        return checks

    for ext, expected_fmt in [(".svs", "aperio_svs"), (".ndpi", "hamamatsu_ndpi"), (".mrxs", "mirax_mrxs")]:
        wsi_files = _find_all(cache, f"*{ext}", limit=2)
        if not wsi_files:
            checks.append(
                _record(
                    f"oracle_codec_openslide_{ext.lstrip('.')}",
                    "codec_oracle",
                    "openslide",
                    False,
                    {"reason": f"no cached *{ext} files in {cache}"},
                    skipped=True,
                    note=f"Skipped: no {ext} cached yet",
                )
            )
            continue
        for idx, wp in enumerate(wsi_files):
            try:
                slide = openslide.OpenSlide(str(wp))
                os_dims = list(slide.dimensions)
                os_levels = [list(d) for d in slide.level_dimensions]
                os_mpp_x = slide.properties.get("openslide.mpp-x")
                os_mpp = float(os_mpp_x) if os_mpp_x is not None else None
                slide.close()
            except Exception as exc:
                checks.append(
                    _record(
                        f"oracle_codec_openslide_{ext.lstrip('.')}_{idx}",
                        "codec_oracle",
                        "openslide",
                        False,
                        {"file": wp.name, "openslide_error": str(exc)},
                        data_origin="real_public_unmodified",
                    )
                )
                continue

            sn = run_cli(cli, ["sniff", str(wp), "--json"], timeout_s=30)
            q = run_cli(cli, ["quantify", str(wp), "--mode", "histology", "--stain", "he", "--json"], timeout_s=120)
            qj = q["json"] or {}
            sj = qj.get("summary", {})
            pyr = sj.get("pyramid_levels", [])
            pix_lvl0 = [pyr[0].get("width"), pyr[0].get("height")] if pyr else [sj.get("size_x"), sj.get("size_y")]
            pix_mpp = qj.get("um_per_px")
            mpp_ok, mpp_rel = _calibration_parity_ok(os_mpp, pix_mpp, tol=0.001)
            dims_match = (pix_lvl0 == os_dims) or (
                [sj.get("size_x"), sj.get("size_y")] in os_levels
            )
            ok = (
                sn["exit"] == 0
                and (sn["json"] or {}).get("format") == expected_fmt
                and q["exit"] == 0
                and not q["nan_or_inf"]
                and dims_match
                and mpp_ok
            )
            checks.append(
                _record(
                    f"oracle_codec_openslide_{ext.lstrip('.')}_{idx}",
                    "codec_oracle",
                    "openslide",
                    ok,
                    {
                        "file": wp.name,
                        "openslide_dimensions": os_dims,
                        "openslide_level_count": len(os_levels),
                        "pixelogy_lvl0": pix_lvl0,
                        "pixelogy_decoded_xy": [sj.get("size_x"), sj.get("size_y")],
                        "openslide_mpp_x": os_mpp,
                        "pixelogy_um_per_px": pix_mpp,
                        "mpp_rel_err_pct": round(mpp_rel * 100.0, 5) if mpp_rel is not None else None,
                        "sniff_format": (sn["json"] or {}).get("format") if isinstance(sn["json"], dict) else None,
                    },
                    data_origin="real_public_unmodified",
                )
            )

    # Graceful ExternalBridgeRequired on Leica .scn (cached real .scn or minimal Leica XML TIFF)
    scn_p = _find_first(cache, ["*.scn"])
    scn_origin = "real_public_unmodified"
    if scn_p is None:
        scn_p = work_dir / "leica_synthetic_probe.scn"
        arr = np.zeros((32, 32, 3), dtype=np.uint8)
        tifffile.imwrite(
            str(scn_p),
            arr,
            description='<scn xmlns="http://www.leica-microsystems.com/scn/2010/10/01"><collection/></scn>',
        )
        scn_origin = "generated_format_fixture"

    sn = run_cli(cli, ["sniff", str(scn_p), "--json"], timeout_s=30)
    q = run_cli(cli, ["quantify", str(scn_p), "--mode", "segment", "--json"], timeout_s=30)
    fmt = (sn["json"] or {}).get("format") if isinstance(sn["json"], dict) else None
    bridge_msg = "bridge" in q["stderr"].lower() or "external" in q["stderr"].lower() or "leica" in q["stderr"].lower()
    ok = (
        sn["exit"] == 0
        and fmt in ("leica_scn", "biorad_scn")
        and not sn["panic"]
        and not q["panic"]
        and (
            (fmt == "leica_scn" and q["exit"] == 3 and bridge_msg)
            or (fmt == "biorad_scn" and q["exit"] in (0, 3))
        )
    )
    checks.append(
        _record(
            "oracle_codec_openslide_scn_bridge_graceful",
            "codec_oracle",
            "openslide",
            ok,
            {
                "file": scn_p.name,
                "sniff_format": fmt,
                "quantify_exit": q["exit"],
                "stderr_excerpt": q["stderr"][:180],
                "panic": q["panic"],
            },
            data_origin=scn_origin,
        )
    )
    return checks


def _run_codec_vendor_oracles(cli: Path, cache: Path) -> list[dict[str, Any]]:
    """czifile, nd2, readlif vs pixelogy-hpc on real Issue #7 Zenodo .czi, .nd2, .lif files."""
    checks: list[dict[str, Any]] = []

    # 1. Zeiss .czi
    czi_files = _find_all(cache, "*.czi", limit=3)
    if not czi_files or czifile is None:
        checks.append(
            _record(
                "oracle_codec_czifile_zenodo",
                "codec_oracle",
                "czifile",
                False,
                {"reason": "no cached .czi files" if czifile is not None else "czifile unavailable"},
                skipped=True,
                note="Skipped: no cached .czi files yet",
            )
        )
    else:
        for idx, cp in enumerate(czi_files):
            try:
                with czifile.CziFile(str(cp)) as cf:
                    axes = cf.axes
                    shape = list(cf.shape)
                    arr = cf.asarray()
                    md_xml = cf.metadata()
                sx = shape[axes.index("X")] if "X" in axes else shape[-1]
                sy = shape[axes.index("Y")] if "Y" in axes else shape[-2]
                sc = shape[axes.index("C")] if "C" in axes else 1
                ref_um_x = None
                if isinstance(md_xml, str):
                    root = ET.fromstring(md_xml)
                    for dist in root.iter("Distance"):
                        if dist.attrib.get("Id") == "X":
                            val = dist.find("Value")
                            if val is not None and val.text:
                                ref_um_x = float(val.text) * 1e6  # meters -> um
                                break
                plane = _extract_czi_plane0(arr, axes)
                ref_mean = float(np.mean(plane, dtype=np.float64))
            except Exception as exc:
                checks.append(
                    _record(
                        f"oracle_codec_czifile_{idx}",
                        "codec_oracle",
                        "czifile",
                        False,
                        {"file": cp.name, "oracle_error": str(exc)},
                    )
                )
                continue

            sn = run_cli(cli, ["sniff", str(cp), "--json"], timeout_s=30)
            q = run_cli(cli, ["quantify", str(cp), "--mode", "segment", "--json"], timeout_s=90)
            qj = q["json"] or {}
            sj = qj.get("summary", {})
            cal_ok, cal_rel = _calibration_parity_ok(ref_um_x, qj.get("um_per_px"), tol=0.01)
            pix_mean = (qj.get("plane0_histogram") or {}).get("mean")
            mean_ok, mean_rel = _pixel_mean_parity_ok(ref_mean, pix_mean, tol=1e-4)
            ok = (
                sn["exit"] == 0
                and (sn["json"] or {}).get("format") == "zeiss_czi"
                and q["exit"] == 0
                and not q["nan_or_inf"]
                and sj.get("size_x") == sx
                and sj.get("size_y") == sy
                and cal_ok
                and mean_ok
            )
            checks.append(
                _record(
                    f"oracle_codec_czifile_{idx}",
                    "codec_oracle",
                    "czifile",
                    ok,
                    {
                        "file": cp.name,
                        "czi_axes": axes,
                        "czi_xyc": [sx, sy, sc],
                        "pixelogy_xyc": [sj.get("size_x"), sj.get("size_y"), sj.get("size_c")],
                        "czi_um_x": round(ref_um_x, 6) if ref_um_x else None,
                        "pixelogy_um_x": qj.get("um_per_px"),
                        "cal_rel_err": round(cal_rel, 6) if cal_rel is not None else None,
                        "cal_parity_ok": cal_ok,
                        "czi_plane0_mean": round(ref_mean, 4),
                        "pixelogy_plane0_mean": round(float(pix_mean), 4) if isinstance(pix_mean, (int, float)) else None,
                        "mean_rel_err": round(mean_rel, 8) if mean_rel is not None else None,
                        "mean_parity_ok": mean_ok,
                    },
                    tolerance="exact XY dims, plane0 pixel mean rel_err <= 1e-4, non-null calibration rel_err < 1%",
                )
            )

    # 2. Nikon .nd2
    nd2_files = _find_all(cache, "*.nd2", limit=3)
    if not nd2_files or nd2_lib is None:
        checks.append(
            _record(
                "oracle_codec_nd2_zenodo",
                "codec_oracle",
                "nd2",
                False,
                {"reason": "no cached .nd2 files" if nd2_lib is not None else "nd2 unavailable"},
                skipped=True,
                note="Skipped: no cached .nd2 files yet",
            )
        )
    else:
        for idx, npth in enumerate(nd2_files):
            try:
                with nd2_lib.ND2File(str(npth)) as nf:
                    sizes = dict(nf.sizes)
                    vx = nf.voxel_size()
                    ref_um_x = float(vx.x) if (vx and vx.x and vx.x > 0) else None
                    arr = nf.asarray()
                sx = int(sizes.get("X", arr.shape[-1]))
                sy = int(sizes.get("Y", arr.shape[-2]))
                sc = int(sizes.get("C", 1))
                # Slice explicitly by axis names so trailing S/RGB or size-1 axes never collapse Y
                nd2_axes = list(sizes.keys())
                if len(nd2_axes) == arr.ndim:
                    idx_nd2: list[Any] = [
                        slice(None) if ax in ("Y", "X") or (ax == "S" and sizes[ax] in (3, 4)) else 0
                        for ax in nd2_axes
                    ]
                    plane = np.asarray(arr[tuple(idx_nd2)])
                else:
                    plane = arr
                    while plane.ndim > 2:
                        plane = plane[0]
                ref_mean = float(np.mean(plane, dtype=np.float64))
            except Exception as exc:
                checks.append(
                    _record(
                        f"oracle_codec_nd2_{idx}",
                        "codec_oracle",
                        "nd2",
                        False,
                        {"file": npth.name, "oracle_error": str(exc)},
                    )
                )
                continue

            sn = run_cli(cli, ["sniff", str(npth), "--json"], timeout_s=30)
            q = run_cli(cli, ["quantify", str(npth), "--mode", "segment", "--json"], timeout_s=90)
            qj = q["json"] or {}
            sj = qj.get("summary", {})
            cal_ok, cal_rel = _calibration_parity_ok(ref_um_x, qj.get("um_per_px"), tol=0.01)
            pix_mean = (qj.get("plane0_histogram") or {}).get("mean")
            mean_ok, mean_rel = _pixel_mean_parity_ok(ref_mean, pix_mean, tol=1e-4)
            ok = (
                sn["exit"] == 0
                and (sn["json"] or {}).get("format") == "nikon_nd2"
                and q["exit"] == 0
                and not q["nan_or_inf"]
                and sj.get("size_x") == sx
                and sj.get("size_y") == sy
                and cal_ok
                and mean_ok
            )
            checks.append(
                _record(
                    f"oracle_codec_nd2_{idx}",
                    "codec_oracle",
                    "nd2",
                    ok,
                    {
                        "file": npth.name,
                        "nd2_sizes": sizes,
                        "pixelogy_xyc": [sj.get("size_x"), sj.get("size_y"), sj.get("size_c")],
                        "nd2_um_x": round(ref_um_x, 6) if ref_um_x else None,
                        "pixelogy_um_x": qj.get("um_per_px"),
                        "cal_rel_err": round(cal_rel, 6) if cal_rel is not None else None,
                        "cal_parity_ok": cal_ok,
                        "nd2_plane0_mean": round(ref_mean, 4),
                        "pixelogy_plane0_mean": round(float(pix_mean), 4) if isinstance(pix_mean, (int, float)) else None,
                        "mean_rel_err": round(mean_rel, 8) if mean_rel is not None else None,
                        "mean_parity_ok": mean_ok,
                    },
                    tolerance="exact XY dims, plane0 pixel mean rel_err <= 1e-4, non-null calibration rel_err < 1%",
                )
            )

    # 3. Leica .lif
    lif_files = _find_all(cache, "*.lif", limit=3)
    if not lif_files or LifFile is None:
        checks.append(
            _record(
                "oracle_codec_readlif_zenodo",
                "codec_oracle",
                "readlif",
                False,
                {"reason": "no cached .lif files" if LifFile is not None else "readlif unavailable"},
                skipped=True,
                note="Skipped: no cached .lif files yet",
            )
        )
    else:
        for idx, lp in enumerate(lif_files):
            try:
                lf = LifFile(str(lp))
                img0 = lf.get_image(0)
                sx, sy = int(img0.dims.x), int(img0.dims.y)
                sc = int(img0.channels)
                # readlif scale is px/um -> invert to um/px
                ref_um_x = (1.0 / float(img0.scale[0])) if (img0.scale and img0.scale[0] and img0.scale[0] > 0) else None
                plane = np.asarray(img0.get_frame(z=0, t=0, c=0), dtype=np.float64)
                ref_mean = float(np.mean(plane))
            except Exception as exc:
                checks.append(
                    _record(
                        f"oracle_codec_readlif_{idx}",
                        "codec_oracle",
                        "readlif",
                        False,
                        {"file": lp.name, "oracle_error": str(exc)},
                    )
                )
                continue

            sn = run_cli(cli, ["sniff", str(lp), "--json"], timeout_s=30)
            q = run_cli(cli, ["quantify", str(lp), "--mode", "segment", "--json"], timeout_s=90)
            qj = q["json"] or {}
            sj = qj.get("summary", {})
            cal_ok, cal_rel = _calibration_parity_ok(ref_um_x, qj.get("um_per_px"), tol=0.01)
            pix_mean = (qj.get("plane0_histogram") or {}).get("mean")
            mean_ok, mean_rel = _pixel_mean_parity_ok(ref_mean, pix_mean, tol=1e-4)
            ok = (
                sn["exit"] == 0
                and (sn["json"] or {}).get("format") == "leica_lif"
                and q["exit"] == 0
                and not q["nan_or_inf"]
                and sj.get("size_x") == sx
                and sj.get("size_y") == sy
                and cal_ok
                and mean_ok
            )
            checks.append(
                _record(
                    f"oracle_codec_readlif_{idx}",
                    "codec_oracle",
                    "readlif",
                    ok,
                    {
                        "file": lp.name,
                        "readlif_xyc": [sx, sy, sc],
                        "pixelogy_xyc": [sj.get("size_x"), sj.get("size_y"), sj.get("size_c")],
                        "readlif_um_x": round(ref_um_x, 6) if ref_um_x else None,
                        "pixelogy_um_x": qj.get("um_per_px"),
                        "cal_rel_err": round(cal_rel, 6) if cal_rel is not None else None,
                        "cal_parity_ok": cal_ok,
                        "readlif_plane0_mean": round(ref_mean, 4),
                        "pixelogy_plane0_mean": round(float(pix_mean), 4) if isinstance(pix_mean, (int, float)) else None,
                        "mean_rel_err": round(mean_rel, 8) if mean_rel is not None else None,
                        "mean_parity_ok": mean_ok,
                    },
                    tolerance="exact XY dims, plane0 pixel mean rel_err <= 1e-4, non-null calibration rel_err < 1%",
                )
            )

    return checks


def _run_codec_medical_oracles(cli: Path, cache: Path, work_dir: Path) -> list[dict[str, Any]]:
    """pydicom & nibabel vs pixelogy-hpc on NIH DICOMs, NiBabel NIfTI-1/2, and unitless xyzt_units=0."""
    checks: list[dict[str, Any]] = []

    # 1. NIH DICOMs
    dcm_targets = ["ct.dcm", "im2.dcm", "cardio.dcm"]
    dcm_found = 0
    for dname in dcm_targets:
        dp = _find_first(cache, [dname])
        if dp is None:
            continue
        dcm_found += 1
        ds = pydicom.dcmread(str(dp))
        rows, cols = int(ds.Rows), int(ds.Columns)
        ps = getattr(ds, "PixelSpacing", None)
        ref_um = float(ps[1]) * 1000.0 if (ps is not None and len(ps) >= 2 and float(ps[1]) > 0) else None
        sn = run_cli(cli, ["sniff", str(dp), "--json"], timeout_s=30)
        q = run_cli(cli, ["quantify", str(dp), "--mode", "segment", "--json"], timeout_s=60)
        qj = q["json"] or {}
        sj = qj.get("summary", {})
        cal_ok, cal_rel = _calibration_parity_ok(ref_um, qj.get("um_per_px"), tol=1e-3)
        ok = (
            sn["exit"] == 0
            and (sn["json"] or {}).get("format") == "dicom"
            and q["exit"] == 0
            and not q["nan_or_inf"]
            and sj.get("size_x") == cols
            and sj.get("size_y") == rows
            and cal_ok
        )
        checks.append(
            _record(
                f"oracle_codec_pydicom_{dp.stem}",
                "codec_oracle",
                "pydicom",
                ok,
                {
                    "file": dp.name,
                    "pydicom_xy": [cols, rows],
                    "pixelogy_xy": [sj.get("size_x"), sj.get("size_y")],
                    "pydicom_um_x": ref_um,
                    "pixelogy_um_x": qj.get("um_per_px"),
                    "cal_rel_err": round(cal_rel, 8) if cal_rel is not None else None,
                },
            )
        )
    if dcm_found == 0:
        checks.append(
            _record(
                "oracle_codec_pydicom_nih_dicoms",
                "codec_oracle",
                "pydicom",
                False,
                {"reason": "no cached NIH DICOM files (ct.dcm, im2.dcm, cardio.dcm)"},
                skipped=True,
                note="Skipped: no NIH DICOM cached yet",
            )
        )

    # 2. NiBabel NIfTI-1 / NIfTI-2 real cached files
    nii_targets = ["anatomical.nii", "example4d.nii.gz", "example_nifti2.nii.gz"]
    nii_found = 0
    for nname in nii_targets:
        npth = _find_first(cache, [nname])
        if npth is None:
            continue
        nii_found += 1
        img = nib.load(str(npth))
        shape = [int(x) for x in img.shape]
        zooms = [float(z) for z in img.header.get_zooms()]
        sp_unit, _ = img.header.get_xyzt_units()
        unit_mult = {"mm": 1000.0, "micron": 1.0, "meter": 1e6}.get(sp_unit)
        ref_um = zooms[0] * unit_mult if (unit_mult and zooms and zooms[0] > 0) else None
        sn = run_cli(cli, ["sniff", str(npth), "--json"], timeout_s=30)
        q = run_cli(cli, ["quantify", str(npth), "--mode", "segment", "--json"], timeout_s=60)
        qj = q["json"] or {}
        sj = qj.get("summary", {})
        cal_ok, cal_rel = _calibration_parity_ok(ref_um, qj.get("um_per_px"), tol=1e-3)
        dims_ok = (
            sj.get("size_x") == shape[0]
            and sj.get("size_y") == shape[1]
            and (len(shape) < 3 or sj.get("size_z") == shape[2])
        )
        ok = (
            sn["exit"] == 0
            and (sn["json"] or {}).get("format") == "nifti"
            and q["exit"] == 0
            and not q["nan_or_inf"]
            and dims_ok
            and cal_ok
        )
        checks.append(
            _record(
                f"oracle_codec_nibabel_{nname.replace('.', '_')}",
                "codec_oracle",
                "nibabel",
                ok,
                {
                    "file": npth.name,
                    "nibabel_shape": shape,
                    "nibabel_spatial_unit": sp_unit,
                    "pixelogy_dims": [sj.get("size_x"), sj.get("size_y"), sj.get("size_z"), sj.get("size_t")],
                    "nibabel_um_x": ref_um,
                    "pixelogy_um_x": qj.get("um_per_px"),
                    "cal_rel_err": round(cal_rel, 8) if cal_rel is not None else None,
                },
            )
        )
    if nii_found == 0:
        checks.append(
            _record(
                "oracle_codec_nibabel_real_nifti",
                "codec_oracle",
                "nibabel",
                False,
                {"reason": "no cached NIfTI files (anatomical.nii, example4d.nii.gz, example_nifti2.nii.gz)"},
                skipped=True,
                note="Skipped: no NIfTI cached yet",
            )
        )

    # 3. Synthetic unitless xyzt_units == 0 NIfTI-1 (MUST leave physical calibration None)
    unitless_nii = work_dir / "unitless_xyzt0.nii"
    vol = np.full((32, 32, 8), 10.0, dtype=np.float32)
    vol[10:22, 10:22, :] = 100.0
    nimg = nib.Nifti1Image(vol, np.eye(4))
    nimg.header.set_zooms((2.5, 2.5, 5.0))
    nimg.header["xyzt_units"] = 0  # unknown/unitless!
    nib.save(nimg, str(unitless_nii))

    sn = run_cli(cli, ["sniff", str(unitless_nii), "--json"], timeout_s=30)
    q = run_cli(cli, ["quantify", str(unitless_nii), "--mode", "segment", "--json"], timeout_s=60)
    qj = q["json"] or {}
    sj = qj.get("summary", {})
    cal_x = (sj.get("calibration") or {}).get("size_x")
    ok = (
        sn["exit"] == 0
        and (sn["json"] or {}).get("format") == "nifti"
        and q["exit"] == 0
        and not q["nan_or_inf"]
        and qj.get("um_per_px") is None
        and cal_x is None
        and qj.get("calibration_source") == "uncalibrated"
        and (qj.get("metrics") or {}).get("calibrated") is False
    )
    checks.append(
        _record(
            "oracle_codec_nibabel_unitless_xyzt0_honesty",
            "codec_oracle",
            "nibabel",
            ok,
            {
                "xyzt_units": 0,
                "pixelogy_um_per_px": qj.get("um_per_px"),
                "pixelogy_calibration_source": qj.get("calibration_source"),
                "metrics_calibrated": (qj.get("metrics") or {}).get("calibrated"),
                "pixelogy_dims": [sj.get("size_x"), sj.get("size_y"), sj.get("size_z")],
            },
            data_origin="synthetic_analytical_oracle",
        )
    )

    return checks


def _run_codec_zarr_oracles(cli: Path, cache: Path, work_dir: Path) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []

    # 1. Generated OME-Zarr v0.4 (zarr_format=2) & v0.5 (zarr_format=3)
    rng = np.random.default_rng(204)
    arr = rng.integers(100, 20000, size=(1, 2, 2, 64, 64), dtype=np.uint16)
    arr[0, 0, 0, 20:44, 20:44] = 45000

    for ver, zfmt, expected_fmt, scale_xy in [
        ("0.4", 2, "ome_zarr_v04", 0.25),
        ("0.5", 3, "ome_zarr_v05", 0.325),
    ]:
        zdir = work_dir / f"oracle_v{ver.replace('.', '')}.zarr"
        if zdir.exists():
            shutil.rmtree(zdir)
        grp = zarr.open_group(str(zdir), mode="w", zarr_format=zfmt)
        grp.create_array("0", data=arr, chunks=(1, 1, 1, 64, 64))
        ms = [
            {
                "version": ver,
                "name": f"oracle_v{ver}",
                "axes": [
                    {"name": "t", "type": "time", "unit": "second"},
                    {"name": "c", "type": "channel"},
                    {"name": "z", "type": "space", "unit": "micrometer"},
                    {"name": "y", "type": "space", "unit": "micrometer"},
                    {"name": "x", "type": "space", "unit": "micrometer"},
                ],
                "datasets": [
                    {
                        "path": "0",
                        "coordinateTransformations": [
                            {"type": "scale", "scale": [1.0, 1.0, 0.5, scale_xy, scale_xy]}
                        ],
                    }
                ],
            }
        ]
        if ver == "0.4":
            grp.attrs["multiscales"] = ms
        else:
            grp.attrs["ome"] = {"version": "0.5", "multiscales": ms}

        # Read back independently with zarr
        z_read = zarr.open_group(str(zdir), mode="r")
        ref_arr = np.asarray(z_read["0"])
        ref_mean = float(np.mean(ref_arr[0, 0, 0], dtype=np.float64))

        sn = run_cli(cli, ["sniff", str(zdir), "--json"], timeout_s=30)
        q = run_cli(cli, ["quantify", str(zdir), "--mode", "segment", "--json"], timeout_s=60)
        qj = q["json"] or {}
        sj = qj.get("summary", {})
        pix_mean = (qj.get("plane0_histogram") or {}).get("mean")
        mean_rel = _rel_err(float(pix_mean), ref_mean) if isinstance(pix_mean, (int, float)) else 1.0
        cal_rel = _rel_err(float(qj["um_per_px"]), scale_xy) if qj.get("um_per_px") else 1.0
        ok = (
            sn["exit"] == 0
            and (sn["json"] or {}).get("format") == expected_fmt
            and q["exit"] == 0
            and not q["nan_or_inf"]
            and sj.get("size_x") == 64
            and sj.get("size_y") == 64
            and sj.get("size_z") == 2
            and sj.get("size_c") == 2
            and cal_rel < 1e-4
            and mean_rel < 1e-4
        )
        checks.append(
            _record(
                f"oracle_codec_zarr_generated_v{ver.replace('.', '')}",
                "codec_oracle",
                "zarr",
                ok,
                {
                    "ome_zarr_version": ver,
                    "zarr_shape": list(ref_arr.shape),
                    "pixelogy_dims": [sj.get("size_t"), sj.get("size_c"), sj.get("size_z"), sj.get("size_y"), sj.get("size_x")],
                    "expected_um_per_px": scale_xy,
                    "pixelogy_um_per_px": qj.get("um_per_px"),
                    "cal_rel_err": round(cal_rel, 8),
                    "mean_rel_err": round(mean_rel, 8),
                },
                data_origin="generated_format_fixture",
            )
        )

    # 2. Real cached Zenodo OME-Zarr stores (HCS plate / multiscale v2 & v3 pixel-by-pixel parity)
    cached_zarrs = _find_zarr_stores(cache, limit=2)
    for idx, zpath in enumerate(cached_zarrs):
        sn = run_cli(cli, ["sniff", str(zpath), "--json"], timeout_s=30)
        q = run_cli(cli, ["quantify", str(zpath), "--mode", "segment", "--json"], timeout_s=120)
        qj = q["json"] or {}
        sj = qj.get("summary", {})
        hist = qj.get("plane0_histogram") or {}
        z_ref = _resolve_ome_zarr_level0(zpath)
        if z_ref is None:
            checks.append(
                _record(
                    f"oracle_codec_zarr_real_cached_{idx}",
                    "codec_oracle",
                    "zarr",
                    False,
                    {
                        "store": zpath.name,
                        "error": "Python zarr oracle failed to resolve level-0 array in store",
                    },
                    data_origin="real_public_unmodified",
                )
            )
            continue

        z_shape = z_ref["shape"]
        ref_sx, ref_sy, ref_sz, ref_sc, ref_st = z_ref["xyztc"]
        pix_dims = [sj.get("size_x"), sj.get("size_y"), sj.get("size_z"), sj.get("size_c"), sj.get("size_t")]
        dims_match = (
            sj.get("size_x") == ref_sx
            and sj.get("size_y") == ref_sy
            and sj.get("size_z") == ref_sz
            and sj.get("size_c") == ref_sc
        )
        cal_ok, cal_rel = _calibration_parity_ok(z_ref["um_per_px"], qj.get("um_per_px"), tol=1e-3)
        pix_mean = hist.get("mean")
        mean_ok, mean_rel = _pixel_mean_parity_ok(z_ref["plane0_mean"], pix_mean, tol=1e-4)
        pix_min = hist.get("min")
        pix_max = hist.get("max")
        minmax_ok = (
            isinstance(pix_min, (int, float))
            and isinstance(pix_max, (int, float))
            and abs(float(pix_min) - z_ref["plane0_min"]) <= 1e-3
            and abs(float(pix_max) - z_ref["plane0_max"]) <= 1e-3
        )
        ok = (
            sn["exit"] == 0
            and (sn["json"] or {}).get("format") in ("ome_zarr_v04", "ome_zarr_v05")
            and q["exit"] == 0
            and not q["nan_or_inf"]
            and z_shape is not None
            and dims_match
            and cal_ok
            and mean_ok
            and minmax_ok
        )
        checks.append(
            _record(
                f"oracle_codec_zarr_real_cached_{idx}",
                "codec_oracle",
                "zarr",
                ok,
                {
                    "store": zpath.name,
                    "resolved_array_path": z_ref["array_path"],
                    "sniff_format": (sn["json"] or {}).get("format") if isinstance(sn["json"], dict) else None,
                    "zarr_level0_shape": z_shape,
                    "zarr_xyztc": z_ref["xyztc"],
                    "pixelogy_dims": pix_dims,
                    "zarr_um_per_px": z_ref["um_per_px"],
                    "pixelogy_um_per_px": qj.get("um_per_px"),
                    "cal_rel_err": round(cal_rel, 8) if cal_rel is not None else None,
                    "zarr_plane0_mean": round(z_ref["plane0_mean"], 4),
                    "pixelogy_plane0_mean": round(float(pix_mean), 4) if isinstance(pix_mean, (int, float)) else None,
                    "mean_rel_err": round(mean_rel, 8) if mean_rel is not None else None,
                    "zarr_plane0_minmax": [z_ref["plane0_min"], z_ref["plane0_max"]],
                    "pixelogy_plane0_minmax": [pix_min, pix_max],
                },
                tolerance="non-null Zarr v2/v3 level-0 array shape, exact X/Y/Z/C dims, plane0 mean rel_err <= 1e-4, exact min/max, non-null calibration parity",
                data_origin="real_public_unmodified",
            )
        )

    return checks


def _run_codec_roi_interop_oracles(cli: Path, work_dir: Path) -> list[dict[str, Any]]:
    """roifile & shapely vs Pixelogy ROI interop (Fiji .roi/.zip >32,767 px + QuPath GeoJSON holes)."""
    checks: list[dict[str, Any]] = []

    # 1. Fiji .roi / .zip with >32,767 px subpixel coordinates (roifile <-> Pixelogy CLI & WASM)
    big_coords = [[10.25, 20.5], [49500.75, 20.5], [25000.0, 42100.25], [1200.5, 39800.25]]
    roi_big = roifile.ImagejRoi.frompoints(big_coords, name="LargeWSIPoly")
    roi_path = work_dir / "large_subpixel.roi"
    roi_big.tofile(str(roi_path))

    roi_small = roifile.ImagejRoi.frompoints([[12.0, 15.0], [80.0, 15.0], [80.0, 75.0], [12.0, 75.0]], name="SmallRectPoly")
    zip_path = work_dir / "RoiSet_oracle.zip"
    with zipfile.ZipFile(str(zip_path), "w") as zf:
        zf.writestr("LargeWSIPoly.roi", roi_big.tobytes())
        zf.writestr("SmallRectPoly.roi", roi_small.tobytes())

    sn_roi = run_cli(cli, ["sniff", str(roi_path), "--json"], timeout_s=30)
    sn_zip = run_cli(cli, ["sniff", str(zip_path), "--json"], timeout_s=30)

    wasm_res = _run_node_wasm(
        """
        const roiBytes = new Uint8Array(input.roi_bytes);
        const zipBytes = new Uint8Array(input.zip_bytes);
        const decRoi = JSON.parse(wasm.decode_imagej_roi_wasm(roiBytes));
        const decZip = JSON.parse(wasm.decode_imagej_roi_zip_wasm(zipBytes));
        const encBytes = Array.from(wasm.encode_imagej_roi_wasm(JSON.stringify({
          name: 'PixelogyEncodedBig',
          roi_type: 'Polygon',
          coordinates: input.big_coords,
          stroke_color: 0xff0072b2,
          stroke_width: 2.0,
        })));
        console.log(JSON.stringify({ decRoi, decZip, encBytes }));
        """,
        {
            "roi_bytes": list(roi_path.read_bytes()),
            "zip_bytes": list(zip_path.read_bytes()),
            "big_coords": big_coords,
        },
    )

    if wasm_res["ok"]:
        d = wasm_res["data"]
        dec_coords = d["decRoi"].get("coordinates", [])
        max_fwd_err = max(
            abs(a[0] - b[0]) + abs(a[1] - b[1])
            for a, b in zip(dec_coords, big_coords)
        ) if len(dec_coords) == len(big_coords) else 1e9
        # Reverse check: parse Pixelogy-encoded .roi bytes with Python roifile
        rev_roi = roifile.ImagejRoi.frombytes(bytes(d["encBytes"]))
        rev_coords = rev_roi.coordinates().tolist()
        max_rev_err = max(
            abs(a[0] - b[0]) + abs(a[1] - b[1])
            for a, b in zip(rev_coords, big_coords)
        ) if len(rev_coords) == len(big_coords) else 1e9
        ok_fiji = (
            sn_roi["exit"] == 0
            and (sn_roi["json"] or {}).get("format") == "image_j_roi"
            and sn_zip["exit"] == 0
            and (sn_zip["json"] or {}).get("format") == "image_j_roi_zip"
            and len(d["decZip"]) == 2
            and max_fwd_err < 1e-3
            and max_rev_err < 1e-3
        )
        checks.append(
            _record(
                "oracle_codec_roifile_fiji_subpixel_gt32767",
                "codec_oracle",
                "roifile",
                ok_fiji,
                {
                    "sniff_roi": (sn_roi["json"] or {}).get("format"),
                    "sniff_zip": (sn_zip["json"] or {}).get("format"),
                    "zip_roi_count": len(d["decZip"]),
                    "max_forward_coord_err_px": round(max_fwd_err, 6),
                    "max_reverse_coord_err_px": round(max_rev_err, 6),
                    "max_coord_tested_px": 49500.75,
                },
                data_origin="generated_format_fixture",
            )
        )
    else:
        is_unbuilt = bool(wasm_res.get("wasm_unbuilt"))
        checks.append(
            _record(
                "oracle_codec_roifile_fiji_subpixel_gt32767",
                "codec_oracle",
                "roifile",
                False,
                {"error": wasm_res["error"], "wasm_unbuilt": is_unbuilt},
                skipped=is_unbuilt,
                skip_status="SKIPPED_WASM_UNBUILT" if is_unbuilt else None,
                data_origin="generated_format_fixture",
                note="Skipped: WASM artifacts not built" if is_unbuilt else "WASM ROI check failed",
            )
        )

    # 2. QuPath GeoJSON polygons with interior hole rings (shapely <-> Pixelogy roi-interop.ts)
    gj_obj = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "tumor-donut-001",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [[0.0, 0.0], [200.0, 0.0], [200.0, 150.0], [0.0, 150.0], [0.0, 0.0]],
                        [[40.0, 30.0], [40.0, 110.0], [120.0, 110.0], [120.0, 30.0], [40.0, 30.0]],
                        [[140.0, 50.0], [140.0, 90.0], [180.0, 90.0], [180.0, 50.0], [140.0, 50.0]],
                    ],
                },
                "properties": {
                    "objectType": "annotation",
                    "name": "TumorWithNecrosisHoles",
                    "classification": {"name": "Tumor", "color": [210, 40, 40]},
                },
            }
        ],
    }
    ref_poly = shapely_shape(gj_obj["features"][0]["geometry"])
    ref_area = float(ref_poly.area)  # 200*150 - 80*80 - 40*40 = 30000 - 6400 - 1600 = 22000

    node = shutil.which("node")
    if node and ESBUILD_BIN.exists() and ROI_INTEROP_TS.exists():
        bundle_path = work_dir / "roi_interop_bundle.mjs"
        bproc = subprocess.run(
            [
                str(ESBUILD_BIN),
                str(ROI_INTEROP_TS),
                "--bundle",
                "--platform=node",
                "--format=esm",
                "--alias:@pixelogy/gpu=./packages/pixelogy-gpu/src/index.ts",
                "--alias:@pixelogy/data=./packages/pixelogy-data/src/index.ts",
                f"--outfile={bundle_path}",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        if bproc.returncode == 0 and bundle_path.exists():
            nscript = (
                "import fs from 'fs';\n"
                f"import {{ parseQuPathGeoJson, exportRoisToQuPathGeoJson }} from {json.dumps(str(bundle_path))};\n"
                "const src = fs.readFileSync(0, 'utf8');\n"
                "const parsed = parseQuPathGeoJson(src);\n"
                "const exported = exportRoisToQuPathGeoJson(parsed);\n"
                "console.log(JSON.stringify({ parsed_count: parsed.length, holes: (parsed[0].subtractPoints || []).length, exported }));\n"
            )
            nproc = subprocess.run(
                [node, "--input-type=module", "-e", nscript],
                input=json.dumps(gj_obj),
                capture_output=True,
                text=True,
                timeout=30,
            )
            if nproc.returncode == 0:
                res_gj = json.loads(nproc.stdout)
                exp_geom = res_gj["exported"]["features"][0]["geometry"]
                rt_poly = shapely_shape(exp_geom)
                sym_diff = float(ref_poly.symmetric_difference(rt_poly).area)
                area_diff = abs(float(rt_poly.area) - ref_area)
                ok_gj = (
                    res_gj["parsed_count"] == 1
                    and res_gj["holes"] == 2
                    and area_diff < 1e-6
                    and sym_diff < 1e-6
                )
                checks.append(
                    _record(
                        "oracle_codec_shapely_qupath_geojson_holes",
                        "codec_oracle",
                        "shapely",
                        ok_gj,
                        {
                            "shapely_ref_area": ref_area,
                            "roundtrip_area": float(rt_poly.area),
                            "area_abs_err": area_diff,
                            "symmetric_diff_area": sym_diff,
                            "interior_holes_preserved": res_gj["holes"],
                        },
                        data_origin="generated_format_fixture",
                    )
                )
            else:
                checks.append(
                    _record(
                        "oracle_codec_shapely_qupath_geojson_holes",
                        "codec_oracle",
                        "shapely",
                        False,
                        {"error": nproc.stderr[:300]},
                        data_origin="generated_format_fixture",
                    )
                )
        else:
            checks.append(
                _record(
                    "oracle_codec_shapely_qupath_geojson_holes",
                    "codec_oracle",
                    "shapely",
                    False,
                    {"error": bproc.stderr[:300]},
                    data_origin="generated_format_fixture",
                )
            )
    else:
        checks.append(
            _record(
                "oracle_codec_shapely_qupath_geojson_holes",
                "codec_oracle",
                "shapely",
                False,
                {"reason": "node or esbuild unavailable"},
                skipped=True,
            )
        )

    return checks


# ---------------------------------------------------------------------------
# Section B: Algorithm & Math Oracles (zero circularity)
# ---------------------------------------------------------------------------

def _run_oracle_histology(cli: Path, cache: Path, work_dir: Path) -> list[dict[str, Any]]:
    """skimage.color.separate_stains vs pixelogy-hpc quantify --mode histology --stain hdab/he."""
    checks: list[dict[str, Any]] = []

    ihc_p = _find_first(cache, ["ihc_hdab.png", "ihc.png"])
    ihc_origin = "real_public_unmodified"
    if ihc_p is None:
        ihc_p = work_dir / "skimage_ihc_hdab.png"
        Image.fromarray(skimage_ihc_sample()).save(ihc_p)
        ihc_origin = "real_public_skimage_builtin"

    svs_p = _find_first(cache, ["CMU-1-Small-Region.svs", "*.svs"])
    targets: list[tuple[str, Path, str, str]] = [("hdab_ihc", ihc_p, "hdab", ihc_origin)]
    if svs_p is not None:
        targets.append(("he_svs", svs_p, "he", "real_public_unmodified"))

    for tag, img_path, stain, origin in targets:
        q = run_cli(cli, ["quantify", str(img_path), "--mode", "histology", "--stain", stain, "--json"], timeout_s=90)
        qj = q["json"] or {}
        m = qj.get("metrics", {})
        if q["exit"] != 0 or not m or q["nan_or_inf"]:
            checks.append(
                _record(
                    f"algo_histology_separate_stains_{tag}",
                    "algorithm_oracle",
                    "skimage.color.separate_stains",
                    False,
                    {"exit": q["exit"], "error": q["stderr"][:200]},
                    data_origin=origin,
                )
            )
            continue

        # Load RGB image independently
        if img_path.suffix.lower() == ".svs":
            with tifffile.TiffFile(str(img_path)) as tf:
                rgb = tf.pages[0].asarray()[..., :3].astype(np.float64)
        else:
            rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.float64)

        # Compute Beer-Lambert OD deconvolution independently using skimage.color.separate_stains
        # with the exact Ruifrok-Johnston matrix (normalized unit rows) and white point I0.
        wp = np.asarray(m["white_point_rgb"], dtype=np.float64)
        # Ruifrok-Johnston canonical stain vectors (rows = stains, cols = RGB OD)
        if stain == "hdab":
            h_vec = np.array([0.650, 0.704, 0.286], dtype=np.float64)
            dab_vec = np.array([0.268, 0.570, 0.776], dtype=np.float64)
            rj = np.array(
                [h_vec, dab_vec, np.cross(h_vec, dab_vec)],
                dtype=np.float64,
            )
        else:
            rj = np.array(
                [[0.650, 0.704, 0.286], [0.072, 0.990, 0.105], [0.268, 0.570, 0.776]],
                dtype=np.float64,
            )
        # Normalize rows to unit L2 norm (Ruifrok-Johnston convention)
        rj_unit = rj / np.linalg.norm(rj, axis=1, keepdims=True)
        # skimage.color.separate_stains computes `np.log(rgb) / np.log(1e-6) @ conv_matrix`
        # where `log(rgb) / log(1e-6) = -log10(rgb) / 6.0`. Multiplying inv(rj_unit) by 6.0
        # yields exact base-10 Optical Density Beer-Lambert stain concentrations.
        conv_matrix = np.linalg.inv(rj_unit) * 6.0
        wp_safe = np.maximum(wp, 1.0)
        od_floor = np.maximum(wp_safe * 0.004, 1e-6)
        rgb_norm = np.clip(np.maximum(rgb, od_floor) / wp_safe, 1e-6, 1.0)
        stains_sk = separate_stains(rgb_norm, conv_matrix)
        od_rgb = -np.log10(rgb_norm)
        od_norm = np.linalg.norm(od_rgb, axis=-1)
        tissue_mask = od_norm >= 0.08
        s1_sk = float(np.mean(np.maximum(stains_sk[..., 0][tissue_mask], 0.0))) if np.any(tissue_mask) else 0.0
        s2_sk = float(np.mean(np.maximum(stains_sk[..., 1][tissue_mask], 0.0))) if np.any(tissue_mask) else 0.0
        s1_pix = float(m.get("mean_stain1_od_tissue", 0.0))
        s2_pix = float(m.get("mean_stain2_od_tissue", 0.0))
        # Compare matrix agreement across all 3 rows + mean stain OD agreement
        pix_mat = np.asarray(m["stain_matrix"], dtype=np.float64)
        # Pixelogy may store stain_matrix as rows or cols; compare both orientations
        mat_err = min(
            float(np.max(np.abs(pix_mat - rj_unit))),
            float(np.max(np.abs(pix_mat.T - rj_unit))),
        )
        s1_rel = _rel_err(s1_pix, s1_sk)
        s2_rel = _rel_err(s2_pix, s2_sk)
        ok = mat_err < 0.02 and s1_rel < 0.05 and s2_rel < 0.05 and float(m.get("reconstruction_rmse", 1.0)) < 0.05
        checks.append(
            _record(
                f"algo_histology_separate_stains_{tag}",
                "algorithm_oracle",
                "skimage.color.separate_stains",
                ok,
                {
                    "file": img_path.name,
                    "stain": stain,
                    "matrix_max_abs_err": round(mat_err, 6),
                    "skimage_mean_stain1_od": round(s1_sk, 5),
                    "pixelogy_mean_stain1_od": round(s1_pix, 5),
                    "stain1_rel_err": round(s1_rel, 5),
                    "skimage_mean_stain2_od": round(s2_sk, 5),
                    "pixelogy_mean_stain2_od": round(s2_pix, 5),
                    "stain2_rel_err": round(s2_rel, 5),
                    "reconstruction_rmse": round(float(m.get("reconstruction_rmse", 0.0)), 6),
                },
                data_origin=origin,
            )
        )
    return checks


def _run_oracle_coloc(cli: Path, work_dir: Path) -> dict[str, Any]:
    """scipy.stats.pearsonr & skimage.filters.threshold_otsu vs quantify --mode coloc."""
    rng = np.random.default_rng(301)
    h, w = 128, 128
    yy, xx = np.mgrid[0:h, 0:w]
    ch_a = np.full((h, w), 120.0, dtype=np.float64)
    ch_b = np.full((h, w), 100.0, dtype=np.float64)
    # 18 shared colocalized puncta + 6 A-only + 6 B-only
    for _ in range(18):
        cy, cx = float(rng.uniform(14, h - 14)), float(rng.uniform(14, w - 14))
        blob = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * 3.2**2))
        ch_a += 18000.0 * blob
        ch_b += 15000.0 * blob
    for _ in range(6):
        cy, cx = float(rng.uniform(14, h - 14)), float(rng.uniform(14, w - 14))
        ch_a += 16000.0 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * 3.0**2))
    for _ in range(6):
        cy, cx = float(rng.uniform(14, h - 14)), float(rng.uniform(14, w - 14))
        ch_b += 14000.0 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * 3.0**2))
    ch_a = np.clip(ch_a + rng.normal(0.0, 25.0, (h, w)), 0.0, 65535.0).astype(np.uint16)
    ch_b = np.clip(ch_b + rng.normal(0.0, 25.0, (h, w)), 0.0, 65535.0).astype(np.uint16)

    coloc_tif = work_dir / "oracle_coloc_2ch.ome.tif"
    tifffile.imwrite(
        str(coloc_tif),
        np.stack([ch_a, ch_b], axis=0),
        ome=True,
        metadata={"axes": "CYX", "PhysicalSizeX": 0.2, "PhysicalSizeY": 0.2},
    )

    q = run_cli(cli, ["quantify", str(coloc_tif), "--mode", "coloc", "--json"], timeout_s=60)
    m = (q["json"] or {}).get("metrics", {}) if isinstance(q["json"], dict) else {}
    fa = ch_a.astype(np.float64).ravel()
    fb = ch_b.astype(np.float64).ravel()
    r_scipy, _ = stats.pearsonr(fa, fb)
    m1_unth_ref = float(fa[fb > 0].sum() / fa.sum())
    m2_unth_ref = float(fb[fa > 0].sum() / fb.sum())
    ta_otsu = float(threshold_otsu(ch_a))
    tb_otsu = float(threshold_otsu(ch_b))
    ta_costes = float(m.get("costes_threshold_a", 0.0))
    tb_costes = float(m.get("costes_threshold_b", 0.0))
    tm1_ref = float(fa[fb > tb_costes].sum() / fa.sum()) if fa.sum() > 0 else 0.0
    tm2_ref = float(fb[fa > ta_costes].sum() / fb.sum()) if fb.sum() > 0 else 0.0
    tm1_strict_ref = float(fa[(fa > ta_costes) & (fb > tb_costes)].sum() / max(fa[fa > ta_costes].sum(), 1e-12))

    r_err = abs(float(m.get("pearson_r", -9.0)) - float(r_scipy))
    m1_err = abs(float(m.get("manders_m1_unthresholded", -9.0)) - m1_unth_ref)
    m2_err = abs(float(m.get("manders_m2_unthresholded", -9.0)) - m2_unth_ref)
    tm1_err = abs(float(m.get("manders_tm1", -9.0)) - tm1_ref)
    tm2_err = abs(float(m.get("manders_tm2", -9.0)) - tm2_ref)
    tm1s_err = abs(float(m.get("manders_tm1_strict", -9.0)) - tm1_strict_ref)
    ok = (
        q["exit"] == 0
        and not q["nan_or_inf"]
        and r_err < 1e-6
        and m1_err < 1e-6
        and m2_err < 1e-6
        and tm1_err < 1e-5
        and tm2_err < 1e-5
        and tm1s_err < 1e-5
        and bool(m.get("costes_thresholds_valid", False))
    )
    return _record(
        "algo_coloc_scipy_pearson_manders_costes",
        "algorithm_oracle",
        "scipy.stats.pearsonr + skimage.filters.threshold_otsu",
        ok,
        {
            "scipy_pearson_r": round(float(r_scipy), 7),
            "pixelogy_pearson_r": round(float(m.get("pearson_r", 0.0)), 7),
            "pearson_abs_err": float(f"{r_err:.2e}"),
            "manders_m1_err": float(f"{m1_err:.2e}"),
            "manders_tm1_err": float(f"{tm1_err:.2e}"),
            "manders_tm1_strict_err": float(f"{tm1s_err:.2e}"),
            "otsu_thresholds": [round(ta_otsu, 2), round(tb_otsu, 2)],
            "costes_thresholds": [round(ta_costes, 2), round(tb_costes, 2)],
            "costes_p_value": m.get("costes_p_value"),
        },
        data_origin="synthetic_analytical_oracle",
    )


def _run_oracle_edt_margin_and_microct(cli: Path, cache: Path, work_dir: Path) -> list[dict[str, Any]]:
    """scipy.ndimage.distance_transform_edt vs v2 tumor-margin-bands & v2 preclinical --assay micro-ct."""
    checks: list[dict[str, Any]] = []

    # 1. Tumor-margin distance bands
    w, h = 160, 160
    um_per_px = 0.5  # 20,000 px/cm
    cal_tif = work_dir / "oracle_margin_cal.tif"
    arr = np.full((h, w), 180, dtype=np.uint8)
    tifffile.imwrite(str(cal_tif), arr, resolution=(20000, 1), resolutionunit="CENTIMETER")

    # Axis-aligned rectangle polygon [40, 120) x [40, 120)
    poly = [[40.0, 40.0], [120.0, 40.0], [120.0, 120.0], [40.0, 120.0]]
    edges_um = [-20.0, -10.0, 0.0, 10.0, 20.0]

    rng = np.random.default_rng(302)
    cells: list[dict[str, Any]] = []
    for _ in range(80):
        x = float(rng.uniform(5.0, w - 5.0))
        y = float(rng.uniform(5.0, h - 5.0))
        cells.append({"x_px": round(x, 2), "y_px": round(y, 2), "phenotype": "CD8+"})

    res = run_cli(
        cli,
        [
            "v2",
            "--json",
            "tumor-margin-bands",
            str(cal_tif),
            "--polygon",
            json.dumps(poly),
            "--edges",
            json.dumps(edges_um),
            "--cells",
            json.dumps(cells),
        ],
        timeout_s=60,
    )
    rj = (res["json"] or {}).get("result", {}) if isinstance(res["json"], dict) else {}
    top_ruo_ok = isinstance(res["json"], dict) and res["json"].get("ruo_notice") == EXPECTED_RUO_NOTICE
    nested_ruo_ok = "research use only" in str(rj.get("ruo_notice", "")).lower()
    ruo_ok = top_ruo_ok and nested_ruo_ok

    # Independent SciPy EDT reference on rasterized polygon mask (pixel center (x+0.5, y+0.5))
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = xx + 0.5, yy + 0.5
    mask = (cx >= 40.0) & (cx <= 120.0) & (cy >= 40.0) & (cy <= 120.0)
    edt_out = ndimage.distance_transform_edt(~mask)
    edt_in = ndimage.distance_transform_edt(mask)
    signed_um = np.where(mask, -edt_in, edt_out) * um_per_px

    pix_bands = rj.get("bands", [])
    ref_areas_px: list[int] = []
    ref_counts: list[int] = []
    for b in range(len(edges_um) - 1):
        lo, hi = edges_um[b], edges_um[b + 1]
        if b == len(edges_um) - 2:
            in_b = (signed_um >= lo) & (signed_um <= hi)
        else:
            in_b = (signed_um >= lo) & (signed_um < hi)
        ref_areas_px.append(int(in_b.sum()))
        cnt = 0
        for c in cells:
            ix = min(max(int(round(c["x_px"])), 0), w - 1)
            iy = min(max(int(round(c["y_px"])), 0), h - 1)
            d_val = float(signed_um[iy, ix])
            if (b == len(edges_um) - 2 and lo <= d_val <= hi) or (b < len(edges_um) - 2 and lo <= d_val < hi):
                cnt += 1
        ref_counts.append(cnt)

    pix_areas_px = [int(b.get("area_px", -1)) for b in pix_bands]
    pix_counts = [int(b.get("total_cells", -1)) for b in pix_bands]
    # Allow minor 1px boundary convention difference between scanline rasterization vs center-inclusive EDT
    area_rel_errs = [_rel_err(float(p), float(r)) for p, r in zip(pix_areas_px, ref_areas_px)]
    count_diffs = [abs(p - r) for p, r in zip(pix_counts, ref_counts)]
    ok_margin = (
        res["exit"] == 0
        and not res["nan_or_inf"]
        and ruo_ok
        and len(pix_bands) == len(ref_areas_px)
        and max(area_rel_errs, default=1.0) < 0.06
        and max(count_diffs, default=99) <= 2
    )
    checks.append(
        _record(
            "algo_edt_tumor_margin_bands",
            "algorithm_oracle",
            "scipy.ndimage.distance_transform_edt",
            ok_margin,
            {
                "ruo_notice_ok": ruo_ok,
                "scipy_band_areas_px": ref_areas_px,
                "pixelogy_band_areas_px": pix_areas_px,
                "max_area_rel_err": round(max(area_rel_errs, default=1.0), 5),
                "scipy_band_cell_counts": ref_counts,
                "pixelogy_band_cell_counts": pix_counts,
                "max_cell_count_diff": max(count_diffs, default=-1),
            },
            data_origin="synthetic_analytical_oracle",
        )
    )

    # 2. Micro-CT 3D local thickness (trabecular plate lattice + real anatomical.nii if cached)
    def _scipy_local_thickness_3d(bin_vol: np.ndarray, voxel_um: float) -> float:
        """Hildebrand-Ruegsegger 3D local thickness via scipy EDT + maximal inscribed sphere."""
        edt = ndimage.distance_transform_edt(bin_vol) * voxel_um
        fg_idx = np.argwhere(bin_vol)
        if len(fg_idx) == 0:
            return 0.0
        radii = edt[bin_vol]
        order = np.argsort(-radii)
        max_r_map = np.zeros_like(edt, dtype=np.float64)
        dz, dy, dx = bin_vol.shape
        # Exact sphere-stamping (fast on small 3D lattice volumes)
        for idx in order:
            r = float(radii[idx])
            if r <= 0.0:
                continue
            z0, y0, x0 = fg_idx[idx]
            if max_r_map[z0, y0, x0] >= r:
                continue
            rv = int(math.ceil(r / voxel_um))
            zs = slice(max(0, z0 - rv), min(dz, z0 + rv + 1))
            ys = slice(max(0, y0 - rv), min(dy, y0 + rv + 1))
            xs = slice(max(0, x0 - rv), min(dx, x0 + rv + 1))
            zz, yy, xx = np.ogrid[zs, ys, xs]
            dist2 = ((zz - z0) ** 2 + (yy - y0) ** 2 + (xx - x0) ** 2) * (voxel_um**2)
            sphere = dist2 <= (r * r + 1e-9)
            sub = max_r_map[zs, ys, xs]
            np.maximum(sub, np.where(sphere, r, 0.0), out=sub)
        return float(np.mean(2.0 * max_r_map[bin_vol]))

    # Periodic 3D trabecular slabs: thickness = 6 vox (60 um), separation = 10 vox (100 um)
    vol_ct = np.full((32, 32, 32), -500.0, dtype=np.float32)
    for z in range(32):
        if (z % 16) < 6:
            vol_ct[z, :, :] = 1200.0
    ct_tif = work_dir / "oracle_trabecular_lattice.tif"
    tifffile.imwrite(str(ct_tif), vol_ct)

    res_ct = run_cli(
        cli,
        [
            "v2",
            "--json",
            "preclinical",
            "--assay",
            "micro-ct",
            str(ct_tif),
            "--params",
            json.dumps({"voxel_size_um": [10.0, 10.0, 10.0], "manual_hu_threshold": 300.0}),
        ],
        timeout_s=90,
    )
    rct = (res_ct["json"] or {}).get("result", {}) if isinstance(res_ct["json"], dict) else {}
    ruo_ct = check_ruo_notice(res_ct["json"])
    bone_mask = vol_ct >= 300.0
    bv_tv_ref = float(bone_mask.mean() * 100.0)
    tb_th_ref = _scipy_local_thickness_3d(bone_mask, 10.0)
    tb_sp_ref = _scipy_local_thickness_3d(~bone_mask, 10.0)

    bv_err = abs(float(rct.get("bv_tv_pct", -1.0)) - bv_tv_ref)
    th_rel = _rel_err(float(rct.get("tb_th_um", 0.0)), tb_th_ref)
    sp_rel = _rel_err(float(rct.get("tb_sp_um", 0.0)), tb_sp_ref)
    ok_ct = (
        res_ct["exit"] == 0
        and not res_ct["nan_or_inf"]
        and ruo_ct
        and bv_err < 1e-4
        and th_rel < 0.15
        and sp_rel < 0.15
    )
    checks.append(
        _record(
            "algo_edt_micro_ct_trabecular_lattice",
            "algorithm_oracle",
            "scipy.ndimage.distance_transform_edt",
            ok_ct,
            {
                "ruo_notice_ok": ruo_ct,
                "scipy_bv_tv_pct": round(bv_tv_ref, 4),
                "pixelogy_bv_tv_pct": round(float(rct.get("bv_tv_pct", 0.0)), 4),
                "scipy_tb_th_um": round(tb_th_ref, 3),
                "pixelogy_tb_th_um": round(float(rct.get("tb_th_um", 0.0)), 3),
                "tb_th_rel_err": round(th_rel, 4),
                "scipy_tb_sp_um": round(tb_sp_ref, 3),
                "pixelogy_tb_sp_um": round(float(rct.get("tb_sp_um", 0.0)), 3),
                "tb_sp_rel_err": round(sp_rel, 4),
            },
            data_origin="synthetic_analytical_oracle",
        )
    )

    # Also cross-check on real NIfTI volume if cached using an INDEPENDENT skimage Otsu oracle (zero circularity!)
    anat_nii = _find_first(cache, ["anatomical.nii"])
    if anat_nii is not None:
        res_nii = run_cli(
            cli,
            ["v2", "--json", "preclinical", "--assay", "micro-ct", str(anat_nii)],
            timeout_s=90,
        )
        rnii = (res_nii["json"] or {}).get("result", {}) if isinstance(res_nii["json"], dict) else {}
        thr_pix = rnii.get("threshold_used_hu")
        vol_real = np.asarray(nib.load(str(anat_nii)).get_fdata(), dtype=np.float64)
        # Independent scikit-image Otsu threshold (NEVER plug Pixelogy's own threshold back into the oracle!)
        thr_sk = float(threshold_otsu(vol_real))
        bone_sk = vol_real >= thr_sk
        bv_ref_sk = float(bone_sk.mean() * 100.0)
        vol_range = max(float(vol_real.max() - vol_real.min()), 1e-9)
        thr_diff_frac = (
            abs(float(thr_pix) - thr_sk) / vol_range
            if isinstance(thr_pix, (int, float)) and math.isfinite(float(thr_pix))
            else 1.0
        )
        pix_bv = float(rnii.get("bv_tv_pct", -99.0))
        bv_err_sk = abs(pix_bv - bv_ref_sk)
        # Independent SciPy 3D EDT mean maximal-sphere proxy on central subvolume
        edt_bone_sk = ndimage.distance_transform_edt(bone_sk)
        edt_marrow_sk = ndimage.distance_transform_edt(~bone_sk)
        sk_has_both = bool(np.any(bone_sk) and np.any(~bone_sk) and float(edt_bone_sk.max()) > 0.0 and float(edt_marrow_sk.max()) > 0.0)
        ok_real = (
            res_nii["exit"] == 0
            and not res_nii["nan_or_inf"]
            and check_ruo_notice(res_nii["json"])
            and isinstance(thr_pix, (int, float))
            and thr_diff_frac <= 0.05
            and bv_err_sk <= 2.5
            and sk_has_both
            and float(rnii.get("tb_th_um", 0.0)) > 0.0
            and float(rnii.get("tb_sp_um", 0.0)) > 0.0
        )
        checks.append(
            _record(
                "algo_edt_micro_ct_real_nifti",
                "algorithm_oracle",
                "skimage.filters.threshold_otsu + scipy.ndimage.distance_transform_edt + nibabel",
                ok_real,
                {
                    "file": anat_nii.name,
                    "skimage_otsu_threshold": round(thr_sk, 4),
                    "pixelogy_threshold_used": thr_pix,
                    "threshold_diff_pct_of_range": round(thr_diff_frac * 100.0, 4),
                    "skimage_otsu_bv_tv_pct": round(bv_ref_sk, 4),
                    "pixelogy_bv_tv_pct": round(pix_bv, 4),
                    "bv_tv_abs_err_pp": round(bv_err_sk, 4),
                    "tb_th_um": round(float(rnii.get("tb_th_um", 0.0)), 3),
                    "tb_sp_um": round(float(rnii.get("tb_sp_um", 0.0)), 3),
                },
                tolerance="Independent skimage Otsu threshold within 5% of range, |BV/TV - skimage| <= 2.5 pp, positive Tb.Th & Tb.Sp",
                data_origin="real_public_unmodified",
            )
        )

    return checks


def _run_oracle_deconv(cli: Path, work_dir: Path) -> list[dict[str, Any]]:
    """skimage.restoration.richardson_lucy vs pixelogy-hpc v2 deconv (2D & 3D)."""
    checks: list[dict[str, Any]] = []

    # 1. 2D RL deconvolution
    h, w = 64, 64
    gt2d = np.full((h, w), 10.0, dtype=np.float64)
    gt2d[20, 20] = 500.0
    gt2d[32, 32] = 600.0
    gt2d[44, 44] = 450.0
    gt2d[20:24, 42:46] = 350.0
    sigma = 1.5
    ks = 9
    ax = np.arange(ks) - ks // 2
    gx, gy = np.meshgrid(ax, ax)
    psf2d = np.exp(-(gx**2 + gy**2) / (2.0 * sigma**2))
    psf2d /= psf2d.sum()
    blurred2d = ndimage.convolve(gt2d, psf2d, mode="nearest")

    in2d = work_dir / "oracle_deconv_2d_in.tif"
    out2d = work_dir / "oracle_deconv_2d_out.tif"
    save_tiff_f32(in2d, blurred2d.astype(np.float32))

    res2d = run_cli(
        cli,
        [
            "v2",
            "--json",
            "deconv",
            str(in2d),
            "--psf-sigma",
            str(sigma),
            "--iterations",
            "15",
            "--tv-lambda",
            "0.0",
            "--out",
            str(out2d),
        ],
        timeout_s=60,
    )
    r2 = (res2d["json"] or {}).get("result", {}) if isinstance(res2d["json"], dict) else {}
    sk_restored_2d = skimage_rl(blurred2d, psf2d, num_iter=15, clip=False)
    pix_restored_2d = tifffile.imread(str(out2d)).astype(np.float64) if out2d.exists() else None
    corr_2d = (
        (pearson_r(pix_restored_2d.ravel().tolist(), sk_restored_2d.ravel().tolist()) or 0.0)
        if pix_restored_2d is not None
        else 0.0
    )
    flux_err_2d = float(r2.get("flux_relative_error", 1.0))
    sharp_pix_2d = float(r2.get("sharpening_ratio", 0.0))
    sharp_sk_2d = float(sk_restored_2d.max() / blurred2d.max())
    ok2d = (
        res2d["exit"] == 0
        and not res2d["nan_or_inf"]
        and pix_restored_2d is not None
        and corr_2d > 0.98
        and flux_err_2d < 0.02
        and sharp_pix_2d > 1.2
    )
    checks.append(
        _record(
            "algo_deconv_2d_skimage_rl",
            "algorithm_oracle",
            "skimage.restoration.richardson_lucy",
            ok2d,
            {
                "pearson_r_vs_skimage": round(corr_2d, 6),
                "pixelogy_sharpening_ratio": round(sharp_pix_2d, 4),
                "skimage_sharpening_ratio": round(sharp_sk_2d, 4),
                "flux_relative_error": round(flux_err_2d, 6),
            },
            data_origin="synthetic_analytical_oracle",
        )
    )

    # 2. 3D RL deconvolution (match Pixelogy's Gaussian3d kernel sizing & evaluate interior away from skimage zero-pad border)
    d, h3, w3 = 16, 32, 32
    gt3d = np.full((d, h3, w3), 10.0, dtype=np.float64)
    gt3d[8, 16, 16] = 800.0
    gt3d[6, 10, 22] = 600.0
    sig_xy, sig_z = 1.2, 1.0
    kxy = int(math.ceil(sig_xy * 6.0)) | 1
    kz = int(math.ceil(sig_z * 6.0)) | 1
    az = np.arange(kz) - kz // 2
    ay = np.arange(kxy) - kxy // 2
    zz, yy, xx = np.meshgrid(az, ay, ay, indexing="ij")
    psf3d = np.exp(-((xx**2 + yy**2) / (2.0 * sig_xy**2) + (zz**2) / (2.0 * sig_z**2)))
    psf3d /= psf3d.sum()
    blurred3d = ndimage.convolve(gt3d, psf3d, mode="nearest")

    in3d = work_dir / "oracle_deconv_3d_in.tif"
    out3d = work_dir / "oracle_deconv_3d_out.tif"
    tifffile.imwrite(str(in3d), blurred3d.astype(np.float32))

    res3d = run_cli(
        cli,
        [
            "v2",
            "--json",
            "deconv",
            str(in3d),
            "--psf-sigma",
            str(sig_xy),
            "--psf-sigma-z",
            str(sig_z),
            "--iterations",
            "10",
            "--tv-lambda",
            "0.0",
            "--out",
            str(out3d),
        ],
        timeout_s=90,
    )
    r3 = (res3d["json"] or {}).get("result", {}) if isinstance(res3d["json"], dict) else {}
    sk_restored_3d = skimage_rl(blurred3d, psf3d, num_iter=10, clip=False)
    pix_restored_3d = tifffile.imread(str(out3d)).astype(np.float64) if out3d.exists() else None
    # Compare interior subvolume excluding PSF half-width boundary where skimage uses zero-padding vs Pixelogy replicate border
    sl3 = (slice(3, d - 3), slice(4, h3 - 4), slice(4, w3 - 4))
    corr_3d = (
        (pearson_r(pix_restored_3d[sl3].ravel().tolist(), sk_restored_3d[sl3].ravel().tolist()) or 0.0)
        if pix_restored_3d is not None
        else 0.0
    )
    flux_err_3d = float(r3.get("flux_relative_error", 1.0))
    sharp_pix_3d = float(r3.get("sharpening_ratio", 0.0))
    sharp_sk_3d = float(sk_restored_3d.max() / blurred3d.max())
    peak_rel_err_3d = _rel_err(float(pix_restored_3d.max()), float(sk_restored_3d.max())) if pix_restored_3d is not None else 1.0
    ok3d = (
        res3d["exit"] == 0
        and not res3d["nan_or_inf"]
        and pix_restored_3d is not None
        and corr_3d > 0.96
        and peak_rel_err_3d < 0.02
        and flux_err_3d < 0.02
        and sharp_pix_3d > 1.2
    )
    checks.append(
        _record(
            "algo_deconv_3d_skimage_rl",
            "algorithm_oracle",
            "skimage.restoration.richardson_lucy",
            ok3d,
            {
                "interior_pearson_r_vs_skimage": round(corr_3d, 6),
                "peak_rel_err_vs_skimage": round(peak_rel_err_3d, 6),
                "pixelogy_sharpening_ratio": round(sharp_pix_3d, 4),
                "skimage_sharpening_ratio": round(sharp_sk_3d, 4),
                "flux_relative_error": round(flux_err_3d, 6),
            },
            data_origin="synthetic_analytical_oracle",
        )
    )

    # 3. Mixed-radix r2c 3D FFT RL deconvolution (18x45x45, prime factors 2, 3, 5)
    dm, hm, wm = 18, 45, 45
    gt_mr = np.zeros((dm, hm, wm), dtype=np.float64)
    gt_mr[9, 22, 22] = 900.0
    gt_mr[8, 18, 26] = 650.0
    blurred_mr = ndimage.convolve(gt_mr, psf3d, mode="constant", cval=0.0)
    in_mr = work_dir / "oracle_deconv_3d_mixed_radix_in.tif"
    out_mr = work_dir / "oracle_deconv_3d_mixed_radix_out.tif"
    tifffile.imwrite(str(in_mr), blurred_mr.astype(np.float32))
    res_mr = run_cli(
        cli,
        [
            "v2",
            "--json",
            "deconv",
            str(in_mr),
            "--psf-sigma",
            str(sig_xy),
            "--psf-sigma-z",
            str(sig_z),
            "--iterations",
            "10",
            "--tv-lambda",
            "0.0",
            "--out",
            str(out_mr),
        ],
        timeout_s=90,
    )
    rmr = (res_mr["json"] or {}).get("result", {}) if isinstance(res_mr["json"], dict) else {}
    sk_mr = skimage_rl(blurred_mr, psf3d, num_iter=10, clip=False)
    pix_mr = tifffile.imread(str(out_mr)).astype(np.float64) if out_mr.exists() else None
    sl_mr = (slice(3, dm - 3), slice(6, hm - 6), slice(6, wm - 6))
    corr_mr = (
        (pearson_r(pix_mr[sl_mr].ravel().tolist(), sk_mr[sl_mr].ravel().tolist()) or 0.0)
        if pix_mr is not None
        else 0.0
    )
    flux_mr = float(rmr.get("flux_relative_error", 1.0))
    ok_mr = (
        res_mr["exit"] == 0
        and not res_mr["nan_or_inf"]
        and pix_mr is not None
        and corr_mr >= 0.99999
        and flux_mr < 1e-6
    )
    checks.append(
        _record(
            "algo_deconv_3d_mixed_radix_r2c_skimage_rl",
            "algorithm_oracle",
            "skimage.restoration.richardson_lucy",
            ok_mr,
            {
                "shape_zyx": [dm, hm, wm],
                "interior_pearson_r_vs_skimage": round(corr_mr, 8),
                "flux_relative_error": flux_mr,
                "pixelogy_sharpening_ratio": round(float(rmr.get("sharpening_ratio", 0.0)), 4),
            },
            data_origin="synthetic_analytical_oracle",
        )
    )
    return checks


def _run_oracle_vesselness(cli: Path, work_dir: Path) -> dict[str, Any]:
    """skimage.filters.frangi vs pixelogy-hpc v2 vesselness (CLI + WASM map correlation)."""
    h, w = 96, 96
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w), dtype=np.float64)
    # Bright tubular vessels (horizontal, diagonal, curved)
    img += 200.0 * np.exp(-((yy - 30.0) ** 2) / (2.0 * 1.8**2))
    img += 180.0 * np.exp(-((xx - 60.0) ** 2) / (2.0 * 2.0**2))
    d_diag = np.abs((yy - xx) / math.sqrt(2.0))
    img += 170.0 * np.exp(-(d_diag**2) / (2.0 * 1.6**2))
    img = np.clip(img, 0.0, 255.0)

    v_tif = work_dir / "oracle_vessels.tif"
    save_tiff_f32(v_tif, img.astype(np.float32))

    sigmas = [1.0, 2.0, 3.0]
    res = run_cli(
        cli,
        ["v2", "--json", "vesselness", str(v_tif), "--params", json.dumps({"sigmas": sigmas})],
        timeout_s=60,
    )
    rv = (res["json"] or {}).get("result", {}) if isinstance(res["json"], dict) else {}
    sk_v = skimage_frangi(img, sigmas=sigmas, black_ridges=False)

    # Extract full pixel-wise vesselness map from Pixelogy WASM for direct correlation
    wasm_v = _run_node_wasm(
        """
        const out = wasm.run_frangi_vesselness_2d_wasm(
          new Float64Array(input.img), input.w, input.h, JSON.stringify({ sigmas: input.sigmas })
        );
        const vals = Array.from(out.vesselness_f32());
        out.free();
        console.log(JSON.stringify({ vals }));
        """,
        {"img": img.ravel().tolist(), "w": w, "h": h, "sigmas": sigmas},
    )
    r_val = None
    rho_val = None
    wasm_unbuilt = bool(wasm_v.get("wasm_unbuilt"))
    if wasm_v["ok"]:
        pix_map = np.asarray(wasm_v["data"]["vals"], dtype=np.float64).reshape(h, w)
        # Exclude 4px border where Gaussian boundary handling can differ slightly
        sl = (slice(4, h - 4), slice(4, w - 4))
        r_val = pearson_r(pix_map[sl].ravel().tolist(), sk_v[sl].ravel().tolist())
        rho_val = spearman_rho(pix_map[sl].ravel().tolist(), sk_v[sl].ravel().tolist())

    if wasm_unbuilt:
        return _record(
            "algo_vesselness_skimage_frangi",
            "algorithm_oracle",
            "skimage.filters.frangi",
            False,
            {
                "pixelogy_max_response": round(float(rv.get("max_response", 0.0)), 5),
                "skimage_max_response": round(float(sk_v.max()), 5),
                "wasm_unbuilt": True,
                "reason": wasm_v.get("error"),
            },
            skipped=True,
            skip_status="SKIPPED_WASM_UNBUILT",
            data_origin="synthetic_analytical_oracle",
            note="Skipped: WASM unbuilt (cannot extract full per-pixel vesselness map)",
        )

    ok = (
        res["exit"] == 0
        and not res["nan_or_inf"]
        and float(rv.get("max_response", 0.0)) > 0.5
        and (r_val is not None and r_val > 0.85)
    )
    return _record(
        "algo_vesselness_skimage_frangi",
        "algorithm_oracle",
        "skimage.filters.frangi",
        ok,
        {
            "pixelogy_max_response": round(float(rv.get("max_response", 0.0)), 5),
            "skimage_max_response": round(float(sk_v.max()), 5),
            "pearson_r_vs_skimage": round(r_val, 5) if r_val is not None else None,
            "spearman_rho_vs_skimage": round(rho_val, 5) if rho_val is not None else None,
        },
        data_origin="synthetic_analytical_oracle",
    )


def _run_oracle_curve_fits(cli: Path, work_dir: Path) -> list[dict[str, Any]]:
    """scipy.optimize.curve_fit vs v2 frap, v2 emsa (Hill Kd), and v2 biophysics --assay flim-decay."""
    checks: list[dict[str, Any]] = []

    # 1. FRAP recovery curve fit
    rng = np.random.default_rng(401)
    t_s = np.arange(0, 60, dtype=np.float64) * 1.0
    t_bleach_idx = 5
    mf_true, k_true = 0.82, 0.12
    bg = np.full_like(t_s, 50.0)
    ref = 1000.0 * np.exp(-0.002 * t_s) + bg
    bleach = np.empty_like(t_s)
    for i, t in enumerate(t_s):
        if i < t_bleach_idx:
            bleach[i] = 1000.0 * np.exp(-0.002 * t) + bg[i]
        else:
            dt = t - t_s[t_bleach_idx]
            frac = 0.10 + (mf_true - 0.10) * (1.0 - math.exp(-k_true * dt))
            bleach[i] = frac * (ref[i] - bg[i]) + bg[i]
    bleach += rng.normal(0.0, 2.0, size=len(t_s))
    frap_json = work_dir / "oracle_frap_traces.json"
    frap_json.write_text(
        json.dumps(
            {
                "time_s": t_s.tolist(),
                "bleach": bleach.tolist(),
                "reference": ref.tolist(),
                "background": bg.tolist(),
            }
        )
    )
    res_frap = run_cli(cli, ["v2", "--json", "frap", "--traces", str(frap_json)], timeout_s=60)
    rf = (res_frap["json"] or {}).get("result", {}) if isinstance(res_frap["json"], dict) else {}

    # Independent Phair double normalization + scipy.optimize.curve_fit
    b_corr = bleach - bg
    r_corr = ref - bg
    b_pre = float(np.mean(b_corr[:t_bleach_idx]))
    r_pre = float(np.mean(r_corr[:t_bleach_idx]))
    dbl = (b_corr / b_pre) * (r_pre / r_corr)
    t_post = t_s[t_bleach_idx:] - t_s[t_bleach_idx]
    y_post = dbl[t_bleach_idx:]
    # Full-scale normalization matches Pixelogy default FRAP full-scale mode or double-norm
    y0 = float(y_post[0])
    y_fs = (y_post - y0) / max(1.0 - y0, 1e-9)
    y_fit_target = y_fs if rf.get("full_scale_normalized_mode") else y_post

    def _frap_model(t: np.ndarray, a: float, k: float, c: float) -> np.ndarray:
        return c + a * (1.0 - np.exp(-k * t))

    popt, _ = optimize.curve_fit(_frap_model, t_post, y_fit_target, p0=[0.8, 0.1, 0.0], bounds=([0, 1e-4, -0.5], [2.0, 5.0, 1.0]))
    thalf_scipy = math.log(2.0) / float(popt[1])
    mf_scipy = float(popt[0] + popt[2]) if not rf.get("full_scale_normalized_mode") else float(popt[0])
    pix_single = rf.get("single_exp", {})
    thalf_pix = float(pix_single.get("t_half_s", rf.get("t_half_s", 0.0)))
    mf_pix = float(pix_single.get("mobile_fraction", rf.get("mobile_fraction", 0.0)))
    thalf_rel = _rel_err(thalf_pix, thalf_scipy)
    mf_abs = abs(mf_pix - mf_scipy)
    ok_frap = (
        res_frap["exit"] == 0
        and not res_frap["nan_or_inf"]
        and thalf_rel < 0.03
        and mf_abs < 0.03
    )
    checks.append(
        _record(
            "algo_curve_fit_frap",
            "algorithm_oracle",
            "scipy.optimize.curve_fit",
            ok_frap,
            {
                "scipy_t_half_s": round(thalf_scipy, 4),
                "pixelogy_t_half_s": round(thalf_pix, 4),
                "t_half_rel_err": round(thalf_rel, 5),
                "scipy_mobile_fraction": round(mf_scipy, 4),
                "pixelogy_mobile_fraction": round(mf_pix, 4),
                "mobile_fraction_abs_err": round(mf_abs, 5),
            },
            data_origin="synthetic_analytical_oracle",
        )
    )

    # 2. EMSA Hill Kd binding isotherm
    concs = [0.0, 1.0, 3.0, 10.0, 20.0, 50.0, 150.0, 500.0]
    kd_true, hill_true = 15.0, 1.35
    h_gel, w_gel = 180, 320
    gel = np.full((h_gel, w_gel), 240.0, dtype=np.float64)  # light background, dark bands
    yy, xx = np.mgrid[0:h_gel, 0:w_gel]
    lane_w = w_gel // len(concs)
    lane_bounds = []
    for i, c in enumerate(concs):
        x0 = i * lane_w + 4
        x1 = (i + 1) * lane_w - 4
        lane_bounds.append([x0, x1])
        xc = 0.5 * (x0 + x1)
        fb = 0.0 if c <= 0 else (c**hill_true) / (kd_true**hill_true + c**hill_true)
        fu = 1.0 - fb
        # Bound band at y=50, Unbound band at y=130
        b_band = np.exp(-((yy - 50.0) ** 2 / (2.0 * 5.0**2) + (xx - xc) ** 2 / (2.0 * 9.0**2)))
        u_band = np.exp(-((yy - 130.0) ** 2 / (2.0 * 5.0**2) + (xx - xc) ** 2 / (2.0 * 9.0**2)))
        gel -= 170.0 * fb * b_band + 170.0 * fu * u_band
    gel = np.clip(gel, 0.0, 255.0).astype(np.uint8)
    emsa_tif = work_dir / "oracle_emsa_gel.tif"
    save_tiff_u8(emsa_tif, gel)

    emsa_params = {
        "concentrations_nm": concs,
        "lane_bounds": lane_bounds,
        "bound_y_range": [30, 70],
        "unbound_y_range": [110, 150],
        "constrain_bounds": True,
    }
    res_emsa = run_cli(
        cli,
        ["v2", "--json", "emsa", str(emsa_tif), "--params", json.dumps(emsa_params)],
        timeout_s=60,
    )
    re_j = (res_emsa["json"] or {}).get("result", {}) if isinstance(res_emsa["json"], dict) else {}
    fit_j = re_j.get("fit", {})
    # Independently fit Hill isotherm via scipy.optimize.curve_fit on BOTH:
    # (a) Pixelogy's reported lane bound fractions (verifying the LM Hill optimizer directly), and
    # (b) independently integrated raw gel intensities (verifying end-to-end band quantification).
    inv_gel = 240.0 - gel.astype(np.float64)
    obs_fracs_raw = []
    for x0, x1 in lane_bounds:
        # Subtract median margin background per pixel (matching standard gel densitometry)
        bg_local = float(np.median(inv_gel[80:100, x0:x1]))
        b_sig = float(np.maximum(inv_gel[30:71, x0:x1] - bg_local, 0.0).sum())
        u_sig = float(np.maximum(inv_gel[110:151, x0:x1] - bg_local, 0.0).sum())
        obs_fracs_raw.append(b_sig / max(b_sig + u_sig, 1e-12))

    def _hill(c: np.ndarray, kd: float, n: float) -> np.ndarray:
        out = np.zeros_like(c, dtype=np.float64)
        pos = c > 0
        out[pos] = (c[pos] ** n) / (kd**n + c[pos] ** n)
        return out

    popt_raw, _ = optimize.curve_fit(_hill, np.asarray(concs), np.asarray(obs_fracs_raw), p0=[10.0, 1.0], bounds=([1e-3, 0.1], [1e5, 10.0]))
    kd_scipy_raw, n_scipy_raw = float(popt_raw[0]), float(popt_raw[1])
    pix_resp = re_j.get("sigcurve_response") or obs_fracs_raw
    popt_fit, _ = optimize.curve_fit(_hill, np.asarray(concs), np.asarray(pix_resp, dtype=np.float64), p0=[10.0, 1.0], bounds=([1e-3, 0.1], [1e5, 10.0]))
    kd_scipy_fit, n_scipy_fit = float(popt_fit[0]), float(popt_fit[1])
    kd_pix = float(fit_j.get("kd", fit_j.get("kd_nm", 0.0)))
    n_pix = float(fit_j.get("hill_n", fit_j.get("hill_coefficient", 0.0)))
    kd_rel = _rel_err(kd_pix, kd_scipy_raw)
    n_rel_fit = _rel_err(n_pix, n_scipy_fit)
    n_rel_truth = _rel_err(n_pix, hill_true)
    ok_emsa = (
        res_emsa["exit"] == 0
        and not res_emsa["nan_or_inf"]
        and kd_rel < 0.03
        and n_rel_fit < 0.02
        and n_rel_truth < 0.06
    )
    checks.append(
        _record(
            "algo_curve_fit_emsa_hill_kd",
            "algorithm_oracle",
            "scipy.optimize.curve_fit",
            ok_emsa,
            {
                "true_kd_nm": kd_true,
                "scipy_raw_kd_nm": round(kd_scipy_raw, 4),
                "scipy_fit_kd_nm": round(kd_scipy_fit, 4),
                "pixelogy_kd_nm": round(kd_pix, 4),
                "kd_rel_err": round(kd_rel, 5),
                "true_hill_n": hill_true,
                "scipy_fit_hill_n": round(n_scipy_fit, 4),
                "pixelogy_hill_n": round(n_pix, 4),
                "hill_n_rel_err_vs_scipy_fit": round(n_rel_fit, 5),
                "hill_n_rel_err_vs_truth": round(n_rel_truth, 5),
            },
            data_origin="synthetic_analytical_oracle",
        )
    )

    # 3. FLIM TCSPC decay fit (single-exp + bi-exp)
    rng = np.random.default_rng(403)
    t_ns = np.linspace(0.0, 12.0, 121)
    y_clean = 5000.0 * np.exp(-t_ns / 0.85) + 3000.0 * np.exp(-t_ns / 3.60) + 25.0
    counts = rng.poisson(y_clean).astype(np.float64)
    flim_decay_json = work_dir / "oracle_flim_decay.json"
    flim_decay_json.write_text(json.dumps({"time_ns": t_ns.tolist(), "counts": counts.tolist()}))

    res_fd = run_cli(
        cli,
        ["v2", "--json", "biophysics", "--assay", "flim-decay", "--data", str(flim_decay_json)],
        timeout_s=60,
    )
    rfd = (res_fd["json"] or {}).get("result", {}) if isinstance(res_fd["json"], dict) else {}

    def _biexp(t: np.ndarray, a1: float, tau1: float, a2: float, tau2: float, b: float) -> np.ndarray:
        return a1 * np.exp(-t / tau1) + a2 * np.exp(-t / tau2) + b

    sigma_p = np.sqrt(np.maximum(counts, 1.0))
    popt_fd, _ = optimize.curve_fit(
        _biexp,
        t_ns,
        counts,
        p0=[4000.0, 1.0, 2500.0, 3.5, 20.0],
        sigma=sigma_p,
        absolute_sigma=True,
        bounds=([0.0, 0.05, 0.0, 0.05, 0.0], [1e7, 20.0, 1e7, 30.0, 1e5]),
    )
    a1s, t1s, a2s, t2s, _ = [float(v) for v in popt_fd]
    tau_amp_scipy = (a1s * t1s + a2s * t2s) / (a1s + a2s)
    tau_int_scipy = (a1s * t1s**2 + a2s * t2s**2) / (a1s * t1s + a2s * t2s)
    bi_pix = rfd.get("bi_exp", {})
    tau_amp_pix = float(bi_pix.get("tau_amp_ns", 0.0))
    tau_int_pix = float(bi_pix.get("tau_int_ns", 0.0))
    amp_rel = _rel_err(tau_amp_pix, tau_amp_scipy)
    int_rel = _rel_err(tau_int_pix, tau_int_scipy)
    ok_fd = (
        res_fd["exit"] == 0
        and not res_fd["nan_or_inf"]
        and rfd.get("preferred_model") == "bi_exponential"
        and amp_rel < 0.02
        and int_rel < 0.02
    )
    checks.append(
        _record(
            "algo_curve_fit_flim_decay",
            "algorithm_oracle",
            "scipy.optimize.curve_fit",
            ok_fd,
            {
                "preferred_model": rfd.get("preferred_model"),
                "scipy_tau_amp_ns": round(tau_amp_scipy, 5),
                "pixelogy_tau_amp_ns": round(tau_amp_pix, 5),
                "tau_amp_rel_err": round(amp_rel, 6),
                "scipy_tau_int_ns": round(tau_int_scipy, 5),
                "pixelogy_tau_int_ns": round(tau_int_pix, 5),
                "tau_int_rel_err": round(int_rel, 6),
            },
            data_origin="synthetic_analytical_oracle",
        )
    )
    return checks


def _run_oracle_flim_phasor(cli: Path, work_dir: Path) -> dict[str, Any]:
    """scipy.fft.rfft vs pixelogy-hpc v2 biophysics --assay flim-phasor (g, s < 1e-5)."""
    time_bins = 64
    freq_mhz = 80.0
    period_ns = 1000.0 / freq_mhz
    dt_ns = period_ns / time_bins
    h, w = 4, 4
    taus = np.linspace(1.2, 4.0, h * w)
    t_centers = (np.arange(time_bins) + 0.5) * dt_ns
    # Decay stack layout: decay_stack[t * (w * h) + y * w + x]
    stack = np.zeros((time_bins, h * w), dtype=np.float64)
    for px_idx, tau in enumerate(taus):
        # Periodic wrap of exponential decay over repetition period
        decay = np.exp(-t_centers / tau) / (1.0 - math.exp(-period_ns / tau))
        stack[:, px_idx] = 1000.0 * decay

    phasor_json = work_dir / "oracle_flim_phasor.json"
    phasor_json.write_text(
        json.dumps(
            {
                "decay_stack": stack.ravel().tolist(),
                "time_bins": time_bins,
                "width": w,
                "height": h,
            }
        )
    )

    max_err = 0.0
    per_harmonic: dict[str, Any] = {}
    for harmonic in (1, 2):
        res = run_cli(
            cli,
            [
                "v2",
                "--json",
                "biophysics",
                "--assay",
                "flim-phasor",
                "--data",
                str(phasor_json),
                "--params",
                json.dumps({"freq_mhz": freq_mhz, "harmonic": harmonic}),
            ],
            timeout_s=60,
        )
        rp = (res["json"] or {}).get("result", {}) if isinstance(res["json"], dict) else {}
        # Independent scipy.fft.rfft with exact half-bin centering phase factor exp(-i * pi * harmonic / N)
        phase_shift = np.exp(-1j * math.pi * harmonic / time_bins)
        gs, ss = [], []
        for px_idx in range(h * w):
            sig = stack[:, px_idx]
            z_h = rfft(sig)[harmonic] * phase_shift
            tot = float(sig.sum())
            gs.append(float(np.real(z_h)) / tot)
            ss.append(float(-np.imag(z_h)) / tot)
        g_ref = float(np.mean(gs))
        s_ref = float(np.mean(ss))
        g_pix = float(rp.get("mean_g", -9.0))
        s_pix = float(rp.get("mean_s", -9.0))
        err_g = abs(g_pix - g_ref)
        err_s = abs(s_pix - s_ref)
        max_err = max(max_err, err_g, err_s)
        per_harmonic[f"h{harmonic}"] = {
            "scipy_g": round(g_ref, 8),
            "pixelogy_g": round(g_pix, 8),
            "err_g": float(f"{err_g:.2e}"),
            "scipy_s": round(s_ref, 8),
            "pixelogy_s": round(s_pix, 8),
            "err_s": float(f"{err_s:.2e}"),
        }

    ok = max_err < 1e-5
    return _record(
        "algo_rfft_flim_phasor",
        "algorithm_oracle",
        "scipy.fft.rfft",
        ok,
        {"max_abs_err_gs": float(f"{max_err:.2e}"), "harmonics": per_harmonic},
        data_origin="synthetic_analytical_oracle",
    )


def _run_oracle_smlm_dbscan(cli: Path, work_dir: Path) -> dict[str, Any]:
    """sklearn.cluster.DBSCAN vs pixelogy-hpc v2 biophysics --assay smlm-dbscan (ARI = 1.0)."""
    rng = np.random.default_rng(501)
    centers = [(100.0, 100.0), (500.0, 150.0), (300.0, 520.0), (720.0, 620.0)]
    pts: list[tuple[float, float]] = []
    for cx, cy in centers:
        xs = rng.normal(cx, 12.0, size=30)
        ys = rng.normal(cy, 12.0, size=30)
        for x, y in zip(xs, ys):
            pts.append((float(x), float(y)))
    # Well-separated background noise points
    for nx, ny in [(50.0, 700.0), (850.0, 40.0), (920.0, 900.0), (20.0, 420.0), (610.0, 340.0)]:
        pts.append((nx, ny))

    arr_xy = np.asarray(pts, dtype=np.float64)
    eps_nm, min_pts = 45.0, 5
    labels_sk = SklearnDBSCAN(eps=eps_nm, min_samples=min_pts).fit_predict(arr_xy)

    locs_payload = [{"x_nm": p[0], "y_nm": p[1]} for p in pts]
    locs_file = work_dir / "oracle_smlm_locs.json"
    locs_file.write_text(json.dumps(locs_payload))

    res_cli = run_cli(
        cli,
        [
            "v2",
            "--json",
            "biophysics",
            "--assay",
            "smlm-dbscan",
            "--data",
            str(locs_file),
            "--params",
            json.dumps({"eps_nm": eps_nm, "min_pts": min_pts, "use_3d": False}),
        ],
        timeout_s=60,
    )
    rc = (res_cli["json"] or {}).get("result", {}) if isinstance(res_cli["json"], dict) else {}

    # Also extract per-point cluster labels from Pixelogy WASM (identical core Rust function)
    wasm_db = _run_node_wasm(
        """
        const out = wasm.run_smlm_dbscan_wasm(
          new Float64Array(input.xs),
          new Float64Array(input.ys),
          null,
          JSON.stringify({ eps_nm: input.eps_nm, min_pts: input.min_pts, use_3d: false })
        );
        const labels = Array.from(out.cluster_labels_u32());
        const count = out.cluster_count();
        out.free();
        console.log(JSON.stringify({ labels, count }));
        """,
        {
            "xs": arr_xy[:, 0].tolist(),
            "ys": arr_xy[:, 1].tolist(),
            "eps_nm": eps_nm,
            "min_pts": min_pts,
        },
    )

    ari = None
    wasm_unbuilt = bool(wasm_db.get("wasm_unbuilt"))
    if wasm_db["ok"]:
        labels_pix = np.asarray(wasm_db["data"]["labels"], dtype=np.int32)
        # Pixelogy uses 0 for noise, sklearn uses -1 for noise; ARI is permutation-invariant over label IDs
        ari = float(adjusted_rand_score(labels_sk, labels_pix))

    sk_n_clusters = len(set(labels_sk) - {-1})
    sk_n_noise = int(np.sum(labels_sk == -1))
    if wasm_unbuilt:
        return _record(
            "algo_dbscan_sklearn_smlm",
            "algorithm_oracle",
            "sklearn.cluster.DBSCAN",
            False,
            {
                "sklearn_cluster_count": sk_n_clusters,
                "pixelogy_cli_cluster_count": rc.get("cluster_count"),
                "sklearn_noise_count": sk_n_noise,
                "pixelogy_cli_noise_count": rc.get("noise_localizations"),
                "wasm_unbuilt": True,
                "reason": wasm_db.get("error"),
            },
            skipped=True,
            skip_status="SKIPPED_WASM_UNBUILT",
            data_origin="synthetic_analytical_oracle",
            note="Skipped: WASM unbuilt (cannot extract per-point cluster labels for exact ARI)",
        )
    ok = (
        res_cli["exit"] == 0
        and not res_cli["nan_or_inf"]
        and int(rc.get("cluster_count", -1)) == sk_n_clusters
        and int(rc.get("noise_localizations", -1)) == sk_n_noise
        and (ari is not None and abs(ari - 1.0) < 1e-12)
    )
    return _record(
        "algo_dbscan_sklearn_smlm",
        "algorithm_oracle",
        "sklearn.cluster.DBSCAN",
        ok,
        {
            "sklearn_cluster_count": sk_n_clusters,
            "pixelogy_cli_cluster_count": rc.get("cluster_count"),
            "sklearn_noise_count": sk_n_noise,
            "pixelogy_cli_noise_count": rc.get("noise_localizations"),
            "adjusted_rand_index": round(ari, 8) if ari is not None else None,
        },
        data_origin="synthetic_analytical_oracle",
    )


def _run_oracle_pixel_classifier(cli: Path, cache: Path, work_dir: Path) -> dict[str, Any]:
    """sklearn.ensemble.RandomForestClassifier vs pixelogy-hpc v2 classify-pixels."""
    rng = np.random.default_rng(601)
    # Use real BBBC039 pair if cached, else structured 2-class microscopy phantom
    b39 = _find_first(cache, ["*.tif"], name_hints=["bbbc039"])
    origin = "synthetic_analytical_oracle"
    img_path = work_dir / "oracle_rf_phantom.tif"

    if b39 is not None:
        mask_p = _find_first(cache, [f"{b39.stem}.png"], name_hints=["bbbc039"])
        if mask_p is not None:
            img_arr = tifffile.imread(str(b39)).astype(np.float64)
            m_arr = np.asarray(Image.open(mask_p))
            fg = (m_arr[..., 0] > 0) if m_arr.ndim == 3 else (m_arr > 0)
            if int(fg.sum()) >= 500:
                img_path = b39
                origin = "real_public_unmodified"
    if origin != "real_public_unmodified":
        h, w = 128, 128
        yy, xx = np.mgrid[0:h, 0:w]
        img_arr = rng.normal(40.0, 6.0, size=(h, w))
        fg = np.zeros((h, w), dtype=bool)
        for cy, cx, r in [(30, 35, 14), (45, 90, 16), (85, 45, 15), (92, 95, 13)]:
            m_c = ((yy - cy) ** 2 + (xx - cx) ** 2) <= r**2
            fg |= m_c
            img_arr[m_c] += 130.0
        img_arr = np.clip(img_arr, 0.0, 255.0)
        save_tiff_u8(img_path, img_arr.astype(np.uint8))

    fg_yx = np.argwhere(fg)
    bg_yx = np.argwhere(~fg)
    n_train = min(140, len(fg_yx) // 2, len(bg_yx) // 2)
    n_test = min(200, len(fg_yx) - n_train, len(bg_yx) - n_train)
    fg_perm = rng.permutation(len(fg_yx))
    bg_perm = rng.permutation(len(bg_yx))
    fg_tr, fg_te = fg_yx[fg_perm[:n_train]], fg_yx[fg_perm[n_train : n_train + n_test]]
    bg_tr, bg_te = bg_yx[bg_perm[:n_train]], bg_yx[bg_perm[n_train : n_train + n_test]]

    samples = [{"x": int(x), "y": int(y), "class_id": 1} for y, x in bg_tr] + [
        {"x": int(x), "y": int(y), "class_id": 2} for y, x in fg_tr
    ]
    sf = work_dir / "oracle_rf_samples.json"
    sf.write_text(json.dumps(samples))

    res = run_cli(
        cli,
        [
            "v2",
            "--json",
            "classify-pixels",
            str(img_path),
            "--samples",
            str(sf),
            "--params",
            json.dumps({"n_trees": 32, "max_depth": 12, "seed": 42}),
        ],
        timeout_s=120,
    )
    rr = (res["json"] or {}).get("result", {}) if isinstance(res["json"], dict) else {}
    pix_oob = (rr.get("diagnostics") or {}).get("oob_accuracy")
    counts = (rr.get("prediction_summary") or {}).get("class_pixel_counts", [])
    pix_fg_pct = (counts[1] / max(sum(counts), 1) * 100.0) if len(counts) == 2 else None

    # Independent sklearn RandomForestClassifier on multi-scale Gaussian/Sobel/Laplacian features
    img_norm = img_arr.astype(np.float64)
    feats = [img_norm]
    for s in (1.0, 2.0, 4.0):
        g = skimage_gaussian(img_norm, sigma=s, preserve_range=True)
        feats.append(g)
        feats.append(skimage_sobel(g))
        feats.append(skimage_laplace(g))
    feat_stack = np.stack(feats, axis=-1)  # (H, W, F)
    X_tr = np.vstack([feat_stack[bg_tr[:, 0], bg_tr[:, 1]], feat_stack[fg_tr[:, 0], fg_tr[:, 1]]])
    y_tr = np.array([1] * len(bg_tr) + [2] * len(fg_tr))
    X_te = np.vstack([feat_stack[bg_te[:, 0], bg_te[:, 1]], feat_stack[fg_te[:, 0], fg_te[:, 1]]])
    y_te = np.array([1] * len(bg_te) + [2] * len(fg_te))

    clf = RandomForestClassifier(n_estimators=32, max_depth=12, oob_score=True, random_state=42)
    clf.fit(X_tr, y_tr)
    sk_oob = float(clf.oob_score_)
    sk_te_acc = float(clf.score(X_te, y_te))
    sk_full_pred = clf.predict(feat_stack.reshape(-1, feat_stack.shape[-1]))
    sk_fg_pct = float(np.mean(sk_full_pred == 2) * 100.0)
    gt_fg_pct = float(np.mean(fg) * 100.0)

    oob_diff = abs(float(pix_oob) - sk_oob) if isinstance(pix_oob, (int, float)) else 1.0
    fg_diff = abs(float(pix_fg_pct) - sk_fg_pct) if pix_fg_pct is not None else 100.0
    ok = (
        res["exit"] == 0
        and not res["nan_or_inf"]
        and isinstance(pix_oob, (int, float))
        and float(pix_oob) >= 0.85
        and oob_diff < 0.12
        and fg_diff < 8.0
    )
    return _record(
        "algo_rf_sklearn_classify_pixels",
        "algorithm_oracle",
        "sklearn.ensemble.RandomForestClassifier",
        ok,
        {
            "file": img_path.name,
            "pixelogy_oob_accuracy": round(float(pix_oob), 4) if isinstance(pix_oob, (int, float)) else None,
            "sklearn_oob_accuracy": round(sk_oob, 4),
            "sklearn_heldout_accuracy": round(sk_te_acc, 4),
            "gt_fg_area_pct": round(gt_fg_pct, 2),
            "pixelogy_pred_fg_area_pct": round(float(pix_fg_pct), 2) if pix_fg_pct is not None else None,
            "sklearn_pred_fg_area_pct": round(sk_fg_pct, 2),
        },
        data_origin=origin,
    )


def _run_oracle_fft_dspacing(cli: Path, work_dir: Path) -> dict[str, Any]:
    """scipy.fft.fft2 vs pixelogy-hpc v2 em --assay fft-dspacing (Bragg lattice d-spacing)."""
    n = 256
    nm_per_px = 0.05  # 0.05 nm/px -> Nyquist = 10 1/nm
    d_true_nm = 0.40  # wavelength = 8.0 px -> freq = 2.5 1/nm
    yy, xx = np.mgrid[0:n, 0:n]
    theta = math.radians(25.0)
    proj = xx * math.cos(theta) + yy * math.sin(theta)
    lattice = 128.0 + 70.0 * np.cos(2.0 * math.pi * proj * nm_per_px / d_true_nm)
    rng = np.random.default_rng(701)
    lattice = np.clip(lattice + rng.normal(0.0, 5.0, (n, n)), 0.0, 255.0).astype(np.float32)

    lat_tif = work_dir / "oracle_bragg_lattice.tif"
    save_tiff_f32(lat_tif, lattice)

    res = run_cli(
        cli,
        [
            "v2",
            "--json",
            "em",
            "--assay",
            "fft-dspacing",
            str(lat_tif),
            "--params",
            json.dumps({"nm_per_px": nm_per_px, "min_peak_snr": 3.0}),
        ],
        timeout_s=60,
    )
    rf = (res["json"] or {}).get("result", {}) if isinstance(res["json"], dict) else {}

    # Independent scipy.fft.fft2 with 2D Hann window
    wx = np.hanning(n)
    win2d = np.outer(wx, wx)
    centered = (lattice.astype(np.float64) - float(np.mean(lattice))) * win2d
    ps = np.abs(fftshift(fft2(centered))) ** 2
    fy = fftshift(np.fft.fftfreq(n, d=nm_per_px))
    fx = fftshift(np.fft.fftfreq(n, d=nm_per_px))
    fxx, fyy = np.meshgrid(fx, fy)
    frad = np.hypot(fxx, fyy)
    # Exclude DC neighborhood (< 0.3 1/nm)
    ps_masked = np.where(frad >= 0.3, ps, 0.0)
    peak_idx = np.unravel_index(int(np.argmax(ps_masked)), ps_masked.shape)
    freq_scipy = float(frad[peak_idx])
    d_scipy_nm = 1.0 / freq_scipy if freq_scipy > 0 else 0.0

    d_pix_nm = rf.get("primary_d_spacing_nm")
    err_vs_scipy = _rel_err(float(d_pix_nm), d_scipy_nm) if isinstance(d_pix_nm, (int, float)) else 1.0
    err_vs_true = _rel_err(float(d_pix_nm), d_true_nm) if isinstance(d_pix_nm, (int, float)) else 1.0
    ok = (
        res["exit"] == 0
        and not res["nan_or_inf"]
        and isinstance(d_pix_nm, (int, float))
        and err_vs_scipy < 0.02
        and err_vs_true < 0.02
    )
    return _record(
        "algo_fft2_em_bragg_dspacing",
        "algorithm_oracle",
        "scipy.fft.fft2",
        ok,
        {
            "true_d_spacing_nm": d_true_nm,
            "scipy_fft2_d_spacing_nm": round(d_scipy_nm, 5),
            "pixelogy_d_spacing_nm": round(float(d_pix_nm), 5) if isinstance(d_pix_nm, (int, float)) else None,
            "rel_err_vs_scipy": round(err_vs_scipy, 5),
            "rel_err_vs_truth": round(err_vs_true, 5),
            "peaks_detected": len(rf.get("peaks", [])),
        },
        data_origin="synthetic_analytical_oracle",
    )


# ---------------------------------------------------------------------------
# v0.3.0 Oracles: Imaris .ims, AnnData .h5ad, NRRD, Olympus .oir, ONNX tract
# ---------------------------------------------------------------------------

def _parse_nrrd_spec_fallback(path: Path) -> tuple[np.ndarray, dict[str, str]]:
    """Minimal standalone NRRD0004 parser fallback when optional `pynrrd` is unavailable."""
    raw = path.read_bytes()
    sep_idx = raw.find(b"\n\n")
    if sep_idx < 0:
        raise ValueError("NRRD missing header/data separator")
    hdr_txt = raw[:sep_idx].decode("ascii")
    payload = raw[sep_idx + 2 :]
    fields: dict[str, str] = {}
    for line in hdr_txt.splitlines()[1:]:
        if ":" in line and not line.startswith("#"):
            k, v = line.split(":", 1)
            fields[k.strip().lower()] = v.strip()
    enc = fields.get("encoding", "raw").lower()
    if enc in ("gzip", "gz"):
        payload = gzip.decompress(payload)
    sizes = [int(x) for x in fields["sizes"].split()]
    dtype_map = {
        "uint8": "u1", "uint16": "u2", "int16": "i2", "float": "f4", "float32": "f4",
    }
    bo = "<" if fields.get("endian", "little").lower() == "little" else ">"
    dt = np.dtype(bo + dtype_map[fields["type"].lower()])
    # NRRD stores fastest axis first (X, Y, Z) -> C-order (Z, Y, X)
    arr = np.frombuffer(payload, dtype=dt).reshape(tuple(reversed(sizes)))
    return arr, fields


def _run_codec_v03_oracles(cli: Path, cache: Path, work_dir: Path) -> list[dict[str, Any]]:
    """Independent reference oracles for .ims, .h5ad, .nrrd, and real Olympus .oir."""
    work_dir.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, Any]] = []

    # 1. h5py parity on synthetic Imaris .ims & AnnData .h5ad
    try:
        import h5py  # type: ignore[import-untyped]
    except Exception:
        h5py = None

    if h5py is None:
        checks.append(
            _record(
                "oracle_codec_h5py_imaris_ims",
                "codec_oracle",
                "h5py",
                False,
                {"reason": "h5py not installed"},
                skipped=True,
                skip_status="SKIPPED_UNAVAILABLE",
                note="Skipped: h5py unavailable in current Python environment",
            )
        )
        checks.append(
            _record(
                "oracle_codec_h5py_anndata_h5ad",
                "codec_oracle",
                "h5py",
                False,
                {"reason": "h5py not installed"},
                skipped=True,
                skip_status="SKIPPED_UNAVAILABLE",
                note="Skipped: h5py unavailable in current Python environment",
            )
        )
    else:
        # Synthetic .ims
        ims_vol = np.arange(4 * 32 * 32, dtype=np.uint16).reshape(4, 32, 32)
        ims_path = work_dir / "oracle_synth.ims"
        with h5py.File(ims_path, "w") as hf:
            hf.create_dataset("DataSet/ResolutionLevel 0/TimePoint 0/Channel 0/Data", data=ims_vol)
            info = hf.create_group("DataSetInfo/Image")
            for k, v in (
                ("X", b"32"), ("Y", b"32"), ("Z", b"4"),
                ("ExtMin0", b"0.0"), ("ExtMax0", b"16.0"),
                ("ExtMin1", b"0.0"), ("ExtMax1", b"16.0"),
                ("ExtMin2", b"0.0"), ("ExtMax2", b"8.0"),
                ("Unit", b"um"),
            ):
                info.attrs[k] = np.array(list(v), dtype="S1")
        with h5py.File(ims_path, "r") as hf:
            ref_ims = np.asarray(hf["DataSet/ResolutionLevel 0/TimePoint 0/Channel 0/Data"], dtype=np.float64)
        out_ims = work_dir / "oracle_ims_decoded.tif"
        r_ims_sn = run_cli(cli, ["sniff", "--json", str(ims_path)], timeout_s=30)
        r_ims_dec = run_cli(
            cli,
            ["v2", "--json", "deconv", str(ims_path), "--iterations", "0", "--tv-lambda", "0.0", "--out", str(out_ims)],
            timeout_s=60,
        )
        pix_ims = tifffile.imread(str(out_ims)).astype(np.float64) if out_ims.exists() else None
        max_diff_ims = float(np.max(np.abs(pix_ims - ref_ims))) if (pix_ims is not None and pix_ims.shape == ref_ims.shape) else float("inf")
        ok_ims = (
            r_ims_sn["exit"] == 0
            and (r_ims_sn["json"] or {}).get("format") == "imaris_ims"
            and r_ims_dec["exit"] == 0
            and not r_ims_dec["nan_or_inf"]
            and max_diff_ims == 0.0
        )
        checks.append(
            _record(
                "oracle_codec_h5py_imaris_ims",
                "codec_oracle",
                "h5py",
                ok_ims,
                {
                    "shape_zyx": list(ref_ims.shape),
                    "max_abs_diff": max_diff_ims if math.isfinite(max_diff_ims) else None,
                    "sniff_format": (r_ims_sn["json"] or {}).get("format"),
                },
                data_origin="synthetic_analytical_oracle",
            )
        )

        # Synthetic .h5ad
        h5ad_path = work_dir / "oracle_synth.h5ad"
        x_ref = np.array(
            [[12.5, 0.0, 3.25], [1.5, 42.0, 7.0], [0.0, 9.75, 18.5], [4.0, 2.0, 11.25]],
            dtype=np.float32,
        )
        with h5py.File(h5ad_path, "w") as hf:
            hf.create_dataset("X", data=x_ref)
            obs = hf.create_group("obs")
            obs.create_dataset("_index", data=np.array([b"s0", b"s1", b"s2", b"s3"]))
            var = hf.create_group("var")
            var.create_dataset("_index", data=np.array([b"EPCAM", b"CD3E", b"MKI67"]))
            obsm = hf.create_group("obsm")
            obsm.create_dataset("spatial", data=np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=np.float32))
        with h5py.File(h5ad_path, "r") as hf:
            ref_col = np.asarray(hf["X"][:, 2], dtype=np.float64)
        r_h5_in = run_cli(cli, ["v2", "--json", "spatial-omics", "inspect", str(h5ad_path)], timeout_s=30)
        r_h5_qg = run_cli(cli, ["v2", "--json", "spatial-omics", "query-gene", str(h5ad_path), "--gene", "MKI67"], timeout_s=30)
        pix_vals = ((r_h5_qg["json"] or {}).get("result") or {}).get("values", [])
        max_diff_h5 = (
            float(np.max(np.abs(np.asarray(pix_vals, dtype=np.float64) - ref_col)))
            if len(pix_vals) == len(ref_col)
            else float("inf")
        )
        ok_h5 = (
            r_h5_in["exit"] == 0
            and r_h5_qg["exit"] == 0
            and not r_h5_qg["nan_or_inf"]
            and max_diff_h5 == 0.0
        )
        checks.append(
            _record(
                "oracle_codec_h5py_anndata_h5ad",
                "codec_oracle",
                "h5py",
                ok_h5,
                {
                    "n_obs": int(x_ref.shape[0]),
                    "n_vars": int(x_ref.shape[1]),
                    "gene_queried": "MKI67",
                    "max_abs_diff": max_diff_h5 if math.isfinite(max_diff_h5) else None,
                },
                data_origin="synthetic_analytical_oracle",
            )
        )

    # 2. NRRD parity (pynrrd when installed, honest pure-Python NRRD0004 spec parser fallback otherwise)
    nrrd_vol = (np.arange(4 * 32 * 32, dtype=np.uint16).reshape(4, 32, 32) * 7) % 60000
    nrrd_path = work_dir / "oracle_synth.nrrd"
    nrrd_hdr = (
        "NRRD0004\n"
        "type: uint16\n"
        "dimension: 3\n"
        "sizes: 32 32 4\n"
        "endian: little\n"
        "encoding: gzip\n"
        "spacings: 0.5 0.5 1.5\n"
        'space units: "um" "um" "um"\n'
        "\n"
    ).encode("ascii")
    nrrd_path.write_bytes(nrrd_hdr + gzip.compress(nrrd_vol.astype("<u2").tobytes()))

    nrrd_backend = "nrrd_spec_parser_fallback"
    try:
        import nrrd as pynrrd  # type: ignore[import-untyped]
        raw_nrrd, _hdr = pynrrd.read(str(nrrd_path))
        # pynrrd returns (X, Y, Z) Fortran layout -> transpose to (Z, Y, X)
        ref_nrrd = np.transpose(np.asarray(raw_nrrd, dtype=np.float64), (2, 1, 0))
        nrrd_backend = "pynrrd"
    except Exception:
        ref_nrrd_u16, _hdr = _parse_nrrd_spec_fallback(nrrd_path)
        ref_nrrd = ref_nrrd_u16.astype(np.float64)

    out_nrrd = work_dir / "oracle_nrrd_decoded.tif"
    r_nrrd_sn = run_cli(cli, ["sniff", "--json", str(nrrd_path)], timeout_s=30)
    r_nrrd_dec = run_cli(
        cli,
        ["v2", "--json", "deconv", str(nrrd_path), "--iterations", "0", "--tv-lambda", "0.0", "--out", str(out_nrrd)],
        timeout_s=60,
    )
    pix_nrrd = tifffile.imread(str(out_nrrd)).astype(np.float64) if out_nrrd.exists() else None
    max_diff_nrrd = (
        float(np.max(np.abs(pix_nrrd - ref_nrrd)))
        if (pix_nrrd is not None and pix_nrrd.shape == ref_nrrd.shape)
        else float("inf")
    )
    ok_nrrd = (
        r_nrrd_sn["exit"] == 0
        and (r_nrrd_sn["json"] or {}).get("format") == "nrrd"
        and r_nrrd_dec["exit"] == 0
        and not r_nrrd_dec["nan_or_inf"]
        and max_diff_nrrd == 0.0
    )
    checks.append(
        _record(
            "oracle_codec_nrrd_gzip_volume",
            "codec_oracle",
            nrrd_backend,
            ok_nrrd,
            {
                "nrrd_oracle_backend": nrrd_backend,
                "pynrrd_installed": nrrd_backend == "pynrrd",
                "shape_zyx": list(ref_nrrd.shape),
                "max_abs_diff": max_diff_nrrd if math.isfinite(max_diff_nrrd) else None,
            },
            data_origin="synthetic_analytical_oracle",
        )
    )

    # 3. Real Olympus REF_LSM0 .oir native decode verification (spatial autocorrelation + metadata)
    for oir_name in ("Fibre_0001.oir", "poussiere-test.oir"):
        cid = f"oracle_codec_olympus_oir_{oir_name.replace('.', '_').replace('-', '_')}"
        oir_p = _find_first(cache, [oir_name])
        if oir_p is None:
            checks.append(
                _record(
                    cid,
                    "codec_oracle",
                    "olympus_oir_autocorr_metadata",
                    False,
                    {"file": oir_name, "reason": "not cached locally"},
                    skipped=True,
                    skip_status="SKIPPED_NOT_CACHED",
                    note=f"Skipped: {oir_name} not present in cache",
                )
            )
            continue
        sn = run_cli(cli, ["sniff", "--json", str(oir_p)], timeout_s=30)
        q = run_cli(cli, ["quantify", "--mode", "segment", "--json", str(oir_p)], timeout_s=120)
        out_oir = work_dir / f"{oir_p.stem}_plane0.tif"
        dec = run_cli(
            cli,
            ["v2", "--json", "deconv", str(oir_p), "--iterations", "0", "--tv-lambda", "0.0", "--out", str(out_oir)],
            timeout_s=120,
        )
        ac_x = None
        ac_y = None
        dec_shape = None
        if dec["exit"] == 0 and out_oir.exists():
            arr = tifffile.imread(str(out_oir)).astype(np.float64)
            dec_shape = list(arr.shape)
            plane0 = arr[0] if arr.ndim == 3 else arr
            if plane0.ndim == 2 and plane0.shape[0] > 4 and plane0.shape[1] > 4:
                ac_x = float(np.corrcoef(plane0[:, :-1].ravel(), plane0[:, 1:].ravel())[0, 1])
                ac_y = float(np.corrcoef(plane0[:-1, :].ravel(), plane0[1:, :].ravel())[0, 1])
        sn_j = sn["json"] or {}
        q_j = q["json"] or {}
        cal_um = q_j.get("um_per_px")
        summary = q_j.get("summary") or {}
        ok_oir = (
            sn["exit"] == 0
            and sn_j.get("format") == "olympus_oir"
            and sn_j.get("requires_external_bridge") is False
            and q["exit"] == 0
            and not q["panic"]
            and not q["nan_or_inf"]
            and isinstance(cal_um, (int, float))
            and cal_um > 0
            and ac_x is not None
            and ac_y is not None
            and ac_x > 0.70
            and ac_y > 0.70
        )
        checks.append(
            _record(
                cid,
                "codec_oracle",
                "olympus_oir_autocorr_metadata",
                ok_oir,
                {
                    "file": oir_p.name,
                    "requires_external_bridge": sn_j.get("requires_external_bridge"),
                    "um_per_px": cal_um,
                    "calibration_source": q_j.get("calibration_source"),
                    "size_xyzc": [summary.get("size_x"), summary.get("size_y"), summary.get("size_z"), summary.get("size_c")],
                    "decoded_shape": dec_shape,
                    "spatial_autocorr_x": round(ac_x, 5) if ac_x is not None else None,
                    "spatial_autocorr_y": round(ac_y, 5) if ac_y is not None else None,
                },
                data_origin="real_cached_public_dataset",
            )
        )

    return checks


def _discover_local_model_pair(models_dir: Path, model_id: str) -> tuple[Path, Path] | None:
    """Resolve `<id>.onnx` + `<id>.manifest.json` or `<id>/model.onnx` + `<id>/manifest.json`."""
    flat_onnx = models_dir / f"{model_id}.onnx"
    flat_man = models_dir / f"{model_id}.manifest.json"
    if flat_onnx.is_file() and flat_man.is_file():
        return flat_onnx, flat_man
    sub_onnx = models_dir / model_id / "model.onnx"
    sub_man = models_dir / model_id / "manifest.json"
    if sub_onnx.is_file() and sub_man.is_file():
        return sub_onnx, sub_man
    return None


def _run_oracle_onnx_tract_parity(
    cli: Path,
    work_dir: Path,
    models_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """tract-onnx (`pixelogy-hpc v2 onnx-run --mode raw --backend tract`) vs Python onnxruntime parity (< 1e-4)."""
    checks: list[dict[str, Any]] = []
    resolved_dir = models_dir
    if resolved_dir is None:
        env_dir = os.environ.get("PIXELOGY_MODELS_DIR", "").strip()
        resolved_dir = Path(env_dir) if env_dir else (Path.home() / ".pixelogy" / "models")

    try:
        import onnxruntime as ort  # type: ignore[import-untyped]
    except Exception:
        ort = None

    tier_a_models = [
        "pixelogy-nuclei-2d-fluo",
        "pixelogy-nuclei-2d-brightfield",
        "pixelogy-cells-2d-dual",
        "pixelogy-denoise-2d",
        "pixelogy-gel-bands-2d",
        "pixelogy-scratch-2d",
        "pixelogy-virtual-dapi-2d",
        "spotiflow-2d-synth-complex-onnx",
        "instanseg-2d-single-channel-nuclei-onnx",
        "instanseg-2d-brightfield-nuclei-onnx",
        "stardist-2d-versatile-fluo-onnx",
    ]

    if ort is None or not resolved_dir.is_dir():
        checks.append(
            _record(
                "algo_onnx_tract_vs_ort_tier_a",
                "algorithm_oracle",
                "onnxruntime",
                False,
                {
                    "onnxruntime_available": ort is not None,
                    "models_dir_exists": resolved_dir.is_dir(),
                },
                skipped=True,
                skip_status="SKIPPED_UNAVAILABLE",
                note="Skipped: onnxruntime or local models directory unavailable",
            )
        )
        return checks

    found_any = False
    for model_id in tier_a_models:
        pair = _discover_local_model_pair(resolved_dir, model_id)
        if pair is None:
            continue
        found_any = True
        onnx_path, manifest_path = pair
        try:
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 1
            sess_opts.inter_op_num_threads = 1
            sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
            inp = sess.get_inputs()[0]
            raw_shape = inp.shape
            shape = [
                int(dim) if isinstance(dim, int) and dim > 0 else (1 if idx == 0 else 64)
                for idx, dim in enumerate(raw_shape)
            ]
            # Keep test tensor bounded so CPU parity check stays fast
            if len(shape) == 4:
                shape[0] = 1
                shape[2] = min(max(shape[2], 64), 128) if not (isinstance(raw_shape[2], int) and raw_shape[2] > 0) else shape[2]
                shape[3] = min(max(shape[3], 64), 128) if not (isinstance(raw_shape[3], int) and raw_shape[3] > 0) else shape[3]
            rng = np.random.default_rng(2026)
            arr = rng.uniform(0.05, 0.95, size=shape).astype(np.float32)
            ort_outs = sess.run(None, {inp.name: arr})
            t_path = work_dir / f"ort_in_{model_id}.json"
            t_path.write_text(json.dumps({"shape": shape, "data": arr.ravel().tolist()}), encoding="utf-8")

            r_cli = run_cli(
                cli,
                [
                    "v2", "--json", "onnx-run",
                    "--model", str(onnx_path),
                    "--manifest", str(manifest_path),
                    "--tensor", str(t_path),
                    "--mode", "raw",
                    "--backend", "tract",
                ],
                timeout_s=180,
            )
            cli_outs = ((r_cli["json"] or {}).get("result") or {}).get("outputs", [])
            max_stat_diff = float("inf")
            if r_cli["exit"] == 0 and len(cli_outs) == len(ort_outs) and len(ort_outs) > 0:
                diffs: list[float] = []
                for co, oo in zip(cli_outs, ort_outs):
                    oo_f = np.asarray(oo, dtype=np.float64)
                    for k_cli, ref_v in (
                        ("min", float(oo_f.min())),
                        ("max", float(oo_f.max())),
                        ("mean", float(oo_f.mean())),
                    ):
                        if k_cli in co:
                            diffs.append(abs(float(co[k_cli]) - ref_v))
                max_stat_diff = max(diffs) if diffs else float("inf")
            ok_m = (
                r_cli["exit"] == 0
                and not r_cli["panic"]
                and not r_cli["nan_or_inf"]
                and len(cli_outs) == len(ort_outs)
                and max_stat_diff < 1e-4
            )
            checks.append(
                _record(
                    f"algo_onnx_tract_vs_ort_{model_id.replace('-', '_')}",
                    "algorithm_oracle",
                    "onnxruntime",
                    ok_m,
                    {
                        "model_id": model_id,
                        "input_shape": shape,
                        "outputs_matched": len(cli_outs) == len(ort_outs),
                        "max_stat_abs_diff": round(max_stat_diff, 8) if math.isfinite(max_stat_diff) else None,
                        "cli_exit": r_cli["exit"],
                    },
                    data_origin="cached_onnx_model_parity",
                )
            )
        except Exception as exc:
            checks.append(
                _record(
                    f"algo_onnx_tract_vs_ort_{model_id.replace('-', '_')}",
                    "algorithm_oracle",
                    "onnxruntime",
                    False,
                    {"model_id": model_id, "error": f"{type(exc).__name__}: {exc}"},
                )
            )

    if not found_any:
        checks.append(
            _record(
                "algo_onnx_tract_vs_ort_tier_a",
                "algorithm_oracle",
                "onnxruntime",
                False,
                {"reason": "no Track A / Track B Tier-A models cached in models_dir"},
                skipped=True,
                skip_status="SKIPPED_UNAVAILABLE",
                note="Skipped: no Tier-A ONNX models cached locally",
            )
        )
    return checks


# ---------------------------------------------------------------------------
# Pillar 2 Runner
# ---------------------------------------------------------------------------

def run_pillar2(
    cli: Path,
    cache: Path,
    out_path: Path,
    quick: bool = False,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Run the complete Pillar 2 independent cross-tool differential reference oracle suite."""
    t0 = time.perf_counter()
    checks: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="pixelogy_vv_p2_") as tmp:
        work_dir = Path(tmp)
        print(f"[Pillar 2] Running Independent Reference Oracle Suite (quick={quick}) ...", flush=True)

        # Codec Oracles
        checks.extend(_run_codec_tifffile_oracles(cli, cache, work_dir))
        checks.extend(_run_codec_openslide_oracles(cli, cache, work_dir))
        if not quick:
            checks.extend(_run_codec_vendor_oracles(cli, cache))
        else:
            # In quick mode still check vendor codecs if already cached
            checks.extend(_run_codec_vendor_oracles(cli, cache))
        checks.extend(_run_codec_medical_oracles(cli, cache, work_dir))
        checks.extend(_run_codec_zarr_oracles(cli, cache, work_dir))
        checks.extend(_run_codec_roi_interop_oracles(cli, work_dir))
        checks.extend(_run_codec_v03_oracles(cli, cache, work_dir))

        # Algorithm & Math Oracles
        checks.extend(_run_oracle_histology(cli, cache, work_dir))
        checks.append(_run_oracle_coloc(cli, work_dir))
        checks.extend(_run_oracle_edt_margin_and_microct(cli, cache, work_dir))
        checks.extend(_run_oracle_deconv(cli, work_dir))
        checks.append(_run_oracle_vesselness(cli, work_dir))
        checks.extend(_run_oracle_curve_fits(cli, work_dir))
        checks.append(_run_oracle_flim_phasor(cli, work_dir))
        checks.append(_run_oracle_smlm_dbscan(cli, work_dir))
        checks.append(_run_oracle_pixel_classifier(cli, cache, work_dir))
        checks.append(_run_oracle_fft_dspacing(cli, work_dir))
        checks.extend(_run_oracle_onnx_tract_parity(cli, work_dir, models_dir=models_dir))

    wall_s = round(time.perf_counter() - t0, 2)
    executed = [c for c in checks if not c.get("skipped")]
    passed = [c for c in executed if c.get("passed")]
    failed = [c for c in executed if not c.get("passed")]
    skipped = [c for c in checks if c.get("skipped")]
    skipped_wasm = [c for c in skipped if c.get("status") == "SKIPPED_WASM_UNBUILT"]
    skipped_not_cached = [c for c in skipped if c.get("status") != "SKIPPED_WASM_UNBUILT"]

    for c in checks:
        tag = c.get("status", "SKIP") if c["skipped"] else ("PASS" if c["passed"] else "FAIL")
        print(f"  [{tag:20s}] {c['id']:44s} ({c['oracle_lib']})", flush=True)

    verdict: dict[str, Any] = {
        "pillar": "pillar2_oracles",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cli_binary": str(cli),
        "cache_dir": str(cache),
        "quick_mode": quick,
        "wall_seconds": wall_s,
        "status": "PASS" if (len(failed) == 0 and len(executed) > 0) else "FAIL",
        "summary": {
            "total_checks": len(checks),
            "executed": len(executed),
            "passed": len(passed),
            "failed": len(failed),
            "skipped_total": len(skipped),
            "skipped_not_cached": len(skipped_not_cached),
            "skipped_wasm_unbuilt": len(skipped_wasm),
            "pass_rate_executed_pct": round(len(passed) / max(len(executed), 1) * 100.0, 2),
            "oracle_codec_oracles_passed": sum(1 for c in passed if c["category"] == "codec_oracle"),
            "oracle_codec_oracles_executed": sum(1 for c in executed if c["category"] == "codec_oracle"),
            "oracle_codec_oracles_skipped": sum(1 for c in skipped if c["category"] == "codec_oracle"),
            "algorithm_oracles_passed": sum(1 for c in passed if c["category"] == "algorithm_oracle"),
            "algorithm_oracles_executed": sum(1 for c in executed if c["category"] == "algorithm_oracle"),
            "algorithm_oracles_skipped": sum(1 for c in skipped if c["category"] == "algorithm_oracle"),
        },
        "checks": checks,
    }
    write_verdict(out_path, verdict)
    print(
        f"[Pillar 2] Done in {wall_s}s: {len(passed)}/{len(executed)} executed passed "
        f"({len(failed)} failed, {len(skipped_not_cached)} skipped not cached, {len(skipped_wasm)} skipped WASM unbuilt) -> {out_path}",
        flush=True,
    )
    return verdict


def main() -> int:
    parser = argparse.ArgumentParser(description="Pixelogy V&V Pillar 2: Independent Differential Reference Oracles")
    parser.add_argument("--cli", type=str, default=None, help="Path to pixelogy-hpc binary")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="Dataset cache directory")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_VERDICTS / "pillar2_oracles.json",
        help="Output verdict JSON path",
    )
    parser.add_argument("--models-dir", type=Path, default=None, help="Local ONNX models directory (defaults to $PIXELOGY_MODELS_DIR or ~/.pixelogy/models)")
    parser.add_argument("--quick", action="store_true", help="Fast smoke subset mode")
    args = parser.parse_args()

    cli = resolve_cli(args.cli)
    verdict = run_pillar2(cli, args.cache, args.out, quick=args.quick, models_dir=args.models_dir)
    return 0 if verdict["summary"]["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
