#!/usr/bin/env python3
"""
Pillar 4: Adversarial, Calibration Honesty, Codec Fuzzing, Reviewer #2 Audit &
Manuscript Forensics ROC / Precision-Recall Stress Suite.

Sections:
  1. Calibration Honesty Suite: uncalibrated TIFFs across quantify & V2 assays.
  2. Degenerate & Edge-Case Input Matrix: zeros, flat, 3x3 tile, saturated 16-bit,
     extreme dynamic range, empty arena video, zero-cytoplasm N/C ratio,
     zero-denominator IHC, apoptotic sub-G1 DNA histogram.
  3. Malformed / Truncated Binary Codec Fuzzer: 22 magic-byte families with
     truncated headers, bit-flipped chunks, OOM/dimension bombs, and zero-byte inputs.
  4. 11-Rule Reviewer #2 Audit Matrix (`pixelogy-hpc audit`): positive & negative
     `IntegrityAuditInput` JSONs covering INT-001 through INT-011 + `--allow-flagged`.
  5. Manuscript Forensics ROC / Precision-Recall Suite (`pixelogy-hpc scan-manuscript`):
     lossless vs lossy negative controls + 17-perturbation positive-control matrix.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import io
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
from PIL import Image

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
        find_non_null_physical_fields,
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
        find_non_null_physical_fields,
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


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _record(
    check_id: str,
    section: str,
    passed: bool,
    metrics: dict[str, Any],
    *,
    tolerance: str = "strict_invariant",
    latency_ms: float | None = None,
    dataset: str | None = None,
    note: str = "",
    skipped: bool = False,
    skip_status: str | None = None,
) -> dict[str, Any]:
    eff_status = (skip_status or "SKIPPED") if skipped else ("PASS" if bool(passed) else "FAIL")
    item = make_check(
        check_id=check_id,
        domain="pillar4_adversarial_forensics",
        assay=section,
        tier="T1",
        passed=bool(passed) and not skipped,
        metrics=metrics,
        tolerance=tolerance,
        latency_ms=latency_ms,
        dataset=dataset,
        note=note or section,
        skipped=skipped,
        status=eff_status,
    )
    item["id"] = check_id
    item["section"] = section
    return item


def _run_node_wasm(script_body: str, stdin_payload: dict[str, Any], timeout_s: int = 30) -> dict[str, Any]:
    node = shutil.which("node")
    if not node or not WASM_JS.exists() or not WASM_BIN.exists():
        return {"ok": False, "wasm_unbuilt": True, "error": "node or pixelogy_wasm artifacts unavailable"}
    header = (
        "import fs from 'fs';\n"
        f"import init, * as wasm from {json.dumps(str(WASM_JS))};\n"
        f"await init({{ module_or_path: fs.readFileSync({json.dumps(str(WASM_BIN))}) }});\n"
        "const input = JSON.parse(fs.readFileSync(0, 'utf8') || '{}');\n"
    )
    proc = subprocess.run(
        [node, "--input-type=module", "-e", header + script_body],
        input=json.dumps(stdin_payload),
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        return {"ok": False, "wasm_unbuilt": False, "error": (proc.stderr or proc.stdout).strip()[:300]}
    try:
        return {"ok": True, "wasm_unbuilt": False, "data": json.loads(proc.stdout)}
    except Exception as exc:
        return {"ok": False, "wasm_unbuilt": False, "error": f"JSON parse error: {exc}"}


def _write_uncalibrated_tiff(path: Path, arr: np.ndarray) -> Path:
    """Write a truly tagless raw TIFF (zero XResolution/YResolution/ResolutionUnit tags)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if arr.ndim == 3 and arr.shape[-1] == 3:
        Image.fromarray(arr.astype(np.uint8), mode="RGB").save(path, format="TIFF")
    elif arr.ndim == 3:
        frames = [Image.fromarray(arr[z]) for z in range(arr.shape[0])]
        frames[0].save(path, format="TIFF", save_all=True, append_images=frames[1:])
    else:
        Image.fromarray(arr).save(path, format="TIFF")
    return path


def _write_bi_rgb_avi(frames_gray: list[np.ndarray], out_path: Path, fps: int = 10) -> Path:
    """Write a clean uncompressed 8-bit grayscale BI_RGB RIFF/AVI container."""
    h, w = frames_gray[0].shape[:2]
    n_frames = len(frames_gray)

    def riff_chunk(fourcc: bytes, payload: bytes) -> bytes:
        pad = b"\x00" if (len(payload) & 1) else b""
        return fourcc + struct.pack("<I", len(payload)) + payload + pad

    def riff_list(list_type: bytes, body: bytes) -> bytes:
        return riff_chunk(b"LIST", list_type + body)

    row_stride = (w + 3) & ~3
    encoded_frames: list[bytes] = []
    for fr in frames_gray:
        rows = []
        for y in range(h - 1, -1, -1):
            row = fr[y].astype(np.uint8).tobytes()
            if len(row) < row_stride:
                row += b"\x00" * (row_stride - len(row))
            rows.append(row)
        encoded_frames.append(b"".join(rows))
    palette = b"".join(struct.pack("<BBBB", i, i, i, 0) for i in range(256))
    img_size = row_stride * h
    us_per_frame = int(round(1_000_000 / fps))
    avih = struct.pack(
        "<14I",
        us_per_frame, 0, 0, 0x10, n_frames, 0, 1, img_size, w, h, 0, 0, 0, 0,
    )
    strh = struct.pack(
        "<4s4sIHHIIIIIIII4h",
        b"vids", b"DIB ", 0, 0, 0, 0, 1, fps, 0, n_frames, img_size, 0, 0, 0, 0, w, h,
    )
    strf = struct.pack(
        "<IiiHH4sIIiii",
        40, w, h, 1, 8, b"\x00\x00\x00\x00", img_size, 0, 0, 256, 0,
    ) + palette
    strl = riff_list(b"strl", riff_chunk(b"strh", strh) + riff_chunk(b"strf", strf))
    hdrl = riff_list(b"hdrl", riff_chunk(b"avih", avih) + strl)
    movi = riff_list(b"movi", b"".join(riff_chunk(b"00db", fb) for fb in encoded_frames))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(riff_chunk(b"RIFF", b"AVI " + hdrl + movi))
    return out_path


def _find_cached_files(cache: Path, exts: tuple[str, ...], hints: list[str] | None = None, limit: int = 50) -> list[Path]:
    if not cache.exists():
        return []
    out: list[Path] = []
    ext_set = {e.lower() for e in exts}
    skip_dirs = {"uv", "uv-python", "npm", "pip", "_zips", "v2_derived", "v2_manuscript_stress"}
    for root, dirnames, filenames in os.walk(cache):
        dirnames[:] = [d for d in sorted(dirnames) if not d.startswith(".") and d not in skip_dirs]
        rpath = Path(root)
        for fn in sorted(filenames):
            if fn.startswith("."):
                continue
            p = rpath / fn
            if p.suffix.lower() not in ext_set:
                continue
            if hints:
                try:
                    rel_low = str(p.relative_to(cache)).lower()
                except ValueError:
                    rel_low = p.name.lower()
                if not any(h.lower() in rel_low for h in hints):
                    continue
            if p.is_file() and p.stat().st_size > 0:
                out.append(p)
                if len(out) >= limit:
                    return out
    return out


# ---------------------------------------------------------------------------
# Section 1: Calibration Honesty Suite
# ---------------------------------------------------------------------------

def _run_calibration_honesty_suite(cli: Path, work_dir: Path) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    rng = np.random.default_rng(4101)

    # Uncalibrated 2D 16-bit grayscale image with bright blobs
    h, w = 128, 128
    yy, xx = np.mgrid[0:h, 0:w]
    img2d = rng.integers(100, 300, size=(h, w), dtype=np.uint16)
    for cy, cx in [(32, 32), (32, 92), (92, 36), (92, 90), (64, 64)]:
        img2d[((yy - cy) ** 2 + (xx - cx) ** 2) <= 12**2] = 28000
    uncal_2d = _write_uncalibrated_tiff(work_dir / "uncal_2d_u16.tif", img2d)

    # Uncalibrated 2D RGB brightfield image
    rgb = np.full((128, 128, 3), 235, dtype=np.uint8)
    for cy, cx in [(40, 40), (85, 85), (45, 90)]:
        m = ((yy - cy) ** 2 + (xx - cx) ** 2) <= 14**2
        rgb[m] = [110, 75, 55]  # brown DAB-like stain
    uncal_rgb = _write_uncalibrated_tiff(work_dir / "uncal_rgb_u8.tif", rgb)

    # Uncalibrated 3D Z-stack (16-bit)
    vol3d = np.full((12, 64, 64), 100, dtype=np.uint16)
    zz, y3, x3 = np.mgrid[0:12, 0:64, 0:64]
    vol3d[((zz - 6) ** 2 + (y3 - 32) ** 2 + (x3 - 32) ** 2) <= 16] = 32000
    uncal_3d = _write_uncalibrated_tiff(work_dir / "uncal_3d_u16.tif", vol3d)

    # 1A. quantify --mode segment
    r = run_cli(cli, ["quantify", str(uncal_2d), "--mode", "segment", "--json"], timeout_s=60)
    j = r["json"] or {}
    m = j.get("metrics", {})
    leaks_seg = find_non_null_physical_fields(m)
    ok = (
        r["exit"] == 0
        and not r["panic"]
        and not r["nan_or_inf"]
        and j.get("um_per_px") is None
        and j.get("calibration_source") == "uncalibrated"
        and m.get("calibrated") is False
        and m.get("units") == "px"
        and (m.get("physical_metrics") or {}).get("status") == "refused"
        and len(leaks_seg) == 0
    )
    checks.append(
        _record(
            "cal_honesty_quantify_segment",
            "calibration_honesty",
            ok,
            {
                "um_per_px": j.get("um_per_px"),
                "calibration_source": j.get("calibration_source"),
                "metrics_calibrated": m.get("calibrated"),
                "units": m.get("units"),
                "physical_metrics": m.get("physical_metrics"),
                "leaked_physical_fields": leaks_seg,
            },
            latency_ms=r["ms"],
        )
    )

    # 1B. quantify --mode spatial
    r = run_cli(cli, ["quantify", str(uncal_2d), "--mode", "spatial", "--json"], timeout_s=60)
    j = r["json"] or {}
    m = j.get("metrics", {})
    leaks_sp = find_non_null_physical_fields(m)
    ok = (
        r["exit"] == 0
        and not r["panic"]
        and not r["nan_or_inf"]
        and j.get("um_per_px") is None
        and m.get("calibrated") is False
        and m.get("ripley_k_l") is None
        and (m.get("physical_metrics") or {}).get("status") == "refused"
        and len(leaks_sp) == 0
    )
    checks.append(
        _record(
            "cal_honesty_quantify_spatial",
            "calibration_honesty",
            ok,
            {
                "um_per_px": j.get("um_per_px"),
                "metrics_calibrated": m.get("calibrated"),
                "ripley_k_l": m.get("ripley_k_l"),
                "physical_metrics": m.get("physical_metrics"),
                "leaked_physical_fields": leaks_sp,
            },
            latency_ms=r["ms"],
        )
    )

    # 1C. quantify --mode histology --stain hdab
    r = run_cli(cli, ["quantify", str(uncal_rgb), "--mode", "histology", "--stain", "hdab", "--json"], timeout_s=60)
    j = r["json"] or {}
    m = j.get("metrics", {})
    leaks_hist = find_non_null_physical_fields(m)
    ok = (
        r["exit"] == 0
        and not r["panic"]
        and not r["nan_or_inf"]
        and j.get("um_per_px") is None
        and j.get("calibration_source") == "uncalibrated"
        and m.get("um_per_px") is None
        and m.get("tissue_area_mm2") is None
        and m.get("positive_area_mm2") is None
        and m.get("nuclei_per_mm2") is None
        and (m.get("calibrated") is False if "calibrated" in m else True)
        and len(leaks_hist) == 0
    )
    checks.append(
        _record(
            "cal_honesty_quantify_histology",
            "calibration_honesty",
            ok,
            {
                "um_per_px": m.get("um_per_px"),
                "calibrated": m.get("calibrated"),
                "tissue_area_mm2": m.get("tissue_area_mm2"),
                "positive_area_mm2": m.get("positive_area_mm2"),
                "nuclei_per_mm2": m.get("nuclei_per_mm2"),
                "leaked_physical_fields": leaks_hist,
            },
            latency_ms=r["ms"],
        )
    )

    # 1D. quantify --mode spheroid
    r = run_cli(cli, ["quantify", str(uncal_2d), "--mode", "spheroid", "--json"], timeout_s=60)
    j = r["json"] or {}
    m = j.get("metrics", {})
    leaks_sph = find_non_null_physical_fields(m)
    ok = (
        r["exit"] == 0
        and not r["panic"]
        and not r["nan_or_inf"]
        and j.get("um_per_px") is None
        and m.get("calibrated") is False
        and m.get("area_um2") is None
        and m.get("equiv_diameter_um") is None
        and len(leaks_sph) == 0
    )
    checks.append(
        _record(
            "cal_honesty_quantify_spheroid",
            "calibration_honesty",
            ok,
            {
                "calibrated": m.get("calibrated"),
                "units": m.get("units"),
                "area_um2": m.get("area_um2"),
                "equiv_diameter_um": m.get("equiv_diameter_um"),
                "leaked_physical_fields": leaks_sph,
            },
            latency_ms=r["ms"],
        )
    )

    # 1E. v2 objects3d
    r = run_cli(cli, ["v2", "--json", "objects3d", str(uncal_3d)], timeout_s=60)
    rj = (r["json"] or {}).get("result", {}) if isinstance(r["json"], dict) else {}
    objs = rj.get("objects", [])
    no_um_in_objs = all(o.get("volume_um3") is None and o.get("surface_area_um2") is None for o in objs)
    leaks_o3d = find_non_null_physical_fields(rj)
    ok = (
        r["exit"] == 0
        and not r["panic"]
        and not r["nan_or_inf"]
        and rj.get("calibrated") is False
        and rj.get("voxel_size_um") is None
        and (rj.get("physical_metrics") or {}).get("status") == "refused"
        and no_um_in_objs
        and len(leaks_o3d) == 0
    )
    checks.append(
        _record(
            "cal_honesty_v2_objects3d",
            "calibration_honesty",
            ok,
            {
                "calibrated": rj.get("calibrated"),
                "voxel_size_um": rj.get("voxel_size_um"),
                "physical_metrics": rj.get("physical_metrics"),
                "object_count": rj.get("object_count"),
                "objects_physical_null": no_um_in_objs,
                "leaked_physical_fields": leaks_o3d,
            },
            latency_ms=r["ms"],
        )
    )

    # 1F. v2 tumor-margin-bands (uncalibrated -> calibrated==False/refused, distance_units=="px", zero non-null physical fields)
    r = run_cli(
        cli,
        [
            "v2",
            "--json",
            "tumor-margin-bands",
            str(uncal_2d),
            "--polygon",
            json.dumps([[30.0, 30.0], [90.0, 30.0], [90.0, 90.0], [30.0, 90.0]]),
            "--edges",
            json.dumps([-20.0, 0.0, 20.0]),
            "--cells",
            json.dumps([{"x_px": 50.0, "y_px": 50.0, "phenotype": "CD8+"}, {"x_px": 100.0, "y_px": 50.0, "phenotype": "CD8+"}]),
        ],
        timeout_s=60,
    )
    rj = (r["json"] or {}).get("result", {}) if isinstance(r["json"], dict) else {}
    bands = rj.get("bands", [])
    bands_null = all(
        b.get("area_um2") is None and b.get("area_mm2") is None and b.get("cells_per_mm2") is None
        for b in bands
    )
    leaks_tmb = find_non_null_physical_fields(rj)
    tmb_ruo_ok = (
        isinstance(r["json"], dict)
        and r["json"].get("ruo_notice") == EXPECTED_RUO_NOTICE
        and "research use only" in str(rj.get("ruo_notice", "")).lower()
    )
    ok = (
        r["exit"] == 0
        and not r["panic"]
        and not r["nan_or_inf"]
        and tmb_ruo_ok
        and rj.get("um_per_px") is None
        and (rj.get("calibrated") is False or rj.get("calibration_status") == "refused")
        and rj.get("distance_units") == "px"
        and rj.get("region_area_mm2") is None
        and bands_null
        and len(leaks_tmb) == 0
    )
    checks.append(
        _record(
            "cal_honesty_v2_tumor_margin_bands",
            "calibration_honesty",
            ok,
            {
                "um_per_px": rj.get("um_per_px"),
                "calibrated": rj.get("calibrated"),
                "calibration_status": rj.get("calibration_status"),
                "distance_units": rj.get("distance_units"),
                "region_area_mm2": rj.get("region_area_mm2"),
                "bands_physical_null": bands_null,
                "leaked_physical_fields": leaks_tmb,
            },
            latency_ms=r["ms"],
        )
    )

    # 1G. v2 fish (strict: calibrated MUST be False AND all physical fields None when uncalibrated!)
    r = run_cli(cli, ["v2", "--json", "fish", str(uncal_2d)], timeout_s=60)
    rj = (r["json"] or {}).get("result", {}) if isinstance(r["json"], dict) else {}
    leaks_fish = find_non_null_physical_fields(rj)
    ok = (
        r["exit"] == 0
        and not r["panic"]
        and not r["nan_or_inf"]
        and check_ruo_notice(r["json"])
        and rj.get("calibrated") is False
        and len(leaks_fish) == 0
    )
    checks.append(
        _record(
            "cal_honesty_v2_fish",
            "calibration_honesty",
            ok,
            {
                "ruo_notice_ok": check_ruo_notice(r["json"]),
                "calibrated_field": rj.get("calibrated"),
                "cell_count": rj.get("cell_count"),
                "leaked_physical_fields": leaks_fish,
            },
            tolerance="calibrated == False and zero non-null physical (*_um, *_mm2, etc.) fields",
            latency_ms=r["ms"],
        )
    )

    # 1H. v2 pathology --assay ihc (strict: calibrated MUST be False AND all physical fields None!)
    r = run_cli(
        cli,
        ["v2", "--json", "pathology", "--assay", "ihc", "--input", str(uncal_rgb), "--params", json.dumps({"mode": "ki67"})],
        timeout_s=60,
    )
    rj = (r["json"] or {}).get("result", {}) if isinstance(r["json"], dict) else {}
    leaks_ihc = find_non_null_physical_fields(rj)
    ok = (
        r["exit"] == 0
        and not r["panic"]
        and not r["nan_or_inf"]
        and check_ruo_notice(r["json"])
        and rj.get("calibrated") is False
        and rj.get("tissue_area_mm2") is None
        and len(leaks_ihc) == 0
    )
    checks.append(
        _record(
            "cal_honesty_v2_pathology_ihc",
            "calibration_honesty",
            ok,
            {
                "ruo_notice_ok": check_ruo_notice(r["json"]),
                "calibrated_field": rj.get("calibrated"),
                "tissue_area_mm2": rj.get("tissue_area_mm2"),
                "total_cells": rj.get("total_cells"),
                "leaked_physical_fields": leaks_ihc,
            },
            tolerance="calibrated == False and zero non-null physical (*_um, *_mm2, etc.) fields",
            latency_ms=r["ms"],
        )
    )

    # 1I. v2 em --assay vesicles & v2 preclinical --assay micro-ct (strict: calibrated==False AND all physical fields None!)
    r_em = run_cli(cli, ["v2", "--json", "em", "--assay", "vesicles", str(uncal_2d)], timeout_s=60)
    rem = (r_em["json"] or {}).get("result", {}) if isinstance(r_em["json"], dict) else {}
    leaks_em = find_non_null_physical_fields(rem)
    ok_em = (
        r_em["exit"] == 0
        and not r_em["panic"]
        and not r_em["nan_or_inf"]
        and rem.get("calibrated") is False
        and len(leaks_em) == 0
    )
    checks.append(
        _record(
            "cal_honesty_v2_em_vesicles",
            "calibration_honesty",
            ok_em,
            {
                "exit": r_em["exit"],
                "calibrated_field": rem.get("calibrated"),
                "particle_count": rem.get("particle_count"),
                "leaked_physical_fields": leaks_em,
            },
            tolerance="calibrated == False and zero non-null physical (*_nm, nm_per_px, etc.) fields when uncalibrated",
            latency_ms=r_em["ms"],
        )
    )

    r_pc = run_cli(cli, ["v2", "--json", "preclinical", "--assay", "micro-ct", str(uncal_3d)], timeout_s=60)
    rpc = (r_pc["json"] or {}).get("result", {}) if isinstance(r_pc["json"], dict) else {}
    leaks_pc = find_non_null_physical_fields(rpc)
    ok_pc = (
        r_pc["exit"] == 0
        and not r_pc["panic"]
        and not r_pc["nan_or_inf"]
        and check_ruo_notice(r_pc["json"])
        and rpc.get("calibrated") is False
        and rpc.get("voxel_size_um") is None
        and len(leaks_pc) == 0
    )
    checks.append(
        _record(
            "cal_honesty_v2_preclinical_micro_ct",
            "calibration_honesty",
            ok_pc,
            {
                "exit": r_pc["exit"],
                "ruo_notice_ok": check_ruo_notice(r_pc["json"]),
                "calibrated_field": rpc.get("calibrated"),
                "voxel_size_um": rpc.get("voxel_size_um"),
                "leaked_physical_fields": leaks_pc,
            },
            tolerance="calibrated == False, voxel_size_um == None, and zero non-null *_um physical fields when uncalibrated",
            latency_ms=r_pc["ms"],
        )
    )

    # 1J. TIFF with ResolutionUnit=1 (RESUNIT_NONE = no absolute physical unit per TIFF 6.0 spec).
    resunit_none_tif = work_dir / "uncal_resunit_none.tif"
    tifffile.imwrite(str(resunit_none_tif), img2d)
    r_rn = run_cli(cli, ["quantify", str(resunit_none_tif), "--mode", "segment", "--json"], timeout_s=60)
    j_rn = r_rn["json"] or {}
    m_rn = j_rn.get("metrics", {})
    leaks_rn = find_non_null_physical_fields(m_rn)
    ok_rn = (
        r_rn["exit"] == 0
        and not r_rn["panic"]
        and not r_rn["nan_or_inf"]
        and j_rn.get("um_per_px") is None
        and m_rn.get("calibrated") is False
        and m_rn.get("units") == "px"
        and len(leaks_rn) == 0
    )
    checks.append(
        _record(
            "cal_honesty_tiff_resunit_none_no_um_fabrication",
            "calibration_honesty",
            ok_rn,
            {
                "um_per_px": j_rn.get("um_per_px"),
                "calibration_source": j_rn.get("calibration_source"),
                "metrics_calibrated": m_rn.get("calibrated"),
                "units": m_rn.get("units"),
                "physical_metrics": m_rn.get("physical_metrics"),
                "leaked_physical_fields": leaks_rn,
            },
            tolerance="TIFF ResolutionUnit=1 (NONE) must yield um_per_px=null, calibrated=false, and zero physical leaks",
            latency_ms=r_rn["ms"],
            note="Tests TIFF 6.0 ResolutionUnit=1 (RESUNIT_NONE) calibration honesty",
        )
    )

    return checks


# ---------------------------------------------------------------------------
# Section 2: Degenerate & Edge-Case Input Matrix
# ---------------------------------------------------------------------------

def _run_degenerate_edge_cases(cli: Path, work_dir: Path) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []

    # 2A. All-zero 64x64 image
    zero_tif = _write_uncalibrated_tiff(work_dir / "deg_zero_u16.tif", np.zeros((64, 64), dtype=np.uint16))
    r_z_seg = run_cli(cli, ["quantify", str(zero_tif), "--mode", "segment", "--json"], timeout_s=30)
    r_z_blt = run_cli(cli, ["quantify", str(zero_tif), "--mode", "blot", "--json"], timeout_s=30)
    r_z_ves = run_cli(cli, ["v2", "--json", "vesselness", str(zero_tif)], timeout_s=30)
    ok_zero = all(not x["panic"] and not x["nan_or_inf"] for x in (r_z_seg, r_z_blt, r_z_ves))
    checks.append(
        _record(
            "edge_all_zero_image",
            "degenerate_edge_case",
            ok_zero,
            {
                "segment_exit": r_z_seg["exit"],
                "blot_exit": r_z_blt["exit"],
                "vesselness_exit": r_z_ves["exit"],
                "any_panic": any(x["panic"] for x in (r_z_seg, r_z_blt, r_z_ves)),
                "any_nan_inf": any(x["nan_or_inf"] for x in (r_z_seg, r_z_blt, r_z_ves)),
            },
        )
    )

    # 2B. Constant flat 64x64 image (value 128)
    flat_tif = _write_uncalibrated_tiff(work_dir / "deg_flat_u8.tif", np.full((64, 64), 128, dtype=np.uint8))
    r_f_seg = run_cli(cli, ["quantify", str(flat_tif), "--mode", "segment", "--json"], timeout_s=30)
    r_f_blt = run_cli(cli, ["quantify", str(flat_tif), "--mode", "blot", "--json"], timeout_s=30)
    r_f_ves = run_cli(cli, ["v2", "--json", "vesselness", str(flat_tif)], timeout_s=30)
    ok_flat = all(not x["panic"] and not x["nan_or_inf"] for x in (r_f_seg, r_f_blt, r_f_ves))
    checks.append(
        _record(
            "edge_constant_flat_image",
            "degenerate_edge_case",
            ok_flat,
            {
                "segment_exit": r_f_seg["exit"],
                "blot_exit": r_f_blt["exit"],
                "vesselness_exit": r_f_ves["exit"],
                "any_panic": any(x["panic"] for x in (r_f_seg, r_f_blt, r_f_ves)),
                "any_nan_inf": any(x["nan_or_inf"] for x in (r_f_seg, r_f_blt, r_f_ves)),
            },
        )
    )

    # 2C. Tiny 3x3 tile (smart-wand, quantify, classify-pixels)
    tiny_arr = np.array([[10, 20, 30], [40, 200, 50], [60, 70, 80]], dtype=np.uint8)
    tiny_tif = _write_uncalibrated_tiff(work_dir / "deg_tiny_3x3.tif", tiny_arr)
    r_t_seg = run_cli(cli, ["quantify", str(tiny_tif), "--mode", "segment", "--json"], timeout_s=30)
    r_t_wand = run_cli(cli, ["v2", "--json", "smart-wand", str(tiny_tif), "--seeds", "[[1,1]]"], timeout_s=30)
    tiny_samples = json.dumps([{"x": 0, "y": 0, "class_id": 1}, {"x": 1, "y": 1, "class_id": 2}, {"x": 2, "y": 2, "class_id": 1}])
    r_t_clf = run_cli(cli, ["v2", "--json", "classify-pixels", str(tiny_tif), "--samples", tiny_samples], timeout_s=30)
    ok_tiny = all(not x["panic"] and not x["nan_or_inf"] for x in (r_t_seg, r_t_wand, r_t_clf))
    checks.append(
        _record(
            "edge_tiny_3x3_tile",
            "degenerate_edge_case",
            ok_tiny,
            {
                "quantify_exit": r_t_seg["exit"],
                "smart_wand_exit": r_t_wand["exit"],
                "classify_pixels_exit": r_t_clf["exit"],
                "any_panic": any(x["panic"] for x in (r_t_seg, r_t_wand, r_t_clf)),
            },
        )
    )

    # 2D. Saturated 16-bit (65535 plateau)
    sat_arr = np.full((64, 64), 1000, dtype=np.uint16)
    sat_arr[16:48, 16:48] = 65535
    sat_tif = _write_uncalibrated_tiff(work_dir / "deg_sat_u16.tif", sat_arr)
    r_sat_q = run_cli(cli, ["quantify", str(sat_tif), "--mode", "segment", "--json"], timeout_s=30)
    r_sat_a = run_cli(cli, ["audit", str(sat_tif), "--json"], timeout_s=30)
    sat_cnt = ((r_sat_q["json"] or {}).get("plane0_saturation") or {}).get("saturated_pixel_count", 0)
    audit_codes = [f.get("code") for f in ((r_sat_a["json"] or {}).get("report") or {}).get("findings", [])]
    ok_sat = (
        r_sat_q["exit"] == 0
        and not r_sat_q["panic"]
        and not r_sat_q["nan_or_inf"]
        and int(sat_cnt) >= 1024
        and r_sat_a["exit"] == 4
        and "INT-001" in audit_codes
    )
    checks.append(
        _record(
            "edge_saturated_u16_65535",
            "degenerate_edge_case",
            ok_sat,
            {
                "saturated_pixel_count": sat_cnt,
                "audit_exit": r_sat_a["exit"],
                "audit_codes": audit_codes,
            },
        )
    )

    # 2E. Extreme dynamic range (float32 1e-6 to 1e6)
    edr_arr = np.full((64, 64), 1e-6, dtype=np.float32)
    edr_arr[20:44, 20:44] = 1e6
    edr_tif = work_dir / "deg_extreme_dr_f32.tif"
    save_tiff_f32(edr_tif, edr_arr)
    r_edr_q = run_cli(cli, ["quantify", str(edr_tif), "--mode", "segment", "--json"], timeout_s=30)
    r_edr_d = run_cli(cli, ["v2", "--json", "deconv", str(edr_tif), "--iterations", "5"], timeout_s=30)
    ok_edr = all(not x["panic"] and not x["nan_or_inf"] for x in (r_edr_q, r_edr_d))
    checks.append(
        _record(
            "edge_extreme_dynamic_range_f32",
            "degenerate_edge_case",
            ok_edr,
            {
                "quantify_exit": r_edr_q["exit"],
                "deconv_exit": r_edr_d["exit"],
                "any_panic": r_edr_q["panic"] or r_edr_d["panic"],
                "any_nan_inf": r_edr_q["nan_or_inf"] or r_edr_d["nan_or_inf"],
            },
        )
    )

    # 2F. Empty arena video (must NOT report 100% freezing!)
    empty_frames = [np.full((64, 64), 180, dtype=np.uint8) for _ in range(12)]
    empty_avi = _write_bi_rgb_avi(empty_frames, work_dir / "deg_empty_arena.avi", fps=10)
    r_ar = run_cli(
        cli,
        ["v2", "--json", "physio", "--assay", "arena", "--input", str(empty_avi), "--params", json.dumps({"fps": 10.0})],
        timeout_s=30,
    )
    rar = (r_ar["json"] or {}).get("result", {}) if isinstance(r_ar["json"], dict) else {}
    freezing_pct = rar.get("freezing_pct", 100.0)
    insuff = rar.get("insufficient_detection")
    ok_arena = (
        not r_ar["panic"]
        and not r_ar["nan_or_inf"]
        and (
            (r_ar["exit"] == 0 and insuff is True and float(freezing_pct) < 100.0)
            or (r_ar["exit"] != 0)
        )
    )
    checks.append(
        _record(
            "edge_empty_arena_no_fake_100pct_freezing",
            "degenerate_edge_case",
            ok_arena,
            {
                "exit": r_ar["exit"],
                "insufficient_detection": insuff,
                "detected_frames": rar.get("detected_frames"),
                "freezing_pct": freezing_pct,
            },
            latency_ms=r_ar["ms"],
        )
    )

    # 2G. Zero-cytoplasm fluorescence image (must return null N/C ratio, never 1e7 or Inf)
    wasm_nc = _run_node_wasm(
        """
        const out = JSON.parse(wasm.run_nc_translocation_json(
          new Float64Array(input.signal),
          new Uint32Array(input.nuc),
          new Uint32Array(input.cyto),
          input.bg
        ));
        console.log(JSON.stringify(out));
        """,
        {
            # 4x4 image: 2x2 nucleus (label 1, signal 500), 0 cytoplasm pixels or cyto <= bg
            "signal": [500, 500, 10, 10, 500, 500, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10],
            "nuc": [1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            "cyto": [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            "bg": 10.0,
        },
    )
    if wasm_nc["ok"]:
        cells_nc = wasm_nc["data"]
        c0 = cells_nc[0] if isinstance(cells_nc, list) and cells_nc else {}
        ok_nc = (
            not has_nan_or_inf(cells_nc)
            and c0.get("nc_ratio") is None
            and c0.get("log2_nc_ratio") is None
        )
        checks.append(
            _record(
                "edge_zero_cytoplasm_null_nc_ratio",
                "degenerate_edge_case",
                ok_nc,
                {
                    "nc_ratio": c0.get("nc_ratio"),
                    "log2_nc_ratio": c0.get("log2_nc_ratio"),
                    "cell_count": len(cells_nc) if isinstance(cells_nc, list) else 0,
                },
            )
        )
    else:
        is_unb = bool(wasm_nc.get("wasm_unbuilt"))
        checks.append(
            _record(
                "edge_zero_cytoplasm_null_nc_ratio",
                "degenerate_edge_case",
                False,
                {"error": wasm_nc["error"], "wasm_unbuilt": is_unb},
                skipped=is_unb,
                skip_status="SKIPPED_WASM_UNBUILT" if is_unb else None,
            )
        )

    # 2H. Zero-denominator IHC (pure white glass slide RGB = 255)
    white_tif = _write_uncalibrated_tiff(work_dir / "deg_white_glass_ihc.tif", np.full((64, 64, 3), 255, dtype=np.uint8))
    r_ihc_q = run_cli(cli, ["quantify", str(white_tif), "--mode", "histology", "--stain", "hdab", "--json"], timeout_s=30)
    r_ihc_v2 = run_cli(cli, ["v2", "--json", "pathology", "--assay", "ihc", "--input", str(white_tif), "--params", json.dumps({"mode": "ki67"})], timeout_s=30)
    m_ihc = (r_ihc_q["json"] or {}).get("metrics", {}) if isinstance(r_ihc_q["json"], dict) else {}
    ok_ihc = (
        not r_ihc_q["panic"]
        and not r_ihc_q["nan_or_inf"]
        and not r_ihc_v2["panic"]
        and not r_ihc_v2["nan_or_inf"]
        and int(m_ihc.get("tissue_area_px", 0)) == 0
    )
    checks.append(
        _record(
            "edge_zero_denominator_ihc_white_glass",
            "degenerate_edge_case",
            ok_ihc,
            {
                "quantify_exit": r_ihc_q["exit"],
                "pathology_v2_exit": r_ihc_v2["exit"],
                "tissue_area_px": m_ihc.get("tissue_area_px"),
                "pixel_h_score": m_ihc.get("pixel_h_score"),
            },
        )
    )

    # 2I. Apoptotic sub-G1 DNA histogram
    rng_dna = np.random.default_rng(4209)
    sub_g1 = rng_dna.normal(320.0, 40.0, size=25)
    g1 = rng_dna.normal(1000.0, 55.0, size=180)
    s_phase = rng_dna.uniform(1180.0, 1820.0, size=45)
    g2m = rng_dna.normal(2000.0, 85.0, size=70)
    dapi_vals = np.clip(np.concatenate([sub_g1, g1, s_phase, g2m]), 50.0, 5000.0)
    areas_vals = np.full(len(dapi_vals), 120.0, dtype=np.float64)
    wasm_cc = _run_node_wasm(
        """
        const out = JSON.parse(wasm.run_cell_cycle_dna_json(
          new Float64Array(input.dapi),
          new Float64Array(input.areas)
        ));
        console.log(JSON.stringify(out));
        """,
        {"dapi": dapi_vals.tolist(), "areas": areas_vals.tolist()},
    )
    if wasm_cc["ok"]:
        cc = wasm_cc["data"]
        sg1_cnt = int(cc.get("sub_g1_count", 0))
        ok_cc = not has_nan_or_inf(cc) and 20 <= sg1_cnt <= 30 and float(cc.get("sub_g1_pct", 0.0)) > 5.0
        checks.append(
            _record(
                "edge_apoptotic_sub_g1_dna_histogram",
                "degenerate_edge_case",
                ok_cc,
                {
                    "injected_sub_g1": 25,
                    "detected_sub_g1_count": sg1_cnt,
                    "sub_g1_pct": round(float(cc.get("sub_g1_pct", 0.0)), 2),
                    "g1_peak_intensity": round(float(cc.get("g1_peak_intensity", 0.0)), 2) if isinstance(cc.get("g1_peak_intensity"), (int, float)) else None,
                },
            )
        )
    else:
        is_unb = bool(wasm_cc.get("wasm_unbuilt"))
        checks.append(
            _record(
                "edge_apoptotic_sub_g1_dna_histogram",
                "degenerate_edge_case",
                False,
                {"error": wasm_cc["error"], "wasm_unbuilt": is_unb},
                skipped=is_unb,
                skip_status="SKIPPED_WASM_UNBUILT" if is_unb else None,
            )
        )

    return checks


# ---------------------------------------------------------------------------
# Section 3: Malformed / Truncated Binary Codec Fuzzer (22 Magic Families)
# ---------------------------------------------------------------------------

def _build_fuzz_corpus(fuzz_dir: Path, quick: bool = False) -> list[tuple[str, str, Path]]:
    """Generate truncated, bit-flipped, OOM-dimension-bomb, and zero-byte fuzz payloads."""
    fuzz_dir.mkdir(parents=True, exist_ok=True)
    cases: list[tuple[str, str, Path]] = []

    # Minimal valid TIFF OOM bomb helper: ImageWidth=2_000_000_000, ImageLength=2_000_000_000
    def make_tiff_oom(bigtiff: bool = False) -> bytes:
        if not bigtiff:
            # Classic TIFF LE: header(8) + IFD at 8: 4 entries
            ifd = struct.pack("<H", 4)
            ifd += struct.pack("<HHII", 256, 4, 1, 2_000_000_000)  # ImageWidth
            ifd += struct.pack("<HHII", 257, 4, 1, 2_000_000_000)  # ImageLength
            ifd += struct.pack("<HHII", 258, 3, 1, 16)             # BitsPerSample
            ifd += struct.pack("<HHII", 273, 4, 1, 64)             # StripOffsets
            ifd += struct.pack("<I", 0)
            return b"II*\x00" + struct.pack("<I", 8) + ifd + b"\x00" * 16
        else:
            # BigTIFF LE: header(16) + IFD at 16
            ifd = struct.pack("<Q", 3)
            ifd += struct.pack("<HHQQ", 256, 4, 1, 2_000_000_000)
            ifd += struct.pack("<HHQQ", 257, 4, 1, 2_000_000_000)
            ifd += struct.pack("<HHQQ", 258, 3, 1, 16)
            ifd += struct.pack("<Q", 0)
            return b"II+\x00\x08\x00\x00\x00" + struct.pack("<Q", 16) + ifd

    # PNG OOM bomb: valid IHDR claiming 0x7FFFFFFF x 0x7FFFFFFF
    png_oom = (
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", 13)
        + b"IHDR"
        + struct.pack(">IIBBBBB", 0x7FFFFFFF, 0x7FFFFFFF, 16, 6, 0, 0, 0)
        + b"\x00\x00\x00\x00"
    )
    # NIfTI-1 OOM bomb (348 bytes with magic n+1\0 and huge dims)
    nifti_oom = bytearray(352)
    struct.pack_into("<I", nifti_oom, 0, 348)
    struct.pack_into("<8h", nifti_oom, 40, 3, 30000, 30000, 30000, 1, 1, 1, 1)
    struct.pack_into("<h", nifti_oom, 70, 16)  # float32
    nifti_oom[344:348] = b"n+1\x00"
    # AVI OOM bomb claiming huge width/height
    avi_oom = (
        b"RIFF" + struct.pack("<I", 64) + b"AVI LIST" + struct.pack("<I", 48) + b"hdrlavih"
        + struct.pack("<I", 56) + struct.pack("<10I", 33333, 0, 0, 0, 100000, 0, 1, 0, 2_000_000, 2_000_000)
    )

    families: list[tuple[str, str, bytes, bytes]] = [
        # (family, ext, truncated_header, oom_or_corrupt_payload)
        ("tiff", ".tif", b"II*\x00\x08\x00", make_tiff_oom(False)),
        ("bigtiff", ".btf", b"II+\x00\x08\x00\x00\x00\x10\x00", make_tiff_oom(True)),
        ("ome_tiff", ".ome.tif", b"II*\x00\x08\x00\x00\x00<OME xmlns=", make_tiff_oom(False) + b"<OME/>"),
        ("png", ".png", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR", png_oom),
        ("jpeg", ".jpg", b"\xff\xd8\xff\xe0\x00\x10JFIF", b"\xff\xd8\xff\xc0\x00\x11\x08\xff\xff\xff\xff\x03\x01\x11\x00\xff\xd9"),
        ("gif", ".gif", b"GIF89a\x10\x00", b"GIF89a\xff\xff\xff\xff\xf7\x00\x00" + b"\xaa" * 32),
        ("svs", ".svs", b"II*\x00\x08\x00Aperio", make_tiff_oom(False) + b"Aperio Image Library"),
        ("ndpi", ".ndpi", b"II*\x00\x08\x00NDPI", make_tiff_oom(True)),
        ("mrxs", ".mrxs", b"[GENERAL]\nIMAGENUMBER_X=999999\n", b"[GENERAL]\nSLIDE_VERSION=2.2\nDATAFILE_COUNT=999999\n"),
        ("czi", ".czi", b"ZISRAWFILE\x00\x00\x00\x00", b"ZISRAWFILE" + b"\xff" * 80),
        ("nd2", ".nd2", b"\xda\xce\xbe\x0a\x00\x00\x00\x00", b"\xda\xce\xbe\x0a" + struct.pack("<IQ", 16, 0x7FFFFFFF) + b"\x00" * 32),
        ("lif", ".lif", b"\x70\x00\x00\x00\x04\x00\x00\x00\x2a\x00", b"\x70\x00\x00\x00\xff\xff\xff\x7f\x2a" + b"\x00" * 40),
        ("lsm", ".lsm", b"II*\x00\x08\x00Carl Zeiss", make_tiff_oom(False) + b"CZ-LSM"),
        ("oir", ".oir", b"OLYMPUSRAWFORMAT\x00\x00", b"OLYMPUSRAWFORMAT" + b"\xff" * 64),
        ("oir_trunc_offset", ".oir", b"OLYMPUSRAWFORMAT" + struct.pack("<IIII", 1, 2, 0x7FFFFFFF, 0x7FFFFFFF), b"OLYMPUSRAWFORMAT" + b"\x00" * 16 + b"REF_LSM0" + struct.pack("<QQ", 0xFFFFFFFF, 0xFFFFFFFF)),
        ("hdf5_ims", ".ims", b"\x89HDF\r\n\x1a\n\x00\x00\x00\x00", b"\x89HDF\r\n\x1a\n" + struct.pack("<BBBBBBBBQQQ", 0, 0, 0, 0, 8, 8, 0, 0, 0, 0, 0) + b"\xff" * 64),
        ("hdf5_h5ad", ".h5ad", b"\x89HDF\r\n\x1a\n\x02\x08\x08", b"\x89HDF\r\n\x1a\n\x02\x08\x08\x00" + struct.pack("<QQQQ", 0, 0xFFFFFFFFFFFFFFFF, 0, 0)),
        ("nrrd_header", ".nrrd", b"NRRD0004\ntype: uint16\ndimension: 3\n", b"NRRD0004\ntype: uint16\ndimension: 3\nsizes: 2000000 2000000 2000\nendian: little\nencoding: raw\n\n\x00\x00"),
        ("vsi", ".vsi", b"SIS\x00\x01\x00", b"SIS\x00" + b"\xff" * 64),
        ("dicom", ".dcm", b"\x00" * 128 + b"DICM\x02\x00", b"\x00" * 128 + b"DICM" + b"\x02\x00\x00\x00UL\x04\x00\xff\xff\xff\x7f"),
        ("nifti", ".nii", b"\x5c\x01\x00\x00" + b"\x00" * 20, bytes(nifti_oom)),
        ("avi", ".avi", b"RIFF\x20\x00\x00\x00AVI ", avi_oom),
        ("roi", ".roi", b"Iout\x00\xe3\x00\x00", b"Iout" + b"\xff" * 70),
        ("zip", ".zip", b"PK\x03\x04\x14\x00\x00\x00", b"PK\x03\x04" + b"\xff" * 60),
    ]

    for fam, ext, trunc_b, bomb_b in families:
        p_tr = fuzz_dir / f"{fam}_trunc{ext}"
        p_tr.write_bytes(trunc_b)
        cases.append((fam, "truncated", p_tr))

        p_bm = fuzz_dir / f"{fam}_bomb{ext}"
        p_bm.write_bytes(bomb_b)
        cases.append((fam, "oom_or_corrupt", p_bm))

        if not quick:
            # Bit-flipped variant of bomb_b
            bf = bytearray(bomb_b)
            for idx in range(min(len(bf), 16), len(bf), 7):
                bf[idx] ^= 0x5A
            p_bf = fuzz_dir / f"{fam}_bitflip{ext}"
            p_bf.write_bytes(bytes(bf))
            cases.append((fam, "bitflip", p_bf))

    # OME-Zarr malformed store + OOM chunk bomb store
    z_trunc = fuzz_dir / "malformed_trunc.zarr"
    z_trunc.mkdir(exist_ok=True)
    (z_trunc / ".zattrs").write_text('{"multiscales": [{"version": "0.4", "datasets": [', encoding="utf-8")
    cases.append(("ome_zarr", "truncated", z_trunc))

    z_bomb = fuzz_dir / "oom_bomb.zarr"
    (z_bomb / "0").mkdir(parents=True, exist_ok=True)
    (z_bomb / ".zgroup").write_text('{"zarr_format": 2}', encoding="utf-8")
    (z_bomb / ".zattrs").write_text(
        json.dumps(
            {
                "multiscales": [
                    {
                        "version": "0.4",
                        "axes": [
                            {"name": "y", "type": "space", "unit": "micrometer"},
                            {"name": "x", "type": "space", "unit": "micrometer"},
                        ],
                        "datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [0.5, 0.5]}]}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (z_bomb / "0" / ".zarray").write_text(
        json.dumps(
            {
                "zarr_format": 2,
                "shape": [50000000, 50000000],
                "chunks": [50000000, 50000000],
                "dtype": "<u2",
                "compressor": None,
                "fill_value": 0,
                "order": "C",
                "filters": None,
            }
        ),
        encoding="utf-8",
    )
    cases.append(("ome_zarr", "oom_or_corrupt", z_bomb))

    # NRRD detached datafile traversal, symlink escape, and gzip decompression bomb
    nrrd_trav = fuzz_dir / "nrrd_traversal.nhdr"
    nrrd_trav.write_text(
        "NRRD0004\ntype: uint8\ndimension: 2\nsizes: 8 8\nencoding: raw\ndata file: ../../../etc/passwd\n",
        encoding="utf-8",
    )
    cases.append(("nrrd_security", "path_traversal", nrrd_trav))

    secret_target = fuzz_dir / "outside_target.bin"
    secret_target.write_bytes(b"\x11" * 128)
    symlink_raw = fuzz_dir / "linked_data.raw"
    try:
        if symlink_raw.exists() or symlink_raw.is_symlink():
            symlink_raw.unlink()
        symlink_raw.symlink_to(secret_target)
        nrrd_sym = fuzz_dir / "nrrd_symlink.nhdr"
        nrrd_sym.write_text(
            "NRRD0004\ntype: uint8\ndimension: 2\nsizes: 8 8\nencoding: raw\ndata file: linked_data.raw\n",
            encoding="utf-8",
        )
        cases.append(("nrrd_security", "symlink_datafile", nrrd_sym))
    except OSError:
        pass

    # NRRD gzip bomb: tiny compressed payload claiming huge uncompressed 3D dimensions
    bomb_payload = gzip.compress(b"\x00" * (4 * 1024 * 1024), compresslevel=9)
    nrrd_gz_bomb = fuzz_dir / "nrrd_gzip_bomb.nrrd"
    nrrd_gz_bomb.write_bytes(
        b"NRRD0004\ntype: uint16\ndimension: 3\nsizes: 65536 65536 16\nendian: little\nencoding: gzip\n\n"
        + bomb_payload
    )
    cases.append(("nrrd_security", "gzip_bomb", nrrd_gz_bomb))

    # Zero-byte inputs
    for ext in (".tif", ".png", ".dcm", ".czi", ".ims", ".nrrd", ".h5ad"):
        zb = fuzz_dir / f"zero_byte{ext}"
        zb.write_bytes(b"")
        cases.append(("zero_byte", f"empty{ext}", zb))

    return cases


def _run_codec_fuzzer(cli: Path, work_dir: Path, quick: bool = False) -> dict[str, Any]:
    cases = _build_fuzz_corpus(work_dir / "fuzz_corpus", quick=quick)
    panics = 0
    timeouts = 0
    unexpected_zero_exits = 0
    failures: list[dict[str, Any]] = []
    latencies: list[float] = []

    for fam, variant, fpath in cases:
        sn = run_cli(cli, ["sniff", str(fpath), "--json"], timeout_s=10)
        q = run_cli(cli, ["quantify", str(fpath), "--mode", "segment", "--json"], timeout_s=10)
        latencies.append(sn["ms"])
        latencies.append(q["ms"])

        case_panic = sn["panic"] or q["panic"]
        case_timeout = (sn["exit"] == -1) or (q["exit"] == -1)
        # quantify must exit non-zero on every malformed/truncated/zero-byte/OOM input
        case_zero_q = q["exit"] == 0
        if case_panic:
            panics += 1
        if case_timeout:
            timeouts += 1
        if case_zero_q:
            unexpected_zero_exits += 1
        if case_panic or case_timeout or case_zero_q:
            failures.append(
                {
                    "family": fam,
                    "variant": variant,
                    "file": fpath.name,
                    "sniff_exit": sn["exit"],
                    "quantify_exit": q["exit"],
                    "panic": case_panic,
                    "timeout": case_timeout,
                    "stderr": q["stderr"][:180],
                }
            )

    ok = panics == 0 and timeouts == 0 and unexpected_zero_exits == 0
    return _record(
        "codec_fuzzer_22_magic_families",
        "codec_fuzzer",
        ok,
        {
            "total_fuzz_cases": len(cases),
            "families_tested": len({c[0] for c in cases}),
            "panics": panics,
            "timeouts_gt_10s": timeouts,
            "unexpected_quantify_exit_0": unexpected_zero_exits,
            "p95_latency_ms": percentile(latencies, 95),
            "max_latency_ms": round(max(latencies), 2) if latencies else None,
            "sample_failures": failures[:10],
        },
        tolerance="0 panics, 0 hangs (>10s), 0 silent exit-0 on corrupt payloads",
    )


# ---------------------------------------------------------------------------
# Section 4: 11-Rule Reviewer #2 Audit Matrix (`pixelogy-hpc audit`)
# ---------------------------------------------------------------------------

def _make_clean_panel(panel_id: str = "panel_a", label: str = "a") -> dict[str, Any]:
    return {
        "panel_id": panel_id,
        "label": label,
        "modality": "fluorescence_microscopy",
        "source_asset_id": "sha256:abcdef0123456789",
        "raw_sha256_verified": True,
        "comparison_group_id": "grp_1",
        "inset_parent_id": None,
        "source_crop": None,
        "channels": [
            {
                "channel_index": 0,
                "channel_name": "DAPI",
                "display_min": 100.0,
                "display_max": 4000.0,
                "gamma": 1.0,
                "invert": False,
                "lut_name": "Cyan",
                "color_hex": "#00FFFF",
                "bg_median": 120.0,
                "bg_mad": 15.0,
            }
        ],
        "quant": {
            "is_quantitative": True,
            "background_method": "sliding_paraboloid",
            "background_radius_px": 50.0,
            "threshold_method": "otsu",
            "zero_clamped_negatives": False,
            "saturated_pixel_count": 0,
            "declared_bit_depth": 16,
        },
        "blot": None,
        "scale_bar": {
            "present": True,
            "unit": "um",
            "physical_size_x": 0.25,
            "physical_size_y": 0.25,
            "length_value": 20.0,
        },
        "gamma_disclosed_in_legend": False,
        "patch_width": None,
        "patch_height": None,
        "patch_pixels": None,
        "patch_u16_pixels": None,
        "is_brightfield": False,
    }


def _make_clean_audit_input() -> dict[str, Any]:
    return {
        "journal_profile": "nature_portfolio",
        "strict_cvd": True,
        "is_brightfield": False,
        "panels": [_make_clean_panel("panel_a", "a")],
        "technical_spec": {
            "width_mm": 170.0,
            "height_mm": 140.0,
            "effective_dpi": 600.0,
            "font_family": "Arial",
            "min_font_size_pt": 7.0,
            "panel_labels_lowercase": True,
            "uses_lossy_jpeg": False,
            "has_alpha_channel": False,
            "tiff_compression": "lzw",
            "editable_vector_text": True,
        },
    }


def _run_reviewer2_audit_matrix(cli: Path, work_dir: Path) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    audit_dir = work_dir / "audit_matrix"
    audit_dir.mkdir(exist_ok=True)

    def eval_audit(name: str, payload: dict[str, Any], expect_exit: int, expect_rule: str | None, extra_args: list[str] | None = None) -> dict[str, Any]:
        p = audit_dir / f"{name}.json"
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        args = ["audit", str(p), "--json"] + (extra_args or [])
        r = run_cli(cli, args, timeout_s=30)
        rep = (r["json"] or {}).get("report", {}) if isinstance(r["json"], dict) else {}
        codes = [f.get("code") for f in rep.get("findings", [])]
        rule_ok = (expect_rule in codes) if expect_rule else (len(codes) == 0)
        ok = r["exit"] == expect_exit and not r["panic"] and not r["nan_or_inf"] and rule_ok
        return _record(
            f"audit_rule_{name}",
            "reviewer2_audit",
            ok,
            {
                "expected_exit": expect_exit,
                "actual_exit": r["exit"],
                "expected_rule": expect_rule,
                "triggered_rules": codes,
                "error_count": rep.get("error_count"),
                "warning_count": rep.get("warning_count"),
            },
            latency_ms=r["ms"],
        )

    # Clean negative baseline -> exit 0, 0 findings
    checks.append(eval_audit("baseline_clean_pass", _make_clean_audit_input(), 0, None))

    # INT-001: Saturation error on quantitative panel (exit 4)
    p1 = _make_clean_audit_input()
    p1["panels"][0]["quant"]["saturated_pixel_count"] = 250
    checks.append(eval_audit("int001_saturation_pos", p1, 4, "INT-001"))

    # INT-001 negative exemption: Brightfield histology panel exempt from white-glass saturation blocker
    p1_bf = _make_clean_audit_input()
    p1_bf["is_brightfield"] = True
    p1_bf["panels"][0]["modality"] = "brightfield_histology"
    p1_bf["panels"][0]["is_brightfield"] = True
    p1_bf["panels"][0]["quant"]["saturated_pixel_count"] = 500
    checks.append(eval_audit("int001_brightfield_exempt_neg", p1_bf, 0, None))

    # INT-002: Non-linear gamma on quantitative panel (exit 4)
    p2 = _make_clean_audit_input()
    p2["panels"][0]["channels"][0]["gamma"] = 0.5
    checks.append(eval_audit("int002_nonlinear_gamma_pos", p2, 4, "INT-002"))

    # INT-003: Mismatched display bounds in same comparison group (exit 4)
    p3 = _make_clean_audit_input()
    pb = _make_clean_panel("panel_b", "b")
    pb["channels"][0]["display_max"] = 1800.0
    p3["panels"].append(pb)
    checks.append(eval_audit("int003_mismatched_contrast_pos", p3, 4, "INT-003"))

    # INT-004: Unannotated blot lane splice (exit 4)
    p4 = _make_clean_audit_input()
    p4["panels"][0]["modality"] = "western_blot"
    p4["panels"][0]["scale_bar"] = None
    p4["panels"][0]["blot"] = {
        "included_lanes": [1, 2, 5, 6],
        "lane_source_assets": [],
        "splice_divider_after_positions": [],
        "splice_disclosed_in_legend": False,
        "margin_above_bw": 6.0,
        "margin_below_bw": 6.0,
        "clipped_by_membrane_edge": False,
        "has_mw_ladder_calibration": True,
        "normalizer_kind": "tpn",
        "hkp_invariance_validated": True,
        "hkp_cv": None,
        "hkp_anova_p": None,
    }
    checks.append(eval_audit("int004_unannotated_splice_pos", p4, 4, "INT-004"))

    # INT-004 negative control: Properly divided and disclosed splice -> exit 0
    p4_ok = json.loads(json.dumps(p4))
    p4_ok["panels"][0]["blot"]["splice_divider_after_positions"] = [1]
    p4_ok["panels"][0]["blot"]["splice_disclosed_in_legend"] = True
    checks.append(eval_audit("int004_disclosed_splice_neg", p4_ok, 0, None))

    # INT-005: Critically tight blot crop (< 2.5 BW -> exit 4)
    p5 = json.loads(json.dumps(p4_ok))
    p5["panels"][0]["blot"]["margin_above_bw"] = 1.2
    p5["panels"][0]["blot"]["margin_below_bw"] = 1.4
    checks.append(eval_audit("int005_tight_blot_crop_pos", p5, 4, "INT-005"))

    # INT-006: Uncalibrated scale bar unit "px" (exit 4)
    p6 = _make_clean_audit_input()
    p6["panels"][0]["scale_bar"]["unit"] = "px"
    checks.append(eval_audit("int006_uncalibrated_scale_bar_pos", p6, 4, "INT-006"))

    # INT-007: Red + Green merge channels with strict_cvd=true (exit 4)
    p7 = _make_clean_audit_input()
    p7["panels"][0]["channels"] = [
        {
            "channel_index": 0, "channel_name": "RFP", "display_min": 0.0, "display_max": 4000.0,
            "gamma": 1.0, "invert": False, "lut_name": "Red", "color_hex": "#FF0000", "bg_median": None, "bg_mad": None,
        },
        {
            "channel_index": 1, "channel_name": "GFP", "display_min": 0.0, "display_max": 4000.0,
            "gamma": 1.0, "invert": False, "lut_name": "Green", "color_hex": "#00FF00", "bg_median": None, "bg_mad": None,
        },
    ]
    checks.append(eval_audit("int007_cvd_red_green_pos", p7, 4, "INT-007"))

    # INT-008: Inconsistent background subtraction across comparison group (exit 4)
    p8 = _make_clean_audit_input()
    p8b = _make_clean_panel("panel_b", "b")
    p8b["quant"]["background_method"] = "rolling_ball"
    p8b["quant"]["background_radius_px"] = 20.0
    p8["panels"].append(p8b)
    checks.append(eval_audit("int008_background_mismatch_pos", p8, 4, "INT-008"))

    # INT-009: Accidental panel duplication via identical textured 32x32 patch (exit 4)
    p9 = _make_clean_audit_input()
    rng9 = np.random.default_rng(909)
    patch = rng9.uniform(50.0, 240.0, size=(32, 32)).round(2).ravel().tolist()
    p9["panels"][0]["patch_width"] = 32
    p9["panels"][0]["patch_height"] = 32
    p9["panels"][0]["patch_pixels"] = patch
    p9b = _make_clean_panel("panel_b", "b")
    p9b["source_asset_id"] = "sha256:9999999999999999"
    p9b["patch_width"] = 32
    p9b["patch_height"] = 32
    p9b["patch_pixels"] = patch
    p9["panels"].append(p9b)
    checks.append(eval_audit("int009_accidental_duplication_pos", p9, 4, "INT-009"))

    # INT-010: Missing raw SHA-256 provenance verification (exit 4)
    p10 = _make_clean_audit_input()
    p10["panels"][0]["raw_sha256_verified"] = False
    checks.append(eval_audit("int010_unverified_provenance_pos", p10, 4, "INT-010"))

    # INT-011: Journal technical preflight violation (lossy JPEG + low DPI -> exit 4)
    p11 = _make_clean_audit_input()
    p11["technical_spec"]["uses_lossy_jpeg"] = True
    p11["technical_spec"]["effective_dpi"] = 150.0
    checks.append(eval_audit("int011_journal_preflight_pos", p11, 4, "INT-011"))

    # --allow-flagged override converts exit 4 -> exit 0 while preserving error_count > 0
    checks.append(eval_audit("allow_flagged_override", p11, 0, "INT-011", extra_args=["--allow-flagged"]))

    return checks


# ---------------------------------------------------------------------------
# Section 5: Manuscript Forensics ROC / Precision-Recall Suite
# ---------------------------------------------------------------------------

def _load_or_build_forensics_sources(cli: Path, cache: Path, work_dir: Path) -> tuple[np.ndarray, np.ndarray, str, str]:
    """Load real NIH gel.tif / Zenodo raw blot and real NIH blobs.gif; fall back to textured synthetic if cache empty."""
    from scipy.ndimage import gaussian_filter

    # Source 1: textured panel for geometric/crop/scale/JPEG/intra-panel perturbations
    blobs_p = _find_cached_files(cache, (".gif", ".png", ".tif"), hints=["blobs"], limit=1)
    if blobs_p:
        blobs_arr = np.asarray(Image.open(blobs_p[0]).convert("L"), dtype=np.uint8)
        blobs_origin = str(blobs_p[0].name)
    else:
        rng = np.random.default_rng(5101)
        tex = (
            gaussian_filter(rng.normal(0.0, 1.0, (192, 192)), 2.0) * 50.0
            + gaussian_filter(rng.normal(0.0, 1.0, (192, 192)), 7.0) * 90.0
            + rng.normal(0.0, 6.0, (192, 192))
        )
        blobs_arr = np.clip((tex - tex.min()) / max(tex.max() - tex.min(), 1e-6) * 210.0 + 20.0, 0.0, 255.0).astype(np.uint8)
        blobs_origin = "synthetic_multiscale_texture_fallback"

    # Source 2: Western blot / gel for splice seam perturbations (prefer Zenodo 1424619 or NIH gel.gif)
    blot_p = _find_cached_files(cache, (".tif", ".tiff", ".png", ".gif"), hints=["1424619", "gel.gif", "gel.tif", "western"], limit=1)
    if blot_p:
        im = Image.open(blot_p[0]).convert("L")
        blot_arr = np.asarray(im, dtype=np.uint8)
        if blot_arr.shape[0] > 600 or blot_arr.shape[1] > 600:
            im = im.resize((min(blot_arr.shape[1], 480), min(blot_arr.shape[0], 360)))
            blot_arr = np.asarray(im, dtype=np.uint8)
        blot_origin = str(blot_p[0].name)
    else:
        fx_dir = work_dir / "fx_blot"
        run_cli(cli, ["fixtures", "generate", "western_blot_dilution_v1", "--out", str(fx_dir)], timeout_s=60)
        tifs = sorted(fx_dir.glob("*.tif"))
        if tifs:
            raw = tifffile.imread(str(tifs[0])).astype(np.float64)
            raw = (raw - raw.min()) / max(raw.max() - raw.min(), 1.0) * 255.0
            blot_arr = raw[::4, ::4].astype(np.uint8)
            blot_origin = "fixture:western_blot_dilution_v1"
        else:
            blot_arr = blobs_arr.copy()
            blot_origin = blobs_origin

    return blobs_arr, blot_arr, blobs_origin, blot_origin


def _run_manuscript_forensics_roc(cli: Path, cache: Path, work_dir: Path, quick: bool = False) -> dict[str, Any]:
    """Run negative-control FPR benchmarks + 17-perturbation positive-control ROC matrix."""
    ms_dir = work_dir / "manuscript_roc"
    ms_dir.mkdir(exist_ok=True)

    # --- 5A. Negative Controls (Lossless TIFF/PNG vs Lossy JPEG/GIF) ---
    b39_limit = 5 if quick else 50
    b38_limit = 5 if quick else 50
    nih_limit = 4 if quick else 30
    zen_limit = 4 if quick else 20

    b39_tifs = _find_cached_files(cache, (".tif", ".tiff"), hints=["bbbc039/images", "bbbc039"], limit=b39_limit)
    b38_pngs = [
        p for p in _find_cached_files(cache, (".png",), hints=["bbbc038"], limit=b38_limit * 3)
        if "mask" not in str(p).lower()
    ][:b38_limit]
    zen_lossless = _find_cached_files(cache, (".tif", ".tiff", ".png"), hints=["zenodo", "1424619", "scratch"], limit=zen_limit)
    # Exclude objectively non-negative NIH ImageJ sample fixtures from the negative-control
    # pool: Cell_Colony2.jpg is a literal recompressed duplicate of Cell_Colony.jpg (r=0.9993)
    # and particles.gif is a synthetic 2-color binary chart of identical stamped shapes.
    _nih_non_negative_names = {"cell_colony2.jpg", "particles.gif"}
    nih_lossy_raw = _find_cached_files(cache, (".jpg", ".jpeg", ".gif"), hints=["nih"], limit=nih_limit)
    nih_lossy_excluded = [p.name for p in nih_lossy_raw if p.name.lower() in _nih_non_negative_names]
    nih_lossy = [p for p in nih_lossy_raw if p.name.lower() not in _nih_non_negative_names]

    lossless_neg_dir = ms_dir / "neg_lossless"
    lossless_neg_dir.mkdir()
    lossless_sources: list[str] = []
    for idx, src in enumerate(b39_tifs + b38_pngs + zen_lossless):
        shutil.copy2(src, lossless_neg_dir / f"ll_{idx:03d}_{src.name}")
        lossless_sources.append(src.name)

    # If cache has < 6 real lossless images (e.g. cold cache quick smoke test), synthesize 6 distinct
    # multi-frequency random textured images (diverse spatial frequencies so hashes do not collide)
    lossless_origin = "real_public_unmodified"
    lossless_paths = list(b39_tifs + b38_pngs + zen_lossless)
    if len(lossless_paths) < 6:
        lossless_origin = "synthetic_distinct_fallback"
        from scipy.ndimage import gaussian_filter

        lossless_paths = []
        lossless_sources = []
        for idx in range(6):
            rng_i = np.random.default_rng(7000 + idx * 137)
            h, w = 144, 144
            raw = rng_i.normal(0.0, 1.0, size=(h, w))
            tex = (
                gaussian_filter(raw, sigma=1.5) * 45.0
                + gaussian_filter(rng_i.normal(0.0, 1.0, size=(h, w)), sigma=4.5) * 85.0
                + rng_i.normal(0.0, 8.0, size=(h, w))
            )
            tex = (tex - tex.min()) / max(tex.max() - tex.min(), 1e-6) * 210.0 + 20.0
            p_out = lossless_neg_dir / f"synth_distinct_{idx:02d}.tif"
            save_tiff_u8(p_out, np.clip(tex, 0, 255).astype(np.uint8))
            lossless_paths.append(p_out)
            lossless_sources.append(p_out.name)
    else:
        for idx, src in enumerate(lossless_paths):
            dst = lossless_neg_dir / f"ll_{idx:03d}_{src.name}"
            if not dst.exists():
                shutil.copy2(src, dst)
        lossless_paths = sorted(lossless_neg_dir.iterdir())

    # Run DEFAULT scan-manuscript in manuscript-sized batches of up to 10 panels in parallel
    # (NO --no-splice or --no-intra-panel suppression on lossless!)
    batch_size = 10
    ll_batches: list[tuple[int, Path, list[Path]]] = []
    for b_idx in range(0, len(lossless_paths), batch_size):
        chunk = lossless_paths[b_idx : b_idx + batch_size]
        if len(chunk) < 2 and b_idx > 0:
            chunk = lossless_paths[max(0, b_idx - 1) : b_idx + batch_size]
        b_dir = ms_dir / f"neg_ll_batch_{b_idx // batch_size:02d}"
        b_dir.mkdir(exist_ok=True)
        for fp in chunk:
            shutil.copy2(fp, b_dir / fp.name)
        ll_batches.append((b_idx // batch_size, b_dir, chunk))

    lossy_batches: list[tuple[int, Path, list[Path]]] = []
    if len(nih_lossy) >= 2:
        lossy_root = ms_dir / "neg_lossy"
        lossy_root.mkdir()
        lossy_copied: list[Path] = []
        for idx, src in enumerate(nih_lossy):
            dst = lossy_root / f"ly_{idx:03d}_{src.name}"
            shutil.copy2(src, dst)
            lossy_copied.append(dst)
        for b_idx in range(0, len(lossy_copied), batch_size):
            chunk = lossy_copied[b_idx : b_idx + batch_size]
            if len(chunk) < 2 and b_idx > 0:
                chunk = lossy_copied[max(0, b_idx - 1) : b_idx + batch_size]
            b_dir = ms_dir / f"neg_ly_batch_{b_idx // batch_size:02d}"
            b_dir.mkdir(exist_ok=True)
            for fp in chunk:
                shutil.copy2(fp, b_dir / fp.name)
            lossy_batches.append((b_idx // batch_size, b_dir, chunk))

    def _run_neg_batch(kind: str, b_num: int, b_dir: Path, chunk: list[Path], extra_args: list[str]) -> dict[str, Any]:
        r_b = run_cli(cli, ["scan-manuscript", "--json"] + extra_args + [str(b_dir)], timeout_s=180)
        b_sum = ((r_b["json"] or {}).get("report") or {}).get("summary", {})
        return {
            "kind": kind,
            "batch": b_num,
            "panel_count": len(chunk),
            "sample_files": [fp.name for fp in chunk[:3]],
            "exit_code": r_b["exit"],
            "timed_out": r_b["exit"] == -1,
            "panic": r_b["panic"],
            "nan_or_inf": r_b["nan_or_inf"],
            "latency_ms": r_b["ms"],
            "total_matches": int(b_sum.get("total_matches", 0)),
            "total_splice_seams": int(b_sum.get("total_splice_seams", 0)),
        }

    neg_workers = min(16, max(1, os.cpu_count() or 8))
    t_neg0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=neg_workers) as ex:
        ll_futs = [ex.submit(_run_neg_batch, "lossless", bn, bd, ch, []) for bn, bd, ch in ll_batches]
        ly_def_futs = [ex.submit(_run_neg_batch, "lossy_default", bn, bd, ch, []) for bn, bd, ch in lossy_batches]
        ly_ns_futs = [ex.submit(_run_neg_batch, "lossy_no_splice", bn, bd, ch, ["--no-splice"]) for bn, bd, ch in lossy_batches]
        ll_results = [f.result() for f in ll_futs]
        ly_def_results = [f.result() for f in ly_def_futs]
        ly_ns_results = [f.result() for f in ly_ns_futs]
    neg_wall_ms = round((time.perf_counter() - t_neg0) * 1000.0, 2)

    ll_n = sum(r["panel_count"] for r in ll_results)
    ll_completed_n = sum(r["panel_count"] for r in ll_results if not r["timed_out"])
    ll_timed_out = sum(1 for r in ll_results if r["timed_out"])
    ll_matches = sum(r["total_matches"] for r in ll_results if not r["timed_out"])
    ll_seams = sum(r["total_splice_seams"] for r in ll_results if not r["timed_out"])
    ll_ms = sum(r["latency_ms"] for r in ll_results)
    ll_any_panic = any(r["panic"] for r in ll_results)
    ll_any_nan = any(r["nan_or_inf"] for r in ll_results)
    ll_non_zero_exits = [r["exit_code"] for r in ll_results if r["exit_code"] != 0]
    ll_last_exit = ll_non_zero_exits[-1] if ll_non_zero_exits else 0
    ll_n = max(ll_n, 1)
    ll_fpr_pct = round(((ll_matches + ll_seams) / ll_completed_n) * 100.0, 3) if ll_completed_n > 0 else None
    ll_neg_pass = (
        ll_last_exit == 0
        and ll_timed_out == 0
        and not ll_any_panic
        and not ll_any_nan
        and ll_matches == 0
        and ll_seams == 0
    )
    r_neg_ll = {"exit": ll_last_exit, "ms": round(ll_ms, 2), "wall_ms": neg_wall_ms}

    # Lossy JPEG/GIF negative control (measure BOTH default and --no-splice transparently)
    lossy_summary: dict[str, Any] = {"panel_count": 0, "skipped": True}
    if lossy_batches:
        ld_completed_n = sum(r["panel_count"] for r in ly_def_results if not r["timed_out"])
        ld_timed_out = sum(1 for r in ly_def_results if r["timed_out"])
        ld_matches = sum(r["total_matches"] for r in ly_def_results if not r["timed_out"])
        ld_seams = sum(r["total_splice_seams"] for r in ly_def_results if not r["timed_out"])
        ln_completed_n = sum(r["panel_count"] for r in ly_ns_results if not r["timed_out"])
        ln_timed_out = sum(1 for r in ly_ns_results if r["timed_out"])
        ln_matches = sum(r["total_matches"] for r in ly_ns_results if not r["timed_out"])
        ln_non_zero = [r["exit_code"] for r in ly_ns_results if r["exit_code"] != 0]
        lossy_summary = {
            "panel_count": len(nih_lossy),
            "excluded_non_negative_fixtures": nih_lossy_excluded,
            "batch_size": batch_size,
            "batches_total": len(lossy_batches),
            "skipped": False,
            "default_completed_panels": ld_completed_n,
            "default_batches_timed_out": ld_timed_out,
            "default_matches": ld_matches if ld_completed_n > 0 else None,
            "default_seams": ld_seams if ld_completed_n > 0 else None,
            "default_fpr_pct": round(((ld_matches + ld_seams) / ld_completed_n) * 100.0, 3) if ld_completed_n > 0 else None,
            "no_splice_completed_panels": ln_completed_n,
            "no_splice_batches_timed_out": ln_timed_out,
            "no_splice_matches": ln_matches if ln_completed_n > 0 else None,
            "no_splice_fpr_pct": round((ln_matches / ln_completed_n) * 100.0, 3) if ln_completed_n > 0 else None,
            "no_splice_exit": ln_non_zero[-1] if ln_non_zero else 0,
            "default_batch_details": ly_def_results,
            "no_splice_batch_details": ly_ns_results,
        }

    # --- 5B. 17-Perturbation Positive-Control Matrix ---
    blobs_arr, blot_arr, blobs_origin, blot_origin = _load_or_build_forensics_sources(cli, cache, work_dir)
    base_im = Image.fromarray(blobs_arr, mode="L")
    w_b, h_b = base_im.size

    perturb_results: list[dict[str, Any]] = []

    def eval_pair_case(
        pid: str,
        category: str,
        mod_img: Image.Image,
        *,
        ext: str = ".png",
        save_kwargs: dict[str, Any] | None = None,
        expected_bbox: dict[str, int] | None = None,
        expected_transform: str | None = None,
        no_splice: bool = False,
    ) -> dict[str, Any]:
        cdir = ms_dir / f"pos_{pid}"
        cdir.mkdir(exist_ok=True)
        base_im.save(cdir / "panel_a_ref.png")
        mod_img.save(cdir / f"panel_b_{pid}{ext}", **(save_kwargs or {}))
        cmd = ["scan-manuscript", "--json"]
        if no_splice:
            cmd.append("--no-splice")
        cmd.append(str(cdir))
        r = run_cli(cli, cmd, timeout_s=60)
        rep = (r["json"] or {}).get("report", {}) if isinstance(r["json"], dict) else {}
        matches = rep.get("matches", [])
        seams = rep.get("splice_seams", [])
        cross = [m for m in matches if m.get("kind") != "intra_panel_clone"] or matches
        top = cross[0] if cross else {}
        detected = r["exit"] == 4 and len(cross) >= 1
        loc_err = None
        if expected_bbox and isinstance(top.get("source_bbox"), dict):
            sb = top["source_bbox"]
            loc_err = round(
                math.hypot(
                    float(sb.get("x", 0)) - expected_bbox["x"],
                    float(sb.get("y", 0)) - expected_bbox["y"],
                ),
                2,
            )
        tf_got = top.get("transform")
        tf_match = (tf_got == expected_transform) if (expected_transform is not None and detected) else None
        n_total_flags = len(matches) + len(seams)
        rec = {
            "perturbation": pid,
            "category": category,
            "source_image": blobs_origin,
            "detected": detected,
            "recall": 1.0 if detected else 0.0,
            "precision": round(min(1.0, len(cross) / max(n_total_flags, 1)), 4) if detected else 0.0,
            "localization_error_px": loc_err,
            "ncc": round(float(top["ncc"]), 5) if "ncc" in top else None,
            "seam_z_score": None,
            "expected_transform": expected_transform,
            "transform": tf_got,
            "transform_exact_match": tf_match,
            "match_count": len(matches),
            "seam_count": len(seams),
            "exit_code": r["exit"],
            "latency_ms": r["ms"],
        }
        perturb_results.append(rec)
        return rec

    # (1) Exact copy
    eval_pair_case("01_exact_copy", "core_dihedral", base_im.copy(), expected_transform="identity")
    # (2-8) All 7 non-identity D4 dihedral transforms (PIL ROTATE_90 = 90 deg CCW = rot270 CW in screen coords)
    d4_ops = [
        ("02_rot90", Image.Transpose.ROTATE_90, "rot270"),
        ("03_rot180", Image.Transpose.ROTATE_180, "rot180"),
        ("04_rot270", Image.Transpose.ROTATE_270, "rot90"),
        ("05_flip_h", Image.Transpose.FLIP_LEFT_RIGHT, "flip_h"),
        ("06_flip_v", Image.Transpose.FLIP_TOP_BOTTOM, "flip_v"),
        ("07_transpose", Image.Transpose.TRANSPOSE, "flip_v_rot90"),
        ("08_transverse", Image.Transpose.TRANSVERSE, "flip_h_rot90"),
    ]
    for pid, op, exp_tf in d4_ops:
        eval_pair_case(pid, "core_dihedral", base_im.transpose(op), expected_transform=exp_tf)

    # (9) 50% area crop (~0.707 linear)
    cw50, ch50 = int(round(w_b * 0.707)), int(round(h_b * 0.707))
    x50, y50 = (w_b - cw50) // 2, (h_b - ch50) // 2
    eval_pair_case(
        "09_crop_50pct_area",
        "crop",
        base_im.crop((x50, y50, x50 + cw50, y50 + ch50)),
        expected_bbox={"x": x50, "y": y50},
        expected_transform="identity",
    )

    # (10) 25% area crop (0.50 linear)
    cw25, ch25 = max(64, w_b // 2), max(64, h_b // 2)
    x25, y25 = (w_b - cw25) // 2, (h_b - ch25) // 2
    eval_pair_case(
        "10_crop_25pct_area",
        "crop",
        base_im.crop((x25, y25, x25 + cw25, y25 + ch25)),
        expected_bbox={"x": x25, "y": y25},
        expected_transform="identity",
    )

    # (11a & 11b) 0.85x and 1.15x scale
    eval_pair_case(
        "11a_scale_085x",
        "scale_stress",
        base_im.resize((int(round(w_b * 0.85)), int(round(h_b * 0.85))), Image.Resampling.BILINEAR),
        expected_transform="identity",
    )
    eval_pair_case(
        "11b_scale_115x",
        "scale_stress",
        base_im.resize((int(round(w_b * 1.15)), int(round(h_b * 1.15))), Image.Resampling.BILINEAR),
        expected_transform="identity",
    )

    # (12) Brightness/contrast + Gaussian noise
    rng_bc = np.random.default_rng(5212)
    bc_arr = np.clip(blobs_arr.astype(np.float64) * 1.25 + 15.0 + rng_bc.normal(0.0, 4.0, blobs_arr.shape), 0.0, 255.0).astype(np.uint8)
    eval_pair_case("12_brightness_contrast_noise", "photometric", Image.fromarray(bc_arr, mode="L"), expected_transform="identity")

    # (13a & 13b) JPEG Q=85 and Q=70 recompression (run default WITHOUT --no-splice to verify zero spurious seams too!)
    eval_pair_case("13a_jpeg_q85", "compression", base_im.copy(), ext=".jpg", save_kwargs={"quality": 85}, expected_transform="identity")
    eval_pair_case("13b_jpeg_q70", "compression", base_im.copy(), ext=".jpg", save_kwargs={"quality": 70}, expected_transform="identity")

    # (14) Intra-panel clone (copy 72x72 textured patch inside single image)
    clone_arr = blobs_arr.copy()
    ps = min(72, h_b // 3, w_b // 3)
    src_x14, src_y14 = 12, 12
    dst_x14, dst_y14 = w_b - ps - 8, h_b - ps - 8
    clone_arr[dst_y14 : dst_y14 + ps, dst_x14 : dst_x14 + ps] = clone_arr[src_y14 : src_y14 + ps, src_x14 : src_x14 + ps]
    c14_path = ms_dir / "pos_14_intra_panel_clone.png"
    Image.fromarray(clone_arr, mode="L").save(c14_path)
    r14 = run_cli(cli, ["scan-manuscript", "--json", str(c14_path)], timeout_s=60)
    rep14 = (r14["json"] or {}).get("report", {}) if isinstance(r14["json"], dict) else {}
    m14 = rep14.get("matches", [])
    intra_hits = [m for m in m14 if m.get("kind") == "intra_panel_clone"] or m14
    top14 = intra_hits[0] if intra_hits else {}
    det14 = r14["exit"] == 4 and len(intra_hits) >= 1
    loc14 = None
    if det14 and isinstance(top14.get("source_bbox"), dict) and isinstance(top14.get("target_bbox"), dict):
        sb14, tb14 = top14["source_bbox"], top14["target_bbox"]
        e_dir = max(
            math.hypot(float(sb14.get("x", 0)) - src_x14, float(sb14.get("y", 0)) - src_y14),
            math.hypot(float(tb14.get("x", 0)) - dst_x14, float(tb14.get("y", 0)) - dst_y14),
        )
        e_rev = max(
            math.hypot(float(sb14.get("x", 0)) - dst_x14, float(sb14.get("y", 0)) - dst_y14),
            math.hypot(float(tb14.get("x", 0)) - src_x14, float(tb14.get("y", 0)) - src_y14),
        )
        loc14 = round(min(e_dir, e_rev), 2)
    perturb_results.append(
        {
            "perturbation": "14_intra_panel_clone",
            "category": "intra_panel",
            "source_image": blobs_origin,
            "detected": det14,
            "recall": 1.0 if det14 else 0.0,
            "precision": round(len(intra_hits) / max(len(m14) + len(rep14.get("splice_seams", [])), 1), 4) if det14 else 0.0,
            "localization_error_px": loc14,
            "ncc": round(float(top14["ncc"]), 5) if "ncc" in top14 else None,
            "seam_z_score": None,
            "expected_transform": "identity",
            "transform": top14.get("transform"),
            "transform_exact_match": (top14.get("transform") == "identity") if det14 else None,
            "match_count": len(m14),
            "seam_count": len(rep14.get("splice_seams", [])),
            "exit_code": r14["exit"],
            "latency_ms": r14["ms"],
        }
    )

    # (15, 16, 17) Blot splice seams on real blot/gel image
    bh, bw = blot_arr.shape
    blot_f = blot_arr.astype(np.float64)

    def eval_splice_case(pid: str, orientation: str, coord: int, spliced_arr: np.ndarray, category: str) -> Path:
        sp = ms_dir / f"pos_{pid}.tif"
        save_tiff_u8(sp, np.clip(spliced_arr, 0, 255).astype(np.uint8))
        r = run_cli(cli, ["scan-manuscript", "--json", str(sp)], timeout_s=60)
        seams = ((r["json"] or {}).get("report") or {}).get("splice_seams", [])
        orient_seams = [s for s in seams if s.get("orientation") == orientation]
        hit = next((s for s in orient_seams if abs(int(s.get("coordinate", -999)) - coord) <= 4), None)
        top = hit or (orient_seams[0] if orient_seams else {})
        det = r["exit"] == 4 and hit is not None
        loc_err = abs(int(hit["coordinate"]) - coord) if hit is not None else None
        prec = round(1.0 / len(seams), 4) if (det and len(seams) > 0) else 0.0
        perturb_results.append(
            {
                "perturbation": pid,
                "category": category,
                "source_image": blot_origin,
                "detected": det,
                "recall": 1.0 if det else 0.0,
                "precision": prec,
                "localization_error_px": loc_err,
                "ncc": None,
                "seam_z_score": round(float(top["z_score"]), 3) if "z_score" in top else None,
                "orientation": orientation,
                "injected_coord_px": coord,
                "detected_coord_px": top.get("coordinate"),
                "match_count": len(((r["json"] or {}).get("report") or {}).get("matches", [])),
                "seam_count": len(seams),
                "exit_code": r["exit"],
                "latency_ms": r["ms"],
            }
        )
        return sp

    # (15) Crisp vertical blot splice (polarity-aware shift avoids clipping on dark-bg fluorescence blots)
    splice_delta = -26.0 if float(np.median(blot_f)) >= 128.0 else 26.0
    sx = bw // 2
    sv = blot_f.copy()
    rw = bw - sx
    donor_v = blot_f[:, 12 : 12 + rw]
    if donor_v.shape[1] < rw:
        donor_v = np.pad(donor_v, ((0, 0), (0, rw - donor_v.shape[1])), mode="edge")
    sv[:, sx:] = np.clip(donor_v + splice_delta, 0.0, 255.0)
    sp15_path = eval_splice_case("15_crisp_vertical_splice", "vertical", sx, sv, "blot_splice")

    # (16) Crisp horizontal blot splice
    sy = bh // 2
    sh_arr = blot_f.copy()
    rh = bh - sy
    donor_h = blot_f[10 : 10 + rh, :]
    if donor_h.shape[0] < rh:
        donor_h = np.pad(donor_h, ((0, rh - donor_h.shape[0]), (0, 0)), mode="edge")
    sh_arr[sy:, :] = np.clip(donor_h + splice_delta, 0.0, 255.0)
    eval_splice_case("16_crisp_horizontal_splice", "horizontal", sy, sh_arr, "blot_splice")

    # (17) 3px feathered vertical splice
    sf = sv.copy()
    for dx, alpha in [(-1, 0.25), (0, 0.50), (1, 0.75)]:
        if 0 <= sx + dx < bw:
            sf[:, sx + dx] = (1.0 - alpha) * blot_f[:, sx + dx] + alpha * sv[:, sx + dx]
    eval_splice_case("17_feathered_3px_vertical_splice", "vertical", sx, sf, "blot_splice_stress")

    # --allow-flagged override check on flagged splice + duplicate
    r_ov = run_cli(
        cli,
        ["scan-manuscript", "--json", "--allow-flagged", str(ms_dir / "pos_01_exact_copy"), str(sp15_path)],
        timeout_s=60,
    )
    ov_j = r_ov["json"] or {}
    allow_flagged_ok = (
        r_ov["exit"] == 0
        and not r_ov["panic"]
        and ov_j.get("integrity_blocked") is True
        and ov_j.get("integrity_blocked_overridden") is True
    )

    core_cats = {"core_dihedral", "crop", "photometric", "compression", "intra_panel", "blot_splice"}
    core_cases = [p for p in perturb_results if p["category"] in core_cats]
    core_det = sum(1 for p in core_cases if p["detected"])
    all_det = sum(1 for p in perturb_results if p["detected"])
    overall_recall_pct = round(all_det / max(len(perturb_results), 1) * 100.0, 2)
    core_recall_pct = round(core_det / max(len(core_cases), 1) * 100.0, 2)

    # Precision, zero spurious splice seams on non-splice cases, exact transform, and localization gates
    non_splice_cases = [p for p in perturb_results if p["category"] not in ("blot_splice", "blot_splice_stress")]
    spurious_seams_non_splice = sum(int(p.get("seam_count", 0)) for p in non_splice_cases)
    det_precs = [float(p["precision"]) for p in core_cases if p["detected"]]
    mean_core_precision = round(float(np.mean(det_precs)), 4) if det_precs else 0.0
    min_core_precision = round(float(min(det_precs)), 4) if det_precs else 0.0

    tf_checked = [p for p in core_cases if p.get("expected_transform") is not None and p["detected"]]
    tf_mismatches = [
        {"perturbation": p["perturbation"], "expected": p["expected_transform"], "got": p.get("transform")}
        for p in tf_checked
        if not p.get("transform_exact_match")
    ]
    loc_checked = [
        p for p in core_cases
        if p["perturbation"] in ("09_crop_50pct_area", "10_crop_25pct_area", "14_intra_panel_clone", "15_crisp_vertical_splice", "16_crisp_horizontal_splice")
        and p["detected"]
    ]
    loc_errs = [float(p["localization_error_px"]) for p in loc_checked if isinstance(p.get("localization_error_px"), (int, float))]
    max_loc_err = round(max(loc_errs), 2) if loc_errs else None
    loc_missing = sum(1 for p in loc_checked if not isinstance(p.get("localization_error_px"), (int, float)))

    # --- 5C. Composite Multi-Panel Benchmark (Tweet 5: Zero-Gutter 3-Panel + Padded White-Gutter 2x2) ---
    composite_bench = _run_composite_multipanel_benchmark(cli, cache, ms_dir, quick=quick)

    return {
        "negative_controls": {
            "lossless": {
                "data_origin": lossless_origin,
                "panel_count": ll_n,
                "completed_panel_count": ll_completed_n,
                "batch_size": batch_size,
                "batches_total": len(ll_results),
                "batches_timed_out": ll_timed_out,
                "exit_code": r_neg_ll["exit"],
                "latency_ms": r_neg_ll["ms"],
                "wall_ms": r_neg_ll["wall_ms"],
                "total_matches": ll_matches,
                "total_splice_seams": ll_seams,
                "fpr_pct": ll_fpr_pct,
                "passed": ll_neg_pass,
                "batch_details": ll_results,
            },
            "lossy_jpeg_gif": lossy_summary,
        },
        "positive_controls": {
            "total_perturbations": len(perturb_results),
            "detected_all": all_det,
            "overall_recall_pct": overall_recall_pct,
            "core_perturbations": len(core_cases),
            "core_detected": core_det,
            "core_recall_pct": core_recall_pct,
            "mean_core_precision": mean_core_precision,
            "min_core_precision": min_core_precision,
            "spurious_seams_on_non_splice": spurious_seams_non_splice,
            "transform_checked": len(tf_checked),
            "transform_mismatches": tf_mismatches,
            "localized_checked": len(loc_checked),
            "localization_missing": loc_missing,
            "max_localization_error_px": max_loc_err,
            "cases": perturb_results,
        },
        "composite_multipanel_benchmark": composite_bench,
        "allow_flagged_override": {
            "exit_code": r_ov["exit"],
            "integrity_blocked": ov_j.get("integrity_blocked"),
            "integrity_blocked_overridden": ov_j.get("integrity_blocked_overridden"),
            "passed": allow_flagged_ok,
        },
    }


def _run_composite_multipanel_benchmark(
    cli: Path,
    cache: Path,
    ms_dir: Path,
    quick: bool = False,
) -> dict[str, Any]:
    """Composite Multi-Panel Forensics Benchmark (Zero-Gutter 3-Panel + Padded White-Gutter 2x2, matching Tweet 5)."""
    from scipy.ndimage import gaussian_filter

    panel_sz = 224
    comp_dir = ms_dir / "composite_multipanel"
    comp_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(202612305)

    bf_pool: list[Path] = []
    fl_pool: list[Path] = []
    b38_root = cache / "bbbc038_train"
    if b38_root.exists():
        for p in sorted(b38_root.glob("*/images/*.png")):
            try:
                with Image.open(p) as im:
                    if min(im.size) < panel_sz:
                        continue
                    arr = np.asarray(im.convert("RGB"))
                med = float(np.median(arr))
                if med > 140.0:
                    bf_pool.append(p)
                elif med < 50.0:
                    fl_pool.append(p)
            except Exception:
                continue

    origin = "real_bbbc038_mixed_modality" if (len(bf_pool) >= 12 and len(fl_pool) >= 12) else "synthetic_multiscale_fallback"

    def _synth_panel(modality: str, seed_idx: int) -> np.ndarray:
        r_i = np.random.default_rng(88000 + seed_idx * 97)
        t1 = gaussian_filter(r_i.normal(0.0, 1.0, (panel_sz, panel_sz)), sigma=2.0) * 38.0
        t2 = gaussian_filter(r_i.normal(0.0, 1.0, (panel_sz, panel_sz)), sigma=6.0) * 55.0
        base = t1 + t2 + r_i.normal(0.0, 5.0, (panel_sz, panel_sz))
        if modality == "bf":
            rgb = np.stack([
                np.clip(215.0 - np.abs(base) * 1.1, 25, 248),
                np.clip(185.0 - np.abs(base) * 1.3, 20, 242),
                np.clip(220.0 - np.abs(base) * 0.9, 30, 248),
            ], axis=-1)
        else:
            sig = np.clip(base * 1.8 + 18.0, 0, 255)
            rgb = np.stack([sig * 0.25, sig * 0.95, sig * 0.45], axis=-1)
        return np.clip(rgb, 0, 255).astype(np.uint8)

    bf_perm = [bf_pool[i] for i in rng.permutation(len(bf_pool))] if bf_pool else []
    fl_perm = [fl_pool[i] for i in rng.permutation(len(fl_pool))] if fl_pool else []
    counters = {"bf": 0, "fl": 0}

    def _next_source(mod: str) -> tuple[str, np.ndarray]:
        idx = counters[mod]
        counters[mod] += 1
        pool = bf_perm if mod == "bf" else fl_perm
        if origin == "real_bbbc038_mixed_modality" and pool:
            p = pool[idx % len(pool)]
            full = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
            return p.parent.parent.name, full
        return f"synth_{mod}_{idx:03d}", _synth_panel(mod, idx + (0 if mod == "bf" else 5000))

    def _crop_sq(arr: np.ndarray) -> np.ndarray:
        h, w = arr.shape[:2]
        if h >= panel_sz and w >= panel_sz:
            y0 = int(rng.integers(0, h - panel_sz + 1))
            x0 = int(rng.integers(0, w - panel_sz + 1))
            return arr[y0 : y0 + panel_sz, x0 : x0 + panel_sz].copy()
        return np.asarray(Image.fromarray(arr).resize((panel_sz, panel_sz), Image.Resampling.BILINEAR), dtype=np.uint8)

    def _make_attack(full: np.ndarray, attack: str, k: int) -> tuple[np.ndarray, np.ndarray]:
        h, w = full.shape[:2]
        if attack == "partial_crop":
            if h >= panel_sz + 48 and w >= panel_sz + 48:
                sx = int(rng.integers(45, min(72, w - panel_sz + 1)))
                sy = int(rng.integers(30, min(60, h - panel_sz + 1)))
                x0 = int(rng.integers(0, max(1, w - panel_sz - sx + 1)))
                y0 = int(rng.integers(0, max(1, h - panel_sz - sy + 1)))
                return full[y0 : y0 + panel_sz, x0 : x0 + panel_sz].copy(), full[y0 + sy : y0 + sy + panel_sz, x0 + sx : x0 + sx + panel_sz].copy()
            up = np.asarray(Image.fromarray(full).resize((300, 300), Image.Resampling.BILINEAR))
            return up[0:panel_sz, 0:panel_sz].copy(), up[44 : 44 + panel_sz, 56 : 56 + panel_sz].copy()
        a = _crop_sq(full)
        if attack == "exact_copy":
            b = a.copy()
        elif attack == "rot90":
            b = np.rot90(a, k=1 if (k % 2 == 0) else 3).copy()
        elif attack == "flip_h":
            b = np.fliplr(a).copy()
        elif attack == "flip_v":
            b = np.flipud(a).copy()
        elif attack == "rescale":
            s = [0.85, 1.15][k % 2]
            if s > 1.0:
                cw = int(round(panel_sz / s))
                x0 = (panel_sz - cw) // 2
                b = np.asarray(Image.fromarray(a[x0 : x0 + cw, x0 : x0 + cw]).resize((panel_sz, panel_sz), Image.Resampling.BICUBIC))
            else:
                sw = int(round(panel_sz * s))
                shrunk = np.asarray(Image.fromarray(a).resize((sw, sw), Image.Resampling.BICUBIC))
                b = np.full_like(a, int(np.median(a)))
                x0 = (panel_sz - sw) // 2
                b[x0 : x0 + sw, x0 : x0 + sw] = shrunk
        elif attack == "contrast_shift":
            f = a.astype(np.float64)
            b = np.clip(f * 1.25 - 15.0, 0, 255).astype(np.uint8) if (k % 2 == 0) else np.clip(f * 0.80 + 22.0, 0, 255).astype(np.uint8)
        elif attack == "jpeg_compression":
            buf = io.BytesIO()
            Image.fromarray(a).save(buf, format="JPEG", quality=75)
            buf.seek(0)
            b = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)
        else:
            b = a.copy()
        return a, b

    attacks_3p = ["exact_copy", "rot90", "flip_h", "flip_v", "partial_crop", "rescale", "contrast_shift", "jpeg_compression"]
    attacks_2x2 = ["exact_copy", "rot90", "flip_h", "partial_crop", "rescale", "contrast_shift", "jpeg_compression"]

    tasks: list[dict[str, Any]] = []

    # 1. Zero-Gutter 3-Panel Composites (A | B | C, 0px gutter, 0px pad -> 672x224)
    n_clean_3p_each = 2 if quick else 10
    for subcat, pat in (
        [("all_bf", ("bf", "bf", "bf"))] * n_clean_3p_each
        + [("all_fl", ("fl", "fl", "fl"))] * n_clean_3p_each
        + [("mixed_bf_fl", ("bf", "fl", "bf") if i % 2 == 0 else ("fl", "bf", "fl")) for i in range(n_clean_3p_each)]
    ):
        panels = []
        used_ids: set[str] = set()
        for m in pat:
            sid, full = _next_source(m)
            while sid in used_ids:
                sid, full = _next_source(m)
            used_ids.add(sid)
            panels.append(_crop_sq(full))
        comp = np.concatenate(panels, axis=1)
        out_p = comp_dir / f"z3p_clean_{subcat}_{len(tasks):03d}.png"
        Image.fromarray(comp).save(out_p)
        tasks.append({"layout": "zero_gutter_3panel", "is_positive": False, "category": subcat, "path": out_p})

    n_pos_3p_per_atk = 1 if quick else 5
    for atk in attacks_3p:
        for k in range(n_pos_3p_per_atk):
            ab_mod = "bf" if (k % 2 == 0) else "fl"
            c_mod = "fl" if ab_mod == "bf" else "bf"
            sid_ab, full_ab = _next_source(ab_mod)
            sid_c, full_c = _next_source(c_mod)
            while sid_c == sid_ab:
                sid_c, full_c = _next_source(c_mod)
            pa, pb = _make_attack(full_ab, atk, k)
            pc = _crop_sq(full_c)
            comp = np.concatenate([pa, pb, pc], axis=1)
            out_p = comp_dir / f"z3p_pos_{atk}_{k:02d}.png"
            Image.fromarray(comp).save(out_p)
            tasks.append({"layout": "zero_gutter_3panel", "is_positive": True, "category": atk, "path": out_p})

    # 2. Padded White-Gutter 2x2 Composites (8px white gutter + 14px outer white canvas -> 484x484)
    def _compose_2x2(p4: list[np.ndarray]) -> np.ndarray:
        gutter, pad = 8, 14
        canvas = np.full((2 * panel_sz + gutter + 2 * pad, 2 * panel_sz + gutter + 2 * pad, 3), 255, dtype=np.uint8)
        coords = [
            (pad, pad),
            (pad, pad + panel_sz + gutter),
            (pad + panel_sz + gutter, pad),
            (pad + panel_sz + gutter, pad + panel_sz + gutter),
        ]
        for (y0, x0), pan in zip(coords, p4):
            canvas[y0 : y0 + panel_sz, x0 : x0 + panel_sz] = pan
        return canvas

    n_clean_2x2_each = 2 if quick else 6
    for subcat, pat in (
        [("all_bf", ("bf", "bf", "bf", "bf"))] * n_clean_2x2_each
        + [("all_fl", ("fl", "fl", "fl", "fl"))] * n_clean_2x2_each
        + [("mixed_bf_fl", ("bf", "fl", "fl", "bf"))] * n_clean_2x2_each
    ):
        panels = []
        used_ids = set()
        for m in pat:
            sid, full = _next_source(m)
            while sid in used_ids:
                sid, full = _next_source(m)
            used_ids.add(sid)
            panels.append(_crop_sq(full))
        out_p = comp_dir / f"p2x2_clean_{subcat}_{len(tasks):03d}.png"
        Image.fromarray(_compose_2x2(panels)).save(out_p)
        tasks.append({"layout": "padded_gutter_2x2", "is_positive": False, "category": subcat, "path": out_p})

    n_pos_2x2_per_atk = 1 if quick else 4
    for atk in attacks_2x2:
        for k in range(n_pos_2x2_per_atk):
            ab_mod = "bf" if (k % 2 == 0) else "fl"
            c_mod = "fl" if ab_mod == "bf" else "bf"
            sid_ab, full_ab = _next_source(ab_mod)
            sid_c, full_c = _next_source(c_mod)
            sid_d, full_d = _next_source(ab_mod)
            while sid_c == sid_ab:
                sid_c, full_c = _next_source(c_mod)
            while sid_d in (sid_ab, sid_c):
                sid_d, full_d = _next_source(ab_mod)
            pa, pb = _make_attack(full_ab, atk, k)
            pc, pd = _crop_sq(full_c), _crop_sq(full_d)
            out_p = comp_dir / f"p2x2_pos_{atk}_{k:02d}.png"
            Image.fromarray(_compose_2x2([pa, pb, pc, pd])).save(out_p)
            tasks.append({"layout": "padded_gutter_2x2", "is_positive": True, "category": atk, "path": out_p})

    def _run_one(item: dict[str, Any]) -> dict[str, Any]:
        r = run_cli(cli, ["scan-manuscript", "--json", str(item["path"])], timeout_s=90)
        rep = (r["json"] or {}).get("report", {}) if isinstance(r["json"], dict) else {}
        matches = rep.get("matches") or []
        seams = rep.get("splice_seams") or []
        return {
            "layout": item["layout"],
            "is_positive": item["is_positive"],
            "category": item["category"],
            "file": item["path"].name,
            "exit_code": r["exit"],
            "panic": r["panic"],
            "n_matches": len(matches),
            "n_seams": len(seams),
            "any_finding": (len(matches) + len(seams)) > 0,
            "ms": r["ms"],
        }

    comp_workers = min(12, max(1, os.cpu_count() or 8))
    with ThreadPoolExecutor(max_workers=comp_workers) as ex:
        rows = list(ex.map(_run_one, tasks))

    out_layouts: dict[str, Any] = {"data_origin": origin}
    for layout in ("zero_gutter_3panel", "padded_gutter_2x2"):
        sub = [r for r in rows if r["layout"] == layout]
        clean = [r for r in sub if not r["is_positive"]]
        pos = [r for r in sub if r["is_positive"]]
        clean_any_fp = sum(1 for r in clean if r["any_finding"])
        clean_dup_fp = sum(1 for r in clean if r["n_matches"] > 0)
        clean_seam_fp = sum(1 for r in clean if r["n_seams"] > 0)
        pos_dup_det = sum(1 for r in pos if r["n_matches"] > 0)
        clean_fpr = round(100.0 * clean_any_fp / max(1, len(clean)), 2)
        pos_recall = round(100.0 * pos_dup_det / max(1, len(pos)), 2)
        any_panic = any(r["panic"] for r in sub)
        by_atk: dict[str, Any] = {}
        for r in pos:
            cat = r["category"]
            by_atk.setdefault(cat, {"n": 0, "dup_detected": 0, "seam_fired": 0})
            by_atk[cat]["n"] += 1
            if r["n_matches"] > 0:
                by_atk[cat]["dup_detected"] += 1
            if r["n_seams"] > 0:
                by_atk[cat]["seam_fired"] += 1
        out_layouts[layout] = {
            "clean_n": len(clean),
            "clean_any_fp": clean_any_fp,
            "clean_dup_fp": clean_dup_fp,
            "clean_seam_fp": clean_seam_fp,
            "clean_fpr_pct": clean_fpr,
            "pos_n": len(pos),
            "pos_dup_detected": pos_dup_det,
            "pos_dup_recall_pct": pos_recall,
            "pos_by_attack": by_atk,
            "any_panic": any_panic,
            "passed": (not any_panic) and (clean_fpr <= 5.0) and (pos_recall >= 80.0),
        }
    return out_layouts


def _run_v03_security_and_fuzz_suite(cli: Path, work_dir: Path) -> list[dict[str, Any]]:
    """v0.3.0 security checks: BioImage.IO SPDX firewall, 5D ONNX OOM, airgapped/SSRF/tamper refusal."""
    checks: list[dict[str, Any]] = []
    sec_dir = work_dir / "v03_security"
    sec_dir.mkdir(parents=True, exist_ok=True)

    # 1. BioImage.IO rdf.yaml license firewall (CC-BY-NC blocked default, opt-in flagged; GPL always blocked; MIT allowed)
    rdf_results: dict[str, Any] = {}
    for lic in ("CC-BY-NC-4.0", "GPL-3.0-only", "MIT"):
        rdf_p = sec_dir / f"rdf_{lic}.yaml"
        rdf_p.write_text(
            f"format_version: 0.5.3\n"
            f"name: vv-test-{lic}\n"
            f"license: {lic}\n"
            f"inputs:\n"
            f"  - name: input\n"
            f"    axes: bcyx\n"
            f"    data_type: float32\n"
            f"outputs:\n"
            f"  - name: output\n"
            f"    axes: bcyx\n"
            f"    data_type: float32\n"
            f"weights:\n"
            f"  onnx:\n"
            f"    source: model.onnx\n"
            f"    sha256: {'a' * 64}\n",
            encoding="utf-8",
        )
        r_def = run_cli(cli, ["models", "import-bioimageio", str(rdf_p), "--json"], timeout_s=20)
        r_opt = run_cli(cli, ["models", "import-bioimageio", str(rdf_p), "--allow-research-only", "--json"], timeout_s=20)
        rdf_results[lic] = {
            "default_exit": r_def["exit"],
            "opt_in_exit": r_opt["exit"],
            "panic": r_def["panic"] or r_opt["panic"],
            "opt_in_summary": (r_opt["json"] or {}).get("summary", {}) if isinstance(r_opt["json"], dict) else None,
        }

    cc_nc_opt_summary = rdf_results["CC-BY-NC-4.0"].get("opt_in_summary") or {}
    cc_nc_flagged = bool(
        cc_nc_opt_summary.get("non_commercial_opt_in")
        or cc_nc_opt_summary.get("research_use_only")
        or cc_nc_opt_summary.get("commercial_safe") is False
        or "CC-BY-NC" in str(cc_nc_opt_summary.get("license", ""))
    )
    spdx_ok = (
        rdf_results["CC-BY-NC-4.0"]["default_exit"] != 0
        and rdf_results["CC-BY-NC-4.0"]["opt_in_exit"] == 0
        and cc_nc_flagged
        and rdf_results["GPL-3.0-only"]["default_exit"] != 0
        and rdf_results["GPL-3.0-only"]["opt_in_exit"] != 0
        and rdf_results["MIT"]["default_exit"] == 0
        and not any(v["panic"] for v in rdf_results.values())
    )
    checks.append(
        _record(
            "v03_bioimageio_spdx_license_firewall",
            "v03_security",
            spdx_ok,
            {
                "cc_by_nc_default_exit": rdf_results["CC-BY-NC-4.0"]["default_exit"],
                "cc_by_nc_opt_in_exit": rdf_results["CC-BY-NC-4.0"]["opt_in_exit"],
                "cc_by_nc_opt_in_flagged": cc_nc_flagged,
                "gpl_default_exit": rdf_results["GPL-3.0-only"]["default_exit"],
                "gpl_opt_in_exit": rdf_results["GPL-3.0-only"]["opt_in_exit"],
                "mit_default_exit": rdf_results["MIT"]["default_exit"],
            },
            tolerance="CC-BY-NC blocked default & flagged on opt-in; GPL always blocked; MIT allowed; 0 panics",
        )
    )

    # 2. Malformed 5D ONNX shape/OOM & corrupt ONNX payload guard
    bad_onnx = sec_dir / "malformed_5d.onnx"
    bad_onnx_bytes = b"\x08\x07\x12\x08bad_onnx\xff\xff\xff\xff"
    bad_onnx.write_bytes(bad_onnx_bytes)
    bad_man = sec_dir / "malformed_5d.manifest.json"
    bad_man.write_text(
        json.dumps(
            {
                "id": "malformed-5d-test",
                "name": "Malformed 5D ONNX Test",
                "version": "0.3.0",
                "license": "MIT License",
                "spdx_id": "MIT",
                "commercial_safe": True,
                "expected_sha256": hashlib.sha256(bad_onnx_bytes).hexdigest(),
                "size_mb": 0.001,
                "tasks": ["nuclei_3d_boundary_offset"],
                "training_datasets": ["Synthetic_CC0"],
            }
        ),
        encoding="utf-8",
    )
    oom_tensor = sec_dir / "oom_5d_tensor.json"
    oom_tensor.write_text(json.dumps({"shape": [1, 1, 10000, 10000, 10000], "data": [0.0]}), encoding="utf-8")
    r_5d_oom = run_cli(
        cli,
        [
            "v2", "--json", "onnx-run",
            "--model", str(bad_onnx),
            "--manifest", str(bad_man),
            "--tensor", str(oom_tensor),
            "--mode", "nuclei-3d-boundary-offset",
            "--backend", "tract",
        ],
        timeout_s=20,
    )
    # Also test malformed .h5ad on spatial-omics inspect directly
    bad_h5ad = sec_dir / "cyclic_corrupt.h5ad"
    bad_h5ad.write_bytes(b"\x89HDF\r\n\x1a\n\x02\x08\x08\x00" + struct.pack("<QQQQ", 0, 0xFFFFFFFFFFFFFFFF, 0, 0))
    r_bad_h5 = run_cli(cli, ["v2", "--json", "spatial-omics", "inspect", str(bad_h5ad)], timeout_s=15)
    oom_5d_ok = (
        r_5d_oom["exit"] != 0
        and not r_5d_oom["panic"]
        and r_bad_h5["exit"] != 0
        and not r_bad_h5["panic"]
    )
    checks.append(
        _record(
            "v03_malformed_5d_onnx_and_h5ad_guard",
            "v03_security",
            oom_5d_ok,
            {
                "onnx_5d_oom_exit": r_5d_oom["exit"],
                "onnx_5d_oom_panic": r_5d_oom["panic"],
                "corrupt_h5ad_inspect_exit": r_bad_h5["exit"],
                "corrupt_h5ad_inspect_panic": r_bad_h5["panic"],
            },
            tolerance="clean nonzero exit & 0 panics on malformed 5D ONNX/OOM and corrupt .h5ad",
        )
    )

    # 3. models pull --airgapped hard refusal, SSRF loopback/private-IP URL refusal, and SHA-256 tamper refusal
    mdir = sec_dir / "models_store"
    mdir.mkdir(exist_ok=True)
    r_air = run_cli(
        cli,
        ["--airgapped", "models", "pull", "pixelogy-nuclei-2d-fluo", "--models-dir", str(mdir), "--json"],
        timeout_s=20,
    )
    ssrf_urls = [
        "http://127.0.0.1:9999/model.onnx",
        "https://127.0.0.1/model.onnx",
        "https://10.0.0.1/model.onnx",
        "https://169.254.169.254/latest/meta-data/",
    ]
    ssrf_exits: dict[str, int] = {}
    ssrf_panics = 0
    for u in ssrf_urls:
        rs = run_cli(
            cli,
            [
                "models", "pull", "pixelogy-nuclei-2d-fluo",
                "--url", u,
                "--sha256", "a" * 64,
                "--models-dir", str(mdir),
                "--json",
            ],
            timeout_s=20,
        )
        ssrf_exits[u] = rs["exit"]
        if rs["panic"]:
            ssrf_panics += 1

    # Stage a clean local model, verify it passes `models verify`, then tamper 1 byte and assert nonzero exit
    clean_bytes = b"pixelogy-vv-tamper-check-payload-v030"
    clean_sha = hashlib.sha256(clean_bytes).hexdigest()
    tamper_id = "vv-tamper-probe"
    tamper_onnx = mdir / f"{tamper_id}.onnx"
    tamper_man = mdir / f"{tamper_id}.manifest.json"
    tamper_onnx.write_bytes(clean_bytes)
    tamper_man.write_text(
        json.dumps(
            {
                "id": tamper_id,
                "name": "VV Tamper Probe",
                "version": "0.3.0",
                "license": "MIT License",
                "spdx_id": "MIT",
                "commercial_safe": True,
                "expected_sha256": clean_sha,
                "size_mb": 0.001,
                "tasks": ["boundary_watershed_2d"],
                "training_datasets": ["Synthetic_CC0"],
            }
        ),
        encoding="utf-8",
    )
    r_v_clean = run_cli(cli, ["models", "verify", tamper_id, "--models-dir", str(mdir), "--json"], timeout_s=20)
    tamper_onnx.write_bytes(b"TAMPERED-vv-tamper-check-payload-v030")
    r_v_bad = run_cli(cli, ["models", "verify", tamper_id, "--models-dir", str(mdir), "--json"], timeout_s=20)

    sec_ok = (
        r_air["exit"] != 0
        and not r_air["panic"]
        and all(ec != 0 for ec in ssrf_exits.values())
        and ssrf_panics == 0
        and r_v_clean["exit"] == 0
        and not r_v_clean["panic"]
        and r_v_bad["exit"] != 0
        and not r_v_bad["panic"]
    )
    checks.append(
        _record(
            "v03_models_airgapped_ssrf_and_tamper_refusal",
            "v03_security",
            sec_ok,
            {
                "airgapped_exit": r_air["exit"],
                "ssrf_refusal_exits": ssrf_exits,
                "ssrf_panics": ssrf_panics,
                "verify_clean_exit": r_v_clean["exit"],
                "verify_tampered_exit": r_v_bad["exit"],
            },
            tolerance="--airgapped nonzero, all SSRF URLs refused nonzero, clean verify=0, tampered verify!=0, 0 panics",
        )
    )
    return checks


# ---------------------------------------------------------------------------
# Pillar 4 Runner
# ---------------------------------------------------------------------------

def run_pillar4(cli: Path, cache: Path, out_path: Path, quick: bool = False) -> dict[str, Any]:
    """Run the complete Pillar 4 adversarial, calibration honesty, fuzzer, audit & forensics suite."""
    t0 = time.perf_counter()
    checks: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="pixelogy_vv_p4_") as tmp:
        work_dir = Path(tmp)
        print(f"[Pillar 4] Running Adversarial, Fuzzing, Audit & Forensics Suite (quick={quick}) ...", flush=True)

        # 1. Calibration Honesty
        checks.extend(_run_calibration_honesty_suite(cli, work_dir))

        # 2. Degenerate & Edge Cases
        checks.extend(_run_degenerate_edge_cases(cli, work_dir))

        # 3. Malformed / Truncated Binary Codec Fuzzer
        checks.append(_run_codec_fuzzer(cli, work_dir, quick=quick))

        # 3b. v0.3.0 Security, SPDX Firewall, 5D ONNX OOM, Airgapped/SSRF/Tamper
        checks.extend(_run_v03_security_and_fuzz_suite(cli, work_dir))

        # 4. 11-Rule Reviewer #2 Audit Matrix
        checks.extend(_run_reviewer2_audit_matrix(cli, work_dir))

        # 5. Manuscript Forensics ROC / Precision-Recall & Composite Multi-Panel Suite
        forensics = _run_manuscript_forensics_roc(cli, cache, work_dir, quick=quick)
        ll_neg = forensics["negative_controls"]["lossless"]
        ly_neg = forensics["negative_controls"]["lossy_jpeg_gif"]
        pos_c = forensics["positive_controls"]
        comp_b = forensics["composite_multipanel_benchmark"]

        checks.append(
            _record(
                "forensics_negative_control_lossless_fpr",
                "manuscript_forensics",
                bool(ll_neg["passed"]),
                ll_neg,
                tolerance="FPR == 0.0% on default lossless scan-manuscript",
                latency_ms=ll_neg.get("latency_ms"),
            )
        )
        ly_skipped = bool(ly_neg.get("skipped"))
        ly_pass = (
            not ly_skipped
            and int(ly_neg.get("default_batches_timed_out") or 0) == 0
            and int(ly_neg.get("no_splice_batches_timed_out") or 0) == 0
            and ly_neg.get("default_fpr_pct") is not None
            and float(ly_neg["default_fpr_pct"]) <= 5.0
            and ly_neg.get("no_splice_fpr_pct") is not None
            and float(ly_neg["no_splice_fpr_pct"]) <= 5.0
        )
        checks.append(
            _record(
                "forensics_negative_control_lossy_fpr",
                "manuscript_forensics",
                ly_pass,
                ly_neg,
                skipped=ly_skipped,
                skip_status="SKIPPED_NOT_CACHED" if ly_skipped else None,
                tolerance="Lossy JPEG/GIF negative-control FPR <= 5.0% in BOTH default and --no-splice modes",
            )
        )
        checks.append(
            _record(
                "forensics_positive_control_core_recall",
                "manuscript_forensics",
                pos_c["core_recall_pct"] >= 85.0,
                {
                    "core_detected": pos_c["core_detected"],
                    "core_total": pos_c["core_perturbations"],
                    "core_recall_pct": pos_c["core_recall_pct"],
                    "all_detected": pos_c["detected_all"],
                    "all_total": pos_c["total_perturbations"],
                    "overall_recall_pct": pos_c["overall_recall_pct"],
                },
                tolerance="core_recall_pct >= 85.0%",
            )
        )
        prec_ok = (
            pos_c["mean_core_precision"] >= 0.90
            and pos_c["spurious_seams_on_non_splice"] == 0
        )
        checks.append(
            _record(
                "forensics_positive_control_precision_and_zero_spurious_seams",
                "manuscript_forensics",
                prec_ok,
                {
                    "mean_core_precision": pos_c["mean_core_precision"],
                    "min_core_precision": pos_c["min_core_precision"],
                    "spurious_seams_on_non_splice": pos_c["spurious_seams_on_non_splice"],
                },
                tolerance="mean_core_precision >= 0.90 AND 0 spurious splice seams on all non-splice cases",
            )
        )
        tf_loc_ok = (
            pos_c["transform_checked"] > 0
            and len(pos_c["transform_mismatches"]) == 0
            and pos_c["localized_checked"] > 0
            and pos_c["localization_missing"] == 0
            and pos_c["max_localization_error_px"] is not None
            and float(pos_c["max_localization_error_px"]) <= 4.0
        )
        checks.append(
            _record(
                "forensics_positive_control_transform_and_localization",
                "manuscript_forensics",
                tf_loc_ok,
                {
                    "transform_checked": pos_c["transform_checked"],
                    "transform_mismatches": pos_c["transform_mismatches"],
                    "localized_checked": pos_c["localized_checked"],
                    "localization_missing": pos_c["localization_missing"],
                    "max_localization_error_px": pos_c["max_localization_error_px"],
                },
                tolerance="100% exact D4/transform label match AND max localization error <= 4.0 px",
            )
        )
        z3p = comp_b["zero_gutter_3panel"]
        checks.append(
            _record(
                "forensics_composite_zero_gutter_3panel",
                "manuscript_forensics",
                bool(z3p["passed"]),
                {**z3p, "data_origin": comp_b["data_origin"]},
                tolerance="Tweet 5 zero-gutter 3-panel composites: clean FPR <= 5.0% AND manipulated dup recall >= 80.0%",
            )
        )
        p2x2 = comp_b["padded_gutter_2x2"]
        checks.append(
            _record(
                "forensics_composite_padded_2x2",
                "manuscript_forensics",
                bool(p2x2["passed"]),
                {**p2x2, "data_origin": comp_b["data_origin"]},
                tolerance="Padded white-gutter 2x2 composites: clean FPR <= 5.0% AND manipulated dup recall >= 80.0%",
            )
        )
        checks.append(
            _record(
                "forensics_allow_flagged_override",
                "manuscript_forensics",
                bool(forensics["allow_flagged_override"]["passed"]),
                forensics["allow_flagged_override"],
                tolerance="exit 0 with integrity_blocked_overridden=true",
            )
        )

    wall_s = round(time.perf_counter() - t0, 2)
    executed = [c for c in checks if not c.get("skipped")]
    passed = [c for c in executed if c["passed"]]
    failed = [c for c in executed if not c["passed"]]
    skipped = [c for c in checks if c.get("skipped")]

    for c in checks:
        tag = c.get("status", "SKIP") if c.get("skipped") else ("PASS" if c["passed"] else "FAIL")
        print(f"  [{tag:20s}] {c['id']:54s} ({c['section']})", flush=True)

    verdict: dict[str, Any] = {
        "pillar": "pillar4_adversarial_forensics",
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
            "skipped": len(skipped),
            "pass_rate_pct": round(len(passed) / max(len(executed), 1) * 100.0, 2),
            "lossless_negative_fpr_pct": forensics["negative_controls"]["lossless"]["fpr_pct"],
            "lossy_negative_default_fpr_pct": forensics["negative_controls"]["lossy_jpeg_gif"].get("default_fpr_pct"),
            "forensics_core_recall_pct": forensics["positive_controls"]["core_recall_pct"],
            "forensics_overall_recall_pct": forensics["positive_controls"]["overall_recall_pct"],
            "forensics_mean_core_precision": forensics["positive_controls"]["mean_core_precision"],
            "forensics_spurious_seams_non_splice": forensics["positive_controls"]["spurious_seams_on_non_splice"],
            "composite_zero_gutter_3panel_clean_fpr_pct": forensics["composite_multipanel_benchmark"]["zero_gutter_3panel"]["clean_fpr_pct"],
            "composite_zero_gutter_3panel_pos_recall_pct": forensics["composite_multipanel_benchmark"]["zero_gutter_3panel"]["pos_dup_recall_pct"],
            "composite_padded_2x2_clean_fpr_pct": forensics["composite_multipanel_benchmark"]["padded_gutter_2x2"]["clean_fpr_pct"],
            "composite_padded_2x2_pos_recall_pct": forensics["composite_multipanel_benchmark"]["padded_gutter_2x2"]["pos_dup_recall_pct"],
        },
        "manuscript_forensics_roc": forensics,
        "checks": checks,
    }
    write_verdict(out_path, verdict)
    print(
        f"[Pillar 4] Done in {wall_s}s: {len(passed)}/{len(executed)} executed passed "
        f"(failed={len(failed)}, skipped={len(skipped)}, "
        f"lossless FPR={verdict['summary']['lossless_negative_fpr_pct']}%, "
        f"lossy FPR={verdict['summary']['lossy_negative_default_fpr_pct']}%, "
        f"core recall={verdict['summary']['forensics_core_recall_pct']}%) -> {out_path}",
        flush=True,
    )
    return verdict


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Pixelogy V&V Pillar 4: Adversarial, Calibration Honesty, Codec Fuzzer, Audit & Forensics"
    )
    parser.add_argument("--cli", type=str, default=None, help="Path to pixelogy-hpc binary")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="Dataset cache directory")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_VERDICTS / "pillar4_adversarial_forensics.json",
        help="Output verdict JSON path",
    )
    parser.add_argument("--quick", action="store_true", help="Fast smoke subset mode")
    args = parser.parse_args()

    cli = resolve_cli(args.cli)
    verdict = run_pillar4(cli, args.cache, args.out, quick=args.quick)
    return 0 if verdict["summary"]["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
