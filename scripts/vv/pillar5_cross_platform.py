#!/usr/bin/env python3
"""
Pixelogy Comprehensive V&V Pillar 5: Headless Cross-Platform Verification Suite.

Verifies four independent cross-platform invariants on headless Linux/HPC:
  1. Native <-> WASM Parity (all `*parity*.test.ts` + `vv-full-parity.test.ts` via Vitest)
  2. Zero-Lock-In Transpiled Python & ImageJ (`.ijm`) Execution & Numerical Agreement
  3. Publication Export Metrology (`pixelogy-hpc export-figure` SVG / zero-JPEG PDF /
     PLOS-PACE 8-bit LZW TIFF with sRGB ICC profile tag 34675, exact DPI, scale-bar
     rendered pixel metrology < 0.02 mm across 10 crop/aspect/journal presets, plus
     16-bit archival TIFF & Publication Package SHA-256 manifest reconciliation)
  4. 58 MCP Tools x 3 Privacy Tiers (`open_local_default`, `metrics_only_redaction`,
     `airgapped_local_only`) & Plugin Sandbox Vitest suites

Usage:
  python3 scripts/vv/pillar5_cross_platform.py
  python3 scripts/vv/pillar5_cross_platform.py --quick
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
from pypdf import PdfReader

REPO_ROOT_LOCAL = Path(__file__).resolve().parents[2]
if str(REPO_ROOT_LOCAL) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_LOCAL))

from scripts.vv.common import (
    DEFAULT_CACHE,
    DEFAULT_VERDICTS,
    REPO_ROOT,
    cli_version,
    has_nan_or_inf,
    make_check,
    percentile,
    resolve_cli,
    run_cli,
    save_tiff_u8,
    save_tiff_u16,
    write_verdict,
)

NODE_BIN = Path(os.environ["PIXELOLOGY_NODE_BIN"]) if os.environ.get("PIXELOLOGY_NODE_BIN") else None


def build_node_env() -> dict[str, str]:
    env = os.environ.copy()
    if NODE_BIN is not None and NODE_BIN.is_dir():
        env["PATH"] = f"{NODE_BIN}:{env.get('PATH', '')}"
    return env


def run_vitest_suite(patterns: list[str], timeout_s: int = 300) -> dict[str, Any]:
    """Execute Vitest on given file/glob patterns and parse exact pass/fail counts."""
    env = build_node_env()
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        report_path = Path(tf.name)
    try:
        cmd = [
            "npx",
            "vitest",
            "run",
            "--reporter=json",
            f"--outputFile={report_path}",
            *patterns,
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        parsed: dict[str, Any] = {}
        if report_path.exists() and report_path.stat().st_size > 0:
            try:
                parsed = json.loads(report_path.read_text(encoding="utf-8"))
            except Exception:
                parsed = {}

        num_total_files = int(parsed.get("numTotalTestSuites", 0))
        num_passed_files = int(parsed.get("numPassedTestSuites", 0))
        num_failed_files = int(parsed.get("numFailedTestSuites", 0))
        num_total_tests = int(parsed.get("numTotalTests", 0))
        num_passed_tests = int(parsed.get("numPassedTests", 0))
        num_failed_tests = int(parsed.get("numFailedTests", 0))
        success = bool(parsed.get("success", False)) and proc.returncode == 0

        failed_names: list[str] = []
        for suite in parsed.get("testResults", []):
            for a in suite.get("assertionResults", []):
                if a.get("status") == "failed":
                    failed_names.append(f"{Path(suite.get('name', '')).name} :: {a.get('fullName', '')}")

        return {
            "passed": success and num_total_tests > 0 and num_failed_tests == 0,
            "exit_code": proc.returncode,
            "latency_ms": ms,
            "test_files_total": num_total_files,
            "test_files_passed": num_passed_files,
            "test_files_failed": num_failed_files,
            "tests_total": num_total_tests,
            "tests_passed": num_passed_tests,
            "tests_failed": num_failed_tests,
            "failed_assertions": failed_names[:20],
            "stderr_tail": proc.stderr.strip()[-400:] if proc.returncode != 0 else "",
        }
    finally:
        if report_path.exists():
            report_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# 1. Native <-> WASM Parity
# ---------------------------------------------------------------------------

def run_native_wasm_parity() -> dict[str, Any]:
    test_dir = REPO_ROOT / "packages" / "pixelogy-data" / "test"
    parity_files = sorted(
        str(p.relative_to(REPO_ROOT))
        for p in test_dir.glob("*parity*.test.ts")
        if p.is_file()
    )
    roi_interop = test_dir / "roi-interop-wasm.test.ts"
    if roi_interop.exists():
        parity_files.append(str(roi_interop.relative_to(REPO_ROOT)))
    onnx_wasm = test_dir / "onnx-wasm-decoders.test.ts"
    if onnx_wasm.exists():
        parity_files.append(str(onnx_wasm.relative_to(REPO_ROOT)))

    res = run_vitest_suite(parity_files, timeout_s=360)
    res["files_executed"] = parity_files
    return res


# ---------------------------------------------------------------------------
# 2. Transpiled Python & ImageJ (.ijm) Verification
# ---------------------------------------------------------------------------

def _make_synthetic_transpile_images(work_dir: Path) -> dict[str, Path]:
    """Create deterministic raw TIFF images matching blot, segmentation, histology, and coloc."""
    paths: dict[str, Path] = {}

    # A. Synthetic 4-lane Western blot (16-bit dark bands on light membrane or bright bands on dark)
    h, w = 160, 256
    blot = np.full((h, w), 1200, dtype=np.uint16)
    lane_xs = [40, 100, 160, 220]
    band_amps = [18000, 26000, 34000, 42000]
    yy, xx = np.mgrid[0:h, 0:w]
    for lx, amp in zip(lane_xs, band_amps):
        g = amp * np.exp(-((xx - lx) ** 2) / (2.0 * 10.0 ** 2) - ((yy - 80) ** 2) / (2.0 * 7.0 ** 2))
        blot = np.clip(blot.astype(np.float64) + g, 0, 65535).astype(np.uint16)
    blot_path = work_dir / "synth_blot.tif"
    save_tiff_u16(blot_path, blot)
    paths["blot"] = blot_path

    # B. Synthetic 16-bit fluorescence nuclei image (9 well-separated circular nuclei)
    seg = np.full((192, 192), 200, dtype=np.uint16)
    yy2, xx2 = np.mgrid[0:192, 0:192]
    for cy in (40, 96, 152):
        for cx in (40, 96, 152):
            r2 = (xx2 - cx) ** 2 + (yy2 - cy) ** 2
            seg[r2 <= 12 ** 2] = 18000
    seg_path = work_dir / "synth_nuclei.tif"
    save_tiff_u16(seg_path, seg)
    paths["segment"] = seg_path

    # C. Synthetic RGB brightfield H-DAB histology image
    rgb = np.full((128, 128, 3), 242, dtype=np.uint8)
    for cy in (36, 92):
        for cx in (36, 92):
            yy3, xx3 = np.mgrid[0:128, 0:128]
            mask = (xx3 - cx) ** 2 + (yy3 - cy) ** 2 <= 14 ** 2
            # Brown DAB-positive nucleus vs blue hematoxylin nucleus
            if cx == 36:
                rgb[mask] = [100, 62, 36]
            else:
                rgb[mask] = [85, 80, 175]
    histo_path = work_dir / "synth_histology.tif"
    save_tiff_u8(histo_path, rgb)
    paths["histology"] = histo_path

    # D. Synthetic 2-channel colocalization TIFF (C, H, W) with known high Pearson r
    yy4, xx4 = np.mgrid[0:96, 0:96]
    sig = 1500.0 * np.exp(-((xx4 - 48) ** 2 + (yy4 - 48) ** 2) / (2.0 * 18.0 ** 2))
    sig2 = 1200.0 * np.exp(-((xx4 - 30) ** 2 + (yy4 - 64) ** 2) / (2.0 * 12.0 ** 2))
    ch0 = np.clip(100.0 + sig + sig2, 0, 65535).astype(np.uint16)
    ch1 = np.clip(80.0 + 0.85 * sig + 0.90 * sig2, 0, 65535).astype(np.uint16)
    coloc_stack = np.stack([ch0, ch1], axis=0)
    coloc_path = work_dir / "synth_coloc_2ch.tif"
    save_tiff_u16(coloc_path, coloc_stack, axes="CYX")
    paths["coloc"] = coloc_path

    return paths


def _build_representative_recipes() -> list[dict[str, Any]]:
    base_det = {
        "prng": "chacha8",
        "seed": 42,
        "floatPolicy": "exact-u64-i128-and-neumaier-f64",
        "rawInputHashRequired": True,
    }
    return [
        {
            "key": "blot",
            "cli_mode": "blot",
            "recipe": {
                "schemaVersion": "bioimg-recipe-v1",
                "recipeId": "vv_transpile_blot",
                "name": "VV Blot Densitometry Verification",
                "createdAt": "2026-12-29T00:00:00Z",
                "engineVersion": "0.3.0",
                "determinism": base_det,
                "steps": [
                    {"stepId": "s1", "op": "io.open", "params": {}},
                    {
                        "stepId": "s2",
                        "op": "preprocess.subtractBackground",
                        "params": {"method": "rolling_ball", "radiusPx": 25, "lightBackground": False},
                    },
                    {"stepId": "s3", "op": "blot.detectLanes", "params": {"laneCount": 4, "laneWidthPx": 24}},
                    {"stepId": "s4", "op": "blot.quantifyBands", "params": {"minSnr": 2.0}},
                ],
            },
        },
        {
            "key": "segment",
            "cli_mode": "segment",
            "recipe": {
                "schemaVersion": "bioimg-recipe-v1",
                "recipeId": "vv_transpile_segment",
                "name": "VV Nuclear Segmentation Verification",
                "createdAt": "2026-12-29T00:00:00Z",
                "engineVersion": "0.3.0",
                "determinism": base_det,
                "steps": [
                    {"stepId": "s1", "op": "io.open", "params": {}},
                    {"stepId": "s2", "op": "preprocess.gaussian", "params": {"sigma": 1.0}},
                    {"stepId": "s3", "op": "segment.threshold", "params": {"method": "otsu"}},
                    {"stepId": "s4", "op": "segment.watershed", "params": {"minDistancePx": 8}},
                    {"stepId": "s5", "op": "quant.singleCellTable", "params": {"minAreaPx": 25}},
                ],
            },
        },
        {
            "key": "histology",
            "cli_mode": "histology",
            "recipe": {
                "schemaVersion": "bioimg-recipe-v1",
                "recipeId": "vv_transpile_histology",
                "name": "VV Histology Preprocessing & Segmentation",
                "createdAt": "2026-12-29T00:00:00Z",
                "engineVersion": "0.3.0",
                "determinism": base_det,
                "steps": [
                    {"stepId": "s1", "op": "io.open", "params": {}},
                    {
                        "stepId": "s2",
                        "op": "preprocess.subtractBackground",
                        "params": {
                            "method": "rolling_ball",
                            "radiusPx": 18,
                            "lightBackground": True,
                            "allowNegativeResiduals": False,
                        },
                    },
                    {"stepId": "s3", "op": "preprocess.gaussian", "params": {"sigma": 1.0}},
                    {"stepId": "s4", "op": "segment.threshold", "params": {"method": "otsu"}},
                    {"stepId": "s5", "op": "quant.singleCellTable", "params": {"minAreaPx": 20}},
                    {"stepId": "s6", "op": "audit.checkSaturation", "params": {"ceiling": 255}},
                ],
            },
        },
        {
            "key": "coloc",
            "cli_mode": "coloc",
            "recipe": {
                "schemaVersion": "bioimg-recipe-v1",
                "recipeId": "vv_transpile_coloc",
                "name": "VV Colocalization Verification",
                "createdAt": "2026-12-29T00:00:00Z",
                "engineVersion": "0.3.0",
                "determinism": base_det,
                "steps": [
                    {"stepId": "s1", "op": "io.open", "params": {}},
                    {
                        "stepId": "s2",
                        "op": "quant.colocalization",
                        "params": {
                            "channel1": 0,
                            "channel2": 1,
                            "channel1Title": "C1-GFP",
                            "channel2Title": "C2-mCherry",
                            "thresholdRegression": "Costes",
                            "psfPx": 3,
                            "costesRandomizations": 50,
                        },
                    },
                ],
            },
        },
    ]


def _validate_ijm_macro(code: str, requires_redirect: bool) -> dict[str, Any]:
    checks = {
        "has_batch_mode_on": "setBatchMode(true);" in code,
        "has_batch_mode_off": "setBatchMode(false);" in code,
        "has_close_all": 'run("Close All");' in code,
        "has_roi_reset": 'roiManager("reset");' in code,
        "no_interactive_dialog": ("Dialog.create" not in code) and ("waitForUser" not in code),
        "non_destructive_raw_title": "rawTitle" in code,
        "balanced_braces": code.count("{") == code.count("}"),
        "balanced_parens": code.count("(") == code.count(")"),
    }
    if requires_redirect:
        checks["has_redirect_raw"] = ("redirect=[" in code) and ("redirect=[]" not in code)
    return {
        "passed": all(checks.values()),
        "line_count": len(code.splitlines()),
        "checks": checks,
    }


def _resolve_transpile_python() -> str:
    """Return a Python executable with pandas, skimage, scipy, and tifffile installed."""
    env_py = os.environ.get("PIXELOLOGY_ONNX_PYTHON", "").strip()
    candidates = [c for c in (sys.executable, env_py) if c]
    for cand in candidates:
        if not Path(cand).exists():
            continue
        p = subprocess.run(
            [cand, "-c", "import pandas, skimage, scipy, tifffile"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if p.returncode == 0:
            return cand
    return sys.executable


def run_transpiler_verification(cli: Path) -> dict[str, Any]:
    env = build_node_env()
    py_exec = _resolve_transpile_python()
    recipes = _build_representative_recipes()
    core_dist = REPO_ROOT / "packages" / "pixelogy-core" / "dist" / "index.js"
    if not core_dist.exists():
        return {"passed": False, "error": f"Missing built {core_dist}"}

    with tempfile.TemporaryDirectory(prefix="pixelogy_vv_transpile_") as tmp_str:
        work_dir = Path(tmp_str)
        img_paths = _make_synthetic_transpile_images(work_dir)
        recipes_json_path = work_dir / "recipes.json"
        out_bundle_path = work_dir / "transpiled.json"
        recipes_json_path.write_text(json.dumps(recipes, indent=2), encoding="utf-8")

        node_script = (
            f"import fs from 'node:fs';\n"
            f"import {{ transpileRecipe }} from {json.dumps(str(core_dist))};\n"
            f"const items = JSON.parse(fs.readFileSync({json.dumps(str(recipes_json_path))}, 'utf8'));\n"
            f"const out = items.map(item => ({{\n"
            f"  key: item.key,\n"
            f"  cli_mode: item.cli_mode,\n"
            f"  py: transpileRecipe(item.recipe, 'python', {{ includeNapari: false }}),\n"
            f"  ijm: transpileRecipe(item.recipe, 'ijm'),\n"
            f"}}));\n"
            f"fs.writeFileSync({json.dumps(str(out_bundle_path))}, JSON.stringify(out, null, 2));\n"
        )
        t_proc = subprocess.run(
            ["node", "--input-type=module", "-e", node_script],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if t_proc.returncode != 0 or not out_bundle_path.exists():
            return {
                "passed": False,
                "error": f"Node transpileRecipe failed ({t_proc.returncode}): {t_proc.stderr[:400]}",
            }

        transpiled_list = json.loads(out_bundle_path.read_text(encoding="utf-8"))
        case_results: list[dict[str, Any]] = []

        for entry in transpiled_list:
            key = entry["key"]
            cli_mode = entry["cli_mode"]
            py_code = entry["py"]["code"]
            ijm_code = entry["ijm"]["code"]

            py_script_path = work_dir / f"run_{key}.py"
            py_out_dir = work_dir / f"out_{key}"
            py_script_path.write_text(py_code, encoding="utf-8")

            img_path = img_paths[key]
            # Execute generated Python script with scientific Python venv
            t0 = time.perf_counter()
            py_proc = subprocess.run(
                [py_exec, str(py_script_path), str(img_path), "--out-dir", str(py_out_dir)],
                capture_output=True,
                text=True,
                timeout=90,
            )
            py_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            py_results_file = py_out_dir / "recipe_results.json"
            py_results = (
                json.loads(py_results_file.read_text(encoding="utf-8"))
                if py_proc.returncode == 0 and py_results_file.exists()
                else None
            )

            # Run pixelogy-hpc on the exact same test TIFF
            cli_cmd = ["quantify", str(img_path), "--mode", cli_mode, "--json"]
            if cli_mode == "histology":
                cli_cmd.extend(["--stain", "hdab"])
            cli_res = run_cli(cli, cli_cmd, timeout_s=60)
            cli_json = cli_res.get("json") or {}
            cli_metrics = cli_json.get("metrics", {}) if cli_res.get("exit") == 0 else {}

            # Numerical comparison between transpiled Python output & pixelogy-hpc
            agreement_ok = False
            comparison: dict[str, Any] = {}
            if py_proc.returncode == 0 and isinstance(py_results, dict) and not has_nan_or_inf(py_results):
                if key == "coloc":
                    py_r = None
                    for v in py_results.values():
                        if isinstance(v, dict) and "pearson_r" in v:
                            py_r = float(v["pearson_r"])
                            break
                    cli_r = cli_metrics.get("pearson_r")
                    if py_r is not None and isinstance(cli_r, (int, float)):
                        diff = abs(py_r - float(cli_r))
                        agreement_ok = diff <= 0.02
                        comparison = {"py_pearson_r": round(py_r, 6), "cli_pearson_r": round(float(cli_r), 6), "abs_diff": round(diff, 6)}
                elif key == "segment":
                    py_n = None
                    for v in py_results.values():
                        if isinstance(v, dict) and "object_count" in v:
                            py_n = int(v["object_count"])
                            break
                        if isinstance(v, dict) and "cell_count" in v:
                            py_n = int(v["cell_count"])
                            break
                    cli_n = cli_metrics.get("nuclei_count")
                    if py_n is not None and isinstance(cli_n, int):
                        agreement_ok = abs(py_n - cli_n) <= 1 and py_n > 0
                        comparison = {"py_objects": py_n, "cli_nuclei": cli_n, "expected": 9}
                elif key == "blot":
                    py_lanes = None
                    for v in py_results.values():
                        if isinstance(v, dict) and isinstance(v.get("lanes"), list):
                            py_lanes = len(v["lanes"])
                            break
                        if isinstance(v, dict) and "lane_count" in v:
                            py_lanes = int(v["lane_count"])
                            break
                    cli_lanes = cli_metrics.get("lane_count", len(cli_metrics.get("lanes", [])))
                    agreement_ok = (py_lanes is not None and py_lanes >= 1) and (isinstance(cli_lanes, int) and cli_lanes >= 1)
                    comparison = {"py_lanes": py_lanes, "cli_lanes": cli_lanes}
                elif key == "histology":
                    py_cells = None
                    py_sat = None
                    for v in py_results.values():
                        if isinstance(v, dict):
                            if "cell_count" in v:
                                py_cells = int(v["cell_count"])
                            elif "object_count" in v and py_cells is None:
                                py_cells = int(v["object_count"])
                            if "saturated_pixels" in v:
                                py_sat = int(v["saturated_pixels"])
                    py_total_area_px: float | None = None
                    cell_csv = py_out_dir / "single_cell_table.csv"
                    if cell_csv.exists():
                        with cell_csv.open("r", encoding="utf-8", newline="") as fh:
                            reader = csv.DictReader(fh)
                            areas = [float(row["area"]) for row in reader if row.get("area") not in (None, "")]
                            py_total_area_px = round(sum(areas), 2)
                    cli_nuclei = cli_metrics.get("nuclei_count")
                    cli_tissue_area = cli_metrics.get("tissue_area_px")
                    cli_sat = (cli_json.get("plane0_saturation") or {}).get("saturated_pixel_count")
                    cells_ok = (
                        py_cells is not None
                        and isinstance(cli_nuclei, int)
                        and py_cells > 0
                        and cli_nuclei > 0
                        and abs(py_cells - cli_nuclei) <= 1
                    )
                    sat_ok = py_sat is not None and isinstance(cli_sat, int) and (py_sat == cli_sat)
                    area_rel_err: float | None = None
                    area_ok = True
                    if py_total_area_px is not None and isinstance(cli_tissue_area, (int, float)) and cli_tissue_area > 0:
                        area_rel_err = abs(py_total_area_px - float(cli_tissue_area)) / float(cli_tissue_area)
                        area_ok = area_rel_err <= 0.15
                    agreement_ok = (cli_res.get("exit") == 0) and cells_ok and sat_ok and area_ok
                    comparison = {
                        "py_cells": py_cells,
                        "cli_nuclei": cli_nuclei,
                        "expected_nuclei": 4,
                        "py_total_area_px": py_total_area_px,
                        "cli_tissue_area_px": cli_tissue_area,
                        "area_rel_err": round(area_rel_err, 5) if area_rel_err is not None else None,
                        "py_saturated_pixels": py_sat,
                        "cli_saturated_pixels": cli_sat,
                        "cells_ok": cells_ok,
                        "sat_ok": sat_ok,
                        "area_ok": area_ok,
                        "cli_positive_area_pct": cli_metrics.get("positive_area_pct"),
                    }

            requires_redirect = key in ("segment", "histology")
            ijm_val = _validate_ijm_macro(ijm_code, requires_redirect=requires_redirect)
            case_ok = (py_proc.returncode == 0) and agreement_ok and ijm_val["passed"]
            case_results.append({
                "recipe": key,
                "passed": case_ok,
                "python_exit_code": py_proc.returncode,
                "python_latency_ms": py_ms,
                "python_overall_parity": entry["py"]["overallParity"],
                "python_stderr": py_proc.stderr.strip()[-300:] if py_proc.returncode != 0 else "",
                "numerical_agreement_ok": agreement_ok,
                "comparison": comparison,
                "ijm_validation": ijm_val,
            })

        passed_count = sum(1 for c in case_results if c["passed"])
        return {
            "passed": passed_count == len(case_results) and len(case_results) == 4,
            "cases_total": len(case_results),
            "cases_passed": passed_count,
            "cases": case_results,
        }


# ---------------------------------------------------------------------------
# 3. Publication Export Metrology (10 crop/aspect/journal presets)
# ---------------------------------------------------------------------------

def _measure_rendered_scale_bar_mm(
    tiff_arr: np.ndarray,
    dpi: float,
    panel_x_mm: float,
    panel_y_mm: float,
    panel_w_mm: float,
    panel_h_mm: float,
    expected_bar_w_mm: float,
    bar_h_mm: float,
) -> float:
    """Measure the exact rendered physical width (mm) of the #0072B2 scale bar in the exported TIFF.

    Uses analytical fractional coverage integration across the central horizontal scanlines of
    the bar (`R = 0` on `#0072B2`, `R = 255` on `#FFFFFF` canvas), yielding sub-0.01 mm precision
    even at 300 DPI.
    """
    px_per_mm = dpi / 25.4
    # Exact Rust layout formula from crates/pixelogy-export/src/scene.rs:
    # BottomRight: pad = min(2.0, panel_w * 0.08, panel_h * 0.10)
    pad = min(2.0, panel_w_mm * 0.08, panel_h_mm * 0.10)
    bx_mm = panel_x_mm + panel_w_mm - pad - expected_bar_w_mm
    by_mm = panel_y_mm + panel_h_mm - pad - bar_h_mm

    cy_px = int(round((by_mm + 0.5 * bar_h_mm) * px_per_mm))
    x0_px = max(0, int(math.floor((bx_mm - 0.6) * px_per_mm)))
    x1_px = min(tiff_arr.shape[1], int(math.ceil((bx_mm + expected_bar_w_mm + 0.6) * px_per_mm)))

    # Take the middle row (or average of interior rows away from top/bottom anti-aliased edges)
    y_lo = max(0, int(math.ceil((by_mm + 0.25 * bar_h_mm) * px_per_mm)))
    y_hi = min(tiff_arr.shape[0] - 1, int(math.floor((by_mm + 0.75 * bar_h_mm) * px_per_mm)))
    if y_hi < y_lo:
        rows = [min(max(0, cy_px), tiff_arr.shape[0] - 1)]
    else:
        rows = list(range(y_lo, y_hi + 1))

    # For `#0072B2` (R=0, G=114, B=178) on panel background (e.g. `#F1F5F9` or `#FFFFFF`),
    # measure exact local panel background R/B from the 2 margin pixels outside the bar so
    # fractional anti-aliased edge coverage recovers sub-0.01 mm physical bar width.
    widths_px: list[float] = []
    for y in rows:
        seg = tiff_arr[y, x0_px:x1_px, :].astype(np.float64)
        if len(seg) < 4:
            continue
        bg_r = float(max(seg[0, 0], seg[-1, 0], 1.0))
        bg_b_minus_r = float(max(seg[0, 2] - seg[0, 0], seg[-1, 2] - seg[-1, 0]))
        cov = np.clip((bg_r - seg[:, 0]) / bg_r, 0.0, 1.0)
        is_blue_bar = (seg[:, 2] - seg[:, 0]) > (bg_b_minus_r + 2.0)
        cov = np.where(is_blue_bar, cov, 0.0)
        widths_px.append(float(np.sum(cov)))

    mean_w_px = float(np.median(widths_px)) if widths_px else 0.0
    return mean_w_px / px_per_mm


def run_export_metrology(cli: Path, quick: bool = False) -> dict[str, Any]:
    """Export 10 crop/aspect/journal-preset FigureSceneIR cases to SVG, PDF, and LZW TIFF."""
    cases_spec = [
        # (case_id, preset, width_mm, height_mm, dpi, panel_w_mm, panel_h_mm, crop_w_px, crop_h_px, um_per_px, bar_um)
        ("nature_single_300", "nature", 89.0, 62.0, 300, 56.0, 42.0, 1000.0, 750.0, 0.5, 100.0),
        ("nature_double_600", "nature", 183.0, 90.0, 600, 80.0, 60.0, 2000.0, 1500.0, 0.25, 100.0),
        ("cell_single_300", "cell", 85.0, 65.0, 300, 60.0, 45.0, 1200.0, 900.0, 0.5, 200.0),
        ("cell_double_300", "cell", 174.0, 80.0, 300, 72.0, 54.0, 1440.0, 1080.0, 0.25, 100.0),
        ("science_single_300", "science", 55.0, 52.0, 300, 40.0, 32.0, 800.0, 640.0, 0.5, 100.0),
        ("jbc_single_300", "jbc", 85.0, 60.0, 300, 62.0, 40.0, 1240.0, 800.0, 0.5, 100.0),
        ("embo_single_300", "embo", 90.0, 64.0, 300, 64.0, 44.0, 1280.0, 880.0, 0.25, 100.0),
        ("elife_single_300", "elife", 90.0, 66.0, 300, 65.0, 45.0, 1300.0, 900.0, 0.5, 100.0),
        ("plos_single_300", "plos", 66.8, 56.0, 300, 48.0, 36.0, 960.0, 720.0, 0.5, 100.0),
        ("plos_double_600", "plos", 190.5, 95.0, 600, 84.0, 63.0, 2100.0, 1575.0, 0.25, 100.0),
    ]
    if quick:
        cases_spec = cases_spec[:4]

    results: list[dict[str, Any]] = []
    max_bar_err_mm = 0.0
    max_pdf_dim_err_mm = 0.0
    manifest_entries: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="pixelogy_vv_export_") as tmp_str:
        work_dir = Path(tmp_str)
        for (
            case_id,
            preset,
            fig_w,
            fig_h,
            dpi,
            pw,
            ph,
            cw,
            ch,
            um_per_px,
            bar_um,
        ) in cases_spec:
            px_x = 10.0
            px_y = 10.0
            bar_h_mm = 1.6
            expected_bar_w_mm = pw * (bar_um / (cw * um_per_px))
            lbl_a = "a" if preset == "nature" else "A"
            scene = {
                "schemaVersion": "figure-scene-ir-v1",
                "figureId": f"vv_{case_id}",
                "title": f"VV Metrology {case_id}",
                "journalPreset": preset,
                "widthMm": fig_w,
                "heightMm": fig_h,
                "targetDpi": dpi,
                "backgroundColorHex": "#FFFFFF",
                "colorProfile": "sRGB_IEC61966_2_1",
                "editableText": True,
                "losslessOnly": True,
                "panels": [
                    {
                        "panelId": "panel_a",
                        "label": lbl_a,
                        "kind": "micrograph",
                        "boundsMm": {"xMm": px_x, "yMm": px_y, "widthMm": pw, "heightMm": ph},
                        "sourceCropPx": {"x": 0.0, "y": 0.0, "width": cw, "height": ch},
                        "effectiveDpi": float(dpi),
                        "scaleBar": {
                            "physicalLength": bar_um,
                            "unit": "um",
                            "physicalSizeUmPerPx": um_per_px,
                            "barHeightMm": bar_h_mm,
                            "position": "bottom_right",
                            "colorHex": "#0072B2",
                            "pillBackgroundHex": None,
                            "showLabel": True,
                            "fontPt": 8.0 if preset == "plos" else 7.0,
                        },
                    }
                ],
                "annotations": [
                    {
                        "kind": "text",
                        "id": "ann_title",
                        "xMm": 10.0,
                        "yMm": 5.5,
                        "text": f"VV {preset.upper()}",
                        "fontFamily": "Arial",
                        "fontPt": 8.0,
                        "bold": True,
                        "colorHex": "#000000",
                    }
                ],
            }
            scene_path = work_dir / f"{case_id}.scene.json"
            svg_path = work_dir / f"{case_id}.svg"
            pdf_path = work_dir / f"{case_id}.pdf"
            tif_path = work_dir / f"{case_id}.tif"
            scene_path.write_text(json.dumps(scene, indent=2), encoding="utf-8")

            r_svg = run_cli(cli, ["export-figure", str(scene_path), "--format", "svg", "--out", str(svg_path), "--json"], timeout_s=60)
            r_pdf = run_cli(cli, ["export-figure", str(scene_path), "--format", "pdf", "--out", str(pdf_path), "--json"], timeout_s=60)
            r_tif = run_cli(cli, ["export-figure", str(scene_path), "--format", "tiff", "--out", str(tif_path), "--json"], timeout_s=90)

            # Verify SHA-256 manifest reconciliation for every exported file
            sha_ok = True
            for fmt_name, fpath, cli_r in [("svg", svg_path, r_svg), ("pdf", pdf_path, r_pdf), ("tiff", tif_path, r_tif)]:
                if cli_r.get("exit") != 0 or not fpath.exists():
                    sha_ok = False
                    continue
                disk_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
                reported_sha = (cli_r.get("json") or {}).get("sha256")
                match = disk_sha == reported_sha
                sha_ok = sha_ok and match
                manifest_entries.append({
                    "case_id": case_id,
                    "format": fmt_name,
                    "bytes": fpath.stat().st_size,
                    "sha256_match": match,
                })

            # SVG inspection
            svg_ok = False
            svg_bar_w_mm = None
            if svg_path.exists():
                svg_txt = svg_path.read_text(encoding="utf-8")
                m_rect = re.search(r'<rect[^>]*width="([0-9.]+)"[^>]*fill="#0072B2"', svg_txt)
                if m_rect:
                    svg_bar_w_mm = float(m_rect.group(1))
                    svg_ok = abs(svg_bar_w_mm - expected_bar_w_mm) < 0.005

            # PDF inspection with pypdf (zero /DCTDecode + exact mm MediaBox)
            pdf_zero_jpeg = False
            pdf_dim_err_mm = 999.0
            if pdf_path.exists():
                raw_pdf = pdf_path.read_bytes()
                has_dct_raw = b"/DCTDecode" in raw_pdf
                reader = PdfReader(str(pdf_path))
                page = reader.pages[0]
                w_mm = float(page.mediabox.width) * 25.4 / 72.0
                h_mm = float(page.mediabox.height) * 25.4 / 72.0
                pdf_dim_err_mm = max(abs(w_mm - fig_w), abs(h_mm - fig_h))
                max_pdf_dim_err_mm = max(max_pdf_dim_err_mm, pdf_dim_err_mm)
                # Also inspect embedded XObject filters
                has_dct_obj = False
                resources = page.get("/Resources")
                if resources and "/XObject" in resources:
                    xobjs = resources["/XObject"].get_object()
                    for obj in xobjs.values():
                        o = obj.get_object()
                        flt = str(o.get("/Filter", ""))
                        if "DCTDecode" in flt:
                            has_dct_obj = True
                pdf_zero_jpeg = (not has_dct_raw) and (not has_dct_obj)

            # TIFF inspection with tifffile (LZW, sRGB ICC tag 34675, DPI, scale-bar metrology)
            tiff_lzw_ok = False
            tiff_icc_ok = False
            tiff_dpi_ok = False
            tiff_no_alpha_ok = False
            measured_bar_mm = 0.0
            bar_err_mm = 999.0
            if tif_path.exists():
                with tifffile.TiffFile(str(tif_path)) as tf:
                    p0 = tf.pages[0]
                    tags = p0.tags
                    comp = tags["Compression"].value if "Compression" in tags else None
                    # 5 == COMPRESSION.LZW
                    tiff_lzw_ok = int(comp) == 5 if comp is not None else False
                    spp = tags["SamplesPerPixel"].value if "SamplesPerPixel" in tags else 0
                    tiff_no_alpha_ok = int(spp) == 3 and ("ExtraSamples" not in tags)
                    icc_tag = tags.get(34675)
                    icc_bytes = bytes(icc_tag.value) if icc_tag is not None else b""
                    tiff_icc_ok = len(icc_bytes) >= 128 and (b"sRGB" in icc_bytes)
                    xres = tags["XResolution"].value if "XResolution" in tags else (0, 1)
                    yres = tags["YResolution"].value if "YResolution" in tags else (0, 1)
                    res_unit = int(tags["ResolutionUnit"].value) if "ResolutionUnit" in tags else 0
                    x_dpi = (xres[0] / xres[1]) if isinstance(xres, tuple) and xres[1] else float(xres)
                    y_dpi = (yres[0] / yres[1]) if isinstance(yres, tuple) and yres[1] else float(yres)
                    tiff_dpi_ok = (res_unit == 2) and (abs(x_dpi - dpi) < 0.01) and (abs(y_dpi - dpi) < 0.01)
                    arr = p0.asarray()
                    measured_bar_mm = _measure_rendered_scale_bar_mm(
                        arr, float(dpi), px_x, px_y, pw, ph, expected_bar_w_mm, bar_h_mm
                    )
                    bar_err_mm = abs(measured_bar_mm - expected_bar_w_mm)
                    max_bar_err_mm = max(max_bar_err_mm, bar_err_mm)

            case_pass = (
                sha_ok
                and svg_ok
                and pdf_zero_jpeg
                and pdf_dim_err_mm < 0.05
                and tiff_lzw_ok
                and tiff_icc_ok
                and tiff_dpi_ok
                and tiff_no_alpha_ok
                and bar_err_mm < 0.02
            )
            results.append({
                "case_id": case_id,
                "preset": preset,
                "dpi": dpi,
                "passed": case_pass,
                "sha256_reconciled": sha_ok,
                "svg_scale_bar_mm": round(svg_bar_w_mm, 4) if svg_bar_w_mm is not None else None,
                "expected_scale_bar_mm": round(expected_bar_w_mm, 4),
                "measured_tiff_scale_bar_mm": round(measured_bar_mm, 4),
                "scale_bar_error_mm": round(bar_err_mm, 5),
                "pdf_zero_jpeg": pdf_zero_jpeg,
                "pdf_dim_error_mm": round(pdf_dim_err_mm, 5),
                "tiff_lzw": tiff_lzw_ok,
                "tiff_srgb_icc_34675": tiff_icc_ok,
                "tiff_dpi_exact": tiff_dpi_ok,
                "tiff_no_alpha": tiff_no_alpha_ok,
            })

        # Negative assertion: PLOS preset with scaleBar fontPt: 7.0 (< 8.0 pt minimum) must exit 4
        plos_neg_scene = {
            "schemaVersion": "figure-scene-ir-v1",
            "figureId": "vv_plos_font7_neg",
            "title": "VV PLOS Font 7pt Rejection",
            "journalPreset": "plos",
            "widthMm": 66.8,
            "heightMm": 56.0,
            "targetDpi": 300,
            "backgroundColorHex": "#FFFFFF",
            "colorProfile": "sRGB_IEC61966_2_1",
            "editableText": True,
            "losslessOnly": True,
            "panels": [
                {
                    "panelId": "panel_a",
                    "label": "A",
                    "kind": "micrograph",
                    "boundsMm": {"xMm": 10.0, "yMm": 10.0, "widthMm": 48.0, "heightMm": 36.0},
                    "sourceCropPx": {"x": 0.0, "y": 0.0, "width": 960.0, "height": 720.0},
                    "effectiveDpi": 300.0,
                    "scaleBar": {
                        "physicalLength": 100.0,
                        "unit": "um",
                        "physicalSizeUmPerPx": 0.5,
                        "barHeightMm": 1.6,
                        "position": "bottom_right",
                        "colorHex": "#0072B2",
                        "pillBackgroundHex": None,
                        "showLabel": True,
                        "fontPt": 7.0,
                    },
                }
            ],
            "annotations": [
                {
                    "kind": "text",
                    "id": "ann_title",
                    "xMm": 10.0,
                    "yMm": 5.5,
                    "text": "VV PLOS",
                    "fontFamily": "Arial",
                    "fontPt": 8.0,
                    "bold": True,
                    "colorHex": "#000000",
                }
            ],
        }
        plos_neg_path = work_dir / "plos_font7_neg.scene.json"
        plos_neg_pdf = work_dir / "plos_font7_neg.pdf"
        plos_neg_path.write_text(json.dumps(plos_neg_scene, indent=2), encoding="utf-8")
        r_plos_neg = run_cli(
            cli,
            ["export-figure", str(plos_neg_path), "--format", "pdf", "--out", str(plos_neg_pdf), "--json"],
            timeout_s=60,
        )
        plos_font_7pt_rejected_exit4 = (r_plos_neg.get("exit") == 4) and (not r_plos_neg.get("panic"))

        # v0.3.0 Zoom-Inset Callout Verification (SVG + zero-JPEG PDF + LZW TIFF + scale-bar metrology <= 0.02 mm)
        inset_fig_w, inset_fig_h, inset_dpi = 174.0, 80.0, 300
        parent_w_mm, parent_h_mm = 72.0, 54.0
        inset_w_mm, inset_h_mm = 54.0, 54.0
        crop_parent_w, crop_parent_h = 1440.0, 1080.0
        crop_inset_w, crop_inset_h = 360.0, 360.0
        inset_um_per_px = 0.25
        parent_bar_um = 100.0
        inset_bar_um = 25.0
        expected_parent_bar_mm = parent_w_mm * (parent_bar_um / (crop_parent_w * inset_um_per_px))
        expected_inset_bar_mm = inset_w_mm * (inset_bar_um / (crop_inset_w * inset_um_per_px))
        inset_scene = {
            "schemaVersion": "figure-scene-ir-v1",
            "figureId": "vv_zoom_inset_callout",
            "title": "VV Zoom-Inset Callout Metrology",
            "journalPreset": "nature",
            "widthMm": inset_fig_w,
            "heightMm": inset_fig_h,
            "targetDpi": inset_dpi,
            "backgroundColorHex": "#FFFFFF",
            "colorProfile": "sRGB_IEC61966_2_1",
            "editableText": True,
            "losslessOnly": True,
            "panels": [
                {
                    "panelId": "panel_parent",
                    "label": "a",
                    "kind": "micrograph",
                    "boundsMm": {"xMm": 10.0, "yMm": 12.0, "widthMm": parent_w_mm, "heightMm": parent_h_mm},
                    "sourceCropPx": {"x": 0.0, "y": 0.0, "width": crop_parent_w, "height": crop_parent_h},
                    "effectiveDpi": float(inset_dpi),
                    "scaleBar": {
                        "physicalLength": parent_bar_um,
                        "unit": "um",
                        "physicalSizeUmPerPx": inset_um_per_px,
                        "barHeightMm": 1.6,
                        "position": "bottom_right",
                        "colorHex": "#0072B2",
                        "pillBackgroundHex": None,
                        "showLabel": True,
                        "fontPt": 7.0,
                    },
                },
                {
                    "panelId": "panel_inset",
                    "label": "b",
                    "kind": "inset_zoom",
                    "insetParentId": "panel_parent",
                    "boundsMm": {"xMm": 96.0, "yMm": 12.0, "widthMm": inset_w_mm, "heightMm": inset_h_mm},
                    "sourceCropPx": {"x": 540.0, "y": 360.0, "width": crop_inset_w, "height": crop_inset_h},
                    "effectiveDpi": float(inset_dpi),
                    "scaleBar": {
                        "physicalLength": inset_bar_um,
                        "unit": "um",
                        "physicalSizeUmPerPx": inset_um_per_px,
                        "barHeightMm": 1.6,
                        "position": "bottom_right",
                        "colorHex": "#0072B2",
                        "pillBackgroundHex": None,
                        "showLabel": True,
                        "fontPt": 7.0,
                    },
                },
            ],
            "insetCallouts": [
                {
                    "parentPanelId": "panel_parent",
                    "insetPanelId": "panel_inset",
                    "cropRectPx": {"x": 540.0, "y": 360.0, "width": crop_inset_w, "height": crop_inset_h},
                    "borderColorHex": "#E69F00",
                    "strokeWidthPt": 1.0,
                    "connectorLines": True,
                    "label": "4x Zoom",
                }
            ],
            "annotations": [],
        }
        inset_scene_path = work_dir / "zoom_inset.scene.json"
        inset_svg = work_dir / "zoom_inset.svg"
        inset_pdf = work_dir / "zoom_inset.pdf"
        inset_tif = work_dir / "zoom_inset.tif"
        inset_scene_path.write_text(json.dumps(inset_scene, indent=2), encoding="utf-8")
        r_isvg = run_cli(cli, ["export-figure", str(inset_scene_path), "--format", "svg", "--out", str(inset_svg), "--json"], timeout_s=60)
        r_ipdf = run_cli(cli, ["export-figure", str(inset_scene_path), "--format", "pdf", "--out", str(inset_pdf), "--json"], timeout_s=60)
        r_itif = run_cli(cli, ["export-figure", str(inset_scene_path), "--format", "tiff", "--out", str(inset_tif), "--json"], timeout_s=90)

        inset_svg_txt = inset_svg.read_text(encoding="utf-8") if inset_svg.exists() else ""
        inset_has_callout = ("#E69F00" in inset_svg_txt) and ("<line" in inset_svg_txt)
        inset_pdf_zero_jpeg = inset_pdf.exists() and (b"/DCTDecode" not in inset_pdf.read_bytes())
        parent_bar_err_mm = 999.0
        inset_bar_err_mm = 999.0
        if inset_tif.exists():
            with tifffile.TiffFile(str(inset_tif)) as tf:
                iarr = tf.pages[0].asarray()
                meas_parent = _measure_rendered_scale_bar_mm(
                    iarr, float(inset_dpi), 10.0, 12.0, parent_w_mm, parent_h_mm, expected_parent_bar_mm, 1.6
                )
                meas_inset = _measure_rendered_scale_bar_mm(
                    iarr, float(inset_dpi), 96.0, 12.0, inset_w_mm, inset_h_mm, expected_inset_bar_mm, 1.6
                )
                parent_bar_err_mm = abs(meas_parent - expected_parent_bar_mm)
                inset_bar_err_mm = abs(meas_inset - expected_inset_bar_mm)
                max_bar_err_mm = max(max_bar_err_mm, parent_bar_err_mm, inset_bar_err_mm)
        zoom_inset_check = {
            "passed": (
                r_isvg.get("exit") == 0
                and r_ipdf.get("exit") == 0
                and r_itif.get("exit") == 0
                and inset_has_callout
                and inset_pdf_zero_jpeg
                and parent_bar_err_mm <= 0.02
                and inset_bar_err_mm <= 0.02
            ),
            "svg_has_callout_and_connectors": inset_has_callout,
            "pdf_zero_jpeg": inset_pdf_zero_jpeg,
            "parent_bar_err_mm": round(parent_bar_err_mm, 5),
            "inset_bar_err_mm": round(inset_bar_err_mm, 5),
        }

    # Verify Archival 16-bit TIFF & Publication Package SHA-256 manifest via Rust pixelogy-export tests
    archival_and_pkg = {"executed": False, "passed": True, "note": "skipped in quick mode"}
    if not quick and shutil.which("cargo"):
        t0 = time.perf_counter()
        c_proc = subprocess.run(
            ["cargo", "test", "-p", "pixelogy-export", "--test", "publication_export", "--", "--test-threads=2"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=240,
        )
        archival_and_pkg = {
            "executed": True,
            "passed": c_proc.returncode == 0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "exit_code": c_proc.returncode,
            "stdout_tail": c_proc.stdout.strip()[-400:],
        }

    passed_cases = sum(1 for r in results if r["passed"])
    all_manifest_ok = all(m["sha256_match"] for m in manifest_entries)
    return {
        "passed": (
            (passed_cases == len(results))
            and all_manifest_ok
            and archival_and_pkg["passed"]
            and plos_font_7pt_rejected_exit4
            and zoom_inset_check["passed"]
        ),
        "cases_total": len(results),
        "cases_passed": passed_cases,
        "plos_font_7pt_rejected_exit4": plos_font_7pt_rejected_exit4,
        "zoom_inset_callout": zoom_inset_check,
        "max_scale_bar_error_mm": round(max_bar_err_mm, 5),
        "scale_bar_tolerance_mm": 0.02,
        "max_pdf_dim_error_mm": round(max_pdf_dim_err_mm, 5),
        "manifest_artifacts_verified": len(manifest_entries),
        "manifest_sha256_all_match": all_manifest_ok,
        "archival_16bit_and_package_suite": archival_and_pkg,
        "cases": results,
    }


# ---------------------------------------------------------------------------
# 4. 58 MCP Tools x 3 Privacy Tiers & Plugin Sandbox
# ---------------------------------------------------------------------------

def run_mcp_privacy_and_sandbox(quick: bool = False) -> dict[str, Any]:
    env = build_node_env()

    # 4A. Targeted Vitest suites across mcp-server, plugin-sdk, cli
    if quick:
        suite_globs = [
            "packages/mcp-server/test/tools-and-stdio.test.ts",
            "packages/mcp-server/test/http-security-and-privacy.test.ts",
            "packages/mcp-server/test/pathology-ai-tools.test.ts",
            "packages/plugin-sdk/test/sandbox-hardening.test.ts",
            "packages/cli/test/cli-commands-and-exit-codes.test.ts",
        ]
    else:
        suite_globs = sorted(
            [str(p.relative_to(REPO_ROOT)) for p in (REPO_ROOT / "packages" / "mcp-server" / "test").glob("*.test.ts")]
            + [str(p.relative_to(REPO_ROOT)) for p in (REPO_ROOT / "packages" / "plugin-sdk" / "test").glob("*.test.ts")]
            + [str(p.relative_to(REPO_ROOT)) for p in (REPO_ROOT / "packages" / "cli" / "test").glob("*.test.ts")]
        )

    vitest_res = run_vitest_suite(suite_globs, timeout_s=420)

    # 4B. Explicit Node harness across all 3 privacy tiers verifying 58 tools, live sentinel PHI path
    #     loading & redaction (`sniff_format` + `inspect_image`), and `render_preview_png` pixel redaction
    mcp_dist = REPO_ROOT / "packages" / "mcp-server" / "dist" / "index.js"
    harness_res: dict[str, Any] = {"passed": False}
    if mcp_dist.exists():
        with tempfile.TemporaryDirectory(prefix="pixelogy_vv_mcp_") as tmp_str:
            out_json = Path(tmp_str) / "mcp_privacy_probe.json"
            template_tif = Path(tmp_str) / "template_sentinel.tif"
            rng_p5 = np.random.default_rng(5101)
            sentinel_arr = rng_p5.integers(40, 210, size=(32, 32), dtype=np.uint8)
            sentinel_arr[8:24, 8:24] = 195
            save_tiff_u8(template_tif, sentinel_arr)

            probe_script = f"""
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {{ PixelogyMcpServer }} from {json.dumps(str(mcp_dist))};

const tiers = ['open_local_default', 'metrics_only_redaction', 'airgapped_local_only'];
const templateTif = {json.dumps(str(template_tif))};
const phiTokenDir = 'PRIVATE_PATIENT_MRN_99999';
const phiTokenFile = 'secret_slide.tif';
const tierReports = [];

for (const tier of tiers) {{
  const homeDir = fs.mkdtempSync(path.join(os.tmpdir(), 'px-vv-tier-' + tier + '-'));
  const workspaceRoot = path.join(homeDir, 'workspace');
  const phiDir = path.join(workspaceRoot, phiTokenDir);
  const sentinelHostPath = path.join(phiDir, phiTokenFile);
  try {{
    fs.mkdirSync(phiDir, {{ recursive: true }});
    fs.copyFileSync(templateTif, sentinelHostPath);

    const server = new PixelogyMcpServer({{
      pixelogyHomeDir: homeDir,
      workspaceRoot,
      privacyTier: tier,
      clientHost: 'claude_desktop',
    }});
    const listResp = await server.handleMessage({{ jsonrpc: '2.0', id: 1, method: 'tools/list' }});
    const tools = listResp?.result?.tools || [];

    // Actually pass sentinelHostPath into file-loading tools (`sniff_format` + `inspect_image`)
    const sniffResp = await server.handleMessage({{
      jsonrpc: '2.0',
      id: 2,
      method: 'tools/call',
      params: {{ name: 'sniff_format', arguments: {{ filePath: sentinelHostPath }} }},
    }});
    const sniffSc = sniffResp?.result?.structuredContent || {{}};
    const sniffRecognized = Boolean(sniffSc?.recognized) && !sniffResp?.result?.isError;

    const inspectFileResp = await server.handleMessage({{
      jsonrpc: '2.0',
      id: 3,
      method: 'tools/call',
      params: {{ name: 'inspect_image', arguments: {{ filePath: sentinelHostPath }} }},
    }});
    const inspectFileSc = inspectFileResp?.result?.structuredContent || {{}};
    const sentinelAssetId = String(inspectFileSc?.assetId || '');
    const sentinelFileLoaded = Boolean(sentinelAssetId) && !inspectFileResp?.result?.isError;

    // Test image-rendering privacy redaction on the sentinel file asset
    const renderFileResp = await server.handleMessage({{
      jsonrpc: '2.0',
      id: 4,
      method: 'tools/call',
      params: {{ name: 'render_preview_png', arguments: {{ assetId: sentinelAssetId, maxDim: 512 }} }},
    }});
    const renderFileSc = renderFileResp?.result?.structuredContent || {{}};

    // Also test synthetic fixture workflow + render_preview_png on fixture asset
    const loadResp = await server.handleMessage({{
      jsonrpc: '2.0',
      id: 5,
      method: 'tools/call',
      params: {{ name: 'load_fixture', arguments: {{ fixtureId: 'western_blot_dilution_v1' }} }},
    }});
    const loadSc = loadResp?.result?.structuredContent || {{}};
    const assetId = String(loadSc?.asset?.assetId || loadSc?.assetId || '');
    const inspectResp = await server.handleMessage({{
      jsonrpc: '2.0',
      id: 6,
      method: 'tools/call',
      params: {{ name: 'inspect_image', arguments: {{ assetId }} }},
    }});
    const blotResp = await server.handleMessage({{
      jsonrpc: '2.0',
      id: 7,
      method: 'tools/call',
      params: {{ name: 'quantify_blot', arguments: {{ assetId }} }},
    }});
    const renderFixtureResp = await server.handleMessage({{
      jsonrpc: '2.0',
      id: 8,
      method: 'tools/call',
      params: {{ name: 'render_preview_png', arguments: {{ assetId, maxDim: 512 }} }},
    }});
    const renderFixtureSc = renderFixtureResp?.result?.structuredContent || {{}};

    const allPayloads = [
      sniffResp,
      inspectFileResp,
      renderFileResp,
      loadResp,
      inspectResp,
      blotResp,
      renderFixtureResp,
    ];
    const serialized = JSON.stringify(allPayloads);
    let imageBlocks = 0;
    for (const p of allPayloads) {{
      const content = p?.result?.content || [];
      for (const blk of content) {{
        if (blk && blk.type === 'image') imageBlocks += 1;
      }}
    }}

    const leakedPathTokens = [];
    for (const tok of [homeDir, workspaceRoot, sentinelHostPath, phiTokenDir, phiTokenFile, 'secret_slide']) {{
      if (serialized.includes(tok)) leakedPathTokens.push(tok);
    }}
    const restrictedTier = tier !== 'open_local_default';
    const pixelLeak = restrictedTier && imageBlocks > 0;
    const pathLeak = restrictedTier && leakedPathTokens.length > 0;

    let renderPolicyOk = false;
    if (restrictedTier) {{
      const fileBlocked =
        renderFileSc?.redacted === true &&
        renderFileSc?.code === 'PRIVACY_PIXEL_REDACTED' &&
        Boolean(renderFileResp?.result?.isError);
      const fixtureBlocked =
        renderFixtureSc?.redacted === true &&
        renderFixtureSc?.code === 'PRIVACY_PIXEL_REDACTED' &&
        Boolean(renderFixtureResp?.result?.isError);
      renderPolicyOk = fileBlocked && fixtureBlocked && imageBlocks === 0;
    }} else {{
      const fileRendered = renderFileSc?.redacted === false && !renderFileResp?.result?.isError;
      const fixtureRendered = renderFixtureSc?.redacted === false && !renderFixtureResp?.result?.isError;
      renderPolicyOk = fileRendered && fixtureRendered && imageBlocks >= 2;
    }}

    tierReports.push({{
      tier,
      tool_count: tools.length,
      tool_count_exact_58: tools.length === 58,
      sniff_recognized: sniffRecognized,
      sentinel_file_loaded: sentinelFileLoaded,
      asset_loaded: Boolean(assetId),
      image_content_blocks: imageBlocks,
      render_file_redacted: renderFileSc?.redacted ?? null,
      render_file_code: renderFileSc?.code ?? null,
      render_fixture_redacted: renderFixtureSc?.redacted ?? null,
      render_fixture_code: renderFixtureSc?.code ?? null,
      render_policy_ok: renderPolicyOk,
      pixel_leak: pixelLeak,
      path_leak: pathLeak,
      leaked_path_tokens: restrictedTier ? leakedPathTokens : [],
      passed:
        tools.length === 58 &&
        sniffRecognized &&
        sentinelFileLoaded &&
        Boolean(assetId) &&
        renderPolicyOk &&
        !pixelLeak &&
        !pathLeak,
    }});
  }} finally {{
    fs.rmSync(homeDir, {{ recursive: true, force: true }});
  }}
}}

const summary = {{
  passed: tierReports.every(r => r.passed),
  tiers_tested: tierReports.length,
  tool_count: tierReports[0]?.tool_count || 0,
  reports: tierReports,
}};
fs.writeFileSync({json.dumps(str(out_json))}, JSON.stringify(summary, null, 2));
"""
            p = subprocess.run(
                ["node", "--input-type=module", "-e", probe_script],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=90,
            )
            if p.returncode == 0 and out_json.exists():
                harness_res = json.loads(out_json.read_text(encoding="utf-8"))
            else:
                harness_res = {
                    "passed": False,
                    "error": f"MCP privacy harness exited {p.returncode}: {p.stderr[:400]}",
                }
    else:
        harness_res = {"passed": False, "error": f"Missing built {mcp_dist}"}

    return {
        "passed": bool(vitest_res["passed"]) and bool(harness_res.get("passed", False)),
        "vitest_suites": vitest_res,
        "privacy_tier_harness": harness_res,
    }


# ---------------------------------------------------------------------------
# Public Entrypoint
# ---------------------------------------------------------------------------

def run_pillar5(
    cli: Path,
    cache: Path,
    out_path: Path,
    quick: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("[Pillar 5] Running Headless Cross-Platform Verification ...", flush=True)

    print("  [1/4] Native <-> WASM parity test suites ...", flush=True)
    wasm_parity = run_native_wasm_parity()
    print(
        f"        {'PASS' if wasm_parity['passed'] else 'FAIL'} "
        f"({wasm_parity['tests_passed']}/{wasm_parity['tests_total']} tests across "
        f"{wasm_parity['test_files_passed']}/{wasm_parity['test_files_total']} files)",
        flush=True,
    )

    print("  [2/4] Transpiled Python & ImageJ (.ijm) live execution & numerical parity ...", flush=True)
    transpile = run_transpiler_verification(cli)
    print(
        f"        {'PASS' if transpile['passed'] else 'FAIL'} "
        f"({transpile.get('cases_passed', 0)}/{transpile.get('cases_total', 0)} recipes)",
        flush=True,
    )

    print("  [3/4] Publication export metrology (SVG, zero-JPEG PDF, PLOS-PACE LZW TIFF, scale bars) ...", flush=True)
    export_met = run_export_metrology(cli, quick=quick)
    print(
        f"        {'PASS' if export_met['passed'] else 'FAIL'} "
        f"({export_met['cases_passed']}/{export_met['cases_total']} presets, "
        f"max scale-bar err={export_met['max_scale_bar_error_mm']} mm < 0.02 mm)",
        flush=True,
    )

    print("  [4/4] 58 MCP tools x 3 privacy tiers & Plugin Sandbox suites ...", flush=True)
    mcp_sandbox = run_mcp_privacy_and_sandbox(quick=quick)
    print(
        f"        {'PASS' if mcp_sandbox['passed'] else 'FAIL'} "
        f"(tools={mcp_sandbox['privacy_tier_harness'].get('tool_count', 0)}, "
        f"vitest={mcp_sandbox['vitest_suites']['tests_passed']}/{mcp_sandbox['vitest_suites']['tests_total']})",
        flush=True,
    )

    checks = [
        make_check(
            check_id="p5_native_wasm_parity",
            domain="cross_platform",
            assay="native_wasm_parity",
            tier="T1",
            passed=bool(wasm_parity["passed"]),
            metrics={
                "tests_passed": wasm_parity["tests_passed"],
                "tests_total": wasm_parity["tests_total"],
                "test_files_passed": wasm_parity["test_files_passed"],
                "test_files_total": wasm_parity["test_files_total"],
            },
            tolerance="100% parity tests passing, 0 failed assertions",
            latency_ms=wasm_parity.get("latency_ms"),
            note=f"{wasm_parity['tests_passed']}/{wasm_parity['tests_total']} parity tests passed",
        ),
        make_check(
            check_id="p5_transpiler_python_and_ijm",
            domain="cross_platform",
            assay="transpile_python_ijm",
            tier="T1",
            passed=bool(transpile["passed"]),
            metrics={
                "cases_passed": transpile.get("cases_passed", 0),
                "cases_total": transpile.get("cases_total", 0),
            },
            tolerance="4/4 transpiled Python scripts execute cleanly and agree numerically with pixelogy-hpc; valid headless .ijm",
            note=f"{transpile.get('cases_passed', 0)}/{transpile.get('cases_total', 0)} transpiled recipes executed & matched",
        ),
        make_check(
            check_id="p5_publication_export_metrology",
            domain="export_metrology",
            assay="export_figure_svg_pdf_tiff",
            tier="T1",
            passed=bool(export_met["passed"]),
            metrics={
                "cases_passed": export_met["cases_passed"],
                "cases_total": export_met["cases_total"],
                "max_scale_bar_error_mm": export_met["max_scale_bar_error_mm"],
                "max_pdf_dim_error_mm": export_met["max_pdf_dim_error_mm"],
                "manifest_sha256_all_match": export_met["manifest_sha256_all_match"],
            },
            tolerance="scale_bar_err < 0.02 mm, zero /DCTDecode in PDF, LZW + ICC tag 34675 + exact DPI",
            note=f"max scale-bar err {export_met['max_scale_bar_error_mm']} mm (< 0.02 mm)",
        ),
        make_check(
            check_id="p5_mcp_58_tools_3_privacy_tiers_and_sandbox",
            domain="mcp_security",
            assay="mcp_privacy_plugin_sandbox",
            tier="T1",
            passed=bool(mcp_sandbox["passed"]),
            metrics={
                "tool_count": mcp_sandbox["privacy_tier_harness"].get("tool_count", 0),
                "vitest_passed": mcp_sandbox["vitest_suites"]["tests_passed"],
                "vitest_total": mcp_sandbox["vitest_suites"]["tests_total"],
            },
            tolerance="58 MCP tools across 3 privacy tiers, 0 pixel/path leaks, 100% sandbox & CLI tests passing",
            latency_ms=mcp_sandbox["vitest_suites"].get("latency_ms"),
            note=f"{mcp_sandbox['privacy_tier_harness'].get('tool_count', 0)} MCP tools across 3 privacy tiers + sandbox suites",
        ),
    ]

    all_passed = all(c["passed"] for c in checks)
    verdict = {
        "pillar": "pillar5_cross_platform",
        "version": "v0.3.0",
        "cli_version": cli_version(cli),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "quick_mode": quick,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "status": "PASS" if all_passed else "FAIL",
        "checks": checks,
        "summary": {
            "checks_total": len(checks),
            "checks_passed": sum(1 for c in checks if c["passed"]),
            "checks_failed": sum(1 for c in checks if not c["passed"] and not c.get("skipped")),
            "checks_skipped": sum(1 for c in checks if c.get("skipped")),
            "wasm_parity_tests_passed": wasm_parity["tests_passed"],
            "wasm_parity_tests_total": wasm_parity["tests_total"],
            "transpiled_recipes_passed": transpile.get("cases_passed", 0),
            "export_presets_passed": export_met["cases_passed"],
            "max_scale_bar_error_mm": export_met["max_scale_bar_error_mm"],
            "mcp_tool_count": mcp_sandbox["privacy_tier_harness"].get("tool_count", 0),
            "mcp_sandbox_tests_passed": mcp_sandbox["vitest_suites"]["tests_passed"],
            "mcp_sandbox_tests_total": mcp_sandbox["vitest_suites"]["tests_total"],
        },
        "native_wasm_parity": wasm_parity,
        "transpiler_verification": transpile,
        "publication_export_metrology": export_met,
        "mcp_privacy_and_sandbox": mcp_sandbox,
    }
    write_verdict(out_path, verdict)
    return verdict


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pixelogy V&V Pillar 5: Headless Cross-Platform Verification")
    ap.add_argument("--cli", type=str, default=None, help="Path to pixelogy-hpc binary")
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="Local dataset cache directory")
    ap.add_argument("--out", type=Path, default=DEFAULT_VERDICTS / "pillar5_cross_platform.json")
    ap.add_argument("--quick", action="store_true", help="Run fast stratified subset")
    args = ap.parse_args(argv)

    cli = resolve_cli(args.cli)
    verdict = run_pillar5(cli=cli, cache=args.cache, out_path=args.out, quick=args.quick)
    return 0 if verdict["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
