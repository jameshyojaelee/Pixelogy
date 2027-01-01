#!/usr/bin/env python3
"""
Pillar 6: Scale, Throughput, Multi-Core Scaling, Memory-Ceiling & WSI Streaming Profiler.

Profiles `pixelogy-hpc` 0.3.0 across:
  1. Rayon Multi-Core Scaling: `pixelogy-hpc batch` on a 100-image cohort (24 in --quick)
     of real BBBC039 + BBBC038 images (supplemented deterministically if cache is partial)
     at `--threads 1, 2, 4, 8, 16` -> wall time, files/sec, speedup vs 1T, efficiency %,
     and 0-bit deterministic `manifest_sha256` invariance across thread counts.
  2. Peak RSS & Memory Ceiling Enforcement: `/usr/bin/time -v` (with `resource.getrusage`
     fallback) on 4K x 4K 16-bit TIFF, 3D Z-stack (`confocal-series.tif`), and large
     Aperio WSI (`JP2K-33003-1.svs`), plus `--max-memory-mb` cap and tight-limit guard.
  3. Per-Domain Latency Distribution: aggregate `p50`, `p95`, `p99`, `max` across all core
     workflows (`sniff`, `audit`, `quantify` modes, `v2` engines, `scan-manuscript`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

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


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _record(
    check_id: str,
    section: str,
    passed: bool,
    metrics: dict[str, Any],
    *,
    tolerance: str = "performance_profile",
    latency_ms: float | None = None,
    dataset: str | None = None,
    note: str = "",
    skipped: bool = False,
    status: str | None = None,
) -> dict[str, Any]:
    item = make_check(
        check_id=check_id,
        domain="pillar6_performance",
        assay=section,
        tier="T1",
        passed=bool(passed) and not bool(skipped),
        metrics=metrics,
        tolerance=tolerance,
        latency_ms=latency_ms,
        dataset=dataset,
        note=note or section,
        skipped=bool(skipped),
        status=status,
    )
    item["id"] = check_id
    item["section"] = section
    return item


def _find_cached_files(cache: Path, exts: tuple[str, ...], hints: list[str] | None = None, limit: int = 100) -> list[Path]:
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
                    low = str(p.relative_to(cache)).lower()
                except ValueError:
                    low = str(p).lower()
                if not any(h.lower() in low for h in hints):
                    continue
            if p.is_file() and p.stat().st_size > 0:
                out.append(p)
                if len(out) >= limit:
                    return out
    return out


def _run_with_peak_rss(cli: Path, args: list[str], timeout_s: int = 240) -> dict[str, Any]:
    """Run pixelogy-hpc wrapped with `/usr/bin/time -v` to measure exact subprocess Peak RSS (MB)."""
    time_bin = Path("/usr/bin/time")
    t0 = time.perf_counter()
    if time_bin.is_file() and os.access(time_bin, os.X_OK):
        cmd = [str(time_bin), "-v", str(cli)] + args
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return {
                "exit": -1,
                "ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "peak_rss_mb": None,
                "json": None,
                "panic": False,
                "nan_or_inf": False,
                "stderr": f"TIMEOUT after {timeout_s}s",
            }
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        rss_mb = None
        m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", proc.stderr)
        if m:
            rss_mb = round(int(m.group(1)) / 1024.0, 2)
        parsed = None
        if proc.stdout.strip():
            try:
                parsed = json.loads(proc.stdout)
            except Exception:
                parsed = None
        stderr_clean = proc.stderr.strip()
        panic = (proc.returncode < 0) or ("panicked at" in stderr_clean.lower()) or ("rust_backtrace" in stderr_clean.lower())
        return {
            "exit": proc.returncode,
            "ms": ms,
            "peak_rss_mb": rss_mb,
            "json": parsed,
            "panic": panic,
            "nan_or_inf": has_nan_or_inf(parsed) if parsed is not None else False,
            "stderr": stderr_clean[:400],
        }
    else:
        res = run_cli(cli, args, timeout_s=timeout_s)
        # Fallback: cumulative children maxrss in KB on Linux
        ru = resource.getrusage(resource.RUSAGE_CHILDREN)
        res["peak_rss_mb"] = round(ru.ru_maxrss / 1024.0, 2)
        return res


# ---------------------------------------------------------------------------
# Section 1: Rayon Multi-Core Scaling (`pixelogy-hpc batch`)
# ---------------------------------------------------------------------------

def _is_fluorescence_image(path: Path) -> bool:
    """Return True if an image is dark-background fluorescence (not brightfield H&E RGB)."""
    try:
        from PIL import Image

        with Image.open(path) as im:
            arr = np.asarray(im)
    except Exception:
        return True
    if arr.ndim < 3 or arr.shape[2] < 3:
        return True
    rgb = arr[..., :3].astype(np.float64)
    ceiling = 65535.0 if arr.dtype == np.uint16 else 255.0
    gray = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    min_rgb = np.min(rgb, axis=-1)
    p01, p50, p85 = np.percentile(gray, [1.0, 50.0, 85.0])
    min_rgb_p85 = float(np.percentile(min_rgb, 85.0))
    has_bright_neutral_bg = (
        p50 >= 0.48 * ceiling and p85 >= 0.65 * ceiling and min_rgb_p85 >= 0.50 * ceiling
    )
    has_dark_structures = p01 <= 0.80 * ceiling and (p85 - p01) >= 0.10 * ceiling
    return not (has_bright_neutral_bg and has_dark_structures)


def _run_multicore_scaling(cli: Path, cache: Path, work_dir: Path, quick: bool = False) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    target_n = 24 if quick else 100
    b39 = _find_cached_files(cache, (".tif", ".tiff"), hints=["bbbc039/images", "bbbc039"], limit=target_n // 2)
    b38_candidates = [
        p for p in _find_cached_files(cache, (".png",), hints=["bbbc038"], limit=target_n * 4)
        if "mask" not in str(p).lower()
    ]
    b38: list[Path] = []
    need_b38 = target_n - len(b39)
    for p in b38_candidates:
        if len(b38) >= need_b38:
            break
        if _is_fluorescence_image(p):
            b38.append(p)

    cohort_files: list[Path] = list(b39) + list(b38)
    real_count = len(cohort_files)
    if len(cohort_files) < target_n:
        synth_dir = work_dir / "scaling_synth"
        synth_dir.mkdir(exist_ok=True)
        need = target_n - len(cohort_files)
        h, w = 256, 256
        yy, xx = np.mgrid[0:h, 0:w]
        for idx in range(need):
            rng = np.random.default_rng(6100 + idx)
            arr = rng.integers(150, 450, size=(h, w), dtype=np.uint16)
            for _ in range(18):
                cy = int(rng.integers(18, h - 18))
                cx = int(rng.integers(18, w - 18))
                rad = int(rng.integers(6, 13))
                arr[((yy - cy) ** 2 + (xx - cx) ** 2) <= rad**2] = int(rng.integers(12000, 38000))
            sp = synth_dir / f"cohort_u16_{idx:03d}.tif"
            save_tiff_u16(sp, arr, um_per_px=0.325)
            cohort_files.append(sp)

    manifest_items = [
        {
            "id": f"item_{idx:03d}",
            "input": str(fp),
            "mode": "segment",
            "run_audit": False,
        }
        for idx, fp in enumerate(cohort_files)
    ]
    manifest_path = work_dir / "scaling_manifest.json"
    manifest_path.write_text(
        json.dumps({"cohort_id": f"vv_p6_scaling_{target_n}", "items": manifest_items}, indent=2),
        encoding="utf-8",
    )

    avail_cpus = os.cpu_count() or 4
    thread_levels = [t for t in (1, 2, 4, 8, 16) if t <= avail_cpus]
    if not thread_levels:
        thread_levels = [1]

    scaling_rows: list[dict[str, Any]] = []
    manifest_hashes: set[str] = set()
    t1_wall_s: float | None = None

    for threads in thread_levels:
        out_dir = work_dir / f"batch_out_t{threads}"
        t0 = time.perf_counter()
        res = run_cli(
            cli,
            [
                "--threads",
                str(threads),
                "batch",
                "--manifest",
                str(manifest_path),
                "--out",
                str(out_dir),
                "--json",
            ],
            timeout_s=300,
        )
        wall_s = max(time.perf_counter() - t0, 1e-6)
        bj = res["json"] or {}
        succeeded = int(bj.get("succeeded", 0))
        m_sha = bj.get("manifest_sha256")
        if isinstance(m_sha, str) and m_sha:
            manifest_hashes.add(m_sha)
        if t1_wall_s is None:
            t1_wall_s = wall_s
        speedup = round(t1_wall_s / wall_s, 3)
        efficiency_pct = round((speedup / threads) * 100.0, 2)
        fps = round(len(cohort_files) / wall_s, 2)
        scaling_rows.append(
            {
                "threads": threads,
                "cohort_size": len(cohort_files),
                "succeeded": succeeded,
                "exit_code": res["exit"],
                "wall_s": round(wall_s, 3),
                "files_per_sec": fps,
                "speedup_vs_1t": speedup,
                "efficiency_pct": efficiency_pct,
                "manifest_sha256": m_sha,
                "panic": res["panic"],
            }
        )

    all_ok = all(r["exit_code"] == 0 and r["succeeded"] == len(cohort_files) and not r["panic"] for r in scaling_rows)
    deterministic_sha = len(manifest_hashes) == 1
    max_speedup = max((r["speedup_vs_1t"] for r in scaling_rows), default=1.0)
    scaling_ok = all_ok and deterministic_sha and (max_speedup >= 1.5 if len(thread_levels) >= 3 else True)

    checks = [
        _record(
            "perf_rayon_multicore_scaling",
            "multicore_scaling",
            scaling_ok,
            {
                "cohort_size": len(cohort_files),
                "real_public_files": real_count,
                "synthetic_supplement_files": len(cohort_files) - real_count,
                "thread_levels": thread_levels,
                "max_speedup": max_speedup,
                "max_files_per_sec": max((r["files_per_sec"] for r in scaling_rows), default=0.0),
                "deterministic_manifest_sha256": deterministic_sha,
                "unique_manifest_hashes": len(manifest_hashes),
            },
            tolerance="all succeeded, 0-bit identical manifest_sha256 across thread counts, speedup >= 1.5x",
        )
    ]
    return {
        "cohort_size": len(cohort_files),
        "real_public_files": real_count,
        "deterministic_manifest_sha256": deterministic_sha,
        "rows": scaling_rows,
    }, checks


# ---------------------------------------------------------------------------
# Section 2: Peak RSS & Memory Ceiling Enforcement
# ---------------------------------------------------------------------------

def _run_memory_and_wsi_profiler(cli: Path, cache: Path, work_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    profiles: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []

    # 2A. Large 4K x 4K (4096x4096) 16-bit TIFF (~32 MB raw)
    rng = np.random.default_rng(6201)
    big4k = rng.integers(200, 1200, size=(4096, 4096), dtype=np.uint16)
    big4k[1000:1400, 1000:1400] = 35000
    big4k[2600:2900, 2200:2600] = 42000
    p4k = work_dir / "perf_4k_u16.tif"
    save_tiff_u16(p4k, big4k, um_per_px=0.325)
    del big4k  # free Python array before launching subprocess

    r4k_uncap = _run_with_peak_rss(cli, ["quantify", str(p4k), "--mode", "segment", "--json"], timeout_s=120)
    r4k_cap = _run_with_peak_rss(cli, ["--max-memory-mb", "512", "quantify", str(p4k), "--mode", "segment", "--json"], timeout_s=120)
    cap_rss = r4k_cap["peak_rss_mb"]
    cap_exit = r4k_cap["exit"]
    cap_stderr_low = (r4k_cap.get("stderr") or "").lower()
    cap_succeeded_within_budget = (
        cap_exit == 0
        and cap_rss is not None
        and cap_rss <= 512.0
        and not r4k_cap["nan_or_inf"]
    )
    cap_refused_cleanly = (
        cap_exit == 3
        and (cap_rss is None or cap_rss <= 512.0)
        and any(tok in cap_stderr_low for tok in ("memory", "budget", "limit", "exceed"))
    )
    profiles.append(
        {
            "workload": "4096x4096_u16_tiff",
            "file": p4k.name,
            "file_mb": round(p4k.stat().st_size / (1024 * 1024), 2),
            "unconstrained_ms": r4k_uncap["ms"],
            "unconstrained_peak_rss_mb": r4k_uncap["peak_rss_mb"],
            "capped_512mb_ms": r4k_cap["ms"],
            "capped_512mb_peak_rss_mb": cap_rss,
            "cap_budget_mb": 512.0,
            "cap_succeeded_within_budget": cap_succeeded_within_budget,
            "cap_refused_cleanly": cap_refused_cleanly,
            "rss_exceeded_cap": (cap_rss is not None and cap_rss > 512.0),
            "exit_code": cap_exit,
        }
    )
    ok_4k = (
        r4k_uncap["exit"] == 0
        and not r4k_uncap["panic"]
        and not r4k_uncap["nan_or_inf"]
        and not r4k_cap["panic"]
        and (cap_succeeded_within_budget or cap_refused_cleanly)
    )
    checks.append(
        _record(
            "perf_peak_rss_4k_u16_tiff",
            "memory_ceiling",
            ok_4k,
            profiles[-1],
            tolerance="--max-memory-mb 512 must hold capped_512mb_peak_rss_mb <= 512.0 MB (exit 0) or cleanly refuse budget (exit 3, <= 512.0 MB)",
            latency_ms=r4k_cap["ms"],
        )
    )

    # 2B. Tight `--max-memory-mb 16` enforcement via `batch` MemoryBudgetGate on the 4K TIFF
    # (4096*4096*2*4 = 128 MiB working set > 16 MiB cap -> must reject cleanly with failed_io=1, 0 panics)
    tight_manifest = work_dir / "tight_mem_manifest.json"
    tight_manifest.write_text(
        json.dumps(
            {
                "cohort_id": "tight_mem_guard",
                "items": [{"id": "big4k", "input": str(p4k), "mode": "segment", "run_audit": False}],
            }
        ),
        encoding="utf-8",
    )
    r_tight = _run_with_peak_rss(
        cli,
        [
            "--max-memory-mb",
            "16",
            "batch",
            "--manifest",
            str(tight_manifest),
            "--out",
            str(work_dir / "tight_mem_out"),
            "--json",
        ],
        timeout_s=60,
    )
    tj = r_tight["json"] or {}
    item_err = ""
    if isinstance(tj.get("results"), list) and tj["results"]:
        item_err = str(tj["results"][0].get("error") or "")
    ok_tight = (
        not r_tight["panic"]
        and r_tight["exit"] != 0
        and (int(tj.get("failed_io", 0)) == 1 or "exceeds" in (item_err + r_tight["stderr"]).lower())
    )
    checks.append(
        _record(
            "perf_memory_ceiling_enforcement_16mb",
            "memory_ceiling",
            ok_tight,
            {
                "max_memory_mb": 16,
                "exit_code": r_tight["exit"],
                "failed_io": tj.get("failed_io"),
                "peak_rss_mb": r_tight["peak_rss_mb"],
                "error_message": (item_err or r_tight["stderr"])[:180],
                "panic": r_tight["panic"],
            },
            tolerance="Clean MemoryBudgetGate rejection without OOM or panic",
            latency_ms=r_tight["ms"],
        )
    )

    # 2C. 3D Z-stack (`confocal-series.tif` if cached, else 256x256x25 generated 16-bit Z-stack)
    z_cands = _find_cached_files(cache, (".tif", ".tiff"), hints=["confocal-series"], limit=1)
    z_origin = "real_public_unmodified"
    if z_cands:
        z_path = z_cands[0]
    else:
        z_origin = "generated_3d_zstack"
        z_path = work_dir / "perf_zstack_256x256x25.tif"
        vol = np.full((25, 256, 256), 200, dtype=np.uint16)
        vol[8:17, 90:166, 90:166] = 24000
        save_tiff_u16(z_path, vol, um_per_px=0.25, dz_um=0.5, axes="ZYX")

    r_z = _run_with_peak_rss(
        cli,
        ["--max-memory-mb", "1024", "v2", "--json", "objects3d", str(z_path)],
        timeout_s=180,
    )
    profiles.append(
        {
            "workload": "3d_zstack_objects3d",
            "file": z_path.name,
            "data_origin": z_origin,
            "file_mb": round(z_path.stat().st_size / (1024 * 1024), 2),
            "ms": r_z["ms"],
            "peak_rss_mb": r_z["peak_rss_mb"],
            "exit_code": r_z["exit"],
        }
    )
    checks.append(
        _record(
            "perf_peak_rss_3d_zstack",
            "memory_ceiling",
            r_z["exit"] == 0 and not r_z["panic"] and not r_z["nan_or_inf"],
            profiles[-1],
            latency_ms=r_z["ms"],
            dataset=z_path.name,
        )
    )

    # 2D. Large Aperio WSI streaming (`JP2K-33003-1.svs` preferred, else any cached `.svs`)
    wsi_cands = _find_cached_files(cache, (".svs",), hints=["jp2k-33003-1"], limit=1) or _find_cached_files(cache, (".svs",), limit=1)
    if wsi_cands:
        wsi_p = wsi_cands[0]
        r_wsi = _run_with_peak_rss(
            cli,
            ["--max-memory-mb", "1024", "quantify", str(wsi_p), "--mode", "histology", "--stain", "he", "--json"],
            timeout_s=180,
        )
        profiles.append(
            {
                "workload": "aperio_wsi_streaming",
                "file": wsi_p.name,
                "data_origin": "real_public_unmodified",
                "file_mb": round(wsi_p.stat().st_size / (1024 * 1024), 2),
                "ms": r_wsi["ms"],
                "peak_rss_mb": r_wsi["peak_rss_mb"],
                "exit_code": r_wsi["exit"],
            }
        )
        wsi_rss = r_wsi["peak_rss_mb"]
        wsi_within_cap = (
            r_wsi["exit"] == 0
            and not r_wsi["nan_or_inf"]
            and wsi_rss is not None
            and wsi_rss <= 1024.0
        )
        wsi_refused_cleanly = (
            r_wsi["exit"] == 3
            and (wsi_rss is None or wsi_rss <= 1024.0)
            and any(tok in (r_wsi.get("stderr") or "").lower() for tok in ("memory", "budget", "limit", "exceed"))
        )
        ok_wsi = (not r_wsi["panic"]) and (wsi_within_cap or wsi_refused_cleanly)
        profiles[-1]["cap_budget_mb"] = 1024.0
        profiles[-1]["rss_exceeded_cap"] = (wsi_rss is not None and wsi_rss > 1024.0)
        checks.append(
            _record(
                "perf_wsi_streaming_peak_rss",
                "memory_ceiling",
                ok_wsi,
                profiles[-1],
                tolerance="--max-memory-mb 1024 must hold peak_rss_mb <= 1024.0 MB (exit 0) or cleanly refuse budget (exit 3)",
                latency_ms=r_wsi["ms"],
                dataset=wsi_p.name,
            )
        )
    else:
        checks.append(
            _record(
                "perf_wsi_streaming_peak_rss",
                "memory_ceiling",
                False,
                {"skipped": True, "reason": "no cached .svs WSI in cache"},
                note="Skipped: no cached .svs WSI found in cache",
                skipped=True,
                status="SKIPPED_NOT_CACHED",
            )
        )

    return profiles, checks


# ---------------------------------------------------------------------------
# Section 3: Per-Domain Latency Distribution (`p50`, `p95`, `p99`, `max`)
# ---------------------------------------------------------------------------

def _run_domain_latency_profiler(cli: Path, work_dir: Path, quick: bool = False) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Profile latency across sniff, audit, quantify modes, v2 engines, and scan-manuscript."""
    lat_dir = work_dir / "latency_fixtures"
    lat_dir.mkdir(exist_ok=True)

    # Create compact deterministic test inputs for domains that take files/JSON
    rng = np.random.default_rng(6301)
    gray_tif = save_tiff_u16(lat_dir / "gray128.tif", rng.integers(100, 12000, size=(128, 128), dtype=np.uint16), um_per_px=0.25)
    rgb_arr = np.full((128, 128, 3), 230, dtype=np.uint8)
    rgb_arr[30:90, 30:90] = [130, 80, 60]
    rgb_tif = save_tiff_u8(lat_dir / "rgb128.tif", rgb_arr, um_per_px=0.5)
    vol_tif = save_tiff_u16(lat_dir / "vol3d.tif", rng.integers(50, 8000, size=(8, 64, 64), dtype=np.uint16), um_per_px=0.25, dz_um=0.5, axes="ZYX")
    # Pair of panels for scan-manuscript
    ms_pair = lat_dir / "ms_pair"
    ms_pair.mkdir()
    save_tiff_u8(ms_pair / "a.tif", rng.integers(20, 220, size=(128, 128), dtype=np.uint8))
    save_tiff_u8(ms_pair / "b.tif", rng.integers(20, 220, size=(128, 128), dtype=np.uint8))
    # FRAP trace JSON
    frap_p = lat_dir / "frap.json"
    t = np.arange(0, 30, dtype=np.float64)
    y = np.where(t < 3, 1000.0, 200.0 + 700.0 * (1.0 - np.exp(-0.15 * np.maximum(t - 3.0, 0.0))))
    frap_p.write_text(json.dumps({"time_s": t.tolist(), "bleach": y.tolist()}))
    # SMLM locs JSON
    smlm_p = lat_dir / "smlm.json"
    locs = [{"x_nm": float(100 + rng.normal(0, 10)), "y_nm": float(100 + rng.normal(0, 10))} for _ in range(40)]
    smlm_p.write_text(json.dumps(locs))
    # Brush samples JSON
    samp_p = lat_dir / "samples.json"
    samps = [{"x": i, "y": 10, "class_id": 1} for i in range(10, 40)] + [{"x": i, "y": 60, "class_id": 2} for i in range(10, 40)]
    samp_p.write_text(json.dumps(samps))

    workloads: list[tuple[str, str, list[str]]] = [
        ("sniff", "sniff_tiff", ["sniff", str(gray_tif), "--json"]),
        ("audit", "audit_fixture_blot", ["audit", "western_blot_dilution_v1", "--allow-flagged", "--json"]),
        ("quantify", "quantify_blot", ["quantify", "western_blot_dilution_v1", "--mode", "blot", "--json"]),
        ("quantify", "quantify_coloc", ["quantify", "confocal_4ch_3d_v1", "--mode", "coloc", "--json"]),
        ("quantify", "quantify_segment", ["quantify", str(gray_tif), "--mode", "segment", "--json"]),
        ("quantify", "quantify_spatial", ["quantify", "multiplex_12plex_roi_v1", "--mode", "spatial", "--json"]),
        ("quantify", "quantify_histology", ["quantify", str(rgb_tif), "--mode", "histology", "--stain", "hdab", "--json"]),
        ("quantify", "quantify_colony", ["quantify", "assays_colony_wound_v1", "--mode", "colony", "--json"]),
        ("quantify", "quantify_spheroid", ["quantify", str(gray_tif), "--mode", "spheroid", "--json"]),
        ("quantify", "quantify_wound", ["quantify", "assays_colony_wound_v1", "--mode", "wound", "--json"]),
        ("v2_engines", "v2_deconv_2d", ["v2", "--json", "deconv", str(gray_tif), "--iterations", "5"]),
        ("v2_engines", "v2_objects3d", ["v2", "--json", "objects3d", str(vol_tif)]),
        ("v2_engines", "v2_vesselness", ["v2", "--json", "vesselness", str(gray_tif)]),
        ("v2_engines", "v2_classify_pixels", ["v2", "--json", "classify-pixels", str(gray_tif), "--samples", str(samp_p), "--params", json.dumps({"n_trees": 16})]),
        ("v2_engines", "v2_fish", ["v2", "--json", "fish", str(gray_tif)]),
        ("v2_engines", "v2_comet", ["v2", "--json", "comet", str(gray_tif)]),
        ("v2_engines", "v2_frap", ["v2", "--json", "frap", "--traces", str(frap_p)]),
        ("v2_engines", "v2_pathology_ihc", ["v2", "--json", "pathology", "--assay", "ihc", "--input", str(rgb_tif), "--params", json.dumps({"mode": "ki67"})]),
        ("v2_engines", "v2_em_fft", ["v2", "--json", "em", "--assay", "fft-dspacing", str(gray_tif), "--params", json.dumps({"nm_per_px": 0.1})]),
        ("v2_engines", "v2_preclinical_microct", ["v2", "--json", "preclinical", "--assay", "micro-ct", str(vol_tif)]),
        ("v2_engines", "v2_biophysics_dbscan", ["v2", "--json", "biophysics", "--assay", "smlm-dbscan", "--data", str(smlm_p)]),
        (
            "v2_engines",
            "v2_tumor_margin_bands",
            [
                "v2", "--json", "tumor-margin-bands", str(gray_tif),
                "--polygon", json.dumps([[30, 30], [90, 30], [90, 90], [30, 90]]),
                "--edges", json.dumps([-10, 0, 10]),
                "--cells", json.dumps([{"x_px": 50, "y_px": 50, "phenotype": "CD8+"}]),
            ],
        ),
        ("v2_engines", "v2_smart_wand", ["v2", "--json", "smart-wand", str(gray_tif), "--seeds", "[[64,64]]"]),
        ("scan_manuscript", "scan_manuscript_pair", ["scan-manuscript", "--json", str(ms_pair)]),
    ]

    repeats = 1 if quick else 3
    per_domain_ms: dict[str, list[float]] = {}
    all_runs: list[dict[str, Any]] = []
    failures = 0

    for domain, name, args in workloads:
        run_ms: list[float] = []
        last_exit = 0
        any_panic = False
        any_nan = False
        for _ in range(repeats):
            res = run_cli(cli, args, timeout_s=120)
            run_ms.append(res["ms"])
            last_exit = res["exit"]
            any_panic = any_panic or res["panic"]
            any_nan = any_nan or res["nan_or_inf"]
        per_domain_ms.setdefault(domain, []).extend(run_ms)
        ok_w = last_exit == 0 and not any_panic and not any_nan
        if not ok_w:
            failures += 1
        all_runs.append(
            {
                "domain": domain,
                "workflow": name,
                "repeats": repeats,
                "p50_ms": percentile(run_ms, 50),
                "max_ms": round(max(run_ms), 2),
                "exit_code": last_exit,
                "passed": ok_w,
            }
        )

    all_latencies = [v for vals in per_domain_ms.values() for v in vals]
    domain_stats: dict[str, Any] = {}
    for dom, vals in sorted(per_domain_ms.items()):
        domain_stats[dom] = {
            "n_samples": len(vals),
            "p50_ms": percentile(vals, 50),
            "p95_ms": percentile(vals, 95),
            "p99_ms": percentile(vals, 99),
            "max_ms": round(max(vals), 2) if vals else None,
            "mean_ms": round(statistics.mean(vals), 2) if vals else None,
        }
    overall_stats = {
        "n_samples": len(all_latencies),
        "p50_ms": percentile(all_latencies, 50),
        "p95_ms": percentile(all_latencies, 95),
        "p99_ms": percentile(all_latencies, 99),
        "max_ms": round(max(all_latencies), 2) if all_latencies else None,
        "mean_ms": round(statistics.mean(all_latencies), 2) if all_latencies else None,
        "failed_workflows": failures,
    }

    checks = [
        _record(
            "perf_per_domain_latency_distribution",
            "latency_distribution",
            failures == 0,
            overall_stats,
            tolerance="0 failed workflows across all core CLI domains",
        )
    ]
    return {
        "overall": overall_stats,
        "by_domain": domain_stats,
        "workflows": all_runs,
    }, checks


# ---------------------------------------------------------------------------
# Section 4: v0.3.0 1T 3D RL Deconv Benchmark & --max-memory-mb Hard-Cap Check
# ---------------------------------------------------------------------------

def _run_v03_deconv_1t_and_memcap(cli: Path, work_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """1T 25x400x400 3D RL Deconv vs skimage (>1.10x speedup, CPU <= 135%) + --max-memory-mb cap."""
    checks: list[dict[str, Any]] = []
    v03_dir = work_dir / "v03_perf"
    v03_dir.mkdir(exist_ok=True)

    # 1. 1T 25x400x400 3D RL Deconvolution benchmark (--threads 1, NO taskset required)
    vol3d = np.full((25, 400, 400), 10.0, dtype=np.float32)
    vol3d[12, 200, 200] = 500.0
    vol3d[8, 120, 280] = 420.0
    in_3d = v03_dir / "deconv_25x400x400.tif"
    out_3d = v03_dir / "deconv_25x400x400_out.tif"
    tifffile.imwrite(str(in_3d), vol3d)
    sig_xy, sig_z, n_iter = 1.5, 1.2, 10

    ru_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    t_pix0 = time.perf_counter()
    r_pix = run_cli(
        cli,
        [
            "--threads", "1",
            "v2", "--json", "deconv", str(in_3d),
            "--psf-sigma", str(sig_xy),
            "--psf-sigma-z", str(sig_z),
            "--iterations", str(n_iter),
            "--tv-lambda", "0.0",
            "--out", str(out_3d),
        ],
        timeout_s=180,
    )
    pix_wall_s = max(time.perf_counter() - t_pix0, 1e-4)
    ru_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    pix_cpu_s = (ru_after.ru_utime - ru_before.ru_utime) + (ru_after.ru_stime - ru_before.ru_stime)
    cpu_util_pct = (pix_cpu_s / pix_wall_s) * 100.0

    sk_wall_s: float | None = None
    speedup: float | None = None
    try:
        from skimage.restoration import richardson_lucy as _sk_rl
        kxy = int(math.ceil(sig_xy * 6.0)) | 1
        kz = int(math.ceil(sig_z * 6.0)) | 1
        az = np.arange(kz) - kz // 2
        ay = np.arange(kxy) - kxy // 2
        zz, yy, xx = np.meshgrid(az, ay, ay, indexing="ij")
        psf3d = np.exp(-((xx**2 + yy**2) / (2.0 * sig_xy**2) + (zz**2) / (2.0 * sig_z**2)))
        psf3d /= psf3d.sum()
        t_sk0 = time.perf_counter()
        _sk_rl(vol3d.astype(np.float64), psf3d, num_iter=n_iter, clip=False)
        sk_wall_s = max(time.perf_counter() - t_sk0, 1e-4)
        speedup = sk_wall_s / pix_wall_s
    except Exception:
        sk_wall_s = None
        speedup = None

    flux_err = float(((r_pix.get("json") or {}).get("result") or {}).get("flux_relative_error", 1.0))
    deconv_ok = (
        r_pix["exit"] == 0
        and not r_pix["panic"]
        and not r_pix["nan_or_inf"]
        and flux_err < 1e-6
        and cpu_util_pct <= 135.0
        and (speedup is None or speedup > 1.10)
    )
    deconv_metrics = {
        "shape_zyx": [25, 400, 400],
        "iterations": n_iter,
        "threads": 1,
        "pixelogy_wall_s": round(pix_wall_s, 3),
        "pixelogy_cpu_s": round(pix_cpu_s, 3),
        "cpu_utilization_pct": round(cpu_util_pct, 1),
        "skimage_wall_s": round(sk_wall_s, 3) if sk_wall_s is not None else None,
        "speedup_vs_skimage": round(speedup, 3) if speedup is not None else None,
        "flux_relative_error": flux_err,
    }
    checks.append(
        _record(
            "perf_deconv_3d_1t_25x400x400_vs_skimage",
            "deconv_3d_1t",
            deconv_ok,
            deconv_metrics,
            tolerance="speedup > 1.10x vs skimage, CPU utilization <= 135% under --threads 1, flux err < 1e-6",
        )
    )

    # 2. --max-memory-mb hard-cap check on a large synthetic .ims (or 3D TIFF fallback if h5py absent)
    large_vol = np.zeros((32, 512, 512), dtype=np.uint16)  # 16 MB raw volume
    large_vol[:, 64:192, 64:192] = 20000
    target_kind = "tiff"
    target_path = v03_dir / "large_3d_memcap.tif"
    try:
        import h5py  # type: ignore[import-untyped]
        target_kind = "imaris_ims"
        target_path = v03_dir / "large_3d_memcap.ims"
        with h5py.File(target_path, "w") as hf:
            hf.create_dataset("DataSet/ResolutionLevel 0/TimePoint 0/Channel 0/Data", data=large_vol)
            info = hf.create_group("DataSetInfo/Image")
            for k, v in (
                ("X", b"512"), ("Y", b"512"), ("Z", b"32"),
                ("ExtMin0", b"0"), ("ExtMax0", b"256"),
                ("ExtMin1", b"0"), ("ExtMax1", b"256"),
                ("ExtMin2", b"0"), ("ExtMax2", b"64"),
                ("Unit", b"um"),
            ):
                info.attrs[k] = np.array(list(v), dtype="S1")
    except Exception:
        tifffile.imwrite(str(target_path), large_vol)

    r_tight = run_cli(
        cli,
        ["--max-memory-mb", "1", "quantify", str(target_path), "--mode", "segment", "--json"],
        timeout_s=60,
    )
    r_generous = run_cli(
        cli,
        ["--max-memory-mb", "512", "quantify", str(target_path), "--mode", "segment", "--json"],
        timeout_s=60,
    )
    memcap_ok = (
        r_tight["exit"] != 0
        and not r_tight["panic"]
        and r_generous["exit"] == 0
        and not r_generous["panic"]
        and not r_generous["nan_or_inf"]
    )
    memcap_metrics = {
        "fixture_format": target_kind,
        "raw_volume_mb": round(large_vol.nbytes / (1024 * 1024), 2),
        "tight_cap_1mb_exit": r_tight["exit"],
        "tight_cap_1mb_panic": r_tight["panic"],
        "generous_cap_512mb_exit": r_generous["exit"],
    }
    checks.append(
        _record(
            "perf_max_memory_mb_hard_cap_3d",
            "memory_and_wsi",
            memcap_ok,
            memcap_metrics,
            tolerance="--max-memory-mb 1 refuses 16 MB 3D volume cleanly (nonzero, 0 panics); --max-memory-mb 512 succeeds",
        )
    )
    return {"deconv_3d_1t": deconv_metrics, "max_memory_mb_cap": memcap_metrics}, checks


# ---------------------------------------------------------------------------
# Pillar 6 Runner
# ---------------------------------------------------------------------------

def run_pillar6(cli: Path, cache: Path, out_path: Path, quick: bool = False) -> dict[str, Any]:
    """Run the complete Pillar 6 scale, throughput, memory-ceiling & latency profiling suite."""
    t0 = time.perf_counter()
    checks: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="pixelogy_vv_p6_") as tmp:
        work_dir = Path(tmp)
        print(f"[Pillar 6] Running Performance, Scaling & Memory-Ceiling Profiler (quick={quick}) ...", flush=True)

        scaling_data, scaling_checks = _run_multicore_scaling(cli, cache, work_dir, quick=quick)
        checks.extend(scaling_checks)

        mem_profiles, mem_checks = _run_memory_and_wsi_profiler(cli, cache, work_dir)
        checks.extend(mem_checks)

        latency_data, latency_checks = _run_domain_latency_profiler(cli, work_dir, quick=quick)
        checks.extend(latency_checks)

        v03_perf_data, v03_perf_checks = _run_v03_deconv_1t_and_memcap(cli, work_dir)
        checks.extend(v03_perf_checks)

    wall_s = round(time.perf_counter() - t0, 2)
    skipped = [c for c in checks if c.get("skipped")]
    executed = [c for c in checks if not c.get("skipped")]
    passed = [c for c in executed if c["passed"]]
    failed = [c for c in executed if not c["passed"]]
    pillar_status = "PASS" if (len(failed) == 0 and len(executed) > 0) else "FAIL"

    for c in checks:
        tag = "SKIP" if c.get("skipped") else ("PASS" if c["passed"] else "FAIL")
        print(f"  [{tag}] {c['id']:44s} ({c['section']})", flush=True)

    verdict: dict[str, Any] = {
        "pillar": "pillar6_performance",
        "status": pillar_status,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cli_binary": str(cli),
        "cache_dir": str(cache),
        "quick_mode": quick,
        "wall_seconds": wall_s,
        "host_cpus": os.cpu_count(),
        "summary": {
            "total_checks": len(checks),
            "executed": len(executed),
            "passed": len(passed),
            "failed": len(failed),
            "skipped": len(skipped),
            "pass_rate_executed_pct": round(len(passed) / max(len(executed), 1) * 100.0, 2),
            "pass_rate_pct": round(len(passed) / max(len(executed), 1) * 100.0, 2),
            "max_batch_speedup": max((r["speedup_vs_1t"] for r in scaling_data["rows"]), default=1.0),
            "max_batch_files_per_sec": max((r["files_per_sec"] for r in scaling_data["rows"]), default=0.0),
            "deterministic_batch_sha256": scaling_data["deterministic_manifest_sha256"],
            "overall_latency_p50_ms": latency_data["overall"]["p50_ms"],
            "overall_latency_p95_ms": latency_data["overall"]["p95_ms"],
            "overall_latency_p99_ms": latency_data["overall"]["p99_ms"],
            "overall_latency_max_ms": latency_data["overall"]["max_ms"],
        },
        "multicore_scaling": scaling_data,
        "memory_and_wsi_profiles": mem_profiles,
        "latency_distribution": latency_data,
        "v03_deconv_and_memcap": v03_perf_data,
        "checks": checks,
    }
    write_verdict(out_path, verdict)
    print(
        f"[Pillar 6] Done in {wall_s}s: {len(passed)}/{len(executed)} executed passed "
        f"(failed={len(failed)}, skipped={len(skipped)}, "
        f"max speedup={verdict['summary']['max_batch_speedup']}x, "
        f"p50={verdict['summary']['overall_latency_p50_ms']}ms, "
        f"p95={verdict['summary']['overall_latency_p95_ms']}ms) -> {out_path}",
        flush=True,
    )
    return verdict


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Pixelogy V&V Pillar 6: Scale, Multi-Core Scaling, Memory Ceiling & Latency Profiler"
    )
    parser.add_argument("--cli", type=str, default=None, help="Path to pixelogy-hpc binary")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="Dataset cache directory")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_VERDICTS / "pillar6_performance.json",
        help="Output verdict JSON path",
    )
    parser.add_argument("--quick", action="store_true", help="Fast smoke subset mode")
    args = parser.parse_args()

    cli = resolve_cli(args.cli)
    verdict = run_pillar6(cli, args.cache, args.out, quick=args.quick)
    return 0 if verdict["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
