#!/usr/bin/env python3
"""
Pixelogy Comprehensive V&V Master Orchestrator (`run_all.py`).

Runs any subset of Pillars 1..6 (`--pillars 1,2,3,4,5,6`), persists individual
pillar verdicts in `--verdicts-dir`, and aggregates all results into
`docs/benchmarks/VV_MASTER_VERDICT.json` with domain-by-domain and codec-by-codec
verification rollups.

Usage:
  python3 scripts/vv/run_all.py --pillars 1,2,3,4,5,6 --workers 8
  python3 scripts/vv/run_all.py --pillars 1,2,5 --quick
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT_LOCAL = Path(__file__).resolve().parents[2]
if str(REPO_ROOT_LOCAL) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_LOCAL))

from scripts.vv.common import (
    DEFAULT_CACHE,
    DEFAULT_VERDICTS,
    REPO_ROOT,
    cli_version,
    resolve_cli,
    write_verdict,
)

DEFAULT_MASTER_OUT = REPO_ROOT / "docs" / "benchmarks" / "VV_MASTER_VERDICT.json"
VV_DIR = Path(__file__).resolve().parent


def _discover_pillar_module(pillar_num: int) -> tuple[str | None, str | None]:
    """Locate `scripts/vv/pillar<N>_*.py` dynamically so sibling module names always resolve."""
    candidates = sorted(
        p for p in VV_DIR.glob(f"pillar{pillar_num}_*.py") if p.is_file()
    )
    if not candidates:
        return None, None
    chosen = candidates[0]
    return f"scripts.vv.{chosen.stem}", chosen.stem


def _invoke_pillar(
    pillar_num: int,
    cli: Path,
    cache: Path,
    verdicts_dir: Path,
    workers: int,
    with_onnx: bool,
    skip_download: bool,
    quick: bool,
    update_repo_verdicts: bool,
) -> tuple[str, dict[str, Any]]:
    mod_name, stem = _discover_pillar_module(pillar_num)
    if not mod_name or not stem:
        return f"pillar{pillar_num}", {
            "pillar": f"pillar{pillar_num}",
            "status": "MISSING",
            "error": f"No module matching scripts/vv/pillar{pillar_num}_*.py found",
        }

    mod = importlib.import_module(mod_name)
    fn_name = f"run_pillar{pillar_num}"
    fn = getattr(mod, fn_name, None)
    if fn is None:
        return stem, {
            "pillar": stem,
            "status": "MISSING",
            "error": f"Module {mod_name} does not expose {fn_name}()",
        }

    out_path = verdicts_dir / f"{stem}.json"
    available_kwargs: dict[str, Any] = {
        "cli": cli,
        "cache": cache,
        "out_path": out_path,
        "workers": workers,
        "with_onnx": with_onnx,
        "skip_download": skip_download,
        "quick": quick,
        "update_repo_verdicts": update_repo_verdicts,
    }
    sig = inspect.signature(fn)
    call_kwargs = {k: v for k, v in available_kwargs.items() if k in sig.parameters}
    t0 = time.perf_counter()
    try:
        verdict = fn(**call_kwargs)
        if not isinstance(verdict, dict):
            verdict = {"pillar": stem, "status": "FAIL", "error": f"{fn_name} returned non-dict"}
    except Exception as exc:
        verdict = {
            "pillar": stem,
            "status": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        write_verdict(out_path, verdict)
    return stem, verdict


def _pillar_passed(verdict: dict[str, Any]) -> bool:
    st = str(verdict.get("status", "")).upper()
    if st in ("PASS", "PASSED", "OK"):
        return True
    if st in ("FAIL", "FAILED", "ERROR", "MISSING"):
        return False
    summary = verdict.get("summary")
    if isinstance(summary, dict):
        if "failed" in summary:
            return int(summary["failed"]) == 0
        if "checks_failed" in summary:
            return int(summary["checks_failed"]) == 0
    checks = verdict.get("checks")
    if isinstance(checks, list) and checks:
        return all(bool(c.get("passed", False)) or bool(c.get("skipped", False)) for c in checks if isinstance(c, dict))
    return False


def _extract_check_counts(verdict: dict[str, Any]) -> dict[str, int]:
    checks = verdict.get("checks")
    if isinstance(checks, list) and checks:
        skipped = sum(
            1 for c in checks
            if isinstance(c, dict) and (c.get("skipped") or str(c.get("status", "")).upper().startswith("SKIP"))
        )
        executed = len(checks) - skipped
        passed = sum(
            1 for c in checks
            if isinstance(c, dict) and bool(c.get("passed")) and not c.get("skipped")
        )
        failed = max(0, executed - passed)
        return {"total": len(checks), "executed": executed, "passed": passed, "failed": failed, "skipped": skipped}
    summary = verdict.get("summary", {})
    if isinstance(summary, dict):
        tot = int(summary.get("total_checks", summary.get("checks_total", 0)))
        pas = int(summary.get("passed", summary.get("checks_passed", 0)))
        fld = int(summary.get("failed", max(0, tot - pas)))
        skp = int(summary.get("skipped_not_cached", 0))
        return {"total": tot, "executed": max(0, tot - skp), "passed": pas, "failed": fld, "skipped": skp}
    return {"total": 0, "executed": 0, "passed": 0, "failed": 0, "skipped": 0}


def build_domain_and_codec_rollups(pillars: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    domain_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"passed": 0, "failed": 0, "skipped": 0, "pillars": set()}
    )
    codec_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"files_verified": 0, "oracles_passed": 0, "oracles_failed": 0, "sources": set()}
    )

    for pname, verdict in pillars.items():
        if not isinstance(verdict, dict):
            continue
        # Generic checks list across any pillar
        for c in verdict.get("checks") or []:
            if not isinstance(c, dict):
                continue
            dom = str(c.get("domain") or c.get("category") or "general")
            entry = domain_stats[dom]
            entry["pillars"].add(pname)
            if c.get("skipped") or str(c.get("status", "")).upper().startswith("SKIP"):
                entry["skipped"] += 1
            elif c.get("passed"):
                entry["passed"] += 1
            else:
                entry["failed"] += 1

            # Pillar 2 codec oracles
            if c.get("category") == "codec_oracle" or dom == "codec_oracle":
                cid = str(c.get("id") or c.get("check_id") or "codec")
                fmt = cid.replace("oracle_codec_", "").split("_")[0]
                ce = codec_stats[fmt]
                ce["sources"].add(pname)
                if not c.get("skipped"):
                    if c.get("passed"):
                        ce["oracles_passed"] += 1
                    else:
                        ce["oracles_failed"] += 1

        # Pillar 3 Stage B format breakdown & Stage C domain benchmarks
        stage_b = verdict.get("stage_b_v1_cohort")
        if isinstance(stage_b, dict) and not stage_b.get("skipped"):
            for fmt, cnt in (stage_b.get("totals", {}).get("format_breakdown") or {}).items():
                ce = codec_stats[str(fmt)]
                ce["files_verified"] += int(cnt)
                ce["sources"].add(pname)

        stage_c = verdict.get("stage_c_domain_benchmarks")
        if isinstance(stage_c, dict):
            for b in stage_c.get("benchmarks") or []:
                if not isinstance(b, dict):
                    continue
                dom = str(b.get("domain") or "multi_domain")
                de = domain_stats[dom]
                de["pillars"].add(pname)
                st = str(b.get("status", "")).upper()
                if st.startswith("SKIP"):
                    de["skipped"] += 1
                elif st == "PASS":
                    de["passed"] += 1
                else:
                    de["failed"] += 1

                if dom == "codecs_io" and st != "SKIPPED_NETWORK":
                    ds_id = str(b.get("dataset_id", ""))
                    for fmt_tok in ("czi", "nd2", "lif", "lsm", "oir", "vsi", "vectra", "omezarr", "hamamatsu", "mirax", "leica", "dicom", "nibabel"):
                        if fmt_tok in ds_id:
                            ce = codec_stats[fmt_tok]
                            ce["files_verified"] += int(b.get("metrics", {}).get("files_tested", 1))
                            ce["sources"].add(pname)
                            if st == "PASS":
                                ce["oracles_passed"] += 1
                            else:
                                ce["oracles_failed"] += 1

        # Pillar 5 Web E2E formats covered
        if pname == "pillar5_web_e2e":
            for fmt in (verdict.get("summary", {}).get("formats_covered") or []):
                ce = codec_stats[str(fmt).lstrip(".")]
                ce["sources"].add(pname)

    domains_out = {
        k: {
            "passed": v["passed"],
            "failed": v["failed"],
            "skipped": v["skipped"],
            "pass_rate_executed_pct": round(v["passed"] / max(1, v["passed"] + v["failed"]) * 100.0, 2)
            if (v["passed"] + v["failed"]) > 0
            else None,
            "pillars": sorted(v["pillars"]),
        }
        for k, v in sorted(domain_stats.items())
    }
    codecs_out = {
        k: {
            "files_verified": v["files_verified"],
            "oracles_passed": v["oracles_passed"],
            "oracles_failed": v["oracles_failed"],
            "sources": sorted(v["sources"]),
        }
        for k, v in sorted(codec_stats.items())
    }
    return domains_out, codecs_out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pixelogy Comprehensive V&V Master Orchestrator")
    ap.add_argument("--cli", type=str, default=None, help="Path to pixelogy-hpc binary")
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="Dataset cache directory")
    ap.add_argument("--verdicts-dir", type=Path, default=DEFAULT_VERDICTS, help="Directory for per-pillar verdict JSONs")
    ap.add_argument("--master-out", type=Path, default=DEFAULT_MASTER_OUT, help="Path to VV_MASTER_VERDICT.json")
    ap.add_argument("--pillars", type=str, default="1,2,3,4,5,6", help="Comma-separated pillar numbers (e.g. 1,2,3,4,5,6)")
    ap.add_argument("--workers", type=int, default=8, help="Parallel worker count for Pillar 3")
    ap.add_argument("--with-onnx", action="store_true", help="Enable Stage D BYO-ONNX benchmarks in Pillar 3")
    ap.add_argument("--skip-download", action="store_true", help="Skip remote dataset downloads in Pillar 3")
    ap.add_argument("--quick", action="store_true", help="Fast stratified subset across all selected pillars")
    ap.add_argument("--update-repo-verdicts", action="store_true", help="Update docs/benchmarks/*VERDICT.json from Pillar 3")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    cli = resolve_cli(args.cli)
    args.verdicts_dir.mkdir(parents=True, exist_ok=True)

    selected_nums = [int(tok.strip()) for tok in args.pillars.split(",") if tok.strip()]
    pillars_data: dict[str, dict[str, Any]] = {}
    pillar_status: dict[str, Any] = {}

    for pnum in selected_nums:
        print(f"\n================ Running Pillar {pnum} ================", flush=True)
        stem, verdict = _invoke_pillar(
            pillar_num=pnum,
            cli=cli,
            cache=args.cache,
            verdicts_dir=args.verdicts_dir,
            workers=args.workers,
            with_onnx=args.with_onnx,
            skip_download=args.skip_download,
            quick=args.quick,
            update_repo_verdicts=args.update_repo_verdicts,
        )
        pillars_data[stem] = verdict
        ok = _pillar_passed(verdict)
        counts = _extract_check_counts(verdict)
        pillar_status[stem] = {
            "pillar_number": pnum,
            "status": "PASS" if ok else str(verdict.get("status", "FAIL")),
            "passed": ok,
            "counts": counts,
            "elapsed_s": verdict.get("elapsed_s", verdict.get("wall_seconds")),
            "verdict_file": str(args.verdicts_dir / f"{stem}.json"),
        }

    # Include any pre-existing pillar JSONs in verdicts_dir (e.g., pillar5_web_e2e.json from Mac)
    for extra_json in sorted(args.verdicts_dir.glob("pillar*.json")):
        key = extra_json.stem
        if key not in pillars_data:
            try:
                loaded = json.loads(extra_json.read_text(encoding="utf-8"))
                pillars_data[key] = loaded
                ok = _pillar_passed(loaded)
                pillar_status[key] = {
                    "pillar_number": None,
                    "status": "PASS" if ok else str(loaded.get("status", "FAIL")),
                    "passed": ok,
                    "counts": _extract_check_counts(loaded),
                    "elapsed_s": loaded.get("elapsed_s", loaded.get("wall_seconds")),
                    "verdict_file": str(extra_json),
                    "loaded_from_existing": True,
                }
            except Exception:
                pass

    domains_rollup, codecs_rollup = build_domain_and_codec_rollups(pillars_data)

    executed_pillars = [v for v in pillar_status.values() if v["status"] != "MISSING"]
    all_ok = bool(executed_pillars) and all(v["passed"] for v in executed_pillars)

    master_verdict = {
        "suite": "Pixelogy Comprehensive V&V Suite",
        "version": "v0.2.4",
        "cli_binary": str(cli),
        "cli_version": cli_version(cli),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "quick_mode": args.quick,
        "pillars_requested": selected_nums,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "status": "PASS" if all_ok else "FAIL",
        "totals": {
            "pillars_executed": len(executed_pillars),
            "pillars_passed": sum(1 for v in executed_pillars if v["passed"]),
            "pillars_failed": sum(1 for v in executed_pillars if not v["passed"]),
            "checks_total": sum(v["counts"]["total"] for v in executed_pillars),
            "checks_passed": sum(v["counts"]["passed"] for v in executed_pillars),
            "checks_failed": sum(v["counts"]["failed"] for v in executed_pillars),
            "checks_skipped": sum(v["counts"]["skipped"] for v in executed_pillars),
            "domains_covered": len(domains_rollup),
            "codecs_covered": len(codecs_rollup),
        },
        "pillars": pillar_status,
        "domain_rollup": domains_rollup,
        "codec_rollup": codecs_rollup,
        "verdicts_dir": str(args.verdicts_dir),
    }
    write_verdict(args.master_out, master_verdict)
    write_verdict(args.verdicts_dir / "VV_MASTER_VERDICT.json", master_verdict)

    print("\n================ VV MASTER SUMMARY ================", flush=True)
    print(
        f"Status: {master_verdict['status']} | "
        f"Pillars: {master_verdict['totals']['pillars_passed']}/{master_verdict['totals']['pillars_executed']} | "
        f"Checks: {master_verdict['totals']['checks_passed']}/{master_verdict['totals']['checks_total']} "
        f"(failed={master_verdict['totals']['checks_failed']}, skipped={master_verdict['totals']['checks_skipped']}) | "
        f"Domains: {master_verdict['totals']['domains_covered']} | Codecs: {master_verdict['totals']['codecs_covered']}",
        flush=True,
    )
    print(f"Master verdict written: {args.master_out}", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
