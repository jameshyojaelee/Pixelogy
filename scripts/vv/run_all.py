#!/usr/bin/env python3
"""
Pixelogy Comprehensive V&V Master Orchestrator (`run_all.py`).

Runs any subset of Pillars 1..7 (`--pillars 1,2,3,4,5,6,7`), persists individual
pillar verdicts in `--verdicts-dir`, and aggregates all results into
`docs/benchmarks/VV_MASTER_VERDICT.json` with domain-by-domain and codec-by-codec
verification rollups.

Usage:
  python3 scripts/vv/run_all.py --pillars 1,2,3,4,5,6,7 --workers 8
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
    git_head_sha,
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
    models_dir: Path | None = None,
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
        "models_dir": models_dir,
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


_DOMAIN_ALIASES: dict[str, str] = {
    "a": "A_molbio",
    "a_molbio": "A_molbio",
    "domain_a": "A_molbio",
    "molbio": "A_molbio",
    "b": "B_fluorescence_cell",
    "b_fluorescence": "B_fluorescence_cell",
    "b_fluorescence_cell": "B_fluorescence_cell",
    "domain_b": "B_fluorescence_cell",
    "fluorescence": "B_fluorescence_cell",
    "c": "C_3d_volumetric",
    "c_3d_volumetric": "C_3d_volumetric",
    "c_3d": "C_3d_volumetric",
    "domain_c": "C_3d_volumetric",
    "d": "D_pathology",
    "d_pathology": "D_pathology",
    "d_histology": "D_pathology",
    "d_histology_ihc": "D_pathology",
    "domain_d": "D_pathology",
    "histology": "D_pathology",
    "pathology": "D_pathology",
    "e": "E_pathology_ai",
    "e_pathology_ai": "E_pathology_ai",
    "domain_e": "E_pathology_ai",
    "pathology_ai": "E_pathology_ai",
    "f": "F_pixel_ml",
    "f_pixel_ml": "F_pixel_ml",
    "domain_f": "F_pixel_ml",
    "g": "G_cell_assays",
    "g_cell_assays": "G_cell_assays",
    "g_cellular_assays": "G_cell_assays",
    "domain_g": "G_cell_assays",
    "h": "H_microbio",
    "h_microbio": "H_microbio",
    "domain_h": "H_microbio",
    "i": "I_em_ultrastructure",
    "i_em": "I_em_ultrastructure",
    "i_em_ultrastructure": "I_em_ultrastructure",
    "domain_i": "I_em_ultrastructure",
    "j": "J_physio_bioeng",
    "j_physio_bioeng": "J_physio_bioeng",
    "domain_j": "J_physio_bioeng",
    "k": "K_preclinical",
    "k_preclinical": "K_preclinical",
    "domain_k": "K_preclinical",
    "l": "L_biophysics",
    "l_biophysics": "L_biophysics",
    "domain_l": "L_biophysics",
    "codecs_io": "codecs_io",
    "codec_oracle": "codecs_io",
    "codec_oracles": "codecs_io",
    "codecs": "codecs_io",
    "algorithm_oracle": "algorithm_oracles",
    "algorithm_oracles": "algorithm_oracles",
    "pillar2_oracles": "scientific_oracles",
    "pillar4_adversarial_forensics": "forensics_integrity",
    "pillar6_performance": "performance_scaling",
    "pillar7_media_qc": "media_qc",
    "media_qc": "media_qc",
}

_CODEC_ALIASES: dict[str, str] = {
    "tif": "tiff",
    "tiff": "tiff",
    "tifffile": "tiff",
    "ome_tiff": "tiff",
    "ome-tiff": "tiff",
    "ometiff": "tiff",
    "bigtiff": "tiff",
    "czi": "czi",
    "czifile": "czi",
    "zeiss_czi": "czi",
    "nd2": "nd2",
    "nikon_nd2": "nd2",
    "lif": "lif",
    "readlif": "lif",
    "leica": "lif",
    "leica_lif": "lif",
    "zarr": "ome_zarr",
    "omezarr": "ome_zarr",
    "ome_zarr": "ome_zarr",
    "ome-zarr": "ome_zarr",
    "ome_zarr_v04": "ome_zarr",
    "ome_zarr_v05": "ome_zarr",
    "svs": "svs",
    "openslide_svs": "svs",
    "aperio_svs": "svs",
    "ndpi": "ndpi",
    "openslide_ndpi": "ndpi",
    "hamamatsu": "ndpi",
    "hamamatsu_ndpi": "ndpi",
    "mrxs": "mrxs",
    "openslide_mrxs": "mrxs",
    "mirax": "mrxs",
    "mirax_mrxs": "mrxs",
    "scn": "scn",
    "openslide_scn": "scn",
    "dicom": "dicom",
    "pydicom": "dicom",
    "dcm": "dicom",
    "nifti": "nifti",
    "nibabel": "nifti",
    "nii": "nifti",
    "nii.gz": "nifti",
    "roifile": "imagej_roi",
    "roi": "imagej_roi",
    "imagej_roi": "imagej_roi",
    "shapely": "geojson",
    "geojson": "geojson",
    "lsm": "lsm",
    "oir": "oir",
    "vsi": "vsi",
    "ims": "imaris_ims",
    "imaris": "imaris_ims",
    "imaris_ims": "imaris_ims",
    "nrrd": "nrrd",
    "h5ad": "anndata_h5ad",
    "anndata": "anndata_h5ad",
    "anndata_h5ad": "anndata_h5ad",
    "vectra": "qptiff",
    "qptiff": "qptiff",
    "jpg": "jpeg",
    "jpeg": "jpeg",
    "png": "png",
    "bmp": "bmp",
    "webp": "webp",
}


def _canonical_domain(raw: Any) -> str:
    tok = str(raw or "general").strip()
    if not tok:
        return "general"
    key = tok.lower().replace("-", "_").replace(" ", "_")
    return _DOMAIN_ALIASES.get(key, tok)


def _canonical_codec(raw: Any) -> str:
    tok = str(raw or "unknown").strip().lstrip(".").lower().replace("-", "_").replace(" ", "_")
    if not tok:
        return "unknown"
    return _CODEC_ALIASES.get(tok, tok)


def _extract_codec_from_oracle_id(check_id: str) -> str:
    low = check_id.lower()
    if "openslide_svs" in low or "_svs_" in low or low.endswith("_svs"):
        return "svs"
    if "openslide_ndpi" in low or "_ndpi_" in low or low.endswith("_ndpi"):
        return "ndpi"
    if "openslide_mrxs" in low or "_mrxs_" in low or low.endswith("_mrxs"):
        return "mrxs"
    if "openslide_scn" in low or "_scn_" in low:
        return "scn"
    if "zarr" in low:
        return "ome_zarr"
    if "czifile" in low or "_czi" in low:
        return "czi"
    if "_nd2" in low:
        return "nd2"
    if "readlif" in low or "_lif" in low:
        return "lif"
    if "pydicom" in low or "dicom" in low:
        return "dicom"
    if "nibabel" in low or "nifti" in low:
        return "nifti"
    if "roifile" in low or "_roi" in low:
        return "imagej_roi"
    if "geojson" in low or "shapely" in low:
        return "geojson"
    if "imaris" in low or "_ims" in low:
        return "imaris_ims"
    if "h5ad" in low or "anndata" in low:
        return "anndata_h5ad"
    if "nrrd" in low:
        return "nrrd"
    if "olympus_oir" in low or "_oir" in low:
        return "oir"
    if "tifffile" in low or "_tiff" in low:
        return "tiff"
    rest = low.replace("oracle_codec_", "")
    return _canonical_codec(rest.split("_")[0])


def _is_check_skipped(c: dict[str, Any]) -> bool:
    return bool(c.get("skipped")) or str(c.get("status", "")).upper().startswith("SKIP")


def _pillar_passed(verdict: dict[str, Any]) -> bool:
    st = str(verdict.get("status", "")).upper()
    if st in ("FAIL", "FAILED", "ERROR", "MISSING"):
        return False
    counts = _extract_check_counts(verdict)
    if counts["total"] > 0:
        if counts["executed"] == 0:
            return False
        if counts["failed"] > 0:
            return False
    if st in ("PASS", "PASSED", "OK"):
        return True
    summary = verdict.get("summary")
    if isinstance(summary, dict):
        if "failed" in summary:
            return int(summary["failed"]) == 0 and int(summary.get("executed", summary.get("passed", 0))) > 0
        if "checks_failed" in summary:
            return int(summary["checks_failed"]) == 0 and int(summary.get("checks_passed", 0)) > 0
    return counts["executed"] > 0 and counts["failed"] == 0


def _extract_check_counts(verdict: dict[str, Any]) -> dict[str, int]:
    checks = verdict.get("checks")
    if isinstance(checks, list) and checks:
        dict_checks = [c for c in checks if isinstance(c, dict)]
        skipped = sum(1 for c in dict_checks if _is_check_skipped(c))
        executed = len(dict_checks) - skipped
        passed = sum(1 for c in dict_checks if bool(c.get("passed")) and not _is_check_skipped(c))
        failed = max(0, executed - passed)
        return {"total": len(dict_checks), "executed": executed, "passed": passed, "failed": failed, "skipped": skipped}
    summary = verdict.get("summary", {})
    if isinstance(summary, dict):
        tot = int(summary.get("total_checks", summary.get("checks_total", 0)))
        pas = int(summary.get("passed", summary.get("checks_passed", 0)))
        skp = int(
            summary.get(
                "skipped_total",
                summary.get(
                    "skipped",
                    summary.get("checks_skipped", int(summary.get("skipped_not_cached", 0)) + int(summary.get("skipped_wasm_unbuilt", 0))),
                ),
            )
        )
        exe = int(summary.get("executed", max(0, tot - skp)))
        fld = int(summary.get("failed", summary.get("checks_failed", max(0, exe - pas))))
        return {"total": tot, "executed": exe, "passed": pas, "failed": fld, "skipped": skp}
    return {"total": 0, "executed": 0, "passed": 0, "failed": 0, "skipped": 0}


def build_domain_and_codec_rollups(pillars: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    domain_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"passed": 0, "failed": 0, "skipped": 0, "pillars": set()}
    )
    codec_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "files_verified": 0,
            "oracles_passed": 0,
            "oracles_failed": 0,
            "oracles_skipped": 0,
            "sources": set(),
        }
    )

    for pname, verdict in pillars.items():
        if not isinstance(verdict, dict):
            continue
        # Generic checks list across any pillar
        for c in verdict.get("checks") or []:
            if not isinstance(c, dict):
                continue
            raw_dom = c.get("category") if c.get("category") in ("codec_oracle", "algorithm_oracle") else (c.get("domain") or c.get("category") or "general")
            dom = _canonical_domain(raw_dom)
            entry = domain_stats[dom]
            entry["pillars"].add(pname)
            skipped = _is_check_skipped(c)
            if skipped:
                entry["skipped"] += 1
            elif c.get("passed"):
                entry["passed"] += 1
            else:
                entry["failed"] += 1

            # Pillar 2 codec oracles
            if c.get("category") == "codec_oracle" or dom == "codecs_io":
                cid = str(c.get("id") or c.get("check_id") or "codec")
                fmt = _extract_codec_from_oracle_id(cid)
                ce = codec_stats[fmt]
                ce["sources"].add(pname)
                if skipped:
                    ce["oracles_skipped"] += 1
                elif c.get("passed"):
                    ce["oracles_passed"] += 1
                else:
                    ce["oracles_failed"] += 1

        # Pillar 3 Stage B format breakdown & Stage C domain benchmarks
        stage_b = verdict.get("stage_b_v1_cohort")
        if isinstance(stage_b, dict) and not stage_b.get("skipped"):
            for fmt, cnt in (stage_b.get("totals", {}).get("format_breakdown") or {}).items():
                ce = codec_stats[_canonical_codec(fmt)]
                ce["files_verified"] += int(cnt)
                ce["sources"].add(pname)

        stage_c = verdict.get("stage_c_domain_benchmarks")
        if isinstance(stage_c, dict):
            for b in stage_c.get("benchmarks") or []:
                if not isinstance(b, dict):
                    continue
                dom = _canonical_domain(b.get("domain") or "multi_domain")
                de = domain_stats[dom]
                de["pillars"].add(pname)
                st = str(b.get("status", "")).upper()
                is_skip = st.startswith("SKIP")
                if is_skip:
                    de["skipped"] += 1
                elif st == "PASS":
                    de["passed"] += 1
                else:
                    de["failed"] += 1

                if dom == "codecs_io":
                    ds_id = str(b.get("dataset_id", "")).lower()
                    for fmt_tok in ("czi", "nd2", "lif", "lsm", "oir", "vsi", "vectra", "omezarr", "hamamatsu", "mirax", "leica", "dicom", "nibabel", "svs"):
                        if fmt_tok in ds_id:
                            ce = codec_stats[_canonical_codec(fmt_tok)]
                            ce["sources"].add(pname)
                            if is_skip:
                                ce["oracles_skipped"] += 1
                            else:
                                ce["files_verified"] += int(b.get("metrics", {}).get("files_tested", 1))
                                if st == "PASS":
                                    ce["oracles_passed"] += 1
                                else:
                                    ce["oracles_failed"] += 1

        # Pillar 5 Web E2E formats covered
        if pname == "pillar5_web_e2e":
            for fmt in (verdict.get("summary", {}).get("formats_covered") or []):
                ce = codec_stats[_canonical_codec(fmt)]
                ce["sources"].add(pname)

    domains_out = {
        k: {
            "passed": v["passed"],
            "failed": v["failed"],
            "skipped": v["skipped"],
            "executed": v["passed"] + v["failed"],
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
            "oracles_skipped": v["oracles_skipped"],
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
    ap.add_argument("--pillars", type=str, default="1,2,3,4,5,6,7", help="Comma-separated pillar numbers (e.g. 1,2,3,4,5,6,7)")
    ap.add_argument("--models-dir", type=Path, default=None, help="Optional local ONNX models directory for Pillars 2 & 3")
    ap.add_argument("--workers", type=int, default=8, help="Parallel worker count for Pillar 3")
    ap.add_argument("--with-onnx", action="store_true", help="Enable Stage D BYO-ONNX benchmarks in Pillar 3")
    ap.add_argument("--skip-download", action="store_true", help="Skip remote dataset downloads in Pillar 3")
    ap.add_argument("--quick", action="store_true", help="Fast stratified subset across all selected pillars")
    ap.add_argument("--update-repo-verdicts", action="store_true", help="Update docs/benchmarks/*VERDICT.json from Pillar 3")
    ap.add_argument(
        "--allow-stale-verdicts",
        action="store_true",
        help="Allow reusing cached pillar*.json verdicts even when git_sha does not match HEAD (disabled by default)",
    )
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    cli = resolve_cli(args.cli)
    current_sha = git_head_sha(REPO_ROOT)
    args.verdicts_dir.mkdir(parents=True, exist_ok=True)

    selected_nums = [int(tok.strip()) for tok in args.pillars.split(",") if tok.strip()]
    pillars_data: dict[str, dict[str, Any]] = {}
    pillar_status: dict[str, Any] = {}
    stale_verdicts_ignored: list[dict[str, Any]] = []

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
            models_dir=args.models_dir,
        )
        pillars_data[stem] = verdict
        ok = _pillar_passed(verdict)
        counts = _extract_check_counts(verdict)
        pillar_status[stem] = {
            "pillar_number": pnum,
            "status": "PASS" if ok else str(verdict.get("status", "FAIL")),
            "passed": ok,
            "git_sha": verdict.get("git_sha", current_sha),
            "counts": counts,
            "elapsed_s": verdict.get("elapsed_s", verdict.get("wall_seconds")),
            "verdict_file": f"$PIXELOLOGY_VV_VERDICTS/{stem}.json",
        }

    # Include pre-existing pillar JSONs in verdicts_dir ONLY when git_sha matches HEAD
    # (prevents silently recycling stale historical verdicts across commits)
    for extra_json in sorted(args.verdicts_dir.glob("pillar*.json")):
        key = extra_json.stem
        if key not in pillars_data:
            try:
                loaded = json.loads(extra_json.read_text(encoding="utf-8"))
                if not isinstance(loaded, dict):
                    continue
                found_sha = loaded.get("git_sha")
                sha_matches = (current_sha is not None) and (found_sha == current_sha)
                if not sha_matches and not args.allow_stale_verdicts:
                    stale_verdicts_ignored.append(
                        {
                            "pillar": key,
                            "verdict_file": f"$PIXELOLOGY_VV_VERDICTS/{extra_json.name}",
                            "found_git_sha": found_sha,
                            "expected_git_sha": current_sha,
                            "reason": "git_sha_mismatch_or_missing",
                        }
                    )
                    print(
                        f"[WARN] Ignoring stale cached verdict {extra_json.name} "
                        f"(found git_sha={found_sha!r}, expected={current_sha!r})",
                        flush=True,
                    )
                    continue
                pillars_data[key] = loaded
                ok = _pillar_passed(loaded)
                m_pnum = __import__("re").match(r"pillar(\d+)", key)
                pillar_status[key] = {
                    "pillar_number": int(m_pnum.group(1)) if m_pnum else None,
                    "status": "PASS" if ok else str(loaded.get("status", "FAIL")),
                    "passed": ok,
                    "git_sha": found_sha,
                    "counts": _extract_check_counts(loaded),
                    "elapsed_s": loaded.get("elapsed_s", loaded.get("wall_seconds")),
                    "verdict_file": f"$PIXELOLOGY_VV_VERDICTS/{extra_json.name}",
                    "loaded_from_existing": True,
                }
            except Exception:
                pass

    domains_rollup, codecs_rollup = build_domain_and_codec_rollups(pillars_data)

    executed_pillars = [v for v in pillar_status.values() if v["status"] != "MISSING"]
    all_ok = bool(executed_pillars) and all(v["passed"] for v in executed_pillars)
    checks_total = sum(v["counts"]["total"] for v in executed_pillars)
    checks_executed = sum(v["counts"]["executed"] for v in executed_pillars)
    checks_passed = sum(v["counts"]["passed"] for v in executed_pillars)
    checks_failed = sum(v["counts"]["failed"] for v in executed_pillars)
    checks_skipped = sum(v["counts"]["skipped"] for v in executed_pillars)

    # Surface Pillar 3 Stage C T1a_QUANTITATIVE_GT vs T1b_SMOKE_ONLY breakdown explicitly
    p3_stage_c_tiers: dict[str, Any] | None = None
    for pname, v in pillars_data.items():
        if pname.startswith("pillar3") and isinstance(v.get("stage_c_domain_benchmarks"), dict):
            sc = v["stage_c_domain_benchmarks"]
            sc_sum = sc.get("summary") if isinstance(sc.get("summary"), dict) else {}
            t1a_val = sc.get("T1a_QUANTITATIVE_GT") or sc_sum.get("quantitative_gt_t1a")
            t1b_val = sc.get("T1b_SMOKE_ONLY") or sc_sum.get("smoke_only_t1b")
            if t1a_val is not None or t1b_val is not None:
                p3_stage_c_tiers = {
                    "T1a_QUANTITATIVE_GT": t1a_val,
                    "T1b_SMOKE_ONLY": t1b_val,
                }

    master_verdict = {
        "suite": "Pixelogy Comprehensive V&V Suite",
        "version": "v0.3.0",
        "git_sha": current_sha,
        "cli_binary": f"target/release/{cli.name}",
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
            "checks_total": checks_total,
            "checks_executed": checks_executed,
            "checks_passed": checks_passed,
            "checks_failed": checks_failed,
            "checks_skipped": checks_skipped,
            "pass_rate_executed_pct": round(checks_passed / max(1, checks_executed) * 100.0, 2)
            if checks_executed > 0
            else None,
            "stale_verdicts_ignored": len(stale_verdicts_ignored),
            "domains_covered": len(domains_rollup),
            "codecs_covered": len(codecs_rollup),
            "stage_c_tier_separation": p3_stage_c_tiers,
        },
        "pillars": pillar_status,
        "stale_verdicts_ignored": stale_verdicts_ignored,
        "domain_rollup": domains_rollup,
        "codec_rollup": codecs_rollup,
        "verdicts_dir": "$PIXELOLOGY_VV_VERDICTS",
    }
    write_verdict(args.master_out, master_verdict)
    write_verdict(args.verdicts_dir / "VV_MASTER_VERDICT.json", master_verdict)

    print("\n================ VV MASTER SUMMARY ================", flush=True)
    print(
        f"Status: {master_verdict['status']} (git_sha={current_sha or 'unknown'}) | "
        f"Pillars: {master_verdict['totals']['pillars_passed']}/{master_verdict['totals']['pillars_executed']} | "
        f"Checks: {checks_passed}/{checks_executed} executed passed "
        f"(total={checks_total}, failed={checks_failed}, skipped={checks_skipped}, stale_ignored={len(stale_verdicts_ignored)}) | "
        f"Domains: {master_verdict['totals']['domains_covered']} | Codecs: {master_verdict['totals']['codecs_covered']}",
        flush=True,
    )
    print(f"Master verdict written: {args.master_out}", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
