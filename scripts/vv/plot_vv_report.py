#!/usr/bin/env python3
"""
Pixelogy Comprehensive V&V Publication Figure Generator (300 dpi, Okabe-Ito Palette).

Reads `docs/benchmarks/VV_MASTER_VERDICT.json` and available per-pillar JSON verdicts
in `--verdicts-dir` to generate 6 multi-panel publication PNG figures in `docs/benchmarks/`:
  1. vv_coverage_matrix.png
  2. vv_segmentation_pixel_accuracy.png
  3. vv_differential_oracles.png
  4. vv_real_assay_benchmarks.png
  5. vv_forensics_roc.png
  6. vv_scaling_and_memory.png

Handles any missing optional pillar gracefully without crashing.

Usage:
  python3 scripts/vv/plot_vv_report.py
  python3 scripts/vv/plot_vv_report.py --master docs/benchmarks/VV_MASTER_VERDICT.json --verdicts-dir ./verdicts
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT_LOCAL = Path(__file__).resolve().parents[2]
if str(REPO_ROOT_LOCAL) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_LOCAL))

from scripts.vv.common import DEFAULT_CACHE, DEFAULT_VERDICTS, REPO_ROOT

DEFAULT_MASTER = REPO_ROOT / "docs" / "benchmarks" / "VV_MASTER_VERDICT.json"
DEFAULT_OUT_DIR = REPO_ROOT / "docs" / "benchmarks"

# Okabe-Ito colorblind-safe palette
BLUE = "#0072B2"
ORANGE = "#E69F00"
TEAL = "#009E73"
VERMILION = "#D55E00"
SKY = "#56B4E9"
PURPLE = "#CC79A7"
SLATE = "#334155"
CONTROL_GRAY = "#9E9E9E"
GRID = "#E2E8F0"


def apply_pub_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.linestyle": "--",
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CBD5E1",
        "legend.fontsize": 8.3,
        "savefig.dpi": 300,
        "savefig.facecolor": "white",
    })


def _clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _load_json_if_exists(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _find_pillar_json(verdicts_dir: Path, prefix: str) -> dict[str, Any] | None:
    if not verdicts_dir.exists():
        return None
    for p in sorted(verdicts_dir.glob(f"{prefix}*.json")):
        loaded = _load_json_if_exists(p)
        if isinstance(loaded, dict):
            return loaded
    return None


def _draw_empty_notice(ax: plt.Axes, title: str, message: str) -> None:
    ax.set_title(title, loc="left", pad=8)
    ax.text(0.5, 0.5, message, ha="center", va="center", color=SLATE, fontsize=9.5, transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    _clean_axes(ax)


# ---------------------------------------------------------------------------
# Figure 1: Coverage Matrix (Domains + Codecs)
# ---------------------------------------------------------------------------

def plot_coverage_matrix(master: dict[str, Any] | None, out_dir: Path) -> Path | None:
    if not master:
        return None
    domains = master.get("domain_rollup") or {}
    codecs = master.get("codec_rollup") or {}
    if not domains and not codecs:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.4), gridspec_kw={"width_ratios": [1.25, 1.0]})

    if domains:
        items = sorted(
            domains.items(),
            key=lambda kv: (kv[1].get("passed", 0) + kv[1].get("failed", 0), kv[1].get("skipped", 0)),
            reverse=True,
        )[:16]
        labels = [k.replace("_", " ") for k, _ in items]
        rates = [
            float(v["pass_rate_executed_pct"]) if v.get("pass_rate_executed_pct") is not None else 0.0
            for _, v in items
        ]
        counts_txt = [
            f"{v.get('passed', 0)}/{v.get('passed', 0) + v.get('failed', 0)}"
            + (f" (+{v.get('skipped', 0)} skip)" if v.get("skipped", 0) else "")
            for _, v in items
        ]
        y = np.arange(len(labels))
        colors = [
            CONTROL_GRAY if (v.get("passed", 0) + v.get("failed", 0) == 0)
            else (TEAL if r >= 99.9 else (BLUE if r >= 90.0 else VERMILION))
            for (_, v), r in zip(items, rates)
        ]
        ax1.barh(y, rates, color=colors, height=0.62, zorder=3)
        ax1.set_yticks(y)
        ax1.set_yticklabels(labels)
        ax1.invert_yaxis()
        ax1.set_xlim(0, 140)
        ax1.axvline(100.0, color=CONTROL_GRAY, linestyle=":", linewidth=0.9)
        ax1.set_xlabel("Executed Check Pass Rate (%)")
        ax1.set_title("A. Verification Pass Rate by Bio-Imaging Domain", loc="left", pad=9)
        ax1.grid(axis="y", visible=False)
        _clean_axes(ax1)
        for yi, r, txt in zip(y, rates, counts_txt):
            ax1.text(r + 1.8, yi, txt, va="center", ha="left", fontsize=8.0, color=SLATE, fontweight="bold")
    else:
        _draw_empty_notice(ax1, "A. Domain Coverage", "No domain rollup entries present.")

    if codecs:
        c_items = sorted(
            codecs.items(),
            key=lambda kv: (
                int(kv[1].get("files_verified", 0)) + int(kv[1].get("oracles_passed", 0)),
                -int(kv[1].get("oracles_failed", 0)),
                int(kv[1].get("oracles_skipped", 0)),
            ),
            reverse=True,
        )[:16]
        clabels = [k.upper() for k, _ in c_items]
        # Exact counts with NO synthetic `max(1, ...)` floor so 0-verified codecs never draw fake bars
        cvals = [int(v.get("files_verified", 0)) + int(v.get("oracles_passed", 0)) for _, v in c_items]
        cy = np.arange(len(clabels))
        palette = [BLUE, TEAL, SKY, ORANGE, PURPLE, VERMILION]
        ccolors = [
            VERMILION if (val == 0 and int(v.get("oracles_failed", 0)) > 0)
            else (CONTROL_GRAY if val == 0 else palette[i % len(palette)])
            for i, ((_, v), val) in enumerate(zip(c_items, cvals))
        ]
        ax2.barh(cy, cvals, color=ccolors, height=0.60, zorder=3)
        ax2.set_yticks(cy)
        ax2.set_yticklabels(clabels)
        ax2.invert_yaxis()
        ax2.set_xscale("symlog", linthresh=1.0, linscale=0.6)
        max_cval = max(cvals, default=0)
        ax2.set_xlim(0.0, max(max_cval * 5.0, 5.0))
        ax2.set_xlabel("Verified Files + Passing Codec Oracles (symlog, true 0 baseline)")
        ax2.set_title("B. Bio-Imaging Format & Codec Coverage", loc="left", pad=9)
        ax2.grid(axis="y", visible=False)
        _clean_axes(ax2)
        for yi, ((_, v), val) in zip(cy, zip(c_items, cvals)):
            n_fail = int(v.get("oracles_failed", 0))
            n_skip = int(v.get("oracles_skipped", 0))
            parts = [f"{val:,}"]
            extras = []
            if n_fail > 0:
                extras.append(f"{n_fail} fail")
            if n_skip > 0:
                extras.append(f"{n_skip} skip")
            if extras:
                parts.append(f"({', '.join(extras)})")
            x_text = 0.08 if val == 0 else val * 1.18
            ax2.text(x_text, yi, " ".join(parts), va="center", ha="left", fontsize=7.8, color=SLATE, fontweight="bold")
    else:
        _draw_empty_notice(ax2, "B. Codec Coverage", "No codec rollup entries present.")

    tot = master.get("totals", {})
    checks_exec = tot.get("checks_executed", tot.get("checks_passed", 0) + tot.get("checks_failed", 0))
    checks_skip = tot.get("checks_skipped", 0)
    fig.suptitle(
        f"Pixelogy V&V Coverage Matrix ({tot.get('checks_passed', 0)}/{checks_exec} Executed Passed, "
        f"{tot.get('checks_failed', 0)} Failed, {checks_skip} Skipped | "
        f"{tot.get('domains_covered', 0)} Domains, {tot.get('codecs_covered', 0)} Codecs)",
        fontsize=11.3,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = out_dir / "vv_coverage_matrix.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 2: Pixel-Level Instance Segmentation Accuracy
# ---------------------------------------------------------------------------

def plot_segmentation_pixel_accuracy(
    p3: dict[str, Any] | None,
    cache_dir: Path,
    out_dir: Path,
) -> Path | None:
    stage_b = (p3 or {}).get("stage_b_v1_cohort")
    if not isinstance(stage_b, dict) or stage_b.get("skipped"):
        return None
    gt_acc = stage_b.get("ground_truth_accuracy") or {}
    cohorts = [
        ("bbbc039_hoechst_16bit", "BBBC039v1\n16-bit Hoechst", BLUE),
        ("bbbc038_train_fluorescence", "BBBC038v1\nFluorescence", TEAL),
        ("bbbc038_train_histology", "BBBC038v1\nH&E Brightfield", VERMILION),
    ]
    present = [(k, lbl, col, gt_acc[k]) for k, lbl, col in cohorts if isinstance(gt_acc.get(k), dict) and gt_acc[k].get("n_count_fields", 0) > 0]
    if not present:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.0))

    # Panel A: Grouped pixel-level metrics bar chart (AP@0.5, F1@0.5, F1@0.75, PQ, AJI, Dice)
    metrics_keys = [
        ("mean_ap_50", "AP@0.5"),
        ("mean_f1_50", "F1@0.5"),
        ("mean_f1_75", "F1@0.75"),
        ("mean_pq", "PQ"),
        ("mean_aji", "AJI"),
        ("mean_binary_dice", "Dice"),
    ]
    has_pixel = any(any(m_k in d for m_k, _ in metrics_keys) for _, _, _, d in present)
    if has_pixel:
        x = np.arange(len(metrics_keys))
        w = 0.25
        for idx, (_k, lbl, col, d) in enumerate(present):
            vals = [float(d.get(mk, 0.0)) for mk, _ in metrics_keys]
            offset = (idx - (len(present) - 1) / 2.0) * w
            bars = ax1.bar(x + offset, vals, width=w, color=col, alpha=0.88, label=lbl.replace("\n", " "), zorder=3)
            for b, v in zip(bars, vals):
                if v > 0:
                    ax1.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, color=SLATE)
        ax1.set_xticks(x)
        ax1.set_xticklabels([ml for _, ml in metrics_keys])
        ax1.set_ylim(0, 1.24)
        ax1.set_ylabel("Score (0.0 to 1.0)")
        ax1.set_title("A. Pixel-Level Instance Segmentation Metrics", loc="left", pad=9)
        ax1.legend(loc="upper center", ncol=3, fontsize=7.6)
        _clean_axes(ax1)
    else:
        _draw_empty_notice(ax1, "A. Pixel-Level Metrics", "Pixel mask evaluation not yet run.")

    # Panel B: Per-field GT vs Predicted nuclei scatter from per_file_results.jsonl (or summary bar fallback)
    jsonl_path = cache_dir / "per_file_results.jsonl"
    plotted_scatter = False
    if jsonl_path.exists():
        rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        b39_pts = [(r["gt_nuclei"], r["pred_nuclei"]) for r in rows if r.get("collection") == "bbbc039" and r.get("quant_ok") and r.get("gt_nuclei") and r.get("pred_nuclei") is not None]
        if len(b39_pts) >= 3:
            gts = np.array([p[0] for p in b39_pts], dtype=float)
            prs = np.array([p[1] for p in b39_pts], dtype=float)
            lim = max(gts.max(), prs.max()) * 1.08
            xs = np.linspace(0, lim, 100)
            ax2.fill_between(xs, xs * 0.85, xs * 1.15, color=SKY, alpha=0.18, label="15% error band")
            ax2.plot([0, lim], [0, lim], color=SLATE, linestyle="--", linewidth=1.0, label="Identity (y = x)")
            ax2.scatter(gts, prs, s=26, color=BLUE, alpha=0.80, edgecolors="white", linewidths=0.35, zorder=4)
            ax2.set_xlim(0, lim)
            ax2.set_ylim(0, lim)
            ax2.set_xlabel("Ground-Truth Nuclei Count")
            ax2.set_ylabel("Pixelogy Predicted Nuclei Count")
            d39 = gt_acc.get("bbbc039_hoechst_16bit", {})
            mae_val = d39.get("mae_nuclei")
            mae_str = f"{float(mae_val):.2f}" if mae_val is not None else "n/a"
            ax2.set_title(
                f"B. BBBC039v1 Count Parity (n={len(b39_pts)}, r={d39.get('pearson_r')}, MAE={mae_str})",
                loc="left", pad=9,
            )
            ax2.legend(loc="lower right")
            _clean_axes(ax2)
            plotted_scatter = True

    if not plotted_scatter:
        x2 = np.arange(len(present))
        rs = [float(d.get("pearson_r") or 0.0) for _, _, _, d in present]
        cols = [c for _, _, c, _ in present]
        ax2.bar(x2, rs, color=cols, width=0.5, zorder=3)
        ax2.set_xticks(x2)
        ax2.set_xticklabels([lbl for _, lbl, _, _ in present])
        ax2.set_ylim(0, 1.1)
        ax2.set_ylabel("Per-Field Count Pearson r")
        ax2.set_title("B. Ground-Truth Nuclear Count Correlation", loc="left", pad=9)
        for xi, rv in zip(x2, rs):
            ax2.text(xi, rv + 0.02, f"r={rv:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=SLATE)
        _clean_axes(ax2)

    fig.suptitle(
        "Pixelogy Ground-Truth Instance Segmentation Accuracy (Exact Hungarian Matching)",
        fontsize=11.8, fontweight="bold", color="#0F172A", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = out_dir / "vv_segmentation_pixel_accuracy.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 3: Differential Reference Oracles (Pillar 2)
# ---------------------------------------------------------------------------

def plot_differential_oracles(p2: dict[str, Any] | None, out_dir: Path) -> Path | None:
    if not p2 or not isinstance(p2.get("checks"), list):
        return None
    checks = [c for c in p2["checks"] if isinstance(c, dict) and not c.get("skipped")]
    if not checks:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.2), gridspec_kw={"width_ratios": [1.0, 1.45]})

    # Panel A: Category summary (Codec Oracles vs Algorithm Oracles)
    s = p2.get("summary", {})
    cats = ["Codec Oracles\n(tifffile/aics/nibabel)", "Algorithm Oracles\n(scipy/skimage/sklearn)"]
    passed_vals = [
        int(s.get("oracle_codec_oracles_passed", s.get("codec_oracles_passed", 0))),
        int(s.get("algorithm_oracles_passed", 0)),
    ]
    exec_vals = [
        int(s.get("oracle_codec_oracles_executed", s.get("codec_oracles_executed", 0))),
        int(s.get("algorithm_oracles_executed", 0)),
    ]
    fail_vals = [max(0, e - p) for e, p in zip(exec_vals, passed_vals)]

    x = np.arange(len(cats))
    ax1.bar(x, passed_vals, width=0.48, color=TEAL, label="Passed", zorder=3)
    ax1.bar(x, fail_vals, bottom=passed_vals, width=0.48, color=VERMILION, label="Failed", zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_ylim(0, max(max(exec_vals, default=1), 1) * 1.24)
    ax1.set_ylabel("Number of Independent Reference Oracles")
    ax1.set_title("A. Reference Oracle Pass Summary", loc="left", pad=9)
    ax1.legend(loc="upper right")
    _clean_axes(ax1)
    for xi, pv, ev in zip(x, passed_vals, exec_vals):
        ax1.text(xi, ev + max(exec_vals, default=1) * 0.025, f"{pv}/{ev}", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=SLATE)

    # Panel B: Per-oracle execution latency if recorded, otherwise pass/skip breakdown by reference library
    has_latency = any(c.get("latency_ms") is not None for c in checks)
    if has_latency:
        lat_items = sorted(
            [(str(c.get("id", "oracle")).replace("oracle_", ""), float(c.get("latency_ms") or 1.0), bool(c.get("passed"))) for c in checks],
            key=lambda t: t[1],
            reverse=True,
        )[:18]
        yl = np.arange(len(lat_items))
        ax2.barh(yl, [t[1] for t in lat_items], color=[BLUE if t[2] else VERMILION for t in lat_items], height=0.62, zorder=3)
        ax2.set_yticks(yl)
        ax2.set_yticklabels([t[0] for t in lat_items], fontsize=8.0)
        ax2.invert_yaxis()
        ax2.set_xscale("log")
        ax2.set_xlabel("End-to-End Oracle Comparison Latency (ms, log scale)")
        ax2.set_title("B. Independent Differential Oracles (Latency & Status)", loc="left", pad=9)
        ax2.grid(axis="y", visible=False)
        _clean_axes(ax2)
    else:
        by_lib: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "failed": 0, "skipped": 0})
        for c in p2["checks"]:
            if not isinstance(c, dict):
                continue
            raw_lib = str(c.get("oracle_lib") or "reference").split("+")[0].strip().split(".")[0]
            if c.get("skipped"):
                by_lib[raw_lib]["skipped"] += 1
            elif c.get("passed"):
                by_lib[raw_lib]["passed"] += 1
            else:
                by_lib[raw_lib]["failed"] += 1
        lib_items = sorted(
            by_lib.items(),
            key=lambda kv: (kv[1]["passed"] + kv[1]["failed"], kv[1]["skipped"]),
            reverse=True,
        )
        yl = np.arange(len(lib_items))
        p_arr = np.array([v["passed"] for _, v in lib_items])
        f_arr = np.array([v["failed"] for _, v in lib_items])
        sk_arr = np.array([v["skipped"] for _, v in lib_items])
        ax2.barh(yl, p_arr, color=BLUE, height=0.62, label="Passed", zorder=3)
        ax2.barh(yl, f_arr, left=p_arr, color=VERMILION, height=0.62, label="Failed", zorder=3)
        ax2.barh(yl, sk_arr, left=p_arr + f_arr, color=CONTROL_GRAY, alpha=0.55, height=0.62, label="Skipped (uncached)", zorder=3)
        ax2.set_yticks(yl)
        ax2.set_yticklabels([k for k, _ in lib_items], fontsize=8.4)
        ax2.invert_yaxis()
        max_bar = int(max((p_arr + f_arr + sk_arr), default=1))
        ax2.set_xlim(0, max_bar + 2.2)
        ax2.set_xlabel("Differential Oracle Checks by Reference Library")
        ax2.set_title("B. Parity Breakdown by Reference Library", loc="left", pad=9)
        ax2.legend(loc="lower right", fontsize=8.0)
        ax2.grid(axis="y", visible=False)
        _clean_axes(ax2)
        for yi, (_, v) in zip(yl, lib_items):
            tot_i = v["passed"] + v["failed"] + v["skipped"]
            lbl_i = f"{v['passed']}/{v['passed'] + v['failed']}" + (f" (+{v['skipped']} skip)" if v["skipped"] else "")
            ax2.text(tot_i + 0.15, yi, lbl_i, va="center", ha="left", fontsize=7.9, color=SLATE, fontweight="bold")

    skip_tot = int(s.get("skipped_total", int(s.get("skipped_not_cached", 0)) + int(s.get("skipped_wasm_unbuilt", 0))))
    fig.suptitle(
        f"Pixelogy vs Independent Python Reference Libraries "
        f"({s.get('passed', 0)}/{s.get('executed', 0)} Executed Passed, {s.get('failed', 0)} Failed, {skip_tot} Skipped)",
        fontsize=11.4, fontweight="bold", color="#0F172A", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = out_dir / "vv_differential_oracles.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 4: Real Assay Benchmarks across 14 Domains (Pillar 3)
# ---------------------------------------------------------------------------

def plot_real_assay_benchmarks(p3: dict[str, Any] | None, out_dir: Path) -> Path | None:
    if not p3:
        return None
    stage_c = p3.get("stage_c_domain_benchmarks") or {}
    benches = stage_c.get("benchmarks") or []
    stage_b = p3.get("stage_b_v1_cohort") or {}
    cols = stage_b.get("collections") or {}
    if not benches and not cols:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2))

    # Panel A: Stage C outcomes stacked by domain
    if benches:
        by_dom: dict[str, dict[str, int]] = defaultdict(lambda: {"PASS": 0, "FAIL": 0, "SKIPPED": 0})
        for b in benches:
            d = str(b.get("domain", "other"))
            st = str(b.get("status", "SKIPPED")).upper()
            bucket = "SKIPPED" if st.startswith("SKIP") else (st if st in ("PASS", "FAIL") else "FAIL")
            by_dom[d][bucket] += 1
        d_keys = sorted(by_dom.keys())
        y = np.arange(len(d_keys))
        p_arr = np.array([by_dom[k]["PASS"] for k in d_keys])
        f_arr = np.array([by_dom[k]["FAIL"] for k in d_keys])
        s_arr = np.array([by_dom[k]["SKIPPED"] for k in d_keys])
        ax1.barh(y, p_arr, color=TEAL, label="PASS", height=0.62, zorder=3)
        ax1.barh(y, f_arr, left=p_arr, color=VERMILION, label="FAIL", height=0.62, zorder=3)
        ax1.barh(y, s_arr, left=p_arr + f_arr, color=CONTROL_GRAY, alpha=0.55, label="Skipped (uncached/filtered)", height=0.62, zorder=3)
        ax1.set_yticks(y)
        ax1.set_yticklabels([k.replace("_", " ") for k in d_keys])
        ax1.invert_yaxis()
        ax1.set_xlabel("Real Public Benchmark Count")
        sc_sum = stage_c.get("summary") if isinstance(stage_c.get("summary"), dict) else {}
        t1a = stage_c.get("T1a_QUANTITATIVE_GT") or sc_sum.get("quantitative_gt_t1a") or {}
        t1b = stage_c.get("T1b_SMOKE_ONLY") or sc_sum.get("smoke_only_t1b") or {}
        tier_suffix = ""
        if t1a or t1b:
            tier_suffix = (
                f" [T1a GT: {t1a.get('passed', 0)}/{t1a.get('executed', 0)}, "
                f"T1b Smoke: {t1b.get('passed', 0)}/{t1b.get('executed', 0)}]"
            )
        ax1.set_title(f"A. Real Assay Benchmarks by Domain{tier_suffix}", loc="left", pad=9)
        ax1.legend(loc="upper right", fontsize=8.0)
        ax1.grid(axis="y", visible=False)
        _clean_axes(ax1)
    else:
        _draw_empty_notice(ax1, "A. 14-Domain Benchmarks", "No Stage C benchmarks recorded.")

    # Panel B: V1 per-collection pass rates
    if cols:
        c_items = sorted(cols.items(), key=lambda kv: kv[1].get("files", 0), reverse=True)
        y2 = np.arange(len(c_items))
        rates = [float(v.get("quant_pass_rate_pct", 0.0)) for _, v in c_items]
        ax2.barh(y2, rates, color=[BLUE if r >= 99.0 else ORANGE for r in rates], height=0.60, zorder=3)
        ax2.set_yticks(y2)
        ax2.set_yticklabels([f"{k}\n(n={v.get('files', 0)})" for k, v in c_items])
        ax2.invert_yaxis()
        ax2.set_xlim(0, 122)
        ax2.set_xlabel("End-to-End Quantification Pass Rate (%)")
        ax2.set_title("B. V1 Core Public Cohort Pass Rates", loc="left", pad=9)
        ax2.grid(axis="y", visible=False)
        _clean_axes(ax2)
        for yi, r in zip(y2, rates):
            ax2.text(r + 1.5, yi, f"{r:.1f}%", va="center", ha="left", fontsize=8.3, fontweight="bold", color=SLATE)
    else:
        _draw_empty_notice(ax2, "B. V1 Cohort", "V1 cohort not run in this verdict.")

    fig.suptitle(
        "Pixelogy Real-World Public Bio-Imaging Benchmarks (Strictly Permissive Datasets)",
        fontsize=11.8, fontweight="bold", color="#0F172A", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = out_dir / "vv_real_assay_benchmarks.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 5: Forensics ROC & Reviewer #2 Audit (Pillar 4)
# ---------------------------------------------------------------------------

def plot_forensics_roc(p4: dict[str, Any] | None, out_dir: Path) -> Path | None:
    if not p4:
        return None
    checks = p4.get("checks") or []
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))

    # Extract ROC / category-level recall & specificity from Pillar 4 verdict
    roc = p4.get("roc_curve") or p4.get("forensics_roc")
    mf = p4.get("manuscript_forensics_roc")
    if isinstance(roc, dict) and roc.get("fpr") and roc.get("tpr"):
        fpr = np.asarray(roc["fpr"], dtype=float)
        tpr = np.asarray(roc["tpr"], dtype=float)
        auc = float(roc.get("auc", np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr)))
        ax1.plot(fpr, tpr, color=BLUE, linewidth=2.2, label=f"Pixelogy Scanner (AUC = {auc:.3f})")
        ax1.plot([0, 1], [0, 1], color=CONTROL_GRAY, linestyle="--", linewidth=1.0, label="Random (AUC = 0.500)")
        ax1.set_xlim(-0.02, 1.02)
        ax1.set_ylim(-0.02, 1.04)
        ax1.set_xlabel("False Positive Rate (1 - Specificity)")
        ax1.set_ylabel("True Positive Rate (Recall)")
        ax1.set_title("A. Manuscript Integrity Forensics ROC", loc="left", pad=9)
        ax1.legend(loc="lower right")
        _clean_axes(ax1)
    elif isinstance(mf, dict) and isinstance((mf.get("positive_controls") or {}).get("cases"), list):
        pos_cases = mf["positive_controls"]["cases"]
        by_cat: dict[str, list[bool]] = defaultdict(list)
        for cs in pos_cases:
            by_cat[str(cs.get("category", "attack"))].append(bool(cs.get("detected")))
        neg = mf.get("negative_controls") or {}
        labels = []
        vals = []
        colors = []
        annotations = []
        ll = neg.get("lossless") or {}
        if ll.get("fpr_pct") is not None:
            spec = max(0.0, 100.0 - float(ll["fpr_pct"]))
            labels.append(f"Neg. Specificity\n(n={ll.get('completed_panel_count', ll.get('panel_count', 0))} lossless)")
            vals.append(spec)
            colors.append(TEAL if spec >= 98.0 else ORANGE)
            annotations.append(f"{spec:.1f}% (FPR {float(ll['fpr_pct']):.1f}%)")
        ly = neg.get("lossy") or {}
        if ly.get("fpr_pct") is not None:
            spec_ly = max(0.0, 100.0 - float(ly["fpr_pct"]))
            labels.append(f"Neg. Specificity\n(n={ly.get('completed_panel_count', ly.get('panel_count', 0))} lossy)")
            vals.append(spec_ly)
            colors.append(TEAL if spec_ly >= 95.0 else VERMILION)
            annotations.append(f"{spec_ly:.1f}% (FPR {float(ly['fpr_pct']):.1f}%)")
        cmp_b = mf.get("composite_multipanel") or {}
        if isinstance(cmp_b, dict) and cmp_b.get("clean_fpr_pct") is not None:
            spec_c = max(0.0, 100.0 - float(cmp_b["clean_fpr_pct"]))
            labels.append("Composite Clean\nSpecificity")
            vals.append(spec_c)
            colors.append(TEAL if spec_c >= 95.0 else VERMILION)
            annotations.append(f"{spec_c:.1f}% (FPR {float(cmp_b['clean_fpr_pct']):.1f}%)")
        if isinstance(cmp_b, dict) and cmp_b.get("pos_dup_recall_pct") is not None:
            rec_c = float(cmp_b["pos_dup_recall_pct"])
            labels.append("Composite Dup\nRecall")
            vals.append(rec_c)
            colors.append(BLUE if rec_c >= 80.0 else VERMILION)
            annotations.append(f"{rec_c:.0f}%")
        for cat_key, flags in sorted(by_cat.items()):
            rec = sum(flags) / max(1, len(flags)) * 100.0
            labels.append(cat_key.replace("_", " ").title())
            vals.append(rec)
            colors.append(BLUE if rec >= 90.0 else (ORANGE if rec >= 50.0 else VERMILION))
            annotations.append(f"{sum(flags)}/{len(flags)} ({rec:.0f}%)")
        y = np.arange(len(labels))
        ax1.barh(y, vals, color=colors, height=0.60, zorder=3)
        ax1.set_yticks(y)
        ax1.set_yticklabels(labels, fontsize=8.2)
        ax1.invert_yaxis()
        ax1.set_xlim(0, 134)
        ax1.axvline(100.0, color=CONTROL_GRAY, linestyle=":", linewidth=0.9)
        ax1.set_xlabel("Specificity / Recall (%)")
        ax1.set_title("A. Manuscript Forensics Specificity & Attack Recall", loc="left", pad=9)
        ax1.grid(axis="y", visible=False)
        _clean_axes(ax1)
        for yi, v, ann in zip(y, vals, annotations):
            ax1.text(v + 2.0, yi, ann, va="center", ha="left", fontsize=8.0, color=SLATE, fontweight="bold")
    elif checks:
        by_assay: dict[str, list[bool]] = defaultdict(list)
        for c in checks:
            if isinstance(c, dict):
                by_assay[str(c.get("assay") or c.get("check_id") or "check")].append(bool(c.get("passed")))
        names = list(by_assay.keys())[:12]
        vals = [sum(by_assay[n]) / max(1, len(by_assay[n])) * 100.0 for n in names]
        y = np.arange(len(names))
        ax1.barh(y, vals, color=[TEAL if v >= 99.0 else VERMILION for v in vals], height=0.6, zorder=3)
        ax1.set_yticks(y)
        ax1.set_yticklabels(names, fontsize=8.0)
        ax1.invert_yaxis()
        ax1.set_xlim(0, 118)
        ax1.set_xlabel("Pass / Detection Rate (%)")
        ax1.set_title("A. Forensics & Integrity Attack Detection", loc="left", pad=9)
        ax1.grid(axis="y", visible=False)
        _clean_axes(ax1)
    else:
        _draw_empty_notice(ax1, "A. Forensics ROC", "No Pillar 4 forensics curve data present.")

    # Panel B: Summary metrics (Reviewer #2 rules, RUO firewall, ONNX tamper rejection)
    passed = sum(1 for c in checks if isinstance(c, dict) and c.get("passed") and not c.get("skipped"))
    failed = sum(1 for c in checks if isinstance(c, dict) and not c.get("passed") and not c.get("skipped"))
    skipped = sum(1 for c in checks if isinstance(c, dict) and c.get("skipped"))
    bar_labels = ["Passed", "Failed"] + (["Skipped"] if skipped > 0 else [])
    bar_vals = [passed, failed] + ([skipped] if skipped > 0 else [])
    bar_cols = [TEAL, VERMILION] + ([CONTROL_GRAY] if skipped > 0 else [])
    ax2.bar(bar_labels, bar_vals, color=bar_cols, width=0.45, zorder=3)
    ax2.set_ylabel("Number of Forensics & Integrity Checks")
    ax2.set_title("B. Reviewer #2, Splice & Tamper Audit Summary", loc="left", pad=9)
    for i, v in enumerate(bar_vals):
        ax2.text(i, v + 0.2, str(v), ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=SLATE)
    _clean_axes(ax2)

    fig.suptitle(
        "Pixelogy Scientific Integrity, Manuscript Forensics & Firewall Verification",
        fontsize=11.8, fontweight="bold", color="#0F172A", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = out_dir / "vv_forensics_roc.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 6: Scaling & Memory Profile (Pillar 6)
# ---------------------------------------------------------------------------

def plot_scaling_and_memory(p6: dict[str, Any] | None, out_dir: Path) -> Path | None:
    if not p6:
        return None
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))

    # Panel A: Thread scaling curve if present
    mc = p6.get("multicore_scaling")
    scaling = (mc.get("rows") if isinstance(mc, dict) else None) or p6.get("thread_scaling") or p6.get("scaling_curve") or []
    if isinstance(scaling, list) and scaling:
        threads = [int(r.get("threads", i + 1)) for i, r in enumerate(scaling)]
        if all("speedup_vs_1t" in r for r in scaling):
            speedup = [float(r["speedup_vs_1t"]) for r in scaling]
        else:
            lat_ms = [float(r.get("latency_ms", r.get("wall_ms", r.get("wall_s", 0.0)))) for r in scaling]
            t1 = lat_ms[0] if lat_ms and lat_ms[0] > 0 else 1.0
            speedup = [t1 / max(1e-6, ms) for ms in lat_ms]
        ax1.plot(threads, speedup, marker="o", color=BLUE, linewidth=2.0, label="Measured Speedup")
        ax1.plot(threads, threads, color=CONTROL_GRAY, linestyle="--", linewidth=1.0, label="Ideal Linear Scaling")
        for th, sp in zip(threads, speedup):
            ax1.text(th, sp + 0.35, f"{sp:.2f}x", ha="center", va="bottom", fontsize=7.8, color=SLATE, fontweight="bold")
        ax1.set_xlabel("Rayon Worker Threads")
        ax1.set_ylabel("Speedup (x relative to 1 thread)")
        ax1.set_title("A. Multi-Core Rayon Scaling Efficiency", loc="left", pad=9)
        ax1.legend(loc="upper left")
        _clean_axes(ax1)
    else:
        checks = [c for c in (p6.get("checks") or []) if isinstance(c, dict) and c.get("latency_ms") is not None]
        if checks:
            names = [str(c.get("check_id", "chk"))[:28] for c in checks[:10]]
            lats = [float(c["latency_ms"]) for c in checks[:10]]
            y = np.arange(len(names))
            ax1.barh(y, lats, color=BLUE, height=0.6, zorder=3)
            ax1.set_yticks(y)
            ax1.set_yticklabels(names, fontsize=8.0)
            ax1.invert_yaxis()
            ax1.set_xlabel("Latency (ms)")
            ax1.set_title("A. Performance & Stress Check Latencies", loc="left", pad=9)
            ax1.grid(axis="y", visible=False)
            _clean_axes(ax1)
        else:
            _draw_empty_notice(ax1, "A. Rayon Thread Scaling", "No thread scaling points recorded.")

    # Panel B: Peak RSS memory profile across image sizes / stress runs
    mem_rows = p6.get("memory_and_wsi_profiles") or p6.get("memory_profile") or p6.get("size_scaling") or []
    if isinstance(mem_rows, list) and mem_rows:
        labels = [str(r.get("workload", r.get("label", r.get("size", f"case_{i}")))) for i, r in enumerate(mem_rows)]
        rss_mb = [
            float(
                r.get(
                    "capped_512mb_peak_rss_mb",
                    r.get("peak_rss_mb", r.get("unconstrained_peak_rss_mb", r.get("rss_mb", 0.0))),
                )
                or 0.0
            )
            for r in mem_rows
        ]
        bar_cols = [VERMILION if r.get("rss_exceeded_cap") else ORANGE for r in mem_rows]
        x2 = np.arange(len(labels))
        ax2.bar(x2, rss_mb, color=bar_cols, width=0.52, zorder=3)
        if any("cap_budget_mb" in r for r in mem_rows):
            ax2.axhline(512.0, color=VERMILION, linestyle="--", linewidth=1.0, label="512 MB cap")
            ax2.legend(loc="upper right", fontsize=8.0)
        ax2.set_xticks(x2)
        ax2.set_xticklabels([lbl.replace("_", "\n") for lbl in labels], fontsize=8.2)
        ax2.set_ylim(0, max(max(rss_mb) * 1.18, 560.0) if max(rss_mb) > 0 else 100.0)
        ax2.set_ylabel("Peak Resident Set Size (MB)")
        ax2.set_title("B. Peak Memory Footprint Across Workload Sizes", loc="left", pad=9)
        for xi, mb in zip(x2, rss_mb):
            ax2.text(xi, mb + max(max(rss_mb), 100.0) * 0.025, f"{mb:.0f} MB", ha="center", va="bottom", fontsize=8.2, color=SLATE, fontweight="bold")
        _clean_axes(ax2)
    else:
        checks = p6.get("checks") or []
        passed = sum(1 for c in checks if isinstance(c, dict) and c.get("passed") and not c.get("skipped"))
        failed = sum(1 for c in checks if isinstance(c, dict) and not c.get("passed") and not c.get("skipped"))
        skipped = sum(1 for c in checks if isinstance(c, dict) and c.get("skipped"))
        b_lbls = ["Passed", "Failed"] + (["Skipped"] if skipped > 0 else [])
        b_vals = [passed, failed] + ([skipped] if skipped > 0 else [])
        b_cols = [TEAL, VERMILION] + ([CONTROL_GRAY] if skipped > 0 else [])
        ax2.bar(b_lbls, b_vals, color=b_cols, width=0.45, zorder=3)
        ax2.set_ylabel("Checks Count")
        ax2.set_title("B. Robustness, Memory & Fuzzing Summary", loc="left", pad=9)
        _clean_axes(ax2)

    p6_sum = p6.get("summary") or {}
    p6_exec = p6_sum.get("executed", p6_sum.get("passed", 0) + p6_sum.get("failed", 0))
    p6_skip = p6_sum.get("skipped", 0)
    fig.suptitle(
        f"Pixelogy Performance Scaling & Memory Bounds ({p6_sum.get('passed', 0)}/{p6_exec} Executed Passed, "
        f"{p6_sum.get('failed', 0)} Failed, {p6_skip} Skipped)",
        fontsize=11.4, fontweight="bold", color="#0F172A", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = out_dir / "vv_scaling_and_memory.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate 6 publication-quality 300-dpi V&V report figures")
    ap.add_argument("--master", type=Path, default=DEFAULT_MASTER, help="Path to VV_MASTER_VERDICT.json")
    ap.add_argument("--verdicts-dir", type=Path, default=DEFAULT_VERDICTS, help="Directory containing per-pillar JSON verdicts")
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="Dataset cache directory (for per_file_results.jsonl)")
    ap.add_argument("--out-dir", "--out", dest="out_dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for PNG figures")
    args = ap.parse_args(argv)

    apply_pub_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    master = _load_json_if_exists(args.master) or _load_json_if_exists(args.verdicts_dir / "VV_MASTER_VERDICT.json")
    p2 = _find_pillar_json(args.verdicts_dir, "pillar2")
    p3 = _find_pillar_json(args.verdicts_dir, "pillar3")
    p4 = _find_pillar_json(args.verdicts_dir, "pillar4")
    p6 = _find_pillar_json(args.verdicts_dir, "pillar6")

    generated: list[Path] = []
    for path_opt in [
        plot_coverage_matrix(master, args.out_dir),
        plot_segmentation_pixel_accuracy(p3, args.cache, args.out_dir),
        plot_differential_oracles(p2, args.out_dir),
        plot_real_assay_benchmarks(p3, args.out_dir),
        plot_forensics_roc(p4, args.out_dir),
        plot_scaling_and_memory(p6, args.out_dir),
    ]:
        if path_opt is not None:
            generated.append(path_opt)

    print(f"Generated {len(generated)} V&V report figures in {args.out_dir}:")
    for gp in generated:
        print(f"  - {gp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
