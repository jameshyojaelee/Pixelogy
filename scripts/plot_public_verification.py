#!/usr/bin/env python3
"""
Generate 3 publication-quality 300-dpi PNG figures for Pixelogy's 1,088-file
public bio-imaging verification report from:
  - docs/benchmarks/PUBLIC_VERIFICATION_VERDICT.json
  - /tmp/pixelogy-public-benchmark/per_file_results.jsonl

Outputs (in docs/benchmarks/):
  1. public-dataset-pass-rates.png
  2. ground-truth-nuclei-accuracy.png
  3. latency-and-histology-od.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VERDICT = REPO_ROOT / "docs" / "benchmarks" / "PUBLIC_VERIFICATION_VERDICT.json"
DEFAULT_JSONL = Path("/tmp/pixelogy-public-benchmark/per_file_results.jsonl")
DEFAULT_OUT = REPO_ROOT / "docs" / "benchmarks"

# Okabe-Ito colorblind-safe palette
BLUE = "#0072B2"
ORANGE = "#E69F00"
TEAL = "#009E73"
VERMILION = "#D55E00"
SKY = "#56B4E9"
PURPLE = "#CC79A7"
SLATE = "#334155"
MUTED = "#64748B"
GRID = "#E2E8F0"


def apply_paper_style() -> None:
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
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CBD5E1",
        "legend.fontsize": 8.5,
        "savefig.dpi": 300,
        "savefig.facecolor": "white",
    })


def plot_pass_rates(verdict: dict, out_dir: Path) -> Path:
    cols = verdict["collections"]
    order = [
        ("bbbc038_train", "BBBC038v1 Train\n(Fluorescence + H&E, CC0)"),
        ("bbbc039", "BBBC039v1 U2OS\n(16-bit Hoechst TIFF, CC0)"),
        ("ome_tiff_2016_06", "OME 2016-06\n(4D/3D/2D OME-TIFF, CC-BY)"),
        ("bbbc038_test", "BBBC038v1 Test\n(Multi-Modal PNG, CC0)"),
        ("nih_imagej", "NIH ImageJ Library\n(Blot/Gel/5D/Colony, PD)"),
        ("bbbc008", "BBBC008v1 HT29\n(Multi-Ch TIFF, CC0)"),
        ("openslide_aperio", "OpenSlide Aperio .svs\n(JPEG & J2K 33003, CC0)"),
        ("skimage_ihc", "scikit-image IHC\n(H-DAB PNG/TIFF, CC0)"),
    ]
    labels = []
    pass_rates = []
    counts_text = []
    file_counts = []
    for key, label in order:
        if key not in cols:
            continue
        c = cols[key]
        labels.append(label)
        pass_rates.append(c["quant_pass_rate_pct"])
        counts_text.append(f"{c['quant_ok']}/{c['files']} ({c['quant_pass_rate_pct']:.1f}%)")
        file_counts.append(c["files"])

    # Add Web Studio stratified batch bar
    web = verdict.get("web_studio_stratified_batch", {})
    if web and not web.get("skipped") and web.get("tested", 0) > 0:
        labels.append("Web Studio Stratified\n(Chrome WebGPU/WASM)")
        pass_rates.append(web["pass_rate_pct"])
        counts_text.append(f"{web['passed']}/{web['tested']} ({web['pass_rate_pct']:.1f}%)")
        file_counts.append(web["tested"])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.5, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    y = np.arange(len(labels))
    bar_colors = [TEAL if r >= 99.9 else (BLUE if r >= 95.0 else ORANGE) for r in pass_rates]

    ax1.barh(y, pass_rates, color=bar_colors, height=0.62, edgecolor="none", zorder=3)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 126)
    ax1.set_xlabel("End-to-End Quantification / Decode Pass Rate (%)")
    ax1.set_title("A. Pass Rate by Public Collection (Zero Crashes / Zero NaNs)", loc="left", pad=10)
    ax1.axvline(100.0, color=MUTED, linestyle=":", linewidth=0.9, zorder=2)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", visible=False)
    for yi, rate, txt in zip(y, pass_rates, counts_text):
        ax1.text(rate + 1.8, yi, txt, va="center", ha="left", fontsize=8.4, color=SLATE, fontweight="bold")

    # Panel B: File count breakdown by format (horizontal bar)
    fmt_counts = verdict["totals"]["format_breakdown"]
    fmt_names_map = {
        "png": "PNG (8/16-bit)",
        "tiff": "TIFF / BigTIFF",
        "ome_tiff": "OME-TIFF (2016-06)",
        "jpeg": "JPEG (Brightfield/Lab)",
        "image_j_tiff": "ImageJ Hyperstack TIFF",
        "gif": "GIF (Blot / Benchmark)",
        "aperio_svs": "Aperio .svs (JPEG & J2K)",
    }
    fmt_items = sorted(fmt_counts.items(), key=lambda kv: kv[1], reverse=True)
    flabels = [fmt_names_map.get(k, k) for k, _ in fmt_items]
    fvals = [v for _, v in fmt_items]
    fy = np.arange(len(flabels))
    fcolors = [BLUE, TEAL, SKY, ORANGE, PURPLE, VERMILION, SLATE][: len(flabels)]

    ax2.barh(fy, fvals, color=fcolors, height=0.58, zorder=3)
    ax2.set_yticks(fy)
    ax2.set_yticklabels(flabels)
    ax2.invert_yaxis()
    ax2.set_xscale("log")
    ax2.set_xlim(1, max(fvals) * 4.5)
    ax2.set_xlabel("Verified Real Public Files (log scale)")
    ax2.set_title("B. Format Coverage (1,088 Unique Public Files)", loc="left", pad=10)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", visible=False)
    for yi, val in zip(fy, fvals):
        ax2.text(val * 1.15, yi, f"{val:,}", va="center", ha="left", fontsize=8.6, color=SLATE, fontweight="bold")

    totals = verdict["totals"]
    fig.suptitle(
        f"Pixelogy Public Bio-Imaging Benchmark: {totals['unique_files']:,} Real License-Cleared Files "
        f"({totals['quant_pass_rate_pct']:.2f}% Quantify PASS, {totals['panics_or_crashes']} Crashes, "
        f"{totals['nan_or_inf_outputs']} NaNs)",
        fontsize=12,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = out_dir / "public-dataset-pass-rates.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_gt_accuracy(verdict: dict, records: list[dict], out_dir: Path) -> Path:
    b39 = [
        (r["gt_nuclei"], r["pred_nuclei"])
        for r in records
        if r["collection"] == "bbbc039" and r["quant_ok"] and r.get("gt_nuclei") and r.get("pred_nuclei") is not None
    ]
    b38_fluo = [
        (r["gt_nuclei"], r["pred_nuclei"])
        for r in records
        if r["collection"] == "bbbc038_train" and r["mode"] == "segment" and r["quant_ok"] and r.get("gt_nuclei") and r.get("pred_nuclei") is not None
    ]
    b38_hist = [
        (r["gt_nuclei"], r["pred_nuclei"])
        for r in records
        if r["collection"] == "bbbc038_train" and r["mode"] == "histology" and r["quant_ok"] and r.get("gt_nuclei") and r.get("pred_nuclei") is not None
    ]

    acc39 = verdict["ground_truth_accuracy"]["bbbc039_200_hoechst_16bit"]
    acc38_f = verdict["ground_truth_accuracy"]["bbbc038_train_fluorescence"]
    acc38_h = verdict["ground_truth_accuracy"]["bbbc038_train_histology"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 5.0))

    # Panel A: BBBC039 16-bit Hoechst scatter
    gt39 = np.array([p[0] for p in b39])
    pr39 = np.array([p[1] for p in b39])
    lim39 = max(gt39.max(), pr39.max()) * 1.08
    xs = np.linspace(0, lim39, 100)
    ax1.fill_between(xs, xs * 0.85, xs * 1.15, color=SKY, alpha=0.18, label="±15% band")
    ax1.plot([0, lim39], [0, lim39], color=SLATE, linestyle="--", linewidth=1.1, label="Identity (y = x)")
    ax1.scatter(gt39, pr39, s=26, color=BLUE, alpha=0.78, edgecolors="white", linewidths=0.35, zorder=4)
    ax1.set_xlim(0, lim39)
    ax1.set_ylim(0, lim39)
    ax1.set_xlabel("Human-Annotated Ground Truth Nuclei (Broad BBBC039)")
    ax1.set_ylabel("Pixelogy Predicted Nuclei (Pure-Rust Watershed)")
    ax1.set_title("A. Broad BBBC039v1 — 16-bit Hoechst Fluorescence", loc="left", pad=10)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    box39 = (
        f"n = {acc39['n']} fields ({acc39['gt_total_nuclei']:,} GT nuclei)\n"
        f"Pearson r = {acc39['pearson_r']:.4f}  (R² = {acc39['r_squared']:.4f})\n"
        f"MAE = {acc39['mae_nuclei']:.2f} nuclei\n"
        f"Median rel. error = {acc39['median_rel_error_pct']:.2f}%\n"
        f"Within ±15%: {acc39['pct_within_15pct']:.1f}%  |  ±25%: {acc39['pct_within_25pct']:.1f}%"
    )
    ax1.text(
        0.04, 0.96, box39, transform=ax1.transAxes, va="top", ha="left", fontsize=8.4,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "linewidth": 0.8},
    )
    ax1.legend(loc="lower right")

    # Panel B: BBBC038 670 diverse images (Fluorescence vs Histology)
    gt38f = np.array([p[0] for p in b38_fluo])
    pr38f = np.array([p[1] for p in b38_fluo])
    gt38h = np.array([p[0] for p in b38_hist])
    pr38h = np.array([p[1] for p in b38_hist])
    lim38 = min(380, max(gt38f.max(), pr38f.max(), gt38h.max(), pr38h.max()) * 1.06)
    xs2 = np.linspace(0, lim38, 100)
    ax2.fill_between(xs2, xs2 * 0.75, xs2 * 1.25, color=TEAL, alpha=0.12, label="±25% band")
    ax2.plot([0, lim38], [0, lim38], color=SLATE, linestyle="--", linewidth=1.1, label="Identity (y = x)")
    ax2.scatter(
        np.clip(gt38f, 0, lim38), np.clip(pr38f, 0, lim38),
        s=18, color=TEAL, alpha=0.65, edgecolors="none", zorder=4,
        label=f"Fluorescence (n={acc38_f['n']}, r={acc38_f['pearson_r']:.3f})",
    )
    ax2.scatter(
        np.clip(gt38h, 0, lim38), np.clip(pr38h, 0, lim38),
        s=22, color=VERMILION, alpha=0.68, marker="^", edgecolors="none", zorder=4,
        label=f"H&E / Brightfield (n={acc38_h['n']}, r={acc38_h['pearson_r']:.3f})",
    )
    ax2.set_xlim(0, lim38)
    ax2.set_ylim(0, lim38)
    ax2.set_xlabel("Human-Annotated Ground Truth Nuclei (Broad BBBC038)")
    ax2.set_ylabel("Pixelogy Predicted Nuclei (Pure-Rust Classical)")
    ax2.set_title("B. Broad BBBC038v1 — 670 Multi-Modal Wet-Lab Images", loc="left", pad=10)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    box38 = (
        f"Fluorescence (n={acc38_f['n']}): r = {acc38_f['pearson_r']:.4f}, MAE = {acc38_f['mae_nuclei']:.2f}\n"
        f"  Med. rel. err = {acc38_f['median_rel_error_pct']:.2f}%  |  ±25%: {acc38_f['pct_within_25pct']:.1f}%\n"
        f"Histology H&E (n={acc38_h['n']}): r = {acc38_h['pearson_r']:.4f}, MAE = {acc38_h['mae_nuclei']:.2f}\n"
        f"Combined (n=670): r = {verdict['ground_truth_accuracy']['bbbc038_train_all']['pearson_r']:.4f}, "
        f"Med. err = {verdict['ground_truth_accuracy']['bbbc038_train_all']['median_rel_error_pct']:.1f}%"
    )
    ax2.text(
        0.04, 0.96, box38, transform=ax2.transAxes, va="top", ha="left", fontsize=8.1,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "linewidth": 0.8},
    )
    ax2.legend(loc="lower right", fontsize=8.0)

    fig.suptitle(
        "Ground-Truth Nuclear Count Accuracy Without Deep Learning (Pure-Rust Deterministic Engine)",
        fontsize=12,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = out_dir / "ground-truth-nuclei-accuracy.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_latency_and_od(verdict: dict, records: list[dict], out_dir: Path) -> Path:
    sn_ms = [r["sniff_ms"] for r in records if r["sniff_ms"] > 0]
    q_ms = [r["quant_ms"] for r in records if r["quant_ok"] and r["quant_ms"] > 0]
    au_ms = [r["audit_ms"] for r in records if r["audit_ok"] and r["audit_ms"] > 0]
    rmses = [r["histology_rmse"] for r in records if r.get("histology_rmse") is not None]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.7))

    # Panel A: Latency CDF / Boxplot on log scale
    data_list = [sn_ms, au_ms, q_ms]
    stage_labels = ["Sniff\n(Magic + Header)", "Reviewer #2\n11-Rule Audit", "Quantify\n(Full Rust Engine)"]
    colors = [SKY, ORANGE, BLUE]

    bp = ax1.boxplot(
        data_list,
        positions=[0, 1, 2],
        widths=0.46,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#0F172A", "linewidth": 1.8},
        whiskerprops={"color": SLATE, "linewidth": 1.0},
        capprops={"color": SLATE, "linewidth": 1.0},
    )
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
        patch.set_edgecolor(SLATE)

    # Overlay jittered subsampled points
    rng = np.random.default_rng(42)
    for idx, vals in enumerate(data_list):
        sub = vals if len(vals) <= 220 else rng.choice(vals, size=220, replace=False)
        jitter = rng.normal(0, 0.06, size=len(sub))
        ax1.scatter(idx + jitter, sub, s=7, color=SLATE, alpha=0.20, edgecolors="none", zorder=2)

    lat = verdict["latency_ms"]
    for idx, key in enumerate(["sniff", "audit", "quantify"]):
        p50 = lat[key]["p50"]
        p95 = lat[key]["p95"]
        ax1.text(
            idx, p95 * 1.35, f"p50: {p50:.1f} ms\np95: {p95:.0f} ms",
            ha="center", va="bottom", fontsize=8.2, color=SLATE, fontweight="bold",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#CBD5E1", "alpha": 0.92},
        )

    ax1.set_xticks([0, 1, 2])
    ax1.set_xticklabels(stage_labels)
    ax1.set_yscale("log")
    ax1.set_ylim(1.5, max(q_ms) * 3.5)
    ax1.set_ylabel("Per-File Wall Latency (ms, log scale)")
    ax1.set_title(
        f"A. CLI Latency Across {verdict['totals']['unique_files']:,} Files ({verdict['throughput_files_per_sec']:.1f} files/s)",
        loc="left",
        pad=10,
    )
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Ruifrok-Johnston Histology OD reconstruction RMSE histogram
    ax2.hist(rmses, bins=24, color=PURPLE, alpha=0.80, edgecolor="white", linewidth=0.6, zorder=3)
    hsum = verdict["histology_od_summary"]
    p50_r = hsum["rmse_p50"]
    p95_r = hsum["rmse_p95"]
    ax2.axvline(p50_r, color=SLATE, linestyle="--", linewidth=1.3, label=f"Median RMSE = {p50_r:.4f}")
    ax2.axvline(p95_r, color=VERMILION, linestyle=":", linewidth=1.4, label=f"p95 RMSE = {p95_r:.4f}")
    ax2.set_xlabel("Beer–Lambert Stain Unmixing Reconstruction RMSE (OD units)")
    ax2.set_ylabel("Number of Brightfield / Histology Images")
    ax2.set_title(
        f"B. Ruifrok–Johnston OD Deconvolution Fidelity (n = {hsum['n_images']} slides/ROIs)",
        loc="left",
        pad=10,
    )
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right")

    fig.suptitle(
        "Pixelogy Runtime Performance & Brightfield Color Deconvolution Fidelity",
        fontsize=12,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = out_dir / "latency-and-histology-od.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Plot Pixelogy 1,088-file public benchmark figures")
    ap.add_argument("--verdict", type=Path, default=DEFAULT_VERDICT)
    ap.add_argument("--jsonl", type=Path, default=DEFAULT_JSONL)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    apply_paper_style()
    verdict = json.loads(args.verdict.read_text())
    records = [json.loads(line) for line in args.jsonl.read_text().splitlines() if line.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    p1 = plot_pass_rates(verdict, args.out_dir)
    p2 = plot_gt_accuracy(verdict, records, args.out_dir)
    p3 = plot_latency_and_od(verdict, records, args.out_dir)
    print(f"Generated 3 figures:\n  - {p1}\n  - {p2}\n  - {p3}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
