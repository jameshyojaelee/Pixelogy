#!/usr/bin/env python3
"""Generate publication-grade, minimal-text benchmark figures for Pixelogy.

Reads every numeric measurement from `docs/benchmarks/audited_benchmark_data.json`.
Exports 300 DPI PNGs into `docs/benchmarks/`:
  - pixelogy-accuracy-benchmarks.png
  - pixelogy-forensics-and-speed.png

Visual style: clean white editorial palette, Okabe-Ito-derived royal blue hero accent,
lowercase bold sans-serif panel labels without boxes, minimal text, direct data labels,
and automated pixel-level text-overlap / clipping / minimum-font checks.

Usage:
  python3 scripts/generate_benchmark_figures.py [--data PATH] [--out-dir PATH]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# Colorblind-safe clean editorial palette
HERO_BLUE = "#0057E7"
HERO_BLUE_DARK = "#003EB3"
HERO_BLUE_TINT = "#EFF6FF"
HERO_TEAL = "#009E73"
HERO_TEAL_DARK = "#007A59"
HERO_TEAL_TINT = "#ECFDF5"
BEFORE_ROSE = "#D94862"
BEFORE_TINT = "#FFF1F2"
COMP_VIOLET = "#7C3AED"
COMP_AMBER = "#D97706"
COMP_SLATE = "#64748B"
COMP_DARK = "#334155"
REF_LIGHT = "#CBD5E1"
REF_MID = "#94A3B8"
INK = "#0F172A"
MUTED = "#475569"
GRID = "#EEF2F6"
BAND = "#F8FAFC"

MIN_FONT_PT = 9.0


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica Neue", "DejaVu Sans"],
        "font.weight": "normal",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.85,
        "axes.titleweight": "bold",
        "axes.labelweight": "normal",
        "axes.labelsize": 10.0,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "savefig.dpi": 300,
    })


def clean_axes(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(length=3.2, width=0.8, color="#CBD5E1")
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.6, linestyle="-", zorder=0)
        ax.set_axisbelow(True)


def panel_label(ax: plt.Axes, letter: str, title: str, y_pt: float = 10.0, x_shift: float = 0.0) -> None:
    """Lowercase bold panel letter without box, followed by a concise title."""
    ax.annotate(
        letter.lower(),
        xy=(0.0, 1.0), xycoords="axes fraction",
        xytext=(x_shift, y_pt), textcoords="offset points",
        fontsize=15.0, fontweight="bold", color=INK, ha="left", va="bottom",
        annotation_clip=False,
    )
    ax.annotate(
        title,
        xy=(0.0, 1.0), xycoords="axes fraction",
        xytext=(x_shift + 17.5, y_pt + 0.8), textcoords="offset points",
        fontsize=12.0, fontweight="bold", color=INK, ha="left", va="bottom",
        annotation_clip=False,
    )


def all_axes(fig: plt.Figure) -> list[plt.Axes]:
    out: list[plt.Axes] = []
    stack = list(fig.axes)
    while stack:
        ax = stack.pop(0)
        if ax not in out:
            out.append(ax)
            stack.extend(ax.child_axes)
    return out


def assert_min_font(fig: plt.Figure, fig_name: str) -> None:
    from matplotlib.text import Text

    small = {
        f"'{t.get_text()[:40]}' ({t.get_fontsize():.1f} pt)"
        for t in fig.findobj(Text)
        if t.get_visible() and t.get_text().strip() and t.get_fontsize() < MIN_FONT_PT - 1e-6
    }
    if small:
        raise RuntimeError(f"[{fig_name}] Text below {MIN_FONT_PT} pt: " + ", ".join(sorted(small)))


def assert_no_text_overlaps(fig: plt.Figure, fig_name: str, pad_px: float = 1.0) -> None:
    from matplotlib.text import Text

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_w, fig_h = fig.canvas.get_width_height()

    items: list[tuple[str, matplotlib.transforms.Bbox]] = []

    def extent(t: Text) -> matplotlib.transforms.Bbox:
        patch = t.get_bbox_patch()
        return patch.get_window_extent(renderer) if patch is not None else Text.get_window_extent(t, renderer=renderer)

    for t in fig.texts:
        if not t.get_visible() or not t.get_text().strip():
            continue
        bb = extent(t)
        if bb.width <= 0 or bb.height <= 0:
            continue
        if bb.x0 < -2 or bb.x1 > fig_w + 2 or bb.y0 < -2 or bb.y1 > fig_h + 2:
            raise RuntimeError(f"[{fig_name}] Clipped figure text: '{t.get_text().strip()[:45]}' {bb.bounds} vs {(fig_w, fig_h)}")
        items.append((f"fig:{t.get_text().strip()[:36]}", bb))

    for leg in fig.legends:
        if leg.get_visible():
            bb = leg.get_window_extent(renderer=renderer)
            items.append(("fig_legend", bb))

    for ai, ax in enumerate(all_axes(fig)):
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        for t in list(ax.texts) + [ax.xaxis.label, ax.yaxis.label, ax.title]:
            if not t.get_visible() or not t.get_text().strip():
                continue
            bb = extent(t)
            if bb.width <= 0 or bb.height <= 0:
                continue
            if bb.x0 < -2 or bb.x1 > fig_w + 2 or bb.y0 < -2 or bb.y1 > fig_h + 2:
                raise RuntimeError(f"[{fig_name}] Clipped ax[{ai}] text: '{t.get_text().strip()[:45]}' {bb.bounds} vs {(fig_w, fig_h)}")
            items.append((f"ax{ai}:{t.get_text().strip()[:34]}", bb))
        if ax.axison:
            for tl, val in zip(ax.get_xticklabels(), ax.get_xticks()):
                if not tl.get_visible() or not tl.get_text().strip():
                    continue
                if val < min(xlim) - 1e-9 or val > max(xlim) + 1e-9:
                    continue
                bb = Text.get_window_extent(tl, renderer=renderer)
                if bb.width > 0 and bb.height > 0:
                    if bb.x0 < -2 or bb.x1 > fig_w + 2 or bb.y0 < -2 or bb.y1 > fig_h + 2:
                        raise RuntimeError(f"[{fig_name}] Clipped tick in ax[{ai}]: '{tl.get_text().strip()[:34]}'")
                    items.append((f"ax{ai}_xtick:{tl.get_text().strip()[:24]}", bb))
            for tl, val in zip(ax.get_yticklabels(), ax.get_yticks()):
                if not tl.get_visible() or not tl.get_text().strip():
                    continue
                if val < min(ylim) - 1e-9 or val > max(ylim) + 1e-9:
                    continue
                bb = Text.get_window_extent(tl, renderer=renderer)
                if bb.width > 0 and bb.height > 0:
                    if bb.x0 < -2 or bb.x1 > fig_w + 2 or bb.y0 < -2 or bb.y1 > fig_h + 2:
                        raise RuntimeError(f"[{fig_name}] Clipped tick in ax[{ai}]: '{tl.get_text().strip()[:34]}'")
                    items.append((f"ax{ai}_ytick:{tl.get_text().strip()[:24]}", bb))
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            bb = leg.get_window_extent(renderer=renderer)
            if bb.width > 0 and bb.height > 0:
                items.append((f"ax{ai}_legend", bb))

    collisions: list[str] = []
    for i in range(len(items)):
        n1, b1 = items[i]
        for j in range(i + 1, len(items)):
            n2, b2 = items[j]
            ix = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
            iy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
            if ix > pad_px and iy > pad_px:
                collisions.append(f"'{n1}' vs '{n2}' ({ix:.1f}x{iy:.1f} px)")
    if collisions:
        raise RuntimeError(f"[{fig_name}] {len(collisions)} text overlap(s):\n  " + "\n  ".join(collisions[:15]))


def finish_figure(fig: plt.Figure, out_path: Path) -> None:
    assert_no_text_overlaps(fig, out_path.stem)
    assert_min_font(fig, out_path.stem)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Wrote {out_path}")


def _fmt_score(v: float) -> str:
    return f"{v:.3f}" if v < 0.995 else f"{v:.3f}"


def plot_accuracy_benchmarks(data: dict[str, Any], out_path: Path) -> None:
    """Figure 1: 2D/3D nuclear segmentation & IHC pathology accuracy (Panels a, b)."""
    fig = plt.figure(figsize=(14.4, 5.95))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        width_ratios=[1.22, 1.0],
        height_ratios=[1.08, 0.92],
        left=0.175, right=0.975, top=0.80, bottom=0.145,
        wspace=0.34, hspace=0.56,
    )

    # Panel a (spans both rows on the left): Dumbbell / comparison across nuclear + 3D cohorts
    ax_a = fig.add_subplot(gs[:, 0])
    clean_axes(ax_a, grid_axis="x")
    panel_label(ax_a, "a", "Nuclear and 3D segmentation accuracy", y_pt=12.0, x_shift=-152.0)

    seg_rows: list[dict[str, Any]] = data["segmentation_rows"]
    n_seg = len(seg_rows)
    y_pos = np.arange(n_seg)[::-1]

    for i, row in enumerate(seg_rows):
        y = y_pos[i]
        if i % 2 == 0:
            ax_a.axhspan(y - 0.46, y + 0.46, color=BAND, zorder=0)

        before = row.get("before")
        after = row["after"]
        if before is not None:
            ax_a.annotate(
                "", xy=(after, y), xytext=(before, y),
                arrowprops=dict(arrowstyle="-|>", color=HERO_BLUE, lw=2.0, mutation_scale=11, shrinkA=6, shrinkB=6.5),
                zorder=2,
            )
            ax_a.scatter([before], [y], s=58, facecolor="#FFFFFF", edgecolor=BEFORE_ROSE, linewidth=1.8, zorder=3)

        # Published comparator markers (if present)
        for comp in row.get("comparators", []):
            marker = comp.get("marker", "D")
            color = comp.get("color", COMP_SLATE)
            ax_a.scatter([comp["value"]], [y], s=50, marker=marker, facecolor=color, edgecolor="#FFFFFF", linewidth=0.7, zorder=4)
            va_off = comp.get("label_dy", -0.27)
            va = "top" if va_off < 0 else "bottom"
            lx = comp["value"] + comp.get("label_dx", 0.0)
            ha = comp.get("label_ha", "center")
            ax_a.text(lx, y + va_off, f"{comp['short']} {comp['value']:.2f}", fontsize=9.0, color=color, ha=ha, va=va, fontweight="bold")

        ax_a.scatter([after], [y], s=82, facecolor=HERO_BLUE, edgecolor="#FFFFFF", linewidth=1.0, zorder=5)

        # Direct value labels with collision avoidance via offsets
        after_dx = row.get("after_dx", 0.020)
        after_ha = row.get("after_ha", "left")
        after_dy = row.get("after_dy", 0.0)
        after_va = row.get("after_va", "center")
        ax_a.text(
            after + after_dx, y + after_dy, row.get("after_label", f"{after:.3f}"),
            fontsize=9.6, fontweight="bold", color=HERO_BLUE_DARK, ha=after_ha, va=after_va, zorder=6,
        )
        if before is not None:
            b_dx = row.get("before_dx", -0.020)
            b_ha = row.get("before_ha", "right")
            b_dy = row.get("before_dy", 0.0)
            b_va = row.get("before_va", "center")
            ax_a.text(
                before + b_dx, y + b_dy, row.get("before_label", f"{before:.3f}"),
                fontsize=9.2, color=BEFORE_ROSE, ha=b_ha, va=b_va, zorder=6,
            )
        if row.get("row_note"):
            rn = row["row_note"]
            ax_a.text(
                rn["x"], y + rn.get("dy", 0.0), rn["text"],
                fontsize=9.0, color=rn.get("color", MUTED), ha=rn.get("ha", "left"), va="center", zorder=6,
            )

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([r["label"] for r in seg_rows], color=INK, fontsize=9.6)
    ax_a.set_xlim(0.0, 1.13)
    ax_a.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_ylim(-0.62, n_seg - 0.38)
    ax_a.set_xlabel("Score (higher is better)", labelpad=6)

    # Compact legend strip above ax_a / figure top
    legend_handles = [
        plt.Line2D([0], [0], marker="o", linestyle="None", markersize=8.5, markerfacecolor=HERO_BLUE, markeredgecolor="#FFFFFF", label="Pixelogy (new)"),
        plt.Line2D([0], [0], marker="o", linestyle="None", markersize=7.5, markerfacecolor="#FFFFFF", markeredgecolor=BEFORE_ROSE, markeredgewidth=1.7, label="Pixelogy (v0.2.4 / prev)"),
        plt.Line2D([0], [0], marker="D", linestyle="None", markersize=6.8, markerfacecolor=COMP_AMBER, markeredgecolor="#FFFFFF", label="StarDist*"),
        plt.Line2D([0], [0], marker="s", linestyle="None", markersize=6.8, markerfacecolor=COMP_VIOLET, markeredgecolor="#FFFFFF", label="Cellpose-SAM*"),
        plt.Line2D([0], [0], marker="^", linestyle="None", markersize=7.2, markerfacecolor=COMP_SLATE, markeredgecolor="#FFFFFF", label="QuPath / skimage"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.50, 0.965),
        ncol=5, frameon=False, fontsize=9.5, handletextpad=0.35, columnspacing=1.55,
    )

    # Panel b (top-right): DeepLIIF Ki-67 index MAE (pp, lower is better)
    ax_b = fig.add_subplot(gs[0, 1])
    clean_axes(ax_b, grid_axis="x")
    panel_label(ax_b, "b", "Ki-67 IHC error (MAE, lower is better)", y_pt=10.0, x_shift=-120.0)

    ki67_rows: list[dict[str, Any]] = data["ki67_mae_rows"]
    yk = np.arange(len(ki67_rows))[::-1]
    colors_k = [r["color"] for r in ki67_rows]
    vals_k = [r["mae_pp"] for r in ki67_rows]
    ax_b.barh(yk, vals_k, height=0.62, color=colors_k, edgecolor="none", zorder=3)
    for y, r in zip(yk, ki67_rows):
        txt = f"{r['mae_pp']:.1f} pp" + (f"  ({r['note']})" if r.get("note") else "")
        ax_b.text(r["mae_pp"] + 1.3, y, txt, va="center", ha="left", fontsize=9.2, fontweight="bold" if r.get("hero") else "normal", color=HERO_BLUE_DARK if r.get("hero") else (BEFORE_ROSE if r.get("before") else MUTED))

    ax_b.set_yticks(yk)
    ax_b.set_yticklabels([r["label"] for r in ki67_rows], color=INK, fontsize=9.3)
    ax_b.set_xlim(0, data.get("ki67_xlim", 104))
    ax_b.set_xticks([0, 20, 40, 60, 80, 100])
    ax_b.set_xlabel("Mean absolute error (% points)", labelpad=4)
    ax_b.set_ylim(-0.58, len(ki67_rows) - 0.42)

    # Panel c (bottom-right): ADEL HER2 418-slide grading metrics (v0.2.4 / prev vs new)
    ax_c = fig.add_subplot(gs[1, 1])
    clean_axes(ax_c, grid_axis="y")
    panel_label(ax_c, "c", "HER2 grading (n = 418 slides, RUO)", y_pt=10.0, x_shift=-120.0)

    her2 = data["her2_metrics"]
    cats = [m["label"] for m in her2]
    b_vals = [m["before"] for m in her2]
    a_vals = [m["after"] for m in her2]
    xc = np.arange(len(cats))
    w = 0.34
    ax_c.bar(xc - w / 2, b_vals, width=w, color=REF_LIGHT, edgecolor=BEFORE_ROSE, linewidth=1.1, label="Previous", zorder=3)
    ax_c.bar(xc + w / 2, a_vals, width=w, color=HERO_BLUE, edgecolor="none", label="New", zorder=3)
    for x, bv, av in zip(xc, b_vals, a_vals):
        ax_c.text(x - w / 2, bv + 0.024, f"{bv:.3f}", ha="center", va="bottom", fontsize=9.0, color=BEFORE_ROSE)
        ax_c.text(x + w / 2, av + 0.024, f"{av:.3f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=HERO_BLUE_DARK)

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(cats, color=INK, fontsize=9.4)
    ax_c.set_ylim(0, 1.03)
    ax_c.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_c.set_ylabel("Score (0-1)", labelpad=4)

    if data.get("footnote_accuracy"):
        footnote = data["footnote_accuracy"]
    else:
        footnote = "*External comparator values from independent public-benchmark reports on matching tasks; all other measurements run on identical local cohorts. Histology modules are RUO."
    fig.text(
        0.026, 0.024, footnote,
        fontsize=9.0, color=MUTED, ha="left", va="bottom",
    )
    finish_figure(fig, out_path)


def plot_forensics_and_speed(data: dict[str, Any], out_path: Path) -> None:
    """Figure 2: Manuscript forensics (FPR + recall) and single-thread CPU speed / memory (Panels a, b)."""
    fig = plt.figure(figsize=(14.4, 5.85))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        width_ratios=[1.08, 1.12],
        height_ratios=[1.0, 1.0],
        left=0.175, right=0.975, top=0.80, bottom=0.145,
        wspace=0.36, hspace=0.58,
    )

    # Panel a (top-left): Clean-figure false-positive rate (%, lower is better)
    ax_a = fig.add_subplot(gs[0, 0])
    clean_axes(ax_a, grid_axis="x")
    panel_label(ax_a, "a", "Clean-figure false alarms (lower is better)", y_pt=10.0, x_shift=-146.0)

    fpr_rows = data["forensics_fpr_rows"]
    yf = np.arange(len(fpr_rows))[::-1]
    h = 0.34
    for i, r in enumerate(fpr_rows):
        y = yf[i]
        ax_a.barh(y + h / 2, r["before_pct"], height=h, color=BEFORE_ROSE, alpha=0.88, zorder=3)
        ax_a.barh(y - h / 2, max(r["after_pct"], 0.6), height=h, color=HERO_BLUE, zorder=3)
        ax_a.text(r["before_pct"] + 1.8, y + h / 2, f"{r['before_pct']:.0f}%", va="center", ha="left", fontsize=9.0, color=BEFORE_ROSE)
        lbl_a = "0.0%" if r["after_pct"] == 0 else f"{r['after_pct']:.1f}%"
        ax_a.text(max(r["after_pct"], 0.6) + 1.8, y - h / 2, lbl_a, va="center", ha="left", fontsize=9.2, fontweight="bold", color=HERO_BLUE_DARK)
    ax_a.set_yticks(yf)
    ax_a.set_yticklabels([r["label"] for r in fpr_rows], color=INK, fontsize=9.3)
    ax_a.set_xlim(0, 118)
    ax_a.set_xticks([0, 25, 50, 75, 100])
    ax_a.set_xlabel("False-positive rate (%)", labelpad=4)
    ax_a.set_ylim(-0.55, len(fpr_rows) - 0.45)

    # Panel b (bottom-left): Duplicate / splice recall (%, higher is better)
    ax_b = fig.add_subplot(gs[1, 0])
    clean_axes(ax_b, grid_axis="x")
    panel_label(ax_b, "b", "Duplicate and splice recall (higher is better)", y_pt=10.0, x_shift=-146.0)

    rec_rows = data["forensics_recall_rows"]
    yr = np.arange(len(rec_rows))[::-1]
    for i, r in enumerate(rec_rows):
        y = yr[i]
        ax_b.barh(y + h / 2, r["before_pct"], height=h, color=BEFORE_ROSE, alpha=0.88, zorder=3)
        ax_b.barh(y - h / 2, r["after_pct"], height=h, color=HERO_BLUE, zorder=3)
        ax_b.text(r["before_pct"] + 1.6, y + h / 2, f"{r['before_pct']:.1f}%", va="center", ha="left", fontsize=9.0, color=BEFORE_ROSE)
        ax_b.text(r["after_pct"] + 1.6, y - h / 2, f"{r['after_pct']:.1f}%", va="center", ha="left", fontsize=9.2, fontweight="bold", color=HERO_BLUE_DARK)
    ax_b.set_yticks(yr)
    ax_b.set_yticklabels([r["label"] for r in rec_rows], color=INK, fontsize=9.3)
    ax_b.set_xlim(0, 118)
    ax_b.set_xticks([0, 25, 50, 75, 100])
    ax_b.set_xlabel("Recall (%)", labelpad=4)
    ax_b.set_ylim(-0.55, len(rec_rows) - 0.45)

    # Panel c (spans right column): Single-thread CPU latency (log scale, lower is better)
    ax_c = fig.add_subplot(gs[:, 1])
    clean_axes(ax_c, grid_axis="x")
    panel_label(ax_c, "c", "Single-thread CPU latency (log scale)", y_pt=12.0, x_shift=-108.0)

    speed_rows = data["speed_rows"]
    ys = np.arange(len(speed_rows))[::-1]
    bar_h = 0.60
    for i, r in enumerate(speed_rows):
        y = ys[i]
        if r.get("group_gap_above"):
            ax_c.axhline(y + 0.52, color=REF_LIGHT, linewidth=0.8, linestyle="--", zorder=1)
        ax_c.barh(y, r["seconds"], height=bar_h, color=r["color"], edgecolor="none", zorder=3)
        val_str = f"{r['seconds'] * 1000:.0f} ms" if r["seconds"] < 1.0 else f"{r['seconds']:.2f} s"
        if r.get("note"):
            val_str += f"  ({r['note']})"
        elif r.get("rss_gb") is not None:
            val_str += f"  ({r['rss_gb']:.2f} GB RAM)"
        ax_c.text(
            r["seconds"] * 1.18, y, val_str,
            va="center", ha="left", fontsize=9.1,
            fontweight="bold" if r.get("hero") else "normal",
            color=HERO_BLUE_DARK if r.get("hero") else MUTED,
        )

    ax_c.set_xscale("log")
    ax_c.set_yticks(ys)
    ax_c.set_yticklabels([r["label"] for r in speed_rows], color=INK, fontsize=9.3)
    ax_c.set_xlim(0.01, data.get("speed_xmax", 400.0))
    ax_c.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:g} s" if x >= 1 else f"{int(round(x * 1000))} ms"))
    ax_c.set_xticks([0.01, 0.1, 1.0, 10.0, 100.0])
    ax_c.set_xlabel("Median wall time per image / stack (lower is better)", labelpad=6)
    ax_c.set_ylim(-0.6, len(speed_rows) - 0.4)

    legend_handles = [
        mpatches.Patch(facecolor=HERO_BLUE, label="Pixelogy (new)"),
        mpatches.Patch(facecolor=BEFORE_ROSE, alpha=0.88, label="Pixelogy (previous)"),
        mpatches.Patch(facecolor=COMP_SLATE, label="scikit-image"),
        mpatches.Patch(facecolor=COMP_AMBER, label="StarDist*"),
        mpatches.Patch(facecolor=COMP_VIOLET, label="Cellpose-SAM*"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.50, 0.965),
        ncol=5, frameon=False, fontsize=9.5, handlelength=1.1, columnspacing=1.55,
    )

    footnote_fs = data.get(
        "footnote_forensics_speed",
        "1 CPU thread per run. *StarDist and Cellpose-SAM latencies from independent DSB2018 50-image reports; BBBC024 3D watershed timed head-to-head on identical LZW stacks.",
    )
    fig.text(
        0.026, 0.024, footnote_fs,
        fontsize=9.0, color=MUTED, ha="left", va="bottom",
    )
    finish_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("docs/benchmarks/audited_benchmark_data.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/benchmarks"))
    args = parser.parse_args()

    configure_style()
    data = json.loads(args.data.read_text(encoding="utf-8"))
    plot_accuracy_benchmarks(data, args.out_dir / "pixelogy-accuracy-benchmarks.png")
    plot_forensics_and_speed(data, args.out_dir / "pixelogy-forensics-and-speed.png")


if __name__ == "__main__":
    main()
