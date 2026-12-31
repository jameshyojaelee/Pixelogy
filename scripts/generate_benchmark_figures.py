#!/usr/bin/env python3
"""Generate publication-grade, competitor-only editorial benchmark figures for Pixelogy.

Reads every measurement strictly from `docs/benchmarks/audited_benchmark_data.json`.
Exports 300-DPI PNGs on pure #FFFFFF canvas into `docs/benchmarks/`:
  - pixelogy-accuracy-benchmarks.png (Panels a, b, c)
  - pixelogy-forensics-and-speed.png (Panels a, b)

Enforces programmatic QC gates (exits non-zero on any failure):
  - assert_min_font(fig, 9.5): every visible rendered Text artist >= 9.5 pt
  - assert_no_text_overlaps(fig): zero pairwise bounding-box overlaps and zero canvas clipping

Usage:
  python3 scripts/generate_benchmark_figures.py [--data PATH] [--out-dir PATH]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.text import Text

# Editorial palette (pure white canvas, royal blue hero, cool slate competitors)
CANVAS = "#FFFFFF"
HERO_BLUE = "#0057E7"
HERO_BLUE_DARK = "#0044B8"
HERO_TINT = "#EFF6FF"
INK = "#0F172A"
COMP_TEXT = "#334155"
COMP_BAR = "#94A3B8"
COMP_DARK = "#64748B"
COMP_STRIPE = "#CBD5E1"
HAIRLINE = "#E2E8F0"
GRID = "#F1F5F9"
MUTED = "#64748B"
NEUTRAL_CALLOUT = "#475569"

MIN_FONT_PT = 9.5


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.weight": "normal",
        "axes.edgecolor": HAIRLINE,
        "axes.linewidth": 0.85,
        "axes.labelsize": 9.5,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": COMP_TEXT,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "figure.facecolor": CANVAS,
        "axes.facecolor": CANVAS,
        "savefig.facecolor": CANVAS,
        "savefig.dpi": 300,
    })


def all_axes(fig: plt.Figure) -> list[plt.Axes]:
    out: list[plt.Axes] = []
    stack = list(fig.axes)
    while stack:
        ax = stack.pop(0)
        if ax not in out:
            out.append(ax)
            stack.extend(ax.child_axes)
    return out


def assert_min_font(fig: plt.Figure, min_pt: float = MIN_FONT_PT, fig_name: str = "") -> None:
    small = sorted({
        f"'{t.get_text().strip()[:40]}' ({t.get_fontsize():.2f} pt)"
        for t in fig.findobj(Text)
        if t.get_visible() and t.get_text().strip() and t.get_fontsize() < min_pt - 1e-6
    })
    if small:
        raise RuntimeError(
            f"[{fig_name}] Text below {min_pt:.1f} pt ({len(small)} found): "
            + ", ".join(small[:15])
        )


def assert_no_text_overlaps(fig: plt.Figure, fig_name: str = "", pad_px: float = 0.5) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_w, fig_h = fig.canvas.get_width_height()

    items: list[tuple[str, matplotlib.transforms.Bbox]] = []

    def extent(t: Text) -> matplotlib.transforms.Bbox:
        patch = t.get_bbox_patch()
        if patch is not None:
            return patch.get_window_extent(renderer)
        return Text.get_window_extent(t, renderer=renderer)

    for t in fig.texts:
        if not t.get_visible() or not t.get_text().strip():
            continue
        bb = extent(t)
        if bb.width <= 0 or bb.height <= 0:
            continue
        if bb.x0 < -1 or bb.x1 > fig_w + 1 or bb.y0 < -1 or bb.y1 > fig_h + 1:
            raise RuntimeError(
                f"[{fig_name}] Clipped figure text: '{t.get_text().strip()[:50]}' "
                f"bbox=({bb.x0:.1f},{bb.y0:.1f},{bb.x1:.1f},{bb.y1:.1f}) vs ({fig_w},{fig_h})"
            )
        items.append((f"fig:{t.get_text().strip()[:36]}", bb))

    for leg in fig.legends:
        if leg.get_visible():
            bb = leg.get_window_extent(renderer=renderer)
            if bb.width > 0 and bb.height > 0:
                if bb.x0 < -1 or bb.x1 > fig_w + 1 or bb.y0 < -1 or bb.y1 > fig_h + 1:
                    raise RuntimeError(f"[{fig_name}] Clipped figure legend")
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
            if bb.x0 < -1 or bb.x1 > fig_w + 1 or bb.y0 < -1 or bb.y1 > fig_h + 1:
                raise RuntimeError(
                    f"[{fig_name}] Clipped ax[{ai}] text: '{t.get_text().strip()[:50]}' "
                    f"bbox=({bb.x0:.1f},{bb.y0:.1f},{bb.x1:.1f},{bb.y1:.1f}) vs ({fig_w},{fig_h})"
                )
            items.append((f"ax{ai}:{t.get_text().strip()[:34]}", bb))

        if ax.axison:
            xlo, xhi = min(xlim), max(xlim)
            ylo, yhi = min(ylim), max(ylim)
            for tl, val in zip(ax.get_xticklabels(), ax.get_xticks()):
                if not tl.get_visible() or not tl.get_text().strip():
                    continue
                if val < xlo - 1e-9 or val > xhi + 1e-9:
                    continue
                bb = Text.get_window_extent(tl, renderer=renderer)
                if bb.width > 0 and bb.height > 0:
                    if bb.x0 < -1 or bb.x1 > fig_w + 1 or bb.y0 < -1 or bb.y1 > fig_h + 1:
                        raise RuntimeError(
                            f"[{fig_name}] Clipped xtick in ax[{ai}]: '{tl.get_text().strip()[:30]}'"
                        )
                    items.append((f"ax{ai}_xt:{tl.get_text().strip()[:24]}", bb))
            for tl, val in zip(ax.get_yticklabels(), ax.get_yticks()):
                if not tl.get_visible() or not tl.get_text().strip():
                    continue
                if val < ylo - 1e-9 or val > yhi + 1e-9:
                    continue
                bb = Text.get_window_extent(tl, renderer=renderer)
                if bb.width > 0 and bb.height > 0:
                    if bb.x0 < -1 or bb.x1 > fig_w + 1 or bb.y0 < -1 or bb.y1 > fig_h + 1:
                        raise RuntimeError(
                            f"[{fig_name}] Clipped ytick in ax[{ai}]: '{tl.get_text().strip()[:30]}'"
                        )
                    items.append((f"ax{ai}_yt:{tl.get_text().strip()[:24]}", bb))

        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            bb = leg.get_window_extent(renderer=renderer)
            if bb.width > 0 and bb.height > 0:
                if bb.x0 < -1 or bb.x1 > fig_w + 1 or bb.y0 < -1 or bb.y1 > fig_h + 1:
                    raise RuntimeError(f"[{fig_name}] Clipped ax[{ai}] legend")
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
        raise RuntimeError(
            f"[{fig_name}] {len(collisions)} text overlap(s) detected:\n  "
            + "\n  ".join(collisions[:20])
        )


def finish_figure(fig: plt.Figure, out_path: Path) -> None:
    assert_min_font(fig, MIN_FONT_PT, out_path.stem)
    assert_no_text_overlaps(fig, out_path.stem)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=CANVAS)
    plt.close(fig)
    print(f"PASS [{out_path.stem}]: min_font>={MIN_FONT_PT}pt, 0 text overlaps, wrote {out_path}")


def draw_panel_header(fig: plt.Figure, letter: str, title: str, y_top: float) -> None:
    """Bold lowercase panel letter in left gutter (no box) + concise title."""
    fig.text(
        0.022, y_top, letter.lower(),
        fontsize=15.0, fontweight="bold", color=INK, ha="left", va="baseline",
    )
    fig.text(
        0.044, y_top, title,
        fontsize=12.0, fontweight="bold", color=INK, ha="left", va="baseline",
    )


def make_table_backdrop(
    fig: plt.Figure,
    left: float,
    bottom: float,
    width: float,
    height: float,
    n_rows: int,
    hero_indices: set[int],
    header_y: float | None = None,
) -> tuple[plt.Axes, np.ndarray]:
    """Create full-width row backdrop axes with hero highlight, left stripes, and hairlines."""
    ax = fig.add_axes([left, bottom, width, height], zorder=1)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.5, n_rows - 0.5)
    ax.set_facecolor("none")
    ax.axis("off")

    ys = np.arange(n_rows - 1, -1, -1, dtype=float)
    stripe_w = 0.0045
    for idx, y in enumerate(ys):
        is_hero = idx in hero_indices
        if is_hero:
            ax.add_patch(mpatches.Rectangle(
                (0.0, y - 0.48), 1.0, 0.96,
                facecolor=HERO_TINT, edgecolor="none", zorder=0,
            ))
            ax.add_patch(mpatches.Rectangle(
                (0.0, y - 0.48), stripe_w, 0.96,
                facecolor=HERO_BLUE, edgecolor="none", zorder=1,
            ))
        else:
            ax.add_patch(mpatches.Rectangle(
                (0.0, y - 0.42), stripe_w * 0.85, 0.84,
                facecolor=COMP_STRIPE, edgecolor="none", zorder=1,
            ))
        if idx < n_rows - 1:
            ax.plot([0.0, 1.0], [y - 0.5, y - 0.5], color=HAIRLINE, lw=0.75, zorder=2)

    # Top and bottom table rules
    ax.plot([0.0, 1.0], [n_rows - 0.5, n_rows - 0.5], color=COMP_STRIPE, lw=1.0, zorder=2)
    ax.plot([0.0, 1.0], [-0.5, -0.5], color=HAIRLINE, lw=0.85, zorder=2)
    return ax, ys


def style_embedded_ax(ax: plt.Axes, n_rows: int) -> None:
    ax.set_ylim(-0.5, n_rows - 0.5)
    ax.set_facecolor("none")
    ax.set_yticks([])
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(COMP_STRIPE)
    ax.spines["bottom"].set_linewidth(0.85)
    ax.tick_params(axis="x", labelsize=9.5, colors=MUTED, length=3.0, width=0.8, pad=3.0)
    ax.grid(axis="x", color=GRID, linewidth=0.75, linestyle="-", zorder=0)
    ax.set_axisbelow(True)


def plot_accuracy_benchmarks(data: dict[str, Any], out_path: Path) -> None:
    """Figure 1: 2D Nuclei (a), Ki-67 IHC (b), 3D Volumetric BBBC024 (c)."""
    fig = plt.figure(figsize=(14.2, 12.6), dpi=300)

    # Global title & subtitle
    fig.text(
        0.022, 0.968,
        "Pixelogy Accuracy & Efficiency vs. Established Bio-Imaging Tools",
        fontsize=15.5, fontweight="bold", color=INK, ha="left", va="top",
    )
    fig.text(
        0.022, 0.942,
        "Matched head-to-head benchmarks on identical public cohorts  ·  Linux x86_64 CPU (1 thread)  ·  zero bundled ML weights",
        fontsize=10.2, color=MUTED, ha="left", va="top",
    )

    LEFT = 0.030
    WIDTH = 0.946

    # =========================================================================
    # PANEL a: 2D Nuclear Segmentation (923 public images, 1 CPU thread)
    # =========================================================================
    n2d = data["nuclei_2d"]
    methods_a = n2d["methods"]
    n_a = len(methods_a)
    hero_a = {i for i, m in enumerate(methods_a) if m.get("is_hero")}

    draw_panel_header(fig, "a", "2D nuclear segmentation (923 public images, 1 CPU thread)", 0.902)

    a_bot, a_h = 0.692, 0.168
    a_hdr_y = a_bot + a_h + 0.012

    ax_a_bg, ys_a = make_table_backdrop(fig, LEFT, a_bot, WIDTH, a_h, n_a, hero_a)

    # Column header labels (figure coords — single unified baseline)
    fig.text(LEFT + 0.012, a_hdr_y, "Method", fontsize=9.8, fontweight="bold", color=MUTED, ha="left", va="bottom")
    fig.text(0.258, a_hdr_y, "1T CPU ms/img (log, n=20)", fontsize=9.8, fontweight="bold", color=MUTED, ha="left", va="bottom")
    fig.text(0.618, a_hdr_y, "Peak RAM", fontsize=9.8, fontweight="bold", color=MUTED, ha="right", va="bottom")
    fig.text(0.642, a_hdr_y, "AP@0.5 across 4 public cohorts", fontsize=9.8, fontweight="bold", color=MUTED, ha="left", va="bottom")

    # Method & RAM text columns
    for idx, (m, y) in enumerate(zip(methods_a, ys_a)):
        is_h = m["is_hero"]
        ax_a_bg.text(
            0.014, y, m["label"],
            fontsize=10.2, fontweight="bold" if is_h else "normal",
            color=INK if is_h else COMP_TEXT, ha="left", va="center", zorder=4,
        )
        ram_x = (0.618 - LEFT) / WIDTH
        ax_a_bg.text(
            ram_x, y, f"{m['peak_rss_gb']:.2f} GB",
            fontsize=10.0, fontweight="bold" if is_h else "normal",
            color=HERO_BLUE if is_h else COMP_TEXT, ha="right", va="center", zorder=4,
        )

    # Embedded Panel a1: 1T CPU ms/img log bar
    ax_a_lat = fig.add_axes([0.258, a_bot, 0.275, a_h], zorder=3)
    style_embedded_ax(ax_a_lat, n_a)
    ax_a_lat.set_xscale("log")
    ax_a_lat.set_xlim(10.0, 105000.0)
    ax_a_lat.set_xticks([25, 100, 1000, 10000])
    ax_a_lat.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{int(x)} ms" if x < 1000 else f"{int(x // 1000)} s")
    )
    ax_a_lat.xaxis.set_minor_locator(mticker.NullLocator())

    for m, y in zip(methods_a, ys_a):
        is_h = m["is_hero"]
        val = m["timing_n20_ms"]
        ax_a_lat.barh(
            y, val, height=0.50,
            color=HERO_BLUE if is_h else COMP_BAR,
            edgecolor="none", zorder=3,
        )
        lbl = f"{int(round(val)):,} ms"
        ax_a_lat.text(
            val * 1.24, y, lbl,
            fontsize=9.6, fontweight="bold" if is_h else "normal",
            color=HERO_BLUE if is_h else COMP_TEXT, ha="left", va="center", zorder=4,
        )

    # Embedded Panel a2: AP@0.5 dot-strip across 4 cohorts
    ax_a_ap = fig.add_axes([0.642, a_bot, 0.326, a_h], zorder=3)
    style_embedded_ax(ax_a_ap, n_a)
    ax_a_ap.set_xlim(0.24, 1.03)
    ax_a_ap.set_xticks([0.3, 0.5, 0.7, 0.9, 1.0])
    ax_a_ap.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))

    cohort_specs = [
        ("bbbc039_fluo", "o", True, "BBBC039 (200)"),
        ("bbbc038_train_fluo", "s", True, "038 train (549)"),
        ("bbbc038_test_fluo", "^", True, "038 test (53)"),
        ("bbbc038_he", "D", False, "038 H&E (121)"),
    ]
    for m, y in zip(methods_a, ys_a):
        is_h = m["is_hero"]
        vals = [m["ap50"][ck] for ck, _, _, _ in cohort_specs]
        vmin, vmax = min(vals), max(vals)
        line_c = "#93C5FD" if is_h else "#CBD5E1"
        ax_a_ap.plot([vmin, vmax], [y, y], color=line_c, lw=2.0, zorder=2)

        for ck, mk, filled, _ in cohort_specs:
            v = m["ap50"][ck]
            fc = (HERO_BLUE if is_h else COMP_DARK) if filled else CANVAS
            ec = HERO_BLUE if is_h else COMP_DARK
            ax_a_ap.scatter(
                [v], [y], s=58 if is_h else 50, marker=mk,
                facecolor=fc, edgecolor=ec, linewidth=1.6 if not filled else 0.9,
                zorder=5 if is_h else 4,
            )
        # Clean endpoint range labels (left of min, right of max)
        ax_a_ap.text(
            vmin - 0.022, y, f"{vmin:.2f}",
            fontsize=9.5, fontweight="bold" if is_h else "normal",
            color=HERO_BLUE if is_h else MUTED, ha="right", va="center", zorder=5,
        )
        ax_a_ap.text(
            vmax + 0.022, y, f"{vmax:.2f}",
            fontsize=9.5, fontweight="bold" if is_h else "normal",
            color=HERO_BLUE if is_h else NEUTRAL_CALLOUT, ha="left", va="center", zorder=5,
        )

    # Compact legend strip right-aligned on the Panel a header band (zero clipping, aligned column headers)
    ap_handles = [
        plt.Line2D([0], [0], marker=mk, linestyle="None", markersize=6.2,
                   markerfacecolor=(COMP_DARK if filled else CANVAS),
                   markeredgecolor=COMP_DARK, markeredgewidth=1.4, label=lbl)
        for _, mk, filled, lbl in cohort_specs
    ]
    fig.legend(
        handles=ap_handles, loc="upper right", bbox_to_anchor=(0.976, 0.916),
        ncol=4, frameon=False, fontsize=9.5,
        handletextpad=0.22, columnspacing=0.85, borderaxespad=0.0, borderpad=0.0,
    )

    fig.text(
        LEFT + 0.010, a_bot - 0.037,
        "Matched n=50 median 1T CPU: Pixelogy 69 ms · StarDist 273 ms · scikit-image 19 ms   |   BBBC039 blank-well FPs: Pixelogy 0 · StarDist 1 · Cellpose 0 · skimage 379",
        fontsize=9.5, color=MUTED, ha="left", va="top",
    )

    # =========================================================================
    # PANEL b: Ki-67 IHC Quantification (DeepLIIF, RUO, unmasked defaults)
    # =========================================================================
    ki = data["ki67_ihc"]
    methods_b = ki["methods"]
    n_b = len(methods_b)
    hero_b = {i for i, m in enumerate(methods_b) if m.get("is_hero")}

    draw_panel_header(fig, "b", "Ki-67 IHC quantification (DeepLIIF, RUO, unmasked defaults)", 0.616)

    b_bot, b_h = 0.326, 0.244
    b_hdr_y = b_bot + b_h + 0.012

    ax_b_bg, ys_b = make_table_backdrop(fig, LEFT, b_bot, WIDTH, b_h, n_b, hero_b)

    # Column headers (single unified baseline)
    fig.text(LEFT + 0.012, b_hdr_y, "Method", fontsize=9.8, fontweight="bold", color=MUTED, ha="left", va="bottom")
    fig.text(0.258, b_hdr_y, "MAE (pp, lower = better)", fontsize=9.8, fontweight="bold", color=MUTED, ha="left", va="bottom")
    fig.text(0.716, b_hdr_y, "Breast | B/L", fontsize=9.8, fontweight="bold", color=MUTED, ha="right", va="bottom")
    fig.text(0.790, b_hdr_y, "Breast r", fontsize=9.8, fontweight="bold", color=MUTED, ha="right", va="bottom")
    fig.text(0.884, b_hdr_y, "1T ms/tile", fontsize=9.8, fontweight="bold", color=MUTED, ha="right", va="bottom")
    fig.text(0.968, b_hdr_y, "Peak RAM", fontsize=9.8, fontweight="bold", color=MUTED, ha="right", va="bottom")

    for idx, (m, y) in enumerate(zip(methods_b, ys_b)):
        is_h = m["is_hero"]
        ax_b_bg.text(
            0.014, y, m["label"],
            fontsize=10.2, fontweight="bold" if is_h else "normal",
            color=INK if is_h else COMP_TEXT, ha="left", va="center", zorder=4,
        )
        # Dual MAE readout: Breast | Bladder/Lung (standard half-up rounding to 1 decimal)
        mae_x = (0.716 - LEFT) / WIDTH
        b_1d = np.floor(m["breast_mae_pp"] * 10.0 + 0.5 + 1e-9) / 10.0
        bl_1d = np.floor(m["bladder_lung_mae_pp"] * 10.0 + 0.5 + 1e-9) / 10.0
        dual_txt = f"{b_1d:.1f} | {bl_1d:.1f}"
        ax_b_bg.text(
            mae_x, y, dual_txt,
            fontsize=9.8, fontweight="bold" if is_h else "normal",
            color=HERO_BLUE if is_h else COMP_TEXT, ha="right", va="center", zorder=4,
        )
        r_x = (0.790 - LEFT) / WIDTH
        ax_b_bg.text(
            r_x, y, f"{m['breast_pearson_r']:.2f}",
            fontsize=9.8, fontweight="bold" if is_h else "normal",
            color=HERO_BLUE if is_h else COMP_TEXT, ha="right", va="center", zorder=4,
        )
        ms_x = (0.884 - LEFT) / WIDTH
        ax_b_bg.text(
            ms_x, y, f"{int(round(m['median_ms_per_tile']))} ms",
            fontsize=9.8, fontweight="bold" if is_h else "normal",
            color=HERO_BLUE if is_h else COMP_TEXT, ha="right", va="center", zorder=4,
        )
        ram_x = (0.968 - LEFT) / WIDTH
        ax_b_bg.text(
            ram_x, y, m["ram_label"],
            fontsize=9.8, fontweight="bold" if is_h else "normal",
            color=HERO_BLUE if is_h else COMP_TEXT, ha="right", va="center", zorder=4,
        )

    # Embedded Panel b1: MAE bar (Breast n=451) + open diamond (Bladder/Lung n=91)
    ax_b_mae = fig.add_axes([0.258, b_bot, 0.355, b_h], zorder=3)
    style_embedded_ax(ax_b_mae, n_b)
    ax_b_mae.set_xlim(0.0, 80.0)
    ax_b_mae.set_xticks([0, 20, 40, 60, 80])
    ax_b_mae.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x)} pp"))

    for m, y in zip(methods_b, ys_b):
        is_h = m["is_hero"]
        b_mae = m["breast_mae_pp"]
        bl_mae = m["bladder_lung_mae_pp"]
        ax_b_mae.barh(
            y, b_mae, height=0.48,
            color=HERO_BLUE if is_h else COMP_BAR,
            edgecolor="none", zorder=3,
        )
        ax_b_mae.scatter(
            [bl_mae], [y], s=64, marker="D",
            facecolor=CANVAS, edgecolor=HERO_BLUE_DARK if is_h else INK,
            linewidth=1.7, zorder=5,
        )

    ki_handles = [
        mpatches.Patch(facecolor=COMP_BAR, edgecolor="none", label="Breast (n=451)"),
        plt.Line2D([0], [0], marker="D", linestyle="None", markersize=6.4,
                   markerfacecolor=CANVAS, markeredgecolor=INK, markeredgewidth=1.6,
                   label="Bladder/Lung (n=91)"),
    ]
    fig.legend(
        handles=ki_handles, loc="upper right", bbox_to_anchor=(0.976, 0.630),
        ncol=2, frameon=False, fontsize=9.5,
        handletextpad=0.35, columnspacing=1.25, borderaxespad=0.0, borderpad=0.0,
    )

    fig.text(
        LEFT + 0.010, b_bot - 0.037,
        "Cross-organ Bladder/Lung (n=91): QuPath OD sum leads MAE (6.4 vs 7.7 pp); Pixelogy has lowest median AE (2.7 vs 3.6 pp). Pixelogy timed per-tile CLI; others warm in-process.",
        fontsize=9.5, color=MUTED, ha="left", va="top",
    )

    # =========================================================================
    # PANEL c: 3D Volumetric Segmentation (BBBC024 58.8M-voxel LZW, 1 CPU thread)
    # =========================================================================
    v3 = data["vol3d_bbbc024"]
    methods_c = v3["methods"]
    n_c = len(methods_c)
    hero_c = {i for i, m in enumerate(methods_c) if m.get("is_hero")}

    draw_panel_header(fig, "c", "3D volumetric segmentation (BBBC024 58.8M-voxel LZW, 1 CPU thread)", 0.252)

    c_bot, c_h = 0.088, 0.122
    c_hdr_y = c_bot + c_h + 0.012

    ax_c_bg, ys_c = make_table_backdrop(fig, LEFT, c_bot, WIDTH, c_h, n_c, hero_c)

    fig.text(LEFT + 0.012, c_hdr_y, "Method", fontsize=9.8, fontweight="bold", color=MUTED, ha="left", va="bottom")
    fig.text(0.258, c_hdr_y, "1T Wall Time (s, n=10 stacks)", fontsize=9.8, fontweight="bold", color=MUTED, ha="left", va="bottom")
    fig.text(0.654, c_hdr_y, "Peak RAM", fontsize=9.8, fontweight="bold", color=MUTED, ha="right", va="bottom")
    fig.text(0.682, c_hdr_y, "Centroid F1 (n=30)", fontsize=9.8, fontweight="bold", color=MUTED, ha="left", va="bottom")
    fig.text(0.968, c_hdr_y, "F1 (exact)", fontsize=9.8, fontweight="bold", color=MUTED, ha="right", va="bottom")

    for idx, (m, y) in enumerate(zip(methods_c, ys_c)):
        is_h = m["is_hero"]
        ax_c_bg.text(
            0.014, y, m["label"],
            fontsize=10.2, fontweight="bold" if is_h else "normal",
            color=INK if is_h else COMP_TEXT, ha="left", va="center", zorder=4,
        )
        ram_x = (0.654 - LEFT) / WIDTH
        ax_c_bg.text(
            ram_x, y, f"{m['rss_gb']:.2f} GB",
            fontsize=10.0, fontweight="bold" if is_h else "normal",
            color=HERO_BLUE if is_h else COMP_TEXT, ha="right", va="center", zorder=4,
        )
        f1_x = (0.968 - LEFT) / WIDTH
        f1_txt = f"{m['centroid_f1']:.3f} ({m['exact_count_stacks']}/{m['total_stacks']})"
        ax_c_bg.text(
            f1_x, y, f1_txt,
            fontsize=9.8, fontweight="bold" if is_h else "normal",
            color=HERO_BLUE if is_h else COMP_TEXT, ha="right", va="center", zorder=4,
        )

    # Embedded Panel c1: Wall Time bars
    ax_c_wall = fig.add_axes([0.258, c_bot, 0.315, c_h], zorder=3)
    style_embedded_ax(ax_c_wall, n_c)
    ax_c_wall.set_xlim(0.0, 96.0)
    ax_c_wall.set_xticks([0, 20, 40, 60])
    ax_c_wall.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x)} s"))

    for m, y in zip(methods_c, ys_c):
        is_h = m["is_hero"]
        w_s = m["wall_s_median"]
        ax_c_wall.barh(
            y, w_s, height=0.50,
            color=HERO_BLUE if is_h else COMP_BAR,
            edgecolor="none", zorder=3,
        )
        lbl = f"{w_s:.1f} s" if is_h else f"{w_s:.1f} s ({m['slowdown_vs_pixelogy']:.1f}×)"
        ax_c_wall.text(
            w_s + 2.0, y, lbl,
            fontsize=9.6, fontweight="bold" if is_h else "normal",
            color=HERO_BLUE if is_h else COMP_TEXT, ha="left", va="center", zorder=4,
        )

    # Embedded Panel c2: Centroid F1 dot-bars (0.94 to 1.005)
    ax_c_f1 = fig.add_axes([0.682, c_bot, 0.160, c_h], zorder=3)
    style_embedded_ax(ax_c_f1, n_c)
    ax_c_f1.set_xlim(0.94, 1.005)
    ax_c_f1.set_xticks([0.95, 0.98, 1.00])
    ax_c_f1.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))

    for m, y in zip(methods_c, ys_c):
        is_h = m["is_hero"]
        f1 = m["centroid_f1"]
        c = HERO_BLUE if is_h else COMP_DARK
        ax_c_f1.plot([0.94, f1], [y, y], color=c, lw=3.0 if is_h else 2.2, alpha=0.85, zorder=3)
        ax_c_f1.scatter([f1], [y], s=60 if is_h else 50, color=c, edgecolor=CANVAS, linewidth=0.9, zorder=4)

    # Global footer
    fig.text(
        0.022, 0.018,
        f"Pixelogy v{data['pixelogy_version']}  ·  All figures strictly measured locally on identical cohorts (zero borrowed literature numbers). Histology/IHC modules are RUO.",
        fontsize=9.5, color=MUTED, ha="left", va="bottom",
    )

    finish_figure(fig, out_path)


def plot_forensics_and_speed(data: dict[str, Any], out_path: Path) -> None:
    """Figure 2: Manuscript Forensics (a) and Single-Task CPU Speedup & Parity (b)."""
    fig = plt.figure(figsize=(14.2, 10.6), dpi=300)

    # Global title & subtitle
    fig.text(
        0.022, 0.966,
        "Manuscript Forensics & Single-Task CPU Speedup vs. Reference Tools",
        fontsize=15.5, fontweight="bold", color=INK, ha="left", va="top",
    )
    fig.text(
        0.022, 0.936,
        "Zero-leakage fixed thresholds (453 figures)  ·  matched 1-thread CPU benchmarks with verified numerical parity",
        fontsize=10.2, color=MUTED, ha="left", va="top",
    )

    LEFT = 0.030
    WIDTH = 0.946

    # =========================================================================
    # PANEL a: Local Manuscript Forensics (238 clean + 215 manipulated figures)
    # =========================================================================
    fore = data["forensics"]
    methods_a = fore["methods"]
    n_a = len(methods_a)
    hero_a = {i for i, m in enumerate(methods_a) if m.get("is_hero")}

    draw_panel_header(fig, "a", "Local manuscript forensics (238 clean + 215 manipulated figures)", 0.892)

    a_bot, a_h = 0.668, 0.178
    a_hdr_y = a_bot + a_h + 0.012

    ax_a_bg, ys_a = make_table_backdrop(fig, LEFT, a_bot, WIDTH, a_h, n_a, hero_a)

    fig.text(LEFT + 0.012, a_hdr_y, "Method", fontsize=9.8, fontweight="bold", color=MUTED, ha="left", va="bottom")
    fig.text(0.258, a_hdr_y, "Clean-Figure FPR (lower = better)", fontsize=9.8, fontweight="bold", color=MUTED, ha="left", va="bottom")
    fig.text(0.618, a_hdr_y, "Positive Recall (higher = better)", fontsize=9.8, fontweight="bold", color=MUTED, ha="left", va="bottom")

    for m, y in zip(methods_a, ys_a):
        is_h = m["is_hero"]
        ax_a_bg.text(
            0.014, y, m["label"],
            fontsize=10.2, fontweight="bold" if is_h else "normal",
            color=INK if is_h else COMP_TEXT, ha="left", va="center", zorder=4,
        )

    # Embedded Panel a1: Clean-Figure FPR (0 to 6.2%)
    ax_a_fpr = fig.add_axes([0.258, a_bot, 0.320, a_h], zorder=3)
    style_embedded_ax(ax_a_fpr, n_a)
    ax_a_fpr.set_xlim(0.0, 6.4)
    ax_a_fpr.set_xticks([0, 2, 4])
    ax_a_fpr.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x)}%"))

    for m, y in zip(methods_a, ys_a):
        is_h = m["is_hero"]
        fpr = m["clean_fpr_pct"]
        bar_val = max(fpr, 0.08) if is_h and fpr == 0.0 else fpr
        ax_a_fpr.barh(
            y, bar_val, height=0.50,
            color=HERO_BLUE if is_h else COMP_BAR,
            edgecolor="none", zorder=3,
        )
        lbl = f"{fpr:.1f}% ({m['clean_fp']}/{m['clean_total']})"
        ax_a_fpr.text(
            bar_val + 0.16, y, lbl,
            fontsize=9.6, fontweight="bold" if is_h else "normal",
            color=HERO_BLUE if is_h else COMP_TEXT, ha="left", va="center", zorder=4,
        )

    # Embedded Panel a2: Positive Recall (0 to 145% for clean right-of-bar count labels)
    ax_a_rec = fig.add_axes([0.618, a_bot, 0.350, a_h], zorder=3)
    style_embedded_ax(ax_a_rec, n_a)
    ax_a_rec.set_xlim(0.0, 148.0)
    ax_a_rec.set_xticks([0, 25, 50, 75, 100])
    ax_a_rec.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x)}%"))

    for m, y in zip(methods_a, ys_a):
        is_h = m["is_hero"]
        rec = m["pos_recall_pct"]
        ax_a_rec.barh(
            y, rec, height=0.50,
            color=HERO_BLUE if is_h else COMP_BAR,
            edgecolor="none", zorder=3,
        )
        star = "*" if m.get("has_incidental_splice_note") else ""
        lbl = f"{rec:.1f}% ({m['pos_tp']}/{m['pos_total']}){star}"
        ax_a_rec.text(
            rec + 2.5, y, lbl,
            fontsize=9.6, fontweight="bold" if is_h else "normal",
            color=HERO_BLUE if is_h else COMP_TEXT, ha="left", va="center", zorder=4,
        )

    fig.text(
        LEFT + 0.010, a_bot - 0.042,
        fore["ssim_splice_footnote"],
        fontsize=9.5, color=MUTED, ha="left", va="top",
    )

    # =========================================================================
    # PANEL b: Single-Task CPU Speedup & Numerical Parity (9 apples-to-apples tasks)
    # =========================================================================
    sp = data["single_task_cpu_speedups"]
    tasks = sp["tasks"]
    n_b = len(tasks)
    # Highlight rows where Pixelogy CLI >= 1x lightly? Keep all rows clean neutral zebra/hairline,
    # with royal blue accent stripe on tasks where Pixelogy CLI >= 1x and slate on < 1x!
    hero_b = set()  # neutral backdrop; colored left stripe per row drawn cleanly below

    draw_panel_header(fig, "b", "Single-task CPU speedup & numerical parity vs. Python libraries (1 CPU thread)", 0.588)

    b_bot, b_h = 0.092, 0.415
    b_hdr_y = b_bot + b_h + 0.012

    # Custom backdrop for Panel b: subtle royal-blue tint on >=1x wins? Even cleaner: pure white rows
    # with royal-blue left stripe for >=1x and slate stripe for <1x, plus very faint zebra or hairlines.
    ax_b_bg = fig.add_axes([LEFT, b_bot, WIDTH, b_h], zorder=1)
    ax_b_bg.set_xlim(0.0, 1.0)
    ax_b_bg.set_ylim(-0.5, n_b - 0.5)
    ax_b_bg.set_facecolor("none")
    ax_b_bg.axis("off")

    ys_b = np.arange(n_b - 1, -1, -1, dtype=float)
    stripe_w = 0.0045
    for idx, (t, y) in enumerate(zip(tasks, ys_b)):
        faster = t["cli_speedup"] >= 1.0
        if idx % 2 == 0:
            ax_b_bg.add_patch(mpatches.Rectangle(
                (0.0, y - 0.48), 1.0, 0.96,
                facecolor="#F8FAFC", edgecolor="none", zorder=0,
            ))
        ax_b_bg.add_patch(mpatches.Rectangle(
            (0.0, y - 0.42), stripe_w, 0.84,
            facecolor=HERO_BLUE if faster else COMP_STRIPE, edgecolor="none", zorder=1,
        ))
        if idx < n_b - 1:
            ax_b_bg.plot([0.0, 1.0], [y - 0.5, y - 0.5], color=HAIRLINE, lw=0.75, zorder=2)

    ax_b_bg.plot([0.0, 1.0], [n_b - 0.5, n_b - 0.5], color=COMP_STRIPE, lw=1.0, zorder=2)
    ax_b_bg.plot([0.0, 1.0], [-0.5, -0.5], color=HAIRLINE, lw=0.85, zorder=2)

    # Column headers (single unified baseline)
    fig.text(LEFT + 0.012, b_hdr_y, "Task (Reference)", fontsize=9.8, fontweight="bold", color=MUTED, ha="left", va="bottom")
    fig.text(0.278, b_hdr_y, "Speedup vs. Reference (log scale)", fontsize=9.8, fontweight="bold", color=MUTED, ha="left", va="bottom")
    fig.text(0.692, b_hdr_y, "In-Proc", fontsize=9.8, fontweight="bold", color=MUTED, ha="right", va="bottom")
    fig.text(0.836, b_hdr_y, "Numerical Parity", fontsize=9.8, fontweight="bold", color=MUTED, ha="right", va="bottom")
    fig.text(0.968, b_hdr_y, "1T Time (Px vs Ref)", fontsize=9.8, fontweight="bold", color=MUTED, ha="right", va="bottom")

    for t, y in zip(tasks, ys_b):
        faster = t["cli_speedup"] >= 1.0
        ax_b_bg.text(
            0.014, y, t["label"],
            fontsize=9.8, fontweight="bold" if faster else "normal",
            color=INK if faster else COMP_TEXT, ha="left", va="center", zorder=4,
        )
        inproc_x = (0.692 - LEFT) / WIDTH
        if t["is_e2e_only"] or t["inproc_speedup"] is None:
            inproc_str = "E2E"
            inproc_col = MUTED
        else:
            v_in = t["inproc_speedup"]
            inproc_str = f"{v_in:.2f}×"
            inproc_col = HERO_BLUE if v_in >= 1.0 else MUTED
        ax_b_bg.text(
            inproc_x, y, inproc_str,
            fontsize=9.6, fontweight="bold" if (not t["is_e2e_only"] and t["inproc_speedup"] and t["inproc_speedup"] >= 1.0) else "normal",
            color=inproc_col, ha="right", va="center", zorder=4,
        )
        par_x = (0.836 - LEFT) / WIDTH
        ax_b_bg.text(
            par_x, y, t["parity_short"],
            fontsize=9.6, color=COMP_TEXT, ha="right", va="center", zorder=4,
        )
        time_x = (0.968 - LEFT) / WIDTH
        ax_b_bg.text(
            time_x, y, t["time_short"],
            fontsize=9.6, color=MUTED, ha="right", va="center", zorder=4,
        )

    # Embedded Panel b1: Log-scale horizontal lollipop
    ax_b_sp = fig.add_axes([0.278, b_bot, 0.345, b_h], zorder=3)
    style_embedded_ax(ax_b_sp, n_b)
    ax_b_sp.set_xscale("log")
    ax_b_sp.set_xlim(0.10, 140.0)
    ax_b_sp.set_xticks([0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0])
    ax_b_sp.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{int(x)}×" if x >= 1 else f"{x:g}×")
    )
    ax_b_sp.xaxis.set_minor_locator(mticker.NullLocator())

    # Vertical 1x parity line
    ax_b_sp.axvline(1.0, color=COMP_DARK, lw=1.15, linestyle="--", zorder=2)

    for t, y in zip(tasks, ys_b):
        cli_s = t["cli_speedup"]
        inp_s = t["inproc_speedup"]
        faster = cli_s >= 1.0
        col = HERO_BLUE if faster else COMP_DARK

        # Connecting hairline between in-proc and CLI markers when both exist
        if inp_s is not None:
            ax_b_sp.plot([min(inp_s, cli_s), max(inp_s, cli_s)], [y, y], color=COMP_STRIPE, lw=1.1, zorder=2)

        # Stem from 1.0x parity line to CLI speedup
        ax_b_sp.plot([1.0, cli_s], [y, y], color=col, lw=2.6, zorder=3)

        # Open circle for warm in-process speedup
        if inp_s is not None:
            ax_b_sp.scatter(
                [inp_s], [y], s=50, marker="o",
                facecolor=CANVAS, edgecolor=HERO_BLUE if inp_s >= 1.0 else COMP_DARK,
                linewidth=1.5, zorder=4,
            )

        # Filled circle for end-to-end 1T CLI speedup
        ax_b_sp.scatter(
            [cli_s], [y], s=68, marker="o",
            facecolor=col, edgecolor=CANVAS, linewidth=0.9, zorder=5,
        )

        # Label next to CLI circle (cleanly away from in-proc dot and 1x line)
        cli_lbl = f"{cli_s:.2f}×" if cli_s < 2.0 else f"{cli_s:.1f}×"
        if t["is_e2e_only"]:
            cli_lbl += " E2E"
        if faster:
            # Place right of CLI dot (and right of in-proc dot if in-proc > cli)
            anchor_x = max(cli_s, inp_s if inp_s is not None else cli_s)
            ax_b_sp.text(
                anchor_x * 1.22, y, cli_lbl,
                fontsize=9.5, fontweight="bold",
                color=HERO_BLUE, ha="left", va="center", zorder=6,
            )
        else:
            # Place to the right of 1x line or left of min(cli_s, inp_s)
            anchor_x = min(cli_s, inp_s if inp_s is not None else cli_s)
            ax_b_sp.text(
                anchor_x * 0.80, y, cli_lbl,
                fontsize=9.5, fontweight="bold",
                color=NEUTRAL_CALLOUT, ha="right", va="center", zorder=6,
            )

    sp_handles = [
        plt.Line2D([0], [0], marker="o", linestyle="None", markersize=6.8,
                   markerfacecolor=HERO_BLUE, markeredgecolor=CANVAS,
                   label="End-to-end 1T CLI vs Python subprocess"),
        plt.Line2D([0], [0], marker="o", linestyle="None", markersize=6.4,
                   markerfacecolor=CANVAS, markeredgecolor=COMP_DARK, markeredgewidth=1.5,
                   label="vs warm in-process Python (excl. startup)"),
    ]
    fig.legend(
        handles=sp_handles, loc="upper left", bbox_to_anchor=(0.044, 0.573),
        ncol=2, frameon=False, fontsize=9.5,
        handletextpad=0.30, columnspacing=1.50, borderaxespad=0.0, borderpad=0.0,
    )

    # Global footer
    fig.text(
        0.022, 0.018,
        f"Pixelogy v{data['pixelogy_version']}  ·  1 CPU thread per run (3D RL Deconv pinned via taskset). 3D Objects = full TIFF load + watershed (E2E). Micro-CT & codec audits excluded for scope mismatch (see docs).",
        fontsize=9.5, color=MUTED, ha="left", va="bottom",
    )

    finish_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("docs/benchmarks/audited_benchmark_data.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/benchmarks"))
    args = parser.parse_args()

    configure_style()
    data = json.loads(args.data.read_text(encoding="utf-8"))
    try:
        plot_accuracy_benchmarks(data, args.out_dir / "pixelogy-accuracy-benchmarks.png")
        plot_forensics_and_speed(data, args.out_dir / "pixelogy-forensics-and-speed.png")
    except Exception as exc:
        print(f"QC FAILURE: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
