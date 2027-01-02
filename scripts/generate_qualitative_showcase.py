#!/usr/bin/env python3
"""Generate Figure 3: 2x3 Editorial Qualitative Microscopy & Model Showcase Plate.

Reads real locally-measured microscopy arrays from a qualitative bundle directory
and renders a 300-DPI pure-#FFFFFF 2x3 publication figure:
  - docs/benchmarks/pixelogy-qualitative-visual-grid.png

Panels:
  a) Dense BBBC038 H&E held-out tissue: Raw | Classical | Pixelogy Neural
  b) Crowded BBBC039 Hoechst fluorescence: Raw | Classical | Pixelogy Neural
  c) Crowded 3D BBBC024 c75 (XY + XZ) + Real BBBC034 hiPSC confocal 3D nuclei
  d) Interactive SAM 2.1 Hiera-Tiny single-box prompt + mask zoom
  e) Pixelogy Denoise 2D split wipe + Pixelogy Scratch 2D wound boundary
  f) 10x Visium mouse brain: Hpca and Mbp raw UMI counts on the real H&E image

Enforces MIN_FONT_PT >= 9.5 and 0 pairwise text bounding-box overlaps.

Usage:
  python3 scripts/generate_qualitative_showcase.py --qual-dir PATH [--out PATH] [--overlap-meta PATH]
"""

from __future__ import annotations

import argparse
import colorsys
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from PIL import Image
from scipy import ndimage

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from generate_benchmark_figures import (  # noqa: E402
    CANVAS,
    COMP_TEXT,
    CORAL,
    EMERALD,
    HAIRLINE,
    HERO_BLUE,
    INK,
    MUTED,
    configure_style,
    finish_figure,
    merge_overlap_meta,
)


def instance_palette(max_id: int, dark_bg: bool = True) -> np.ndarray:
    """Deterministic high-contrast color table for instance labels (index 0 = black)."""
    lut = np.zeros((max(max_id + 1, 2), 3), dtype=np.float32)
    golden = 0.61803398875
    for i in range(1, max_id + 1):
        h = (i * golden + 0.09) % 1.0
        s = 0.85 if dark_bg else 0.92
        v = 0.98 if dark_bg else 0.98
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        lut[i] = (r, g, b)
    return lut


def boundary_mask(labels: np.ndarray, thick: int = 1) -> np.ndarray:
    """Pixel-accurate instance boundary mask separating touching instances."""
    pos = labels > 0
    edge = np.zeros_like(pos)
    edge[:-1, :] |= pos[:-1, :] & (labels[:-1, :] != labels[1:, :])
    edge[1:, :] |= pos[1:, :] & (labels[1:, :] != labels[:-1, :])
    edge[:, :-1] |= pos[:, :-1] & (labels[:, :-1] != labels[:, 1:])
    edge[:, 1:] |= pos[:, 1:] & (labels[:, 1:] != labels[:, :-1])
    if thick > 1:
        edge = ndimage.binary_dilation(edge, iterations=thick - 1) & pos
    return edge


def stretch_gray_to_rgb(arr: np.ndarray, p_lo: float = 1.0, p_hi: float = 99.6, gamma: float = 0.86) -> np.ndarray:
    f = arr.astype(np.float32)
    lo = float(np.percentile(f, p_lo))
    hi = float(np.percentile(f, p_hi))
    if hi <= lo:
        hi = lo + 1.0
    norm = np.clip((f - lo) / (hi - lo), 0.0, 1.0)
    if gamma != 1.0:
        norm = np.power(norm, gamma)
    return np.repeat(norm[..., None], 3, axis=2)


def overlay_instances(
    bg_rgb: np.ndarray,
    labels: np.ndarray,
    fill_alpha: float = 0.22,
    edge_alpha: float = 0.96,
    thick: int = 1,
    dark_bg: bool = True,
) -> np.ndarray:
    bg = bg_rgb.astype(np.float32)
    if bg.max() > 1.5:
        bg = bg / 255.0
    lab = labels.astype(np.int32)
    max_id = int(lab.max())
    if max_id <= 0:
        return np.clip(bg, 0.0, 1.0)

    lut = instance_palette(max_id, dark_bg=dark_bg)
    col = lut[lab]
    fg = lab > 0
    edge = boundary_mask(lab, thick=thick)

    out = bg.copy()
    out[fg] = (1.0 - fill_alpha) * out[fg] + fill_alpha * col[fg]
    if not dark_bg:
        # Subtle dark outer halo + bright vivid contour so outlines pop cleanly over H&E purple
        halo = ndimage.binary_dilation(edge, iterations=1) & (~edge) & (~fg)
        out[halo] = out[halo] * 0.62
        out[edge] = (1.0 - edge_alpha) * out[edge] + edge_alpha * col[edge]
    else:
        out[edge] = (1.0 - edge_alpha) * out[edge] + edge_alpha * col[edge]
    return np.clip(out, 0.0, 1.0)


def binary_contour(mask: np.ndarray, thick: int = 2) -> np.ndarray:
    m = mask > 0
    eroded = ndimage.binary_erosion(m, iterations=max(1, thick))
    return m & (~eroded)


def setup_img_ax(ax: plt.Axes, border_color: str = HAIRLINE, lw: float = 0.85) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(border_color)
        sp.set_linewidth(lw)


def draw_card(
    fig: plt.Figure,
    x0: float,
    y0: float,
    w: float,
    h: float,
    letter: str,
    title: str,
    badge: str,
    badge_accent: str = HERO_BLUE,
) -> None:
    """Clean pure-white editorial card frame with minimal header and bottom metric badge."""
    card = mpatches.FancyBboxPatch(
        (x0, y0), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.008",
        transform=fig.transFigure,
        facecolor=CANVAS, edgecolor=HAIRLINE, linewidth=1.0, zorder=1,
    )
    fig.patches.append(card)
    fig.text(
        x0 + 0.011, y0 + h - 0.032, letter,
        fontsize=13.5, fontweight="bold", color=INK, ha="left", va="baseline", zorder=5,
    )
    fig.text(
        x0 + 0.027, y0 + h - 0.032, title,
        fontsize=10.6, fontweight="bold", color=INK, ha="left", va="baseline", zorder=5,
    )
    fig.text(
        x0 + 0.011, y0 + 0.014, badge,
        fontsize=9.5, fontweight="bold", color=badge_accent, ha="left", va="bottom", zorder=5,
    )


def build_qualitative_grid(qual_dir: Path, out_path: Path) -> dict[str, Any]:
    # Tight 15.4 x 7.9 in gallery proportion so all 6 cards fill cleanly with minimal dead margin
    fig = plt.figure(figsize=(15.4, 7.9), dpi=300)

    fig.text(
        0.018, 0.974,
        "Pixelogy 0.3.0 — Real-Data Qualitative Microscopy & Spatial Showcase",
        fontsize=15.0, fontweight="bold", color=INK, ha="left", va="top",
    )
    fig.text(
        0.018, 0.938,
        "Zero-leakage held-out 2D/3D nuclei, interactive SAM 2.1, denoising, scratch assay, and 10x Visium spatial overlay",
        fontsize=9.8, color=MUTED, ha="left", va="top",
    )

    col_w = 0.314
    col_gap = 0.011
    col_xs = [0.018 + i * (col_w + col_gap) for i in range(3)]
    row_h = 0.432
    row_ys = [0.468, 0.022]
    pad_x = 0.010

    # =========================================================================
    # PANEL a: Dense BBBC038 H&E Held-Out Tissue (3 tall portrait strips)
    # =========================================================================
    x0, y0 = col_xs[0], row_ys[0]
    draw_card(
        fig, x0, y0, col_w, row_h,
        "a", "BBBC038 H&E Dense Nuclei",
        "Held-out H&E: F1 = 0.752 (+11 pp vs StarDist)",
    )
    he = np.load(qual_dir / "01_bbbc038_he_dense" / "arrays.npz")
    he_raw = he["raw"].astype(np.float32) / 255.0
    he_cls = overlay_instances(he_raw, he["classical"], fill_alpha=0.16, edge_alpha=0.98, thick=2, dark_bg=False)
    he_neu = overlay_instances(he_raw, he["neural"], fill_alpha=0.14, edge_alpha=0.98, thick=2, dark_bg=False)

    # Portrait 192w x 256h crop maximizes filled card height with zero distortion
    c0, c1 = 32, 224
    gap = 0.006
    sub_w = (col_w - 2 * pad_x - 2 * gap) / 3.0
    sub_h = 0.285
    sub_y = y0 + 0.062
    tiles_a = [
        (he_raw[:, c0:c1], "Raw H&E"),
        (he_cls[:, c0:c1], "Classical (104)"),
        (he_neu[:, c0:c1], "Neural (157)"),
    ]
    for i, (img, lbl) in enumerate(tiles_a):
        ax = fig.add_axes([x0 + pad_x + i * (sub_w + gap), sub_y, sub_w, sub_h], zorder=3)
        ax.imshow(img, interpolation="bilinear")
        setup_img_ax(ax, border_color=HERO_BLUE if i == 2 else HAIRLINE, lw=1.5 if i == 2 else 0.85)
        ax.set_title(lbl, fontsize=9.5, fontweight="bold" if i == 2 else "normal",
                     color=HERO_BLUE if i == 2 else COMP_TEXT, pad=5)

    # =========================================================================
    # PANEL b: Crowded BBBC039 Hoechst Fluorescence (3 tall portrait strips)
    # =========================================================================
    x0, y0 = col_xs[1], row_ys[0]
    draw_card(
        fig, x0, y0, col_w, row_h,
        "b", "BBBC039 Crowded Hoechst",
        "Held-out Fluo: F1 = 0.942 · 0 blank-well FPs",
    )
    fl = np.load(qual_dir / "02_bbbc039_fluo_crowded" / "arrays.npz")
    fl_raw = stretch_gray_to_rgb(fl["raw"], p_lo=1.5, p_hi=99.6, gamma=0.82)
    fl_cls = overlay_instances(fl_raw, fl["classical"], fill_alpha=0.22, edge_alpha=0.98, thick=2, dark_bg=True)
    fl_neu = overlay_instances(fl_raw, fl["neural"], fill_alpha=0.22, edge_alpha=0.98, thick=2, dark_bg=True)

    tiles_b = [
        (fl_raw[:, c0:c1], "Raw Hoechst"),
        (fl_cls[:, c0:c1], "Classical (220)"),
        (fl_neu[:, c0:c1], "Neural (229)"),
    ]
    for i, (img, lbl) in enumerate(tiles_b):
        ax = fig.add_axes([x0 + pad_x + i * (sub_w + gap), sub_y, sub_w, sub_h], zorder=3)
        ax.imshow(img, interpolation="bilinear")
        setup_img_ax(ax, border_color=HERO_BLUE if i == 2 else HAIRLINE, lw=1.5 if i == 2 else 0.85)
        ax.set_title(lbl, fontsize=9.5, fontweight="bold" if i == 2 else "normal",
                     color=HERO_BLUE if i == 2 else COMP_TEXT, pad=5)

    # =========================================================================
    # PANEL c: Crowded 3D BBBC024 c75 (XY+XZ) + Real BBBC034 hiPSC
    # =========================================================================
    x0, y0 = col_xs[2], row_ys[0]
    draw_card(
        fig, x0, y0, col_w, row_h,
        "c", "3D BBBC024 c75 + Real hiPSC",
        "BBBC024 (simulated): 35/35 · hiPSC: 115 objects",
    )
    v24 = np.load(qual_dir / "03_vol3d_crowded_bbbc024_034" / "bbbc024_c75_xy_xz_slices.npz")
    v24_xy_raw = stretch_gray_to_rgb(v24["raw_xy"], p_lo=0.5, p_hi=99.7, gamma=0.85)
    v24_xy_ov = overlay_instances(v24_xy_raw, v24["neural_xy"], fill_alpha=0.28, edge_alpha=1.0, thick=2, dark_bg=True)
    v24_xz_raw = stretch_gray_to_rgb(v24["raw_xz"], p_lo=0.5, p_hi=99.7, gamma=0.85)
    v24_xz_ov = overlay_instances(v24_xz_raw, v24["neural_xz"], fill_alpha=0.30, edge_alpha=1.0, thick=2, dark_bg=True)

    v34 = np.load(qual_dir / "03_vol3d_crowded_bbbc024_034" / "bbbc034_hipsc_volume_downsampled.npz")
    raw34 = v34["raw_u8"]  # (75, 156, 231)
    lab34 = v34["neural_labels"]
    z_mid = raw34.shape[0] // 2
    slab_raw = np.max(raw34[z_mid - 4 : z_mid + 5], axis=0)
    # Square 156x156 center crop of hiPSC colony so it fills the full right half vertically!
    hx0 = (raw34.shape[2] - raw34.shape[1]) // 2
    hx1 = hx0 + raw34.shape[1]
    v34_rgb = stretch_gray_to_rgb(slab_raw[:, hx0:hx1], p_lo=2.0, p_hi=99.5, gamma=0.82)
    v34_ov = overlay_instances(v34_rgb, lab34[z_mid, :, hx0:hx1], fill_alpha=0.24, edge_alpha=0.98, thick=1, dark_bg=True)
    mid_col = v34_rgb.shape[1] // 2
    v34_split = np.concatenate([v34_rgb[:, :mid_col], v34_ov[:, mid_col:]], axis=1)

    left_w = (col_w - 2 * pad_x - 0.008) * 0.49
    right_w = (col_w - 2 * pad_x - 0.008) * 0.51

    ax_c_xy = fig.add_axes([x0 + pad_x, y0 + 0.148, left_w, 0.199], zorder=3)
    ax_c_xy.imshow(v24_xy_ov, interpolation="bilinear")
    setup_img_ax(ax_c_xy, border_color=HERO_BLUE, lw=1.2)
    ax_c_xy.set_title("c75 XY (20/20)", fontsize=9.5, fontweight="bold", color=HERO_BLUE, pad=5)

    ax_c_xz = fig.add_axes([x0 + pad_x, y0 + 0.062, left_w, 0.052], zorder=3)
    ax_c_xz.imshow(v24_xz_ov, aspect="auto", interpolation="bilinear")
    setup_img_ax(ax_c_xz, border_color=HAIRLINE)
    ax_c_xz.set_title("c75 XZ", fontsize=9.5, color=COMP_TEXT, pad=3)

    ax_c_34 = fig.add_axes([x0 + pad_x + left_w + 0.008, y0 + 0.062, right_w, 0.285], zorder=3)
    ax_c_34.imshow(v34_split, interpolation="bilinear")
    ax_c_34.axvline(mid_col, color="#FFFFFF", lw=1.4, linestyle="--")
    setup_img_ax(ax_c_34, border_color=HERO_BLUE, lw=1.5)
    ax_c_34.set_title("hiPSC (Raw | 3D)", fontsize=9.5, fontweight="bold", color=HERO_BLUE, pad=5)

    # =========================================================================
    # PANEL d: Interactive SAM 2.1 Hiera-Tiny Single-Box Prompt
    # =========================================================================
    x0, y0 = col_xs[0], row_ys[1]
    draw_card(
        fig, x0, y0, col_w, row_h,
        "d", "SAM 2.1 Interactive Prompt",
        "Cohort IoU = 0.910 (crop 0.921) · 82.6 ms",
    )
    sam = np.load(qual_dir / "04_sam2_interactive_prompt" / "arrays.npz")
    sam_raw = sam["raw"].astype(np.float32) / 255.0
    sam_pred = sam["pred_mask"] > 0
    sam_gt = sam["gt_mask"] > 0
    bx0, by0, bx1, by1 = [int(v) for v in sam["prompt_box_local"]]

    hero_rgb = np.array([0.0, 0.341, 0.906], dtype=np.float32)
    sam_ov = sam_raw.copy()
    sam_ov[sam_pred] = 0.58 * sam_ov[sam_pred] + 0.42 * hero_rgb
    sam_ov[binary_contour(sam_pred, thick=2)] = hero_rgb

    half_w = (col_w - 2 * pad_x - 0.008) / 2.0
    ax_d1 = fig.add_axes([x0 + pad_x, y0 + 0.062, half_w, 0.285], zorder=3)
    ax_d1.imshow(sam_raw, interpolation="bilinear")
    ax_d1.add_patch(mpatches.Rectangle(
        (bx0, by0), bx1 - bx0, by1 - by0,
        facecolor="none", edgecolor=EMERALD, linewidth=2.2,
    ))
    ax_d1.scatter([bx0, bx1, bx0, bx1], [by0, by0, by1, by1], s=20, color=EMERALD, edgecolor="#FFFFFF", lw=0.7, zorder=6)
    setup_img_ax(ax_d1)
    ax_d1.set_title("1-Box Prompt", fontsize=9.5, color=COMP_TEXT, pad=5)

    cx, cy = (bx0 + bx1) // 2, (by0 + by1) // 2
    rad = 46
    h_s, w_s = sam_raw.shape[:2]
    zy0, zy1 = max(0, cy - rad), min(h_s, cy + rad)
    zx0, zx1 = max(0, cx - rad), min(w_s, cx + rad)

    ax_d2 = fig.add_axes([x0 + pad_x + half_w + 0.008, y0 + 0.062, half_w, 0.285], zorder=3)
    ax_d2.imshow(sam_ov[zy0:zy1, zx0:zx1], interpolation="bilinear")
    ax_d2.contour(
        sam_gt[zy0:zy1, zx0:zx1].astype(float),
        levels=[0.5], colors=["#FFFFFF"], linewidths=1.4, linestyles="--",
    )
    setup_img_ax(ax_d2, border_color=HERO_BLUE, lw=1.5)
    ax_d2.set_title("SAM 2.1 Mask (2× Zoom)", fontsize=9.5, fontweight="bold", color=HERO_BLUE, pad=5)

    # =========================================================================
    # PANEL e: Pixelogy Denoise 2D & Scratch 2D
    # =========================================================================
    x0, y0 = col_xs[1], row_ys[1]
    draw_card(
        fig, x0, y0, col_w, row_h,
        "e", "Denoise 2D & Scratch 2D",
        "Denoise +13.21 dB · Scratch IoU 0.913 vs 0.358",
    )
    den = np.load(qual_dir / "05_denoise_and_scratch" / "denoise_arrays.npz")
    dn_noisy = stretch_gray_to_rgb(den["noisy"], p_lo=0.5, p_hi=99.6, gamma=0.90)
    dn_rest = stretch_gray_to_rgb(den["restored"], p_lo=0.5, p_hi=99.6, gamma=0.90)
    dn_mid = dn_noisy.shape[1] // 2
    dn_split = np.concatenate([dn_noisy[:, :dn_mid], dn_rest[:, dn_mid:]], axis=1)

    scr = np.load(qual_dir / "05_denoise_and_scratch" / "scratch_arrays.npz")
    scr_rgb = np.repeat((scr["raw"].astype(np.float32) / 255.0)[..., None], 3, axis=2)
    scr_neu = scr["neural_mask"] > 0
    scr_cls = scr["classical_mask"] > 0
    scr_ov = scr_rgb.copy()
    scr_ov[scr_neu] = 0.72 * scr_ov[scr_neu] + 0.28 * hero_rgb

    ax_e1 = fig.add_axes([x0 + pad_x, y0 + 0.062, half_w, 0.285], zorder=3)
    ax_e1.imshow(dn_split, interpolation="bilinear")
    ax_e1.axvline(dn_mid, color="#FFFFFF", lw=1.6)
    setup_img_ax(ax_e1, border_color=HERO_BLUE, lw=1.2)
    ax_e1.set_title("Noisy | Denoised", fontsize=9.5, fontweight="bold", color=HERO_BLUE, pad=5)

    ax_e2 = fig.add_axes([x0 + pad_x + half_w + 0.008, y0 + 0.062, half_w, 0.285], zorder=3)
    ax_e2.imshow(scr_ov, interpolation="bilinear")
    ax_e2.contour(scr_neu.astype(float), levels=[0.5], colors=[HERO_BLUE], linewidths=2.0)
    ax_e2.contour(scr_cls.astype(float), levels=[0.5], colors=[CORAL], linewidths=1.3, linestyles="--")
    setup_img_ax(ax_e2, border_color=HERO_BLUE, lw=1.5)
    ax_e2.set_title("Neural (blue) vs Class. (red)", fontsize=9.5, fontweight="bold", color=HERO_BLUE, pad=5)

    # =========================================================================
    # PANEL f: real 10x Visium mouse brain on H&E (2 genes + docked colorbar)
    # =========================================================================
    vis_img = Image.open(qual_dir / "06_spatial_visium_overlay" / "spatial_visium_he.png").convert("RGB")
    vis_mat = np.load(qual_dir / "06_spatial_visium_overlay" / "spatial_visium_matrix.npz")
    coords = vis_mat["coords_xy"]
    genes = [str(g) for g in vis_mat["genes"]]
    x0, y0 = col_xs[2], row_ys[1]
    draw_card(
        fig, x0, y0, col_w, row_h,
        "f", "10x Visium Mouse Brain",
        f"{len(coords):,} spots · raw UMI counts on real H&E",
        badge_accent=EMERALD,
    )
    vis_pair_w = (col_w - 2 * pad_x - 0.036) / 2.0
    tile_h = 0.285
    # Crop the section to the tile shape so both views fill the card without distortion
    fig_w, fig_h = fig.get_size_inches()
    aspect = (vis_pair_w * fig_w) / (tile_h * fig_h)
    (cx, cy), (span_x, span_y) = (coords.min(axis=0) + coords.max(axis=0)) / 2.0, np.ptp(coords, axis=0) + 70.0
    crop_h = max(span_y, span_x / aspect)
    crop_w = crop_h * aspect
    gene_pair = [("Hpca", "hippocampus"), ("Mbp", "white matter")]
    norm = LogNorm(vmin=10.0, vmax=600.0, clip=True)
    # Marker area in points^2 for a disc 1.5x the physical spot radius
    pt_per_px = tile_h * fig_h * 72.0 / crop_h
    spot_area = math.pi * (float(vis_mat["spot_radius_px"]) * 1.5 * pt_per_px) ** 2
    for gi, (gname, region) in enumerate(gene_pair):
        vals = np.maximum(vis_mat["expr"][:, genes.index(gname)], 1.0)
        ax_g = fig.add_axes([x0 + pad_x + gi * (vis_pair_w + 0.006), y0 + 0.062, vis_pair_w, tile_h], zorder=3)
        ax_g.imshow(vis_img, interpolation="bilinear")
        # Low counts stay transparent so the tissue remains visible
        alpha = 0.22 + 0.74 * np.asarray(norm(vals))
        ax_g.scatter(coords[:, 0], coords[:, 1], c=vals, cmap="viridis", norm=norm, s=spot_area, alpha=alpha, linewidths=0, zorder=4)
        ax_g.set_xlim(cx - crop_w / 2.0, cx + crop_w / 2.0)
        ax_g.set_ylim(cy + crop_h / 2.0, cy - crop_h / 2.0)
        setup_img_ax(ax_g, border_color=EMERALD if gi == 0 else HAIRLINE, lw=1.2 if gi == 0 else 0.85)
        ax_g.set_title(f"{gname} ({region})", fontsize=9.5, fontweight="bold", color=EMERALD if gi == 0 else COMP_TEXT, pad=5)

    cax = fig.add_axes([x0 + pad_x + 2 * vis_pair_w + 0.013, y0 + 0.088, 0.0085, 0.232], zorder=4)
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap="viridis"), cax=cax)
    cb.outline.set_edgecolor(HAIRLINE)
    cb.outline.set_linewidth(0.8)
    cb.set_ticks([10, 50, 200, 600], labels=["10", "50", "200", "600"])
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=9.5, colors=MUTED, length=2.5, pad=2.0)

    return finish_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qual-dir", type=Path, default=Path("qualitative"), help="Directory containing the 6 qualitative bundles")
    parser.add_argument("--out", type=Path, default=Path("docs/benchmarks/pixelogy-qualitative-visual-grid.png"))
    parser.add_argument("--overlap-meta", type=Path, default=None, help="Optional JSON path to record/merge figure QC metadata")
    args = parser.parse_args()

    configure_style()
    try:
        qc_entry = build_qualitative_grid(args.qual_dir, args.out)
        if args.overlap_meta is not None:
            merge_overlap_meta(args.overlap_meta, [qc_entry])
    except Exception as exc:
        print(f"QC FAILURE: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
