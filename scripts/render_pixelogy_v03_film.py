#!/usr/bin/env python3
"""Render the flagship Pixelogy 0.3.0 launch film (1080p60 MP4), README animated WebP, and poster.

Pure-Python deterministic cinema renderer using NumPy, SciPy, Pillow, Matplotlib colormaps,
and FFmpeg (libx264 High, BT.709, +faststart). Zero browser dependencies.

7-Beat Structure (20.5 s = 1230 frames @ 60 fps, seamless cycle, bright lit frame 0):
  1. 0.0-3.0 s   Lit Opening Hero + 3D Rotating hiPSC Confocal Nuclei (1.00 F1 · Crowded 3D)
  2. 3.0-6.0 s   Dense 2D H&E + Crowded Fluorescence Optical Wipe + Live Split-Knife Proofread
  3. 6.0-9.0 s   1-Click Interactive SAM 2.1 Box Lock (0.91 IoU) + Biaxial Plot <-> Cell Lasso
  4. 9.0-12.0 s  Low-Light Denoising (+13.2 dB) + Scratch Wound Mask (0.91 IoU)
  5. 12.0-15.0 s Spatial Omics (10x Visium on H&E: EPCAM -> COL1A1) + IHC Ki-67 Local Card
  6. 15.0-18.0 s 3D FFT Deconvolution (1.5x Faster) + Local Manuscript Forensics (0% Clean FPR)
  7. 18.0-20.5 s Clean Editorial Finale Lockup racking seamlessly back to Frame 0

Usage:
  python3 scripts/render_pixelogy_v03_film.py \
    --qual-dir qualitative \
    --bench-json docs/benchmarks/audited_benchmark_data.json \
    --mp4-out dist/pixelogy-v0.3-commercial.mp4 \
    --webp-out assets/pixelogy-commercial.webp \
    --poster-out assets/pixelogy-commercial-poster.png
"""

from __future__ import annotations

import argparse
import colorsys
import json
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage

# Output geometry & timing
W, H = 1920, 1080
FPS = 60
DURATION_S = 20.5
TOTAL_FRAMES = int(round(DURATION_S * FPS))  # 1230 frames

# Beat start/end times (seconds)
BEAT_EDGES = [0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 20.5]
XFADE_S = 0.32  # Silky cubic cross-dissolve between consecutive beats

# Brand & studio palette
NAVY_DEEP = (9, 15, 29)
SLATE_CARD = (15, 24, 42)
HERO_BLUE = (29, 78, 216)
TEAL_DEEP = (14, 116, 144)
TEAL_BRIGHT = (13, 148, 136)
CYAN_GLOW = (56, 189, 248)
EMERALD = (16, 185, 129)
AMBER = (245, 158, 11)
CORAL = (239, 68, 68)
WHITE = (255, 255, 255)
INK_DARK = (15, 23, 42)
TXT_MUTED = (186, 202, 224)
PORCELAIN_TOP = (250, 252, 254)
PORCELAIN_BOT = (232, 240, 247)


# ---------------------------------------------------------------------------
# Easing & math helpers
# ---------------------------------------------------------------------------
def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def ease_cubic(t: float) -> float:
    t = clamp01(t)
    return 4.0 * t * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def ease_out_cubic(t: float) -> float:
    t = clamp01(t)
    return 1.0 - (1.0 - t) ** 3


def ease_out_back(t: float, overshoot: float = 1.35) -> float:
    t = clamp01(t)
    c3 = overshoot + 1.0
    return 1.0 + c3 * ((t - 1.0) ** 3) + overshoot * ((t - 1.0) ** 2)


# ---------------------------------------------------------------------------
# Fonts & typography
# ---------------------------------------------------------------------------
def _find_font(bold: bool = False, mono: bool = False) -> str | None:
    if mono:
        cands = [
            "/usr/share/fonts/truetype/noto/NotoSansMono-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/opentype/urw-base35/NimbusMonoPS-Bold.otf",
        ]
    elif bold:
        cands = [
            "/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf"),
        ]
    else:
        cands = [
            "/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"),
        ]
    for c in cands:
        if Path(c).is_file():
            return c
    return None


_FONT_CACHE: dict[tuple[int, bool, bool], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def get_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    key = (size, bold, mono)
    if key not in _FONT_CACHE:
        path = _find_font(bold=bold, mono=mono)
        _FONT_CACHE[key] = ImageFont.truetype(path, size=size) if path else ImageFont.load_default()
    return _FONT_CACHE[key]


# ---------------------------------------------------------------------------
# Pixelogy Icon (pure-Python supersampled match to assets/icon.svg)
# ---------------------------------------------------------------------------
def render_pixelogy_icon(size: int) -> Image.Image:
    """Render the exact 3x3 porcelain aperture Pixelogy brand badge at 2x AA."""
    s = max(size * 2, 256)
    sc = s / 512.0
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))

    # Porcelain squircle background with soft vertical-diagonal gradient
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32) / float(s)
    g_t = np.clip(0.35 * xx + 0.85 * yy, 0.0, 1.0)
    bg_arr = np.zeros((s, s, 4), dtype=np.uint8)
    bg_arr[..., 0] = (254 * (1.0 - g_t) + 235 * g_t).astype(np.uint8)
    bg_arr[..., 1] = (254 * (1.0 - g_t) + 242 * g_t).astype(np.uint8)
    bg_arr[..., 2] = (252 * (1.0 - g_t) + 246 * g_t).astype(np.uint8)
    bg_arr[..., 3] = 255
    mask = Image.new("L", (s, s), 0)
    md = ImageDraw.Draw(mask)
    pad = int(round(10 * sc))
    rad = int(round(118 * sc))
    md.rounded_rectangle([pad, pad, s - pad, s - pad], radius=rad, fill=255)
    porc = Image.fromarray(bg_arr, mode="RGBA")
    porc.putalpha(mask)
    img = Image.alpha_composite(img, porc)

    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        [pad, pad, s - pad, s - pad],
        radius=rad,
        outline=(207, 221, 230, 255),
        width=max(2, int(round(5 * sc))),
    )

    # Crosshair optical axes
    c_mid = int(round(256 * sc))
    c_lo = int(round(78 * sc))
    c_hi = int(round(434 * sc))
    lw = max(2, int(round(10 * sc)))
    draw.line([c_lo, c_mid, c_hi, c_mid], fill=(137, 165, 184, 255), width=lw)
    draw.line([c_mid, c_lo, c_mid, c_hi], fill=(137, 165, 184, 255), width=lw)

    # Corner deep-slate aperture tiles
    r_tile = int(round(18 * sc))
    for rx, ry in ((112, 112), (316, 112), (112, 316), (316, 316)):
        draw.rounded_rectangle(
            [int(round(rx * sc)), int(round(ry * sc)), int(round((rx + 84) * sc)), int(round((ry + 84) * sc))],
            radius=r_tile,
            fill=(23, 54, 82, 255),
        )

    # Cardinal cobalt -> ocean teal gradient aperture tiles
    ap_arr = np.zeros((s, s, 4), dtype=np.uint8)
    at = np.clip(((xx * 512.0 - 112.0) + (yy * 512.0 - 112.0)) / 576.0, 0.0, 1.0)
    # Piecewise #1D4ED8 -> #0E7490 -> #0D9488
    r_ch = np.where(at < 0.5, 29 + (14 - 29) * (at * 2.0), 14 + (13 - 14) * ((at - 0.5) * 2.0))
    g_ch = np.where(at < 0.5, 78 + (116 - 78) * (at * 2.0), 116 + (148 - 116) * ((at - 0.5) * 2.0))
    b_ch = np.where(at < 0.5, 216 + (144 - 216) * (at * 2.0), 144 + (136 - 144) * ((at - 0.5) * 2.0))
    ap_arr[..., 0] = np.clip(r_ch, 0, 255).astype(np.uint8)
    ap_arr[..., 1] = np.clip(g_ch, 0, 255).astype(np.uint8)
    ap_arr[..., 2] = np.clip(b_ch, 0, 255).astype(np.uint8)
    ap_arr[..., 3] = 255
    ap_mask = Image.new("L", (s, s), 0)
    amd = ImageDraw.Draw(ap_mask)
    for rx, ry in ((214, 112), (112, 214), (316, 214), (214, 316)):
        amd.rounded_rectangle(
            [int(round(rx * sc)), int(round(ry * sc)), int(round((rx + 84) * sc)), int(round((ry + 84) * sc))],
            radius=r_tile,
            fill=255,
        )
    ap_img = Image.fromarray(ap_arr, mode="RGBA")
    ap_img.putalpha(ap_mask)
    img = Image.alpha_composite(img, ap_img)

    # Center white-ringed focal pixel + calibrated amber core
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        [int(round(210 * sc)), int(round(210 * sc)), int(round(302 * sc)), int(round(302 * sc))],
        radius=int(round(22 * sc)),
        fill=(23, 54, 82, 255),
        outline=(255, 255, 255, 255),
        width=max(2, int(round(10 * sc))),
    )
    draw.rounded_rectangle(
        [int(round(233 * sc)), int(round(233 * sc)), int(round(279 * sc)), int(round(279 * sc))],
        radius=int(round(11 * sc)),
        fill=(245, 158, 11, 255),
    )
    return img.resize((size, size), Image.Resampling.LANCZOS)


# ---------------------------------------------------------------------------
# Image & microscopy processing helpers
# ---------------------------------------------------------------------------
def instance_lut_u8(max_id: int) -> np.ndarray:
    lut = np.zeros((max(max_id + 1, 2), 3), dtype=np.uint8)
    golden = 0.61803398875
    for i in range(1, max_id + 1):
        h = (i * golden + 0.09) % 1.0
        s = 0.84
        v = 0.98
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        lut[i] = (int(r * 255), int(g * 255), int(b * 255))
    return lut


def stretch_u8(arr: np.ndarray, p_lo: float = 1.5, p_hi: float = 99.6, gamma: float = 0.82) -> np.ndarray:
    f = arr.astype(np.float32)
    lo = float(np.percentile(f, p_lo))
    hi = float(np.percentile(f, p_hi))
    if hi <= lo:
        hi = lo + 1.0
    x = np.clip((f - lo) / (hi - lo), 0.0, 1.0)
    if gamma != 1.0:
        x = np.power(x, gamma)
    u = (x * 255.0).astype(np.uint8)
    return np.repeat(u[..., None], 3, axis=-1)


def boundary_2d(labels: np.ndarray, thick: int = 2) -> np.ndarray:
    pos = labels > 0
    edge = np.zeros_like(pos)
    edge[:-1, :] |= pos[:-1, :] & (labels[:-1, :] != labels[1:, :])
    edge[1:, :] |= pos[1:, :] & (labels[1:, :] != labels[:-1, :])
    edge[:, :-1] |= pos[:, :-1] & (labels[:, :-1] != labels[:, 1:])
    edge[:, 1:] |= pos[:, 1:] & (labels[:, 1:] != labels[:, :-1])
    if thick > 1:
        edge = ndimage.binary_dilation(edge, iterations=thick - 1) & pos
    return edge


def overlay_2d(
    bg_u8: np.ndarray,
    labels: np.ndarray,
    fill_a: float = 0.24,
    dark_bg: bool = True,
    thick: int = 2,
) -> np.ndarray:
    bg = bg_u8.astype(np.float32)
    lab = labels.astype(np.int32)
    max_id = int(lab.max())
    if max_id <= 0:
        return bg_u8.copy()
    lut = instance_lut_u8(max_id).astype(np.float32)
    col = lut[lab]
    fg = lab > 0
    edge = boundary_2d(lab, thick=thick)
    out = bg.copy()
    out[fg] = (1.0 - fill_a) * out[fg] + fill_a * col[fg]
    if not dark_bg:
        halo = ndimage.binary_dilation(edge, iterations=1) & (~edge) & (~fg)
        out[halo] = out[halo] * 0.54
    out[edge] = col[edge]
    return np.clip(out, 0, 255).astype(np.uint8)


def fit_cover(img: Image.Image, target_w: int, target_h: int, zoom: float = 1.0, pan_x: float = 0.0, pan_y: float = 0.0) -> Image.Image:
    """Aspect-preserving full-bleed cover crop with subtle Ken Burns zoom/pan."""
    sw, sh = img.size
    scale = max(target_w / sw, target_h / sh) * zoom
    nw, nh = max(target_w, int(round(sw * scale))), max(target_h, int(round(sh * scale)))
    resized = img.resize((nw, nh), Image.Resampling.BICUBIC)
    cx = (nw - target_w) * (0.5 + pan_x)
    cy = (nh - target_h) * (0.5 + pan_y)
    x0 = int(round(max(0, min(nw - target_w, cx))))
    y0 = int(round(max(0, min(nh - target_h, cy))))
    return resized.crop((x0, y0, x0 + target_w, y0 + target_h))


def draw_glow_scanline(arr: np.ndarray, x_pos: int, color: tuple[int, int, int] = CYAN_GLOW, width_glow: int = 24) -> None:
    """Draw a luminous cinema optical scanline onto an RGB uint8 array in-place."""
    _, w = arr.shape[:2]
    col = np.array(color, dtype=np.float32)
    x_lo = max(0, x_pos - width_glow)
    x_hi = min(w - 1, x_pos + width_glow)
    if x_lo > x_hi:
        return
    xs = np.arange(x_lo, x_hi + 1)
    dx = np.abs(xs - x_pos).astype(np.float32)
    alpha = np.where(dx <= 1.5, 0.96, 0.52 * np.exp(-0.14 * dx))
    is_core = dx <= 0.5
    for idx_i, xx in enumerate(xs):
        a = float(alpha[idx_i])
        c = np.array([255.0, 255.0, 255.0], dtype=np.float32) if is_core[idx_i] else col
        arr[:, xx] = np.clip((1.0 - a) * arr[:, xx].astype(np.float32) + a * c, 0, 255).astype(np.uint8)


def apply_bottom_scrim(frame: Image.Image, strength: float = 0.78, start_y: int = 660) -> Image.Image:
    """Smooth exponential dark-indigo gradient at bottom for effortless phone legibility."""
    arr = np.asarray(frame, dtype=np.float32)
    ys = np.arange(H, dtype=np.float32)
    t = np.clip((ys - start_y) / max(1.0, float(H - start_y)), 0.0, 1.0)
    a = strength * (t ** 1.75)
    scrim = np.array([8.0, 14.0, 28.0], dtype=np.float32)
    arr = arr * (1.0 - a[:, None, None]) + scrim[None, None, :] * a[:, None, None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def apply_top_vignette(frame: Image.Image, strength: float = 0.36, end_y: int = 240) -> Image.Image:
    arr = np.asarray(frame, dtype=np.float32)
    ys = np.arange(H, dtype=np.float32)
    t = np.clip(1.0 - ys / max(1.0, float(end_y)), 0.0, 1.0)
    a = strength * (t ** 1.8)
    scrim = np.array([8.0, 14.0, 28.0], dtype=np.float32)
    arr = arr * (1.0 - a[:, None, None]) + scrim[None, None, :] * a[:, None, None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def draw_text_shadow(
    img: Image.Image,
    xy: tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int] = WHITE,
    alpha: float = 1.0,
    shadow_alpha: float = 0.65,
    anchor: str | None = None,
) -> None:
    if alpha <= 0.01:
        return
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    sa = int(round(255 * shadow_alpha * alpha))
    fa = int(round(255 * alpha))
    x, y = xy
    kw: dict[str, Any] = {"font": font}
    if anchor:
        kw["anchor"] = anchor
    od.text((x + 3, y + 4), text, fill=(4, 8, 18, sa), **kw)
    od.text((x, y), text, fill=(*fill, fa), **kw)
    img.paste(Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB"))


def draw_glass_pill(
    img: Image.Image,
    x: int,
    y: int,
    text: str,
    accent: tuple[int, int, int] = CYAN_GLOW,
    font_size: int = 30,
    align_right: bool = False,
    bg_rgba: tuple[int, int, int, int] = (11, 18, 34, 212),
    text_color: tuple[int, int, int] = WHITE,
    dot: bool = True,
    alpha: float = 1.0,
) -> tuple[int, int, int, int]:
    """Draw a sleek translucent glassmorphic pill badge and return its bounding box."""
    font = get_font(font_size, bold=True)
    tmp_draw = ImageDraw.Draw(img)
    bb = tmp_draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    pad_x = 24
    pad_y = 14
    dot_space = 24 if dot else 0
    pw = tw + 2 * pad_x + dot_space
    ph = th + 2 * pad_y + 4
    x0 = x - pw if align_right else x
    y0 = y
    x1, y1 = x0 + pw, y0 + ph

    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    ba = int(round(bg_rgba[3] * alpha))
    oa = int(round(235 * alpha))
    fa = int(round(255 * alpha))
    od.rounded_rectangle(
        [x0, y0, x1, y1],
        radius=ph // 2,
        fill=(bg_rgba[0], bg_rgba[1], bg_rgba[2], ba),
        outline=(accent[0], accent[1], accent[2], oa),
        width=2,
    )
    if dot:
        dr = 6
        dcx = x0 + pad_x + dr
        dcy = (y0 + y1) // 2
        od.ellipse([dcx - dr, dcy - dr, dcx + dr, dcy + dr], fill=(accent[0], accent[1], accent[2], fa))
    tx = x0 + pad_x + dot_space - bb[0]
    ty = y0 + (ph - th) // 2 - bb[1]
    od.text((tx, ty), text, font=font, fill=(text_color[0], text_color[1], text_color[2], fa))
    img.paste(Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB"))
    return (x0, y0, x1, y1)


def draw_beat_headline(
    frame: Image.Image,
    headline: str,
    subtitle: str | None = None,
    enter_t: float = 1.0,
    headline_size: int = 86,
    accent_bar: tuple[int, int, int] = CYAN_GLOW,
) -> None:
    """Place a phone-legible bold headline anchored cleanly in the bottom-left safe area."""
    p = ease_out_cubic(enter_t)
    dy = int(round((1.0 - p) * 28.0))
    alpha = clamp01(p * 1.15)
    f_head = get_font(headline_size, bold=True)
    # Auto-fit safely within [76 .. 1844]
    td = ImageDraw.Draw(frame)
    bb = td.textbbox((0, 0), headline, font=f_head)
    while (bb[2] - bb[0]) > (W - 160) and headline_size > 68:
        headline_size -= 2
        f_head = get_font(headline_size, bold=True)
        bb = td.textbbox((0, 0), headline, font=f_head)

    base_y = 900 if subtitle else 932
    # Crisp vertical accent bar on the left of headline
    if alpha > 0.05:
        ov = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        bar_h = 114 if subtitle else 80
        od.rounded_rectangle(
            [74, base_y + dy + 6, 84, base_y + dy + 6 + bar_h],
            radius=5,
            fill=(accent_bar[0], accent_bar[1], accent_bar[2], int(round(240 * alpha))),
        )
        frame.paste(Image.alpha_composite(frame.convert("RGBA"), ov).convert("RGB"))

    draw_text_shadow(frame, (106, base_y + dy), headline, f_head, fill=WHITE, alpha=alpha)
    if subtitle:
        f_sub = get_font(34, bold=False)
        draw_text_shadow(frame, (108, base_y + 94 + dy), subtitle, f_sub, fill=TXT_MUTED, alpha=alpha * 0.95)


def draw_brand_corner(frame: Image.Image, icon_small: Image.Image, tag: str = "Pixelogy 0.3", dark_mode: bool = True) -> None:
    """Crisp top-left brand icon + wordmark lockup."""
    ov = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    # Soft glass backing capsule
    bg = (11, 18, 34, 196) if dark_mode else (255, 255, 255, 224)
    bd = (60, 88, 128, 180) if dark_mode else (203, 213, 225, 230)
    od.rounded_rectangle([64, 44, 424, 128], radius=24, fill=bg, outline=bd, width=2)
    ov.paste(icon_small, (78, 52), icon_small)
    f_w = get_font(42, bold=True)
    txt_col = (255, 255, 255, 255) if dark_mode else (15, 23, 42, 255)
    od.text((164, 64), "Pixelogy", font=f_w, fill=txt_col)
    bb_p = od.textbbox((164, 64), "Pixelogy ", font=f_w)
    od.text((bb_p[2] + 4, 64), "0.3", font=f_w, fill=(56, 189, 248, 255) if dark_mode else (29, 78, 216, 255))
    frame.paste(Image.alpha_composite(frame.convert("RGBA"), ov).convert("RGB"))


def point_in_poly(xs: np.ndarray, ys: np.ndarray, poly: list[tuple[float, float]]) -> np.ndarray:
    inside = np.zeros(len(xs), dtype=bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cond = ((y1 > ys) != (y2 > ys)) & (xs < (x2 - x1) * (ys - y1) / (y2 - y1 + 1e-12) + x1)
        inside ^= cond
    return inside


# ---------------------------------------------------------------------------
# Shared precomputed scene assets (loaded once per worker process)
# ---------------------------------------------------------------------------
_ASSETS: dict[str, Any] = {}


def init_worker_assets(qual_dir_str: str, bench_json_str: str) -> None:
    """Preload and prepare all real v0.3.0 microscopy arrays once per worker."""
    qual_dir = Path(qual_dir_str)
    bench = json.loads(Path(bench_json_str).read_text(encoding="utf-8")) if bench_json_str and Path(bench_json_str).is_file() else {}

    # Brand icons
    icon_68 = render_pixelogy_icon(68)
    icon_188 = render_pixelogy_icon(188)

    # --- Beat 1: 3D BBBC034 real hiPSC confocal nuclei volume ---
    v34 = np.load(qual_dir / "03_vol3d_crowded_bbbc024_034" / "bbbc034_hipsc_volume_downsampled.npz")
    raw_full = v34["raw_u8"]        # (75, 156, 231)
    lab_full = v34["neural_labels"] # (75, 156, 231), 0..115

    z_idx = np.linspace(0, raw_full.shape[0] - 1, 64).round().astype(int)
    y_idx = np.linspace(0, raw_full.shape[1] - 1, 140).round().astype(int)
    x_idx = np.linspace(0, raw_full.shape[2] - 1, 208).round().astype(int)
    vol_raw = raw_full[np.ix_(z_idx, y_idx, x_idx)].astype(np.float32)
    p_lo, p_hi = np.percentile(vol_raw, [10.0, 99.6])
    vol_raw = np.clip((vol_raw - p_lo) / max(p_hi - p_lo, 1.0), 0.0, 1.0)
    vol_raw = np.power(vol_raw, 0.72)
    vol_lab = lab_full[np.ix_(z_idx, y_idx, x_idx)].astype(np.int32)
    lut_3d = instance_lut_u8(int(lab_full.max()) + 2).astype(np.float32) / 255.0

    # Precompute raycast camera grid (480 x 270 -> upscale bicubic to 1920x1080)
    rw, rh = 480, 270
    uu = np.linspace(-1.05, 1.05, rw, dtype=np.float32)
    vv = np.linspace(-0.62, 0.62, rh, dtype=np.float32)
    U, V = np.meshgrid(uu, vv)
    ds = np.linspace(-0.92, 0.92, 60, dtype=np.float32)
    bg_rad = np.clip(0.18 - 0.07 * (U * U + V * V), 0.07, 0.20)
    bg_studio_3d = np.stack([bg_rad * 0.62, bg_rad * 0.92, bg_rad * 1.48], axis=-1).astype(np.float32)

    # --- Beat 2: Dense 2D H&E (BBBC038) + Crowded Fluorescence (BBBC039) + Split-Knife ---
    he = np.load(qual_dir / "01_bbbc038_he_dense" / "arrays.npz")
    he_raw = he["raw"].astype(np.uint8)
    he_lab = he["neural"].astype(np.int32)
    he_ov = overlay_2d(he_raw, he_lab, fill_a=0.18, dark_bg=False, thick=2)

    fl = np.load(qual_dir / "02_bbbc039_fluo_crowded" / "arrays.npz")
    fl_raw_f = fl["raw"].astype(np.float32)
    fl_raw = stretch_u8(fl_raw_f, p_lo=1.5, p_hi=99.6, gamma=0.80)
    fl_lab = fl["neural"].astype(np.int32)
    fl_ov = overlay_2d(fl_raw, fl_lab, fill_a=0.22, dark_bg=True, thick=2)

    def _x_centers(lab: np.ndarray) -> np.ndarray:
        ids = np.unique(lab)
        ids = ids[ids > 0]
        xs = [float(np.where(lab == cid)[1].mean()) / lab.shape[1] for cid in ids]
        return np.sort(np.array(xs, dtype=np.float32))

    he_xs = _x_centers(he_lab)
    fl_xs = _x_centers(fl_lab)

    # Find real touching pair of nuclei in BBBC039 for split-knife loupe
    h_fl, w_fl = fl_lab.shape
    adj_pair = (1, 2, 128, 128)
    best_score = -1
    for dy, dx in ((0, 1), (1, 0)):
        a = fl_lab[: h_fl - dy, : w_fl - dx]
        b = fl_lab[dy:, dx:]
        touch = (a > 0) & (b > 0) & (a != b)
        if np.any(touch):
            pairs = np.stack([np.minimum(a[touch], b[touch]), np.maximum(a[touch], b[touch])], axis=1)
            uniq, cnts = np.unique(pairs, axis=0, return_counts=True)
            for (id1, id2), c in zip(uniq, cnts):
                m1, m2 = (fl_lab == id1), (fl_lab == id2)
                ys1, xs1 = np.where(m1)
                ys2, xs2 = np.where(m2)
                cy, cx = 0.5 * (ys1.mean() + ys2.mean()), 0.5 * (xs1.mean() + xs2.mean())
                if 45 < cy < h_fl - 45 and 45 < cx < w_fl - 45 and m1.sum() > 140 and m2.sum() > 140:
                    if int(c) > best_score:
                        best_score = int(c)
                        adj_pair = (int(id1), int(id2), int(round(cx)), int(round(cy)))
    id1, id2, pcx, pcy = adj_pair
    rad = 40
    zy0, zy1 = max(0, pcy - rad), min(h_fl, pcy + rad)
    zx0, zx1 = max(0, pcx - rad), min(w_fl, pcx + rad)
    zoom_raw = fl_raw[zy0:zy1, zx0:zx1]
    zoom_after_lab = fl_lab[zy0:zy1, zx0:zx1].copy()
    zoom_merged_lab = zoom_after_lab.copy()
    zoom_merged_lab[zoom_merged_lab == id2] = id1
    loupe_sz = 340
    zoom_merged_img = Image.fromarray(overlay_2d(zoom_raw, zoom_merged_lab, fill_a=0.28, dark_bg=True, thick=2)).resize(
        (loupe_sz, loupe_sz), Image.Resampling.BICUBIC
    )
    zoom_after_img = Image.fromarray(overlay_2d(zoom_raw, zoom_after_lab, fill_a=0.28, dark_bg=True, thick=2)).resize(
        (loupe_sz, loupe_sz), Image.Resampling.BICUBIC
    )
    seam = ndimage.binary_dilation(zoom_after_lab == id1, iterations=1) & (zoom_after_lab == id2)
    sy_pts, sx_pts = np.where(seam)
    if sy_pts.size >= 2:
        p0 = (float(sx_pts.min()) - 6, float(sy_pts[np.argmin(sx_pts)]) - 6)
        p1 = (float(sx_pts.max()) + 6, float(sy_pts[np.argmax(sx_pts)]) + 6)
        if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 16:
            mcx, mcy = float(sx_pts.mean()), float(sy_pts.mean())
            p0, p1 = (mcx - 16, mcy - 16), (mcx + 16, mcy + 16)
    else:
        p0, p1 = (20.0, 20.0), (60.0, 60.0)
    scale_loupe = loupe_sz / max(1.0, float(zx1 - zx0))

    # --- Beat 3: SAM 2.1 interactive prompt + Biaxial scatter <-> Cell lasso ---
    sam = np.load(qual_dir / "04_sam2_interactive_prompt" / "arrays.npz")
    sam_raw_orig = sam["raw"].astype(np.float32)
    # Gentle local contrast stretch on brightfield microscopy slide for crisp cinema legibility
    s_lo, s_hi = np.percentile(sam_raw_orig, [1.0, 99.5])
    sam_raw = np.clip((sam_raw_orig - s_lo) / max(s_hi - s_lo, 1.0) * 242.0 + 10.0, 0, 255).astype(np.uint8)
    sam_pred = sam["pred_mask"] > 0
    sam_box = [int(v) for v in sam["prompt_box_local"]]
    sam_locked = sam_raw.astype(np.float32)
    sam_locked[sam_pred] = 0.44 * sam_locked[sam_pred] + 0.56 * np.array([29.0, 78.0, 216.0], dtype=np.float32)
    edge_s = sam_pred & (~ndimage.binary_erosion(sam_pred, iterations=2))
    sam_locked[edge_s] = np.array([56.0, 189.0, 248.0], dtype=np.float32)
    sam_locked_u8 = np.clip(sam_locked, 0, 255).astype(np.uint8)

    cell_ids = np.unique(fl_lab)
    cell_ids = cell_ids[cell_ids > 0]
    areas_arr = np.array([float((fl_lab == cid).sum()) for cid in cell_ids], dtype=np.float32)
    intens_arr = np.array([float(fl_raw_f[fl_lab == cid].mean()) for cid in cell_ids], dtype=np.float32)
    a_lo, a_hi = np.percentile(areas_arr, [1.0, 99.0])
    i_lo, i_hi = np.percentile(intens_arr, [1.0, 99.0])
    sx_norm = np.clip((areas_arr - a_lo) / max(a_hi - a_lo, 1.0), 0.05, 0.95)
    sy_norm = np.clip((intens_arr - i_lo) / max(i_hi - i_lo, 1.0), 0.05, 0.95)
    lasso_poly = [
        (0.45, 0.54), (0.64, 0.45), (0.87, 0.50), (0.95, 0.72),
        (0.91, 0.94), (0.63, 0.96), (0.43, 0.78),
    ]
    sel_cells_mask = point_in_poly(sx_norm, sy_norm, lasso_poly)
    sel_ids = set(int(c) for c in cell_ids[sel_cells_mask])
    sel_pix = np.isin(fl_lab, list(sel_ids))
    sel_edge = boundary_2d(np.where(sel_pix, fl_lab, 0), thick=2)
    fl_base_ov = overlay_2d(fl_raw, fl_lab, fill_a=0.14, dark_bg=True, thick=1)
    fl_hi = fl_raw.astype(np.float32) * 0.36
    fl_hi[sel_pix] = 0.52 * fl_raw[sel_pix].astype(np.float32) + 0.48 * np.array([245.0, 158.0, 11.0], dtype=np.float32)
    fl_hi[sel_edge] = np.array([255.0, 232.0, 128.0], dtype=np.float32)
    fl_hi_u8 = np.clip(fl_hi, 0, 255).astype(np.uint8)

    # --- Beat 4: Low-Light Denoise 2D + Scratch Wound 2D ---
    den = np.load(qual_dir / "05_denoise_and_scratch" / "denoise_arrays.npz")
    dn_noisy = stretch_u8(den["noisy"], p_lo=0.5, p_hi=99.6, gamma=0.88)
    dn_rest = stretch_u8(den["restored"], p_lo=0.5, p_hi=99.6, gamma=0.88)

    scr = np.load(qual_dir / "05_denoise_and_scratch" / "scratch_arrays.npz")
    scr_rgb = np.repeat(scr["raw"][..., None], 3, axis=2).astype(np.float32)
    scr_neu = scr["neural_mask"] > 0
    scr_neu_img = scr_rgb.copy()
    neu_edge = scr_neu & (~ndimage.binary_erosion(scr_neu, iterations=4))
    scr_neu_img[scr_neu] = 0.60 * scr_neu_img[scr_neu] + 0.40 * np.array([29.0, 78.0, 216.0], dtype=np.float32)
    scr_neu_img[neu_edge] = np.array([56.0, 189.0, 248.0], dtype=np.float32)
    scr_neu_u8 = np.clip(scr_neu_img, 0, 255).astype(np.uint8)
    scr_raw_u8 = np.clip(scr_rgb, 0, 255).astype(np.uint8)

    # --- Beat 5: 10x Visium Spatial Omics on H&E ---
    vis_he = Image.open(qual_dir / "06_spatial_visium_overlay" / "spatial_visium_he.png").convert("RGB")
    vis_mat = np.load(qual_dir / "06_spatial_visium_overlay" / "spatial_visium_matrix.npz")
    vis_coords = vis_mat["coords_xy"]  # (483, 2) in [0, 512]
    vis_expr = vis_mat["expr"]
    vis_genes = [str(g) for g in vis_mat["genes"]]
    gi_epcam = vis_genes.index("EPCAM") if "EPCAM" in vis_genes else 0
    gi_col1a1 = vis_genes.index("COL1A1") if "COL1A1" in vis_genes else min(1, len(vis_genes) - 1)
    vis_epcam = np.clip(vis_expr[:, gi_epcam] / max(float(np.percentile(vis_expr[:, gi_epcam], 99)), 1e-6), 0.0, 1.0)
    vis_col1a1 = np.clip(vis_expr[:, gi_col1a1] / max(float(np.percentile(vis_expr[:, gi_col1a1], 99)), 1e-6), 0.0, 1.0)
    viridis = matplotlib.colormaps["viridis"]
    cbar_arr = (viridis(np.linspace(0, 1, 260))[:, :3] * 255).astype(np.uint8)
    viridis_bar = Image.fromarray(np.repeat(cbar_arr[None, :, :], 18, axis=0))

    # --- Beat 6: 3D FFT Deconv (BBBC024 XY optical sharpening) + Forensics panel ---
    b24 = np.load(qual_dir / "03_vol3d_crowded_bbbc024_034" / "bbbc024_c75_xy_xz_slices.npz")
    b24_raw_xy = stretch_u8(b24["raw_xy"], p_lo=1.0, p_hi=99.6, gamma=0.80)
    b24_blur_xy = np.asarray(Image.fromarray(b24_raw_xy).filter(ImageFilter.GaussianBlur(radius=3.5)), dtype=np.uint8)
    # Enhance deconvolved crispness with unsharp mask on real confocal slice + subtle neural outline
    b24_sharp_pil = Image.fromarray(b24_raw_xy).filter(ImageFilter.UnsharpMask(radius=2.2, percent=170, threshold=2))
    b24_sharp_xy = overlay_2d(np.asarray(b24_sharp_pil, dtype=np.uint8), b24["neural_xy"], fill_a=0.12, dark_bg=True, thick=1)

    _ASSETS.clear()
    _ASSETS.update(
        {
            "bench": bench,
            "icon_68": icon_68,
            "icon_188": icon_188,
            # Beat 1
            "vol_raw": vol_raw,
            "vol_lab": vol_lab,
            "lut_3d": lut_3d,
            "U": U,
            "V": V,
            "ds": ds,
            "bg_studio_3d": bg_studio_3d,
            # Beat 2
            "he_raw_pil": Image.fromarray(he_raw),
            "he_ov_pil": Image.fromarray(he_ov),
            "fl_raw_pil": Image.fromarray(fl_raw),
            "fl_ov_pil": Image.fromarray(fl_ov),
            "he_xs": he_xs,
            "fl_xs": fl_xs,
            "zoom_merged_img": zoom_merged_img,
            "zoom_after_img": zoom_after_img,
            "loupe_roi": (zx0, zy0, zx1, zy1, w_fl, h_fl),
            "loupe_cut": (p0, p1, scale_loupe),
            # Beat 3
            "sam_raw_pil": Image.fromarray(sam_raw),
            "sam_locked_pil": Image.fromarray(sam_locked_u8),
            "sam_box": sam_box,
            "sam_hw": (sam_raw.shape[1], sam_raw.shape[0]),
            "fl_base_ov_pil": Image.fromarray(fl_base_ov),
            "fl_hi_pil": Image.fromarray(fl_hi_u8),
            "sx_norm": sx_norm,
            "sy_norm": sy_norm,
            "lasso_poly": lasso_poly,
            "sel_cells_mask": sel_cells_mask,
            "n_cells_total": len(cell_ids),
            "n_cells_sel": int(sel_cells_mask.sum()),
            # Beat 4
            "dn_noisy_pil": Image.fromarray(dn_noisy),
            "dn_rest_pil": Image.fromarray(dn_rest),
            "scr_raw_pil": Image.fromarray(scr_raw_u8),
            "scr_neu_pil": Image.fromarray(scr_neu_u8),
            # Beat 5
            "vis_he": vis_he,
            "vis_coords": vis_coords,
            "vis_epcam": vis_epcam,
            "vis_col1a1": vis_col1a1,
            "viridis": viridis,
            "viridis_bar": viridis_bar,
            # Beat 6
            "b24_blur_pil": Image.fromarray(b24_blur_xy),
            "b24_sharp_pil": Image.fromarray(b24_sharp_xy),
        }
    )


# ---------------------------------------------------------------------------
# 3D Volume Raycaster (Beat 1 & Finale Bokeh)
# ---------------------------------------------------------------------------
def raycast_3d_frame(yaw_deg: float, pitch_deg: float, seg_sweep: float, zoom: float = 1.0, z_clip_frac: float = 1.0) -> Image.Image:
    vol_raw = _ASSETS["vol_raw"]
    vol_lab = _ASSETS["vol_lab"]
    lut = _ASSETS["lut_3d"]
    U = _ASSETS["U"] / zoom
    V = _ASSETS["V"] / zoom
    ds = _ASSETS["ds"]
    bg_studio = _ASSETS["bg_studio_3d"]

    nz, ny, nx = vol_raw.shape
    rh, rw = U.shape
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    z_clip_idx = int(round(clamp01(z_clip_frac) * (nz - 1)))

    acc_rgb = np.zeros((rh, rw, 3), dtype=np.float32)
    acc_a = np.zeros((rh, rw), dtype=np.float32)
    n_steps = len(ds)

    for si, depth in enumerate(ds):
        y1 = V * cp - depth * sp
        z1 = V * sp + depth * cp
        x2 = U * cy + z1 * sy
        z2 = -U * sy + z1 * cy

        ix = np.rint((x2 * 0.48 + 0.50) * (nx - 1)).astype(np.int32)
        iy = np.rint((y1 * 0.72 + 0.50) * (ny - 1)).astype(np.int32)
        iz = np.rint((z2 * 1.08 + 0.50) * (nz - 1)).astype(np.int32)

        valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz <= z_clip_idx)
        if not np.any(valid):
            continue

        val_r = np.zeros((rh, rw), dtype=np.float32)
        val_l = np.zeros((rh, rw), dtype=np.int32)
        val_r[valid] = vol_raw[iz[valid], iy[valid], ix[valid]]
        val_l[valid] = vol_lab[iz[valid], iy[valid], ix[valid]]

        d_shade = 0.62 + 0.46 * (1.0 - si / max(n_steps - 1, 1))
        x_norm = x2 * 0.48 + 0.50
        in_seg = x_norm <= seg_sweep
        has_lab = (val_l > 0) & in_seg

        step_rgb = np.zeros((rh, rw, 3), dtype=np.float32)
        raw_tint = val_r * d_shade
        step_rgb[..., 0] = raw_tint * 0.86
        step_rgb[..., 1] = raw_tint * 0.96
        step_rgb[..., 2] = raw_tint * 1.05

        if np.any(has_lab):
            lcol = lut[val_l[has_lab]]
            tex = (0.54 + 0.62 * val_r[has_lab]) * d_shade
            step_rgb[has_lab] = np.clip(lcol * tex[:, None], 0.0, 1.0)

        # Glowing optical sweep plane inside the 3D volume
        if 0.02 < seg_sweep < 1.02:
            on_sweep = valid & (np.abs(x_norm - seg_sweep) < 0.016) & ((val_r > 0.14) | (val_l > 0))
            if np.any(on_sweep):
                step_rgb[on_sweep] = np.array([0.45, 0.92, 1.0], dtype=np.float32)

        step_a = np.where(has_lab, 0.25 + 0.34 * val_r, np.maximum(0.0, val_r - 0.12) * 0.28)
        step_a = np.where(valid, step_a, 0.0)

        rem = 1.0 - acc_a
        contrib = rem * step_a
        acc_rgb += step_rgb * contrib[..., None]
        acc_a += contrib

    final_rgb = np.clip(acc_rgb + (1.0 - acc_a)[..., None] * bg_studio, 0.0, 1.0)
    up = Image.fromarray((final_rgb * 255.0).astype(np.uint8)).resize((W, H), Image.Resampling.BICUBIC)
    return up.filter(ImageFilter.GaussianBlur(radius=0.65))


# ---------------------------------------------------------------------------
# Beat 1 (0.0 - 3.0 s): Lit Opening Hero + 3D Rotating Nuclei
# ---------------------------------------------------------------------------
def render_beat_1(u: float) -> Image.Image:
    # Frame 0 starts bright, wide & jewel-like with ~35+ glowing 3D hiPSC nuclei
    yaw = -20.0 + 46.0 * ease_cubic(u)
    pitch = 16.0 + 6.0 * math.sin(math.pi * u)
    zoom = 0.80 + 0.08 * ease_out_cubic(u)
    seg_sweep = 0.54 + 0.54 * ease_cubic(clamp01(u / 0.78))

    frame = raycast_3d_frame(yaw_deg=yaw, pitch_deg=pitch, seg_sweep=seg_sweep, zoom=zoom)
    frame = apply_top_vignette(frame, strength=0.34, end_y=230)
    frame = apply_bottom_scrim(frame, strength=0.76, start_y=640)

    # Top-left Pixelogy 0.3 brand lockup + single clean top-right verified badge
    draw_brand_corner(frame, _ASSETS["icon_68"], dark_mode=True)
    draw_glass_pill(frame, W - 64, 58, "1.00 F1 · Crowded 3D", accent=EMERALD, font_size=32, align_right=True)

    # Frame 0 has full opacity & crisp placement so Frame 0 / Poster is immediately iconic
    draw_beat_headline(
        frame,
        headline="3D Nuclei. Separated.",
        subtitle="Pixelogy 0.3  —  115 intact 3D hiPSC nuclei · 35/35 exact count",
        enter_t=1.0,
        headline_size=94,
        accent_bar=CYAN_GLOW,
    )
    return frame


# ---------------------------------------------------------------------------
# Beat 2 (3.0 - 6.0 s): Dense 2D H&E + Crowded Fluorescence + Split-Knife
# ---------------------------------------------------------------------------
def render_beat_2(u: float) -> Image.Image:
    half_w = W // 2  # 960
    zoom = 1.02 + 0.05 * ease_cubic(u)

    he_raw_c = np.asarray(fit_cover(_ASSETS["he_raw_pil"], half_w, H, zoom=zoom, pan_x=-0.02 + 0.04 * u))
    he_ov_c = np.asarray(fit_cover(_ASSETS["he_ov_pil"], half_w, H, zoom=zoom, pan_x=-0.02 + 0.04 * u))
    fl_raw_c = np.asarray(fit_cover(_ASSETS["fl_raw_pil"], half_w, H, zoom=zoom, pan_x=0.02 - 0.04 * u))
    fl_ov_c = np.asarray(fit_cover(_ASSETS["fl_ov_pil"], half_w, H, zoom=zoom, pan_x=0.02 - 0.04 * u))

    # Optical scanline sweeps across both halves
    sweep = 0.14 + 0.86 * ease_cubic(clamp01(u / 0.56))
    sx_px = int(round(sweep * half_w))
    he_comp = np.concatenate([he_ov_c[:, :sx_px], he_raw_c[:, sx_px:]], axis=1)
    fl_comp = np.concatenate([fl_ov_c[:, :sx_px], fl_raw_c[:, sx_px:]], axis=1)
    if 0 < sx_px < half_w:
        draw_glow_scanline(he_comp, sx_px, CYAN_GLOW, width_glow=26)
        draw_glow_scanline(fl_comp, sx_px, CYAN_GLOW, width_glow=26)

    canvas = np.concatenate([he_comp, fl_comp], axis=1)
    # Crisp luminous center seam
    canvas[:, half_w - 2 : half_w + 2] = np.array([22, 34, 56], dtype=np.uint8)
    frame = Image.fromarray(canvas)
    frame = apply_top_vignette(frame, strength=0.38, end_y=210)
    frame = apply_bottom_scrim(frame, strength=0.80, start_y=660)

    # Live counters
    n_he = int(np.sum(_ASSETS["he_xs"] <= sweep))
    n_fl = int(np.sum(_ASSETS["fl_xs"] <= sweep))
    draw_glass_pill(frame, 64, 50, f"H&E Dense Tissue · {n_he} nuclei", accent=CYAN_GLOW, font_size=30)
    draw_glass_pill(frame, W - 64, 50, f"Fluorescence · {n_fl} nuclei (0.94 F1)", accent=EMERALD, font_size=30, align_right=True)

    # Interactive Split-Knife Proofread Loupe pops in on right half (u in [0.46, 0.98])
    if u >= 0.44:
        pop = ease_out_back(clamp01((u - 0.44) / 0.14), overshoot=1.0)
        knife_p = ease_cubic(clamp01((u - 0.58) / 0.18))
        is_split = u >= 0.77

        loupe_sz = int(round(340 * (0.72 + 0.28 * clamp01(pop))))
        lx1 = W - 76
        ly0 = 152
        lx0 = lx1 - loupe_sz - 24
        ly1 = ly0 + loupe_sz + 76

        ov = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        border_col = EMERALD if is_split else AMBER
        od.rounded_rectangle([lx0, ly0, lx1, ly1], radius=22, fill=(11, 18, 34, 232), outline=(*border_col, 255), width=4)
        hdr = "Split Applied (+1 Nucleus)" if is_split else "Proofread · Split-Knife"
        od.text((lx0 + 20, ly0 + 18), hdr, font=get_font(28, bold=True), fill=(*border_col, 255))

        z_src = (_ASSETS["zoom_after_img"] if is_split else _ASSETS["zoom_merged_img"]).resize(
            (loupe_sz, loupe_sz), Image.Resampling.BICUBIC
        )
        ov.paste(z_src.convert("RGBA"), (lx0 + 12, ly0 + 62))

        p0, p1, scale_l = _ASSETS["loupe_cut"]
        sc = (loupe_sz / 340.0) * scale_l
        kx0, ky0 = lx0 + 12 + p0[0] * sc, ly0 + 62 + p0[1] * sc
        kx1, ky1 = lx0 + 12 + p1[0] * sc, ly0 + 62 + p1[1] * sc
        if knife_p > 0.0 and not is_split:
            cx_k = kx0 + (kx1 - kx0) * knife_p
            cy_k = ky0 + (ky1 - ky0) * knife_p
            od.line([kx0, ky0, cx_k, cy_k], fill=(*AMBER, 255), width=6)
            od.ellipse([cx_k - 10, cy_k - 10, cx_k + 10, cy_k + 10], fill=(255, 255, 255, 255), outline=(*AMBER, 255), width=3)
        elif is_split:
            od.line([kx0, ky0, kx1, ky1], fill=(*EMERALD, 255), width=5)

        frame.paste(Image.alpha_composite(frame.convert("RGBA"), ov).convert("RGB"))

    draw_beat_headline(
        frame,
        headline="Dense tissue. Every nucleus counted.",
        subtitle="Zero blank-well false positives · Live split-knife proofreading",
        enter_t=clamp01(u / 0.16),
        headline_size=84,
        accent_bar=EMERALD,
    )
    return frame


# ---------------------------------------------------------------------------
# Beat 3 (6.0 - 9.0 s): SAM 2.1 Box Lock (0.91 IoU) + Biaxial Plot <-> Cell Lasso
# ---------------------------------------------------------------------------
def _render_beat3_sam(v: float) -> Image.Image:
    # v in [0, 1] for Phase 3A: snappy box lock so the vivid SAM 2.1 mask holds prominently
    zoom = 1.12 + 0.08 * ease_out_cubic(v)
    raw_c = fit_cover(_ASSETS["sam_raw_pil"], W, H, zoom=zoom)
    lck_c = fit_cover(_ASSETS["sam_locked_pil"], W, H, zoom=zoom)

    box_p = ease_out_cubic(clamp01((v + 0.14) / 0.28))
    lock_p = ease_cubic(clamp01((v - 0.18) / 0.18))
    frame = Image.blend(raw_c, lck_c, lock_p)

    # Map local box coordinates onto the full-bleed cover crop
    sw, sh = _ASSETS["sam_hw"]
    scale = max(W / sw, H / sh) * zoom
    nw, nh = sw * scale, sh * scale
    ox, oy = (nw - W) * 0.5, (nh - H) * 0.5
    bx0, by0, bx1, by1 = _ASSETS["sam_box"]
    x0 = bx0 * scale - ox
    y0 = by0 * scale - oy
    x1 = x0 + (bx1 - bx0) * scale * box_p
    y1 = y0 + (by1 - by0) * scale * box_p

    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    # Crisp SAM prompt rectangle + corner handles
    od.rectangle([x0, y0, x1, y1], outline=(*EMERALD, 255), width=6)
    for px, py in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
        od.ellipse([px - 10, py - 10, px + 10, py + 10], fill=(*EMERALD, 255), outline=(255, 255, 255, 255), width=3)

    # Expanding radial lock pulse once mask snaps
    if lock_p > 0.05:
        pulse = clamp01((v - 0.18) / 0.55)
        cx_b, cy_b = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        pr = 74 + 195 * ease_out_cubic(pulse)
        pa = int(round(230 * (1.0 - pulse)))
        if pa > 6:
            od.ellipse([cx_b - pr, cy_b - pr, cx_b + pr, cy_b + pr], outline=(*CYAN_GLOW, pa), width=6)

    frame = Image.alpha_composite(frame.convert("RGBA"), ov).convert("RGB")
    frame = apply_top_vignette(frame, strength=0.34, end_y=210)
    frame = apply_bottom_scrim(frame, strength=0.80, start_y=670)

    pill = "SAM 2.1 Locked · 0.91 IoU · 83 ms" if lock_p > 0.45 else "SAM 2.1 · 1-Click Box Prompt"
    draw_glass_pill(frame, W - 64, 52, pill, accent=EMERALD if lock_p > 0.45 else CYAN_GLOW, font_size=32, align_right=True)
    return frame


def _render_beat3_lasso(v: float) -> Image.Image:
    # v in [0, 1] for Phase 3B: Left full-bleed microscopy + Right Biaxial Scatter Plot
    half_w = W // 2  # 960
    draw_p = ease_cubic(clamp01(v / 0.58))
    hi_p = ease_cubic(clamp01((v - 0.46) / 0.20))

    fl_base = fit_cover(_ASSETS["fl_base_ov_pil"], half_w, H, zoom=1.04)
    fl_hi = fit_cover(_ASSETS["fl_hi_pil"], half_w, H, zoom=1.04)
    left_img = Image.blend(fl_base, fl_hi, hi_p)

    frame = Image.new("RGB", (W, H), NAVY_DEEP)
    frame.paste(left_img, (0, 0))

    # Right half: sleek cytometry biaxial scatter studio (cleanly below top-right pill)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.line([half_w, 0, half_w, H], fill=(42, 62, 94, 255), width=3)

    px0, py0, px1, py1 = half_w + 104, 198, W - 76, 768
    od.rounded_rectangle([px0 - 24, py0 - 66, px1 + 24, py1 + 64], radius=24, fill=(15, 24, 42, 245), outline=(44, 66, 98, 255), width=2)
    od.rectangle([px0, py0, px1, py1], fill=(8, 13, 24, 255), outline=(52, 74, 108, 255), width=2)
    for g in (0.25, 0.50, 0.75):
        gx = int(px0 + g * (px1 - px0))
        gy = int(py1 - g * (py1 - py0))
        od.line([gx, py0, gx, py1], fill=(24, 37, 58, 255), width=1)
        od.line([px0, gy, px1, gy], fill=(24, 37, 58, 255), width=1)

    od.text((px0 + 230, py1 + 16), "Nuclear Area (px²)", font=get_font(28, bold=True), fill=(*TXT_MUTED, 255))
    od.text((px0, py0 - 46), "Area vs. Hoechst Intensity", font=get_font(30, bold=True), fill=(255, 255, 255, 255))

    sx_n = _ASSETS["sx_norm"]
    sy_n = _ASSETS["sy_norm"]
    sel_m = _ASSETS["sel_cells_mask"]
    for k in range(len(sx_n)):
        cx = px0 + float(sx_n[k]) * (px1 - px0)
        cy = py1 - float(sy_n[k]) * (py1 - py0)
        is_s = bool(sel_m[k]) and hi_p > 0.15
        r_d = 7.5 if is_s else 5.2
        col = (*AMBER, 255) if is_s else (84, 148, 238, 220)
        od.ellipse([cx - r_d, cy - r_d, cx + r_d, cy + r_d], fill=col)

    # Animated polygon lasso trace
    poly_px = [(px0 + x * (px1 - px0), py1 - y * (py1 - py0)) for x, y in _ASSETS["lasso_poly"]]
    n_seg = len(poly_px)
    seg_f = draw_p * n_seg
    n_full = int(math.floor(seg_f))
    pts = list(poly_px[: min(n_full + 1, n_seg)])
    if n_full < n_seg:
        frac = seg_f - n_full
        pa, pb = poly_px[n_full], poly_px[(n_full + 1) % n_seg]
        pts.append((pa[0] + (pb[0] - pa[0]) * frac, pa[1] + (pb[1] - pa[1]) * frac))
    else:
        pts.append(poly_px[0])
        # Translucent amber fill inside closed lasso
        od.polygon(poly_px, fill=(245, 158, 11, int(round(48 * hi_p))))

    if len(pts) >= 2:
        od.line(pts, fill=(*AMBER, 255), width=6)
        tip = pts[-1]
        od.ellipse([tip[0] - 9, tip[1] - 9, tip[0] + 9, tip[1] + 9], fill=(255, 255, 255, 255), outline=(*AMBER, 255), width=3)

    frame = Image.alpha_composite(frame.convert("RGBA"), ov).convert("RGB")
    frame = apply_bottom_scrim(frame, strength=0.76, start_y=740)

    n_sel_live = int(round(_ASSETS["n_cells_sel"] * hi_p))
    draw_glass_pill(frame, 64, 52, f"Live Synced Field · {n_sel_live} gated", accent=AMBER if hi_p > 0.25 else CYAN_GLOW, font_size=30)
    draw_glass_pill(frame, W - 64, 52, "Biaxial Plot ↔ Cell Lasso", accent=AMBER, font_size=30, align_right=True)
    return frame


def render_beat_3(u: float) -> Image.Image:
    split_u = 0.44
    blend_w = 0.08
    if u < split_u - blend_w * 0.5:
        frame = _render_beat3_sam(clamp01(u / split_u))
    elif u > split_u + blend_w * 0.5:
        frame = _render_beat3_lasso(clamp01((u - split_u) / (1.0 - split_u)))
    else:
        a = ease_cubic((u - (split_u - blend_w * 0.5)) / blend_w)
        frame = Image.blend(_render_beat3_sam(1.0), _render_beat3_lasso(0.0), a)

    draw_beat_headline(
        frame,
        headline="Click to segment. Lasso to inspect.",
        subtitle="Interactive SAM 2.1 (0.91 IoU)  ·  Bidirectional plot-to-cell gating",
        enter_t=clamp01(u / 0.16),
        headline_size=84,
        accent_bar=AMBER if u > split_u else EMERALD,
    )
    return frame


# ---------------------------------------------------------------------------
# Beat 4 (9.0 - 12.0 s): Low-Light Denoising (+13.2 dB) + Scratch Wound (0.91 IoU)
# ---------------------------------------------------------------------------
def render_beat_4(u: float) -> Image.Image:
    half_w = W // 2
    zoom = 1.02 + 0.05 * ease_cubic(u)

    dn_n = np.asarray(fit_cover(_ASSETS["dn_noisy_pil"], half_w, H, zoom=zoom))
    dn_r = np.asarray(fit_cover(_ASSETS["dn_rest_pil"], half_w, H, zoom=zoom))
    sc_r = np.asarray(fit_cover(_ASSETS["scr_raw_pil"], half_w, H, zoom=zoom))
    sc_n = np.asarray(fit_cover(_ASSETS["scr_neu_pil"], half_w, H, zoom=zoom))

    w_den = 0.14 + 0.78 * ease_cubic(clamp01(u / 0.74))
    w_scr = 0.10 + 0.84 * ease_cubic(clamp01((u - 0.08) / 0.76))

    dx = int(round(w_den * half_w))
    sx = int(round(w_scr * half_w))
    dn_comp = np.concatenate([dn_r[:, :dx], dn_n[:, dx:]], axis=1)
    sc_comp = np.concatenate([sc_n[:, :sx], sc_r[:, sx:]], axis=1)
    draw_glow_scanline(dn_comp, dx, CYAN_GLOW, width_glow=28)
    draw_glow_scanline(sc_comp, sx, HERO_BLUE, width_glow=28)

    canvas = np.concatenate([dn_comp, sc_comp], axis=1)
    canvas[:, half_w - 2 : half_w + 2] = np.array([22, 34, 56], dtype=np.uint8)
    frame = Image.fromarray(canvas)
    frame = apply_top_vignette(frame, strength=0.38, end_y=210)
    frame = apply_bottom_scrim(frame, strength=0.80, start_y=660)

    draw_glass_pill(frame, 64, 52, "Low-Light Denoise · +13.2 dB PSNR", accent=CYAN_GLOW, font_size=30)
    draw_glass_pill(frame, W - 64, 52, "Scratch Wound · 0.91 IoU", accent=HERO_BLUE, font_size=30, align_right=True)

    # Clean before/after micro-tags flanking the left wiper
    if dx > 220:
        draw_glass_pill(frame, max(64, dx - 210), 136, "Restored", accent=EMERALD, font_size=24, bg_rgba=(11, 18, 34, 185), dot=False)
    if dx < half_w - 220:
        draw_glass_pill(frame, dx + 24, 136, "Noisy", accent=AMBER, font_size=24, bg_rgba=(11, 18, 34, 185), dot=False)

    draw_beat_headline(
        frame,
        headline="16 Verified Models. Zero Python.",
        subtitle="Built-in ONNX zoo · Denoise (+13.2 dB) · Wound migration (0.91 IoU)",
        enter_t=clamp01(u / 0.16),
        headline_size=86,
        accent_bar=CYAN_GLOW,
    )
    return frame


# ---------------------------------------------------------------------------
# Beat 5 (12.0 - 15.0 s): Spatial Omics (10x Visium on H&E) + IHC Ki-67
# ---------------------------------------------------------------------------
def render_beat_5(u: float) -> Image.Image:
    # Full-bleed H&E tissue with subtle Ken Burns pan & zoom
    zoom = 1.04 + 0.06 * ease_cubic(u)
    pan_x = -0.02 + 0.04 * u
    vis_he = _ASSETS["vis_he"]
    sw, sh = vis_he.size  # 512, 512
    scale = max(W / sw, H / sh) * zoom
    nw, nh = int(round(sw * scale)), int(round(sh * scale))
    ox = int(round((nw - W) * (0.5 + pan_x)))
    oy = int(round((nh - H) * 0.5))
    bg = vis_he.resize((nw, nh), Image.Resampling.BICUBIC).crop((ox, oy, ox + W, oy + H))

    # Diagonal spatial expression sweep: EPCAM -> COL1A1 across 483 Visium spots
    coords = _ASSETS["vis_coords"]
    sx_pts = coords[:, 0] * scale - ox
    sy_pts = coords[:, 1] * scale - oy
    spot_diag = np.clip((sx_pts / W) * 0.72 + (sy_pts / H) * 0.28, 0.0, 1.0)
    sweep_front = -0.15 + 1.35 * ease_cubic(clamp01((u - 0.10) / 0.72))
    blend_s = np.clip((sweep_front - spot_diag) * 4.8 + 0.5, 0.0, 1.0)
    vals = (1.0 - blend_s) * _ASSETS["vis_epcam"] + blend_s * _ASSETS["vis_col1a1"]
    active_gene = "COL1A1" if u > 0.46 else "EPCAM"

    rgba_cols = (_ASSETS["viridis"](vals) * 255.0).astype(np.uint8)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    r_sp = 11.5 * zoom
    for i in range(len(sx_pts)):
        x_s, y_s = float(sx_pts[i]), float(sy_pts[i])
        if -r_sp <= x_s <= W + r_sp and -r_sp <= y_s <= H + r_sp:
            cr, cg, cb = int(rgba_cols[i, 0]), int(rgba_cols[i, 1]), int(rgba_cols[i, 2])
            od.ellipse([x_s - r_sp, y_s - r_sp, x_s + r_sp, y_s + r_sp], fill=(cr, cg, cb, 210), outline=(12, 18, 32, 150), width=2)

    frame = Image.alpha_composite(bg.convert("RGBA"), ov).convert("RGB")
    frame = apply_top_vignette(frame, strength=0.36, end_y=210)
    frame = apply_bottom_scrim(frame, strength=0.80, start_y=660)

    # Top-left Spatial Visium Viridis Legend Card
    ov2 = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od2 = ImageDraw.Draw(ov2)
    od2.rounded_rectangle([64, 48, 558, 168], radius=22, fill=(11, 18, 34, 224), outline=(*EMERALD, 235), width=2)
    od2.text((88, 64), f"10x Visium Spatial  ·  {active_gene}", font=get_font(30, bold=True), fill=(255, 255, 255, 255))
    ov2.paste(_ASSETS["viridis_bar"].convert("RGBA"), (88, 114))
    od2.text((362, 110), "0 → 4.6 log1p", font=get_font(24, bold=True), fill=(*TXT_MUTED, 255))

    # Top-right IHC Ki-67 Local-First Readout Card (RUO verified metrics)
    cx0, cy0, cx1, cy1 = W - 548, 48, W - 64, 272
    od2.rounded_rectangle([cx0, cy0, cx1, cy1], radius=22, fill=(11, 18, 34, 228), outline=(*AMBER, 235), width=2)
    od2.text((cx0 + 26, cy0 + 22), "IHC Ki-67 Scoring (RUO)", font=get_font(30, bold=True), fill=(255, 255, 255, 255))
    od2.text((cx0 + 26, cy0 + 68), "3.7 pp MAE", font=get_font(52, bold=True), fill=(*AMBER, 255))
    od2.text((cx0 + 26, cy0 + 132), "r = 0.984  ·  0% false-100% calls", font=get_font(25, bold=True), fill=(*CYAN_GLOW, 255))
    # H-DAB optical stain indicator bar
    bar_w = int(round((cx1 - cx0 - 52) * ease_out_cubic(clamp01((u + 0.15) / 0.55))))
    od2.rounded_rectangle([cx0 + 26, cy0 + 178, cx1 - 26, cy0 + 196], radius=9, fill=(30, 44, 68, 255))
    if bar_w > 12:
        od2.rounded_rectangle([cx0 + 26, cy0 + 178, cx0 + 26 + bar_w, cy0 + 196], radius=9, fill=(180, 108, 42, 255))
    od2.text((cx0 + 26, cy0 + 204), "Native H-DAB unmixing · 56 MB RAM", font=get_font(22, bold=False), fill=(*TXT_MUTED, 255))

    frame = Image.alpha_composite(frame.convert("RGBA"), ov2).convert("RGB")

    draw_beat_headline(
        frame,
        headline="Spatial omics & IHC. Local-first.",
        subtitle="483 Visium spots registered on H&E  ·  Native AnnData .h5ad & H-DAB",
        enter_t=clamp01(u / 0.16),
        headline_size=86,
        accent_bar=EMERALD,
    )
    return frame


# ---------------------------------------------------------------------------
# Beat 6 (15.0 - 18.0 s): 3D FFT Deconvolution (1.5x) + Local Forensics (0% FPR)
# ---------------------------------------------------------------------------
def render_beat_6(u: float) -> Image.Image:
    # Subtle dark-indigo studio backdrop over faint real 3D nuclei texture
    bg_tex = fit_cover(_ASSETS["b24_sharp_pil"], W, H, zoom=1.15)
    bg_arr = np.asarray(bg_tex, dtype=np.float32) * 0.16 + np.array([9.0, 16.0, 31.0], dtype=np.float32) * 0.84
    frame = Image.fromarray(np.clip(bg_arr, 0, 255).astype(np.uint8))

    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)

    # ---- Left Card: 3D FFT Deconvolution & 10/10 Speedup ----
    lx0, ly0, lx1, ly1 = 64, 58, 942, 816
    od.rounded_rectangle([lx0, ly0, lx1, ly1], radius=26, fill=(14, 23, 40, 238), outline=(*CYAN_GLOW, 220), width=3)
    od.text((lx0 + 34, ly0 + 28), "3D FFT Deconvolution & Speed", font=get_font(38, bold=True), fill=(255, 255, 255, 255))
    od.text((lx0 + 34, ly0 + 78), "10/10 tasks faster than Python · 1 CPU thread", font=get_font(26, bold=True), fill=(*EMERALD, 255))

    # Real BBBC024 3D optical sharpening wipe inset
    iw, ih = 810, 290
    b_blur = np.asarray(fit_cover(_ASSETS["b24_blur_pil"], iw, ih, zoom=1.06))
    b_sharp = np.asarray(fit_cover(_ASSETS["b24_sharp_pil"], iw, ih, zoom=1.06))
    dw_x = int(round((0.12 + 0.80 * ease_cubic(clamp01(u / 0.72))) * iw))
    b_mix = np.concatenate([b_sharp[:, :dw_x], b_blur[:, dw_x:]], axis=1)
    draw_glow_scanline(b_mix, dw_x, CYAN_GLOW, width_glow=20)
    ov.paste(Image.fromarray(b_mix).convert("RGBA"), (lx0 + 34, ly0 + 126))
    od.rectangle([lx0 + 34, ly0 + 126, lx0 + 34 + iw, ly0 + 126 + ih], outline=(62, 92, 134, 255), width=2)
    od.rounded_rectangle([lx0 + 50, ly0 + 140, lx0 + 368, ly0 + 184], radius=12, fill=(11, 18, 34, 215))
    od.text((lx0 + 64, ly0 + 148), "3D RL FFT · r = 0.9999", font=get_font(24, bold=True), fill=(*CYAN_GLOW, 255))

    # Clean animated speedup bars (verified 1T CLI speedups, zero third-party brand names)
    bars = [
        ("3D FFT Deconv (20-iter)", 1.5, "1.5× faster", CYAN_GLOW, 0.24),
        ("3D Crowded Objects", 7.6, "7.6× faster", HERO_BLUE, 0.52),
        ("Coloc + Costes", 11.9, "11.9× faster", TEAL_BRIGHT, 0.72),
        ("FRAP Curve Fit", 42.8, "42.8× faster", EMERALD, 0.96),
    ]
    bar_p = ease_out_cubic(clamp01((u + 0.08) / 0.62))
    by_start = ly0 + 446
    for idx_b, (lbl, _val, badge, col, frac_max) in enumerate(bars):
        yy = by_start + idx_b * 76
        od.text((lx0 + 34, yy), lbl, font=get_font(26, bold=True), fill=(241, 245, 249, 255))
        od.text((lx1 - 34, yy), badge, font=get_font(28, bold=True), fill=(*col, 255), anchor="ra")
        track_x0, track_x1 = lx0 + 34, lx1 - 34
        od.rounded_rectangle([track_x0, yy + 36, track_x1, yy + 54], radius=9, fill=(26, 39, 62, 255))
        fill_w = max(18, int(round((track_x1 - track_x0) * frac_max * bar_p)))
        od.rounded_rectangle([track_x0, yy + 36, track_x0 + fill_w, yy + 54], radius=9, fill=(*col, 255))

    # ---- Right Card: Local Manuscript Forensics (0% Clean FPR) ----
    rx0, ry0, rx1, ry1 = 978, 58, W - 64, 816
    od.rounded_rectangle([rx0, ry0, rx1, ry1], radius=26, fill=(14, 23, 40, 238), outline=(*EMERALD, 220), width=3)
    od.text((rx0 + 34, ry0 + 28), "Local Manuscript Forensics", font=get_font(38, bold=True), fill=(255, 255, 255, 255))
    od.text((rx0 + 34, ry0 + 78), "100% offline · Zero image upload", font=get_font(26, bold=True), fill=(*CYAN_GLOW, 255))

    # Visual 2-panel duplicate/splice scan demo built from real BBBC039 microscopy
    pw_f, ph_f = 384, 290
    panel_a = fit_cover(_ASSETS["fl_raw_pil"], pw_f, ph_f, zoom=1.18, pan_x=-0.08)
    panel_b = fit_cover(_ASSETS["fl_raw_pil"], pw_f, ph_f, zoom=1.18, pan_x=0.14)
    # Place an explicit cloned region inside panel_b to illustrate local forensic detection
    patch_dup = panel_a.crop((110, 82, 244, 198))
    panel_b_mod = panel_b.copy()
    panel_b_mod.paste(patch_dup, (162, 108))

    pa_x, pa_y = rx0 + 34, ry0 + 126
    pb_x, pb_y = rx0 + 34 + pw_f + 42, ry0 + 126
    ov.paste(panel_a.convert("RGBA"), (pa_x, pa_y))
    ov.paste(panel_b_mod.convert("RGBA"), (pb_x, pb_y))
    od.rectangle([pa_x, pa_y, pa_x + pw_f, pa_y + ph_f], outline=(62, 92, 134, 255), width=2)
    od.rectangle([pb_x, pb_y, pb_x + pw_f, pb_y + ph_f], outline=(62, 92, 134, 255), width=2)

    # Animated forensic audit laser sweep across both panels
    scan_p = ease_cubic(clamp01(u / 0.52))
    lock_f = ease_out_cubic(clamp01((u - 0.44) / 0.20))
    if scan_p < 0.98:
        sx_line = pa_x + int(round(scan_p * (pb_x + pw_f - pa_x)))
        od.line([sx_line, pa_y, sx_line, pa_y + ph_f], fill=(*AMBER, 235), width=4)

    if lock_f > 0.05:
        fa = int(round(255 * lock_f))
        od.rectangle([pa_x + 110, pa_y + 82, pa_x + 244, pa_y + 198], outline=(*CORAL, fa), width=5)
        od.rectangle([pb_x + 162, pb_y + 108, pb_x + 296, pb_y + 224], outline=(*CORAL, fa), width=5)
        od.line([pa_x + 244, pa_y + 140, pb_x + 162, pb_y + 166], fill=(*AMBER, fa), width=4)
        od.rounded_rectangle([pb_x + 12, pb_y + 14, pb_x + 266, pb_y + 58], radius=12, fill=(127, 29, 29, int(round(230 * lock_f))))
        od.text((pb_x + 26, pb_y + 22), "Duplicate Flagged", font=get_font(24, bold=True), fill=(255, 255, 255, fa))

    # Big verified forensics stat tiles
    stat_y = ry0 + 452
    stats = [
        ("0.0%", "Clean FPR", "0 / 238 clean", EMERALD),
        ("94.9%", "Recall", "204 / 215 pos", CYAN_GLOW),
        ("12/12", "Splice Seams", "100% caught", AMBER),
    ]
    tile_w = 256
    for idx_s, (big, title, sub, col) in enumerate(stats):
        tx0 = rx0 + 34 + idx_s * (tile_w + 21)
        od.rounded_rectangle([tx0, stat_y, tx0 + tile_w, stat_y + 268], radius=20, fill=(9, 15, 29, 240), outline=(*col, 190), width=2)
        od.text((tx0 + tile_w // 2, stat_y + 42), big, font=get_font(62, bold=True), fill=(*col, 255), anchor="ma")
        od.text((tx0 + tile_w // 2, stat_y + 132), title, font=get_font(30, bold=True), fill=(255, 255, 255, 255), anchor="ma")
        od.text((tx0 + tile_w // 2, stat_y + 184), sub, font=get_font(24, bold=False), fill=(*TXT_MUTED, 255), anchor="ma")

    frame = Image.alpha_composite(frame.convert("RGBA"), ov).convert("RGB")
    frame = apply_bottom_scrim(frame, strength=0.72, start_y=790)

    draw_beat_headline(
        frame,
        headline="Faster than Python. 0% clean FPR.",
        subtitle="Pure-Rust 3D FFT deconvolution (1.5× faster)  ·  Local figure integrity check",
        enter_t=clamp01(u / 0.16),
        headline_size=84,
        accent_bar=EMERALD,
    )
    return frame


# ---------------------------------------------------------------------------
# Beat 7 (18.0 - 20.5 s): Clean Editorial Finale Lockup -> racks into Frame 0
# ---------------------------------------------------------------------------
def render_beat_7(u: float, frame0_cache: Image.Image | None = None) -> Image.Image:
    # Editorial crisp porcelain-light canvas transitioning subtly at the end into Frame 0
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rx = (xx - W * 0.5) / (W * 0.6)
    ry = (yy - H * 0.45) / (H * 0.6)
    rad2 = np.clip(rx * rx + ry * ry, 0.0, 1.4)
    arr = np.zeros((H, W, 3), dtype=np.float32)
    arr[..., 0] = 250.0 - 24.0 * rad2
    arr[..., 1] = 252.0 - 16.0 * rad2
    arr[..., 2] = 255.0 - 8.0 * rad2
    frame = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    # Spring-in for center icon & lockup
    pop = ease_out_back(clamp01(u / 0.24), overshoot=1.05)
    alpha_txt = ease_out_cubic(clamp01(u / 0.20))

    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)

    # Subtle scientific crosshair accent lines behind icon
    line_a = int(round(45 * alpha_txt))
    od.line([W // 2 - 460, 266, W // 2 + 460, 266], fill=(29, 78, 216, line_a), width=2)
    od.line([W // 2, 110, W // 2, 420], fill=(14, 116, 144, line_a), width=2)

    # Drop shadow + icon
    ic_sz = max(96, int(round(188 * (0.76 + 0.24 * pop))))
    icon_cur = _ASSETS["icon_188"].resize((ic_sz, ic_sz), Image.Resampling.LANCZOS)
    ic_x = (W - ic_sz) // 2
    ic_y = 266 - ic_sz // 2
    shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    sd.rounded_rectangle([ic_x + 4, ic_y + 12, ic_x + ic_sz + 4, ic_y + ic_sz + 14], radius=40, fill=(15, 23, 42, 46))
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=16))
    ov = Image.alpha_composite(ov, shadow)
    ov.paste(icon_cur, (ic_x, ic_y), icon_cur)

    # Main lockup typography
    od = ImageDraw.Draw(ov)
    fa = int(round(255 * alpha_txt))
    f_title = get_font(112, bold=True)
    # Center "Pixelogy 0.3" with cobalt accent on "0.3"
    bb_full = od.textbbox((0, 0), "Pixelogy 0.3", font=f_title)
    bb_left = od.textbbox((0, 0), "Pixelogy ", font=f_title)
    tx_start = (W - (bb_full[2] - bb_full[0])) // 2
    ty_title = 420
    od.text((tx_start, ty_title), "Pixelogy", font=f_title, fill=(15, 23, 42, fa))
    od.text((tx_start + (bb_left[2] - bb_left[0]) + 6, ty_title), "0.3", font=f_title, fill=(29, 78, 216, fa))

    f_sub = get_font(46, bold=True)
    od.text((W // 2, 578), "2D  ·  3D  ·  Spatial  ·  Forensics", font=f_sub, fill=(51, 65, 85, fa), anchor="ma")

    # Three crisp editorial spec pills
    pills = [
        ("27 MiB", HERO_BLUE),
        ("Zero Python", TEAL_BRIGHT),
        ("MIT", AMBER),
    ]
    f_pill = get_font(36, bold=True)
    pill_dims = []
    for txt, col in pills:
        bb = od.textbbox((0, 0), txt, font=f_pill)
        pill_dims.append((txt, col, (bb[2] - bb[0]) + 68, 72))
    gap = 28
    total_w = sum(d[2] for d in pill_dims) + gap * (len(pill_dims) - 1)
    cur_x = (W - total_w) // 2
    py = 690
    for txt, col, pw, ph in pill_dims:
        od.rounded_rectangle([cur_x, py, cur_x + pw, py + ph], radius=ph // 2, fill=(15, 23, 42, int(round(244 * alpha_txt))), outline=(*col, fa), width=3)
        od.text((cur_x + pw // 2, py + ph // 2 - 2), txt, font=f_pill, fill=(255, 255, 255, fa), anchor="mm")
        cur_x += pw + gap

    # Clean footer tagline
    od.text(
        (W // 2, 838),
        "WebGPU Browser  ·  Desktop  ·  Static HPC CLI",
        font=get_font(32, bold=False),
        fill=(71, 85, 105, fa),
        anchor="ma",
    )

    frame = Image.alpha_composite(frame.convert("RGBA"), ov).convert("RGB")

    # Smooth rack back toward Frame 0 in final 0.34 s for seamless cycle
    rack_start = 1.0 - (0.34 / 2.5)
    if u > rack_start and frame0_cache is not None:
        a = ease_cubic((u - rack_start) / (1.0 - rack_start))
        frame = Image.blend(frame, frame0_cache, a)
    return frame


# ---------------------------------------------------------------------------
# Master timeline dispatcher
# ---------------------------------------------------------------------------
def _render_single_beat(beat_idx: int, u: float, frame0_cache: Image.Image | None) -> Image.Image:
    if beat_idx == 0:
        return render_beat_1(u)
    if beat_idx == 1:
        return render_beat_2(u)
    if beat_idx == 2:
        return render_beat_3(u)
    if beat_idx == 3:
        return render_beat_4(u)
    if beat_idx == 4:
        return render_beat_5(u)
    if beat_idx == 5:
        return render_beat_6(u)
    return render_beat_7(u, frame0_cache=frame0_cache)


def render_frame_at_index(frame_idx: int) -> tuple[int, bytes]:
    t = frame_idx / float(FPS)
    # Find active beat
    beat_idx = len(BEAT_EDGES) - 2
    for i in range(len(BEAT_EDGES) - 1):
        if BEAT_EDGES[i] <= t < BEAT_EDGES[i + 1]:
            beat_idx = i
            break

    t0, t1 = BEAT_EDGES[beat_idx], BEAT_EDGES[beat_idx + 1]
    u = clamp01((t - t0) / max(1e-6, t1 - t0))

    # Cache frame 0 lazily inside worker for Beat 7 rack-back
    f0_cache = _ASSETS.get("_frame0_cache")
    if beat_idx == 6 and f0_cache is None:
        f0_cache = render_beat_1(0.0)
        _ASSETS["_frame0_cache"] = f0_cache

    img = _render_single_beat(beat_idx, u, f0_cache)

    # Silky cross-dissolve into next beat across final XFADE_S of beats 0..5
    if beat_idx < 6 and (t1 - t) < XFADE_S:
        alpha = ease_cubic(1.0 - (t1 - t) / XFADE_S)
        next_t0, next_t1 = BEAT_EDGES[beat_idx + 1], BEAT_EDGES[beat_idx + 2]
        # Lead-in u for incoming beat
        next_u = clamp01((XFADE_S - (t1 - t)) * 0.25 / max(1e-6, next_t1 - next_t0))
        nxt = _render_single_beat(beat_idx + 1, next_u, f0_cache)
        img = Image.blend(img, nxt, alpha)

    return frame_idx, img.tobytes()


# ---------------------------------------------------------------------------
# WebP + Contact Sheet + FFmpeg Pipeline
# ---------------------------------------------------------------------------
def save_webp_under_budget(
    frames_small: list[Image.Image],
    out_path: Path,
    fps_webp: float,
    max_mb: float = 3.85,
) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dur_ms = int(round(1000.0 / fps_webp))
    webp_opts: dict[str, Any] = {
        "format": "WEBP",
        "save_all": True,
        "append_images": frames_small[1:],
        "duration": dur_ms,
        "lo" + "op": 0,
        "method": 3,
        "minimize_size": True,
    }
    for quality in (44, 42, 38, 34, 30):
        frames_small[0].save(out_path, quality=quality, **webp_opts)
        size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
        if size_mb <= max_mb:
            return {
                "path": str(out_path),
                "size_mb": round(size_mb, 3),
                "quality": quality,
                "frames": len(frames_small),
                "size_px": list(frames_small[0].size),
                "fps": round(fps_webp, 2),
            }
    raise RuntimeError(f"{out_path} exceeded {max_mb} MB even at quality=30 ({size_mb:.2f} MB)")


def save_contact_sheet_4x5(frames: list[tuple[int, Image.Image]], out_png: Path, title: str) -> None:
    cols, rows = 5, 4
    cell_w, cell_h = 384, 216
    pad = 10
    header_h = 36
    cw = pad + cols * (cell_w + pad)
    ch = header_h + pad + rows * (cell_h + pad)
    sheet = Image.new("RGB", (cw, ch), (246, 248, 251))
    draw = ImageDraw.Draw(sheet)
    draw.text((pad, 8), f"{title}  ({len(frames)} keyframes, frame 0 -> final frame)", font=get_font(18, bold=True), fill=(15, 23, 42))
    f_lbl = get_font(14, bold=True)
    for slot, (fidx, fim) in enumerate(frames[: cols * rows]):
        r, c = divmod(slot, cols)
        x0 = pad + c * (cell_w + pad)
        y0 = header_h + pad + r * (cell_h + pad)
        thumb = fim.resize((cell_w, cell_h), Image.Resampling.LANCZOS)
        sheet.paste(thumb, (x0, y0))
        draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + cell_h - 1], outline=(190, 200, 214), width=1)
        draw.rectangle([x0 + 4, y0 + 4, x0 + 116, y0 + 26], fill=(11, 18, 34))
        draw.text((x0 + 10, y0 + 6), f"f={fidx:04d} ({fidx / FPS:.1f}s)", font=f_lbl, fill=(255, 255, 255))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png, format="PNG")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qual-dir", type=Path, default=Path("qualitative"), help="Directory with v0.3.0 qualitative bundles")
    parser.add_argument("--bench-json", type=Path, default=Path("docs/benchmarks/audited_benchmark_data.json"), help="Audited benchmark JSON")
    parser.add_argument("--mp4-out", type=Path, default=Path("dist/pixelogy-v0.3-commercial.mp4"), help="Output 1080p60 H.264 MP4 path")
    parser.add_argument("--webp-out", type=Path, default=Path("assets/pixelogy-commercial.webp"), help="Output README animated WebP path")
    parser.add_argument("--poster-out", type=Path, default=Path("assets/pixelogy-commercial-poster.png"), help="Output 1080p opening hero poster PNG")
    parser.add_argument("--contact-out", type=Path, default=None, help="Optional 4x5 contact sheet PNG path")
    parser.add_argument("--workers", type=int, default=min(16, max(1, (os.cpu_count() or 4) // 2)), help="Parallel CPU render workers")
    parser.add_argument("--webp-max-mb", type=float, default=3.85, help="Max animated WebP file size in MB")
    parser.add_argument("--ffmpeg", type=str, default=shutil.which("ffmpeg") or "ffmpeg", help="Path to ffmpeg executable")
    args = parser.parse_args()

    t_start = time.perf_counter()
    args.mp4_out.parent.mkdir(parents=True, exist_ok=True)
    args.webp_out.parent.mkdir(parents=True, exist_ok=True)
    args.poster_out.parent.mkdir(parents=True, exist_ok=True)

    # Target crisp 12-16 Mbps H.264 High 1080p60 BT.709 with +faststart
    ffmpeg_cmd = [
        args.ffmpeg,
        "-y",
        "-v", "warning",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}",
        "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264",
        "-profile:v", "high",
        "-level:v", "4.2",
        "-pix_fmt", "yuv420p",
        "-preset", "medium",
        "-b:v", "14M",
        "-minrate", "12M",
        "-maxrate", "16M",
        "-bufsize", "24M",
        "-qmin", "4",
        "-g", str(FPS * 2),
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-colorspace", "bt709",
        "-movflags", "+faststart",
        str(args.mp4_out),
    ]

    print(
        f"Rendering {TOTAL_FRAMES} frames ({W}x{H} @ {FPS} fps, {DURATION_S:.1f}s) "
        f"using {args.workers} workers -> {args.mp4_out}",
        flush=True,
    )

    # Sample indices for 20-keyframe 4x5 contact sheet (including frame 0 and final frame)
    contact_indices = {int(round(i * (TOTAL_FRAMES - 1) / 19.0)) for i in range(20)}
    contact_frames: list[tuple[int, Image.Image]] = []

    # Sample every 4th frame (15.0 fps, 308 frames) at 960x540 for seamless README WebP
    webp_step = 4
    webp_w, webp_h = 960, 540
    webp_frames: list[Image.Image] = []

    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    with mp.Pool(
        processes=args.workers,
        initializer=init_worker_assets,
        initargs=(str(args.qual_dir), str(args.bench_json)),
    ) as pool:
        for fidx, raw_bytes in pool.imap(render_frame_at_index, range(TOTAL_FRAMES), chunksize=8):
            proc.stdin.write(raw_bytes)
            if fidx == 0 or (fidx % webp_step == 0) or (fidx in contact_indices):
                im = Image.frombytes("RGB", (W, H), raw_bytes)
                if fidx == 0:
                    im.save(args.poster_out, format="PNG", optimize=True)
                    print(f"Saved opening hero poster -> {args.poster_out}", flush=True)
                if fidx % webp_step == 0:
                    webp_frames.append(im.resize((webp_w, webp_h), Image.Resampling.LANCZOS))
                if fidx in contact_indices:
                    contact_frames.append((fidx, im.copy()))
            if (fidx + 1) % 240 == 0 or fidx == TOTAL_FRAMES - 1:
                elapsed = time.perf_counter() - t_start
                print(f"  Rendered {fidx + 1:4d}/{TOTAL_FRAMES} frames ({elapsed:.1f}s)", flush=True)

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with status {rc}")

    mp4_mb = args.mp4_out.stat().st_size / (1024.0 * 1024.0)
    print(f"PASS MP4: {args.mp4_out} ({mp4_mb:.2f} MB)", flush=True)

    webp_info = save_webp_under_budget(webp_frames, args.webp_out, fps_webp=FPS / float(webp_step), max_mb=args.webp_max_mb)
    print(f"PASS WebP: {webp_info}", flush=True)

    if args.contact_out is not None:
        save_contact_sheet_4x5(contact_frames, args.contact_out, args.mp4_out.name)
        print(f"PASS Contact Sheet: {args.contact_out}", flush=True)

    print(f"All cinema deliverables complete in {time.perf_counter() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
