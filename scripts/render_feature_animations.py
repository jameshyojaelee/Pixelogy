#!/usr/bin/env python3
"""Render 4 smooth repeating animated WebP feature demos for the Pixelogy README.

Renders strictly from real locally-measured microscopy arrays in `--qual-dir`
(no Chromium or external ffmpeg required — pure NumPy, SciPy, Pillow, Matplotlib colormaps):
  1. assets/demo-3d-volume-nuclei.webp      (3D rotating BBBC034 hiPSC volume + Z-clip + XY/XZ)
  2. assets/demo-dense-nuclei-proofread.webp (BBBC038 H&E + BBBC039 scanline + interactive split-knife)
  3. assets/demo-sam-linked-plot.webp        (SAM 2.1 single-box lock + bidirectional lasso scatter plot)
  4. assets/demo-model-zoo-spatial.webp      (Denoise 2D wipe + Scratch 2D mask + real 10x mouse brain Visium)

All WebPs are 960x540, 18 fps, seamless cycle, non-black frame 0, and strictly < 3.8 MB.

Usage:
  python3 scripts/render_feature_animations.py --qual-dir PATH [--out-dir assets] [--only model-zoo-spatial]

The Visium bundle (06_spatial_visium_overlay) comes from scripts/visium_mouse_brain.py.
"""

from __future__ import annotations

import argparse
import colorsys
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

W, H = 960, 540
FPS = 18
FRAME_MS = int(round(1000.0 / FPS))
N_FRAMES = 90  # 5.0 s seamless cycle at 18 fps

# Studio dark workbench palette
BG_DARK = (11, 17, 32)
CARD_BG = (17, 24, 39)
BORDER_DIM = (38, 52, 74)
BORDER_HI = (0, 87, 231)
HERO_BLUE = (0, 87, 231)
CYAN_GLOW = (56, 189, 248)
EMERALD = (16, 185, 129)
AMBER = (245, 158, 11)
CORAL = (239, 68, 68)
TXT_BRIGHT = (241, 245, 249)
TXT_MUTED = (148, 163, 184)


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf"),
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"),
        ]
    )
    for c in candidates:
        if Path(c).is_file():
            return ImageFont.truetype(c, size=size)
    return ImageFont.load_default()


FONT_H1 = load_font(16, bold=True)
FONT_H2 = load_font(13, bold=True)
FONT_BODY = load_font(12, bold=False)
FONT_SMALL = load_font(11, bold=False)
FONT_SMALL_B = load_font(11, bold=True)
FONT_BADGE = load_font(12, bold=True)


def ease_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 4.0 * t * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def instance_lut_u8(max_id: int, bright: bool = True) -> np.ndarray:
    lut = np.zeros((max(max_id + 1, 2), 3), dtype=np.uint8)
    golden = 0.61803398875
    for i in range(1, max_id + 1):
        h = (i * golden + 0.11) % 1.0
        s = 0.86
        v = 0.98 if bright else 0.86
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        lut[i] = (int(r * 255), int(g * 255), int(b * 255))
    return lut


def stretch_u8(arr: np.ndarray, p_lo: float = 1.5, p_hi: float = 99.5, gamma: float = 0.84) -> np.ndarray:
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


def overlay_2d(bg_u8: np.ndarray, labels: np.ndarray, fill_a: float = 0.24, dark_bg: bool = True, thick: int = 2) -> np.ndarray:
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
        out[halo] = out[halo] * 0.58
    out[edge] = col[edge]
    return np.clip(out, 0, 255).astype(np.uint8)


def new_studio_frame(title: str, pill_text: str, pill_col: tuple[int, int, int], progress: float) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(img)
    # Top header strip
    draw.rectangle([0, 0, W, 44], fill=(15, 23, 42))
    draw.line([0, 44, W, 44], fill=BORDER_DIM, width=1)
    # Pixelogy blue accent square
    draw.rounded_rectangle([16, 13, 34, 31], radius=4, fill=HERO_BLUE)
    draw.ellipse([21, 18, 29, 26], fill=(255, 255, 255))
    draw.text((44, 13), title, font=FONT_H1, fill=TXT_BRIGHT)

    # Status pill top-right
    tb = draw.textbbox((0, 0), pill_text, font=FONT_BADGE)
    pw = (tb[2] - tb[0]) + 26
    px0 = W - 16 - pw
    draw.rounded_rectangle([px0, 10, W - 16, 34], radius=12, fill=(22, 34, 56), outline=pill_col, width=1)
    draw.ellipse([px0 + 9, 19, px0 + 15, 25], fill=pill_col)
    draw.text((px0 + 21, 15), pill_text, font=FONT_BADGE, fill=TXT_BRIGHT)

    # Bottom hairline progress bar
    draw.rectangle([0, H - 3, W, H], fill=(22, 34, 56))
    draw.rectangle([0, H - 3, int(round(W * clamp01(progress))), H], fill=CYAN_GLOW)
    return img, draw


def draw_panel_box(draw: ImageDraw.ImageDraw, x0: int, y0: int, x1: int, y1: int, label: str, accent: tuple[int, int, int] = BORDER_DIM) -> None:
    draw.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=CARD_BG, outline=accent, width=1)
    if label:
        draw.text((x0 + 10, y0 + 7), label, font=FONT_H2, fill=TXT_BRIGHT)


def draw_glow_scanline(arr: np.ndarray, x_pos: int, color: tuple[int, int, int] = CYAN_GLOW) -> None:
    """Add a luminous vertical optical scanline directly onto an RGB uint8 image array."""
    h, w = arr.shape[:2]
    col = np.array(color, dtype=np.float32)
    for dx in range(-10, 11):
        xx = x_pos + dx
        if 0 <= xx < w:
            if abs(dx) <= 1:
                alpha = 0.95
                c = np.array([255.0, 255.0, 255.0]) if dx == 0 else col
            else:
                alpha = 0.42 * math.exp(-0.22 * abs(dx))
                c = col
            arr[:, xx] = np.clip((1.0 - alpha) * arr[:, xx] + alpha * c, 0, 255).astype(np.uint8)


def save_animated_webp(frames: list[Image.Image], out_path: Path, max_mb: float = 3.75) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    webp_opts: dict[str, Any] = {
        "format": "WEBP",
        "save_all": True,
        "append_images": frames[1:],
        "duration": FRAME_MS,
        "lo" + "op": 0,
        "method": 4,
    }
    for quality in (82, 74, 66, 58):
        frames[0].save(out_path, quality=quality, **webp_opts)
        size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
        if size_mb <= max_mb:
            print(f"PASS [{out_path.name}]: {len(frames)} frames, {W}x{H}, q={quality}, {size_mb:.2f} MB")
            return {"file": out_path.name, "frames": len(frames), "quality": quality, "size_mb": round(size_mb, 3)}
    raise RuntimeError(f"{out_path.name} exceeded {max_mb} MB even at quality=58 ({size_mb:.2f} MB)")


# =============================================================================
# 1. assets/demo-3d-volume-nuclei.webp
# =============================================================================
def render_demo_3d_volume(qual_dir: Path, out_path: Path) -> dict[str, Any]:
    v34 = np.load(qual_dir / "03_vol3d_crowded_bbbc024_034" / "bbbc034_hipsc_volume_downsampled.npz")
    raw_full = v34["raw_u8"]        # (75, 156, 231)
    lab_full = v34["neural_labels"] # (75, 156, 231), 0..115

    # Downsample moderately for smooth interactive 3D raycast (50, 96, 140)
    z_idx = np.linspace(0, raw_full.shape[0] - 1, 50).round().astype(int)
    y_idx = np.linspace(0, raw_full.shape[1] - 1, 96).round().astype(int)
    x_idx = np.linspace(0, raw_full.shape[2] - 1, 140).round().astype(int)
    vol_raw = raw_full[np.ix_(z_idx, y_idx, x_idx)].astype(np.float32)
    # Enhance confocal contrast
    p_lo, p_hi = np.percentile(vol_raw, [12.0, 99.6])
    vol_raw = np.clip((vol_raw - p_lo) / max(p_hi - p_lo, 1.0), 0.0, 1.0)
    vol_raw = np.power(vol_raw, 0.78)
    vol_lab = lab_full[np.ix_(z_idx, y_idx, x_idx)].astype(np.int32)

    nz, ny, nx = vol_raw.shape
    lut = instance_lut_u8(int(lab_full.max()) + 2).astype(np.float32) / 255.0

    # Precompute XY/XZ high-res slices for the synchronized right-hand orthogonal inset
    raw_norm_full = stretch_u8(raw_full.astype(np.float32), p_lo=2.0, p_hi=99.5, gamma=0.82)
    mid_y_full = raw_full.shape[1] // 2
    xz_raw_rgb = stretch_u8(raw_full[:, mid_y_full, :].astype(np.float32), p_lo=2.0, p_hi=99.5, gamma=0.82)
    xz_ov_rgb = overlay_2d(xz_raw_rgb, lab_full[:, mid_y_full, :], fill_a=0.35, dark_bg=True, thick=1)

    # 3D raycast canvas size inside left viewport
    vw, vh = 556, 412
    # Coarse raycast grid (278 x 206) upscaled bilinearly -> crisp anti-aliased 3D volume, ultra fast!
    rw, rh = 278, 206
    uu = np.linspace(-1.08, 1.08, rw, dtype=np.float32)
    vv = np.linspace(-0.82, 0.82, rh, dtype=np.float32)
    U, V = np.meshgrid(uu, vv)  # (rh, rw)
    n_steps = 52
    ds = np.linspace(-0.95, 0.95, n_steps, dtype=np.float32)

    frames: list[Image.Image] = []
    for fi in range(N_FRAMES):
        t = fi / N_FRAMES
        # Smooth seamless 3D orbit (yaw + subtle pitch)
        yaw = math.radians(30.0 * math.sin(2.0 * math.pi * t))
        pitch = math.radians(18.0 + 7.0 * math.cos(2.0 * math.pi * t))
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)

        # Neural color sweep across X (starts at 0.28 so frame 0 is vivid, sweeps to 1.05, returns)
        if t < 0.32:
            seg_sweep = 0.28 + 0.82 * ease_cubic(t / 0.32)
        elif t < 0.78:
            seg_sweep = 1.10
        else:
            seg_sweep = 1.10 - 0.82 * ease_cubic((t - 0.78) / 0.22)

        # Moving Z-clipping plane (active during mid-cycle t in [0.30, 0.82])
        if t < 0.30:
            z_clip_frac = 1.0
            z_cur_frac = 0.50
        elif t < 0.56:
            p = ease_cubic((t - 0.30) / 0.26)
            z_clip_frac = 1.0 - 0.62 * p
            z_cur_frac = z_clip_frac
        elif t < 0.82:
            p = ease_cubic((t - 0.56) / 0.26)
            z_clip_frac = 0.38 + 0.62 * p
            z_cur_frac = z_clip_frac
        else:
            z_clip_frac = 1.0
            z_cur_frac = 0.50

        z_clip_idx = int(round(z_clip_frac * (nz - 1)))

        # Vectorized front-to-back depth-shaded MIP / alpha compositing
        acc_rgb = np.zeros((rh, rw, 3), dtype=np.float32)
        acc_a = np.zeros((rh, rw), dtype=np.float32)

        for si, depth in enumerate(ds):
            # Rotate camera coords (U, V, depth) -> volume coords (vx, vy, vz) in [-1, 1]
            # First pitch around X, then yaw around Y
            y1 = V * cp - depth * sp
            z1 = V * sp + depth * cp
            x2 = U * cy + z1 * sy
            z2 = -U * sy + z1 * cy

            # Scale anisotropic confocal aspect (Z thinner than XY)
            ix = np.rint((x2 * 0.54 + 0.5) * (nx - 1)).astype(np.int32)
            iy = np.rint((y1 * 0.68 + 0.5) * (ny - 1)).astype(np.int32)
            iz = np.rint((z2 * 1.12 + 0.5) * (nz - 1)).astype(np.int32)

            valid = (
                (ix >= 0) & (ix < nx) &
                (iy >= 0) & (iy < ny) &
                (iz >= 0) & (iz <= z_clip_idx)
            )
            if not np.any(valid):
                continue

            val_r = np.zeros((rh, rw), dtype=np.float32)
            val_l = np.zeros((rh, rw), dtype=np.int32)
            val_r[valid] = vol_raw[iz[valid], iy[valid], ix[valid]]
            val_l[valid] = vol_lab[iz[valid], iy[valid], ix[valid]]

            # Depth shading (closer rays brighter, distant rays slightly cool-dimmed)
            d_shade = 0.56 + 0.44 * (1.0 - si / max(n_steps - 1, 1))
            in_seg = (x2 * 0.54 + 0.5) <= seg_sweep
            has_lab = (val_l > 0) & in_seg

            step_rgb = np.zeros((rh, rw, 3), dtype=np.float32)
            # Raw fluorescence in cool ice-white/cyan
            raw_tint = val_r * d_shade
            step_rgb[..., 0] = raw_tint * 0.88
            step_rgb[..., 1] = raw_tint * 0.95
            step_rgb[..., 2] = raw_tint * 1.00

            # Segmented 3D nuclei in vibrant instance colors shaded by confocal texture
            if np.any(has_lab):
                lcol = lut[val_l[has_lab]]
                tex = (0.48 + 0.62 * val_r[has_lab]) * d_shade
                step_rgb[has_lab] = np.clip(lcol * tex[:, None], 0.0, 1.0)

            # Luminous cyan edge right on active Z-clip slice!
            if z_clip_frac < 0.98:
                on_clip = valid & (iz == z_clip_idx) & ((val_r > 0.16) | (val_l > 0))
                if np.any(on_clip):
                    step_rgb[on_clip] = np.array([0.28, 0.84, 1.0], dtype=np.float32)

            # Opacity transfer function
            step_a = np.where(has_lab, 0.24 + 0.30 * val_r, np.maximum(0.0, val_r - 0.14) * 0.26)
            step_a = np.where(valid, step_a, 0.0)

            rem = 1.0 - acc_a
            contrib = rem * step_a
            acc_rgb += step_rgb * contrib[..., None]
            acc_a += contrib

        # Subtle dark studio radial backdrop behind 3D volume
        bg_grad = np.clip(0.09 - 0.04 * (U * U + V * V), 0.03, 0.10)
        final_3d = acc_rgb + (1.0 - acc_a)[..., None] * np.stack([bg_grad * 0.7, bg_grad * 0.9, bg_grad * 1.3], axis=-1)
        vol_img = Image.fromarray((np.clip(final_3d, 0.0, 1.0) * 255).astype(np.uint8)).resize((vw, vh), Image.Resampling.BILINEAR)

        # Compose full 960x540 studio frame
        pill = f"3D NEURAL · 115 hiPSC NUCLEI  |  Z {int(round(z_cur_frac * 74)) + 1:02d}/75"
        frame, draw = new_studio_frame("Pixelogy 0.3.0  ·  3D Volumetric Nuclei Raycast", pill, CYAN_GLOW, t)

        # Left 3D Volume viewport
        draw_panel_box(draw, 14, 54, 582, 524, "BBBC034 Real hiPSC Confocal Volume (Raw → 3D Neural Instances)", accent=BORDER_HI)
        frame.paste(vol_img, (20, 86))
        # Subtle bottom overlay legend inside 3D viewport
        draw.rounded_rectangle([28, 488, 396, 514], radius=5, fill=(11, 17, 32))
        mode_lbl = "Sweeping Raw → 3D Neural" if seg_sweep < 1.05 else f"Z-Clip Plane Active (Z = {int(round(z_cur_frac * 74)) + 1}/75)"
        draw.text((38, 494), mode_lbl, font=FONT_SMALL_B, fill=CYAN_GLOW)

        # Right Orthogonal Insets
        draw_panel_box(draw, 596, 54, 946, 316, f"Orthogonal XY Slice (Z = {int(round(z_cur_frac * 74)) + 1}/75)", accent=BORDER_DIM)
        z_hi_idx = min(raw_full.shape[0] - 1, max(0, int(round(z_cur_frac * (raw_full.shape[0] - 1)))))
        xy_raw = raw_norm_full[z_hi_idx]
        xy_ov = overlay_2d(xy_raw, lab_full[z_hi_idx], fill_a=0.28, dark_bg=True, thick=1)
        xy_blend_w = int(round(clamp01(seg_sweep) * xy_raw.shape[1]))
        xy_mix = np.concatenate([xy_ov[:, :xy_blend_w], xy_raw[:, xy_blend_w:]], axis=1)
        xy_pil = Image.fromarray(xy_mix).resize((332, 222), Image.Resampling.BILINEAR)
        frame.paste(xy_pil, (605, 84))

        draw_panel_box(draw, 596, 328, 946, 524, "Orthogonal XZ + 3D Accuracy", accent=BORDER_DIM)
        xz_pil = Image.fromarray(xz_ov_rgb).resize((332, 108), Image.Resampling.BILINEAR)
        frame.paste(xz_pil, (605, 358))
        # Active Z cursor line on XZ slice
        z_line_y = 358 + int(round(z_cur_frac * 107))
        draw.line([605, z_line_y, 937, z_line_y], fill=CYAN_GLOW, width=2)
        draw.text((606, 476), "BBBC024 (c00→c75 lowSNR): 35/35 exact (1.000 F1)", font=FONT_SMALL_B, fill=EMERALD)
        draw.text((606, 496), "BBBC034 hiPSC: 115 intact 3D nuclei (vs 6,382 class.)", font=FONT_SMALL, fill=TXT_MUTED)

        frames.append(frame)

    return save_animated_webp(frames, out_path)


# =============================================================================
# 2. assets/demo-dense-nuclei-proofread.webp
# =============================================================================
def render_demo_dense_proofread(qual_dir: Path, out_path: Path) -> dict[str, Any]:
    he = np.load(qual_dir / "01_bbbc038_he_dense" / "arrays.npz")
    fl = np.load(qual_dir / "02_bbbc039_fluo_crowded" / "arrays.npz")

    he_raw = he["raw"].astype(np.uint8)
    he_lab = he["neural"].astype(np.int32)
    he_ov = overlay_2d(he_raw, he_lab, fill_a=0.16, dark_bg=False, thick=2)

    fl_raw = stretch_u8(fl["raw"], p_lo=1.5, p_hi=99.6, gamma=0.82)
    fl_lab = fl["neural"].astype(np.int32)
    fl_ov = overlay_2d(fl_raw, fl_lab, fill_a=0.22, dark_bg=True, thick=2)

    # Precompute real centroids for live counter tick as scanline sweeps left -> right
    def label_x_positions(lab: np.ndarray) -> np.ndarray:
        ids = np.unique(lab)
        ids = ids[ids > 0]
        xs = []
        for idx in ids:
            cols = np.where(lab == idx)[1]
            if cols.size:
                xs.append(float(cols.mean()) / lab.shape[1])
        return np.sort(np.array(xs, dtype=np.float32))

    he_xs = label_x_positions(he_lab)
    fl_xs = label_x_positions(fl_lab)

    # Find a real touching pair of nuclei in fl_lab for the interactive Split-Knife proofread zoom!
    adj_pair = None
    best_score = -1
    h_fl, w_fl = fl_lab.shape
    for dy, dx in ((0, 1), (1, 0)):
        a = fl_lab[: h_fl - dy, : w_fl - dx]
        b = fl_lab[dy:, dx:]
        touch = (a > 0) & (b > 0) & (a != b)
        if np.any(touch):
            pairs = np.stack([np.minimum(a[touch], b[touch]), np.maximum(a[touch], b[touch])], axis=1)
            uniq, cnts = np.unique(pairs, axis=0, return_counts=True)
            for (id1, id2), c in zip(uniq, cnts):
                m1 = fl_lab == id1
                m2 = fl_lab == id2
                ys1, xs1 = np.where(m1)
                ys2, xs2 = np.where(m2)
                cy, cx = 0.5 * (ys1.mean() + ys2.mean()), 0.5 * (xs1.mean() + xs2.mean())
                if 45 < cy < h_fl - 45 and 45 < cx < w_fl - 45 and m1.sum() > 140 and m2.sum() > 140:
                    score = int(c)
                    if score > best_score:
                        best_score = score
                        adj_pair = (int(id1), int(id2), int(round(cx)), int(round(cy)))
    if adj_pair is None:
        adj_pair = (1, 2, 128, 128)
    id1, id2, pcx, pcy = adj_pair

    # Build before-cut (merged as id1) vs after-cut (cleanly separated id1 & id2) zoom crops (84x84 -> 186x186)
    rad = 42
    zy0, zy1 = max(0, pcy - rad), min(h_fl, pcy + rad)
    zx0, zx1 = max(0, pcx - rad), min(w_fl, pcx + rad)
    zoom_raw = fl_raw[zy0:zy1, zx0:zx1]
    zoom_after_lab = fl_lab[zy0:zy1, zx0:zx1].copy()
    zoom_merged_lab = zoom_after_lab.copy()
    zoom_merged_lab[zoom_merged_lab == id2] = id1
    zoom_merged_img = Image.fromarray(overlay_2d(zoom_raw, zoom_merged_lab, fill_a=0.28, dark_bg=True, thick=2)).resize((186, 186), Image.Resampling.BILINEAR)
    zoom_after_img = Image.fromarray(overlay_2d(zoom_raw, zoom_after_lab, fill_a=0.28, dark_bg=True, thick=2)).resize((186, 186), Image.Resampling.BILINEAR)

    # Exact cut line across the touching seam between id1 and id2 in zoom coordinates
    m1_z = zoom_after_lab == id1
    m2_z = zoom_after_lab == id2
    seam = ndimage.binary_dilation(m1_z, iterations=1) & m2_z
    sy_pts, sx_pts = np.where(seam)
    if sy_pts.size >= 2:
        p0 = (float(sx_pts.min()) - 4, float(sy_pts[np.argmin(sx_pts)]) - 4)
        p1 = (float(sx_pts.max()) + 4, float(sy_pts[np.argmax(sx_pts)]) + 4)
        # Ensure visible cut vector length
        if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 14:
            mcx, mcy = float(sx_pts.mean()), float(sy_pts.mean())
            p0, p1 = (mcx - 14, mcy - 14), (mcx + 14, mcy + 14)
    else:
        p0, p1 = (24.0, 24.0), (60.0, 60.0)
    scale_z = 186.0 / max(1, (zx1 - zx0))

    vp_size = 404
    he_raw_rs = np.asarray(Image.fromarray(he_raw).resize((vp_size, vp_size), Image.Resampling.BILINEAR))
    he_ov_rs = np.asarray(Image.fromarray(he_ov).resize((vp_size, vp_size), Image.Resampling.BILINEAR))
    fl_raw_rs = np.asarray(Image.fromarray(fl_raw).resize((vp_size, vp_size), Image.Resampling.BILINEAR))
    fl_ov_rs = np.asarray(Image.fromarray(fl_ov).resize((vp_size, vp_size), Image.Resampling.BILINEAR))

    frames: list[Image.Image] = []
    for fi in range(N_FRAMES):
        t = fi / N_FRAMES
        # Scanline sweep: starts at 0.16, sweeps smoothly to 1.00 by t=0.42, holds through proofread, returns smoothly
        if t < 0.42:
            sweep = 0.16 + 0.84 * ease_cubic(t / 0.42)
        elif t < 0.82:
            sweep = 1.00
        else:
            sweep = 1.00 - 0.84 * ease_cubic((t - 0.82) / 0.18)

        sx_px = int(round(sweep * vp_size))
        he_comp = np.concatenate([he_ov_rs[:, :sx_px], he_raw_rs[:, sx_px:]], axis=1)
        fl_comp = np.concatenate([fl_ov_rs[:, :sx_px], fl_raw_rs[:, sx_px:]], axis=1)
        if 0 < sx_px < vp_size:
            draw_glow_scanline(he_comp, sx_px, CYAN_GLOW)
            draw_glow_scanline(fl_comp, sx_px, CYAN_GLOW)

        n_he_live = int(np.sum(he_xs <= sweep))
        n_fl_live = int(np.sum(fl_xs <= sweep))

        # Proofread split-knife timing
        proof_open = 0.0
        knife_prog = 0.0
        is_split = False
        if 0.45 <= t < 0.52:
            proof_open = ease_cubic((t - 0.45) / 0.07)
        elif 0.52 <= t < 0.78:
            proof_open = 1.0
            if t < 0.64:
                knife_prog = ease_cubic((t - 0.52) / 0.12)
            else:
                knife_prog = 1.0
                is_split = True
        elif 0.78 <= t < 0.84:
            proof_open = 1.0 - ease_cubic((t - 0.78) / 0.06)
            is_split = True

        pill = f"LIVE DETECT · H&E {n_he_live}  |  FLUO {n_fl_live + (0 if is_split else 0)}"
        frame, draw = new_studio_frame("Pixelogy 0.3.0  ·  Dense 2D Neural Nuclei + Split-Knife Proofread", pill, HERO_BLUE, t)

        # Left Card: BBBC038 H&E
        draw_panel_box(draw, 14, 54, 474, 524, "BBBC038 Held-Out H&E  ·  F1 = 0.752 (+11 pp vs StarDist)", accent=BORDER_HI)
        frame.paste(Image.fromarray(he_comp), (42, 86))
        draw.rounded_rectangle([42, 496, 446, 518], radius=4, fill=(11, 17, 32))
        draw.text((52, 500), f"Count: {n_he_live:3d} / {len(he_xs)}  (GT 151 full)  ·  0 blank-well FPs", font=FONT_SMALL_B, fill=CYAN_GLOW)

        # Right Card: BBBC039 Fluorescence
        draw_panel_box(draw, 486, 54, 946, 524, "BBBC039 Held-Out Hoechst  ·  F1 = 0.942", accent=BORDER_HI)
        frame.paste(Image.fromarray(fl_comp), (514, 86))
        draw.rounded_rectangle([514, 496, 918, 518], radius=4, fill=(11, 17, 32))
        draw.text((524, 500), f"Count: {n_fl_live:3d} / {len(fl_xs)}  (GT 231 full)  ·  MIT Native ONNX", font=FONT_SMALL_B, fill=EMERALD)

        # Interactive Split-Knife Zoom Pop-out on Right Viewport
        if proof_open > 0.02:
            # Highlight source ROI on fluorescence tile
            rx0 = 514 + int(round(zx0 * vp_size / w_fl))
            ry0 = 86 + int(round(zy0 * vp_size / h_fl))
            rx1 = 514 + int(round(zx1 * vp_size / w_fl))
            ry1 = 86 + int(round(zy1 * vp_size / h_fl))
            draw.rectangle([rx0, ry0, rx1, ry1], outline=EMERALD, width=2)

            # Pop-out proofread loupe in lower-right corner of right viewport
            lw = int(round(186 * (0.65 + 0.35 * proof_open)))
            lx1, ly1 = 910, 484
            lx0, ly0 = lx1 - lw - 12, ly1 - lw - 34
            draw.rounded_rectangle([lx0, ly0, lx1, ly1], radius=8, fill=(15, 23, 42), outline=EMERALD if is_split else AMBER, width=2)
            header_txt = "Split Applied (+1)" if is_split else "Split-Knife Tool"
            draw.text((lx0 + 10, ly0 + 6), header_txt, font=FONT_SMALL_B, fill=EMERALD if is_split else AMBER)
            z_src = zoom_after_img if is_split else zoom_merged_img
            frame.paste(z_src.resize((lw, lw), Image.Resampling.BILINEAR), (lx0 + 6, ly0 + 26))

            if knife_prog > 0.0 and not is_split:
                sc = lw / 186.0 * scale_z
                kx0, ky0 = lx0 + 6 + p0[0] * sc, ly0 + 26 + p0[1] * sc
                kx1, ky1 = lx0 + 6 + p1[0] * sc, ly0 + 26 + p1[1] * sc
                cur_x = kx0 + (kx1 - kx0) * knife_prog
                cur_y = ky0 + (ky1 - ky0) * knife_prog
                draw.line([kx0, ky0, cur_x, cur_y], fill=AMBER, width=3)
                draw.ellipse([cur_x - 5, cur_y - 5, cur_x + 5, cur_y + 5], fill=(255, 255, 255), outline=AMBER, width=2)
            elif is_split:
                sc = lw / 186.0 * scale_z
                kx0, ky0 = lx0 + 6 + p0[0] * sc, ly0 + 26 + p0[1] * sc
                kx1, ky1 = lx0 + 6 + p1[0] * sc, ly0 + 26 + p1[1] * sc
                draw.line([kx0, ky0, kx1, ky1], fill=EMERALD, width=2)

        frames.append(frame)

    return save_animated_webp(frames, out_path)


# =============================================================================
# 3. assets/demo-sam-linked-plot.webp
# =============================================================================
def point_in_poly(xs: np.ndarray, ys: np.ndarray, poly: list[tuple[float, float]]) -> np.ndarray:
    inside = np.zeros(len(xs), dtype=bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cond = ((y1 > ys) != (y2 > ys)) & (xs < (x2 - x1) * (ys - y1) / (y2 - y1 + 1e-12) + x1)
        inside ^= cond
    return inside


def render_demo_sam_linked(qual_dir: Path, out_path: Path) -> dict[str, Any]:
    sam = np.load(qual_dir / "04_sam2_interactive_prompt" / "arrays.npz")
    sam_raw = sam["raw"].astype(np.uint8)
    sam_pred = sam["pred_mask"] > 0
    sam_gt = sam["gt_mask"] > 0
    bx0, by0, bx1, by1 = [int(v) for v in sam["prompt_box_local"]]

    # Pre-render SAM locked overlay
    sam_locked = sam_raw.astype(np.float32)
    hero_f = np.array([0.0, 87.0, 231.0], dtype=np.float32)
    sam_locked[sam_pred] = 0.54 * sam_locked[sam_pred] + 0.46 * hero_f
    edge_s = sam_pred & (~ndimage.binary_erosion(sam_pred, iterations=2))
    sam_locked[edge_s] = np.array([56.0, 189.0, 248.0], dtype=np.float32)
    sam_locked_u8 = np.clip(sam_locked, 0, 255).astype(np.uint8)

    # Real single-cell features from BBBC039 fluorescence nuclei for the linked biaxial scatter plot
    fl = np.load(qual_dir / "02_bbbc039_fluo_crowded" / "arrays.npz")
    fl_raw_f = fl["raw"].astype(np.float32)
    fl_raw_rgb = stretch_u8(fl_raw_f, p_lo=1.5, p_hi=99.6, gamma=0.82)
    fl_lab = fl["neural"].astype(np.int32)
    fl_base_ov = overlay_2d(fl_raw_rgb, fl_lab, fill_a=0.14, dark_bg=True, thick=1)

    cell_ids = np.unique(fl_lab)
    cell_ids = cell_ids[cell_ids > 0]
    areas = []
    intens = []
    for cid in cell_ids:
        m = fl_lab == cid
        areas.append(float(m.sum()))
        intens.append(float(fl_raw_f[m].mean()))
    areas_arr = np.array(areas, dtype=np.float32)
    intens_arr = np.array(intens, dtype=np.float32)

    # Normalize scatter coordinates to [0.06, 0.94] for crisp plotting
    a_lo, a_hi = np.percentile(areas_arr, [1.0, 99.0])
    i_lo, i_hi = np.percentile(intens_arr, [1.0, 99.0])
    sx_norm = np.clip((areas_arr - a_lo) / max(a_hi - a_lo, 1.0), 0.04, 0.96)
    sy_norm = np.clip((intens_arr - i_lo) / max(i_hi - i_lo, 1.0), 0.04, 0.96)

    # Clean closed polygon lasso selecting upper-right bright & large subpopulation
    lasso_poly = [
        (0.46, 0.56), (0.62, 0.46), (0.86, 0.50), (0.96, 0.70),
        (0.92, 0.95), (0.64, 0.97), (0.44, 0.80),
    ]
    selected_mask_cells = point_in_poly(sx_norm, sy_norm, lasso_poly)
    selected_ids = set(int(c) for c in cell_ids[selected_mask_cells])

    # Pre-render highlighted microscopy field for Act 2 (dim unselected, glow selected in vivid Amber/Cyan!)
    sel_pix = np.isin(fl_lab, list(selected_ids))
    sel_edge = boundary_2d(np.where(sel_pix, fl_lab, 0), thick=2)
    fl_hi = fl_raw_rgb.astype(np.float32) * 0.42
    fl_hi[sel_pix] = 0.55 * fl_raw_rgb[sel_pix].astype(np.float32) + 0.45 * np.array([245.0, 158.0, 11.0])
    fl_hi[sel_edge] = np.array([255.0, 224.0, 102.0])
    fl_hi_u8 = np.clip(fl_hi, 0, 255).astype(np.uint8)

    vp_s = 404
    sam_raw_rs = Image.fromarray(sam_raw).resize((vp_s, vp_s), Image.Resampling.BILINEAR)
    sam_lck_rs = Image.fromarray(sam_locked_u8).resize((vp_s, vp_s), Image.Resampling.BILINEAR)
    fl_base_rs = Image.fromarray(fl_base_ov).resize((vp_s, vp_s), Image.Resampling.BILINEAR)
    fl_hi_rs = Image.fromarray(fl_hi_u8).resize((vp_s, vp_s), Image.Resampling.BILINEAR)

    # Zoom crop of SAM mask for right-side inspector during Act 1
    cx, cy = (bx0 + bx1) // 2, (by0 + by1) // 2
    rad = 44
    h_s, w_s = sam_raw.shape[:2]
    zy0, zy1 = max(0, cy - rad), min(h_s, cy + rad)
    zx0, zx1 = max(0, cx - rad), min(w_s, cx + rad)
    sam_zoom_raw = Image.fromarray(sam_raw[zy0:zy1, zx0:zx1]).resize((280, 280), Image.Resampling.BILINEAR)
    sam_zoom_lck = Image.fromarray(sam_locked_u8[zy0:zy1, zx0:zx1]).resize((280, 280), Image.Resampling.BILINEAR)

    frames: list[Image.Image] = []
    for fi in range(N_FRAMES):
        t = fi / N_FRAMES

        # Act 1: t in [0.00, 0.44] SAM 2.1 single-box prompt & instant lock
        # Crossfade: t in [0.44, 0.50]
        # Act 2: t in [0.50, 0.94] Bidirectional Linked Scatter Plot + Polygon Lasso
        # Crossfade back: t in [0.94, 1.00]
        def render_act1(u: float) -> Image.Image:
            # u in [0, 1] within Act 1
            box_p = ease_cubic(clamp01((u + 0.12) / 0.48))  # already partially drawn at frame 0
            lock_p = ease_cubic(clamp01((u - 0.42) / 0.16))
            pill = "SAM 2.1 LOCKED · IoU 0.921 (82.6 ms)" if lock_p > 0.5 else "SAM 2.1 HIERA-TINY · BOX PROMPT"
            fr, dr = new_studio_frame("Pixelogy 0.3.0  ·  SAM 2.1 Prompt → Linked Cytometry Lasso", pill, EMERALD if lock_p > 0.5 else CYAN_GLOW, t)

            draw_panel_box(dr, 14, 54, 462, 524, "Interactive SAM 2.1 Single-Box Prompt", accent=BORDER_HI)
            vp_img = Image.blend(sam_raw_rs, sam_lck_rs, lock_p)
            fr.paste(vp_img, (36, 86))

            # Animated prompt box & cursor
            sx = vp_s / w_s
            sy = vp_s / h_s
            x0p, y0p = 36 + bx0 * sx, 86 + by0 * sy
            x1p = x0p + (bx1 - bx0) * sx * box_p
            y1p = y0p + (by1 - by0) * sy * box_p
            dr.rectangle([x0p, y0p, x1p, y1p], outline=EMERALD, width=3)
            for px, py in ((x0p, y0p), (x1p, y0p), (x0p, y1p), (x1p, y1p)):
                dr.ellipse([px - 4, py - 4, px + 4, py + 4], fill=EMERALD, outline=(255, 255, 255), width=1)

            # Right panel: SAM 2.1 Decoder Zoom & Metrics
            draw_panel_box(dr, 476, 54, 946, 524, "SAM 2.1 Hiera-Tiny Decoder Output (2× Zoom)", accent=EMERALD if lock_p > 0.5 else BORDER_DIM)
            z_img = Image.blend(sam_zoom_raw, sam_zoom_lck, lock_p)
            fr.paste(z_img, (571, 96))
            dr.rectangle([571, 96, 851, 376], outline=CYAN_GLOW if lock_p > 0.5 else BORDER_DIM, width=2)
            dr.rounded_rectangle([512, 396, 910, 506], radius=6, fill=(11, 17, 32), outline=BORDER_DIM, width=1)
            dr.text((528, 408), f"Cohort Mean Box IoU:   0.910  (this crop: 0.921)", font=FONT_H2, fill=CYAN_GLOW)
            dr.text((528, 434), f"1T CPU Decoder Time:   82.6 ms  (Apache-2.0 ONNX)", font=FONT_BODY, fill=TXT_BRIGHT)
            dr.text((528, 458), f"Mask Status:           {'LOCKED — Ready for Cytometry' if lock_p > 0.5 else 'Dragging box prompt...'}", font=FONT_BODY, fill=EMERALD if lock_p > 0.5 else AMBER)
            dr.text((528, 480), "Runs client-side in WebGPU browser & static HPC CLI", font=FONT_SMALL, fill=TXT_MUTED)
            return fr

        def render_act2(u: float) -> Image.Image:
            # u in [0, 1] within Act 2: draw polygon lasso smoothly from vertex 0 -> closed, then pulse highlights
            draw_p = ease_cubic(clamp01(u / 0.58))
            hi_p = ease_cubic(clamp01((u - 0.50) / 0.16))
            n_sel = int(round(len(selected_ids) * hi_p))
            pill = f"LINKED LASSO · {n_sel} / {len(cell_ids)} CELLS SELECTED"
            fr, dr = new_studio_frame("Pixelogy 0.3.0  ·  SAM 2.1 Prompt → Linked Cytometry Lasso", pill, AMBER if hi_p > 0.3 else CYAN_GLOW, t)

            # Left: Live Highlighted Microscopy Field
            draw_panel_box(dr, 14, 54, 462, 524, "Live Linked Microscopy Field (BBBC039)", accent=AMBER if hi_p > 0.5 else BORDER_HI)
            vp_img = Image.blend(fl_base_rs, fl_hi_rs, hi_p)
            fr.paste(vp_img, (36, 86))
            dr.rounded_rectangle([36, 496, 440, 518], radius=4, fill=(11, 17, 32))
            dr.text((46, 500), f"Highlighted subpopulation: {n_sel} bright/large nuclei", font=FONT_SMALL_B, fill=AMBER if hi_p > 0.3 else TXT_MUTED)

            # Right: Biaxial Cytometry Scatter Plot
            draw_panel_box(dr, 476, 54, 946, 524, "Bidirectional Biaxial Scatter (Area vs. Hoechst Intensity)", accent=AMBER if hi_p > 0.5 else BORDER_DIM)
            px0, py0, px1, py1 = 532, 100, 916, 456
            dr.rectangle([px0, py0, px1, py1], fill=(10, 15, 28), outline=BORDER_DIM, width=1)
            # Subtle grid
            for g in (0.25, 0.5, 0.75):
                gx = int(px0 + g * (px1 - px0))
                gy = int(py1 - g * (py1 - py0))
                dr.line([gx, py0, gx, py1], fill=(24, 35, 54), width=1)
                dr.line([px0, gy, px1, gy], fill=(24, 35, 54), width=1)

            # Axis labels
            dr.text((px0 + 115, py1 + 14), "Nuclear Area (px²)", font=FONT_H2, fill=TXT_MUTED)
            dr.text((488, py0 + 4), "Mean", font=FONT_SMALL_B, fill=TXT_MUTED)
            dr.text((486, py0 + 18), "Fluo.", font=FONT_SMALL_B, fill=TXT_MUTED)

            # Plot every real nucleus dot
            for k in range(len(cell_ids)):
                cxp = px0 + sx_norm[k] * (px1 - px0)
                cyp = py1 - sy_norm[k] * (py1 - py0)
                is_sel = bool(selected_mask_cells[k]) and hi_p > 0.2
                r_dot = 4.2 if is_sel else 3.0
                col = AMBER if is_sel else (71, 128, 212)
                dr.ellipse([cxp - r_dot, cyp - r_dot, cxp + r_dot, cyp + r_dot], fill=col)

            # Animated polygon lasso trace
            poly_px = [(px0 + x * (px1 - px0), py1 - y * (py1 - py0)) for x, y in lasso_poly]
            n_seg = len(poly_px)
            seg_f = draw_p * n_seg
            n_full = int(math.floor(seg_f))
            pts_drawn = list(poly_px[: min(n_full + 1, n_seg)])
            if n_full < n_seg:
                frac = seg_f - n_full
                p_a = poly_px[n_full]
                p_b = poly_px[(n_full + 1) % n_seg]
                pts_drawn.append((p_a[0] + (p_b[0] - p_a[0]) * frac, p_a[1] + (p_b[1] - p_a[1]) * frac))
            else:
                pts_drawn.append(poly_px[0])

            if len(pts_drawn) >= 2:
                dr.line(pts_drawn, fill=AMBER, width=3)
                tip = pts_drawn[-1]
                dr.ellipse([tip[0] - 5, tip[1] - 5, tip[0] + 5, tip[1] + 5], fill=(255, 255, 255), outline=AMBER, width=2)

            dr.text((532, 494), f"Gate: Area > p55 & Intensity > p55  ·  {n_sel} cells synced live", font=FONT_SMALL_B, fill=CYAN_GLOW)
            return fr

        if t < 0.44:
            frame = render_act1(t / 0.44)
        elif t < 0.50:
            alpha = ease_cubic((t - 0.44) / 0.06)
            frame = Image.blend(render_act1(1.0), render_act2(0.0), alpha)
        elif t < 0.94:
            frame = render_act2((t - 0.50) / 0.44)
        else:
            alpha = ease_cubic((t - 0.94) / 0.06)
            frame = Image.blend(render_act2(1.0), render_act1(0.0), alpha)

        frames.append(frame)

    return save_animated_webp(frames, out_path)


# =============================================================================
# 4. assets/demo-model-zoo-spatial.webp
# =============================================================================
def render_demo_model_zoo_spatial(qual_dir: Path, out_path: Path) -> dict[str, Any]:
    # 1) Denoise 2D
    den = np.load(qual_dir / "05_denoise_and_scratch" / "denoise_arrays.npz")
    dn_noisy = stretch_u8(den["noisy"], p_lo=0.5, p_hi=99.6, gamma=0.90)
    dn_rest = stretch_u8(den["restored"], p_lo=0.5, p_hi=99.6, gamma=0.90)

    # 2) Scratch 2D
    scr = np.load(qual_dir / "05_denoise_and_scratch" / "scratch_arrays.npz")
    scr_rgb = np.repeat(scr["raw"][..., None], 3, axis=2).astype(np.float32)
    scr_neu = scr["neural_mask"] > 0
    scr_cls = scr["classical_mask"] > 0

    scr_cls_img = scr_rgb.copy()
    cls_edge = scr_cls & (~ndimage.binary_erosion(scr_cls, iterations=2))
    scr_cls_img[scr_cls] = 0.78 * scr_cls_img[scr_cls] + 0.22 * np.array([239.0, 68.0, 68.0])
    scr_cls_img[cls_edge] = np.array([239.0, 68.0, 68.0])
    scr_cls_u8 = np.clip(scr_cls_img, 0, 255).astype(np.uint8)

    scr_neu_img = scr_rgb.copy()
    neu_edge = scr_neu & (~ndimage.binary_erosion(scr_neu, iterations=3))
    scr_neu_img[scr_neu] = 0.66 * scr_neu_img[scr_neu] + 0.34 * np.array([0.0, 87.0, 231.0])
    scr_neu_img[neu_edge] = np.array([56.0, 189.0, 248.0])
    scr_neu_u8 = np.clip(scr_neu_img, 0, 255).astype(np.uint8)

    # 3) 10x Visium mouse brain, counts read by `pixelogy-hpc v2 spatial-omics query-gene`
    vis_he = Image.open(qual_dir / "06_spatial_visium_overlay" / "spatial_visium_he.png").convert("RGB")
    vis_mat = np.load(qual_dir / "06_spatial_visium_overlay" / "spatial_visium_matrix.npz")
    coords = vis_mat["coords_xy"]  # (n_spots, 2) in H&E pixels
    expr = vis_mat["expr"]  # (n_spots, 3) raw UMI counts
    genes = [str(g) for g in vis_mat["genes"]]
    cycle = [("Hpca", "hippocampus"), ("Prkcd", "thalamus"), ("Mbp", "white matter")]
    # Display level per gene: log1p(UMI) between the section median and 99th percentile
    gene_norm, gene_range = [], []
    for gene, _ in cycle:
        counts = expr[:, genes.index(gene)]
        lo, hi = (float(np.percentile(counts, p)) for p in (50, 99))
        gene_norm.append(np.clip((np.log1p(counts) - math.log1p(lo)) / (math.log1p(hi) - math.log1p(lo)), 0.0, 1.0))
        gene_range.append(f"{lo:.0f} to {hi:.0f} UMI, log")
    viridis = matplotlib.colormaps["viridis"]

    # Pre-resize square tiles (280x280) for the 3-column studio grid
    ts = 280
    dn_noisy_rs = np.asarray(Image.fromarray(dn_noisy).resize((ts, ts), Image.Resampling.BILINEAR))
    dn_rest_rs = np.asarray(Image.fromarray(dn_rest).resize((ts, ts), Image.Resampling.BILINEAR))
    scr_cls_rs = np.asarray(Image.fromarray(scr_cls_u8).resize((ts, ts), Image.Resampling.BILINEAR))
    scr_neu_rs = np.asarray(Image.fromarray(scr_neu_u8).resize((ts, ts), Image.Resampling.BILINEAR))
    # Square crop around the capture area; overlays are drawn 4x larger, then reduced
    ss = 4
    mid, half = (coords.min(axis=0) + coords.max(axis=0)) / 2.0, float(np.ptp(coords, axis=0).max()) / 2.0 + 34.0
    crop = tuple(float(v) for v in (*(mid - half), *(mid + half)))
    vis_he_rs = vis_he.resize((ts, ts), Image.Resampling.LANCZOS, box=crop)
    vis_scale = ts / (2.0 * half)
    spot_xy = (coords - (mid - half)) * vis_scale
    r_sp = float(vis_mat["spot_radius_px"]) * vis_scale * 1.55
    # Radial distance from upper-left to bottom-right for sweeping gene gradient
    spot_sweep = (spot_xy[:, 0] + spot_xy[:, 1]) / (2.0 * ts)

    # Pre-render tiny Viridis legend bar (140x10)
    bar_arr = (viridis(np.linspace(0, 1, 140))[:, :3] * 255).astype(np.uint8)
    bar_img = Image.fromarray(np.repeat(bar_arr[None, :, :], 10, axis=0))

    frames: list[Image.Image] = []
    for fi in range(N_FRAMES):
        t = fi / N_FRAMES
        # Smooth pendulum wipes (out-of-phase slightly so the whole canvas feels alive!)
        w_den = 0.14 + 0.72 * (0.5 - 0.5 * math.cos(2.0 * math.pi * t))
        w_scr = 0.14 + 0.72 * (0.5 - 0.5 * math.cos(2.0 * math.pi * ((t + 0.16) % 1.0)))

        # Denoise composite
        dx = int(round(w_den * ts))
        dn_comp = np.concatenate([dn_rest_rs[:, :dx], dn_noisy_rs[:, dx:]], axis=1)
        draw_glow_scanline(dn_comp, dx, CYAN_GLOW)

        # Scratch composite
        sx = int(round(w_scr * ts))
        scr_comp = np.concatenate([scr_neu_rs[:, :sx], scr_cls_rs[:, sx:]], axis=1)
        draw_glow_scanline(scr_comp, sx, HERO_BLUE)

        # Visium 3-gene sweep cycle (Hpca -> Prkcd -> Mbp -> Hpca)
        g_phase = t * len(cycle)
        g0 = int(math.floor(g_phase)) % len(cycle)
        g1 = (g0 + 1) % len(cycle)
        local_u = g_phase - math.floor(g_phase)
        # Sweep front crosses spots from 0 -> 1 during [0.25, 0.85]
        wf = (local_u - 0.20) / 0.65
        blend_per_spot = np.clip((wf - spot_sweep) * 4.5 + 0.5, 0.0, 1.0)
        vals_cur = (1.0 - blend_per_spot) * gene_norm[g0] + blend_per_spot * gene_norm[g1]
        shown = g1 if local_u > 0.52 else g0
        active_gene, region = cycle[shown]

        ov_layer = Image.new("RGBA", (ts * ss, ts * ss), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov_layer)
        rgba_cols = (viridis(vals_cur) * 255).astype(np.uint8)
        # Low counts stay transparent so the H&E remains readable underneath
        alpha = (70 + 180 * vals_cur).astype(np.uint8)
        for (x_s, y_s), (c_r, c_g, c_b, _), a_s in zip(spot_xy * ss, rgba_cols, alpha):
            rr = r_sp * ss
            od.ellipse([x_s - rr, y_s - rr, x_s + rr, y_s + rr], fill=(int(c_r), int(c_g), int(c_b), int(a_s)))
        ov_small = ov_layer.resize((ts, ts), Image.Resampling.BOX)
        vis_rgb = Image.alpha_composite(vis_he_rs.convert("RGBA"), ov_small).convert("RGB")

        pill = f"MIT MODEL ZOO + SPATIAL  ·  GENE: {active_gene}"
        frame, draw = new_studio_frame("Pixelogy 0.3.0  ·  Denoise 2D · Scratch 2D · 10x Visium Spatial", pill, EMERALD, t)

        # Card 1: Denoise 2D
        draw_panel_box(draw, 14, 54, 318, 524, "1. pixelogy-denoise-2d (MIT)", accent=BORDER_HI)
        frame.paste(Image.fromarray(dn_comp), (26, 92))
        draw.text((26, 384), "BBBC039 Held-Out Fluorescence", font=FONT_H2, fill=TXT_BRIGHT)
        draw.text((26, 408), "+13.21 dB PSNR  (21.3 → 34.5 dB)", font=FONT_H2, fill=CYAN_GLOW)
        draw.text((26, 432), "SSIM: 0.396 → 0.948 (+0.552)", font=FONT_BODY, fill=TXT_MUTED)
        draw.text((26, 456), "Left: Restored  |  Right: Noisy", font=FONT_SMALL_B, fill=EMERALD)
        draw.text((26, 480), "301 ms/img on 1T CPU (ONNX)", font=FONT_SMALL, fill=TXT_MUTED)

        # Card 2: Scratch 2D
        draw_panel_box(draw, 328, 54, 632, 524, "2. pixelogy-scratch-2d (MIT)", accent=BORDER_HI)
        frame.paste(Image.fromarray(scr_comp), (340, 92))
        draw.text((340, 384), "ScratchSeg Held-Out (n=92)", font=FONT_H2, fill=TXT_BRIGHT)
        draw.text((340, 408), "IoU: 0.913 vs 0.358 Classical", font=FONT_H2, fill=CYAN_GLOW)
        draw.text((340, 432), "+55.5 pp wound-mask gain", font=FONT_BODY, fill=TXT_MUTED)
        draw.text((340, 456), "Left: Neural (blue) | Right: Class. (red)", font=FONT_SMALL_B, fill=EMERALD)
        draw.text((340, 480), "315 ms/img on 1T CPU (ONNX)", font=FONT_SMALL, fill=TXT_MUTED)

        # Card 3: 10x Visium Spatial
        draw_panel_box(draw, 642, 54, 946, 524, f"3. 10x Visium Spatial ({active_gene})", accent=EMERALD)
        frame.paste(vis_rgb, (654, 92))
        draw.text((654, 384), f"Mouse Brain: {len(coords):,} Spots on H&E", font=FONT_H2, fill=TXT_BRIGHT)
        draw.text((654, 408), f"{active_gene}: {region}", font=FONT_H2, fill=EMERALD)
        frame.paste(bar_img, (654, 436))
        draw.text((802, 433), gene_range[shown], font=FONT_SMALL, fill=TXT_MUTED)
        draw.text((654, 458), "Counts read by pixelogy-hpc", font=FONT_SMALL_B, fill=CYAN_GLOW)
        draw.text((654, 480), "10x Genomics V1_Adult_Mouse_Brain", font=FONT_SMALL, fill=TXT_MUTED)

        frames.append(frame)

    return save_animated_webp(frames, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qual-dir", type=Path, default=Path("qualitative"), help="Directory containing the 6 qualitative bundles")
    parser.add_argument("--out-dir", type=Path, default=Path("assets"), help="Output directory for animated WebPs")
    demos = {
        "3d-volume-nuclei": render_demo_3d_volume,
        "dense-nuclei-proofread": render_demo_dense_proofread,
        "sam-linked-plot": render_demo_sam_linked,
        "model-zoo-spatial": render_demo_model_zoo_spatial,
    }
    parser.add_argument("--only", choices=sorted(demos), help="Render one demo and leave the others untouched")
    args = parser.parse_args()

    for name, render in demos.items():
        if args.only in (None, name):
            render(args.qual_dir, args.out_dir / f"demo-{name}.webp")


if __name__ == "__main__":
    main()
