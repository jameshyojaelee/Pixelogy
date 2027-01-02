#!/usr/bin/env python3
"""Render the Pixelogy v0.4 film: 112 s master MP4, README animated WebP, and poster.

Deterministic, pure Python (NumPy, SciPy, Pillow, Matplotlib colormaps) plus FFmpeg for the MP4.
Twelve chapters of 8-10 s. Each one reveals in about 1.8 s, then holds still enough to read, then
dissolves over 0.65 s. Chapters 1-6 and 12 use the light porcelain theme. Chapters 7-11 use the dark
studio theme. The theme changes open as an iris from the amber focal pixel of the Pixelogy icon.

Everything on screen that looks like data is data. The asset bundle (--assets-dir) holds:
  he.npz, fluo.npz       BBBC038 H&E (RUO) and BBBC039 held-out fields with OmniCell-v2 ONNX masks
  hipsc.npz              BBBC034 hiPSC stack (Allen Institute, CC BY 4.0) with nuclei-3d v0.4 ONNX labels
  fewshot_fluo.npz       `pixelogy-hpc v4 fewshot fit-predict` output, trained on 7 labeled nuclei
  triage.json            `pixelogy-hpc v4 triage` output for the OmniCell-v2 masks
  deconv.npz             `pixelogy-hpc v2 deconv` output on a simulated blur of the BBBC034 stack
  mosaic.npz             `pixelogy-hpc v4 stitch basic-shading` on BBBC039 fields, simulated vignette
  denoise.npz, sam.npz   v0.3 model-zoo denoiser and SAM 2.1 box-prompt outputs
  blot.json, scan.json, blind.json, superplot.json      engine JSON from the matching commands
  plate.npz              BBBC013 96-well plate (Ilya Ravkin, CC BY 3.0), log2(nuclear / cytoplasmic) per well
  visium.npz, brain.png  10x Genomics V1 Adult Mouse Brain (CC BY 4.0), raw UMI counts
  mitosis.npz            NIH ImageJ sample time-lapse (public domain)
  fonts/                 Schibsted Grotesk and IBM Plex Mono (both SIL OFL 1.1)

Usage:
  python3 scripts/render_pixelogy_v04_film.py --assets-dir BUNDLE --proof PROOF_DIR
  python3 scripts/render_pixelogy_v04_film.py --assets-dir BUNDLE \
      --mp4-out dist/pixelogy-v0.4-commercial.mp4 \
      --webp-out assets/pixelogy-commercial.webp \
      --poster-out assets/pixelogy-commercial-poster.png
"""

from __future__ import annotations

import argparse
import colorsys
import functools
import io
import json
import math
import multiprocessing as mp
import os
import shutil
import struct
import subprocess
import time
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage

W, H, FPS = 1920, 1080, 60
EDGES = [0, 8, 17, 26, 35, 44, 53, 63, 72, 82, 92, 102, 112]  # chapter boundaries, seconds
DURATION_S = EDGES[-1]
TOTAL_FRAMES = DURATION_S * FPS
XFADE = 0.65
MX = 96  # side margin

REPO = Path(__file__).resolve().parents[1]
SAMPLES = REPO / "apps/web/public/samples"
ASSETS = Path(".")
STILL = False  # True while the README loop renders
A: dict = {}


class Theme:
    def __init__(self, top, bot, ink, sub, line, card, accent, good, amber):
        self.top, self.bot, self.ink, self.sub, self.line = top, bot, ink, sub, line
        self.card, self.accent, self.good, self.amber = card, accent, good, amber


LIGHT = Theme((254, 254, 252), (232, 240, 245), (18, 44, 68), (62, 88, 110), (203, 217, 227),
              (255, 255, 255), (29, 78, 216), (11, 116, 110), (245, 158, 11))
DARK = Theme((9, 24, 38), (14, 37, 56), (243, 248, 251), (178, 200, 216), (43, 74, 98),
             (17, 42, 62), (104, 205, 240), (82, 219, 172), (250, 176, 46))


# ------------------------------------------------------------------ math
def clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else hi if x > hi else x


def ramp(t, a, b):
    """Cubic ease in-out from 0 at time a to 1 at time b."""
    u = clamp((t - a) / (b - a))
    return 4 * u**3 if u < 0.5 else 1 - (2 - 2 * u) ** 3 / 2


def settle(t, a, b):
    return 1 - (1 - clamp((t - a) / (b - a))) ** 3


def mix(c0, c1, u):
    return tuple(int(round(a + (b - a) * u)) for a, b in zip(c0, c1))


# ------------------------------------------------------------------ type
@functools.lru_cache(None)
def font(size, weight=450, mono=False):
    d = ASSETS / "fonts"
    if mono:
        return ImageFont.truetype(str(d / "IBMPlexMono-Medium.ttf"), size)
    f = ImageFont.truetype(str(d / "SchibstedGrotesk.ttf"), size)
    f.set_variation_by_axes([weight])
    return f



def wrap(text, f, width):
    lines = []
    for para in text.split("\n"):
        cur = ""
        for word in para.split(" "):
            trial = f"{cur} {word}".strip()
            if cur and f.getlength(trial) > width:
                lines.append(cur)
                cur = word
            else:
                cur = trial
        lines.append(cur)
    return lines


@functools.lru_cache(512)
def text_mask(text, size, weight, mono=False):
    f = font(size, weight, mono)
    w = int(math.ceil(f.getlength(text))) + 8
    asc, desc = f.getmetrics()
    m = Image.new("L", (w, asc + desc + 4), 0)
    ImageDraw.Draw(m).text((2, 0), text, font=f, fill=255)
    return m


def text(im, x, y, s, size, color, weight=450, a=1.0, mono=False, align="l"):
    """Draw one line with its top at y. Returns the advance width."""
    m = text_mask(s, size, weight, mono)
    x = x - 2 if align == "l" else x - m.width + 6 if align == "r" else x - m.width // 2
    if a > 0.004:
        im.paste(color, (int(x), int(y)), m if a >= 0.996 else m.point(lambda v: int(v * a)))
    return m.width - 8


def para(im, x, y, s, size, color, width, weight=450, a=1.0, lead=1.3):
    for ln in wrap(s, font(size, weight), width):
        text(im, x, y, ln, size, color, weight, a)
        y += int(round(size * lead))
    return y


# ------------------------------------------------------------------ surfaces
@functools.lru_cache(4)
def backdrop(dark):
    th = DARK if dark else LIGHT
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = np.clip(0.18 * xx / W + 0.82 * yy / H, 0, 1)[..., None]
    a = np.array(th.top, np.float32) * (1 - u) + np.array(th.bot, np.float32) * u
    a += np.random.default_rng(4).uniform(-0.5, 0.5, a.shape[:2] + (1,))  # dither against banding
    return Image.fromarray(np.clip(a + 0.5, 0, 255).astype(np.uint8))


@functools.lru_cache(256)
def rr_mask(w, h, r):
    m = Image.new("L", (w * 4, h * 4), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, w * 4 - 1, h * 4 - 1], r * 4, fill=255)
    return m.resize((w, h), Image.Resampling.LANCZOS)


def scaled(m, a):
    return m if a >= 0.996 else m.point(lambda v: int(v * a))


def rrect(im, box, r, fill, a=1.0):
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    if a > 0.004 and x1 > x0 and y1 > y0:
        im.paste(fill, (x0, y0), scaled(rr_mask(x1 - x0, y1 - y0, r), a))


def ring(im, box, r, color, width=2, a=1.0):
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    w, h = x1 - x0, y1 - y0
    m = ring_mask(w, h, r, width)
    im.paste(color, (x0, y0), scaled(m, a))


@functools.lru_cache(256)
def ring_mask(w, h, r, width):
    m = Image.new("L", (w * 4, h * 4), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, w * 4 - 1, h * 4 - 1], r * 4, outline=255, width=width * 4)
    return m.resize((w, h), Image.Resampling.LANCZOS)


def put(im, src, box, r=14, a=1.0, dy=0, line=None):
    """Paste an image, already sized to the box, with rounded corners and an optional hairline."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    y0, y1 = y0 + int(dy), y1 + int(dy)
    if a <= 0.004:
        return
    im.paste(src, (x0, y0), scaled(rr_mask(x1 - x0, y1 - y0, r), a))
    if line:
        ring(im, (x0, y0, x1, y1), r, line, 2, a)


def slow(t):
    """Clock for slow camera drift. The README loop holds single frames, so there the drift eases to a stop in the reveal."""
    return 4.0 * (1 - (1 - clamp(t / 2.2)) ** 3) if STILL else t


def view(src, w, h, cx=0.5, cy=0.5, zoom=1.0):
    """Subpixel cover crop: centre (cx, cy) in source fractions, zoom >= 1."""
    sw, sh = src.size
    s = min(sw / w, sh / h) / zoom
    bw, bh = w * s, h * s
    x = clamp(cx * sw - bw / 2, 0, sw - bw)
    y = clamp(cy * sh - bh / 2, 0, sh - bh)
    flt = Image.Resampling.BICUBIC if s < 1.2 else Image.Resampling.LANCZOS
    return src.resize((w, h), flt, box=(x, y, x + bw, y + bh)), (x, y, 1 / s)


def wipe(left, right, x, color, lw=5):
    """Show `left` up to x, `right` beyond it, with a solid divider."""
    out = right.copy()
    x = int(round(x))
    if x > 0:
        out.paste(left.crop((0, 0, min(x, left.width), left.height)), (0, 0))
    if 0 < x < left.width:
        ImageDraw.Draw(out).rectangle([x - lw // 2, 0, x + lw // 2, left.height], fill=color)
    return out


class AA:
    """2x supersampled vector overlay for a region of the frame."""

    def __init__(self, im, box):
        self.im, self.box = im, tuple(int(v) for v in box)
        x0, y0, x1, y1 = self.box
        self.o = Image.new("RGBA", ((x1 - x0) * 2, (y1 - y0) * 2), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.o)

    def p(self, pts):
        return [((x - self.box[0]) * 2, (y - self.box[1]) * 2) for x, y in pts]

    def line(self, pts, color, width, a=1.0):
        if len(pts) > 1 and a > 0.004:
            self.d.line(self.p(pts), fill=(*color, int(255 * a)), width=max(1, int(width * 2)), joint="curve")

    def dot(self, x, y, r, color, a=1.0, outline=None, ow=2):
        (px, py), = self.p([(x, y)])
        if r > 0 and a > 0.004:
            self.d.ellipse([px - 2 * r, py - 2 * r, px + 2 * r, py + 2 * r], fill=(*color, int(255 * a)),
                           outline=(*outline, int(255 * a)) if outline else None, width=ow * 2)

    def circle(self, x, y, r, color, width, a=1.0):
        (px, py), = self.p([(x, y)])
        self.d.ellipse([px - 2 * r, py - 2 * r, px + 2 * r, py + 2 * r], outline=(*color, int(255 * a)), width=int(width * 2))

    def rect(self, box, color, width, a=1.0):
        (x0, y0), (x1, y1) = self.p([(box[0], box[1]), (box[2], box[3])])
        self.d.rectangle([x0, y0, x1, y1], outline=(*color, int(255 * a)), width=int(width * 2))

    def poly(self, pts, color, a=1.0):
        self.d.polygon(self.p(pts), fill=(*color, int(255 * a)))

    def done(self):
        o = self.o.resize((self.o.width // 2, self.o.height // 2), Image.Resampling.BOX)
        self.im.paste(o.convert("RGB"), self.box[:2], o.getchannel("A"))


def partial(pts, u):
    """First fraction u of a polyline by length."""
    p = np.asarray(pts, float)
    if u >= 1 or len(p) < 2:
        return [tuple(q) for q in p] if u > 0 else []
    seg = np.hypot(*np.diff(p, axis=0).T)
    c = np.r_[0, np.cumsum(seg)]
    d = u * c[-1]
    k = int(np.searchsorted(c, d, "right")) - 1
    k = min(max(k, 0), len(seg) - 1)
    q = p[k] + (p[k + 1] - p[k]) * ((d - c[k]) / max(seg[k], 1e-9))
    return [tuple(v) for v in p[: k + 1]] + [tuple(q)]


# ------------------------------------------------------------------ icon (matches assets/icon.svg)
@functools.lru_cache(8)
def icon(size):
    s = 1024
    k = s / 512
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32) / s
    u = np.clip(0.3 * xx + 0.8 * yy, 0, 1)[..., None]
    porc = np.array([254, 254, 252]) * (1 - u) + np.array([235, 242, 246]) * u
    im = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    im.paste(Image.fromarray(porc.astype(np.uint8)), (0, 0), sq := Image.new("L", (s, s), 0))
    ImageDraw.Draw(sq).rounded_rectangle([10 * k, 10 * k, 502 * k, 502 * k], 122 * k, fill=255)
    im.paste(Image.fromarray(porc.astype(np.uint8)), (0, 0), sq)
    im.putalpha(sq)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([10 * k, 10 * k, 502 * k, 502 * k], 122 * k, outline=(207, 221, 230, 255), width=int(5 * k))
    for seg in ((78, 251, 434, 261), (251, 78, 261, 434)):
        d.rounded_rectangle([v * k for v in seg], 5 * k, fill=(137, 165, 184, 255))
    for x, y in ((112, 112), (316, 112), (112, 316), (316, 316)):
        d.rounded_rectangle([x * k, y * k, (x + 84) * k, (y + 84) * k], 18 * k, fill=(23, 54, 82, 255))
    t = np.clip((xx * 512 - 112 + yy * 512 - 112) / 576, 0, 1)
    stops = np.array([[29, 78, 216], [14, 116, 144], [13, 148, 136]], float)
    grad = np.stack([np.interp(t, [0, 0.5, 1], stops[:, c]) for c in range(3)], -1).astype(np.uint8)
    m = Image.new("L", (s, s), 0)
    md = ImageDraw.Draw(m)
    for x, y in ((214, 112), (112, 214), (316, 214), (214, 316)):
        md.rounded_rectangle([x * k, y * k, (x + 84) * k, (y + 84) * k], 18 * k, fill=255)
    im.paste(Image.fromarray(grad), (0, 0), m)
    d.rounded_rectangle([205 * k, 205 * k, 307 * k, 307 * k], 27 * k, fill=(255, 255, 255, 255))
    d.rounded_rectangle([215 * k, 215 * k, 297 * k, 297 * k], 17 * k, fill=(23, 54, 82, 255))
    d.rounded_rectangle([233 * k, 233 * k, 279 * k, 279 * k], 11 * k, fill=(245, 158, 11, 255))
    return im.resize((size, size), Image.Resampling.LANCZOS)


# ------------------------------------------------------------------ shared furniture
def progress(im, th, ch, u=1.0):
    """Twelve pixels, one per chapter. The amber focal pixel marks the current one."""
    s, g = 18, 9
    x0, y0 = W - MX - 12 * s - 11 * g, 84
    for i in range(12):
        x = x0 + i * (s + g)
        rrect(im, (x, y0, x + s, y0 + s), 5, mix(th.line, th.ink, 0.55) if i < ch else th.line)
    x = x0 + (ch - 1 + u) * (s + g) if ch else x0
    rrect(im, (x, y0, x + s, y0 + s), 5, th.amber)


def frame_base(ch, t):
    th = DARK if 6 <= ch <= 10 else LIGHT
    im = backdrop(th is DARK).copy()
    if ch not in (0, 11):
        ic = icon(46)
        im.paste(ic, (MX, 72), ic)
        text(im, MX + 62, 77, "Pixelogy v0.4", 28, th.ink, 600)
    progress(im, th, ch, ramp(t, 0.1, 0.8))
    return im, th


def header(im, th, t, head, sub, size=84, sub_w=1740):
    """Top-of-frame headline and subtitle."""
    u = settle(t, 0.15, 0.9)
    text(im, MX, 140 + 14 * (1 - u), head, size, th.ink, 700, u)
    v = settle(t, 0.35, 1.1)
    para(im, MX, 250 + 10 * (1 - v), sub, 36, th.sub, sub_w, 450, v)


def column(im, th, t, head, sub, rows, w=700, size=76, y=168):
    """Left text column: headline, subtitle, stacked readouts."""
    u = settle(t, 0.15, 0.9)
    y = para(im, MX, y + 14 * (1 - u), head, size, th.ink, w, 700, u, lead=1.08)
    v = settle(t, 0.35, 1.1)
    y = para(im, MX, 24 + y - 14 * (1 - u) + 10 * (1 - v), sub, 36, th.sub, w, 450, v, lead=1.32)
    rh = 102
    y0 = H - 72 - rh * len(rows)
    vw = max([font(50, 700).getlength(r[0]) for r in rows] + [0]) + 32
    for i, (val, lab) in enumerate(rows):
        a = settle(t, 0.8 + 0.14 * i, 1.5 + 0.14 * i)
        yy = y0 + i * rh
        ImageDraw.Draw(im).line([MX, yy, MX + w, yy], fill=mix(th.bot, th.line, a), width=2)
        text(im, MX, yy + 20, val, 50, th.accent, 700, a)
        ls = wrap(lab, font(28, 500), w - vw)
        ly = yy + (rh - 34 * len(ls)) // 2
        for ln in ls:
            text(im, MX + vw, ly, ln, 28, th.ink, 500, a)
            ly += 34


def strip(im, th, t, cells, y=910, x0=MX, x1=W - MX):
    """Readout strip along the bottom: value above label, hairline dividers."""
    n = len(cells)
    cw = (x1 - x0) / n
    for i, (val, lab) in enumerate(cells):
        a = settle(t, 0.8 + 0.14 * i, 1.5 + 0.14 * i)
        x = x0 + i * cw
        if i:
            ImageDraw.Draw(im).line([x - 28, y + 6, x - 28, y + 88], fill=mix(th.bot, th.line, a), width=2)
        text(im, x, y - 6, val, 52, th.accent, 700, a)
        text(im, x, y + 58, lab, 27, th.ink, 500, a)


def caption(im, th, x, y, s, a=1.0, size=26, color=None, weight=500, align="l"):
    text(im, x, y, s, size, color or th.sub, weight, a, align=align)


def chip(im, x, y, s, a=1.0, fg=(18, 44, 68), bg=(254, 254, 252), size=26, right=False):
    w = int(font(size, 600).getlength(s)) + 30
    x = x - w if right else x
    rrect(im, (x, y, x + w, y + size + 20), 10, bg, a)
    text(im, x + 15, y + 6, s, size, fg, 600, a)
    return w


# ------------------------------------------------------------------ data to picture
def stretch(a, lo=1.0, hi=99.8, g=0.8):
    a = a.astype(np.float32)
    p, q = np.percentile(a, [lo, hi])
    return np.clip((a - p) / max(q - p, 1e-6), 0, 1) ** g


def rgb(a):
    a = np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8)
    return Image.fromarray(a if a.ndim == 3 else np.repeat(a[..., None], 3, 2))


def palette(n, seed=0.11, s=0.62, v=1.0):
    return np.array([(0, 0, 0)] + [colorsys.hsv_to_rgb((seed + 0.618034 * i) % 1, s, v) for i in range(1, n + 1)], np.float32)


def up(a, k, order=1):
    return ndimage.zoom(a, (k, k) + (1,) * (a.ndim - 2), order=order)


def up_labels(lab, k):
    """Nearest-neighbour upscale with the staircase smoothed by a small majority filter."""
    big = np.kron(lab, np.ones((k, k), lab.dtype))
    best = np.zeros(big.shape, np.float32)
    out = np.zeros_like(big)
    edge = ndimage.binary_dilation(ndimage.grey_dilation(big, 3) != ndimage.grey_erosion(big, 3), iterations=k)
    for sl, i in zip(ndimage.find_objects(big), range(1, int(big.max()) + 1)):
        if sl is None:
            continue
        sl = tuple(slice(max(s.start - 2 * k, 0), s.stop + 2 * k) for s in sl)
        g = ndimage.gaussian_filter((big[sl] == i).astype(np.float32), 0.8 * k)
        win = (g > 0.5) & (g > best[sl])
        out[sl][win] = i
        best[sl][win] = g[win]
    return np.where(edge, out, big)


def overlay(base, lab, col, fill=0.35, width=2):
    """Tint instances and draw their outlines. base is float RGB in [0, 1]."""
    o = base.copy()
    fg = lab > 0
    o[fg] = (1 - fill) * o[fg] + fill * col[lab[fg]]
    core = ndimage.minimum_filter(lab, 2 * width + 1) != ndimage.maximum_filter(lab, 2 * width + 1)
    e = fg & core
    o[e] = col[lab[e]]
    return o


def raycast(yaw, pitch, w, h, zoom, mode, clip=1.0):
    """Front-to-back render of the hiPSC stack: 'raw' three-channel emission, or 'surf' label surfaces."""
    vol, occ, col = A["v_rgb"], A["v_occ"], A["v_col"]
    nz, ny, nx = (vol[0] if mode == "raw" else occ).shape
    sz = 4.2 if mode == "raw" else 2.1  # axial / lateral voxel size; labels are binned 2x laterally
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    px = nx / (w * zoom)
    u, v = np.meshgrid((np.arange(w) - w / 2) * px, (np.arange(h) - h / 2) * px)
    u, v = u.astype(np.float32), v.astype(np.float32)
    right = np.array([cy, 0, sy], np.float32)
    down = np.array([sp * sy, cp, -sp * cy], np.float32)
    fwd = np.array([-cp * sy, sp, cp * cy], np.float32)
    half = np.array([nx / 2, ny / 2, nz * sz / 2], np.float32)
    o = u[..., None] * right + v[..., None] * down
    inv = 1 / np.where(np.abs(fwd) < 1e-4, 1e-4, fwd)
    lim = half * np.array([1, 1, 1], np.float32)
    t0, t1 = (-lim - o) * inv, (lim - o) * inv
    near, far = np.minimum(t0, t1).max(-1), np.maximum(t0, t1).min(-1)
    hit = far > near
    acc = np.zeros((h, w, 3), np.float32)
    alpha = np.zeros((h, w), np.float32)
    step = 2.0 if mode == "raw" else 1.25
    idx = np.nonzero(hit)
    oo, nn, ff = o[idx], near[idx], far[idx]
    A_, C_ = np.zeros(len(nn), np.float32), np.zeros((len(nn), 3), np.float32)
    d = nn + 0.5 * step
    live = np.arange(len(nn))
    off = np.array([half[0], half[1], half[2]], np.float32)
    while len(live):
        p = oo[live] + d[live, None] * fwd + off
        c = np.stack([p[:, 2] / sz, p[:, 1], p[:, 0]])
        depth = 1.0 - 0.35 * np.clip((d[live] + half[2]) / (2 * half[2]), 0, 1)
        if mode == "raw":
            s = np.stack([ndimage.map_coordinates(vol[k], c, order=1, mode="nearest") for k in range(3)], -1)
            m = s.max(-1)
            a = np.clip(0.02 + (m - 0.05) * 0.70, 0.015, 1)
            C_[live] += ((1 - A_[live]) * a * depth)[:, None] * s / np.maximum(m, 1e-3)[:, None] * (0.10 + 1.15 * m)[:, None]
            A_[live] += (1 - A_[live]) * a
        else:
            s = ndimage.map_coordinates(occ, c, order=1, mode="constant")
            h_ = s > 0.5
            if h_.any():
                q = c[:, h_]
                e = 1.2
                g = np.stack([ndimage.map_coordinates(occ, q + np.array(dv, np.float32)[:, None] * e, order=1, mode="constant")
                              - ndimage.map_coordinates(occ, q - np.array(dv, np.float32)[:, None] * e, order=1, mode="constant")
                              for dv in ((0, 0, 1), (0, 1, 0), (1 / sz, 0, 0))], -1)
                n_ = -g / np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-5)
                light = np.array([-0.45, -0.7, 0], np.float32)[0] * right + -0.65 * down - 0.62 * fwd
                light = light / np.linalg.norm(light)
                dif = np.clip(n_ @ light, 0, 1)
                fac = np.clip(-(n_ @ fwd), 0, 1)
                spec = np.clip(n_ @ ((light - fwd) / np.linalg.norm(light - fwd)), 0, 1) ** 28
                ci = np.stack([ndimage.map_coordinates(col[k], q, order=0, mode="nearest") for k in range(3)], -1)
                k_ = live[h_]
                C_[k_] = ci * (0.26 + 0.78 * dif * depth[h_])[:, None] + 0.28 * spec[:, None] + 0.10 * (1 - fac)[:, None]
                A_[k_] = 1
        d[live] += step
        live = live[(d[live] < ff[live]) & (A_[live] < 0.97)]
    acc[idx], alpha[idx] = C_, A_
    return acc, alpha


def ray_panel(yaw, pitch, w, h, zoom, mode, bg=(7, 17, 28)):
    c, a = raycast(yaw, pitch, w, h, zoom, mode)
    b = np.array(bg, np.float32) / 255
    c = c * 1.08 if mode == "raw" else c
    return rgb(np.clip(c + (1 - a)[..., None] * b, 0, 1))


def hilbert(order):
    n = 1 << order
    pts = []
    for d in range(n * n):
        x = y = 0
        t, s = d, 1
        while s < n:
            rx = 1 & (t // 2)
            ry = 1 & (t ^ rx)
            if ry == 0:
                if rx == 1:
                    x, y = s - 1 - x, s - 1 - y
                x, y = y, x
            x, y = x + s * rx, y + s * ry
            t //= 4
            s *= 2
        pts.append((x, y))
    return np.array(pts)


def load_assets():
    def npz(n):
        return np.load(ASSETS / f"{n}.npz")

    def js(n):
        return json.loads((ASSETS / f"{n}.json").read_text())

    # Blot
    g = np.asarray(Image.open(SAMPLES / "nih_gel_blot.tif").convert("L"))
    A["gel_u8"] = g
    A["gel"] = rgb(g / 255.0)
    A["blot"] = js("blot")
    # 2D nuclei
    z = npz("fluo")
    L = z["lab"].astype(np.int32)
    k = 3
    A["fl_g"] = np.repeat(up(stretch(z["raw"]), k)[..., None], 3, 2).clip(0, 1)
    L3 = up_labels(L, k)
    A["fl"] = rgb(A["fl_g"])
    A["fl_ov"] = rgb(overlay(A["fl_g"], L3, palette(L.max()), 0.34, 2))
    z = npz("he")
    Lh = z["lab"].astype(np.int32)
    he = up(z["raw"] / 255.0, 4).clip(0, 1).astype(np.float32)
    A["he"] = rgb(he)
    A["he_ov"] = rgb(overlay(he, up_labels(Lh, 4), palette(Lh.max(), 0.05, 0.9, 0.95), 0.30, 3))
    # Few-shot
    z2 = npz("fewshot_fluo")
    P = z2["pred"].astype(np.int32)
    roi = z2["train"].astype(np.int32)
    yy, xx = np.nonzero(roi)
    A["fs_box"] = (xx.min() * k, yy.min() * k, xx.max() * k, yy.max() * k)
    amb = np.tile(np.array([[1.0, 0.70, 0.20]], np.float32), (roi.max() + 1, 1))
    dim = A["fl_g"] * np.array([0.80, 0.90, 1.0], np.float32)
    A["fs_raw"] = rgb(dim)
    lab3 = up_labels(roi, k)
    A["fs_lab"] = rgb(overlay(dim, lab3, amb, 0.5, 2))
    cy = np.tile(np.array([[0.33, 0.86, 0.68]], np.float32), (P.max() + 1, 1))
    P3 = up_labels(P, k)
    P3[lab3 > 0] = 0
    o = overlay(dim, P3, cy, 0.40, 2)
    A["fs_out"] = rgb(overlay(o, lab3, amb, 0.5, 2))
    A["triage"] = js("triage")
    # 3D stack
    z = npz("hipsc")
    lab = z["lab"]
    n = int(lab.max())
    nuc, mem, gfp = (ndimage.gaussian_filter(z[c].astype(np.float32) / 255, (0.5, 1.1, 1.1)) for c in ("nuc", "mem", "gfp"))
    A["v_rgb"] = np.stack([0.30 * nuc + 1.00 * mem, 0.58 * nuc + 0.42 * gfp + 0.42 * mem, 1.00 * nuc + 0.42 * gfp]).clip(0, 1)
    solid = ndimage.binary_closing(lab > 0, iterations=3)
    cc, m = ndimage.label(solid)
    solid &= np.r_[False, np.bincount(cc.ravel())[1:] > 900][cc]  # hide crumbs, keep every full nucleus
    A["v_occ"] = ndimage.gaussian_filter(solid.astype(np.float32), (1.0, 2.6, 2.6))
    near = ndimage.distance_transform_edt(lab == 0, return_distances=False, return_indices=True)
    pal = palette(n, 0.42, 0.50, 1.0)
    A["v_col"] = pal[lab[tuple(near)]].transpose(3, 0, 1, 2)
    A["v_n"] = n
    # Optics
    z = npz("denoise")
    A["dn0"], A["dn1"] = (rgb(up(stretch(z[c], 0.5, 99.7, 0.85), 2)) for c in ("noisy", "rest"))
    z = npz("deconv")
    A["dc0"], A["dc1"] = (rgb(up(stretch(z[c], 1, 99.7, 0.9), 2)) for c in ("blur", "rl"))
    z = npz("mosaic")

    def tile(a):
        return a.reshape(4, 4, 130, 130).transpose(0, 2, 1, 3).reshape(520, 520)

    m0, m1 = tile(z["tiles"]), tile(z["corr"])
    ref = np.percentile(m1, [1, 99.6])
    A["ms0"], A["ms1"] = (rgb((((m - ref[0] * 0.80) / (ref[1] - ref[0] * 0.80)).clip(0, 1)) ** 0.62) for m in (m0, m1))
    # Histology
    hd = Image.open(SAMPLES / "cmmi_ihc_hdab.png").convert("RGB")
    A["hdab"] = hd.resize((2048, 2048), Image.Resampling.LANCZOS)
    a = np.asarray(hd, np.float32)
    brown = (a[..., 0] - a[..., 2]) > 42
    gland = ndimage.gaussian_filter(brown.astype(np.float32), 9) > 0.45
    gland = ndimage.binary_fill_holes(ndimage.binary_opening(gland, iterations=8))
    sdf = ndimage.distance_transform_edt(~gland) - ndimage.distance_transform_edt(gland)
    A["sdf"] = ndimage.gaussian_filter(up(ndimage.gaussian_filter(sdf, 2.5).astype(np.float32), 2), 1.5)
    # Mitosis
    m = npz("mitosis")["m"].astype(np.float32)
    lo0, hi0 = np.percentile(m[:, 0], [20, 99.95])
    lo1, hi1 = np.percentile(m[:, 1], [20, 99.9])
    r = ((m[:, 0] - lo0) / (hi0 - lo0)).clip(0, 1) ** 0.7
    b = ((m[:, 1] - lo1) / (hi1 - lo1)).clip(0, 1) ** 0.75
    A["mito"] = [rgb(np.dstack([r[i] * 1.0 + b[i] * 0.10, b[i] * 0.78 + r[i] * 0.55, b[i] * 0.92 + r[i] * 0.12]).clip(0, 1)).resize(
        (171 * 3, 196 * 3), Image.Resampling.BICUBIC) for i in range(51)]
    # Plate
    z = npz("plate")
    A["plate"] = z["V"]

    def well(g_, d_):
        g_, d_ = (ndimage.gaussian_filter(v.astype(np.float32), 0.6) for v in (g_, d_))
        g_, d_ = stretch(g_, 5, 99.7, 0.8), stretch(d_, 20, 99.7, 0.9)
        return rgb(np.dstack([0.10 * g_ + 0.12 * d_, 0.95 * g_ + 0.28 * d_, 0.35 * g_ + 0.95 * d_]).clip(0, 1))

    A["wells"] = [well(z["g1"], z["d1"]), well(z["g2"], z["d2"])]
    A["sp"] = js("superplot")
    # SAM
    z = npz("sam")
    raw = z["raw"].astype(np.float32)
    raw = ((raw - np.percentile(raw, 1)) / (np.percentile(raw, 99.5) - np.percentile(raw, 1))).clip(0, 1)
    k = 5
    big = up(raw, k).clip(0, 1)
    msk = ndimage.gaussian_filter(np.kron(z["mask"] > 0, np.ones((k, k))).astype(np.float32), 3) > 0.5
    A["sam0"] = rgb(big)
    col = np.array([[0, 0, 0], [0.05, 0.62, 0.48]], np.float32)
    A["sam1"] = rgb(overlay(big, msk.astype(np.int32), col, 0.55, 3))
    A["sam_box"] = [float(v) for v in z["box"]]
    # Spatial
    br = Image.open(ASSETS / "brain.png").convert("RGB")
    z = npz("visium")
    A["sp_xy"], A["sp_d"] = z["xy"], float(z["diam"])
    e = np.log1p(z["expr"])
    A["sp_e"] = [(e[:, j] - np.percentile(e[:, j], 5)) / (np.percentile(e[:, j], 99.5) - np.percentile(e[:, j], 5)) for j in (0, 1)]
    A["sp_e"] = [v.clip(0, 1) for v in A["sp_e"]]
    tm = np.zeros((br.height, br.width), np.float32)
    x, y = z["xy"].T.astype(int)
    tm[y, x] = 1
    cov = ndimage.gaussian_filter((ndimage.distance_transform_edt(tm == 0) < 17).astype(np.float32), 5)
    ba = np.asarray(br, np.float32) / 255
    sat = ndimage.gaussian_filter(ba.max(-1) - ba.min(-1), 3)
    tissue = np.clip((sat - 0.06) / 0.08, 0, 1) * cov
    A["brain_a"] = Image.fromarray((tissue * 255).astype(np.uint8))
    A["brain"] = rgb(np.clip((ba - 0.18) * 1.12, 0, 1) * np.array([0.80, 0.80, 0.90]))
    lo, hi = z["xy"].min(0), z["xy"].max(0)
    hb = hilbert(5)
    key = {tuple(p): i for i, p in enumerate(hb)}
    q = np.clip((z["xy"] - lo) / (hi - lo).max() * 32, 0, 31).astype(int)
    A["sp_order"] = np.array([key[tuple(v)] for v in q]) / 1023
    A["hil"] = (hb + 0.5) / 32 * (hi - lo).max() + lo
    # Forensics
    A["fig_a"], A["fig_b"] = (Image.open(ASSETS / f).convert("RGB") for f in ("fig2c.png", "fig5a.png"))
    A["scan"] = js("scan")[0]
    A["blind"] = js("blind")
    A["glyph"] = app_glyphs()
    # Still shared by every frame of the opening
    A["still3d"] = ray_panel(-0.45, 0.62, 860, 640, 1.16, "raw")


def spots(box, zoom, cx, cy, mix_u, reveal, radius=1.0, dark=True):
    """Mouse-brain section with expression spots, cropped to box. Returns an RGB patch on the theme ground."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    patch, (ox, oy, s) = view(A["brain"], w, h, cx, cy, zoom)
    al, _ = view(A["brain_a"], w, h, cx, cy, zoom)
    ground = backdrop(dark).crop(box)
    ground.paste(patch, (0, 0), al.point(lambda v: int(v * (0.62 if dark else 1.0))))
    e = A["sp_e"][0] * (1 - mix_u) + A["sp_e"][1] * mix_u
    cmap = matplotlib.colormaps["inferno"]
    ov = Image.new("RGBA", (w * 2, h * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    col = (cmap(0.16 + 0.80 * e)[:, :3] * 255).astype(int)
    r = A["sp_d"] * s * radius  # diameter in frame px equals radius in 2x px
    for i in np.argsort(e):
        a = clamp((reveal - A["sp_order"][i]) * 8)
        if a <= 0:
            continue
        px, py = (A["sp_xy"][i] - (ox, oy)) * s * 2
        if -r < px < 2 * w + r and -r < py < 2 * h + r:
            d.ellipse([px - r, py - r, px + r, py + r], fill=(*col[i], int(255 * a * (0.30 + 0.65 * e[i] ** 0.7))))
    ov = ov.resize((w, h), Image.Resampling.BOX)
    ground.paste(ov.convert("RGB"), (0, 0), ov.getchannel("A"))
    return ground, (ox, oy, s)


def plate_img(w, h, u=1.0, letters=False, th=LIGHT, bg=(255, 255, 255)):
    V = A["plate"]
    n = (V - V.min()) / (V.max() - V.min())
    cm_ = matplotlib.colormaps["YlGnBu"]
    im = Image.new("RGB", (w * 2, h * 2), bg)
    d = ImageDraw.Draw(im)
    ml, mt = (46, 44) if letters else (10, 10)
    cw, ch = (w - ml - 10) / 12, (h - mt - 10) / 8
    r = min(cw, ch) * 0.43
    for i in range(8):
        for j in range(12):
            a = clamp(u * 2.2 - (i + j) / 18 * 1.2)
            cx, cy = ml + (j + 0.5) * cw, mt + (i + 0.5) * ch
            col = mix((226, 234, 240), tuple(int(255 * v) for v in cm_(0.08 + 0.86 * n[i, j])[:3]), a)
            d.ellipse([2 * (cx - r), 2 * (cy - r), 2 * (cx + r), 2 * (cy + r)], fill=col)
    im = im.resize((w, h), Image.Resampling.LANCZOS)
    if letters:
        for i in range(8):
            text(im, 22, mt + (i + 0.5) * ch - 15, "ABCDEFGH"[i], 24, th.sub, 600, align="c")
        for j in range(12):
            text(im, ml + (j + 0.5) * cw, 6, str(j + 1), 24, th.sub, 600, align="c")
    return im, (ml, mt, cw, ch, r)


# ------------------------------------------------------------------ chapters
def hero_tiles(t):
    """Six tiles at their drift positions. Everything is lit from the first frame."""
    im_w, im_h = 410, 286
    z = 1.05 + 0.006 * slow(t)
    tiles = []
    tiles.append((view(A["gel"], im_w, im_h, 0.55, 0.53, 1.10 + 0.005 * slow(t))[0], "Blots and gels"))
    tiles.append((view(A["fl_ov"], im_w, im_h, 0.42, 0.45, 2.1 + 0.01 * slow(t))[0], "Cells"))
    tiles.append((view(A["still3d"], im_w, im_h, 0.5, 0.5, 1.1 + 0.006 * slow(t))[0], "3D stacks"))
    tiles.append((view(A["hdab"], im_w, im_h, 0.50, 0.30, z)[0], "Slides (RUO)"))
    sp, _ = spots((0, 0, im_w, im_h), 1.95 + 0.008 * slow(t), 0.53, 0.42, 0.0, 2.0)
    tiles.append((sp, "Spatial omics"))
    pl, _ = plate_img(im_w, im_h)
    tiles.append((pl, "Plates"))
    return tiles


def tile_grid(im, th, t, settle_t):
    u = settle(settle_t, 0.0, 1.8)
    x0, y0, gx, gy = 990, 122, 14, 14
    for i, (src, name) in enumerate(hero_tiles(t)):
        c, r = i % 2, i // 2
        x = x0 + c * (410 + gx) - 12 * (1 - u)  # the grid slides in as one block, so gaps stay even
        y = y0 + r * (286 + gy)
        put(im, src, (x, y, x + 410, y + 286), 16, line=th.line)
        chip(im, int(round(x)) + 14, int(round(y)) + 286 - 60, name)


def ch1(t, dur):
    im, th = frame_base(0, t)
    tile_grid(im, th, t, t)
    ic = icon(168)
    im.paste(ic, (MX - 6, 112), ic)
    text(im, MX - 4, 312, "Pixelogy", 150, th.ink, 750)
    text(im, MX - 2, 474, "v0.4", 72, th.accent, 650)
    para(im, MX, 592, "Open-source image analysis for the wet lab. One app in place of six.", 44, th.sub, 800, 450, lead=1.3)
    for i, (v, l) in enumerate((("< 35 MiB", "macOS app"), ("35", "native formats, no Java"), ("MIT", "license"))):
        x = MX + (0, 290, 664)[i]
        if i:
            ImageDraw.Draw(im).line([x - 30, 842, x - 30, 938], fill=th.line, width=2)
        text(im, x, 832, v, 56, th.accent, 700)
        text(im, x, 904, l, 28, th.ink, 500)
    return im


def ch2(t, dur):
    im, th = frame_base(1, t)
    header(im, th, t, "Blots and gels. Display ≠ data.",
           "Change brightness as much as you like. Lanes and bands are measured on the raw pixels.")
    d_u = ramp(t, 0.5, 1.7)
    y0, y1 = 372, 872
    lanes = A["blot"]["lanes"]
    gw = 470
    crop = (30, 26, 276, 26 + 246 * (y1 - y0) / gw)
    s = gw / 246

    def gel(arr):
        return Image.fromarray(arr).resize((gw, y1 - y0), Image.Resampling.BICUBIC, box=crop)

    # Raw panel with lane tracks and detected bands
    bx = (MX, y0, MX + gw, y1)
    put(im, gel(np.repeat(A["gel_u8"][..., None], 3, 2)), bx, 14, settle(t, 0.2, 0.9), line=th.line)
    o = AA(im, bx)
    for i, ln in enumerate(lanes):
        u = ramp(t, 0.6 + 0.1 * i, 1.4 + 0.1 * i)
        cx = bx[0] + (ln["center_x_mean"] - crop[0]) * s
        col = th.accent if i == 0 else mix(th.accent, (255, 255, 255), 0.25)
        for sx in (-17, 17):
            o.line([(cx + sx * s, y0 + 8), (cx + sx * s, y0 + 8 + (y1 - y0 - 16) * u)], col, 3 if i == 0 else 2, 0.95)
        for p in ln["peaks"]:
            py = y0 + (p["center_y"] - crop[1]) * s
            if y0 + 8 < py < y0 + 8 + (y1 - y0 - 16) * u:
                o.line([(cx - 17 * s, py), (cx - 11 * s, py)], th.amber, 5)
                o.line([(cx + 11 * s, py), (cx + 17 * s, py)], th.amber, 5)
    o.done()
    # First lane profile, drawn top to bottom beside the gel so bands line up
    px0, px1 = MX + gw + 44, W - MX - gw - 44
    a = settle(t, 0.4, 1.0)
    rrect(im, (px0, y0, px1, y1), 14, th.card, a)
    ring(im, (px0, y0, px1, y1), 14, th.line, 2, a)
    c = lanes[0]["center_x_mean"]
    prof = 255 - A["gel_u8"][:, int(c) - 12:int(c) + 13].mean(1).astype(float)
    prof = prof - ndimage.minimum_filter1d(ndimage.gaussian_filter1d(prof, 2), 160)
    ys = np.arange(int(crop[1]), int(crop[3]))
    pv = np.clip(ndimage.gaussian_filter1d(prof, 1.0)[ys] / prof[ys].max(), 0, 1)
    pts = [(px0 + 26 + v * (px1 - px0 - 90), y0 + (yy - crop[1]) * s) for yy, v in zip(ys, pv) if y0 + 12 < y0 + (yy - crop[1]) * s < y1 - 12]
    vis = partial(pts, d_u)
    o = AA(im, (px0, y0, px1, y1))
    if len(vis) > 2:
        o.poly([(px0 + 26, vis[0][1])] + vis + [(px0 + 26, vis[-1][1])], mix(th.accent, th.card, 0.80))
        o.line(vis, th.accent, 4)
    o.done()
    b2 = lanes[0]["peaks"][1]
    la = settle(t, 1.3, 1.8)
    text(im, px1 - 26, y0 + 24, "First lane profile", 28, th.ink, 600, a, align="r")
    by = y0 + (b2["center_y"] - crop[1]) * s
    text(im, px1 - 26, by + 26, "Band 2", 26, th.sub, 500, la, align="r")
    # Display panel: gain sweep with clipped pixels in magenta
    dx0 = px1 + 44
    dbx = (dx0, y0, W - MX, y1)
    dw = dbx[2] - dbx[0]
    sweep = 0.5 - 0.5 * math.cos(2 * math.pi * clamp((t - 1.4) / 5.6))
    gain = 1 + 2.0 * sweep
    raw = A["gel_u8"].astype(np.float32) / 255
    disp = (raw - 0.5) * gain + 0.5 + 0.10 * sweep
    arr = np.repeat(np.clip(disp, 0, 1)[..., None], 3, 2)
    arr[disp <= 0] = (0.86, 0.10, 0.55)
    dh = y1 - y0
    put(im, rgb(arr).resize((dw, dh), Image.Resampling.BICUBIC, box=crop), dbx, 14, settle(t, 0.4, 1.1), line=th.line)
    chip(im, MX + 14, y1 - 60, "Raw pixels", settle(t, 0.6, 1.1))
    chip(im, dx0 + 14, y1 - 60, "Display only", settle(t, 0.7, 1.2))
    sx0, sx1, sy = dx0 + 222, dbx[2] - 34, y1 - 37
    sa = settle(t, 0.8, 1.3)
    rrect(im, (sx0 - 18, sy - 23, sx1 + 18, sy + 23), 10, (254, 254, 252), sa)
    rrect(im, (sx0, sy - 3, sx1, sy + 3), 3, th.line, sa)
    kx = sx0 + 10 + (sx1 - sx0 - 20) * sweep
    rrect(im, (kx - 11, sy - 11, kx + 11, sy + 11), 6, th.amber, sa)
    strip(im, th, t, ((f"{b2['area']:,.0f}", "lane 1, band 2 volume: fixed"),
                      ("0.00%", "change in raw values"),
                      (str(sum(l["peak_count"] for l in lanes)), "bands found in 5 lanes"),
                      ("12 / 12", "planted blot splices caught")))
    return im


def ch3(t, dur):
    im, th = frame_base(2, t)
    column(im, th, t, "2D and 3D nuclei, segmented on your machine",
           "First-party MIT models on CPU or GPU, scored only on held-out images.",
           (("0.911", "AP@0.5 on BBBC039 fluorescence, n\u00a0=\u00a039"),
            ("0.744", "AP@0.5 on BBBC038 H&E (RUO), n\u00a0=\u00a023"),
            ("1.000", "3D AP@0.75 on simulated BBBC024, n\u00a0=\u00a035"),
            ("0", "false positives in 3 blank wells")), w=690, size=72, y=150)
    x0, x1 = 836, W - MX
    b = (x0, 122, x1, 596)
    yaw = -0.66 + 0.045 * slow(t)
    put(im, ray_panel(yaw, 0.66, b[2] - b[0], b[3] - b[1], 0.86, "raw"), b, 16, settle(t, 0.1, 0.9))
    chip(im, x0 + 16, b[3] - 62, "hiPSC colony, BBBC034", settle(t, 0.5, 1.1))
    mid = (x0 + x1) // 2
    for i, (raw, ov, lab, c) in enumerate(((A["fl"], A["fl_ov"], "Fluorescence, BBBC039", (0.47, 0.50, 1.55)),
                                            (A["he"], A["he_ov"], "H&E, BBBC038 (RUO)", (0.58, 0.48, 1.25)))):
        bb = (x0 if i == 0 else mid + 9, 614, mid - 9 if i == 0 else x1, 1008)
        w, h = bb[2] - bb[0], bb[3] - bb[1]
        z = c[2] + 0.008 * slow(t)
        p0, p1 = view(raw, w, h, c[0], c[1], z)[0], view(ov, w, h, c[0], c[1], z)[0]
        x = w * (0.06 + 0.80 * ramp(t, 0.5 + 0.2 * i, 2.2 + 0.2 * i))
        put(im, wipe(p1, p0, x, th.amber), bb, 16, settle(t, 0.2, 1.0))
        chip(im, bb[0] + 16, bb[3] - 62, lab, settle(t, 0.6, 1.2))
    return im


def ch4(t, dur):
    im, th = frame_base(3, t)
    header(im, th, t, "Restore, deblur, flatten, calibrate",
           "Fix low light, blur, uneven shading and color shift before you measure anything.")
    s, g, hh = 417, 20, 452
    y0 = 340
    lab = (("+13.2 dB", "denoising, held-out", "BBBC039, n\u00a0=\u00a039"), ("1.5× faster", "3D deconvolution than", "scikit-image, 1 thread"),
           ("1.3%", "shading error left,", "simulated vignette"), ("< 0.05 px", "channel shift left,", "simulated beads"))
    for i in range(4):
        x = MX + i * (s + g)
        a = settle(t, 0.15 + 0.12 * i, 0.9 + 0.12 * i)
        bb = (x, y0, x + s, y0 + hh)
        u = ramp(t, 0.5 + 0.12 * i, 1.9 + 0.12 * i)
        zm = 1.12 + 0.006 * slow(t)
        if i < 3:
            k = ("dn", "dc", "ms")[i]
            zz = (zm, zm, 1.0)[i]
            p0, p1 = (view(A[k + n], s, hh, 0.5, 0.5, zz)[0] for n in "01")
            put(im, wipe(p1, p0, s * (0.04 + 0.49 * u), th.amber), bb, 14, a)
        else:
            rrect(im, bb, 14, (12, 27, 41), a)
            o = AA(im, bb)
            n = 7
            for iy in range(n):
                for ix in range(n):
                    gx, gy = (ix - 3) / 3, (iy - 3) / 3
                    px, py = x + s / 2 + gx * 168, y0 + hh / 2 + 22 + gy * 166
                    k = (1 - u) * 20
                    dx, dy = k * (0.35 + gx + 0.25 * gx * gx), k * (-0.2 + gy + 0.2 * gx * gy)
                    o.dot(px, py, 8, (60, 220, 140), a)
                    o.dot(px + dx, py + dy, 8, (235, 70, 190), a * (0.9 - 0.4 * u))
                    if u > 0.5:
                        o.dot(px, py, 6.5, (236, 246, 246), a * (u - 0.5) * 2)
                    if k > 2:
                        o.line([(px, py), (px + dx, py + dy)], (245, 250, 252), 2, 0.55 * a)
            o.done()
        b = settle(t, 0.8 + 0.14 * i, 1.5 + 0.14 * i)
        text(im, x, y0 + hh + 22, lab[i][0], 54, th.accent, 700, b)
        text(im, x, y0 + hh + 92, lab[i][1], 29, th.ink, 500, b)
        text(im, x, y0 + hh + 128, lab[i][2], 29, th.ink, 500, b)
        if i < 3:
            n0, n1 = (("After", "Added noise"), ("After", "Added blur"), ("After", "Shaded tiles"))[i]
            chip(im, x + 12, y0 + 12, n0, b, size=24)
            chip(im, x + s - 12, y0 + 12, n1, b, size=24, right=True)
        else:
            chip(im, x + 12, y0 + 12, "Two channels", b, size=24)
    return im


def ch5(t, dur):
    im, th = frame_base(4, t)
    column(im, th, t, "Slides, surfaces and live lineage",
           "Stream whole slides, mesh 3D stacks and follow dividing cells through time.",
           (("4.99 pp", "Ki-67 error, bladder and lung (RUO), n\u00a0=\u00a091"),
            (str(A["v_n"]), "nuclei found in one hiPSC stack"),
            ("4D", "lineage trees you can edit")), w=640, size=76)
    # H-DAB with margin bands
    bx = (800, 122, 1290, 1008)
    w, h = bx[2] - bx[0], bx[3] - bx[1]
    z = 1.0 + 0.10 * ramp(t, 0.0, 2.0) + 0.006 * slow(t)
    p, (ox, oy, s) = view(A["hdab"], w, h, 0.40, 0.5, z)
    sdf = np.asarray(Image.fromarray(A["sdf"]).resize((w, h), Image.Resampling.BILINEAR, box=(ox / 2, oy / 2, (ox + w / s) / 2, (oy + h / s) / 2)))
    arr = np.asarray(p, np.float32) / 255
    grow = 75 * ramp(t, 0.7, 2.0)
    for k, c in enumerate(((0.96, 0.62, 0.04), (0.05, 0.58, 0.53), (0.11, 0.31, 0.85))):
        m = (sdf > k * 25) & (sdf <= min((k + 1) * 25, grow))
        arr[m] = 0.66 * arr[m] + 0.34 * np.array(c, np.float32)
    for k in range(4):
        if grow >= k * 25 - 1 and t > 0.5:
            gy, gx = np.gradient(sdf)
            e = np.abs(sdf - k * 25) < (2.4 if k == 0 else 1.2) * np.hypot(gx, gy).clip(0.02, 1)
            arr[e] = (0.07, 0.17, 0.27) if k == 0 else (1, 1, 1)
    put(im, rgb(arr), bx, 16, settle(t, 0.1, 0.9))
    chip(im, bx[0] + 16, bx[3] - 62, "H-DAB margin bands (RUO)", settle(t, 0.7, 1.2))
    # Label surfaces
    b2 = (1308, 122, W - MX, 546)
    put(im, ray_panel(-0.5 + 0.085 * slow(t), 0.62, b2[2] - b2[0], b2[3] - b2[1], 1.05, "surf", (9, 24, 38)), b2, 16, settle(t, 0.2, 1.0))
    chip(im, b2[0] + 16, b2[3] - 62, "3D surfaces", settle(t, 0.8, 1.3))
    # Division: tree over the matching time-lapse frames
    b3 = (1308, 564, W - MX, 1008)
    a = settle(t, 0.3, 1.1)
    rrect(im, b3, 16, (9, 24, 38), a)
    idx = (4, 24, 33, 36, 42)
    n = len(idx)
    fw = (b3[2] - b3[0] - 32 - (n - 1) * 8) // n
    u = ramp(t, 0.8, 2.4)
    for k, f in enumerate(idx):
        xx = b3[0] + 16 + k * (fw + 8)
        fr = view(A["mito"][f], fw, 190, 0.48, 0.52, 1.12)[0]
        put(im, fr, (xx, b3[3] - 206, xx + fw, b3[3] - 16), 8, a * clamp(u * (n + 1) - k))
    ty = b3[1] + 128
    cx = [b3[0] + 16 + k * (fw + 8) + fw / 2 for k in range(n)]
    o = AA(im, b3)
    stem = [(cx[0], ty), (cx[2] - 8, ty)]
    o.line(partial(stem, clamp(u * 2)), (243, 248, 251), 5, a)
    for sg, c in ((-1, DARK.accent), (1, DARK.amber)):
        br = [(cx[2] - 8 + (cx[3] - cx[2]) * q, ty + sg * 48 * (3 * q * q - 2 * q**3)) for q in np.linspace(0, 1, 24)] + [(cx[4], ty + sg * 48)]
        o.line(partial(br, clamp(u * 2 - 1)), c, 5, a)
        if u > 0.96:
            o.dot(cx[4], ty + sg * 48, 9, c, a)
    o.dot(cx[0], ty, 9, (243, 248, 251), a)
    if u > 0.5:
        o.dot(cx[2] - 8, ty, 9, (243, 248, 251), a)
    o.done()
    text(im, b3[0] + 20, b3[1] + 18, "One division, 51 time points", 27, DARK.ink, 600, a)
    return im


def ch6(t, dur):
    im, th = frame_base(5, t)
    header(im, th, t, "Plates, and statistics that hold up",
           "Go from a 96-well map to single cells, then test on replicates instead of pooled cells.")
    y0, y1 = 340, 872
    a = settle(t, 0.1, 0.8)
    pw = 740
    rrect(im, (MX, y0, MX + pw, y1), 14, th.card, a)
    pl, (ml, mt, cw, ch, r) = plate_img(pw - 24, y1 - y0 - 24, ramp(t, 0.3, 1.8), True, th)
    im.paste(pl, (MX + 12, y0 + 12), scaled(Image.new("L", pl.size, 255), a))
    ring(im, (MX, y0, MX + pw, y1), 14, th.line, 2, a)
    wx = MX + pw + 96
    ws = 258
    o = AA(im, (MX, y0, wx + ws, y1))
    b = ramp(t, 1.0, 1.7)
    sel = ((1, 0), (1, 10))
    for k, (rw, cl) in enumerate(sel):
        cx, cy = MX + 12 + ml + (cl + 0.5) * cw, y0 + 12 + mt + (rw + 0.5) * ch
        o.circle(cx, cy, r + 5, th.amber, 5, b)
    # Leader from the second selected well only; the first is labelled, to avoid crossing the plate
    cx, cy = MX + 12 + ml + 10.5 * cw, y0 + 12 + mt + 1.5 * ch
    ly = y1 - ws / 2
    ex = MX + pw + 48
    o.line(partial([(cx, cy + r + 5), (cx, cy + ch / 2), (ex, cy + ch / 2), (ex, ly), (wx - 4, ly)], b), th.amber, 4)
    o.done()
    for k, (src, nm) in enumerate(zip(A["wells"], ("Well B1", "Well B11"))):
        yy = y0 if k == 0 else y1 - ws
        put(im, view(src, ws, ws, 0.60, 0.62, 1.9 + 0.01 * slow(t))[0], (wx, yy, wx + ws, yy + ws), 12, ramp(t, 1.1, 1.7))
        chip(im, wx + 10, yy + ws - 54, nm, ramp(t, 1.2, 1.8), size=24)
    # SuperPlot
    sx0, sx1 = wx + ws + 36, W - MX
    sa = settle(t, 0.5, 1.2)
    rrect(im, (sx0, y0, sx1, y1), 14, th.card, sa)
    ring(im, (sx0, y0, sx1, y1), 14, th.line, 2, sa)
    text(im, sx0 + 24, y0 + 18, "SuperPlot, simulated data", 28, th.ink, 600, sa)
    vals = np.array([v["value"] for v in A["sp"]["obs"]]).reshape(2, 3, 60)
    lo, hi = 0.25, 2.1
    py = lambda v: y1 - 78 - (v - lo) / (hi - lo) * (y1 - y0 - 166)  # noqa: E731
    rng = np.random.default_rng(5)
    cols = ((29, 78, 216), (13, 148, 136), (217, 119, 6))
    o = AA(im, (sx0, y0, sx1, y1))
    o.line([(sx0 + 30, y1 - 64), (sx1 - 30, y1 - 64)], th.line, 2, sa)
    u = ramp(t, 0.9, 2.0)
    for c in range(2):
        mx = sx0 + (sx1 - sx0) * (0.29 + 0.42 * c)
        for rep in range(3):
            v = vals[c, rep]
            dens = np.exp(-0.5 * ((v[:, None] - vals[c].ravel()[None]) / 0.10) ** 2).mean(1)
            jit = rng.uniform(-1, 1, 60) * dens / dens.max() * 84
            for q in range(60):
                if q / 60 < u:
                    o.dot(mx + jit[q], py(v[q]), 4, mix(cols[rep], (255, 255, 255), 0.55), 0.9)
    w2 = ramp(t, 1.5, 2.2)
    for c in range(2):
        mx = sx0 + (sx1 - sx0) * (0.29 + 0.42 * c)
        o.line([(mx - 62, py(vals[c].mean())), (mx + 62, py(vals[c].mean()))], th.ink, 5, w2)
        for rep in range(3):
            o.dot(mx + (rep - 1) * 34, py(vals[c, rep].mean()), 13 * w2, cols[rep], 1, (255, 255, 255), 3)
    o.done()
    for c, nm in enumerate(("Vehicle", "Drug")):
        text(im, sx0 + (sx1 - sx0) * (0.29 + 0.42 * c), y1 - 52, nm, 27, th.ink, 600, sa, align="c")
    strip(im, th, t, (("0.67", "Z′, 16 controls, BBBC013"),
                      ("0.913", "scratch-wound IoU, n\u00a0=\u00a092"),
                      ("n\u00a0=\u00a03", f"replicates per group: p = {A['sp']['p']:.3f}"),
                      ("n\u00a0=\u00a0360", "pooled cells: p < 1e-50, too good")))
    return im


def ch7(t, dur):
    im, th = frame_base(6, t)
    header(im, th, t, "Teach it your cells in seconds",
           "It ranks the cells it is least sure about. Label a few, and it relabels the rest of the field.")
    y0, y1 = 340, 872
    # Triage queue
    x0, x1 = MX, MX + 430
    a = settle(t, 0.1, 0.8)
    rrect(im, (x0, y0, x1, y1), 14, th.card, a)
    text(im, x0 + 24, y0 + 18, "Least certain first", 28, th.ink, 600, a)
    picks = [i for i in A["triage"] if min(i["bbox"][2] - i["bbox"][0], i["bbox"][3] - i["bbox"][1]) >= 9][:5]
    for k, it in enumerate(picks):
        b = settle(t, 0.4 + 0.1 * k, 1.1 + 0.1 * k)
        yy = y0 + 70 + k * 91
        bb = it["bbox"]
        cx, cy = (bb[0] + bb[2]) / 2 / 696, (bb[1] + bb[3]) / 2 / 520
        put(im, view(A["fl_ov"], 78, 78, cx, cy, 8.6)[0], (x0 + 24, yy, x0 + 102, yy + 78), 9, b)
        text(im, x0 + 122, yy + 6, {"Inspect": "Inspect"}.get(it["suggested_action"], it["suggested_action"]) + "?", 28, th.ink, 600, b)
        text(im, x1 - 24, yy + 6, f"{it['uncertainty_score']:.2f}", 28, th.amber, 600, b, align="r")
        rrect(im, (x0 + 122, yy + 52, x1 - 24, yy + 62), 5, th.line, b)
        rrect(im, (x0 + 122, yy + 52, x0 + 122 + (x1 - 24 - x0 - 122) * it["uncertainty_score"] * ramp(t, 0.6, 1.8), yy + 62), 5, th.amber, b)
    # Field
    fx0, fx1 = x1 + 20, x1 + 20 + 760
    w, h = fx1 - fx0, y1 - y0
    z = 1.0 + 0.004 * slow(t)
    c = (0.5, 0.45)
    raw, (ox, oy, s) = view(A["fs_raw"], w, h, *c, z)
    lab = view(A["fs_lab"], w, h, *c, z)[0]
    out = view(A["fs_out"], w, h, *c, z)[0]
    base = Image.blend(raw, lab, ramp(t, 0.8, 1.5))
    u = ramp(t, 2.3, 3.7)
    put(im, wipe(out, base, w * 1.01 * u, th.good) if u > 0 else base, (fx0, y0, fx1, y1), 14, settle(t, 0.2, 0.9))
    bx0, _, _, by1 = A["fs_box"]
    chip(im, int(fx0 + (bx0 - ox) * s), int(y0 + (by1 - oy) * s) + 12, "7 cells labeled", ramp(t, 0.9, 1.5), (40, 24, 0), th.amber)
    chip(im, fx1 - 16, y1 - 62, "Predicted", ramp(t, 3.4, 3.9), (4, 38, 28), th.good, right=True)
    # SAM 2.1
    sx0, sx1 = fx1 + 20, W - MX
    w = sx1 - sx0
    zz = 1.02 + 0.004 * slow(t)
    p0, (ox, oy, s) = view(A["sam0"], w, h, 0.56, 0.52, zz)
    p1 = view(A["sam1"], w, h, 0.56, 0.52, zz)[0]
    put(im, Image.blend(p0, p1, ramp(t, 1.9, 2.5)), (sx0, y0, sx1, y1), 14, settle(t, 0.3, 1.0))
    b = [v * 5 for v in A["sam_box"]]
    q = ramp(t, 1.0, 1.8)
    X0, Y0 = sx0 + (b[0] - 10 - ox) * s, y0 + (b[1] - 10 - oy) * s
    X1, Y1 = sx0 + (b[2] + 10 - ox) * s, y0 + (b[3] + 10 - oy) * s
    if q > 0:
        o = AA(im, (sx0, y0, sx1, y1))
        o.rect((X0, Y0, X0 + (X1 - X0) * q, Y0 + (Y1 - Y0) * q), (217, 119, 6), 5)
        o.done()
    chip(im, sx0 + 14, y1 - 62, "SAM 2.1, one box", settle(t, 0.8, 1.4))
    strip(im, th, t, (("7 cells", "labeled to train on"), ("2.3 s", "to fit and predict, on CPU"),
                      ("0.84", "F1 on 224 unseen nuclei"), ("0.91", "SAM 2.1 mean IoU, 20 boxes")))
    return im


def ch8(t, dur):
    im, th = frame_base(7, t)
    box = (800, 0, W, H)
    m = ramp(t, 4.0, 5.2)
    patch, (ox, oy, s) = spots(box, 1.30 + 0.005 * slow(t), 0.475, 0.47, m, 1.2 * ramp(t, 0.5, 2.4))
    im.paste(patch, box[:2])
    progress(im, th, 7, ramp(t, 0.1, 0.8))
    hu, hf = ramp(t, 0.0, 1.7), 1 - ramp(t, 1.7, 2.7)
    if hf > 0:
        o = AA(im, box)
        pts = [(box[0] + (x - ox) * s, (y - oy) * s) for x, y in A["hil"]]
        o.line(partial(pts, hu), th.accent, 2.5, 0.85 * hf)
        o.done()
    column(im, th, t, "Spatial omics, built for 50M transcripts",
           "Open Visium, Xenium, AnnData and SpatialData files, streamed to the GPU.",
           (("2,702", "spots shown, 10x mouse brain"),
            ("1M", "transcripts in the indexing test"),
            ("TMA", "cores found and numbered for you")), w=690, size=72)
    a = settle(t, 1.2, 1.8)
    gx, gy = 1428, 932
    rrect(im, (gx, gy, W - MX, gy + 76), 14, th.card, a)
    for name, where, v in (("Hpca", "hippocampus", 1 - clamp(2 * m)), ("Mbp", "white matter", clamp(2 * m - 1))):
        w_ = text(im, gx + 26, gy + 17, name, 34, th.amber, 700, a * v)
        text(im, gx + 26 + w_ + 18, gy + 21, where, 30, th.ink, 500, a * v)
    return im


def ch9(t, dur):
    im, th = frame_base(8, t)
    header(im, th, t, "Check it before the reviewers do",
           "Screen for duplicates, blind the study, pick fair images and sign figures, all locally.")
    y0, y1 = 340, 872
    x0, x1 = MX, MX + 940
    a = settle(t, 0.1, 0.8)
    rrect(im, (x0, y0, x1, y1), 14, th.card, a)
    sc = A["scan"]
    fa, fb = A["fig_a"], A["fig_b"]
    ph = 372
    k1, k2 = ph / fa.height, ph / fb.height
    w1, w2 = int(fa.width * k1), int(fb.width * k2)
    gap = 940 - 72 - w1 - w2
    ax, bx = x0 + 36, x0 + 36 + w1 + gap
    py = y0 + 36
    put(im, fa.resize((w1, ph), Image.Resampling.LANCZOS), (ax, py, ax + w1, py + ph), 10, a)
    put(im, fb.resize((w2, ph), Image.Resampling.LANCZOS), (bx, py, bx + w2, py + ph), 10, a)
    u = ramp(t, 0.9, 1.7)
    sb, tb = sc["source_bbox"], sc["target_bbox"]
    ra = (ax + sb["x"] * k1, py + sb["y"] * k1, ax + (sb["x"] + sb["width"]) * k1, py + (sb["y"] + sb["height"]) * k1)
    rb = (bx + tb["x"] * k2 + 3, py + tb["y"] * k2 + 3, bx + (tb["x"] + tb["width"]) * k2 - 3, py + (tb["y"] + tb["height"]) * k2 - 3)
    if u > 0:
        o = AA(im, (x0, y0, x1, y1))
        for r in (ra, rb):
            o.line(partial([(r[0], r[1]), (r[2], r[1]), (r[2], r[3]), (r[0], r[3]), (r[0], r[1])], u), th.amber, 6)
        o.line(partial([(ra[2], (ra[1] + ra[3]) / 2), (rb[0], (ra[1] + ra[3]) / 2)], ramp(t, 1.5, 2.0)), th.amber, 6)
        o.done()
    text(im, ax, py + ph + 22, "Figure 2c", 28, th.ink, 600, a)
    text(im, bx, py + ph + 22, "Figure 5a", 28, th.ink, 600, a)
    text(im, ax, py + ph + 62, "Planted copy found, rotated 90°. Match score 1.00.", 28, th.amber, 600, settle(t, 1.6, 2.1))
    # Three stacked cards
    cx0, cx1 = x1 + 20, W - MX
    chh = (y1 - y0 - 40) // 3
    for k in range(3):
        b = settle(t, 0.4 + 0.25 * k, 1.1 + 0.25 * k)
        yy = y0 + k * (chh + 20)
        rrect(im, (cx0, yy, cx1, yy + chh), 14, th.card, b)
        text(im, cx0 + 28, yy + 20, ("Blinded samples", "Fair image choice, example data", "Signed figures")[k], 30, th.ink, 650, b)
        if k == 0:
            for q, row in enumerate(A["blind"][:2]):
                n_, h_ = row.split(" ")
                text(im, cx0 + 28, yy + 68 + q * 38, n_.replace("_", " "), 27, th.sub, 500, b)
                text(im, cx0 + 210, yy + 68 + q * 38, "sealed " + h_, 27, th.good, 500, b, mono=True)
        elif k == 1:
            v = np.array([48.2, 50.1, 52.8, 94.6, 41.7, 49.4])
            o = AA(im, (cx0, yy, cx1, yy + chh))
            lx0, lx1, ly = cx0 + 40, cx1 - 40, yy + 86
            f = lambda q: lx0 + (q - 36) / 64 * (lx1 - lx0)  # noqa: E731
            o.line([(lx0, ly), (lx1, ly)], th.line, 3, b)
            for q in v:
                best, bad = q == 50.1, q == 94.6
                o.dot(f(q), ly, 12 if best else 9, th.good if best else th.amber if bad else th.sub, b)
            o.done()
            text(im, f(50.1), ly + 18, "median field", 26, th.good, 600, b, align="c")
            text(im, f(94.6) + 24, ly + 18, "outlier", 26, th.amber, 600, b, align="r")
        else:
            text(im, cx0 + 28, yy + 68, "Ed25519 signature and", 27, th.sub, 500, b)
            text(im, cx0 + 28, yy + 106, "SHA-256 of the raw pixels", 27, th.sub, 500, b)
            q = ramp(t, 1.5, 2.1)
            if q > 0:
                o = AA(im, (cx0, yy, cx1, yy + chh))
                mx, my = cx1 - 84, yy + chh / 2
                o.circle(mx, my, 40, th.good, 5, q)
                o.line(partial([(mx - 17, my + 1), (mx - 4, my + 14), (mx + 19, my - 13)], q), th.good, 7)
                o.done()
    strip(im, th, t, (("0 / 238", "clean figures falsely flagged"), ("204 / 215", "manipulated figures caught"),
                      ("1 HTML file", "sandbox reviewers can open")))
    return im


def ch10(t, dur):
    im, th = frame_base(9, t)
    column(im, th, t, "Five apps, linked live to Pixelogy",
           "Signed messages pass directly between your lab apps. No cloud relay.",
           (("HMAC", "SHA-256 signature on every message"),
            ("127.0.0.1", "loopback addresses only"),
            ("Off", "for every link in air-gapped mode")), w=660, size=76)
    cx, cy = 934, 564
    nodes = (("FlowCyto", "Gate cells, then see them in the image", ":47831"), ("pStash", "Check a digest plan against the real gel", ":47821"),
             ("FigSmith", "Figure panels that stay linked to the data", ":47861"), ("SigCurve", "SuperPlots and dose-response fits", ":47841"),
             ("iPad app", "Proofread masks with Apple Pencil", ":47881"))
    x0, x1, y0, chh, gap = 1104, W - MX, 126, 164, 14
    o = AA(im, (800, 100, W, H))
    for k in range(5):
        y = y0 + k * (chh + gap) + chh / 2
        bus = 1064
        pts = [(cx + 96, cy), (x0, cy)] if k == 2 else [(cx + 96, cy), (bus, cy), (bus, y), (x0, y)]
        u = ramp(t, 0.5 + 0.1 * abs(k - 2), 1.3 + 0.1 * abs(k - 2))
        o.line(partial(pts, u), th.accent, 4, 0.8)
    for k in range(5):
        y = y0 + k * (chh + gap) + chh / 2
        pts = [(cx + 96, cy), (x0, cy)] if k == 2 else [(cx + 96, cy), (1064, cy), (1064, y), (x0, y)]
        w_ = (t * 0.36 + 0.2 * k) % 1
        if t > 1.6:
            o.dot(*partial(pts, max(w_, 0.001))[-1], 8, th.amber, clamp((t - 1.6) * 3))
    o.done()
    u = settle(t, 0.1, 0.9)
    ic = icon(196)
    im.paste(ic, (cx - 98, cy - 98), scaled(ic.getchannel("A"), u))
    for k, (nm, role, port) in enumerate(nodes):
        b = settle(t, 0.5 + 0.12 * k, 1.3 + 0.12 * k)
        y = y0 + k * (chh + gap)
        rrect(im, (x0, y, x1, y + chh), 16, th.card, b)
        ring(im, (x0, y, x1, y + chh), 16, th.line, 2, b)
        put(im, A["glyph"][k], (x0 + 16, y + 16, x0 + 16 + 132, y + chh - 16), 10, b)
        text(im, x0 + 172, y + 32, nm, 42, th.ink, 700, b)
        text(im, x1 - 26, y + 42, port, 28, th.accent, 500, b, mono=True, align="r")
        text(im, x0 + 172, y + 94, role, 27, th.sub, 500, b)
    return im


def app_glyphs():
    """One 132 px picture per linked app, each drawn from data already in the film."""
    s_, bg = 132, (6, 17, 28)
    out = []
    z = np.load(ASSETS / "fluo.npz")
    ids = np.arange(1, int(z["lab"].max()) + 1)
    area = ndimage.sum(z["lab"] > 0, z["lab"], ids)
    inten = ndimage.mean(z["raw"].astype(float), z["lab"], ids)
    nx, ny = ((v - np.percentile(v, 2)) / (np.percentile(v, 97) - np.percentile(v, 2)) for v in (area, inten))
    im = Image.new("RGB", (s_, s_), bg)
    o = AA(im, (0, 0, s_, s_))
    for a, b in zip(nx, ny):
        gate = 0.42 < a < 0.95 and 0.15 < b < 0.8
        if -0.05 < a < 1.05 and -0.05 < b < 1.05:
            o.dot(14 + 104 * a, 118 - 104 * b, 2.6, DARK.amber if gate else DARK.sub)
    o.line([(14 + 104 * a, 118 - 104 * b) for a, b in ((0.42, 0.15), (0.95, 0.15), (0.95, 0.8), (0.42, 0.8), (0.42, 0.15))], DARK.amber, 2.5)
    o.done()
    out.append(im)
    out.append(view(A["gel"], s_, s_, 0.5, 0.55, 1.15)[0])
    im = Image.new("RGB", (s_, s_), (250, 252, 253))
    for src, bx in ((A["fl_ov"], (10, 10, 62, 62)), (A["hdab"], (70, 10, 122, 62)), (A["wells"][0], (10, 70, 62, 122)), (A["wells"][1], (70, 70, 122, 122))):
        im.paste(view(src, 52, 52, 0.5, 0.5, 2.0)[0], bx[:2])
    out.append(im)
    im = Image.new("RGB", (s_, s_), bg)
    V = A["plate"][:4, 1:11]
    vx, vy = np.arange(10) / 9, (V - V.min()) / (V.max() - V.min())
    o = AA(im, (0, 0, s_, s_))
    xs = np.linspace(0, 1, 50)
    mean = ndimage.gaussian_filter1d(np.interp(xs, vx, vy.mean(0)), 2.5, mode="nearest")
    o.line([(14 + 104 * a, 116 - 98 * b) for a, b in zip(xs, mean)], DARK.accent, 4)
    for r in vy:
        for a, b in zip(vx, r):
            o.dot(14 + 104 * a, 116 - 98 * b, 3.2, DARK.ink)
    o.done()
    out.append(im)
    im = view(A["fl_ov"], s_, s_, 0.30, 0.42, 6.5)[0]
    out.append(im)
    return out


CODE_SLURM = ("#!/usr/bin/env bash", "#SBATCH --job-name=pixelogy_quantdag", "#SBATCH --cpus-per-task=8", "#SBATCH --mem=32G",
              "#SBATCH --array=0-7", "", "pixelogy-hpc --json --airgapped \\", "  batch --recipe pipeline_recipe.json")
CODE_PY = ("import pixelogy", "", 'img = pixelogy.io.read("stack.nd2")', "cells = pixelogy.segment(img)", "cells.to_dataframe()")


def ch11(t, dur):
    im, th = frame_base(10, t)
    header(im, th, t, "One engine, everywhere you work",
           "Desktop, browser, Python, AI agents and the cluster all call the same Rust core.")
    y0, y1 = 340, 872
    w1 = 800
    gap = 20
    code_bg = (6, 17, 28)

    def card(x0_, yy0, x1_, yy1, title, k):
        a = settle(t, 0.15 + 0.15 * k, 0.9 + 0.15 * k)
        rrect(im, (x0_, yy0, x1_, yy1), 14, th.card, a)
        text(im, x0_ + 28, yy0 + 20, title, 30, th.ink, 650, a)
        return a

    def code(x0_, yy0, x1_, yy1, lines, k, lh):
        a = settle(t, 0.3 + 0.15 * k, 1.0 + 0.15 * k)
        rrect(im, (x0_ + 16, yy0 + 72, x1_ - 16, yy1 - 16), 9, code_bg, a)
        for i, ln in enumerate(lines):
            b = settle(t, 0.5 + 0.15 * k + 0.07 * i, 0.9 + 0.15 * k + 0.07 * i)
            col = th.sub if ln.startswith("#!") else th.accent if ln.startswith(("#SBATCH", "import")) else th.ink
            text(im, x0_ + 40, yy0 + 92 + i * lh, ln, 26, col, 500, b, mono=True)

    card(MX, y0, MX + w1, y1, "Export a pipeline to Slurm, Nextflow or Snakemake", 0)
    code(MX, y0, MX + w1, y1, CODE_SLURM, 0, 46)
    x = MX + w1 + gap
    mid = y0 + 314
    card(x, y0, W - MX, mid, "Call it from Python, with a napari plugin", 1)
    code(x, y0, W - MX, mid, CODE_PY, 1, 39)
    a = card(x, mid + gap, W - MX, y1, "Three privacy levels for AI agents", 2)
    iw = (W - MX - x - 56 - 32) / 3
    for i, (nm, ds) in enumerate((("open", "pixels allowed"), ("metrics_only", "no pixels sent"), ("airgapped", "loopback only"))):
        b = settle(t, 0.9 + 0.12 * i, 1.5 + 0.12 * i)
        bx = x + 28 + i * (iw + 16)
        rrect(im, (bx, mid + gap + 76, bx + iw, y1 - 22), 10, code_bg, b)
        text(im, bx + 18, mid + gap + 92, nm, 26, (th.sub, th.accent, th.good)[i], 500, b, mono=True)
        text(im, bx + 18, mid + gap + 130, ds, 25, th.ink, 500, b)
    strip(im, th, t, (("88", "MCP tools for AI agents"), ("64 / 64", "native vs browser tests pass"), ("11×", "faster on 16 threads"),
                      ("3", "container images")))
    return im


def ch12(t, dur):
    im, th = frame_base(11, t)
    u = settle(t, 0.0, 0.8)
    ic = icon(150)
    im.paste(ic, (MX - 5, 112), scaled(ic.getchannel("A"), u))
    text(im, MX + 170, 146, "Pixelogy v0.4", 60, th.ink, 700, u)
    v = settle(t, 0.3, 1.1)
    para(im, MX - 4, 322 + 14 * (1 - v), "Replace six legacy tools.\nDo what none of them can.", 124, th.ink, 1750, 750, v, lead=1.1)
    w = settle(t, 0.6, 1.4)
    text(im, MX, 632, "Free, local and MIT-licensed. Desktop, browser, cluster and Python.", 42, th.sub, 450, w)
    text(im, MX, 704, "github.com/jameshyojaelee/Pixelogy", 42, th.accent, 650, w)
    ImageDraw.Draw(im).line([MX, 850, W - MX, 850], fill=mix(th.bot, th.line, w), width=2)
    strip(im, th, t, (("190 / 190", "checks run, all passed"), ("88", "MCP tools"), ("35", "native formats, no Java"),
                      ("< 35 MiB", "macOS app")), y=892)
    return im


CHAPTERS = (ch1, ch2, ch3, ch4, ch5, ch6, ch7, ch8, ch9, ch10, ch11, ch12)


def iris(a, b, u):
    """Theme change: the next scene opens as a rounded square from the focal-pixel position."""
    u = ramp(u, 0, 1)
    cx, cy = W - MX - 9 - 5 * 27, 93
    r = 9 + u * 1960
    m = Image.new("L", (W // 2, H // 2), 0)
    ImageDraw.Draw(m).rounded_rectangle([(cx - r) / 2, (cy - r) / 2, (cx + r) / 2, (cy + r) / 2], r * 0.3 / 2, fill=255)
    out = a.copy()
    out.paste(b, (0, 0), m.resize((W, H), Image.Resampling.BILINEAR))
    return out


def render(t):
    """Frame at time t seconds. The film loops, so the last dissolve returns to the opening frame."""
    k = min(int(np.searchsorted(EDGES, t, "right")) - 1, 11)
    lead = XFADE if k else 0.0
    a = CHAPTERS[k](t - EDGES[k] + lead, EDGES[k + 1] - EDGES[k])
    u = (t - (EDGES[k + 1] - XFADE)) / XFADE
    if u <= 0:
        return a
    if k == 11:
        return Image.blend(a, CHAPTERS[0](0.0, 8), ramp(u, 0, 1))
    b = CHAPTERS[k + 1](u * XFADE, EDGES[k + 2] - EDGES[k + 1])
    return iris(a, b, u) if k in (5, 10) else Image.blend(a, b, ramp(u, 0, 1))


# ------------------------------------------------------------------ output
def _init(assets):
    global ASSETS
    ASSETS = Path(assets)
    load_assets()


def _frame_bytes(i):
    return render(i / FPS).tobytes()


def _frame_small(job):
    global STILL
    STILL = True
    t, w, h = job
    return render(t).resize((w, h), Image.Resampling.LANCZOS).tobytes()


def _save(job):
    t, path = job
    render(t).save(path)
    return path


def sheet(paths, cols, out, cell=480):
    ch = cell * 9 // 16
    rows = math.ceil(len(paths) / cols)
    s = Image.new("RGB", (cols * (cell + 12) + 12, rows * (ch + 12) + 12), (120, 128, 136))
    for i, p in enumerate(paths):
        s.paste(Image.open(p).resize((cell, ch), Image.Resampling.LANCZOS), (12 + i % cols * (cell + 12), 12 + i // cols * (ch + 12)))
    s.save(out)


def webp_times():
    """Sample times for the README loop: about 9 fps while things move, long holds while they do not."""
    motion = {1: 2.85, 2: 2.6, 3: 2.2, 4: 2.5, 5: 2.3, 6: 3.9, 7: 2.5, 8: 2.2, 9: 1.8, 10: 1.7, 11: 1.9}
    ts = [0.0, 0.25, 0.5, 0.8, 1.2, 1.8]
    for k in range(12):
        s, e = EDGES[k], EDGES[k + 1]
        if k:
            ts += list(np.arange(s + 0.0, s - XFADE + motion[k], 0.12))
            ts.append(s - XFADE + motion[k])
        if k == 1:  # brightness sweep
            ts += [*np.arange(s + 2.2, s + 6.2, 0.40), s + 6.4]
        if k == 7:  # gene morph
            ts += list(np.arange(s + 3.35, s + 4.7, 0.15))
        ts += list(np.linspace(e - XFADE, e, 6)[:-1])
    ts = sorted({round(float(v), 3) for v in ts})
    keep = [ts[0]]
    for v in ts[1:]:
        if v - keep[-1] >= 0.07:
            keep.append(v)
    return keep


def _webp_part(job):
    """ANMF chunks for one run of frames. The first frame is always a complete, clean image."""
    frames, ms, w, h, quality = job
    ims = [Image.frombytes("RGB", (w, h), b) for b in frames]
    buf = io.BytesIO()
    ims[0].save(buf, "WEBP", save_all=True, append_images=ims[1:], duration=ms, loop=0, quality=quality, method=6, kmin=9, kmax=400)
    data, pos, out = buf.getvalue(), 12, []
    while pos < len(data):
        tag, n = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        if tag == b"ANMF":
            out.append(data[pos:pos + 8 + n + n % 2])
        pos += 8 + n + n % 2
    return b"".join(out)


def _parts_have_alpha(joined: bytes) -> bool:
    """Return True if any ANMF chunk carries an ALPH or VP8L subchunk (requires VP8X alpha flag per RFC 9649)."""
    pos = 0
    end = len(joined)
    while pos + 8 <= end:
        tag = joined[pos:pos + 4]
        n = struct.unpack_from("<I", joined, pos + 4)[0]
        if tag == b"ANMF":
            payload_end = min(end, pos + 8 + n)
            sp = pos + 24  # 8-byte ANMF header + 16-byte ANMF frame metadata
            while sp + 8 <= payload_end:
                st = joined[sp:sp + 4]
                sn = struct.unpack_from("<I", joined, sp + 4)[0]
                if st in (b"ALPH", b"VP8L"):
                    return True
                sp += 8 + sn + (sn & 1)
        pos += 8 + n + (n & 1)
    return False


def join_webp(parts, w, h):
    """One looping animation from the parts. Every hold starts a part, so held frames carry no residue from earlier ones."""
    joined = b"".join(parts)
    flags = 0x02 | (0x10 if _parts_have_alpha(joined) else 0x00)
    head = b"VP8X" + struct.pack("<I", 10) + bytes([flags, 0, 0, 0]) + (w - 1).to_bytes(3, "little") + (h - 1).to_bytes(3, "little")
    body = b"WEBP" + head + b"ANIM" + struct.pack("<IIH", 6, 0xFFFFFFFF, 0) + joined
    return b"RIFF" + struct.pack("<I", len(body)) + body


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--assets-dir", type=Path, required=True)
    ap.add_argument("--proof", type=Path, help="Write two keyframes per chapter and a contact sheet here, then stop")
    ap.add_argument("--only", type=str, default="", help="With --proof: comma-separated chapter numbers")
    ap.add_argument("--mp4-out", type=Path)
    ap.add_argument("--webp-out", type=Path)
    ap.add_argument("--poster-out", type=Path)
    ap.add_argument("--sheet-out", type=Path, help="4x5 contact sheet of 20 evenly spread frames")
    ap.add_argument("--webp-size", type=str, default="960x540")
    ap.add_argument("--webp-quality", type=int, default=68)
    ap.add_argument("--crf", type=int, default=17)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    args = ap.parse_args()
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    t0 = time.time()
    _init(args.assets_dir)  # forked workers share the loaded assets
    print(f"assets ready in {time.time() - t0:.1f}s", flush=True)
    ctx = mp.get_context("fork")
    with ctx.Pool(args.workers) as pool:
        if args.proof:
            args.proof.mkdir(parents=True, exist_ok=True)
            pick = [int(v) - 1 for v in args.only.split(",")] if args.only else range(12)
            jobs = []
            for k in pick:
                s, e = EDGES[k], EDGES[k + 1]
                jobs += [(s + (0.0 if k == 0 else 0.35), str(args.proof / f"ch{k + 1:02d}_a.png")),
                         (s + 0.62 * (e - s), str(args.proof / f"ch{k + 1:02d}_b.png"))]
            sheet(list(pool.imap(_save, jobs)), 4 if len(jobs) > 4 else 2, args.proof / "sheet.png")
            print(f"proof done in {time.time() - t0:.1f}s")
            return
        if args.poster_out:
            render(0.0).save(args.poster_out, optimize=True)
        if args.sheet_out:
            tmp = args.sheet_out.parent / "sheet_frames"
            tmp.mkdir(exist_ok=True)
            fr = list(pool.imap(_save, [(DURATION_S * i / 20 + 3.0 * (i > 0), str(tmp / f"{i:02d}.png")) for i in range(20)]))
            sheet(fr, 5, args.sheet_out, 640)
            shutil.rmtree(tmp)
        if args.webp_out:
            w, h = (int(v) for v in args.webp_size.split("x"))
            ts = webp_times()
            ms = [int(round(1000 * (b - a))) for a, b in zip(ts, ts[1:] + [float(DURATION_S)])]
            fr = list(pool.imap(_frame_small, [(t, w, h) for t in ts], 2))
            cuts = [0] + [i for i, d in enumerate(ms) if d >= 1000 and i] + [len(ms)]
            jobs = [(fr[a:b], ms[a:b], w, h, args.webp_quality) for a, b in zip(cuts, cuts[1:])]
            args.webp_out.write_bytes(join_webp(list(pool.imap(_webp_part, jobs, 1)), w, h))
            print(f"webp {len(ts)} frames, {sum(ms) / 1000:.2f}s, {args.webp_out.stat().st_size / 2**20:.2f} MB, {time.time() - t0:.0f}s", flush=True)
        if args.mp4_out:
            args.mp4_out.parent.mkdir(parents=True, exist_ok=True)
            cmd = [args.ffmpeg, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                   "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709",
                   "-c:v", "libx264", "-profile:v", "high", "-preset", "slow", "-crf", str(args.crf), "-threads", "10",
                   "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                   "-movflags", "+faststart", "-metadata", "title=Pixelogy v0.4", str(args.mp4_out)]
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            for i, b in enumerate(pool.imap(_frame_bytes, range(TOTAL_FRAMES), 4)):
                p.stdin.write(b)
                if i % 600 == 0:
                    print(f"frame {i}/{TOTAL_FRAMES} {time.time() - t0:.0f}s", flush=True)
            p.stdin.close()
            if p.wait():
                raise SystemExit("ffmpeg failed")
            print(f"mp4 {args.mp4_out.stat().st_size / 2**20:.1f} MB, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
