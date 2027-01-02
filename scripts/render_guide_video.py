#!/usr/bin/env python3
"""Render the guide walkthrough video from images already in this repository.

Every picture is a crop of a bundled asset and every number in a caption is read from
docs/benchmarks/audited_benchmark_data.json. Captions sit in their own band below the picture, so
text never covers image data.

    python3 scripts/render_guide_video.py
    python3 scripts/render_guide_video.py --contact contact.png

Needs Pillow, numpy, matplotlib (font lookup only) and an ffmpeg with libx264 on PATH.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
BENCH = ROOT / "docs" / "benchmarks"

W, H, FPS = 1280, 720, 30
STAGE_H = 592
FADE = 0.42
MAX_BYTES = 6 * 1024 * 1024

WELL = (9, 9, 11)
TEXT = (243, 244, 246)
MUTED = (153, 155, 161)
LINE = (38, 39, 43)
FOCUS = (56, 189, 248)
AMBER = (245, 158, 11)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    props = font_manager.FontProperties(
        family=["Inter", "Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
        weight="bold" if bold else "normal",
    )
    return ImageFont.truetype(font_manager.findfont(props), size)


def ease(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


@lru_cache(maxsize=None)
def still(path: str, scale: float = 1.0) -> Image.Image:
    im = Image.open(ROOT / path).convert("RGB")
    if scale != 1.0:
        im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
    return im


@lru_cache(maxsize=None)
def clip(path: str, start: int, stop: int) -> list[Image.Image]:
    im = Image.open(ROOT / path)
    frames = []
    for i in range(start, min(stop, im.n_frames)):
        im.seek(i)
        frames.append(im.convert("RGB"))
    return frames


def view(im: Image.Image, box, size) -> Image.Image:
    """Crop with sub-pixel accuracy, which keeps slow camera moves from jittering."""
    return im.resize(size, Image.BICUBIC, box=tuple(box))


def blank() -> Image.Image:
    return Image.new("RGB", (W, STAGE_H), WELL)


# Panel positions in pixelogy-qualitative-visual-grid.png, measured on a 1500 px wide copy.
GRID = "docs/benchmarks/pixelogy-qualitative-visual-grid.png"
GRID_K = 4620 / 1500
PANELS = {
    "he_raw": (43, 160, 181, 344),
    "he_mask": (344, 160, 481, 344),
    "fluo_raw": (531, 160, 669, 344),
    "fluo_mask": (831, 160, 969, 344),
    "hipsc": (1241, 144, 1457, 359),
    "sam": (270, 490, 482, 701),
    "denoise": (531, 490, 743, 701),
    "scratch": (757, 490, 969, 701),
    "spatial": (1018.5, 500.5, 1209, 690),
}


@lru_cache(maxsize=None)
def panel(name: str) -> Image.Image:
    return still(GRID).crop(tuple(round(v * GRID_K) for v in PANELS[name]))


def place(canvas: Image.Image, im: Image.Image, x: float, w: int, h: int, zoom: float = 1.0) -> None:
    """Centre-crop `im` to w x h, zoom in, and paste it vertically centred at x."""
    k = max(w / im.width, h / im.height) * zoom
    cw, ch = w / k, h / k
    left, top = (im.width - cw) / 2, (im.height - ch) / 2
    canvas.paste(view(im, (left, top, left + cw, top + ch), (w, h)), (round(x), (STAGE_H - h) // 2))


def wipe(canvas: Image.Image, raw, mask, x: int, w: int, h: int, t: float, zoom: float) -> None:
    left, right = Image.new("RGB", (w, STAGE_H)), Image.new("RGB", (w, STAGE_H))
    place(left, mask, 0, w, h, zoom)
    place(right, raw, 0, w, h, zoom)
    y = (STAGE_H - h) // 2
    cut = round(w * t)
    if cut > 0:
        canvas.paste(left.crop((0, y, cut, y + h)), (x, y))
    if cut < w:
        canvas.paste(right.crop((cut, y, w, y + h)), (x + cut, y))
        if cut > 0:
            ImageDraw.Draw(canvas).rectangle((x + cut - 1, y, x + cut + 1, y + h - 1), fill=FOCUS)


# ------------------------------------------------------------------------------------- beats


def beat_open(t: float) -> Image.Image:
    # The poster's own title and badges lie outside this window.
    im = still("assets/pixelogy-commercial-poster.png")
    return view(im, lerp((170, 138, 1750, 868.75), (260, 160, 1710, 830.6), ease(t)), (W, STAGE_H))


def beat_nuclei(t: float) -> Image.Image:
    out = blank()
    zoom = 1.0 + 0.05 * t
    wipe(out, panel("he_raw"), panel("he_mask"), 0, 636, STAGE_H, ease((t - 0.14) / 0.56), zoom)
    wipe(out, panel("fluo_raw"), panel("fluo_mask"), 644, 636, STAGE_H, ease((t - 0.24) / 0.56), zoom)
    return out


def beat_volume(t: float) -> Image.Image:
    out = blank()
    place(out, panel("hipsc"), 0, 592, STAGE_H, 1.0 + 0.06 * t)
    frames = clip("assets/demo-3d-volume-nuclei.webp", 4, 42)
    frame = frames[min(len(frames) - 1, int(ease(t * 1.05) * len(frames)))]
    box, size = (60, 88, 562, 440), (680, 477)
    out.paste(frame.getpixel((66, 94)), (600, 0, W, STAGE_H))
    out.paste(view(frame, box, size), (600, (STAGE_H - size[1]) // 2))
    return out


def beat_prompt(t: float) -> Image.Image:
    frames = clip("assets/demo-sam-linked-plot.webp", 46, 84)
    frame = frames[min(len(frames) - 1, int(min(1.0, t * 1.15) * len(frames)))]
    out = blank()
    out.paste(view(frame, FIELD, (604, STAGE_H)), (0, 0))

    # The source clip carries faint compression residue behind the plot, so only its bright marks are
    # kept. The axis names are set again at a readable size.
    marks = np.asarray(view(frame, SCATTER, (546, 506)), dtype=np.float32)
    keep = np.clip((marks.max(axis=2, keepdims=True) - 72) / 46, 0, 1)
    plot = marks * keep + np.array(PLOT_BG, dtype=np.float32) * (1 - keep)
    draw = ImageDraw.Draw(out)
    draw.rectangle((612, 0, W, STAGE_H), fill=PLOT_BG)
    out.paste(Image.fromarray(plot.astype(np.uint8)), (673, 42))
    draw.rectangle((673, 42, 673 + 545, 42 + 505), outline=(58, 64, 80))
    label = font(19)
    draw.text((673, 30), "Mean fluorescence", font=label, fill=(196, 197, 200), anchor="ls")
    draw.text((673 + 546, 574), "Nuclear area", font=label, fill=(196, 197, 200), anchor="rs")
    return out


# Panel interiors in demo-sam-linked-plot.webp.
FIELD = (36, 82, 436, 474)
SCATTER = (533, 102, 913, 454)
PLOT_BG = (13, 16, 25)


def beat_models(t: float) -> Image.Image:
    out = blank()
    zoom = 1.06 - 0.06 * t
    for i, name in enumerate(("denoise", "scratch", "spatial")):
        place(out, panel(name), i * 429 + (1 if i else 0), 422, STAGE_H, zoom)
    return out


# Benchmark figures scroll like a table with frozen headings, so every number keeps its row name.
# Coordinates are on a 1500 px wide copy of each figure.


def cut(path: str, x0: float, y0: float, x1: float, y1: float, scale: float) -> Image.Image:
    im = still(path, 0.75)
    k = im.width / 1500
    return view(im, (x0 * k, y0 * k, x1 * k, y1 * k), (round((x1 - x0) * scale), round((y1 - y0) * scale)))


def beat_accuracy(t: float) -> Image.Image:
    path, k, top = "docs/benchmarks/pixelogy-accuracy-benchmarks.png", 1280 / 730, 36
    x = 342 + (945 - 342) * ease((t - 0.3) / 0.4)
    out = Image.new("RGB", (W, STAGE_H), (255, 255, 255))
    out.paste(cut(path, x, 131, x + 525, 425, k), (round(205 * k), top))
    out.paste(cut(path, 42, 131, 247, 425, k), (0, top))
    legend = cut(path, 1008, 101, 1468, 123, 1.3)
    out.paste(legend, (W - legend.width - 20, 6))
    out.paste(cut(path, 50, 441, 1004, 463, 1.3), (14, STAGE_H - 36))
    return out


def beat_integrity(t: float) -> Image.Image:
    path, k = "docs/benchmarks/pixelogy-forensics-and-speed.png", 2.0
    x = 356 + (830 - 356) * ease((t - 0.3) / 0.4)
    out = Image.new("RGB", (W, STAGE_H), (255, 255, 255))
    out.paste(cut(path, x, 133, x + 452, 396, k), (188 * 2, 10))
    out.paste(cut(path, 42, 133, 230, 396, k), (0, 10))
    out.paste(cut(path, 50, 406, 740, 428, 1.5), (14, STAGE_H - 40))
    return out


def beat_speed(t: float) -> Image.Image:
    path, k = "docs/benchmarks/pixelogy-forensics-and-speed.png", 1280 / 880
    head, body = 517, 551
    rows = STAGE_H / k - (body - head)
    y = body + (1092 - rows - body) * ease((t - 0.34) / 0.42)
    out = Image.new("RGB", (W, STAGE_H), (255, 255, 255))
    for y0, y1, at in ((y, y + rows, round((body - head) * k)), (head, body, 0)):
        out.paste(cut(path, 42, y0, 310, y1, k), (0, at))
        out.paste(cut(path, 425, y0, 1037, y1, k), (round(268 * k), at))
    return out


def draw_mark(draw: ImageDraw.ImageDraw, x: float, y: float, size: float) -> None:
    """The Pixelogy mark: a 3 x 3 pixel grid with an amber centre."""
    cell, gap = size * 16 / 56, size * 4 / 56
    for row in range(3):
        for col in range(3):
            corner = row != 1 and col != 1
            fill = AMBER if row == col == 1 else (36, 84, 122) if corner else (30, 144, 180)
            px, py = x + col * (cell + gap), y + row * (cell + gap)
            draw.rounded_rectangle((px, py, px + cell, py + cell), radius=cell * 0.25, fill=fill)


@lru_cache(maxsize=1)
def end_card() -> Image.Image:
    k = 2
    im = Image.new("RGB", (W * k, STAGE_H * k), WELL)
    draw = ImageDraw.Draw(im)
    name = font(92 * k, True)
    size = 104 * k
    gap = 30 * k
    width = size + gap + draw.textlength("Pixelogy", font=name)
    x = (im.width - width) / 2
    mid = im.height / 2
    draw_mark(draw, x, mid - size / 2, size)
    draw.text((x + size + gap, mid), "Pixelogy", font=name, fill=TEXT, anchor="lm")
    return im.resize((W, STAGE_H), Image.LANCZOS)


def beat_end(_: float) -> Image.Image:
    return end_card()


# ------------------------------------------------------------------------------------- captions


@dataclass(frozen=True)
class Beat:
    seconds: float
    draw: Callable[[float], Image.Image]
    title: str
    detail: str


def build_beats() -> list[Beat]:
    data = json.loads((BENCH / "audited_benchmark_data.json").read_text())
    nuclei = {m["id"]: m for m in data["nuclei_2d"]["methods"]}
    neural = next(m for k, m in nuclei.items() if k.startswith("pixelogy_neural"))
    cellpose = next(m for k, m in nuclei.items() if k.startswith("cellpose"))
    ratio = cellpose["timing_n20_ms"] / neural["timing_n20_ms"]
    forensic = next(m for m in data["forensics"]["methods"] if m["id"] == "pixelogy")
    tasks = data["single_task_cpu_speedups"]["tasks"]
    fresh = sum(t["cli_speedup"] > 1 for t in tasks)
    warm = [t["inproc_speedup"] for t in tasks if t["inproc_speedup"] is not None]
    f1_he, f1_fluo = neural["f1_50"]["bbbc038_he_eval"], neural["f1_50"]["bbbc039_eval"]
    gene_spots = data["qualitative_assets"]["06_spatial_visium_overlay"]["n_spots"]
    stacks = data["bbbc034_real_hipsc_hoechst"] if "bbbc034_real_hipsc_hoechst" in data else (
        data["vol3d_crowded_bbbc024"]["bbbc034_real_hipsc_hoechst"])
    hipsc = stacks["colony_center_C=5_Hoechst"]["neural_3d_instances"]

    return [
        Beat(2.4, beat_open, "Pixelogy in 20 seconds", "Microscopy, blots and gels, measured on your own computer."),
        Beat(2.7, beat_nuclei, "Separate touching nuclei",
             f"Held-out images at IoU 0.5: F1 {f1_he:.3f} on H&E, {f1_fluo:.3f} on Hoechst."),
        Beat(2.6, beat_volume, "Work in three dimensions", f"{hipsc} nuclei outlined in one hiPSC confocal stack."),
        Beat(3.0, beat_prompt, "Gate cells from the plot", "Draw a lasso on the scatter and the same cells light up in the image."),
        Beat(2.4, beat_models, "Denoise, find wounds, map genes",
             f"Built-in models for live-cell work, and {gene_spots} Visium spots on H&E."),
        Beat(2.9, beat_accuracy, "See where it wins and where it does not",
             f"Cellpose is more accurate on H&E. Pixelogy Neural is {ratio:.0f}× faster on one CPU thread."),
        Beat(2.7, beat_integrity, "Screen figures before you submit",
             f"{forensic['pos_tp']} of {forensic['pos_total']} altered figures caught, "
             f"{forensic['clean_fp']} of {forensic['clean_total']} clean ones flagged."),
        Beat(2.7, beat_speed, "Every task timed on one CPU thread",
             f"Faster than a new Python process on {fresh} of {len(tasks)} tasks, "
             f"and than a warm one on {sum(r > 1 for r in warm)} of {len(warm)}."),
        Beat(1.9, beat_end, "Try it in the guide", "Free and open source. For research use only."),
    ]


@lru_cache(maxsize=None)
def caption(title: str, detail: str) -> Image.Image:
    k = 2
    im = Image.new("RGB", (W * k, (H - STAGE_H) * k), WELL)
    draw = ImageDraw.Draw(im)
    limit = (W - 80 - 190) * k
    title_font, detail_font = font(33 * k, True), font(21 * k)
    for text, face in ((title, title_font), (detail, detail_font)):
        if draw.textlength(text, font=face) > limit:
            raise ValueError(f"Caption is too wide for its column: {text!r}")
    draw.text((40 * k, 57 * k), title, font=title_font, fill=TEXT, anchor="ls")
    draw.text((40 * k, 91 * k), detail, font=detail_font, fill=(196, 197, 200), anchor="ls")
    return im.resize((W, H - STAGE_H), Image.LANCZOS)


@lru_cache(maxsize=1)
def signature() -> Image.Image:
    k = 2
    im = Image.new("RGB", (150 * k, 40 * k), WELL)
    draw = ImageDraw.Draw(im)
    draw_mark(draw, 2 * k, 7 * k, 26 * k)
    draw.text((38 * k, 20 * k), "Pixelogy", font=font(23 * k, True), fill=TEXT, anchor="lm")
    return im.resize((150, 40), Image.LANCZOS)


def timeline(beats: list[Beat]) -> tuple[list[float], float]:
    starts, at = [], 0.0
    for beat in beats:
        starts.append(at)
        at += beat.seconds - FADE
    return starts, at + FADE


def compose(beats: list[Beat], starts: list[float], total: float, now: float) -> Image.Image:
    index = max(i for i, s in enumerate(starts) if s <= now + 1e-9)
    beat = beats[index]
    local = now - starts[index]
    stage = beat.draw(min(1.0, local / beat.seconds))
    text = caption(beat.title, beat.detail)
    if index > 0 and local < FADE:
        before = beats[index - 1]
        mix = local / FADE
        old = before.draw(min(1.0, (now - starts[index - 1]) / before.seconds)).copy()
        # A scan line uncovers the next picture. Blending would show two sets of labels at once.
        cut = round(W * ease(mix))
        old.paste(stage.crop((0, 0, cut, STAGE_H)), (0, 0))
        ImageDraw.Draw(old).rectangle((cut - 1, 0, cut + 1, STAGE_H - 1), fill=FOCUS)
        stage = old
        # Captions hand over through the empty band, so two lines never show at once.
        empty = Image.new("RGB", text.size, WELL)
        text = (
            Image.blend(caption(before.title, before.detail), empty, ease(mix * 2))
            if mix < 0.5
            else Image.blend(empty, text, ease(mix * 2 - 1))
        )
    frame = Image.new("RGB", (W, H), WELL)
    frame.paste(stage, (0, 0))
    frame.paste(text, (0, STAGE_H))
    if beat.draw is not beat_end:
        frame.paste(signature(), (W - 40 - 134, STAGE_H + 42))
    draw = ImageDraw.Draw(frame)
    draw.line((0, H - 3, W, H - 3), fill=LINE, width=4)
    draw.line((0, H - 3, round(W * now / total), H - 3), fill=FOCUS, width=4)
    return frame


def contact_sheet(frames: list[Image.Image], path: Path) -> None:
    cell_w, cell_h, gap = 640, 360, 8
    sheet = Image.new("RGB", (cell_w * 4 + gap * 5, cell_h * 4 + gap * 5), (70, 72, 78))
    for i, frame in enumerate(frames):
        x = gap + (i % 4) * (cell_w + gap)
        y = gap + (i // 4) * (cell_h + gap)
        sheet.paste(frame.resize((cell_w, cell_h), Image.LANCZOS), (x, y))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ASSETS / "pixelogy-guide-walkthrough.mp4")
    parser.add_argument("--contact", type=Path, help="also write a 4 x 4 contact sheet of the encoded video")
    parser.add_argument("--still", type=float, nargs="*", help="write PNG stills at these times and stop")
    parser.add_argument("--crf", type=int, default=22)
    args = parser.parse_args()

    beats = build_beats()
    starts, total = timeline(beats)
    count = round(total * FPS)

    if args.still is not None:
        for at in args.still:
            path = args.out.with_name(f"{args.out.stem}-{at:05.2f}.png")
            compose(beats, starts, total, at).save(path)
            print(path)
        return 0

    command = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-c:v", "libx264", "-preset", "slow", "-crf", str(args.crf), "-threads", "8",
        "-pix_fmt", "yuv420p", "-color_range", "tv",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-movflags", "+faststart", "-an", str(args.out),
    ]  # fmt: skip
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert encoder.stdin is not None
    first_mean = 0.0
    for i in range(count):
        frame = compose(beats, starts, total, i / FPS)
        if i == 0:
            first_mean = float(np.asarray(frame.convert("L")).mean())
        encoder.stdin.write(frame.tobytes())
    encoder.stdin.close()
    if encoder.wait() != 0:
        print("ffmpeg failed", file=sys.stderr)
        return 1

    size = args.out.stat().st_size
    print(f"{args.out.name}: {count} frames, {total:.2f} s, {size / 2**20:.2f} MiB, first frame mean {first_mean:.0f}/255")
    if size > MAX_BYTES:
        print("The file is over the 6 MiB limit; raise --crf.", file=sys.stderr)
        return 1

    if args.contact:
        picks = [round(i * (count - 1) / 15) for i in range(16)]
        select = "+".join(f"eq(n\\,{n})" for n in picks)
        raw = subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-i", str(args.out), "-vf", f"select={select}", "-vsync", "0",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            check=True, capture_output=True,
        ).stdout  # fmt: skip
        frames = [Image.frombytes("RGB", (W, H), raw[i * W * H * 3 : (i + 1) * W * H * 3]) for i in range(16)]
        contact_sheet(frames, args.contact)
        print(args.contact)
    return 0


if __name__ == "__main__":
    sys.exit(main())
