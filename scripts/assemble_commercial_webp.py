#!/usr/bin/env python3
"""Build the looping README commercial from raw 12 fps frames.

Input is the `f_%04d.rgb` sequence (1920x1080, rgb24) written by render-pixelogy-commercial.mjs.
The encoder is a small animated WebP muxer with three rules that keep the picture clean:

* Every beat and camera boundary in `SEGMENTS` starts a full opaque frame, so nothing from one beat
  can show through the next.
* Between boundaries only pixels that really changed are stored. The changed region follows the
  shape of the content, not a rectangle, so fading text never sits in a visible box.
* The closing hold stores the same bytes as frame 0, so the last decoded frame equals the first.

Example:
    python scripts/assemble_commercial_webp.py --frames work/readme --out assets/pixelogy-commercial.webp
"""
from __future__ import annotations

import argparse
import io
import json
import re
import struct
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

SOURCE = (1920, 1080)
SIZE = (1280, 720)
FPS = 12
CHANGED = 3  # 8-bit levels; smaller differences are resampling noise
FULL_FRAME_SHARE = 0.62  # past this, a plain opaque frame is smaller and cleaner


def segments() -> list[int]:
    """Read the keyframe list from the film itself, so the two files cannot drift apart."""
    film = (Path(__file__).parent / "commercial-film.js").read_text()
    return [int(v) for v in re.search(r"SEGMENTS = \[([\d, ]+)\]", film)[1].split(",")]


def load(frames: Path, n: int) -> Image.Image:
    raw = (frames / f"f_{n:04d}.rgb").read_bytes()
    return Image.frombytes("RGB", SOURCE, raw).resize(SIZE, Image.LANCZOS, reducing_gap=3.0)


def image_chunks(im: Image.Image, quality: int) -> bytes:
    """Encode one still and return only its ALPH / VP8 / VP8L chunks."""
    buf = io.BytesIO()
    im.save(buf, "WEBP", quality=quality, method=6, alpha_quality=100, exact=False, use_sharp_yuv=True)
    data = buf.getvalue()
    out, at = b"", 12
    while at < len(data):
        tag, size = data[at : at + 4], struct.unpack("<I", data[at + 4 : at + 8])[0]
        end = at + 8 + size + (size & 1)
        if tag in (b"ALPH", b"VP8 ", b"VP8L"):
            out += data[at:end]
        at = end
    return out


def plan_segment(frames: Path, span: tuple[int, int]) -> list[dict]:
    """Decide what each frame of one segment has to store. Masks compare against source pixels."""
    plan: list[dict] = []
    shown: np.ndarray | None = None
    for n in range(*span):
        im = load(frames, n)
        px = np.asarray(im).astype(np.int16)
        if shown is None:
            plan.append({"n": n, "image": im, "box": (0, 0, *SIZE), "opaque": True})
            shown = px
            continue
        delta = np.abs(px - shown).max(axis=2) > CHANGED
        if not delta.any():
            continue
        grown = Image.fromarray(delta.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(9))
        mask = np.asarray(grown) > 0
        if mask.mean() > FULL_FRAME_SHARE:
            plan.append({"n": n, "image": im, "box": (0, 0, *SIZE), "opaque": True})
            shown = px
            continue
        ys, xs = np.nonzero(mask)
        x0, y0 = int(xs.min()) & ~1, int(ys.min()) & ~1  # ANMF offsets are stored halved
        x1, y1 = int(xs.max()) + 1, int(ys.max()) + 1
        rgba = im.convert("RGBA")
        rgba.putalpha(grown)
        plan.append({"n": n, "image": rgba.crop((x0, y0, x1, y1)), "box": (x0, y0, x1, y1), "opaque": False})
        shown = np.where(mask[..., None], px, shown)
    return plan


def encode(item: dict, quality: int) -> bytes:
    return image_chunks(item["image"], min(quality + 30, 90) if item["n"] == 0 else quality)


def chunk(tag: bytes, body: bytes) -> bytes:
    return tag + struct.pack("<I", len(body)) + body + b"\0" * (len(body) & 1)


def u24(v: int) -> bytes:
    return struct.pack("<I", v)[:3]


def mux(plan: list[dict], payloads: list[bytes], total: int) -> bytes:
    starts = [p["n"] for p in plan] + [total]
    body = chunk(b"VP8X", bytes([0x12, 0, 0, 0]) + u24(SIZE[0] - 1) + u24(SIZE[1] - 1))
    body += chunk(b"ANIM", struct.pack("<IH", 0xFFFFFFFF, 0))
    for p, data, a, b in zip(plan, payloads, starts, starts[1:]):
        x0, y0, x1, y1 = p["box"]
        ms = round(b * 1000 / FPS) - round(a * 1000 / FPS)
        head = u24(x0 // 2) + u24(y0 // 2) + u24(x1 - x0 - 1) + u24(y1 - y0 - 1) + u24(ms)
        body += chunk(b"ANMF", head + bytes([0b10 if p["opaque"] else 0]) + data)
    return b"RIFF" + struct.pack("<I", len(body) + 4) + b"WEBP" + body


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-mib", type=float, default=3.85)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    total = len(list(args.frames.glob("f_*.rgb")))
    cuts = segments()
    assert cuts[-1] < total, f"need frames past {cuts[-1]}, found {total}"
    closing = cuts[-1]
    spans = list(zip(cuts, cuts[1:]))  # the closing hold is added from frame 0 below
    with ProcessPoolExecutor(args.workers) as pool:
        plan = [p for part in pool.map(partial(plan_segment, args.frames), spans) for p in part]
        for n in range(closing, total):
            assert (args.frames / f"f_{n:04d}.rgb").read_bytes() == (args.frames / "f_0000.rgb").read_bytes(), f"frame {n} is not frame 0"
        plan.append({**plan[0], "n": closing})
        lo, hi, best = 30, 60, None
        while lo <= hi:
            quality = (lo + hi) // 2
            payloads = list(pool.map(partial(encode, quality=quality), plan[:-1], chunksize=4))
            data = mux(plan, [*payloads, payloads[0]], total)
            fits = len(data) <= args.max_mib * 1048576
            print(f"quality {quality}: {len(data) / 1048576:.3f} MiB{'' if fits else ' (over)'}", flush=True)
            if fits:
                best, lo = (quality, data, payloads), quality + 1
            else:
                hi = quality - 1
    assert best, "the animation does not fit the size limit"
    quality, data, payloads = best
    args.out.write_bytes(data)

    # Decode the finished file and compare it with the source frames.
    shown = Image.open(args.out)
    first, worst = None, (99.0, -1)
    for i, p in enumerate(plan):
        shown.seek(i)
        px = np.asarray(shown.convert("RGB")).astype(np.float64)
        first = px if first is None else first
        err = ((px - np.asarray(load(args.frames, p["n"] if i < len(plan) - 1 else 0))) ** 2).mean()
        worst = min(worst, (10 * np.log10(255**2 / max(err, 1e-9)), p["n"]))
    assert shown.n_frames == len(plan)
    assert np.array_equal(first, px), "the loop must close on the exact opening frame"
    per_beat = {a: round(sum(len(d) for p, d in zip(plan, payloads) if a <= p["n"] < b) / 1024) for a, b in spans}
    print(json.dumps({
        "file": args.out.name, "MiB": round(len(data) / 1048576, 3), "quality": quality, "frames": total,
        "stored_frames": len(plan), "seconds": total / FPS, "worst_psnr_db": round(worst[0], 1),
        "worst_frame": worst[1], "KiB_by_segment": per_beat,
    }))


if __name__ == "__main__":
    main()
