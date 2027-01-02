#!/usr/bin/env python3
"""Optional-model layers for the flagship commercial: a real denoise, a real SAM 2.1 click, 3D nuclei.

The first two run on the bundled CC0 BBBC039 U2OS field (`samples/bbbc039_u2os_nuclei.tif`).

  noisy.f32 / denoised.f32   Simulated low light (seeded Poisson + read noise), then the restored
                             plane from `pixelogy-hpc v2 restore --mode denoise-2d`. The film labels
                             this input as simulated.
  sam_logits.f32 / sam.json  Mask logits and scores from the Pixelogy SAM 2.1 Hiera-Tiny model pack
                             for one positive click. `commercial-data.mjs` decodes them with
                             Pixelogy's own `decodeSam2PromptWasm`.
  volume_*.u8                BBBC034 hiPSC Hoechst stack (CC BY 4.0) with `pixelogy-nuclei-3d`
                             instance labels. Objects under 2% of the largest volume are dropped as
                             noise, and each nucleus is closed and hole-filled for surface display.
                             raw = confocal signal, occ = smoothed occupancy, near = nearest label.

Usage:
  python3 scripts/commercial_ai_layers.py --hpc target/release/pixelogy-hpc \
      --models-dir ~/.pixelogy/models --sam-encoder ENC.onnx --sam-decoder DEC.onnx \
      --volume QUAL_DIR/03_vol3d_crowded_bbbc024_034/bbbc034_hipsc_volume_downsampled.npz --out DIR
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tifffile
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "apps/web/public/samples/bbbc039_u2os_nuclei.tif"
CLICK_XY = (350.0, 246.0)  # inside the nucleus nearest the middle of the field
SEED = 20260101
SPECK_FRACTION = 0.02


def simulate_low_light(plane: np.ndarray, photons: float = 9.0, read_sigma: float = 0.055) -> np.ndarray:
    """Seeded Poisson shot noise plus Gaussian read noise on a 0..1 plane."""
    rng = np.random.default_rng(SEED)
    shot = rng.poisson(np.clip(plane, 0, 1) * photons) / photons
    return (shot + rng.normal(0.0, read_sigma, plane.shape)).clip(0, 1).astype(np.float32)


def denoise(hpc: Path, models_dir: Path, noisy: np.ndarray, out: Path) -> dict:
    tif_in, tif_out = out / "noisy.tif", out / "denoised.tif"
    tifffile.imwrite(tif_in, (noisy * 65535).round().astype(np.uint16))
    run = subprocess.run(
        [str(hpc), "v2", "restore", str(tif_in), "--mode", "denoise-2d", "--models-dir", str(models_dir),
         "--backend", "tract", "--out", str(tif_out), "--json"],
        check=True, capture_output=True, text=True,
    )
    restored = np.squeeze(tifffile.imread(tif_out)).astype(np.float32)
    if restored.shape != noisy.shape or not np.isfinite(restored).all():
        raise RuntimeError("denoise output has the wrong shape or non-finite values")
    restored.tofile(out / "denoised.f32")
    noisy.astype(np.float32).tofile(out / "noisy.f32")
    tif_in.unlink()
    tif_out.unlink()
    result = json.loads(run.stdout)["result"]
    return {k: result[k] for k in ("backend", "verified", "restored_sha256") if k in result}


def sam_click(encoder: Path, decoder: Path, plane: np.ndarray, out: Path) -> dict:
    h, w = plane.shape
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    enc = ort.InferenceSession(str(encoder), opts, providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(str(decoder), opts, providers=["CPUExecutionProvider"])
    rgb = np.repeat((plane * 255).round().astype(np.uint8)[..., None], 3, axis=2)
    x = np.asarray(Image.fromarray(rgb).resize((1024, 1024), Image.Resampling.BILINEAR), np.float32) / 255.0
    x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    embed, hr0, hr1 = enc.run(None, {"image": x.transpose(2, 0, 1)[None].astype(np.float32)})
    point = np.array([[[CLICK_XY[0] * 1024 / w, CLICK_XY[1] * 1024 / h], [0.0, 0.0]]], np.float32)
    logits, scores = dec.run(None, {
        "image_embed": embed, "high_res_feats_0": hr0, "high_res_feats_1": hr1,
        "point_coords": point, "point_labels": np.array([[1.0, -1.0]], np.float32),
    })
    logits[0].astype(np.float32).tofile(out / "sam_logits.f32")
    return {"click": CLICK_XY, "shape": list(logits.shape[1:]), "scores": [float(s) for s in scores[0]]}


def solid_nuclei(labels: np.ndarray) -> tuple[np.ndarray, int]:
    """Drop noise specks, then close and fill each kept nucleus so it renders as one solid surface."""
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    keep = np.flatnonzero(sizes >= SPECK_FRACTION * sizes.max())
    kept = np.isin(labels, keep)
    grid = np.mgrid[-5:6, -5:6, -5:6]
    ball = (grid**2).sum(axis=0) <= 25.5
    out = np.zeros(labels.shape, np.uint8)
    pad = 7
    for new_id, old_id in enumerate(sorted(keep, key=lambda i: sizes[i]), start=1):
        mine = labels == old_id
        box = ndimage.find_objects(mine.astype(np.int32))[0]
        closed = ndimage.binary_closing(np.pad(mine[box], pad), ball)
        closed = np.stack([ndimage.binary_fill_holes(plane) for plane in closed])
        closed = ndimage.binary_fill_holes(closed)[pad:-pad, pad:-pad, pad:-pad]
        parts, n_parts = ndimage.label(closed)
        if n_parts > 1:
            closed = parts == 1 + int(np.argmax(np.bincount(parts.ravel())[1:]))
        view = out[box]
        view[closed & (view == 0) & (~kept[box] | mine[box])] = new_id
    return out, int((sizes > 0).sum())


def volume_layers(npz: Path, out: Path) -> dict:
    bundle = np.load(npz)
    raw, labels = bundle["raw_u8"], bundle["neural_labels"].astype(np.int32)
    solid, total = solid_nuclei(labels)
    touching = np.zeros(solid.shape, bool)
    for axis in range(3):
        cut = [slice(None)] * 3
        cut[axis] = slice(0, -1)
        here = np.take(solid, range(solid.shape[axis] - 1), axis)
        there = np.take(solid, range(1, solid.shape[axis]), axis)
        touching[tuple(cut)] |= (here != there) & (here > 0) & (there > 0)
    occupancy = ndimage.gaussian_filter(((solid > 0) & ~touching).astype(np.float32), 1.1)
    nearest = ndimage.distance_transform_edt(solid == 0, return_distances=False, return_indices=True)
    raw.tofile(out / "volume_raw.u8")
    (occupancy * 255).round().astype(np.uint8).tofile(out / "volume_occ.u8")
    solid[tuple(nearest)].tofile(out / "volume_near.u8")
    nz, ny, nx = raw.shape
    return {"nx": nx, "ny": ny, "nz": nz, "objects": total, "shown": int(solid.max())}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hpc", type=Path, default=Path("target/release/pixelogy-hpc"))
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--sam-encoder", type=Path, required=True)
    p.add_argument("--sam-decoder", type=Path, required=True)
    p.add_argument("--volume", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    raw = tifffile.imread(SAMPLE).astype(np.float32)
    lo, hi = np.percentile(raw, [1.0, 99.8])
    plane = np.clip((raw - lo) / (hi - lo), 0, 1)
    noisy = simulate_low_light(plane)
    meta = {
        "width": plane.shape[1], "height": plane.shape[0], "seed": SEED,
        "denoise": denoise(a.hpc, a.models_dir, noisy, a.out),
        "sam": sam_click(a.sam_encoder, a.sam_decoder, plane, a.out),
        "volume": volume_layers(a.volume, a.out),
    }
    (a.out / "ai_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
