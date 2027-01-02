#!/usr/bin/env python3
"""Real 10x Genomics mouse brain Visium section, read through Pixelogy's own spatial reader.

Shared by the README feature animations, the qualitative figure, and the flagship commercial.

  1. Fetches the public `V1_Adult_Mouse_Brain` sample (Space Ranger 1.1.0) and checks SHA-256.
  2. Runs `pixelogy-hpc v2 spatial-omics query-gene` once per gene on the untouched sample folder.
  3. Writes a small bundle: the registered H&E image, spot coordinates in image pixels, and the
     raw UMI counts exactly as Pixelogy returned them.

Dataset: "Mouse Brain Section (Coronal)", 10x Genomics, CC BY 4.0. See NOTICE.

Usage:
  python3 scripts/visium_mouse_brain.py --hpc target/release/pixelogy-hpc --cache DIR --out DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

SAMPLE = "V1_Adult_Mouse_Brain"
BASE_URL = f"https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/{SAMPLE}/{SAMPLE}"
FILES = {
    "filtered_feature_bc_matrix.h5": "eb78379e02dcf48036abf05b67233e73ecb0d880787feb82f76ff16f6ce01eb3",
    "spatial.tar.gz": "46d6b05ba740f232d6bf4b27b9a8846815851e000985fb878f1364bab04e5bd4",
}
GENES = ("Hpca", "Prkcd", "Mbp")
REGIONS = {"Hpca": "hippocampus", "Prkcd": "thalamus", "Mbp": "white matter"}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_sample(cache: Path) -> Path:
    """Download (once), verify, and lay out the sample as an ordinary Space Ranger folder."""
    cache.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        target = cache / f"{SAMPLE}_{name}"
        if not target.is_file():
            request = urllib.request.Request(f"{BASE_URL}_{name}", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=120) as response, target.open("wb") as fh:
                shutil.copyfileobj(response, fh)
        if _sha256(target) != digest:
            raise RuntimeError(f"{target.name}: SHA-256 mismatch, delete it and retry")
    sample = cache / "sample"
    if not (sample / "spatial" / "scalefactors_json.json").is_file():
        with tarfile.open(cache / f"{SAMPLE}_spatial.tar.gz") as tar:
            tar.extractall(sample, filter="data")
    matrix = sample / "filtered_feature_bc_matrix.h5"
    if not matrix.is_file():
        shutil.copyfile(cache / f"{SAMPLE}_filtered_feature_bc_matrix.h5", matrix)
    return sample


def query_gene(hpc: Path, sample: Path, gene: str) -> dict:
    """Ask Pixelogy for one gene. Returns its JSON result (barcodes, x, y, raw UMI values)."""
    out = subprocess.run(
        [str(hpc), "v2", "spatial-omics", "query-gene", str(sample), "--gene", gene, "--json"],
        check=True, capture_output=True, text=True,
    ).stdout
    result = json.loads(out)["result"]
    if not result["is_raw_counts"]:
        raise RuntimeError(f"{gene}: expected raw UMI counts")
    return result


def build_bundle(hpc: Path, cache: Path, out: Path) -> dict:
    sample = fetch_sample(cache)
    scale = json.loads((sample / "spatial" / "scalefactors_json.json").read_text())
    results = {gene: query_gene(hpc, sample, gene) for gene in GENES}
    first = results[GENES[0]]
    for gene, res in results.items():
        if res["barcodes"] != first["barcodes"]:
            raise RuntimeError(f"{gene}: spot order differs between queries")

    hires = Image.open(sample / "spatial" / "tissue_hires_image.png").convert("RGB")
    s = scale["tissue_hires_scalef"]
    coords = np.stack([first["x"], first["y"]], axis=1).astype(np.float64) * s
    expr = np.stack([results[g]["values"] for g in GENES], axis=1).astype(np.float32)

    out.mkdir(parents=True, exist_ok=True)
    hires.save(out / "spatial_visium_he.png")
    np.savez_compressed(
        out / "spatial_visium_matrix.npz",
        coords_xy=coords.astype(np.float32),
        expr=expr,
        genes=np.array(GENES),
        spot_radius_px=np.float32(scale["spot_diameter_fullres"] * s / 2.0),
    )
    spots = {
        "n_spots": int(coords.shape[0]),
        "image_wh": list(hires.size),
        "spot_radius_px": round(float(scale["spot_diameter_fullres"] * s / 2.0), 4),
        "xy": np.round(coords, 2).tolist(),
        "umi": {g: [int(v) for v in results[g]["values"]] for g in GENES},
    }
    (out / "spatial_visium_spots.json").write_text(json.dumps(spots, separators=(",", ":")) + "\n")
    meta = {
        "dataset": "10x Genomics Mouse Brain Section (Coronal), V1_Adult_Mouse_Brain, Space Ranger 1.1.0",
        "license": "CC BY 4.0",
        "reader": "pixelogy-hpc v2 spatial-omics query-gene",
        "values": "raw UMI counts",
        "n_spots": len(first["barcodes"]),
        "image_wh": list(hires.size),
        "genes": {
            g: {
                "gene_id": results[g]["gene_id"],
                "region": REGIONS[g],
                "max_umi": results[g]["max"],
                "nonzero_spots": results[g]["nonzero_count"],
            }
            for g in GENES
        },
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def display_level(counts: np.ndarray, lo_pct: float = 50.0, hi_pct: float = 99.0) -> np.ndarray:
    """Display-only 0..1 level on log1p(UMI), windowed between two percentiles of the section."""
    logged = np.log1p(counts.astype(np.float64))
    lo, hi = np.percentile(logged, [lo_pct, hi_pct])
    return np.clip((logged - lo) / max(hi - lo, 1e-9), 0.0, 1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hpc", type=Path, default=Path("target/release/pixelogy-hpc"))
    parser.add_argument("--cache", type=Path, required=True, help="Download cache (outside the repository)")
    parser.add_argument("--out", type=Path, required=True, help="Bundle directory, for example QUAL_DIR/06_spatial_visium_overlay")
    args = parser.parse_args()
    print(json.dumps(build_bundle(args.hpc, args.cache, args.out), indent=2))


if __name__ == "__main__":
    main()
