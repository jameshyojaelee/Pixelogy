# `pixelogy` — Pure-Rust Bio-Imaging for Python & NumPy

Zero-JVM, MIT-licensed Python bindings to the Pixelogy Rust bio-imaging codecs and compute engine, built with PyO3 + Maturin for zero-copy/contiguous NumPy handoff.

## Features

- **`pixelogy.io.sniff(path)`** — Sniff 36 bio-imaging formats (`.czi`, `.nd2`, `.lif`, `.oir`, `.vsi`, `.oib`, `.ims`, `.svs`, `.ndpi`, `.mrxs`, `.qptiff`, `.gel`, `.scn`, `.ome.tiff`, `.zarr`, `.dcm`, `.nii`, `.nrrd`, `.h5ad`, TIFF/BigTIFF, PNG/JPEG/BMP/GIF) with dimensions & physical calibration metadata and zero JVM dependency.
- **`pixelogy.io.read(path)`** — Decode into a `PixelogyImage` with a contiguous `(T, C, Z, Y, X)` NumPy array, physical calibration (`um_per_px`, `voxel_size_um`), and cryptographic raw pixel digests (`sha256`, `blake3`).
- **`pixelogy.io.open_pyramid(path)`** — Multi-resolution whole-slide & pyramid handle (`levels()`, `read_tile(level, tx, ty, tile_size=512)`).
- **`pixelogy.segment(image_or_array, mode="nuclei_classical", ...)`** — Deterministic pure-Rust 2D watershed, cytoplasmic rings, connected-component, and 3D EDT watershed segmentation returning label arrays + cell morphometrics (`.to_dataframe()`, `.to_arrow()`, `.to_polars()`).
- **`pixelogy.deconv3d(volume, psf, iterations=10, ...)`** — Pure-Rust 3D FFT Richardson–Lucy deconvolution with optional Total Variation regularization.
- **`pixelogy.scan_manuscript(paths, ...)`** — Local multi-panel duplication & Western blot splice-seam forensics scanner returning a cryptographically sealed JSON report.
- **`pixelogy.open_studio(path_or_array, ...)`** — Package into a `.pixelogy-study` bundle or TIFF and open in Pixelogy Desktop / Web Studio.

## Local Development

```bash
maturin develop --release -m crates/pixelogy-py/Cargo.toml
pytest crates/pixelogy-py/tests
```
