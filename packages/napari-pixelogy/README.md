# `napari-pixelogy`

Official lightweight `npe2` napari plugin powered by Pixelogy's pure-Rust, zero-JVM engine (`pixelogy`).

## Capabilities

- **36-format zero-JVM bio-imaging reader (`reader.py`)**: Opens `.czi`, `.lsm`, `.nd2`, `.lif`, `.oir`, `.vsi`, `.oib`, `.ims`, `.svs`, `.ndpi`, `.mrxs`, `.qptiff`, `.gel`, `.scn`, `.ome.tiff`, `.zarr`, `.dcm`, `.nii`, `.nrrd`, `.h5ad`, `.pixelogy-study`, and QuPath `.geojson` directly into napari with physical `scale` calibration and cryptographic raw pixel digests (`sha256`, `blake3`).
- **Compute widgets (`widgets.py`)**:
  - Classical & 3D nuclei / cytoplasmic ring segmentation returning napari `Labels` + morphometrics.
  - Pure-Rust 3D FFT Richardson–Lucy deconvolution returning restored `Image` layers.
  - Local manuscript duplication & Western blot splice-seam forensics scanner.
  - One-click **Open in Pixelogy Studio** launcher.
- **QuPath `.geojson` ↔ `.pixelogy-study` bridge (`qupath_bridge.py`)**:
  - Lossless bidirectional conversion between QuPath GeoJSON annotations/detections (`Polygon`, `MultiPolygon`, `Point`, `LineString`, classifications, RGB colors, measurements, Z/T planes) and cryptographically verified `pixelogy-study-v1` bundles (`study.json` + SHA-256 provenance DAG), plus napari `Shapes` coordinate-axis translation (`[x, y]` ↔ `[y, x]`).
