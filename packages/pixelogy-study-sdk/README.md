# Pixelogy Study SDK (`pixelogy-study-v1`)

Lightweight Python and R loaders and cryptographic verifiers for portable `.pixelogy-study` workspace directories produced by `pixelogy-engine::study`.

## Bundle Structure

```text
<name>.pixelogy-study/
  study.json             # Canonical metadata, immutable read-only source refs (SHA-256 + BLAKE3
                         # + physical calibration), display LUT/B&C state, ROI sets, active gates,
                         # plot layouts, human-proofreading audit log, RUO flags, provenance DAG
  masks/<mask_id>.tif    # Lossless 8-bit or 16-bit label masks
  tables/<table_id>.csv  # UTF-8 RFC-4180 quantitative feature tables
  exports/<name>         # Publication exports tracked by SHA-256 + BLAKE3 digests
```

## Python Quickstart

Works with Python 3.9+ standard library only; automatically integrates with `pandas`, `numpy`, `tifffile`, and `anndata` when installed.

```python
from pixelogy_study import load_study, verify_study, load_mask, load_table

report = verify_study("experiment.pixelogy-study")
assert report.valid, report.errors

manifest = load_study("experiment.pixelogy-study")
mask = load_mask("experiment.pixelogy-study", "nuclei_mask")
df = load_table("experiment.pixelogy-study", "cell_features")
```

## R Quickstart

Works with base R (with optional `jsonlite`, `tiff`, and `openssl`/`digest` packages).

```r
source("pixelogy_study.R")

ver <- verify_pixelogy_study("experiment.pixelogy-study")
stopifnot(ver$valid)

study <- read_pixelogy_study("experiment.pixelogy-study")
head(study$tables$cell_features)
```

## Testing

```bash
python3 -m unittest discover -s packages/pixelogy-study-sdk -p "test_*.py"
```
