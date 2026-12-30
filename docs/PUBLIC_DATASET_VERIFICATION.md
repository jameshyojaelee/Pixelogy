# Pixelogy Public Bio-Imaging Dataset Verification Report

> **Comprehensive `v0.2.4` V&V Suite:** **143 / 144 executed checks PASS (`99.31%`)** across **6 verification pillars** (`5 / 6` pillars PASS; `1` honest codec gap on real Olympus FluoView `REF_LSM0` tiled `.oir` returning structured `exit 3` `ExternalBridgeRequired`; `5` skipped uncached Pillar 2 oracles), **`993 / 993` (`100.0%`)** cached V1 public files verified on `pixelogy-hpc 0.2.4` (extending the `1,088`-file `0.1.0` V1 baseline that also included OME-TIFF `93` files and Aperio `.svs` `2` files), **`68 / 69` (`98.55%`)** executed 14-domain real public benchmarks PASS, **`0` crashes**, **`0` NaN/Inf outputs**, **`0.0%` lossless manuscript-scanner FPR (`0 / 120` real `BBBC039v1` TIFFs)**, **`100.0%` core attack recall (`18 / 18`)**, and pixel-level instance segmentation **`AP@0.5 = 0.8076`**, **`F1@0.5 = 0.8823`**, **`F1@0.75 = 0.8171`**, **`PQ = 0.7993`**, **`AJI = 0.8130`**, **`Dice = 0.9330`**, and count Pearson **$r = 0.9491$ ($R^2 = 0.9007$)** on Broad `BBBC039v1` (`23,617` nuclei) using **pure deterministic Rust (zero deep learning)**.

- **Full 31-Codec x 14-Domain Matrix:** [`docs/VALIDATION_MATRIX.md`](VALIDATION_MATRIX.md)
- **Master 6-Pillar Verdict:** [`docs/benchmarks/VV_MASTER_VERDICT.json`](benchmarks/VV_MASTER_VERDICT.json) (`pixelogy-hpc 0.2.4`, `2026-12-30T05:25:21.009639+00:00`)
- **V1 Cohort Machine Verdict:** [`docs/benchmarks/PUBLIC_VERIFICATION_VERDICT.json`](benchmarks/PUBLIC_VERIFICATION_VERDICT.json) (`pixelogy-hpc 0.2.4`, `2026-12-30T05:17:46.583135+00:00`)
- **V2 Expanded Domain Verdict:** [`docs/benchmarks/V2_PUBLIC_VERIFICATION_VERDICT.json`](benchmarks/V2_PUBLIC_VERIFICATION_VERDICT.json) (`pixelogy-hpc 0.2.4`, `2026-12-30T05:17:46.588484+00:00`)
- **Reproducible 6-Pillar Runner:** [`scripts/vv/run_all.py`](../scripts/vv/run_all.py) (and standalone [`scripts/vv/pillar3_real_datasets.py`](../scripts/vv/pillar3_real_datasets.py))
- **300-dpi Figure Generator:** [`scripts/vv/plot_vv_report.py`](../scripts/vv/plot_vv_report.py)

---

## 1. Executive Summary (`pixelogy-hpc 0.2.4`)

| Metric | `v0.2.4` Comprehensive V&V Result | Notes |
| :--- | :---: | :--- |
| **6-Pillar Master Verdict (`VV_MASTER_VERDICT.json`)** | **143 / 144 executed PASS (`99.31%`)** | `5 / 6` pillars PASS (`143 / 149` total, `5` skipped uncached Pillar 2 oracles, `1` honest FAIL: `codec_zenodo_oir_16598994`) |
| **Strict Permissive Manifest (`datasets_manifest.json`)** | **91 datasets (`82` on disk, `73,196` cached files)** | 100% CC0 / Public Domain / CC-BY-4.0 / BSD-3-Clause / MIT; non-commercial datasets excluded |
| **V1 Core Public Cohort (`PUBLIC_VERIFICATION_VERDICT.json`)** | **993 / 993 (`100.0%`)** | 6 cached V1 collections across 5 binary formats (`tiff`, `png`, `jpeg`, `image_j_tiff`, `gif`); `1,088`-file `0.1.0` baseline also verified OME-TIFF (`93`) & Aperio `.svs` (`2`) |
| **Sniff / Quantify / Audit Completion (V1 Cohort)** | **993 / 993 (`100.0%`) each** | Crash-free `sniff`, `quantify`, and `audit` (audit includes expected exit-4 integrity flags on raw public files) |
| **Panics / Crashes / NaN or Inf** | **0 / 0 / 0** | Pure Rust `#![forbid(unsafe_code)]` across all 6 pillars |
| **V1 Cohort Median Latency (`p50` / `p95`)** | `sniff` **7.69 / 13.16 ms**<br>`audit` **36.06 / 112.62 ms**<br>`quantify` **107.92 / 411.15 ms** | Measured on `ne1-node0` (`16` parallel workers) over `993` files |
| **14-Domain Expanded Benchmarks (`V2_PUBLIC_VERIFICATION_VERDICT.json`)** | **68 / 69 executed PASS (`98.55%`)** | `21` uncached datasets cleanly marked `SKIPPED_NETWORK`; 100% RUO notices verified; `1` honest FAIL on real FluoView `REF_LSM0` tiled `.oir` (`exit 3` `ExternalBridgeRequired`) |
| **BYO-ONNX Parity (`Stage D`, `tract-onnx` vs `onnxruntime`)** | **1 / 1 executed PASS (`max_mean_abs_diff = 0.0`)** | `spotiflow-2d-synth-complex-onnx`: exact `0.0` mean abs diff, `8 / 8` stratified images (`675.01 ms`); `2` InstanSeg models skipped pending user `.pt` checkpoints |
| **BBBC039v1 Pixel-Level Instance Segmentation (`n = 200` pixel / `197` count)** | **`AP@0.5 = 0.8076`, `F1@0.5 = 0.8823`, `PQ = 0.7993`, `AJI = 0.8130`, `Dice = 0.9330`** | Exact Hungarian matching + count Pearson **$r = 0.9491$** ($R^2 = 0.9007$, Spearman $\rho = 0.9474$, `MAE = 11.13`, median rel. err `7.43%`, `96.95%` within +/-25%) |
| **BBBC038v1 Fluorescence Instance Segmentation (`n = 549`)** | **`AP@0.5 = 0.7323`, `F1@0.5 = 0.8182`, `PQ = 0.7019`, `AJI = 0.7186`, `Dice = 0.8803`** | Exact Hungarian matching + count Pearson **$r = 0.9164$** ($R^2 = 0.8398$, Spearman $\rho = 0.9659$, `MAE = 7.15`, median rel. err `8.51%`, `85.79%` within +/-25%) |
| **Manuscript Integrity Forensics (`Pillar 4`)** | **0.0% Lossless FPR (`0 / 120`) / 100.0% Core Recall (`18 / 18`)** | `120` real unmodified `BBBC039v1` 16-bit TIFFs (`0` matches, `0` seams); overall recall `94.74%` (`18 / 19`, `1` unflagged heavy-JPEG blot-splice stress case) |
| **Cross-Platform, Export Metrology & Scaling (`Pillars 5 & 6`)** | **10 / 10 PASS (`8.061x` 16T speedup)** | `63 / 63` WASM parity, `4 / 4` transpiled Python/`.ijm`, `10 / 10` export presets (`<= 0.0121 mm` scale-bar error), `51` MCP tools (`103 / 103` Vitest), 0-bit identical `manifest_sha256` across `1..16` threads |

![Pixelogy Comprehensive V&V Coverage Matrix](benchmarks/vv_coverage_matrix.png)

---

## 2. Dataset Provenance & Strict Permissive Licensing

To keep Pixelogy 100% commercially safe and MIT-compatible, **every dataset** in [`scripts/vv/datasets_manifest.json`](../scripts/vv/datasets_manifest.json) (`91` datasets total, `82` cached on disk) is verified **CC0 1.0**, **Public Domain (NIH / US Gov)**, **CC-BY-4.0**, **BSD-3-Clause**, or **MIT**. Non-commercial datasets (`LIVECell` CC-BY-NC, `TissueNet`, `PanNuke`, `MoNuSeg`) are explicitly excluded. No downloaded image datasets or `.onnx` weights are committed to the repository.

### 2.1 V1 Core Public Cohort (`pixelogy-hpc 0.2.4` Cached Run: `993` Files)

| Collection | License | Files (`v0.2.4` Run) | CLI Sniff / Quantify / Audit PASS | Quant Median Latency (ms) | Source |
| :--- | :--- | ---: | :---: | ---: | :--- |
| **Broad `BBBC038v1` Stage-1 Train** | CC0 1.0 | 670 | **670 / 670 (100.0%)** | 88.67 | [Broad BBBC038](https://data.broadinstitute.org/bbbc/BBBC038/stage1_train.zip) |
| **Broad `BBBC039v1` U2OS Hoechst** | CC0 1.0 | 200 | **200 / 200 (100.0%)** | 292.19 | [Broad BBBC039](https://data.broadinstitute.org/bbbc/BBBC039/images.zip) |
| **Broad `BBBC038v1` Stage-1 Test** | CC0 1.0 | 65 | **65 / 65 (100.0%)** | 66.48 | [Broad BBBC038](https://data.broadinstitute.org/bbbc/BBBC038/stage1_test.zip) |
| **NIH ImageJ Official Sample Library** | Public Domain | 32 | **32 / 32 (100.0%)** | 189.22 | [NIH ImageJ](https://wsr.imagej.net/images/) |
| **Broad `BBBC008v1` HT29 Multi-Ch** | CC0 1.0 | 24 | **24 / 24 (100.0%)** | 118.31 | [Broad BBBC008](https://data.broadinstitute.org/bbbc/BBBC008/BBBC008_v1_images.zip) |
| **scikit-image H-DAB IHC** | No known restrictions / BSD-3 | 2 | **2 / 2 (100.0%)** | 236.62 | [CMMI / scikit-image `ihc.png`](https://raw.githubusercontent.com/scikit-image/scikit-image/v0.21.0/skimage/data/ihc.png) |
| **Total (`v0.2.4` Stage B Cohort)** | **100% Permissive** | **993** | **993 / 993 (100.0%)** | **107.92** *(p95 411.15)* | Format breakdown: `png` (736), `tiff` (226), `jpeg` (14), `image_j_tiff` (13), `gif` (4) |

*Scope note on the earlier `1,088`-file V1 baseline:* Two additional V1 collections -- **OME `2016-06` OME-TIFF** (`93` files, CC-BY-4.0) and **OpenSlide Aperio `.svs`** (`2` files: `CMU-1-Small-Region.svs` and `JP2K-33003-1.svs`, CC0 1.0) -- were verified `100.0%` in the `1,088`-file `0.1.0` V1 baseline (legacy figure: [`benchmarks/public-dataset-pass-rates.png`](benchmarks/public-dataset-pass-rates.png)) and were not populated in the offline `/scratch/jameslee/vv-pixelogy/cache` V1 folder during this `--skip-download` run. OME-TIFF parity on `0.2.4` is independently verified in Pillar 2 (`oracle_codec_tifffile_ome_tiff` PASS).

### 2.2 Citations & Required Attribution

- **Broad `BBBC038v1` (CC0 1.0):** Caicedo et al., *"Nucleus segmentation across imaging experiments: the 2018 Data Science Bowl,"* *Nature Methods* 16, 1247-1253 (2019), [doi:10.1038/s41592-019-0612-7](https://doi.org/10.1038/s41592-019-0612-7) | [Broad BBBC038](https://bbbc.broadinstitute.org/BBBC038).
- **Broad `BBBC039v1` (CC0 1.0):** Caicedo et al., *Cytometry Part A* (2019), [doi:10.1002/cyto.a.23863](https://doi.org/10.1002/cyto.a.23863), via the Broad Bioimage Benchmark Collection ([Ljosa, Sokolnicki & Carpenter, *Nature Methods* 9, 637 (2012)](https://doi.org/10.1038/nmeth.2083)) | [Broad BBBC039](https://bbbc.broadinstitute.org/BBBC039).
- **Broad `BBBC006`/`008`/`013`/`014`/`020`/`021`/`024`/`034`/`035` (CC0 1.0):** Broad Bioimage Benchmark Collection ([Ljosa et al., *Nature Methods* 9, 637 (2012)](https://doi.org/10.1038/nmeth.2083)).
- **OME `2016-06` OME-TIFF Samples ([CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)):** Open Microscopy Environment (OME) Consortium; Linkert et al., *J. Cell Biol.* 189(5), 777-782 (2010), [doi:10.1083/jcb.201004104](https://doi.org/10.1083/jcb.201004104).
- **NIH ImageJ Official Sample Images & DICOMs (Public Domain):** Schneider, Rasband & Eliceiri, *Nature Methods* 9, 671-675 (2012), [doi:10.1038/nmeth.2089](https://doi.org/10.1038/nmeth.2089) | [wsr.imagej.net/images](https://wsr.imagej.net/images/).
- **OpenSlide Test Suite (CC0 1.0):** Goode et al., *J. Pathol. Inform.* 4, 27 (2013), [doi:10.4103/2153-3539.119005](https://doi.org/10.4103/2153-3539.119005).
- **scikit-image H-DAB IHC (`ihc.png`, no known restrictions / BSD-3-Clause):** Center for Microscopy and Molecular Imaging (CMMI, Universite Libre de Bruxelles) via `scikit-image` (van der Walt et al., *PeerJ* 2, e453 (2014), [doi:10.7717/peerj.453](https://doi.org/10.7717/peerj.453)).
- **NiBabel Neuroimaging Test Volumes (MIT License):** Brett et al., [doi:10.5281/zenodo.591597](https://doi.org/10.5281/zenodo.591597).
- **Zenodo CC-BY-4.0 & BSD-3-Clause Bio-Imaging Records:** Complete per-dataset DOI table across all 14 domains is maintained in [`docs/VALIDATION_MATRIX.md`](VALIDATION_MATRIX.md) and [`scripts/vv/datasets_manifest.json`](../scripts/vv/datasets_manifest.json).
- **Beer-Lambert Color Deconvolution Method:** Ruifrok & Johnston, *Anal. Quant. Cytol. Histol.* 23(4), 291-299 (2001).

See also [`NOTICE`](../NOTICE) for consolidated third-party software, font, ICC profile, and dataset attributions.

---

## 3. Quantitative Ground-Truth Accuracy: Pixel-Level Instance & Count Metrics (Zero Deep Learning)

Pixelogy `0.2.4` classical segmentation (`segment_nuclei_watershed`: outlier-robust auto-Otsu + exact Euclidean distance transform + H-maxima watershed) and brightfield color deconvolution (`histology.rs`: Ruifrok & Johnston Beer-Lambert OD unmixing + Hematoxylin watershed) were evaluated **with default parameters and zero per-image tuning** against human-annotated ground-truth instance masks on **870 pixel-mask fields (`867` non-blank count fields, `53,078` ground-truth nuclei)** using **exact Hungarian IoU matching**:

### 3.1 Pixel-Level Instance Segmentation Metrics (`PUBLIC_VERIFICATION_VERDICT.json`)

| Benchmark Subset | Pixel Fields (`n`) | Mean `AP@0.5` | Mean `F1@0.5` | Mean `F1@0.75` | Mean `PQ` | Mean `AJI` | Mean Binary `Dice` | Precision@0.5 / Recall@0.5 |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Broad `BBBC039v1` (16-bit Hoechst TIFFs)** | 200 | **0.8076** *(med 0.8329)* | **0.8823** *(med 0.9088)* | **0.8171** *(med 0.8462)* | **0.7993** *(med 0.8259)* | **0.8130** *(med 0.8377)* | **0.9330** *(med 0.9523)* | `0.9258` / `0.8460` |
| **Broad `BBBC038v1` Train (Fluorescence)** | 549 | **0.7323** *(med 0.8000)* | **0.8182** *(med 0.8889)* | **0.6787** *(med 0.7755)* | **0.7019** *(med 0.7711)* | **0.7186** *(med 0.7801)* | **0.8803** *(med 0.9333)* | `0.8631` / `0.7861` |
| **Broad `BBBC038v1` Train (Brightfield H&E)** | 121 | 0.2196 *(med 0.1961)* | 0.3445 *(med 0.3279)* | 0.1665 *(med 0.1667)* | 0.2510 *(med 0.2428)* | 0.3509 *(med 0.3694)* | 0.6537 *(med 0.6899)* | `0.3251` / `0.4087` |
| **Broad `BBBC038v1` Train (Combined)** | 670 | **0.6397** *(med 0.7312)* | **0.7327** *(med 0.8448)* | **0.5862** *(med 0.7022)* | **0.6205** *(med 0.7138)* | **0.6522** *(med 0.7210)* | **0.8394** *(med 0.9107)* | `0.7659` / `0.7180` |

### 3.2 Per-Field Nuclear Count Parity (`PUBLIC_VERIFICATION_VERDICT.json`)

| Benchmark Subset | Count Fields (`n`) | GT Nuclei | Pred Nuclei | Pearson $r$ | $R^2$ | Spearman $\rho$ | MAE (nuclei) | Signed Bias | Median Rel. Err | Within +/-15% | Within +/-25% |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **Broad `BBBC039v1` (16-bit Hoechst TIFFs)** | 197 *(3 blank)* | 23,617 | 21,436 | **0.9491** | **0.9007** | **0.9474** | 11.13 | -11.07 | **7.43%** | **90.36%** | **96.95%** |
| **Broad `BBBC038v1` Train (Fluorescence)** | 549 | 23,595 | 20,128 | **0.9164** | **0.8398** | **0.9659** | 7.15 | -6.32 | **8.51%** | **69.95%** | **85.79%** |
| **Broad `BBBC038v1` Train (Brightfield H&E)** | 121 | 5,866 | 8,459 | **0.6985** | **0.4879** | **0.7978** | 27.45 | +21.43 | 30.77% | 23.14% | 42.15% |
| **Broad `BBBC038v1` Train (Combined)** | 670 | 29,461 | 28,587 | **0.8121** | **0.6595** | **0.9174** | 10.82 | -1.30 | **10.53%** | **61.49%** | **77.91%** |

![Pixelogy Ground-Truth Instance Segmentation Accuracy](benchmarks/vv_segmentation_pixel_accuracy.png)

### 3.3 Additional Real-Dataset Ground-Truth Benchmarks (`v0.2.4` Pillar 3 Stage C)

- **Sessile-Drop Contact Angle (`zenodo_contact_angle_gt_25303637`, CC-BY-4.0, `n = 20` GT images):** **MAE = `3.492 deg`**, **median error = `0.901 deg`**, **Pearson `r = 0.995`**, **Spearman `rho = 0.991`**, median latency `33.95 ms` (`max_err_deg = 23.251` on an extreme wetting outlier).
- **Scratch Wound Assay (`zenodo_scratchseg_24416065`, CC-BY-4.0, `n = 12` GT masks):** **mean wound IoU = `0.3581`**, **median IoU = `0.4385`**, **wound area Pearson `r = 0.7736`**, median latency `1,131.53 ms` (uncalibrated default texture threshold without per-experiment tuning).
- **Brightfield Beer-Lambert OD Reconstruction (`n = 137` brightfield images in Stage B):** median OD RMSE = **`0.02`**, `p95` OD RMSE = **`0.11`**.

### 3.4 Honest Methodological Notes & Known Classical Limits

- **BBBC039 debris-clamp disclosure:** Default watershed shows a mild `-11.07` nuclei/field under-count bias (~9% of ~120 nuclei/field) due to tightly touching mitotic/overlapping nuclei merging under a single global `h`-depth. The improvement from `r = 0.9155` to `0.9491` followed a general sparse bright-debris quantile clamp fix (`p99.5`/`p99.0` outlier guard strictly during threshold estimation, never mutating pixel values) discovered while auditing `BBBC039` debris-corrupted fields (`IXMtest_F22_s6`), and should therefore be read with that disclosure rather than as a blind held-out split.
- **BBBC038 Brightfield H&E (`r = 0.6985`, `AP@0.5 = 0.2196`, `F1@0.5 = 0.3445`, `PQ = 0.2510`):** BBBC038's brightfield split mixes H&E pathology, purple Giemsa smears, low-contrast phase/DIC, and dense overlapping tissue biopsies where a single fixed default stain matrix over-splits stromal debris or merges clumped nuclei. Interactive stain customization in Studio or BYO-ONNX models (`tract-onnx`) handle heterogeneous brightfield cohorts; classical defaults provide a deterministic, zero-hallucination baseline.
- **Audit completion vs. clean pass:** The `993 / 993` `pixelogy-hpc audit` figure reports **crash-free completion (including expected exit-4 integrity flags)** on uncalibrated or saturated public files, not that every raw public file passed all 11 journal rules with exit `0`.

---

## 4. Expanded 14-Domain Benchmarks, Codecs & BYO-ONNX (`V2_PUBLIC_VERIFICATION_VERDICT.json`)

In `v0.2.4`, Pillar 3 Stage C + Stage D evaluated **69 executed real-world benchmarks** across **14 bio-imaging domains** (plus **21 uncached datasets** transparently reported as `SKIPPED_NETWORK`) and **BYO-ONNX inference parity**:

| Category | Executed Benchmarks | Passed | Honest Status & Headline Metrics |
| :--- | :---: | :---: | :--- |
| **Proprietary & Multi-Vendor Codecs (`codecs_io`)** | 14 *(+4 skip)* | **13 / 14** | **PASS**: 5 Zeiss `.czi` records (`14` files, `czi_xml`), 2 Nikon `.nd2` records (`6` files), Zeiss `.lsm` (`3` files), Olympus `.vsi` (`1` file), Akoya Vectra `.qptiff` (`3` files), NIH DICOM (`3` files), NiBabel NIfTI (`3` files), OME-Zarr v0.4 HCS plate (`1` plate root). **Honest FAIL (1)**: `codec_zenodo_oir_16598994` (`Fibre_0001.oir`, `poussiere-test.oir`) -- real FluoView `REF_LSM0` tiled `.oir` returns structured `exit 3` (`ExternalBridgeRequired`) recommending 16-bit OME-TIFF export or `bioformats2raw`. |
| **3D Volumetric (`C_3d_volumetric`)** | 8 *(+2 skip)* | **8 / 8** | 3D `objects3d` + `deconv` PASS on `bbbc024` (`129` Z), `bbbc034` (`52` Z), `bbbc035` (`59` Z), and NIH `confocal-series.tif` (`25` Z) |
| **Fluorescence & Cell Assays (`B`, `G`)** | 13 *(+4 skip)* | **13 / 13** | `bbbc006`/`013`/`014`/`020`/`021` (including `8` real Windows `.bmp` files), ScratchSeg GT (`r = 0.7736`), HaCaT scratch, TrackMate T-cell & flow, Spotiflow FISH *(RUO)*, FRAP `.lsm`, and Comet assays |
| **Pathology & Pathology AI *(RUO)* (`D`, `E`)** | 7 *(+1 skip)* | **7 / 7** | HER2, TNBC PD-L1/Ki-67, TumorQuant IHC, Kidney stains, Masson's trichrome, and Multi-scanner `similar-tissue` + `smart-wand` + `tumor-margin-bands`; **100% RUO notices verified** |
| **Microbiology (`H_microbio`) & EM (`I_em`)** | 12 *(+2 skip)* | **12 / 12** | Agar colonies, PlaqueJ, Viral plaques (`9006 x 8301`), Neubauer hemocytometer, Transwell, ELISPOT, AxonPath TEM (`8192 x 6144`), FIB-SEM FFT d-spacing, TEM nanoparticles |
| **Physiology (`J`), Preclinical *(RUO)* (`K`), MolBio (`A`), Biophysics (`L`)** | 15 *(+8 skip)* | **15 / 15** | Contact-angle GT (`MAE = 3.492 deg`, `r = 0.995`), hiPSC-CM beat `.avi` (`59` frames), Golgi spines, Plant roots, Microfluidic droplets, Micro-CT bone (`40` NIfTI slices, RUO), Bioluminescence IVIS *(RUO)*, Western blots, EMSA, FLUTE FLIM *(raw uncalibrated phasor note in [`VALIDATION_MATRIX.md`](VALIDATION_MATRIX.md))*, SMLM stacks |
| **BYO-ONNX (`Stage D`)** | 1 *(+2 skip)* | **1 / 1** | `spotiflow-2d-synth-complex-onnx`: **`max_mean_abs_diff = 0.0` vs Python `onnxruntime`**, `8 / 8` stratified images PASS (`675.01 ms`); `2` InstanSeg models cleanly marked `SKIPPED_EXPORT_UNAVAILABLE` (require user-supplied `.pt` checkpoint) |

![Pixelogy Real-World Public Bio-Imaging Benchmarks](benchmarks/vv_real_assay_benchmarks.png)

---

## 5. Differential Oracles, Forensics & HPC Scaling (`Pillars 2, 4, 5, 6`)

- **Pillar 2 -- Independent Reference Oracles (`38 / 38` executed PASS, `5` skipped uncached):** Zero-tolerance/strict-tolerance parity across `23` codec oracles (`tifffile`, `czifile`, `nd2`, `pydicom`, `nibabel`, `zarr`, `openslide`, `roifile`, `shapely`) and `15` algorithm oracles (`scipy`, `scikit-image`, `scikit-learn`).
- **Pillar 4 -- Adversarial, Fuzzing, Audit & Forensics (`39 / 39` PASS):** `11 / 11` calibration honesty checks (including TIFF `ResolutionUnit=1` no-um-fabrication), `9 / 9` degenerate edge cases, `22` codec magic families fuzzed with `0` panics, `15 / 15` Reviewer #2 rule checks, **`0.0%` lossless negative-control FPR (`0 / 120` real `BBBC039v1` TIFFs)**, and **`100.0%` core attack recall (`18 / 18`)** (`94.74%` overall recall `18 / 19`).
- **Pillar 5 -- Cross-Platform Parity, Export Metrology & MCP (`4 / 4` PASS):** `63 / 63` Native-WASM parity tests (`25 / 25` files), `4 / 4` transpiled Python & `.ijm` recipes, `10 / 10` publication export presets (SVG, zero-JPEG PDF, PLOS-PACE 8-bit LZW TIFF with sRGB ICC profile, max scale-bar error `0.0121 mm < 0.02 mm`, 100% SHA-256 manifest match), and `51` MCP tools across 3 privacy tiers + plugin sandbox (`103 / 103` Vitest).
- **Pillar 6 -- Multi-Core Rayon Scaling & Memory Bounds (`6 / 6` PASS):** On `100` real public images (`1, 2, 4, 8, 16` threads), throughput scales from `6.19` to **`49.9 files/s` (`8.061x` speedup)** with **0-bit identical `manifest_sha256`** across every thread count; `--max-memory-mb 16` enforces cleanly (`exit 3`, peak RSS `13.21 MB`, `0` panics); 72-sample domain latency `p50 = 29.95 ms`, `p95 = 492.0 ms`, `p99 = 634.22 ms`.

![Pixelogy vs Independent Python Reference Libraries](benchmarks/vv_differential_oracles.png)
![Pixelogy Scientific Integrity, Manuscript Forensics and Firewall Verification](benchmarks/vv_forensics_roc.png)
![Pixelogy Performance Scaling, Memory Bounds and Fuzzing Robustness](benchmarks/vv_scaling_and_memory.png)

---

## 6. One-Command Reproduction

```bash
# 1. Build the release zero-GUI CLI
cargo build --release -p pixelogy-cli

# 2. Run the full 6-pillar V&V suite (auto-downloads strictly permissive public datasets outside the repo)
python3 scripts/vv/run_all.py \
  --pillars 1,2,3,4,5,6 \
  --with-onnx \
  --update-repo-verdicts \
  --workers 16 \
  --cli ./target/release/pixelogy-hpc

# 3. Regenerate all 6 publication-quality 300-dpi PNG figures in docs/benchmarks/
python3 scripts/vv/plot_vv_report.py \
  --master docs/benchmarks/VV_MASTER_VERDICT.json \
  --out-dir docs/benchmarks
```

Add `--skip-download` to run completely offline against an existing cache, or `--quick` for a fast stratified smoke run. For the complete 31-codec and 14-domain mapping with dataset DOIs and licenses, see [`docs/VALIDATION_MATRIX.md`](VALIDATION_MATRIX.md).
