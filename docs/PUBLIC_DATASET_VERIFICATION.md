# Pixelogy Public Bio-Imaging Dataset Verification Report

> **Comprehensive `v0.2.5` 6-Pillar V&V & Ground-Truth Audit (`2026-12-31`):** **`149 / 151` executed 6-pillar checks PASS (`98.68%`)** (`4 / 6` pillars PASS; `2` honest gaps: real Olympus FluoView `REF_LSM0` tiled `.oir` returning structured `exit 3` `ExternalBridgeRequired` and default-mode Pillar 4 lossy JPEG/GIF seams on `Tree_Rings.jpg`/`leaf.jpg`/`Diatoms.jpg`; `0` crashes; `0` NaN/Inf). **`T1a` quantitative ground-truth benchmarks** (pure deterministic Rust, zero bundled deep learning) reach **`AP@0.5 = 0.8618`**, **`PQ = 0.8447`**, **`F1@0.5 = 0.9224`**, and count Pearson **$r = 0.9824$** on Broad `BBBC039v1` (`200` fields, `23,617` nuclei); **`AP@0.5 = 0.7931`** (`PQ = 0.7447`, `F1@0.5 = 0.8685`) on Broad `BBBC038v1` train fluorescence (`n = 549`); **`AP@0.5 = 0.6639`** ($r = 0.9791$) on held-out `BBBC038v1` Stage-1 test fluorescence (`n = 53`); **`AP@0.5 = 0.4907`** (`PQ = 0.4729`, `F1@0.5 = 0.6383`, $r = 0.9368$) on heterogeneous `BBBC038v1` brightfield H&E (`n = 121`, zero-ML classical baseline vs. opt-in BYO-ONNX DL); **`MAE = 4.93` percentage points** ($r = 0.9629$, `0.0%` false-100% tiles, median nuclear recall `0.750`, Ki-67+ recall `0.833`) on **DeepLIIF breast Ki-67 IHC *(RUO)*** (`451` tiles; cross-organ bladder/lung OOS `n = 91`: `MAE = 7.70 pp`, $r = 0.9573$); **`0.6962` 4-class accuracy**, **`0.8259` quadratic weighted kappa**, **`0.8252` 3+ recall**, and **`0.9402` binary 3+ accuracy** on **ADEL HER2 (`n = 418` slides, *RUO*)**; **`F1_centroid = 0.9992`** (`F1_bbox_iou50 = 0.9992`, `29/30` exact) in **`10.47 s` median wall / `10.03 s` CPU** (`1.02 GB` RAM) vs. **`38.65 s` wall / `30.82 s` CPU** (`2.92 GB` RAM) `scikit-image` on **`BBBC024` simulated 3D LZW phantoms** (`c00` `n = 30`, `T2`); and **`0 / 30` (`0.0%`) clean FPR with `100.0%` (`56/56`) recall** on zero-gutter/padded 3-panel composites, **`0 / 60` (`0.0%`) clean FPR with `94.07%` (`111/118`) recall** on multi-modality composites, **`0 / 28` (`0.0%`) clean FPR with `90.24%` (`37/41`) recall** on adversarial transforms, and **`0.0%` (`0 / 120`) lossless TIFF FPR** in the local manuscript scanner.

> **Important `T1a` vs. `T1b` Distinction:** **`T1a`** checks measure quantitative accuracy against human-annotated masks or physical standards (`BBBC039v1`, `BBBC038v1`, `DeepLIIF Ki-67`, `ADEL HER2`, `ScratchSeg`, `Contact Angle`; simulated 3D phantoms `BBBC024`/`BBBC035` are explicitly labeled **`T2`**). **`T1b`** checks (`993` V1 cohort files + `366 / 368` real cached bio-imaging codec audit + real instrument domains without object GT labels) verify native format decoding, crash-free finite numeric output, calibration honesty, and V2 RUO tags—**never conflate `T1b` execution pass rates with biological or clinical diagnostic accuracy**. All `v0.2.5` figure metrics are stored in [`docs/benchmarks/audited_benchmark_data.json`](benchmarks/audited_benchmark_data.json) and rendered by [`scripts/generate_benchmark_figures.py`](../scripts/generate_benchmark_figures.py).

- **Full 31-Codec x 14-Domain Matrix:** [`docs/VALIDATION_MATRIX.md`](VALIDATION_MATRIX.md)
- **Audited `v0.2.5` Benchmark Data & Hero Plots:** [`docs/benchmarks/audited_benchmark_data.json`](benchmarks/audited_benchmark_data.json), [`pixelogy-accuracy-benchmarks.png`](benchmarks/pixelogy-accuracy-benchmarks.png), [`pixelogy-forensics-and-speed.png`](benchmarks/pixelogy-forensics-and-speed.png)
- **Master 6-Pillar Verdict:** [`docs/benchmarks/VV_MASTER_VERDICT.json`](benchmarks/VV_MASTER_VERDICT.json) (`2026-12-31`)
- **V1 Cohort Machine Verdict:** [`docs/benchmarks/PUBLIC_VERIFICATION_VERDICT.json`](benchmarks/PUBLIC_VERIFICATION_VERDICT.json) (`v0.2.4` baseline snapshot)
- **V2 Expanded Domain Verdict:** [`docs/benchmarks/V2_PUBLIC_VERIFICATION_VERDICT.json`](benchmarks/V2_PUBLIC_VERIFICATION_VERDICT.json) (`v0.2.4` baseline snapshot)
- **Reproducible 6-Pillar Runner:** [`scripts/vv/run_all.py`](../scripts/vv/run_all.py) (and standalone [`scripts/vv/pillar3_real_datasets.py`](../scripts/vv/pillar3_real_datasets.py))
- **300-dpi Figure Generators:** [`scripts/generate_benchmark_figures.py`](../scripts/generate_benchmark_figures.py) & [`scripts/vv/plot_vv_report.py`](../scripts/vv/plot_vv_report.py)

---

## 1. Executive Summary (`v0.2.5` Hardened Release)

| Metric | Verified Result | Notes |
| :--- | :---: | :--- |
| **6-Pillar Master Verdict (`VV_MASTER_VERDICT.json`)** | **149 / 151 executed PASS (`98.68%`)** | P1 `56/56`, P2 `38/38` (`5` skip), P3 `3/4` (`1` honest `.oir` gap), P4 `43/44` (`1` honest lossy-JPEG seam gap), P5 `4/4`, P6 `5/5` (`1` uncached `.svs` skip) |
| **Real Cached Bio-Imaging Codec Audit** | **366 / 368 decoded cleanly (`99.46%`)** | `0` unexpected errors, `0` panics across 17 extensions (incl. full-res `.vsi`/`.ets`); `2` proprietary Olympus FluoView `REF_LSM0` `.oir` return structured `exit 3` (`ExternalBridgeRequired`) |
| **Strict Permissive Manifest (`datasets_manifest.json`)** | **91 datasets (`82` on disk, `73,196` cached files)** | 100% CC0 / Public Domain / CC-BY-4.0 / BSD-3-Clause / MIT; non-commercial datasets excluded |
| **V1 Core Public Cohort (`PUBLIC_VERIFICATION_VERDICT.json`)** | **993 / 993 (`100.0%`)** | 6 cached V1 collections across 5 binary formats (`tiff`, `png`, `jpeg`, `image_j_tiff`, `gif`) |
| **Panics / Crashes / NaN or Inf** | **0 / 0 / 0** | Pure Rust `#![forbid(unsafe_code)]` across all 6 pillars |
| **2D Single-Thread Serial Latency (`BBBC038` fluo, `n = 50`)** | **`100.7 ms` wall / `80.0 ms` CPU** (`21.0 MB` RAM) | `1` CPU thread (`RAYON_NUM_THREADS=1`), host `loadavg ~38` on 56-core node |
| **BBBC039v1 `T1a` Instance Segmentation (`n = 200` fields, `23,617` nuclei)** | **`AP@0.5 = 0.8618`, `PQ = 0.8447`, `F1@0.5 = 0.9224`, `F1@0.75 = 0.8704`, `AJI = 0.8555`, `Dice = 0.9622`, $r = 0.9824$** | Pure-Rust watershed, `0` blank-well FPs (`v0.2.4` baseline: `AP@0.5 = 0.8076`, `PQ = 0.7993`) |
| **BBBC038v1 Train & Test Fluorescence `T1a` (`n = 549` / `n = 53`)** | **Train `AP@0.5 = 0.7931`, `PQ = 0.7447`, `F1@0.5 = 0.8685`**<br>**Test `AP@0.5 = 0.6639`, `PQ = 0.6135`, $r = 0.9791$** | Up from `v0.2.4` (`0.7323` train / `0.5124` test) |
| **BBBC038v1 Brightfield H&E `T1a` (`n = 121`, `5,866` nuclei)** | **`AP@0.5 = 0.4907`, `PQ = 0.4729`, `F1@0.5 = 0.6383`, `AJI = 0.4879`, `Dice = 0.8187`, $r = 0.9368$** | Classical zero-ML Beer–Lambert + watershed (up from `v0.2.4` `AP@0.5 = 0.2196`); use opt-in BYO-ONNX `InstanSeg` DL for higher dense-histology precision |
| **DeepLIIF Breast Ki-67 IHC `T1a` *(RUO)* (`451` tiles, `41` base fields)** | **`MAE = 4.93 pp`, `0.0%` false-100%, nuclear recall `0.750`, Ki-67+ recall `0.833`, $r = 0.9629$** | `3.72 pp` val-66, `5.13 pp` train-385, `4.75 pp` base-41; bladder/lung OOS (`n = 91`): `MAE = 7.70 pp`, $r = 0.9573$, `0%` false-100% |
| **ADEL HER2 IHC Grading `T1a` *(RUO)* (`n = 418` slides)** | **`4-class Acc = 0.6962`, `QWK = 0.8259`, `3+ Recall = 0.8252`, `Binary 3+ Acc = 0.9402`** | Up from `0.3621` / `0.5534` / `0.0583` / `0.7674` (`291/418` exact 4-class, `85/103` 3+ recall, Spearman `rho = 0.8062`) |
| **3D Volumetric (`BBBC024` Simulated LZW Phantom `T2`, `c00` `n = 30`)** | **`F1_centroid = 0.9992`, `F1_bbox_iou50 = 0.9992`, `10.47 s` wall / `10.03 s` CPU (`1.02 GB` RAM)** | `29/30` exact stack counts; `3.7×` faster wall / `3.1×` faster CPU & `2.85×` less RAM vs. `scikit-image` (`38.65 s` wall / `30.82 s` CPU, `2.92 GB` RAM); `calibrated: false` / `voxel_size_um: null` honesty verified |
| **Manuscript Integrity Forensics (`Pillar 4` + Composite Audits)** | **`0 / 30` (`0.0%`) 3-Panel FPR (`100.0%` recall) · `0 / 60` (`0.0%`) Multi-Panel FPR (`94.07%` recall) · `0 / 28` (`0.0%`) Adversarial FPR (`90.24%` recall) · `0 / 120` Lossless TIFF FPR** | Single `696×520` panel median `6.35 s` 1-thread (vs. `68.42 s` mean/case in `v0.2.4`); covers 8 orthogonal dihedral symmetries; pass `--no-splice` for abutting composites or lossy JPEG/GIF |
| **Cross-Platform, Export Metrology & Scaling (`Pillars 5 & 6`)** | **`9 / 9` executed PASS (`1` uncached `.svs` skip)** | `63 / 63` WASM parity, `4 / 4` transpiled Python/`.ijm`, `10 / 10` export presets (`<= 0.0121 mm` scale-bar error + PLOS `7 pt` exit-4 rejection), `51` MCP tools (`104 / 104` Vitest), `7.221x` 16T speedup with 0-bit identical `manifest_sha256`, `--max-memory-mb 512` cleanly refused 4K TIFF (`exit 3`, `13.76 MB` RSS) |

![Pixelogy 2D/3D Accuracy and IHC Grading Benchmarks](benchmarks/pixelogy-accuracy-benchmarks.png)
![Pixelogy Forensics and Single-Thread CPU Speed Benchmarks](benchmarks/pixelogy-forensics-and-speed.png)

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

*Scope note on the earlier `1,088`-file V1 baseline:* Two additional V1 collections -- **OME `2016-06` OME-TIFF** (`93` files, CC-BY-4.0) and **OpenSlide Aperio `.svs`** (`2` files: `CMU-1-Small-Region.svs` and `JP2K-33003-1.svs`, CC0 1.0) -- were verified `100.0%` in the `1,088`-file `0.1.0` V1 baseline (legacy figure: [`benchmarks/public-dataset-pass-rates.png`](benchmarks/public-dataset-pass-rates.png)) and were not populated in the offline V&V cache (`PIXELOLOGY_VV_CACHE`) V1 folder during this `--skip-download` run. OME-TIFF parity on `0.2.4` is independently verified in Pillar 2 (`oracle_codec_tifffile_ome_tiff` PASS).

### 2.2 Citations & Required Attribution

- **Broad `BBBC038v1` (CC0 1.0):** Caicedo et al., *"Nucleus segmentation across imaging experiments: the 2018 Data Science Bowl,"* *Nature Methods* 16, 1247-1253 (2019), [doi:10.1038/s41592-019-0612-7](https://doi.org/10.1038/s41592-019-0612-7) | [Broad BBBC038](https://bbbc.broadinstitute.org/BBBC038).
- **Broad `BBBC039v1` (CC0 1.0):** Caicedo et al., *Cytometry Part A* (2019), [doi:10.1002/cyto.a.23863](https://doi.org/10.1002/cyto.a.23863), via the Broad Bioimage Benchmark Collection ([Ljosa, Sokolnicki & Carpenter, *Nature Methods* 9, 637 (2012)](https://doi.org/10.1038/nmeth.2083)) | [Broad BBBC039](https://bbbc.broadinstitute.org/BBBC039).
- **Broad `BBBC006`/`008`/`013`/`014`/`020`/`021`/`024`/`034`/`035` (CC0 1.0):** Broad Bioimage Benchmark Collection ([Ljosa et al., *Nature Methods* 9, 637 (2012)](https://doi.org/10.1038/nmeth.2083)).
- **OME `2016-06` OME-TIFF Samples ([CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)):** Open Microscopy Environment (OME) Consortium; Linkert et al., *J. Cell Biol.* 189(5), 777-782 (2010), [doi:10.1083/jcb.201004104](https://doi.org/10.1083/jcb.201004104).
- **NIH ImageJ Official Sample Images & DICOMs (Public Domain):** Schneider, Rasband & Eliceiri, *Nature Methods* 9, 671-675 (2012), [doi:10.1038/nmeth.2089](https://doi.org/10.1038/nmeth.2089) | [wsr.imagej.net/images](https://wsr.imagej.net/images/).
- **OpenSlide Test Suite (CC0 1.0):** Goode et al., *J. Pathol. Inform.* 4, 27 (2013), [doi:10.4103/2153-3539.119005](https://doi.org/10.4103/2153-3539.119005).
- **scikit-image H-DAB IHC (`ihc.png`, no known restrictions / BSD-3-Clause):** Center for Microscopy and Molecular Imaging (CMMI, Universite Libre de Bruxelles) via `scikit-image` (van der Walt et al., *PeerJ* 2, e453 (2014), [doi:10.7717/peerj.453](https://doi.org/10.7717/peerj.453)).
- **NiBabel Neuroimaging Test Volumes (MIT License):** Brett et al., [doi:10.5281/zenodo.591597](https://doi.org/10.5281/zenodo.591597).
- **DeepLIIF Multi-Modality Ki-67 IHC Dataset (CC-BY-4.0, external evaluation only):** Ghahremani et al., *"DeepLIIF: An online platform for quantification of clinical pathology slides,"* *Nature Machine Intelligence* 4, 401–412 (2022), [doi:10.1038/s42256-022-00471-x](https://doi.org/10.1038/s42256-022-00471-x) | [Zenodo doi:10.5281/zenodo.4751737](https://doi.org/10.5281/zenodo.4751737).
- **Zenodo CC-BY-4.0 & BSD-3-Clause Bio-Imaging Records:** Complete per-dataset DOI table across all 14 domains is maintained in [`docs/VALIDATION_MATRIX.md`](VALIDATION_MATRIX.md) and [`scripts/vv/datasets_manifest.json`](../scripts/vv/datasets_manifest.json).
- **Beer-Lambert Color Deconvolution Method:** Ruifrok & Johnston, *Anal. Quant. Cytol. Histol.* 23(4), 291-299 (2001).

See also [`NOTICE`](../NOTICE) for consolidated third-party software, font, ICC profile, and dataset attributions.

---

## 3. `T1a` Quantitative Ground-Truth Accuracy: Pixel-Level Instance, Count & Ki-67 IHC Metrics (Zero Deep Learning)

Pixelogy's classical segmentation (`segment_nuclei_watershed`: adaptive outlier-robust threshold + exact Euclidean distance transform + H-maxima watershed), brightfield H&E color deconvolution (`histology.rs`: Ruifrok & Johnston Beer-Lambert OD unmixing + anti-shattering Hematoxylin watershed), and dual-channel H+DAB Ki-67 IHC scorer (`pathology.rs`, *RUO*) were evaluated **with default parameters and zero per-image tuning** against human-annotated ground truth using **exact Hungarian IoU / centroid matching**:

### 3.1 `v0.2.5` Pixel-Level Instance & Count Metrics (`BBBC039v1` & `BBBC038v1`)

| Benchmark Subset (`T1a` Ground Truth) | Fields (`n`) | GT Nuclei | Pred Nuclei | Mean `AP@0.5` *(med)* | Mean `F1@0.5` *(med)* | Mean `F1@0.75` | Mean `PQ` *(med)* | Mean `AJI` | Binary `Dice` | Count Pearson $r$ |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Broad `BBBC039v1` (16-bit Hoechst TIFFs)** | 200 | 23,617 | 22,301 | **0.8618** *(0.8746)* | **0.9224** *(0.9331)* | **0.8704** | **0.8447** *(0.8554)* | **0.8555** | **0.9622** | **0.9824** |
| **Broad `BBBC038v1` Train (Fluorescence)** | 549 | 23,595 | 23,649 | **0.7931** *(0.8421)* | **0.8685** *(0.9143)* | **0.7147** | **0.7447** *(0.7859)* | **0.7670** | **0.9075** | **0.9187** |
| **Broad `BBBC038v1` Stage-1 Test (Fluorescence)** | 53 | 3,083 | 2,557 | **0.6639** *(0.7041)* | **0.7588** *(0.8263)* | **0.5435** | **0.6135** *(0.6296)* | **0.6325** | **0.8380** | **0.9791** |
| **Broad `BBBC038v1` Train (Brightfield H&E)** | 121 | 5,866 | 4,788 | **0.4907** *(0.4773)* | **0.6383** *(0.6462)* | **0.3263** | **0.4729** *(0.4789)* | **0.4879** | **0.8187** | **0.9368** |

*(Historical `v0.2.4` baseline snapshot: `BBBC039v1` `AP@0.5 = 0.8076`, `PQ = 0.7993`, `F1@0.5 = 0.8823`; `BBBC038v1` train fluo `AP@0.5 = 0.7323`, `PQ = 0.7019`; `BBBC038v1` test fluo `AP@0.5 = 0.5124`; `BBBC038v1` brightfield H&E `AP@0.5 = 0.2196` -> `v0.2.5` `0.4907`.)*

### 3.2 DeepLIIF Breast Cancer Ki-67 & ADEL HER2 IHC Ground-Truth Benchmarks *(RUO — Not for Clinical Diagnosis)*

Evaluated via `pixelogy-hpc v2 pathology --assay ihc --params '{"mode":"ki67"}'` (`ruo_notice` verified) across **`451` DeepLIIF breast IHC tiles** (`385` train + `66` validation; `41` unaugmented base fields) plus **`91` cross-organ bladder/lung tiles**:

| DeepLIIF Ki-67 Split *(RUO)* | Tiles (`n`) | Tile Ki-67 `MAE` (pp) | Median AE (pp) | Pearson $r$ / Spearman $\rho$ | False-`100%` Tiles | Zero-Blue Tiles | Median Object Nuclear Recall | Median Ki-67+ Object Recall |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Breast Unaugmented Base (`bc_combined_base41`)** | 41 | **4.75 pp** | **3.64 pp** | **0.9634 / 0.9737** | **0.0%** | **0.0%** | **0.774** (`0.7738`) | **0.875** (`0.8750`) |
| **Breast All Combined (`bc_combined`)** | 451 | **4.93 pp** | **3.69 pp** | **0.9629 / 0.9707** | **0.0%** | **0.0%** | **0.750** (`0.7500`) | **0.833** (`0.8333`) |
| **Breast Train (`bc_train`)** | 385 | **5.13 pp** | **3.69 pp** | **0.9627 / 0.9696** | **0.0%** | **0.0%** | **0.742** (`0.7423`) | **0.821** (`0.8205`) |
| **Breast Validation (`bc_validation`)** | 66 | **3.72 pp** | **3.31 pp** | **0.9666 / 0.9808** | **0.0%** | **0.0%** | **0.769** (`0.7686`) | **0.889** (`0.8889`) |
| **Cross-Organ Bladder & Lung OOS (`validation_bladder_lung`)** | 91 | **7.70 pp** | **2.68 pp** | **0.9573 / 0.9544** | **0.0%** | **0.0%** | **0.729** (`0.7292`) | **0.597** (`0.5966`) |

**ADEL HER2 IHC Grading (`n = 418` slides, CC-BY-4.0, *RUO*):** Upgraded from `0.3621` to **`0.6962` 4-class accuracy** (`291 / 418`), **`0.8259` quadratic weighted kappa** (up from `0.5534`), **`0.8252` 3+ recall** (`85 / 103`, up from `0.0583`), **`0.9402` binary 3+ accuracy** (up from `0.7674`), and Spearman `rho = 0.8062` (`0` non-evaluable, `0` errors, `0` NaN/Inf).

### 3.3 Additional `T1a` Ground-Truth & `T2` Simulated 3D Benchmarks

- **3D Volumetric Segmentation (`BBBC024` Simulated 3D LZW HL60 Phantoms, `T2`, `c00_highSNR` `n = 30`, `600` nuclei):** **`F1_centroid = 0.9992`**, **`F1_bbox_iou50 = 0.9992`**, `29 / 30` exact stack counts (`96.67%`), with `10`-stack 1-thread serial median **`10.47 s` wall / `10.03 s` CPU** (`1.02 GB` peak RSS) vs. **`38.65 s` wall / `30.82 s` CPU** (`2.92 GB` RAM) for `scikit-image` (`3.7×` faster wall / `3.1×` faster CPU, `2.85×` lower RAM), while strictly emitting `"calibrated": false`, `"voxel_size_um": null`, and zero fabricated physical fields on missing-Z stacks (`BBBC024`, `BBBC035`, `mitosis.tif`). Note: **`BBBC024` (`129` Z) and `BBBC035` (`59` Z) are simulated 3D phantoms (`T2`)**, whereas **`BBBC034` (`52` Z hiPSC) and NIH ImageJ `confocal-series.tif` (`25` Z, peak RSS `120.19 MB`) are real wet-lab confocal Z-stacks (`T1b`)**.
- **Sessile-Drop Contact Angle (`zenodo_contact_angle_gt_25303637`, `T1a`, CC-BY-4.0, `n = 20` GT images):** **MAE = `3.492 deg`**, **median error = `0.901 deg`**, **Pearson `r = 0.995`**, **Spearman `rho = 0.991`**, median latency `33.95 ms` (`max_err_deg = 23.251` on an extreme wetting outlier).
- **Scratch Wound Assay (`zenodo_scratchseg_24416065`, `T1a`, CC-BY-4.0, `n = 12` GT masks):** **mean wound IoU = `0.3581`**, **median IoU = `0.4385`**, **wound area Pearson `r = 0.7736`** (uncalibrated default texture threshold; per-frame lossless binary wound mask PNG export via `--mask-out-prefix` verified on real `2048×2048` ScratchSeg frames).
- **Brightfield Beer-Lambert OD Reconstruction (`n = 137` brightfield images in Stage B):** median OD RMSE = **`0.02`**, `p95` OD RMSE = **`0.11`**.

### 3.4 Honest Methodological Notes & Known Limits

- **BBBC039 development-cohort disclosure:** Quantitative tuning of sparse bright-debris quantile clamping (`p99.5`/`p99.0` outlier guard strictly during threshold estimation, never mutating pixel values) and 2D watershed seed separation used `BBBC039v1` and `BBBC038v1` Stage-1 train during error analysis; held-out `BBBC038v1` Stage-1 test fluorescence (`n = 53`: `AP@0.5 = 0.6639`, count `r = 0.9791`) is reported alongside them as an untouched fluorescence check.
- **BBBC038 Brightfield H&E (`AP@0.5 = 0.4907`, `PQ = 0.4729`, `r = 0.9368`) — classical zero-ML vs. opt-in BYO-ONNX DL:** BBBC038's brightfield split mixes H&E pathology, purple Giemsa smears, low-contrast unstained phase/DIC, and dense overlapping biopsies under a single default stain matrix. `AP@0.5 = 0.4907` represents a deterministic zero-ML baseline without bundled weights; for higher instance segmentation precision on dense or heterogeneous histology, run opt-in local **BYO-ONNX** deep learning (`instanseg-2d-brightfield-nuclei-onnx` via `tract-onnx`, see [`BYO_ONNX_EXPORT_GUIDE.md`](BYO_ONNX_EXPORT_GUIDE.md)) or supply an external nuclear label mask via `--mask` to `v2 pathology --assay ihc`.
- **Measured real-world performance & assay caveats:** (1) Full 10-channel `356 MB` float32 Akoya Vectra QPTIFF decoding takes `16.8–24.0 s` (`median 20.84 s`) per file; (2) FLIM phasor analysis on raw `Fluorescein.tif` requires an IRF reference file (uncalibrated raw phasor wraps `mean_g = -0.063`, `mean_tau_phi_ns = 87.3 ns`, whereas IRF-calibrated `4.0 ns` reference and post-peak TCSPC decay fit both recover `~4.0 ns`); (3) Smart Wand seeded inside confluent tissue parenchyma lacking an enclosing edge barrier (`Ki67_5.jpg`) flood-fills `96.7%` of the frame (`5/6` other tissue and fluorescence cases bounded cleanly); (4) Pillar 4 lossy-JPEG negative-control evaluation excludes NIH `Cell_Colony2.jpg` and `particles.gif` (genuine tiled/repeating patterns), and `Tree_Rings.jpg`, `leaf.jpg`, and `Diatoms.jpg` still trigger default-mode seams (`0` seams when passing `--no-splice`).
- **Audit completion & `T1b` scope:** The `993 / 993` `pixelogy-hpc audit` figure reports **crash-free completion (including expected exit-4 integrity flags)** on uncalibrated or saturated public files, and `T1b` checks in Section 4 measure real-file decoding, finite numeric output, and V2 RUO tags—never clinical diagnostic accuracy.

---

## 4. Expanded 14-Domain Benchmarks, Codecs & BYO-ONNX (`V2_PUBLIC_VERIFICATION_VERDICT.json`)

In `v0.2.4`, Pillar 3 Stage C + Stage D evaluated **69 executed real-world benchmarks** across **14 bio-imaging domains** (plus **21 uncached datasets** transparently reported as `SKIPPED_NETWORK`) and **BYO-ONNX inference parity**:

| Category | Executed Benchmarks | Passed | Honest Status & Headline Metrics |
| :--- | :---: | :---: | :--- |
| **Proprietary & Multi-Vendor Codecs (`codecs_io`)** | 14 *(+4 skip)* | **13 / 14** | **PASS**: 5 Zeiss `.czi` records (`14` files, `czi_xml`), 2 Nikon `.nd2` records (`6` files), Zeiss `.lsm` (`3` files), Olympus `.vsi` (`1` file), Akoya Vectra `.qptiff` (`3` files), NIH DICOM (`3` files), NiBabel NIfTI (`3` files), OME-Zarr v0.4 HCS plate (`1` plate root). **Honest FAIL (1)**: `codec_zenodo_oir_16598994` (`Fibre_0001.oir`, `poussiere-test.oir`) -- real FluoView `REF_LSM0` tiled `.oir` returns structured `exit 3` (`ExternalBridgeRequired`) recommending 16-bit OME-TIFF export or `bioformats2raw`. |
| **3D Volumetric (`C_3d_volumetric`)** | 8 *(+2 skip)* | **8 / 8** | 3D `objects3d` + `deconv` PASS across **simulated 3D HL60 phantoms (`T2`: `bbbc024` `129` Z at `F1_centroid = 0.9992` in `10.47 s` wall / `10.03 s` CPU & `1.02 GB` RAM vs. `38.65 s` wall / `30.82 s` CPU & `2.92 GB` RAM `scikit-image`; `bbbc035` `59` Z)** and **real wet-lab confocal stacks (`T1b`: `bbbc034` hiPSC `52` Z, NIH `confocal-series.tif` `25` Z)** |
| **Fluorescence & Cell Assays (`B`, `G`)** | 13 *(+4 skip)* | **13 / 13** | `bbbc006`/`013`/`014`/`020`/`021` (including `8` real Windows `.bmp` files), ScratchSeg GT (`r = 0.7736`), HaCaT scratch, TrackMate T-cell & flow, Spotiflow FISH *(RUO)*, FRAP `.lsm`, and Comet assays |
| **Pathology & Pathology AI *(RUO)* (`D`, `E`)** | 7 *(+1 skip)* | **7 / 7** | HER2, TNBC PD-L1/Ki-67, TumorQuant IHC, Kidney stains, Masson's trichrome, and Multi-scanner `similar-tissue` + `smart-wand` + `tumor-margin-bands`; **100% RUO notices verified** |
| **Microbiology (`H_microbio`) & EM (`I_em`)** | 12 *(+2 skip)* | **12 / 12** | Agar colonies, PlaqueJ, Viral plaques (`9006 x 8301`), Neubauer hemocytometer, Transwell, ELISPOT, AxonPath TEM (`8192 x 6144`), FIB-SEM FFT d-spacing, TEM nanoparticles |
| **Physiology (`J`), Preclinical *(RUO)* (`K`), MolBio (`A`), Biophysics (`L`)** | 15 *(+8 skip)* | **15 / 15** | Contact-angle GT (`MAE = 3.492 deg`, `r = 0.995`), hiPSC-CM beat `.avi` (`59` frames), Golgi spines, Plant roots, Microfluidic droplets, Micro-CT bone (`40` NIfTI slices, RUO), Bioluminescence IVIS *(RUO)*, Western blots, EMSA, FLUTE FLIM *(raw uncalibrated phasor note in [`VALIDATION_MATRIX.md`](VALIDATION_MATRIX.md))*, SMLM stacks |
| **BYO-ONNX (`Stage D`)** | 1 *(+2 skip)* | **1 / 1** | `spotiflow-2d-synth-complex-onnx`: **`max_mean_abs_diff = 0.0` vs Python `onnxruntime`**, `8 / 8` stratified images PASS (`675.01 ms`); `2` InstanSeg models cleanly marked `SKIPPED_EXPORT_UNAVAILABLE` (require user-supplied `.pt` checkpoint) |

![Pixelogy Real-World Public Bio-Imaging Benchmarks](benchmarks/vv_real_assay_benchmarks.png)

---

## 5. Differential Oracles, Forensics & HPC Scaling (`Pillars 2, 4, 5, 6`)

- **Pillar 2 -- Independent Reference Oracles (`38 / 38` executed PASS, `5` skipped uncached):** Zero-tolerance/strict-tolerance parity across `23` codec oracles (`tifffile`, `czifile`, `nd2`, `pydicom`, `nibabel`, `zarr`, `openslide`, `roifile`, `shapely`) and `15` algorithm oracles (`scipy`, `scikit-image`, `scikit-learn`).
- **Pillar 4 + Composite Forensics (`43 / 44` Pillar 4 PASS):** `11 / 11` calibration honesty checks, `9 / 9` degenerate edge cases, `22` codec magic families fuzzed with `0` panics, `15 / 15` Reviewer #2 rule checks, **`0.0%` Pillar 4 lossless negative-control FPR (`0 / 120` unmodified `BBBC039v1` 16-bit TIFFs)**, **`0 / 30` (`0.0%`) clean FPR and `100.0%` (`56 / 56`) duplicate recall** on zero-gutter (`0 px`) and padded (`6 px`) 3-panel composites, **`0 / 60` (`0.0%`) clean multi-modality FPR and `94.07%` (`111 / 118`) recall**, **`0 / 28` (`0.0%`) clean adversarial FPR and `90.24%` (`37 / 41`) recall**, and `1` honest lossy-JPEG/GIF seam FAIL (`forensics_negative_control_lossy_fpr` after excluding NIH `Cell_Colony2.jpg` & `particles.gif`: `15` default-mode seams on `Tree_Rings`/`leaf`/`Diatoms`, `0` seams with `--no-splice`). Scope note: `scan-manuscript` supports both folders of separate panels and single multi-panel composite images (pass `--no-splice` for abutting non-blot composites and lossy JPEG/GIF) across all 8 orthogonal dihedral symmetries, **not arbitrary non-$90^\circ$ free-angle rotations**.
- **Pillar 5 -- Cross-Platform Parity, Export Metrology & MCP (`4 / 4` PASS):** `63 / 63` Native-WASM parity tests (`25 / 25` files), `4 / 4` transpiled Python & `.ijm` recipes, `10 / 10` publication export presets (SVG, zero-JPEG PDF, PLOS-PACE 8-bit LZW TIFF with sRGB ICC profile, max scale-bar error `0.0121 mm < 0.02 mm`, PLOS `fontPt: 7.0` exit-4 rejection verified, 100% SHA-256 manifest match), and `51` MCP tools across 3 privacy tiers + plugin sandbox (`104 / 104` Vitest).
- **Pillar 6 -- Multi-Core Rayon Scaling & Memory Bounds (`5 / 5` executed PASS, `1` uncached `.svs` skip):** On `100` fluorescence public images (`1, 2, 4, 8, 16` threads), `100/100` succeed with **`7.221x` speedup** and **0-bit identical `manifest_sha256`** across every thread count; `--max-memory-mb 512` cleanly refuses 4K u16 TIFF (`exit 3`, peak RSS `13.76 MB` vs `893.12 MB` unconstrained); `--max-memory-mb 16` enforces cleanly (`exit 3`, peak RSS `13.86 MB`, `0` panics); 3D `confocal-series.tif` peak RSS `120.19 MB`.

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
