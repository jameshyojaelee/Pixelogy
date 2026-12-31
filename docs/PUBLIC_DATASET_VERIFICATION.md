# Pixelogy Public Bio-Imaging Dataset Verification Report

> **Comprehensive `v0.2.4` 6-Pillar V&V & Ground-Truth Audit (`2026-12-31`):** **`149 / 151` executed 6-pillar checks PASS (`98.68%`)** (`4 / 6` pillars PASS; `2` honest gaps: real Olympus FluoView `REF_LSM0` tiled `.oir` returning structured `exit 3` `ExternalBridgeRequired` and default-mode Pillar 4 lossy JPEG/GIF seams on `Tree_Rings.jpg`/`leaf.jpg`/`Diatoms.jpg`; `0` crashes; `0` NaN/Inf). **`T1a` quantitative ground-truth benchmarks** (pure deterministic Rust, zero bundled deep learning) reach **`AP@0.5 = 0.8618`**, **`PQ = 0.8447`**, **`F1@0.5 = 0.9224`**, and count Pearson **$r = 0.9824$** on Broad `BBBC039v1` (`200` fields, `23,617` nuclei); **`AP@0.5 = 0.7931`** (`PQ = 0.7447`, `F1@0.5 = 0.8685`) on Broad `BBBC038v1` train fluorescence (`n = 549`); **`AP@0.5 = 0.6639`** ($r = 0.9791$) on held-out `BBBC038v1` Stage-1 test fluorescence (`n = 53`); **`AP@0.5 = 0.4907`** (`PQ = 0.4729`, `F1@0.5 = 0.6383`, $r = 0.9368$) on heterogeneous `BBBC038v1` brightfield H&E (`n = 121`, zero-ML classical baseline vs. opt-in BYO-ONNX DL); **`MAE = 4.93` percentage points** ($r = 0.9629$, `0.0%` false-100% tiles, median nuclear recall `0.750`, Ki-67+ recall `0.833`) on **DeepLIIF breast Ki-67 IHC *(RUO)*** (`451` tiles; cross-organ bladder/lung OOS `n = 91`: `MAE = 7.70 pp`, median AE `2.68 pp`, $r = 0.9573$); **`0.6962` 4-class accuracy**, **`0.8259` quadratic weighted kappa**, **`0.8252` 3+ recall**, and **`0.9402` binary 3+ accuracy** on **ADEL HER2 (`n = 418` slides, *RUO*)**; **`F1_centroid = 0.9992`** (`F1_bbox_iou50 = 0.9992`, `29/30` exact) in **`8.28 s` median wall / `8.25 s` CPU** (`1.02 GB` RAM) vs. **`20.94 s`** (`2.92 GB` RAM) `scikit-image + scipy` and **`62.67 s`** (`2.17 GB` RAM) `SimpleITK 2.6.0` on **`BBBC024` simulated 3D LZW phantoms** (`c00` `n = 30`, `T2`); and **`0 / 238` (`0.0%`) clean FPR with `94.88%` (`204/215`) positive recall** across all four local manuscript forensics cohorts (`0 / 30` 3-panel, `0 / 60` multi-panel, `0 / 28` adversarial, `0 / 120` lossless TIFF).

> **Important `T1a` vs. `T1b` Distinction:** **`T1a`** checks measure quantitative accuracy against human-annotated masks or physical standards (`BBBC039v1`, `BBBC038v1`, `DeepLIIF Ki-67`, `ADEL HER2`, `ScratchSeg`, `Contact Angle`; simulated 3D phantoms `BBBC024`/`BBBC035` are explicitly labeled **`T2`**). **`T1b`** checks (`993` V1 cohort files + `366 / 368` real cached bio-imaging codec audit + real instrument domains without object GT labels) verify native format decoding, crash-free finite numeric output, calibration honesty, and V2 RUO tags—**never conflate `T1b` execution pass rates with biological or clinical diagnostic accuracy**. All matched competitor figure metrics are stored in [`docs/benchmarks/audited_benchmark_data.json`](benchmarks/audited_benchmark_data.json) and rendered by [`scripts/generate_benchmark_figures.py`](../scripts/generate_benchmark_figures.py).

- **Full 31-Codec x 14-Domain Matrix:** [`docs/VALIDATION_MATRIX.md`](VALIDATION_MATRIX.md)
- **Audited `v0.2.4` Competitor Benchmark Data & Hero Plots:** [`docs/benchmarks/audited_benchmark_data.json`](benchmarks/audited_benchmark_data.json), [`pixelogy-accuracy-benchmarks.png`](benchmarks/pixelogy-accuracy-benchmarks.png), [`pixelogy-forensics-and-speed.png`](benchmarks/pixelogy-forensics-and-speed.png)
- **Master 6-Pillar Verdict:** [`docs/benchmarks/VV_MASTER_VERDICT.json`](benchmarks/VV_MASTER_VERDICT.json) (`2026-12-31`)
- **V1 Cohort Machine Verdict:** [`docs/benchmarks/PUBLIC_VERIFICATION_VERDICT.json`](benchmarks/PUBLIC_VERIFICATION_VERDICT.json)
- **V2 Expanded Domain Verdict:** [`docs/benchmarks/V2_PUBLIC_VERIFICATION_VERDICT.json`](benchmarks/V2_PUBLIC_VERIFICATION_VERDICT.json)
- **Reproducible 6-Pillar Runner:** [`scripts/vv/run_all.py`](../scripts/vv/run_all.py) (and standalone [`scripts/vv/pillar3_real_datasets.py`](../scripts/vv/pillar3_real_datasets.py))
- **300-dpi Figure Generators:** [`scripts/generate_benchmark_figures.py`](../scripts/generate_benchmark_figures.py) & [`scripts/vv/plot_vv_report.py`](../scripts/vv/plot_vv_report.py)

---

## 1. Executive Summary (`pixelogy-hpc 0.2.4`)

| Metric | Verified Result | Notes |
| :--- | :---: | :--- |
| **6-Pillar Master Verdict (`VV_MASTER_VERDICT.json`)** | **149 / 151 executed PASS (`98.68%`)** | P1 `56/56`, P2 `38/38` (`5` skip), P3 `3/4` (`1` honest `.oir` gap), P4 `43/44` (`1` honest lossy-JPEG seam gap), P5 `4/4`, P6 `5/5` (`1` uncached `.svs` skip) |
| **Real Cached Bio-Imaging Codec Audit** | **366 / 368 decoded cleanly (`99.46%`)** | `0` unexpected errors, `0` panics across 17 extensions (incl. full-res `.vsi`/`.ets`); `2` proprietary Olympus FluoView `REF_LSM0` `.oir` return structured `exit 3` (`ExternalBridgeRequired`) |
| **Strict Permissive Manifest (`datasets_manifest.json`)** | **91 datasets (`82` on disk, `73,196` cached files)** | 100% CC0 / Public Domain / CC-BY-4.0 / BSD-3-Clause / MIT; non-commercial datasets excluded |
| **V1 Core Public Cohort (`PUBLIC_VERIFICATION_VERDICT.json`)** | **993 / 993 (`100.0%`)** | 6 cached V1 collections across 5 binary formats (`tiff`, `png`, `jpeg`, `image_j_tiff`, `gif`) |
| **Panics / Crashes / NaN or Inf** | **0 / 0 / 0** | Pure Rust `#![forbid(unsafe_code)]` across all 6 pillars |
| **2D Single-Thread Serial Latency (`BBBC038` fluo, `n = 20` / `n = 50`)** | **`62 ms` (`n=20`) / `69 ms` (`n=50`)** (`0.10 GB` peak RSS) | Linux x86_64 CPU (`1` thread); matched `n=20` vs. StarDist `357 ms` (`1.00 GB`), Cellpose `cyto3` `13,429 ms` (`2.26 GB`), scikit-image `25 ms` (`0.21 GB`) |
| **BBBC039v1 `T1a` Instance Segmentation (`n = 200` fields, `23,617` nuclei)** | **`AP@0.5 = 0.8618`, `PQ = 0.8447`, `F1@0.5 = 0.9224`, `F1@0.75 = 0.8704`, `AJI = 0.8555`, `Dice = 0.9622`, $r = 0.9824$** | Pure-Rust watershed, `0` blank-well FPs (vs. `scikit-image` `0.6436` / `379` FPs, `StarDist 0.9.2` `0.9034` / `1` FP, `Cellpose 3.1.1.3` `0.9235` / `0` FPs) |
| **BBBC038v1 Train & Test Fluorescence `T1a` (`n = 549` / `n = 53`)** | **Train `AP@0.5 = 0.7931`, `PQ = 0.7447`, `F1@0.5 = 0.8685`**<br>**Test `AP@0.5 = 0.6639`, `PQ = 0.6135`, $r = 0.9791$** | Matched vs. `scikit-image` (`0.6713` / `0.5295`), `StarDist` (`0.8482` / `0.7766`), `Cellpose cyto3` (`0.8604` / `0.7912`) |
| **BBBC038v1 Brightfield H&E `T1a` (`n = 121`, `5,866` nuclei)** | **`AP@0.5 = 0.4907`, `PQ = 0.4729`, `F1@0.5 = 0.6383`, `AJI = 0.4879`, `Dice = 0.8187`, $r = 0.9368$** | Classical zero-ML Beer–Lambert + watershed (vs. `scikit-image` `0.3264`, `StarDist H&E` `0.4827`, `Cellpose cyto3` `0.7758`); use opt-in BYO-ONNX DL for higher dense-histology precision |
| **DeepLIIF Breast Ki-67 IHC `T1a` *(RUO)* (`451` tiles, `41` base fields)** | **`MAE = 4.93 pp`, `0.0%` false-100%, nuclear recall `0.750`, Ki-67+ recall `0.833`, $r = 0.9629$** | `3.72 pp` val-66, `5.13 pp` train-385, `4.75 pp` base-41 (vs. `QuPath 0.5.1` `19.51` / `21.32 pp`, `StarDist+DAB` `23.70 pp`); bladder/lung OOS (`n = 91`): `MAE = 7.70 pp` (median AE `2.68 pp`) vs. `QuPath OD sum` `6.36 pp` (median AE `3.64 pp`) |
| **ADEL HER2 IHC Grading `T1a` *(RUO)* (`n = 418` slides)** | **`4-class Acc = 0.6962`, `QWK = 0.8259`, `3+ Recall = 0.8252`, `Binary 3+ Acc = 0.9402`** | `291/418` exact 4-class, `85/103` 3+ recall, Spearman `rho = 0.8062`, `0` non-evaluable, `0` NaN/Inf |
| **3D Volumetric (`BBBC024` Simulated LZW Phantom `T2`, `c00` `n = 30`)** | **`F1_centroid = 0.9992`, `F1_bbox_iou50 = 0.9992`, `8.28 s` wall / `8.25 s` CPU (`1.02 GB` RAM)** | `29/30` exact stack counts; `2.5×` faster & `2.85×` less RAM vs. `scikit-image + scipy` (`20.94 s`, `2.92 GB`, `F1 0.974`, `7/30` exact) and `7.6×` faster & `2.1×` less RAM vs. `SimpleITK 2.6.0` (`62.67 s`, `2.17 GB`, `F1 1.000`, `30/30` exact) |
| **Manuscript Integrity Forensics (`Pillar 4` + Composite Audits)** | **`0 / 238` (`0.0%`) clean FPR · `204 / 215` (`94.88%`) positive recall** | Fixed-threshold head-to-head vs. `pHash 5.0.3` (`2.5%` FPR / `58.1%` recall), `OpenCV ORB+RANSAC` (`2.9%` / `51.6%`), `skimage SSIM` (`3.8%` / `54.0%`); covers 8 orthogonal dihedral symmetries; pass `--no-splice` for abutting composites or lossy JPEG/GIF |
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

### 3.1 Pixel-Level Instance & Count Metrics (`BBBC039v1` & `BBBC038v1`, `pixelogy-hpc 0.2.4`)

| Benchmark Subset (`T1a` Ground Truth) | Fields (`n`) | GT Nuclei | Pred Nuclei | Mean `AP@0.5` *(med)* | Mean `F1@0.5` *(med)* | Mean `F1@0.75` | Mean `PQ` *(med)* | Mean `AJI` | Binary `Dice` | Count Pearson $r$ |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Broad `BBBC039v1` (16-bit Hoechst TIFFs)** | 200 | 23,617 | 22,301 | **0.8618** *(0.8746)* | **0.9224** *(0.9331)* | **0.8704** | **0.8447** *(0.8554)* | **0.8555** | **0.9622** | **0.9824** |
| **Broad `BBBC038v1` Train (Fluorescence)** | 549 | 23,595 | 23,649 | **0.7931** *(0.8421)* | **0.8685** *(0.9143)* | **0.7147** | **0.7447** *(0.7859)* | **0.7670** | **0.9075** | **0.9187** |
| **Broad `BBBC038v1` Stage-1 Test (Fluorescence)** | 53 | 3,083 | 2,557 | **0.6639** *(0.7041)* | **0.7588** *(0.8263)* | **0.5435** | **0.6135** *(0.6296)* | **0.6325** | **0.8380** | **0.9791** |
| **Broad `BBBC038v1` Train (Brightfield H&E)** | 121 | 5,866 | 4,788 | **0.4907** *(0.4773)* | **0.6383** *(0.6462)* | **0.3263** | **0.4729** *(0.4789)* | **0.4879** | **0.8187** | **0.9368** |

### 3.2 DeepLIIF Breast Cancer Ki-67 & ADEL HER2 IHC Ground-Truth Benchmarks *(RUO — Not for Clinical Diagnosis)*

Evaluated via `pixelogy-hpc v2 pathology --assay ihc --params '{"mode":"ki67"}'` (`ruo_notice` verified) across **`451` DeepLIIF breast IHC tiles** (`385` train + `66` validation; `41` unaugmented base fields) plus **`91` cross-organ bladder/lung tiles**:

| DeepLIIF Ki-67 Split *(RUO)* | Tiles (`n`) | Tile Ki-67 `MAE` (pp) | Median AE (pp) | Pearson $r$ / Spearman $\rho$ | False-`100%` Tiles | Zero-Blue Tiles | Median Object Nuclear Recall | Median Ki-67+ Object Recall |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Breast Unaugmented Base (`bc_combined_base41`)** | 41 | **4.75 pp** | **3.64 pp** | **0.9634 / 0.9737** | **0.0%** | **0.0%** | **0.774** (`0.7738`) | **0.875** (`0.8750`) |
| **Breast All Combined (`bc_combined`)** | 451 | **4.93 pp** | **3.69 pp** | **0.9629 / 0.9707** | **0.0%** | **0.0%** | **0.750** (`0.7500`) | **0.833** (`0.8333`) |
| **Breast Train (`bc_train`)** | 385 | **5.13 pp** | **3.69 pp** | **0.9627 / 0.9696** | **0.0%** | **0.0%** | **0.742** (`0.7423`) | **0.821** (`0.8205`) |
| **Breast Validation (`bc_validation`)** | 66 | **3.72 pp** | **3.31 pp** | **0.9666 / 0.9808** | **0.0%** | **0.0%** | **0.769** (`0.7686`) | **0.889** (`0.8889`) |
| **Cross-Organ Bladder & Lung OOS (`validation_bladder_lung`)** | 91 | **7.70 pp** | **2.68 pp** | **0.9573 / 0.9544** | **0.0%** | **0.0%** | **0.729** (`0.7292`) | **0.597** (`0.5966`) |

**ADEL HER2 IHC Grading (`n = 418` slides, CC-BY-4.0, *RUO*):** **`0.6962` 4-class accuracy** (`291 / 418`), **`0.8259` quadratic weighted kappa**, **`0.8252` 3+ recall** (`85 / 103`), **`0.9402` binary 3+ accuracy**, and Spearman `rho = 0.8062` (`0` non-evaluable, `0` errors, `0` NaN/Inf).

### 3.3 Additional `T1a` Ground-Truth & `T2` Simulated 3D Benchmarks

- **3D Volumetric Segmentation (`BBBC024` Simulated 3D LZW HL60 Phantoms, `T2`, `c00_highSNR` `n = 30`, `600` nuclei):** **`F1_centroid = 0.9992`**, **`F1_bbox_iou50 = 0.9992`**, `29 / 30` exact stack counts (`96.67%`), with `10`-stack 1-thread serial median **`8.28 s` wall / `8.25 s` CPU** (`1.02 GB` peak RSS) vs. **`20.94 s` wall / `20.92 s` CPU** (`2.92 GB` RAM, `F1 0.9740`, `7/30` exact) for `scikit-image 0.26.0 + scipy 1.17.1` (`2.5×` faster, `2.85×` lower RAM) and **`62.67 s` wall / `62.62 s` CPU** (`2.17 GB` RAM, `F1 1.0000`, `30/30` exact) for `SimpleITK 2.6.0` (`7.6×` faster, `2.1×` lower RAM), while strictly emitting `"calibrated": false`, `"voxel_size_um": null`, and zero fabricated physical fields on missing-Z stacks (`BBBC024`, `BBBC035`, `mitosis.tif`). Note: **`BBBC024` (`129` Z) and `BBBC035` (`59` Z) are simulated 3D phantoms (`T2`)**, whereas **`BBBC034` (`52` Z hiPSC) and NIH ImageJ `confocal-series.tif` (`25` Z, peak RSS `120.19 MB`) are real wet-lab confocal Z-stacks (`T1b`)**.
- **Sessile-Drop Contact Angle (`zenodo_contact_angle_gt_25303637`, `T1a`, CC-BY-4.0, `n = 20` GT images):** **MAE = `3.492 deg`**, **median error = `0.901 deg`**, **Pearson `r = 0.995`**, **Spearman `rho = 0.991`**, median latency `33.95 ms` (`max_err_deg = 23.251` on an extreme wetting outlier).
- **Scratch Wound Assay (`zenodo_scratchseg_24416065`, `T1a`, CC-BY-4.0, `n = 12` GT masks):** **mean wound IoU = `0.3581`**, **median IoU = `0.4385`**, **wound area Pearson `r = 0.7736`** (uncalibrated default texture threshold; per-frame lossless binary wound mask PNG export via `--mask-out-prefix` verified on real `2048×2048` ScratchSeg frames).
- **Brightfield Beer-Lambert OD Reconstruction (`n = 137` brightfield images in Stage B):** median OD RMSE = **`0.02`**, `p95` OD RMSE = **`0.11`**.

### 3.4 Matched Head-to-Head Competitor Comparison (`Linux x86_64 CPU, 1 Thread`)

All competitor comparisons below were executed locally on identical public cohorts with 1 CPU thread (`RAYON_NUM_THREADS=1` / `OMP_NUM_THREADS=1` / `OPENBLAS_NUM_THREADS=1` / `TF_NUM_INTRAOP_THREADS=1` / `TORCH_NUM_THREADS=1`) and zero borrowed external literature values. Structured raw data live in [`docs/benchmarks/audited_benchmark_data.json`](benchmarks/audited_benchmark_data.json).

#### 2D Nuclear Segmentation (`923` Public Images, `1 CPU Thread`)

| Method (Version) | `1T ms/img` (`n=20` / `n=50`) | Peak RAM | `BBBC039` (`n=200`) `AP@0.5` | `038` Train Fluo (`n=549`) `AP@0.5` | `038` Test Fluo (`n=53`) `AP@0.5` | `038` H&E (`n=121`) `AP@0.5` | Blank-Well FPs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pixelogy (`0.2.4`, zero ML)** | **62 ms** / 69 ms | **0.10 GB** | 0.8618 | 0.7931 | 0.6639 | 0.4907 | **0** |
| **StarDist (`0.9.2`, TF 2.15.1)** | 357 ms / 273 ms | 1.00 GB | 0.9034 | 0.8482 | 0.7766 | 0.4827 | 1 |
| **Cellpose (`3.1.1.3`, `cyto3`)** | 13,429 ms / — | 2.26 GB | **0.9235** | **0.8604** | **0.7912** | **0.7758** | **0** |
| **scikit-image (`0.26.0`)** | **25 ms** / 19 ms | 0.21 GB | 0.6436 | 0.6713 | 0.5295 | 0.3264 | 379 |

*Honest notes:* Deep-learning models (`Cellpose 3.1.1.3 cyto3` and `StarDist 0.9.2`) lead fluorescence `AP@0.5`, and `Cellpose` leads brightfield `BBBC038 H&E` (`0.7758` vs. Pixelogy's zero-ML `0.4907`), while Pixelogy delivers `5.8×`–`216×` faster 1-thread CPU latency (`n=20`), `10×`–`22.6×` lower peak RAM, and `0` blank-well false positives without bundled weights. *Cellpose 4.3 (`cpsam_v2`, ViT-L SAM) CPU probe:* On an x86_64 Broadwell CPU without GPU or AVX-512 BF16, default `use_bfloat16=True` stalled `>286 s` on a `256×256` image and `use_bfloat16=False` took `67.38 s` (`256×256`) / `66.39 s` (`360×360`) per image on 1 thread; full 923-image CPU evaluation therefore used `Cellpose 3.1.1.3 (cyto3)`.

#### Ki-67 IHC Quantification (`DeepLIIF`, *RUO*, Unmasked Defaults, `1 CPU Thread`)

| Method (Version) | Breast `n=451` MAE (pp) | Breast `r` | Bladder/Lung `n=91` MAE (pp) | Bladder/Lung Median AE (pp) | `1T ms/tile` (`n=50`) | Peak RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pixelogy (`0.2.4`, fresh CLI/tile)** | **4.93** | **0.9629** | 7.70 | **2.68** | 259 ms | **56 MB** |
| **QuPath (`0.5.1`, Hematoxylin OD)** | 19.51 | 0.9261 | 8.57 | 6.22 | 345 ms *(512 E2E)* | 1.54 GB |
| **QuPath (`0.5.1`, OD sum)** | 21.32 | 0.9084 | **6.36** | 3.64 | 410 ms *(546 E2E)* | 1.58 GB |
| **StarDist (`0.9.2` H&E + DAB)** | 23.70 | 0.9037 | 7.09 | 3.93 | 747 ms *(860 E2E)* | 826 MB |
| **scikit-image (`0.25.2`, Hematox.)** | 58.57 | 0.4197 | 7.05 | 5.06 | **74 ms** *(97 E2E)* | 129 MB |
| **scikit-image (`0.25.2`, OD sum)** | 70.08 | 0.1170 | 9.28 | 5.85 | 81 ms *(94 E2E)* | 127 MB |

*Honest note:* On cross-organ Bladder/Lung (`n = 91`), `QuPath 0.5.1 (OD sum)` achieves lower mean absolute error (`6.36 pp` vs. Pixelogy `7.70 pp`), while Pixelogy achieves the lowest median AE (`2.68 pp` vs. `3.64 pp`) and lowest peak RAM (`56 MB` vs. `1.58 GB`). Pixelogy timing includes a fresh CLI process launch per tile; competitor medians are warm single-process steady-state times (end-to-end averages shown in parentheses).

#### 3D Volumetric Segmentation (`BBBC024` `c00_highSNR`, `58.8M` Voxels LZW, `1 CPU Thread`)

| Method (Version) | `1T` Wall Median (`n=10`) | Relative Speed | Peak RAM | Centroid `F1` (`n=30`) | Exact Count Stacks |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Pixelogy (`0.2.4`)** | **8.28 s** | **1.0×** | **1.02 GB** | 0.9992 | 29 / 30 |
| **scikit-image (`0.26.0`) + scipy (`1.17.1`)** | 20.94 s | 2.5× slower | 2.92 GB | 0.9740 | 7 / 30 |
| **SimpleITK (`2.6.0`)** | 62.67 s | 7.6× slower | 2.17 GB | **1.0000** | **30 / 30** |

#### Local Manuscript Forensics (`238` Clean + `215` Manipulated Figures, Fixed Zero-Leakage Thresholds)

| Method (Version & Operating Point) | Clean-Figure FPR (`n=238`) | Positive Recall (`n=215`) | Blot-Splice Recall (`n=12`) |
| :--- | :---: | :---: | :---: |
| **Pixelogy (`0.2.4`)** | **0.0% (0 / 238)** | **94.9% (204 / 215)** | **12 / 12 (100%)** |
| **pHash (`imagehash 5.0.3`, `d <= 8`)** | 2.5% (6 / 238) | 58.1% (125 / 215) | 0 / 12 *(no splice detector)* |
| **OpenCV ORB+RANSAC (`5.1.0.95`, `inliers >= 12`)** | 2.9% (7 / 238) | 51.6% (111 / 215) | 0 / 12 *(no splice detector)* |
| **scikit-image SSIM (`0.26.0`, `>= 0.90`)** | 3.8% (9 / 238) | 54.0% (116 / 215)\* | 4 / 12\* *(incidental flat-bg hits)* |

*\*SSIM measures whole-panel structural similarity and lacks a splice-seam detector (`0/12` structural capability); its 4 raw hits are incidental high flat-background collisions mirroring its clean-blot false positives.*

#### Single-Task CPU Speedup & Numerical Parity (`1 CPU Thread`, `9` Apples-to-Apples Tasks)

| Task (Reference Library) | `1T` CLI Speedup | vs. Warm In-Proc | Pixelogy `1T` | Ref CLI / In-Proc | Verified Numerical Parity |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **FRAP Fit (`scipy 1.17.1`)** | **42.8×** | 0.36× | 22 ms | 0.94 s / 7.8 ms | `t1/2` `0.0%` err (`5.771 s`) |
| **EMSA Hill Kd (`scipy 1.17.1`)** | **36.6×** | 0.25× | 29 ms | 1.07 s / 7.3 ms | `Kd` `0.08%` err (`15.01` vs. `15.03 nM`) |
| **Coloc + Costes (`scipy 1.17.1`)** | **11.9×** | **1.16×** | 179 ms | 2.13 s / 208 ms | `\|Δr\| = 1.1e-16`, `M1/M2` `0.0` err |
| **2D Frangi (`skimage 0.26.0`)** | **8.0×** | **2.56×** | 349 ms | 2.79 s / 893 ms | Max response `0.65%` err |
| **3D Objects vs. `SimpleITK 2.6.0`** | **7.6×** *(E2E)* | E2E | 8.28 s | 62.7 s | `F1` `0.999` vs. `1.000` (`2.1×` less RAM) |
| **RF Pixel Classifier (`sklearn 1.9.1`)** | **3.4×** | 0.83× | 734 ms | 2.47 s / 608 ms | `\|ΔFG\| = 0.06 pp`, OOB `0.993` vs. `0.996` |
| **3D Objects vs. `skimage 0.26.0`** | **2.5×** *(E2E)* | E2E | 8.28 s | 20.9 s | `F1` `0.999` vs. `0.974` (`2.9×` less RAM) |
| **H-DAB Unmix (`skimage 0.26.0`)** | **1.03×** | 0.20× | 450 ms | 464 ms / 90 ms | `0.0%` stain OD err, matrix max err `0.0` |
| **3D RL Deconv (`skimage 0.26.0`)** | **0.36×** | 0.32× | 47.2 s | 16.8 s / 14.9 s | Interior Pearson `r = 0.99999`, flux err `2.2e-8` |

*Honest caveats & scope exclusions:*
- **3D RL Deconvolution (`0.36×` CLI / `0.32×` in-proc):** `skimage.restoration.richardson_lucy` (FFT-accelerated via `scipy.signal`) is faster than Pixelogy's spatial 3D convolution on `25×400×400` stacks. Note also that `crates/pixelogy-engine/src/deconv.rs` falls back to `std::thread::available_parallelism().clamp(1,16)`, so strict single-core execution required `taskset` CPU pinning (`--threads 1` alone is bypassed in `deconv.rs`).
- **Excluded scope-mismatched tasks (not plotted in Figure 2b):**
  - *3D Micro-CT Trabecular Bone (`100³` NIfTI, RUO):* Pixelogy runs full 3D Hildebrand-Ruegsegger maximal-sphere `Tb.Th`/`Tb.Sp` + 13-direction Crofton `BS/BV` in addition to dual 3D EDT (`15.49 s`), whereas the `scipy 1.17.1` script ran fast dual 3D EDT only (`1.61 s` CLI / `0.39 s` in-proc; `BV/TV` `0.0 pp` err, `Tb.Th` `0.64%` err).
  - *Microscopy Codec Audit (`.czi`, `.nd2`, 2D/3D LZW TIFF):* `pixelogy-hpc audit` performs full-pixel decode plus SHA-256 & BLAKE3 hashing and 11 integrity checks (`0.0` mean relative error across all four files: `.czi` `354 ms` vs. `731 ms` CLI / `12 ms` in-proc; `.nd2` `730 ms` vs. `367 ms` CLI / `29 ms` in-proc; 2D LZW `28 ms` vs. `263 ms` CLI / `9.6 ms` in-proc; 3D LZW `3.61 s` vs. `1.33 s` CLI / `1.10 s` in-proc), whereas `czifile`, `nd2`, and `tifffile` perform decode-only.

### 3.5 Honest Methodological Notes & Known Limits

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
| **3D Volumetric (`C_3d_volumetric`)** | 8 *(+2 skip)* | **8 / 8** | 3D `objects3d` + `deconv` PASS across **simulated 3D HL60 phantoms (`T2`: `bbbc024` `129` Z at `F1_centroid = 0.9992` in `8.28 s` wall / `8.25 s` CPU & `1.02 GB` RAM vs. `20.94 s` / `2.92 GB` `scikit-image + scipy` and `62.67 s` / `2.17 GB` `SimpleITK 2.6.0`; `bbbc035` `59` Z)** and **real wet-lab confocal stacks (`T1b`: `bbbc034` hiPSC `52` Z, NIH `confocal-series.tif` `25` Z)** |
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
