# Pixelogy Public Bio-Imaging Dataset Verification Report

> **Comprehensive `v0.3.0` 7-Pillar V&V & Ground-Truth Audit (`2027-01-01`):** **`203 / 205` executed 7-pillar checks PASS (`99.02%`)** (`5 / 7` pillars PASS, `6` skipped uncached, `211` total; `0` panics/crashes, `0` NaN/Inf). Two honest known limits are transparently reported: (1) `3 / 54` strict anti-collapse zero-object `T1b` smoke assays under default uncalibrated thresholds (`zenodo_comet_14788313`, `zenodo_transwell_7504499`, `zenodo_golgi_spines_24016565`) in Pillar 3, and (2) default-mode Pillar 4 lossy JPEG/GIF seams on `Tree_Rings.jpg`/`leaf.jpg`/`Diatoms.jpg` (`0` seams with `--no-splice`).
> - **36 Bio-Imaging Formats (`35` native zero-Java + `1` Leica `.scn` WSI bridge):** Adding pure-Rust **HDF5**, **Imaris `.ims`**, **`.nrrd`**, **10x Visium CytAssist**, **AnnData `.h5ad`**, **SpatialData `.zarr`**, and **native Olympus FluoView `REF_LSM0` `.oir`** brings the real cached bio-imaging codec audit to **`368 / 368` (`100.0%`)** decoded cleanly (`0` external bridge errors, `0` panics).
> - **16 Verified Permissive ONNX Packs (`https://huggingface.co/jameshyojaelee/pixelogy-models`, pinned at commit `9a3455f9e03124e1d53ecef528d6839fa35ae121`):** `8` first-party MIT packs + `8` permissive upstream Track B packs (zero bundled weights; macOS app remains `31.9 MiB`, `< 35 MiB`). Held-out 1-thread CPU benchmarks reach **`F1@0.5 = 0.9415`** (`AP@0.5 = 0.8911`, $r = 0.9910$) on `BBBC039` eval (`n = 39`, `0` blank-well FPs), **`F1@0.5 = 0.8167`** (`AP@0.5 = 0.7182`) on `BBBC038` `stage1_test` fluo (`n = 53`), **`F1@0.5 = 0.7523`** (`AP@0.5 = 0.6291`, $r = 0.9890$) on held-out `BBBC038` brightfield H&E (`n = 23`, train-calibrated `0.35/0.40` thresholds vs. **`0.7127` F1** / `0.5664` AP@0.5 at default `0.50/0.50`), **`MAE = 4.99 pp`** (median AE `1.64 pp`, $r = 0.9782$) on **DeepLIIF cross-organ bladder/lung Ki-67 IHC *(RUO, n = 91)*** (lowest MAE of all evaluated methods), **`35 / 35` exact counts (`F1 = 1.000`)** on crowded & low-SNR **`BBBC024` 3D stacks (`T2`, `n = 35`)**, **`IoU = 0.9132`** on `ScratchSeg` (`n = 92`, `+55.5 pp` over classical), **`+13.21 dB` PSNR** (`SSIM 0.396 -> 0.948`) on `BBBC039` denoising (`n = 39`), and **`0.9104` mean box-prompt IoU** (`82.6 ms` decoder) on `meta-sam2-hvit-tiny-onnx`.
> - **All `10 / 10` Single-Task 1-Thread CPU Speedups Green (`1.03×`–`42.8×`):** Pure-Rust 3D FFT Richardson–Lucy deconvolution achieves **`1.50×` CLI / `1.36×` in-proc** (`20`-iter: `11.85 s` vs. `17.74 s` / `16.10 s`, `372.5 MB` vs. `551.6 MB` RAM) and **`1.31×` CLI / `1.17×` in-proc** (`10`-iter: `6.74 s` vs. `8.85 s` / `7.90 s`) vs. `scikit-image 0.26.0`, with native `--threads 1` enforcement.

> **Important `T1a` vs. `T1b` Distinction:** **`T1a`** checks measure quantitative accuracy against human-annotated masks or physical standards (`BBBC039v1`, `BBBC038v1`, `DeepLIIF Ki-67`, `ADEL HER2`, `ScratchSeg`, `Contact Angle`, `FLUTE FLIM`; simulated 3D phantoms `BBBC024`/`BBBC035` are explicitly labeled **`T2`**). **`T1b`** checks (`993` V1 cohort files + `368 / 368` real cached bio-imaging codec audit + real instrument domains without object GT labels) verify native format decoding, crash-free finite numeric output, calibration honesty, and V2 RUO tags—**never conflate `T1b` execution pass rates with biological or clinical diagnostic accuracy**. All matched competitor figure metrics live in [`docs/benchmarks/audited_benchmark_data.json`](benchmarks/audited_benchmark_data.json) and are rendered by [`scripts/generate_benchmark_figures.py`](../scripts/generate_benchmark_figures.py).

- **Full 36-Codec × 14-Domain Matrix:** [`docs/VALIDATION_MATRIX.md`](VALIDATION_MATRIX.md)
- **Audited `v0.3.0` Competitor Benchmark Data & Hero Plots:** [`docs/benchmarks/audited_benchmark_data.json`](benchmarks/audited_benchmark_data.json), [`pixelogy-accuracy-benchmarks.png`](benchmarks/pixelogy-accuracy-benchmarks.png), [`pixelogy-forensics-and-speed.png`](benchmarks/pixelogy-forensics-and-speed.png), [`pixelogy-qualitative-visual-grid.png`](benchmarks/pixelogy-qualitative-visual-grid.png)
- **Master 7-Pillar Verdict:** [`docs/benchmarks/VV_MASTER_VERDICT.json`](benchmarks/VV_MASTER_VERDICT.json) (`2027-01-01`)
- **V1 Cohort Machine Verdict:** [`docs/benchmarks/PUBLIC_VERIFICATION_VERDICT.json`](benchmarks/PUBLIC_VERIFICATION_VERDICT.json)
- **V2/V3 Expanded Domain & BYO-ONNX Verdict:** [`docs/benchmarks/V2_PUBLIC_VERIFICATION_VERDICT.json`](benchmarks/V2_PUBLIC_VERIFICATION_VERDICT.json)
- **Reproducible 7-Pillar Runner:** [`scripts/vv/run_all.py`](../scripts/vv/run_all.py) (plus standalone [`scripts/vv/pillar3_real_datasets.py`](../scripts/vv/pillar3_real_datasets.py) and [`scripts/vv/pillar7_media_qc.py`](../scripts/vv/pillar7_media_qc.py))

---

## 1. Executive Summary (`pixelogy-hpc 0.3.0`)

| Metric | Verified Result | Notes |
| :--- | :---: | :--- |
| **7-Pillar Master Verdict (`VV_MASTER_VERDICT.json`)** | **203 / 205 executed PASS (`99.02%`)** | `5 / 7` pillars PASS (`6` skipped uncached, `211` total): P1 `60/60`, P2 `55/55` (`5` skip), P3 `8/9` (`T1a` `10/10`, Stage D `3/3`, Stage E `6/6`; `3` strict anti-collapse `T1b` fails), P4 `46/47` (`1` default-mode lossy-JPEG seam fail), P5 `4/4`, P6 `7/7` (`1` uncached `.svs` skip), P7 `23/23` |
| **Real Cached Bio-Imaging Codec Audit (`36` Formats)** | **368 / 368 decoded cleanly (`100.0%`)** | `35` native zero-Java decoders (`27` Tier-1 + `8` Tier-2) + `1` Leica `.scn` bridge; pure-Rust **HDF5**, Imaris `.ims`, `.nrrd`, **native Olympus `REF_LSM0` `.oir`** (`Fibre_0001.oir`, `poussiere-test.oir`), 10x Visium CytAssist, AnnData `.h5ad`, SpatialData `.zarr`; `0` external bridge errors, `0` panics |
| **Strict Permissive Manifest (`datasets_manifest.json`)** | **92 datasets (`78` on disk, `68,767` cached files)** | 100% CC0 / Public Domain / CC-BY-4.0 / CC-BY-3.0 / BSD-3-Clause / Apache-2.0 / MIT (`35,344.99 MB`); non-commercial datasets excluded |
| **V1 Core Public Cohort (`PUBLIC_VERIFICATION_VERDICT.json`)** | **993 / 993 sniff & audit · 991 / 993 quant (`99.8%`)** | 6 cached V1 collections across 5 binary formats (`tiff`, `png`, `jpeg`, `image_j_tiff`, `gif`); `0` crashes, `0` NaN/Inf |
| **Panics / Crashes / NaN or Inf** | **0 / 0 / 0** | Pure Rust `#![forbid(unsafe_code)]` across all 7 pillars |
| **16 Verified ONNX Packs (HF Commit `9a3455f9e03124e1d53ecef528d6839fa35ae121`)** | **`8` MIT First-Party + `8` Permissive Upstream** | Zero bundled weights (`31.9 MiB` macOS app); Pillar 2 `11/11` `tract-onnx` vs. `onnxruntime` tensor-parity checks PASS (`max diff <= 7.63e-6`); Pillar 3 Stage D **`3 / 3` PASS** (`spotiflow2d` `8/8`, `instanseg` `8/8` & `7/7`, `0.0` ORT diff); Stage E **`6 / 6` PASS** |
| **2D Nuclei Held-Out (`n = 115` Zero-Leakage Splits, `1` CPU Thread)** | **Neural MIT:** `BBBC039` `AP@0.5 = 0.8911` (`F1 = 0.9415`), `038` test `0.7182` (`F1 = 0.8167`), `038` H&E `0.6291` (`F1 = 0.7523` cal. / `0.7127` def.)<br>**Classical:** `0.8511` / `0.6639` / `0.5526` (`63 ms`, `0.10 GB` RAM) | Full `BBBC039` (`n = 200`, `23,617` nuclei) Classical reference: `AP@0.5 = 0.8618`, `PQ = 0.8447`, `F1@0.5 = 0.9224`, $r = 0.9802$ (`n=197` non-empty) / $0.9824$ (`n=200`); `0` blank-well FPs for both Classical and Neural MIT |
| **DeepLIIF Ki-67 IHC `T1a` *(RUO)* & ADEL HER2 *(RUO)*** | **Breast Val (`n = 66`):** Classical `MAE = 3.72 pp` (`r = 0.9666`), Neural `MAE = 7.64 pp` (`r = 0.9842`, `84.0%` nuc recall)<br>**Bladder/Lung OOS (`n = 91`):** **Neural `MAE = 4.99 pp`** (`med AE 1.64 pp`, `r = 0.9782`), Classical `7.70 pp` (`med AE 2.68 pp`)<br>**ADEL HER2 (`n = 418`):** `0.6962` 4-class acc, `0.8259` QWK, `0.9402` binary 3+ acc | Neural achieves the lowest cross-organ Bladder/Lung MAE (`4.99 pp`) across all tested tools (`QuPath OD sum` `6.36 pp`, `StarDist+DAB` `7.09 pp`, `skimage` `7.05 pp`); Classical combined breast (`n = 451`) `MAE = 4.93 pp`, `0.0%` false-100% |
| **3D Crowded Volumetric (`BBBC024` `T2`, `n = 35` Held-Out Stacks)** | **Native Neural 3D (MIT):** **`35 / 35` exact counts**, **`F1 = 1.000`** (centroid, bbox, mask IoU@0.5 & IoU@0.75, `1.64 GB` RAM)<br>**Classical 3D:** `26 / 35` exact, `F1_centroid = 0.9914` (`9.02 s` median 1T, `1.22 GB` RAM) | Classical 3D is `5.8×` faster than `SimpleITK 2.6.0` (`52.05 s`, `2.17 GB`, `33/35` exact) and `1.9×` faster than `skimage + scipy` (`17.21 s`, `2.92 GB`, `7/35` exact); verified on real wet-lab `BBBC034` hiPSC Hoechst 3D stacks (`115` & `37` neural nuclei) |
| **Specialist Neural Models (Held-Out, MIT / Permissive)** | **`ScratchSeg` (`n=92`):** `IoU = 0.9132` (`+55.5 pp` vs. classical)<br>**`Denoise 2D` (`BBBC039`, `n=39`):** `+13.21 dB` PSNR (`SSIM 0.396 -> 0.948`)<br>**`SAM 2.1 Tiny` (`n=20`):** `0.9104` mean box IoU (`82.6 ms` decoder) | Also verified: `pixelogy-gel-bands-2d` (`F1@0.5 = 0.9967`, count `MAE = 0.275`), `pixelogy-virtual-dapi-2d` *(RUO)* (`PSNR = 21.84 dB`, `r = 0.8678`), and `spotiflow-2d-synth-complex-onnx` (`F1 = 0.9726`, `RMSE = 0.567 px`) |
| **Single-Task 1-Thread CPU Speedups (`10 / 10` Green)** | **`1.03×`–`42.8×` CLI speedup across all `10 / 10` tasks** | **3D FFT RL Deconvolution (`25×400×400`, native `--threads 1`):** **`1.50×` CLI / `1.36×` in-proc** (20-iter: `11.85 s` vs. `17.74 s` / `16.10 s`, `372.5 MB` vs. `551.6 MB` RAM, `r = 0.99991`) and **`1.31×` CLI / `1.17×` in-proc** (10-iter: `6.74 s` vs. `8.85 s` / `7.90 s`, `r = 0.99999`) |
| **Manuscript Integrity Forensics (`Pillar 4` + Composite Audits)** | **`0 / 238` (`0.0%`) clean FPR · `204 / 215` (`94.88%`) positive recall** | Fixed-threshold head-to-head vs. `pHash 5.0.3` (`2.52%` FPR / `58.14%` recall), `OpenCV ORB+RANSAC` (`2.94%` / `51.63%`), `skimage SSIM` (`3.78%` / `53.95%`); `12/12` blot splices; pass `--no-splice` for abutting composites or lossy JPEG/GIF |
| **Cross-Platform, Export, Scaling & Media QC (`Pillars 5, 6, 7`)** | **`34 / 34` executed PASS (`1` uncached `.svs` skip)** | `64 / 64` WASM parity (`25/25` files), `4 / 4` transpiled Python/`.ijm`, `10 / 10` export presets (`<= 0.0121 mm` scale-bar error, PLOS `7 pt` exit-4 rejection), **`58` MCP tools** (`107 / 107` Vitest), `6.491×` 16T Rayon speedup (`20.13 files/s`, 0-bit identical `manifest_sha256`), `23 / 23` Pillar 7 media QC (`300 DPI`, `0` overlaps, WebPs `<= 4.2 MB`, `1080p60` BT.709 `+faststart` MP4) |

![Pixelogy v0.3.0 2D/3D Accuracy and IHC Grading Benchmarks](benchmarks/pixelogy-accuracy-benchmarks.png)
![Pixelogy v0.3.0 Forensics and Single-Thread CPU Speed Benchmarks](benchmarks/pixelogy-forensics-and-speed.png)
![Pixelogy v0.3.0 Real-Data Qualitative Visual Showcase](benchmarks/pixelogy-qualitative-visual-grid.png)

---

## 2. Dataset Provenance & Strict Permissive Licensing

To keep Pixelogy 100% commercially safe and MIT-compatible, **every dataset** in [`scripts/vv/datasets_manifest.json`](../scripts/vv/datasets_manifest.json) (`92` datasets total, `78` cached on disk, `68,767` files, `35,344.99 MB`) is verified **CC0 1.0**, **Public Domain (NIH / US Gov)**, **CC-BY-4.0**, **CC-BY-3.0**, **BSD-3-Clause**, **Apache-2.0**, or **MIT**. Non-commercial datasets (`LIVECell` CC-BY-NC, `TissueNet`, `PanNuke`, `MoNuSeg`) are explicitly excluded. No downloaded image datasets or `.onnx` weights are committed to the repository.

### 2.1 V1 Core Public Cohort (`pixelogy-hpc 0.3.0` Cached Run: `993` Files)

| Collection | License | Files (`v0.3.0` Run) | Sniff / Audit PASS | Quantify PASS | Quant Median Latency (ms) | Source |
| :--- | :--- | ---: | :---: | :---: | ---: | :--- |
| **Broad `BBBC038v1` Stage-1 Train** | CC0 1.0 | 670 | **670 / 670** | **670 / 670 (100.0%)** | 115.49 | [Broad BBBC038](https://data.broadinstitute.org/bbbc/BBBC038/stage1_train.zip) |
| **Broad `BBBC039v1` U2OS Hoechst** | CC0 1.0 | 200 | **200 / 200** | **200 / 200 (100.0%)** | 336.01 | [Broad BBBC039](https://data.broadinstitute.org/bbbc/BBBC039/images.zip) |
| **Broad `BBBC038v1` Stage-1 Test** | CC0 1.0 | 65 | **65 / 65** | **65 / 65 (100.0%)** | 102.96 | [Broad BBBC038](https://data.broadinstitute.org/bbbc/BBBC038/stage1_test.zip) |
| **NIH ImageJ Official Sample Library** | Public Domain | 32 | **32 / 32** | **30 / 32 (93.75%)** | 234.12 | [NIH ImageJ](https://wsr.imagej.net/images/) |
| **Broad `BBBC008v1` HT29 Multi-Ch** | CC0 1.0 | 24 | **24 / 24** | **24 / 24 (100.0%)** | 205.19 | [Broad BBBC008](https://data.broadinstitute.org/bbbc/BBBC008/BBBC008_v1_images.zip) |
| **scikit-image H-DAB IHC** | No known restrictions / BSD-3 | 2 | **2 / 2** | **2 / 2 (100.0%)** | 343.69 | [CMMI / scikit-image `ihc.png`](https://raw.githubusercontent.com/scikit-image/scikit-image/v0.21.0/skimage/data/ihc.png) |
| **Total (`v0.3.0` Stage B Cohort)** | **100% Permissive** | **993** | **993 / 993 (100.0%)** | **991 / 993 (99.8%)** | **144.29** *(p95 478.13)* | Format breakdown: `png` (736), `tiff` (226), `jpeg` (14), `image_j_tiff` (13), `gif` (4); `0` panics, `0` NaN/Inf |

*Scope note on the earlier `1,088`-file V1 baseline:* Two additional V1 collections — **OME `2016-06` OME-TIFF** (`93` files, CC-BY-4.0) and **OpenSlide Aperio `.svs`** (`2` files: `CMU-1-Small-Region.svs` and `JP2K-33003-1.svs`, CC0 1.0) — were verified `100.0%` in the `1,088`-file `0.1.0` V1 baseline (legacy figure: [`benchmarks/public-dataset-pass-rates.png`](benchmarks/public-dataset-pass-rates.png)) and were not populated in the offline V&V cache V1 folder during this `--skip-download` run. OME-TIFF parity on `0.3.0` is independently verified in Pillar 2 (`oracle_codec_tifffile_ome_tiff` PASS).

### 2.2 Citations & Required Attribution

- **Broad `BBBC038v1` (CC0 1.0):** Caicedo et al., *"Nucleus segmentation across imaging experiments: the 2018 Data Science Bowl,"* *Nature Methods* 16, 1247–1253 (2019), [doi:10.1038/s41592-019-0612-7](https://doi.org/10.1038/s41592-019-0612-7) | [Broad BBBC038](https://bbbc.broadinstitute.org/BBBC038).
- **Broad `BBBC039v1` (CC0 1.0):** Caicedo et al., *Cytometry Part A* (2019), [doi:10.1002/cyto.a.23863](https://doi.org/10.1002/cyto.a.23863), via the Broad Bioimage Benchmark Collection ([Ljosa, Sokolnicki & Carpenter, *Nature Methods* 9, 637 (2012)](https://doi.org/10.1038/nmeth.2083)) | [Broad BBBC039](https://bbbc.broadinstitute.org/BBBC039).
- **Broad `BBBC006`/`008`/`013`/`014`/`020`/`021`/`024`/`034`/`035` (CC0 1.0):** Broad Bioimage Benchmark Collection ([Ljosa et al., *Nature Methods* 9, 637 (2012)](https://doi.org/10.1038/nmeth.2083)).
- **OME `2016-06` OME-TIFF Samples ([CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)):** Open Microscopy Environment (OME) Consortium; Linkert et al., *J. Cell Biol.* 189(5), 777–782 (2010), [doi:10.1083/jcb.201004104](https://doi.org/10.1083/jcb.201004104).
- **NIH ImageJ Official Sample Images & DICOMs (Public Domain):** Schneider, Rasband & Eliceiri, *Nature Methods* 9, 671–675 (2012), [doi:10.1038/nmeth.2089](https://doi.org/10.1038/nmeth.2089) | [wsr.imagej.net/images](https://wsr.imagej.net/images/).
- **OpenSlide Test Suite (CC0 1.0):** Goode et al., *J. Pathol. Inform.* 4, 27 (2013), [doi:10.4103/2153-3539.119005](https://doi.org/10.4103/2153-3539.119005).
- **scikit-image H-DAB IHC (`ihc.png`, no known restrictions / BSD-3-Clause):** Center for Microscopy and Molecular Imaging (CMMI, Universite Libre de Bruxelles) via `scikit-image` (van der Walt et al., *PeerJ* 2, e453 (2014), [doi:10.7717/peerj.453](https://doi.org/10.7717/peerj.453)).
- **NiBabel Neuroimaging Test Volumes (MIT License):** Brett et al., [doi:10.5281/zenodo.591597](https://doi.org/10.5281/zenodo.591597).
- **DeepLIIF Multi-Modality Ki-67 IHC Dataset (CC-BY-4.0, external evaluation only):** Ghahremani et al., *"DeepLIIF: An online platform for quantification of clinical pathology slides,"* *Nature Machine Intelligence* 4, 401–412 (2022), [doi:10.1038/s42256-022-00471-x](https://doi.org/10.1038/s42256-022-00471-x) | [Zenodo doi:10.5281/zenodo.4751737](https://doi.org/10.5281/zenodo.4751737).
- **Zenodo CC-BY-4.0 & BSD-3-Clause Bio-Imaging Records:** Complete per-dataset DOI table across all 14 domains is maintained in [`docs/VALIDATION_MATRIX.md`](VALIDATION_MATRIX.md) and [`scripts/vv/datasets_manifest.json`](../scripts/vv/datasets_manifest.json).
- **Beer–Lambert Color Deconvolution Method:** Ruifrok & Johnston, *Anal. Quant. Cytol. Histol.* 23(4), 291–299 (2001).

See also [`NOTICE`](../NOTICE) for consolidated third-party software, font, ICC profile, and dataset attributions.

---

## 3. `T1a` Quantitative Ground-Truth Accuracy: Classical & Neural (`v0.3.0`)

Both Pixelogy's deterministic zero-ML classical engines (`segment_nuclei_watershed`, Ruifrok–Johnston Beer–Lambert OD unmixing, dual-channel H+DAB Ki-67 scorer) and opt-in local ONNX neural models (16 verified packs pinned at Hugging Face commit `9a3455f9e03124e1d53ecef528d6839fa35ae121`) were evaluated locally against human-annotated ground truth using **exact Hungarian IoU / centroid matching**.

### 3.1 Classical Reference Metrics (`PUBLIC_VERIFICATION_VERDICT.json`, `pixelogy-hpc 0.3.0`)

| Benchmark Subset (`T1a` Ground Truth, Classical Zero-ML) | Fields (`n`) | GT Nuclei | Pred Nuclei | Mean `AP@0.5` *(med)* | Mean `F1@0.5` *(med)* | Mean `F1@0.75` | Mean `PQ` *(med)* | Mean `AJI` | Binary `Dice` | Count Pearson $r$ |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Broad `BBBC039v1` (16-bit Hoechst TIFFs)** | 200 *(197 non-empty)* | 23,617 | 22,301 | **0.8618** *(0.8746)* | **0.9224** *(0.9331)* | **0.8704** | **0.8447** *(0.8554)* | **0.8555** | **0.9622** | **0.9802** *(0.9824 all 200)* |
| **Broad `BBBC038v1` Train (Fluorescence)** | 549 | 23,595 | 23,649 | **0.7931** *(0.8421)* | **0.8685** *(0.9143)* | **0.7147** | **0.7447** *(0.7859)* | **0.7670** | **0.9075** | **0.9187** |
| **Broad `BBBC038v1` Train (Brightfield H&E)** | 121 | 5,866 | 4,788 | **0.4907** *(0.4773)* | **0.6383** *(0.6462)* | **0.3263** | **0.4729** *(0.4789)* | **0.4879** | **0.8187** | **0.9368** |
| **Broad `BBBC038v1` Train (Combined)** | 670 | 29,461 | 28,437 | **0.7385** *(0.7906)* | **0.8269** *(0.8830)* | **0.6445** | **0.6956** *(0.7422)* | **0.7166** | **0.8915** | **0.9147** |

Brightfield Beer–Lambert OD reconstruction (`n = 137` brightfield images in Stage B): median OD RMSE = **`0.02`**, `p95` OD RMSE = **`0.07`**.

### 3.2 Matched Head-to-Head Competitor Comparison (`Linux x86_64 CPU, 1 Thread`)

All competitor comparisons below were executed locally on identical **strict zero-leakage held-out splits** with `1` CPU thread (`RAYON_NUM_THREADS=1` / `OMP_NUM_THREADS=1` / `OPENBLAS_NUM_THREADS=1` / `TF_NUM_INTRAOP_THREADS=1` / `TORCH_NUM_THREADS=1`) and zero borrowed literature values. Structured raw data live in [`docs/benchmarks/audited_benchmark_data.json`](benchmarks/audited_benchmark_data.json).

#### 2D Nuclear Segmentation (Strict Held-Out Splits, `n = 115`, `1 CPU Thread`)

| Method (Version) | `1T ms/img` (`n=20` / `n=50`) | Peak RAM | `BBBC039` Eval (`n=39`) `AP@0.5` / `F1` | `038` Test Fluo (`n=53`) `AP@0.5` / `F1` | `038` Held-Out H&E (`n=23`) `AP@0.5` / `F1` | Blank-Well FPs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pixelogy `0.3.0` Classical (zero ML)** | **63.2 ms** / 61.8 ms | **0.10 GB** | 0.8511 / 0.9169 | 0.6639 / 0.7588 | 0.5526 / 0.6906 | **0** |
| **Pixelogy `0.3.0` Neural (MIT, ORT 1T)** | 340.6 ms / 251.2 ms *(tract 1,490 ms)* | 0.47 GB *(tract)* / 2.70 GB *(ORT)* | 0.8911 / 0.9415 | 0.7182 / 0.8167 | **0.6291 / 0.7523**\*\* | **0** |
| **StarDist (`0.9.2`, TF 2.15.1)** | 357.3 ms / 272.6 ms | 1.00 GB | 0.9096 / 0.9519 | 0.7766 / 0.8625 | 0.4886 / 0.6406 | 1 |
| **Cellpose (`3.1.1.3`, `cyto3`)** | 13,429.4 ms / — | 2.26 GB | **0.9207 / 0.9579** | **0.7912 / 0.8610** | **0.7663 / 0.8599** | **0** |
| **scikit-image (`0.26.0`)** | **24.7 ms** / 19.4 ms | 0.21 GB | 0.6187 / 0.7486 | 0.5317 / 0.6421 | 0.3009 / 0.4283 | 379 |
| **InstanSeg 2D ONNX (Track B, Apache-2.0)** | 690.0 ms / 502.5 ms *(tract 2,055 ms)* | 0.59 GB *(tract)* / 1.39 GB *(ORT)* | `0.000` *(count $r=0.9671$)*† | `0.000` *(count $r=0.9833$)*† | `0.000` *(count $r=0.9451$)*† | **0** |

*\*\*`BBBC038` H&E threshold disclosure:* On held-out `BBBC038` brightfield H&E (`n = 23`), `pixelogy-nuclei-2d-brightfield` reaches **`0.7523` F1** (`0.6291` AP@0.5, `0.5763` PQ, $r = 0.9890$) using thresholds calibrated strictly on the H&E train split (`seed=0.35, cluster=0.40`), versus **`0.7127` F1** (`0.5664` AP@0.5, `0.5527` PQ, $r = 0.8851$) at default `0.50/0.50`.
*†Track B `InstanSeg` pixel-bandwidth caveat:* Exported Track B `instanseg-2d-*` ONNX packs yield accurate nucleus seed counts (`r = 0.9451–0.9833`, `0` blank-well FPs, exact `0`-diff ORT vs. `tract-onnx` CLI parity), but narrow exported pixel-bandwidth sigma (`~1–2 px`) yields under-radiused `~5–10 px` mask cores (`AP@0.5 = 0.0` under `decode_instanseg_2d`). Use first-party MIT `pixelogy-nuclei-2d-*` models for calibrated full-mask instance segmentation.
*Cellpose 4.3 (`cpsam_v2`, ViT-L SAM) CPU probe:* On an x86_64 Broadwell CPU without GPU or AVX-512 BF16, default `use_bfloat16=True` stalled `>286 s` on a `256×256` image and `use_bfloat16=False` took `67.38 s` (`256×256`) / `66.39 s` (`360×360`) on 1 CPU thread; full benchmarking therefore used `Cellpose 3.1.1.3 (cyto3)`.

#### Ki-67 IHC Quantification (`DeepLIIF`, *RUO*, Unmasked Defaults, `1 CPU Thread`)

| Method (Version) | Breast Val `n=66` MAE (pp) / `r` | Breast All `n=451` MAE (pp) | Bladder/Lung `n=91` MAE (pp) / Med AE | Bladder/Lung `r` | `1T ms/tile` | Peak RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pixelogy `0.3.0` Classical (fresh CLI/tile)** | **3.72** / 0.9666 | **4.93** | 7.70 / 2.68 | 0.9573 | 244.3 ms *(308.7 E2E)* | **56 MB** |
| **Pixelogy `0.3.0` Neural (MIT, `tract-onnx`)** | 7.64 / **0.9842** *(84.0% nuc rec.)* | *held-out only* | **4.99 / 1.64** | **0.9782** | 3,439.8 ms *(3,660.3 E2E)* | 469 MB |
| **QuPath (`0.5.1`, Hematoxylin OD)** | 28.16 / 0.9637 | 19.51 | 8.57 / 6.22 | 0.9302 | 345.0 ms *(512.1 E2E)* | 1.54 GB |
| **QuPath (`0.5.1`, OD sum)** | 28.73 / 0.9513 | 21.32 | 6.36 / 3.64 | 0.9608 | 409.8 ms *(545.8 E2E)* | 1.58 GB |
| **StarDist (`0.9.2` H&E + DAB)** | 28.44 / 0.9742 | 23.70 | 7.09 / 3.93 | 0.9676 | 746.6 ms *(859.6 E2E)* | 826 MB |
| **scikit-image (`0.25.2`, Hematox.)** | 63.30 / 0.4587 | 58.57 | 7.05 / 5.06 | 0.9513 | **74.4 ms** *(97.5 E2E)* | 129 MB |
| **scikit-image (`0.25.2`, OD sum)** | 75.34 / — | 70.08 | 9.28 / 5.85 | 0.9163 | 81.0 ms *(94.0 E2E)* | 127 MB |

*Zero-leakage note:* `pixelogy-nuclei-2d-brightfield` is evaluated strictly on held-out `bc_validation` (`n = 66`) and cross-organ `bladder/lung` (`n = 91`), never on `bc_train`. On cross-organ Bladder/Lung (`n = 91`), **Pixelogy `0.3.0` Neural achieves the lowest MAE (`4.99 pp`) and lowest median AE (`1.64 pp`)** across all evaluated methods. **ADEL HER2 IHC Grading (`n = 418` slides, CC-BY-4.0, *RUO*, audited baseline):** `0.6962` 4-class accuracy (`291/418`), `0.8259` QWK, `0.8252` 3+ recall (`85/103`), `0.9402` binary 3+ accuracy (`zenodo_adel_her2_15872690` uncached in the offline Stage C rerun).

#### 3D Crowded Volumetric Segmentation (`BBBC024` `T2`, `n = 35` Held-Out Stacks, `58.8M` Voxels LZW, `1 CPU Thread`)

Evaluated across 5 difficulty tiers (`c00_highSNR` 5, `c25_highSNR` 8, `c50_highSNR` 9, `c75_highSNR` 8, `c75_lowSNR` 5; `700` total GT nuclei):

| Method (Version) | `1T` Wall Median | Peak RAM | Exact Count Stacks | Overall Centroid `F1` | Overall BBox `IoU@0.5 F1` | `c75_lowSNR` Exact (`n=5`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pixelogy `0.3.0` Native Neural 3D (MIT)** | 123.74 s | 1.64 GB | **35 / 35 (100.0%)** | **1.0000** *(mask IoU@0.75 = 1.000)* | **1.0000** | **5 / 5** |
| **Pixelogy `0.3.0` Classical 3D** | **9.02 s** | **1.22 GB** | 26 / 35 (74.3%) | 0.9914 | 0.9829 | 1 / 5 |
| **SimpleITK (`2.6.0`)** | 52.05 s *(5.8× slower)* | 2.17 GB | 33 / 35 (94.3%) | 0.9979 | 0.9936 | 4 / 5 |
| **scikit-image (`0.26.0`) + scipy (`1.17.1`)** | 17.21 s *(1.9× slower)* | 2.92 GB | 7 / 35 (20.0%) | 0.9511 | 0.9497 | 0 / 5 |

*Legacy `c00_highSNR` 30-stack reference (`T2`, `600` nuclei):* Classical 3D achieves `F1_centroid = 0.9992`, `F1_bbox_iou50 = 0.9992` (`29/30` exact) in `8.28 s` (`1.02 GB` RAM) vs. `20.94 s` (`2.92 GB`, `F1 0.9740`, `7/30`) for `skimage + scipy` and `62.67 s` (`2.17 GB`, `F1 1.0000`, `30/30`) for `SimpleITK 2.6.0`. Real wet-lab `BBBC034` hiPSC Hoechst 3D stacks (`T1b`, `75×624×924` & `70×624×924`): Neural 3D detects `115` and `37` nuclei cleanly (`154.7 s` / `147.8 s` 1T ORT CPU).

#### Specialist Neural Packs (`audited_benchmark_data.json`, Zero-Leakage Held-Out Splits)

| Model Pack (SPDX License) | Held-Out Cohort (`n`) | Verified Headline Metrics | `1T` CPU Latency (ORT) |
| :--- | :--- | :--- | :---: |
| **`pixelogy-scratch-2d`** (`MIT`) | `ScratchSeg` (`n = 92`, `384×384`) | **`IoU = 0.9132`**, **`Dice = 0.9141`** (`+55.51 pp` vs. classical `0.3581` reference / `0.3189` live `n=92`) | 314.6 ms |
| **`pixelogy-denoise-2d`** (`MIT`) | `BBBC039` eval (`n = 39`, Poisson–Gaussian) | **`+13.21 dB` PSNR** (`21.29 -> 34.49 dB`), **`SSIM 0.3961 -> 0.9482`** (heavy noise `+14.66 dB`) | 301.4 ms |
| **`pixelogy-gel-bands-2d`** (`MIT`) | Synthetic held-out gels (`n = 40`) | **`F1@0.5 = 0.9967`**, band count **`MAE = 0.275`** | 138.5 ms |
| **`pixelogy-virtual-dapi-2d`** (`MIT`, *RUO*) | `DeepLIIF bc_validation` (`n = 66`) | **`PSNR = 21.84 dB`**, Pearson **$r = 0.8678$** | 139.7 ms |
| **`meta-sam2-hvit-tiny-onnx`** (`Apache-2.0`) | `20` held-out nuclei (`10` `039` fluo + `10` `038` H&E) | **Mean box IoU `0.9104`** (median `0.9312`; fluo `0.9494`, H&E `0.8714`) | 4,752 ms enc / **82.6 ms dec** |
| **`spotiflow-2d-synth-complex-onnx`** (`BSD-3-Clause`) | `20` synthetic 2D puncta fields (`782` GT spots) | **`F1 = 0.9726`** (precision `0.9467`, recall `1.000`), **`RMSE = 0.567 px`** | 106.6 ms *(tract 1,096 ms)* |

#### Local Manuscript Forensics (`238` Clean + `215` Manipulated Figures, Fixed Zero-Leakage Thresholds)

| Method (Version & Operating Point) | Clean-Figure FPR (`n=238`) | Positive Recall (`n=215`) | Blot-Splice Recall (`n=12`) |
| :--- | :---: | :---: | :---: |
| **Pixelogy (`0.3.0`)** | **0.0% (0 / 238)** | **94.88% (204 / 215)** | **12 / 12 (100%)** |
| **pHash (`imagehash 5.0.3`, `d <= 8`)** | 2.52% (6 / 238) | 58.14% (125 / 215) | 0 / 12 *(no splice detector)* |
| **OpenCV ORB+RANSAC (`5.1.0.95`, `inliers >= 12`)** | 2.94% (7 / 238) | 51.63% (111 / 215) | 0 / 12 *(no splice detector)* |
| **scikit-image SSIM (`0.26.0`, `>= 0.90`)** | 3.78% (9 / 238) | 53.95% (116 / 215)\* | 4 / 12\* *(incidental flat-bg hits)* |

*\*SSIM measures whole-panel structural similarity and lacks a splice-seam detector (`0/12` structural capability); its 4 raw hits are incidental high flat-background collisions mirroring its clean-blot false positives. Zero regressions re-verified live on `pixelogy-hpc 0.3.0` (`0/30` clean & `56/56` TP on 3-panel zero-gutter; `0/28` clean & `37/41` TP on adversarial transforms).*

#### Single-Task CPU Speedup & Numerical Parity (`1 CPU Thread`, All `10 / 10` Tasks Green)

| Task (Reference Library) | `1T` CLI Speedup | vs. Warm In-Proc | Pixelogy `1T` | Ref CLI / In-Proc | Verified Numerical Parity |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **FRAP Fit (`scipy 1.17.1`)** | **42.8×** | 0.36× | 22 ms | 0.94 s / 7.8 ms | `t1/2` `0.0%` err |
| **EMSA Hill Kd (`scipy 1.17.1`)** | **36.6×** | 0.25× | 29 ms | 1.07 s / 7.3 ms | `Kd` `0.08%` err |
| **Coloc + Costes (`scipy 1.17.1`)** | **11.9×** | **1.16×** | 179 ms | 2.13 s / 208 ms | `\|Δr\| = 1.1e-16` |
| **2D Frangi (`skimage 0.26.0`)** | **8.0×** | **2.56×** | 349 ms | 2.79 s / 893 ms | Max response `0.65%` err |
| **3D Objects vs. `SimpleITK 2.6.0`** | **7.6×** *(E2E)* | E2E | 8.28 s | 62.7 s | `F1` `0.999` vs. `1.000` (`2.1×` less RAM) |
| **RF Pixel Classifier (`sklearn 1.9.1`)** | **3.4×** | 0.83× | 734 ms | 2.47 s / 608 ms | `\|ΔFG\| = 0.06 pp` |
| **3D Objects vs. `skimage 0.26.0`** | **2.5×** *(E2E)* | E2E | 8.28 s | 20.9 s | `F1` `0.999` vs. `0.974` (`2.9×` less RAM) |
| **3D FFT RL Deconv 20-iter (`skimage 0.26.0`)** | **1.50×** | **1.36×** | 11.85 s *(372.5 MB)* | 17.74 s / 16.10 s *(551.6 MB)* | Interior `r = 0.99991`, flux `< 1e-6` |
| **3D FFT RL Deconv 10-iter (`skimage 0.26.0`)** | **1.31×** | **1.17×** | 6.74 s *(372.5 MB)* | 8.85 s / 7.90 s *(551.5 MB)* | Interior `r = 0.99999`, flux `< 1e-6` |
| **H-DAB Unmix (`skimage 0.26.0`)** | **1.03×** | 0.20× | 450 ms | 464 ms / 90 ms | `0.0%` stain OD err |

*Honest scope exclusions (not plotted in Figure 2b):*
- *3D Micro-CT Trabecular Bone (`100³` NIfTI, RUO):* Pixelogy runs full 3D Hildebrand–Ruegsegger maximal-sphere `Tb.Th`/`Tb.Sp` + 13-direction Crofton `BS/BV` in addition to dual 3D EDT (`15.49 s`), whereas the `scipy 1.17.1` script ran fast dual 3D EDT only (`1.61 s` CLI / `0.39 s` in-proc; `BV/TV` `0.0 pp` err, `Tb.Th` `0.64%` err).
- *Microscopy Codec Audit (`.czi`, `.nd2`, 2D/3D LZW TIFF):* `pixelogy-hpc audit` performs full-pixel decode plus SHA-256 & BLAKE3 hashing and 11 integrity checks (`0.0` mean relative error across all four files), whereas `czifile`, `nd2`, and `tifffile` perform decode-only.

### 3.3 Honest Methodological Notes & Known Limits

- **Pillar 3 `T1b` strict anti-collapse assays (`3 / 54`):** Three uncalibrated real-world `T1b` smoke datasets (`zenodo_comet_14788313`: `2/2` `comet_count == 0`, `zenodo_transwell_7504499`: `4/4` `invading_cell_count == 0`, and `zenodo_golgi_spines_24016565`: `4/4` `spine_count == 0`) fail strict zero-object anti-collapse checks under default thresholds (`51 / 54` executed `T1b` checks PASS; `10 / 10` executed `T1a` quantitative GT checks PASS).
- **Pillar 4 default-mode lossy JPEG/GIF seams (`1 / 47`):** Excluding NIH `Cell_Colony2.jpg` and `particles.gif` (genuine repeating structures), `Tree_Rings.jpg`, `leaf.jpg`, and `Diatoms.jpg` trigger `15` default-mode blot-splice seams across `16` lossy panels (`0` seams when passing `--no-splice`). Lossless negative-control FPR remains **`0.0%` (`0 / 120` unmodified `BBBC039v1` 16-bit TIFFs; `0 / 238` clean figures overall)**.
- **Additional assay caveats:** (1) Full 10-channel `356 MB` float32 Akoya Vectra QPTIFF decoding takes `16.8–24.0 s` (`median 20.84 s`) per file; (2) FLIM phasor analysis on raw `Fluorescein.tif` requires an IRF reference file (raw uncalibrated phasor wraps to `87.30 ns`, whereas post-peak TCSPC decay fit recovers **`3.998 ns`** vs. `4.0 ns`, `abs_err = 0.002 ns`, `R^2 = 0.99923`); (3) Smart Wand seeded inside confluent parenchyma lacking an enclosing edge barrier can flood-fill (bounded cleanly on multi-scanner `scc_08_gt450.tif` at `8.42%` area fraction).

---

## 4. Expanded 14-Domain Benchmarks, Codecs & ONNX Verification (`V2_PUBLIC_VERIFICATION_VERDICT.json`)

In `v0.3.0`, Pillar 3 Stage C evaluated **`64` executed real-world benchmarks** across **14 bio-imaging domains** (`30` uncached/wrong-modality/no-raw-image skips transparently reported), Stage D verified **`3 / 3` BYO-ONNX models** (`100%` PASS), and Stage E verified **`6 / 6` executed neural model cohorts** (`100%` PASS):

| Category | Executed Benchmarks | Passed | Honest Status & Headline Metrics |
| :--- | :---: | :---: | :--- |
| **Proprietary & Multi-Vendor Codecs (`codecs_io`)** | 13 *(+6 skip)* | **13 / 13 (100.0%)** | **100% PASS**: 5 Zeiss `.czi` records (`13` files), 2 Nikon `.nd2` records (`6` files), Zeiss `.lsm` (`3` files), **native Olympus FluoView `REF_LSM0` `.oir`** (`Fibre_0001.oir`, `poussiere-test.oir`, `2/2` PASS, `0` external bridge errors), Olympus `.vsi`/`.ets` (`1` file), NIH DICOM (`3` files), NiBabel NIfTI (`3` files), OME-Zarr v0.4 HCS plate (`1` plate root). Combined with V1 + multi-extension audit: **`368 / 368` (`100.0%`)** real cached bio-imaging files decoded cleanly. |
| **Stage C `T1a` Quantitative Ground Truth** | 10 *(+1 skip)* | **10 / 10 (100.0%)** | `BBBC024` 3D `c00` (`n=30`, `F1_centroid = 0.9992`, `29/30` exact, `7.08 s` median), `ScratchSeg` (`n=12`, `mean IoU = 0.6676`, `median IoU = 0.7314`, `r = 0.9819`), `DeepLIIF` Ki-67 *(RUO)* `bc_val` (`n=66`, `MAE = 3.72 pp`) & `bladder/lung` (`n=91`, `MAE = 7.70 pp`), `TNBC` Ki-67 (`MAE = 6.06 pp`) & PD-L1 (`MAE = 11.76 pp`, *RUO*), `Contact Angle` (`n=20`, `MAE = 3.492 deg`, `r = 0.995`), `FLUTE FLIM` (`3.998 ns`, `abs_err = 0.002 ns`), sterile agar negative controls (`0` colonies), and Smart Wand flood rejection (`8.42%` area). (`zenodo_adel_her2_15872690` skipped uncached.) |
| **Stage C `T1b` Smoke & Format Execution** | 54 *(+29 skip)* | **51 / 54 (94.44%)** | 100% RUO notices verified (`10/10` RUO checks). **3 honest strict anti-collapse zero-object failures** under default thresholds: `zenodo_comet_14788313` (`comet_count == 0`), `zenodo_transwell_7504499` (`invading_cell_count == 0`), `zenodo_golgi_spines_24016565` (`spine_count == 0`). |
| **Stage D BYO-ONNX & ORT Tensor Parity** | 3 | **3 / 3 (100.0%)** | **`max_mean_abs_diff = 0.0` vs. Python `onnxruntime`** on all 3 models: `spotiflow-2d-synth-complex-onnx` (**`8 / 8`** stratified images PASS, `894.07 ms` with `auto_pad16` + tile-plan cache vs. `1,650.36 ms` prior), `instanseg-2d-single-channel-nuclei-onnx` (`8 / 8` PASS, `600.57 ms`), `instanseg-2d-brightfield-nuclei-onnx` (`7 / 7` PASS, `827.17 ms`). |
| **Stage E Held-Out Neural Cohorts** | 6 *(+1 skip)* | **6 / 6 (100.0%)** | `pixelogy-nuclei-2d-fluo` (`BBBC039` `8/8` `AP@0.5 = 0.9135`; `BBBC038` test `8/8`), `pixelogy-nuclei-2d-brightfield` (`BBBC038` H&E `7/7`), `pixelogy-scratch-2d` (`8/8`), `pixelogy-denoise-2d` (`3/3`, `+10.14 dB` PSNR / `+0.478` SSIM), and `neural-25d` 3D (`4/4` volumes in `5.42–5.90 s` using cached `CompiledTractNchwPlan`). |

![Pixelogy Real-World Public Bio-Imaging Benchmarks](benchmarks/vv_real_assay_benchmarks.png)

---

## 5. Differential Oracles, Forensics, Cross-Platform, Scaling & Media QC (`Pillars 2, 4, 5, 6, 7`)

- **Pillar 2 — Independent Reference Oracles (`55 / 55` executed PASS, `5` skipped uncached):** `28 / 28` codec oracles (`tifffile`, `czifile`, `nd2`, `pydicom`, `nibabel`, `zarr`, `openslide`, `roifile`, `shapely`, `h5py` Imaris `.ims` & AnnData `.h5ad`, `.nrrd`, and **native Olympus `REF_LSM0` `.oir`**) and `27 / 27` algorithm oracles (`scipy`, `scikit-image` incl. 3D mixed-radix R2C FFT RL `r = 1.0`, `scikit-learn`, and **`11 / 11` `tract-onnx` vs. `onnxruntime` tensor-parity checks** with max abs diff `3e-8`–`7.63e-6`).
- **Pillar 4 — Adversarial, Fuzzing & Forensics (`46 / 47` executed PASS, `97.87%`):** `0.0%` lossless negative-control FPR (`0 / 120` `BBBC039v1` TIFFs), `0.0%` zero-gutter 3-panel (`95.0%` recall) & padded 2×2 (`96.43%` recall) clean FPR, `100.0%` core attack recall (`94.74%` overall recall, `0` spurious seams on non-splice), `0` panics across fuzzed codec families, and `1` honest lossy-JPEG/GIF seam FAIL (`forensics_negative_control_lossy_fpr`: `15` default-mode seams on `Tree_Rings`/`leaf`/`Diatoms`, `0` seams with `--no-splice`).
- **Pillar 5 — Cross-Platform Parity, Export Metrology & MCP (`4 / 4` PASS):** **`64 / 64` Native-WASM parity tests** (`25 / 25` files), `4 / 4` transpiled Python & `.ijm` recipes, `10 / 10` publication export presets (`<= 0.0121 mm` scale-bar error, PLOS `7 pt` exit-4 rejection, `100%` SHA-256 manifest match), and **`58` MCP tools** across 3 privacy tiers + plugin sandbox (**`107 / 107` Vitest**).
- **Pillar 6 — Multi-Core Scaling, 3D FFT & Memory Bounds (`7 / 7` executed PASS, `1` uncached `.svs` skip):** On `100` real fluorescence images (`1, 2, 4, 8, 16` threads), `100 / 100` succeed with **`6.491×` speedup** (`20.13 files/s`) and **0-bit identical `manifest_sha256`** across every thread count; 4K u16 TIFF `--max-memory-mb 512` cleanly refused (`exit 3` vs. `894.29 MB` uncapped); `--max-memory-mb 16` enforced (`exit 3`, `14.66 MB` RSS); 3D `confocal-series.tif` peak RSS `120.84 MB`; 3D FFT RL deconvolution 1T speedup verified (`1.199×` under Pillar 6 live load); Imaris `.ims` 3D `--max-memory-mb` hard cap verified (`exit 3` at `1 MB`, `0` panics, `exit 0` at `512 MB`).
- **Pillar 7 — Publication Media & Figure QC (`23 / 23` PASS):** All `12` PNG benchmark/qualitative figures verified at `300 ± 1 DPI` with clean `#FFFFFF` corners and `0` metadata leaks; all `4` backing JSONs verified finite (`0` NaN/Inf) with `0` hygiene hits; `3` editorial figures verified `min_font_pt = 9.5 >= 9.5` with `0` text overlaps; all `5` animated WebP demos verified `<= 4.2 MB` (`0.99–3.85 MB`), non-black and non-frozen; and the master MP4 verified `1920×1080`, `60 fps`, BT.709 color tags, and `+faststart` (`moov` before `mdat`).

![Pixelogy vs Independent Python Reference Libraries](benchmarks/vv_differential_oracles.png)
![Pixelogy Scientific Integrity, Manuscript Forensics and Firewall Verification](benchmarks/vv_forensics_roc.png)
![Pixelogy Performance Scaling, Memory Bounds and Fuzzing Robustness](benchmarks/vv_scaling_and_memory.png)

---

## 6. One-Command Reproduction

```bash
# 1. Build the release zero-GUI CLI
cargo build --release -p pixelogy-cli

# 2. Run the full 7-pillar V&V suite (auto-downloads strictly permissive public datasets outside the repo)
python3 scripts/vv/run_all.py \
  --pillars 1,2,3,4,5,6,7 \
  --with-onnx \
  --update-repo-verdicts \
  --workers 16 \
  --cli ./target/release/pixelogy-hpc

# 3. Regenerate all publication-quality 300-dpi PNG figures in docs/benchmarks/
python3 scripts/vv/plot_vv_report.py \
  --master docs/benchmarks/VV_MASTER_VERDICT.json \
  --out-dir docs/benchmarks
```

Add `--skip-download` to run completely offline against an existing cache, or `--quick` for a fast stratified smoke run. For the complete 36-codec and 14-domain mapping with dataset DOIs and licenses, see [`docs/VALIDATION_MATRIX.md`](VALIDATION_MATRIX.md).
