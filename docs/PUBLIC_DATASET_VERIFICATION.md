# Pixelogy Public Bio-Imaging Dataset Verification Report

> **1,088 real, license-cleared (CC0 / Public Domain / CC-BY-4.0) bio-imaging files** across **8 public collections** (`662.39 MB`) verified end-to-end through `pixelogy-hpc` (native Rust CLI) and a stratified **22-file Chrome WebGPU/WASM Studio batch**, with **100.00% decode/quantify completion**, **100.00% crash-free Reviewer #2 audit completion (including expected exit-4 integrity flags)**, **0 crashes**, **0 NaN/Inf outputs**, and **nuclei count Pearson $r = 0.9491$ ($R^2 = 0.9007$)** against human-annotated ground truth on Broad `BBBC039v1` (`23,617` nuclei) using **pure deterministic Rust (zero deep learning)**.

- **Machine-readable verdict:** [`docs/benchmarks/PUBLIC_VERIFICATION_VERDICT.json`](benchmarks/PUBLIC_VERIFICATION_VERDICT.json)
- **Reproducible benchmark runner:** [`scripts/verify_public_datasets.py`](../scripts/verify_public_datasets.py)
- **Figure generator:** [`scripts/plot_public_verification.py`](../scripts/plot_public_verification.py)
- **Engine tested:** V1 1,088-file baseline ran on `pixelogy-hpc 0.1.0` (pure Rust, zero GPL/LGPL, zero GUI linkage) with **0-bit math parity verified against `0.2.0`** + `apps/web/dist` (`pixelogy-wasm` +SIMD128 + WebGPU)

---

## 1. Executive Summary

| Metric | Result | Notes |
| :--- | :---: | :--- |
| **Total unique real public files** | **1,088** (`662.39 MB`) | 8 collections across 7 binary formats |
| **Sniff PASS (`pixelogy-hpc sniff`)** | **1,088 / 1,088 (100.00%)** | Magic-byte container + TIFF/OME/ImageJ/SVS sniffing |
| **Quantify PASS (`pixelogy-hpc quantify`)** | **1,088 / 1,088 (100.00%)** | Mode-matched across `segment`, `histology`, `coloc`, `blot`, `colony`, `spheroid` |
| **Reviewer #2 Audit (`pixelogy-hpc audit`)** | **1,088 / 1,088 (100.00%)** | Completed without crash (including expected exit-4 integrity flags); deterministic exit `0` (clean) or `4` (integrity finding), zero I/O or schema failures |
| **Panics / Crashes / NaN or Inf** | **0 / 0 / 0** | Zero undefined behavior (`#![forbid(unsafe_code)]`) |
| **End-to-End Throughput (8 workers)** | **18.05 files/s** (`60.27 s` wall) | Includes full 86-file companion OME-TIFFs & 64 MB Aperio J2K `.svs` |
| **Median Latency (`p50` / `p95`)** | `sniff` **8.4 / 20.0 ms**<br>`audit` **18.9 / 1,197 ms**<br>`quantify` **34.7 / 1,496 ms** | p95 tail driven by multi-file 4D OME-TIFFs & multi-GB WSI pyramids |
| **Web Studio Stratified Batch (Chrome WebGPU/WASM)** | **22 / 22 (100.00%)** | Median load **290 ms**, 0 page errors across all 8 collections |
| **BBBC039v1 Nuclei Count Correlation (`n = 197`, `23,617` nuclei)** | **$r = 0.9491$, $R^2 = 0.9007$** | Nuclei count correlation (not pixel-level F1@IoU 0.5); MAE `11.13`, median rel. error **`7.43%`**, **`90.4%` within ±15%**, **`97.0%` within ±25%** |
| **BBBC038v1 Fluorescence Count Correlation (`n = 549`)** | **$r = 0.9168$, $R^2 = 0.8405$** | Nuclei count correlation (not pixel-level F1@IoU 0.5); MAE `7.11`, median rel. error **`8.51%`**, **`86.0%` within ±25%** |

![Pixelogy Public Bio-Imaging Benchmark Pass Rates and Format Coverage](benchmarks/public-dataset-pass-rates.png)

---

## 2. Dataset Provenance & Strict Permissive Licensing

To keep Pixelogy 100% commercially safe and MIT-compatible, **every dataset** in this benchmark is verified **CC0 1.0**, **Public Domain (NIH / US Gov)**, **CC-BY-4.0**, or **BSD-3-Clause**. Non-commercial datasets (`LIVECell` CC-BY-NC, `TissueNet`, `PanNuke`, `MoNuSeg`) are explicitly excluded. No large image binaries are committed to the repository; `scripts/verify_public_datasets.py` downloads and caches them outside the repo under `/tmp/pixelogy-public-benchmark/`.

| Collection | License | Files | Size (MB) | Formats | CLI Quantify PASS | Quant `p50` / `p95` (ms) | Source |
| :--- | :--- | ---: | ---: | :--- | :---: | ---: | :--- |
| **Broad `BBBC038v1` Stage-1 Train** | CC0 1.0 | 670 | 62.44 | `png` (670) | **670 / 670 (100%)** | 23.4 / 91.5 | [Broad BBBC038](https://data.broadinstitute.org/bbbc/BBBC038/stage1_train.zip) |
| **Broad `BBBC038v1` Stage-1 Test** | CC0 1.0 | 65 | 9.07 | `png` (65) | **65 / 65 (100%)** | 49.3 / 145.4 | [Broad BBBC038](https://data.broadinstitute.org/bbbc/BBBC038/stage1_test.zip) |
| **Broad `BBBC039v1` U2OS Hoechst** | CC0 1.0 | 200 | 138.54 | `tiff` (200) | **200 / 200 (100%)** | 83.6 / 179.4 | [Broad BBBC039](https://data.broadinstitute.org/bbbc/BBBC039/images.zip) |
| **OME `2016-06` (`tubhiswt-4D/3D/2D` + Artificial)** | CC-BY-4.0 | 93 | 252.96 | `ome_tiff` (93) | **93 / 93 (100%)** | 1,552.6 / 5,190.3 | [OME 2016-06](https://downloads.openmicroscopy.org/images/OME-TIFF/2016-06/) |
| **NIH ImageJ Official Sample Library** | Public Domain | 32 | 128.76 | `jpeg`(14), `image_j_tiff`(13), `gif`(4), `tiff`(1) | **32 / 32 (100%)** | 68.5 / 1,232.9 | [NIH ImageJ](https://wsr.imagej.net/images/) |
| **Broad `BBBC008v1` HT29 Multi-Ch** | CC0 1.0 | 24 | 6.67 | `tiff` (24) | **24 / 24 (100%)** | 56.7 / 146.6 | [Broad BBBC008](https://data.broadinstitute.org/bbbc/BBBC008/BBBC008_v1_images.zip) |
| **OpenSlide Aperio `.svs` Test Suite** | CC0 1.0 | 2 | 62.74 | `aperio_svs` (2) | **2 / 2 (100%)** | 5,774.3 / 7,832.0 | [OpenSlide Aperio](https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/) |
| **scikit-image H-DAB IHC** | No known restrictions / BSD-3 | 2 | 1.21 | `png`(1), `tiff`(1) | **2 / 2 (100%)** | 74.0 / 77.0 | [CMMI / scikit-image `ihc.png`](https://raw.githubusercontent.com/scikit-image/scikit-image/v0.21.0/skimage/data/ihc.png) |
| **Total** | **100% Permissive** | **1,088** | **662.39** | **7 formats** | **1,088 / 1,088 (100%)** | **34.7 / 1,496.2** | All 8 sources above |

### 2.1 Citations & Required Attribution

- **Broad `BBBC038v1` (CC0 1.0):** Caicedo et al., *"Nucleus segmentation across imaging experiments: the 2018 Data Science Bowl,"* *Nature Methods* 16, 1247–1253 (2019), [doi:10.1038/s41592-019-0612-7](https://doi.org/10.1038/s41592-019-0612-7) · [Broad BBBC038](https://bbbc.broadinstitute.org/BBBC038).
- **Broad `BBBC039v1` (CC0 1.0):** We used image set `BBBC039v1` (Caicedo et al., *Cytometry Part A* (2019), [doi:10.1002/cyto.a.23863](https://doi.org/10.1002/cyto.a.23863)), available from the Broad Bioimage Benchmark Collection ([Ljosa, Sokolnicki & Carpenter, *Nature Methods* 9, 637 (2012)](https://doi.org/10.1038/nmeth.2083)) · [Broad BBBC039](https://bbbc.broadinstitute.org/BBBC039). *A rendered view of `bbbc039_u2os_nuclei.tif` appears in the README commercial.*
- **Broad `BBBC008v1` (CC0 1.0):** We used image set `BBBC008v1` (Carpenter et al., *Genome Biology* 7, R100 (2006), [doi:10.1186/gb-2006-7-10-r100](https://doi.org/10.1186/gb-2006-7-10-r100)), available from the Broad Bioimage Benchmark Collection ([Ljosa et al., *Nature Methods* 9, 637 (2012)](https://doi.org/10.1038/nmeth.2083)) · [Broad BBBC008](https://bbbc.broadinstitute.org/BBBC008).
- **OME `2016-06` OME-TIFF Samples ([CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)):** Open Microscopy Environment (OME) Consortium; Linkert et al., *"Metadata matters: access to image data in the real world,"* *J. Cell Biol.* 189(5), 777–782 (2010), [doi:10.1083/jcb.201004104](https://doi.org/10.1083/jcb.201004104) · [downloads.openmicroscopy.org](https://downloads.openmicroscopy.org/images/OME-TIFF/2016-06/). *Used unmodified as external downloaded verification inputs only; no OME-TIFF binaries are redistributed in this repository.*
- **NIH ImageJ Official Sample Images (Public Domain):** National Institutes of Health / Wayne Rasband & contributing labs; Schneider, Rasband & Eliceiri, *"NIH Image to ImageJ: 25 years of image analysis,"* *Nature Methods* 9, 671–675 (2012), [doi:10.1038/nmeth.2089](https://doi.org/10.1038/nmeth.2089) · [wsr.imagej.net/images](https://wsr.imagej.net/images/). *A rendered view of `nih_fluorescent_cells.tif` appears in the README commercial.*
- **OpenSlide Aperio `.svs` Test Suite (CC0 1.0):** OpenSlide / Carnegie Mellon University; Goode et al., *"OpenSlide: A vendor-neutral software foundation for digital pathology,"* *J. Pathol. Inform.* 4, 27 (2013), [doi:10.4103/2153-3539.119005](https://doi.org/10.4103/2153-3539.119005) · [openslide.cs.cmu.edu](https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/). *Used unmodified as external downloaded verification inputs only; not displayed in the README commercial.*
- **scikit-image H-DAB IHC Sample (`ihc.png`, no known copyright restrictions / BSD-3-Clause):** Colonic glands stained with Hematoxylin & FHL2-DAB, acquired at the **Center for Microscopy and Molecular Imaging (CMMI, Université Libre de Bruxelles)** and distributed via `scikit-image` (van der Walt et al., *PeerJ* 2, e453 (2014), [doi:10.7717/peerj.453](https://doi.org/10.7717/peerj.453)). *Rendered view (`cmmi_ihc_hdab.png`) appears in `docs/screenshots/studio-real-histology-hdab.png` and the README commercial.*
- **Beer–Lambert Color Deconvolution Method:** Ruifrok & Johnston, *Anal. Quant. Cytol. Histol.* 23(4), 291–299 (2001).

See also [`NOTICE`](../NOTICE) for consolidated third-party software, font, ICC profile, and dataset attributions.

---

## 3. Quantitative Ground-Truth Accuracy (Zero Deep Learning)

Pixelogy's classical segmentation (`segment_nuclei_watershed`: outlier-robust auto-Otsu + exact Euclidean distance transform + H-maxima watershed) and brightfield color deconvolution (`histology.rs`: Ruifrok & Johnston Beer–Lambert OD unmixing + Hematoxylin watershed) were evaluated **with default parameters and zero per-image tuning** against human-annotated ground-truth instance masks on **867 real fields of view**:

| Benchmark Subset | Fields (`n`) | Ground-Truth Nuclei | Pearson $r$ | $R^2$ | MAE (nuclei) | Signed Bias | Median Rel. Error | Within ±15% | Within ±25% |
| :--- | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **Broad `BBBC039v1` (16-bit Hoechst TIFFs)** | 197 *(3 blank)* | 23,617 | **0.9491** | **0.9007** | 11.13 | -11.07 | **7.43%** | **90.36%** | **96.95%** |
| **Broad `BBBC038v1` Train (Fluorescence)** | 549 | 23,595 | **0.9168** | **0.8405** | 7.11 | -6.36 | **8.51%** | **70.13%** | **85.97%** |
| **Broad `BBBC038v1` Train (Brightfield H&E)** | 121 | 5,866 | **0.7132** | **0.5086** | 23.83 | +9.18 | **29.41%** | 35.54% | 47.11% |
| **Broad `BBBC038v1` Train (Combined)** | 670 | 29,461 | **0.8272** | **0.6842** | 10.13 | -3.56 | **10.00%** | **63.88%** | **78.96%** |

![Ground-Truth Nuclear Count Accuracy on BBBC039 and BBBC038](benchmarks/ground-truth-nuclei-accuracy.png)

### Honest Methodological Notes & Known Classical Limits
- **Count correlation vs. pixel-level object IoU:** The BBBC039v1 (`r = 0.9491`) and BBBC038v1 (`r = 0.9168`) benchmarks above evaluate **per-field nuclei count correlation $r$** and relative count error against human-annotated ground truth, rather than pixel-level instance matching (**F1@IoU 0.5**).
- **BBBC039 (`r = 0.9491`, `97.0%` within ±25%) and debris-clamp disclosure:** Default watershed exhibits a mild `-11.07` nuclei/field under-count bias (~9% of ~120 nuclei/field), primarily from tightly touching mitotic/overlapping nuclei that merge under a single global `h`-depth parameter. The jump from `r = 0.9155` ($R^2 = 0.838$) to **`0.9491`** ($R^2 = 0.901$) followed a general sparse bright-debris quantile clamp fix (`p99.5`/`p99.0` outlier guard strictly during threshold estimation, never mutating pixel values) that was discovered while auditing BBBC039 debris-corrupted fields such as `IXMtest_F22_s6` (which previously produced `pred = 2`). Because this general algorithmic improvement was identified while auditing BBBC039, the post-fix BBBC039 score should be interpreted with that disclosure rather than as a blind held-out split.
- **Engine version parity disclosure:** The 1,088-file V1 baseline in Sections 1 through 5 ran on `pixelogy-hpc 0.1.0`, with 0-bit numerical parity verified against `0.2.0` on the shared deterministic kernels.
- **Audit completion vs. clean pass:** In Section 1, the `1,088 / 1,088` `pixelogy-hpc audit` count reports **completed without crash (including expected exit-4 integrity flags)** on uncalibrated or saturated public test images, not that every raw public file passed all 11 journal rules with exit `0`.
- **BBBC038 Brightfield H&E (`r = 0.7132`, MAE `23.83`):** BBBC038's brightfield split mixes H&E pathology, purple Giemsa smears, low-contrast phase/DIC, and dense overlapping tissue biopsies where a single fixed stain matrix over-splits stromal debris or under-splits clumped dark nuclei. Interactive stain calibration (`Custom` matrix) and threshold tuning in Studio handle heterogeneous clinical slides; classical default parameters establish a deterministic, zero-hallucination baseline.

---

## 4. Runtime Performance & Brightfield Color Deconvolution Fidelity

![Pixelogy CLI Latency and Ruifrok-Johnston OD Reconstruction Fidelity](benchmarks/latency-and-histology-od.png)

- **Fast interactive & HPC throughput:** Median `sniff` completes in **8.36 ms**, `audit` in **18.93 ms**, and full `quantify` in **34.70 ms** across 1,088 real files (`18.05 files/s` wall throughput on 8 workers).
- **True H&E / H-DAB Beer–Lambert OD fidelity:** On verified clinical H-DAB (`ihc_hdab.png` / `ihc_hdab.tif`, 0-bit identical across PNG & TIFF), Ruifrok–Johnston deconvolution achieves **OD RMSE = `0.0453`** (`κ = 6.42`, Positive area `77.8%`, Pixel H-score `152.2`, Nuclear H-score `217.3`, Allred `7/8`, `388` nuclei). On Aperio `CMU-1-Small-Region.svs` (`2220×2967` H&E, `Compression=7 JPEG/RGB`), OD RMSE = **`0.0813`** (`Positive area 62.3%`, `Pixel H-score 73.2`, `audit exit = 0`). Across all 139 brightfield/histology images (including heterogeneous BBBC038 non-H&E purple/phase plates), median OD RMSE is `0.1600`.
- **Large Whole-Slide Pyramid Fallback:** `openslide_aperio/JP2K-33003-1.svs` (`63.8 MB` on disk, `15,374 × 17,497 × 3 = 807 MB` Level-0 JPEG 2000 YCbCr `Compression=33003`) automatically selects pyramid Level 1 (`3,843 × 4,374`) within the bounded `512 MB` OOM safety ceiling, scales physical `MPP` calibration proportionally, and decodes cleanly in both native CLI and browser WebGPU/WASM (`8.3 s`) with zero LGPL `OpenSlide` dependency.

---

## 5. Web Studio Stratified Browser Batch (Chrome WebGPU + WASM)

A stratified sample of **22 real files** spanning all 8 collections (BBBC038 fluorescence & H&E PNGs, BBBC039 16-bit Hoechst TIFFs, BBBC008 multi-channel TIFFs, OME-TIFF `tubhiswt-4D` companion + signed-`i8` `multi-channel-4D-series.ome.tif`, Aperio `.svs` JPEG & JPEG2000 `33003`, NIH `gel.gif`, 5D `mitosis.tif`, 16-bit RGB `hela-cells.tif`, `FluorescentCells.jpg`, `Cell_Colony.jpg`, `blobs.gif`, `embryos.jpg`, and `ihc_hdab.png`) was dropped into the production `apps/web/dist` Studio in headless Chrome:

- **Result:** **22 / 22 PASS (100.00%)**, **0 page errors**, **median load latency `290 ms`** (`p95 = 2,893.15 ms` including multi-megapixel `.svs` slides).
- **Verified key edge cases:**
  - `CMU-1-Small-Region.svs` (`JPEG/RGB Q=30`) & `JP2K-33003-1.svs` (`J2K 33003`) both render true H&E colors in `Histology` mode.
  - `nih_imagej/gel.gif` auto-detects light-background polarity (`Blot & Gel`, non-inverted `Grays`, 5 lanes / 20 peaks).
  - `hela-cells.tif` (16-bit RGB, 12-bit peak `4095`) & `FluorescentCells.jpg` auto-route to `Fluorescence` (Dark Studio, honoring embedded display range).
  - `tubhiswt_C0_TP0.ome.tif` gracefully loads in browser (`partial companion 1/2 C, 1/43 T`), while native CLI auto-loads sibling `C1` from disk.
  - `multi-channel-4D-series.ome.tif` (`SampleFormat=2, BitsPerSample=8` signed `i8`) and big-endian single-strip `PlanarConfiguration=2` `Composite.tif` decode natively with zero errors.

---

## 6. One-Command Reproduction

```bash
# 1. Build & install the release zero-GUI CLI (and optional web dist for the 22-file Playwright batch)
cargo build --release -p pixelogy-cli
cp -f target/release/pixelogy-hpc ~/.cargo/bin/pixelogy-hpc
npm run build

# 2. Download all 1,088 CC0/PD/CC-BY-4.0 files into /tmp/pixelogy-public-benchmark and run V1 verification
python3 scripts/verify_public_datasets.py --workers 8

# 3. Run the V2 public dataset verification suite (3D, Pixel RF, EM, Microbio, Pathology RUO, Manuscript Integrity, DICOM/NIfTI/AVI)
python3 scripts/verify_v2_public_datasets.py --cli ./target/release/pixelogy-hpc

# 4. Regenerate the 3 publication-quality 300-dpi PNG figures in docs/benchmarks/
python3 scripts/plot_public_verification.py
```

Add `--skip-web` to run the 1,088-file headless CLI suite without Playwright, or `--skip-download` to re-run against the local `/tmp/pixelogy-public-benchmark` cache.

---

## 7. V2 Public Dataset Verification (`pixelogy-hpc v2` & `scan-manuscript`)

> **82 / 82 checks PASS (100.0%)** in **`100.39 s`** wall time across **65 V2 engine execution/determinism checks**, **9 medical/video codec checks**, and **8 manuscript integrity stress tests** on strictly permissive (**Public Domain / CC0 1.0 / CC-BY-4.0 / BSD-3 / MIT**) public datasets cached under `/tmp/pixelogy-public-benchmark/`, with **0 panics/crashes**, **0 NaN/Inf outputs**, **22 / 22 permanent RUO notices verified**, median engine latency **`80.33 ms`** (`p95 = 1,774.77 ms`, `max = 17,060.94 ms`), **0/10 lossless manuscript false positives** on distinct real `BBBC039v1` TIFFs, and **5/5 recall** on controlled adversarial fault injections.

- **Engine version scope:** `docs/benchmarks/V2_PUBLIC_VERIFICATION_VERDICT.json` ran on **`pixelogy-hpc 0.1.0`** (`2026-12-20T16:15:18Z`), predating the `v0.2.3` pathology AI engines (`similar-tissue`, `tumor-margin-bands`, `register-slides`, `smart-wand`, `pixelogy_slide_embeddings_mil`, `pixelogy_phenotype_cells`) and the Hamamatsu `.ndpi` / 3DHISTECH `.mrxs` WSI decoders.
- **Scope clarity (Accuracy vs. Execution Smoke Checks):** Ground-truth biological accuracy against human-annotated masks is reported in Section 3 (`BBBC039v1` `r = 0.9491`, `BBBC038v1` Fluo `r = 0.9168`, H&E `r = 0.7132`) and in Section 7.2 for Random Forest held-out transfer (`BBBC039` GT `4.53%` vs pred `4.48%`). Several V2 sub-assay runs in Section 7 (such as Kirby-Bauer on `Dot_Blot.jpg`, Comet on undamaged nuclei, and IHC Ki-67 on H&E slides) verify crash-free, finite, deterministic real-image execution and RUO enforcement rather than ground-truth assay accuracy on specialized clinical cohorts. For proprietary vendor containers, `.czi`, `.nd2`, and `.lif` have been verified on 13 published Zenodo microscopy records (21 real instrument files via Issue #7), while `.qptiff`, `.gel`, LI-COR, OME-Zarr, AVI, `.scn`, `.lsm`, `.ndpi`, `.mrxs`, `.oir`, `.vsi`, and `.oib` remain synthetic-test-only until validated on real vendor captures.

- **Machine-readable V2 verdict:** [`docs/benchmarks/V2_PUBLIC_VERIFICATION_VERDICT.json`](benchmarks/V2_PUBLIC_VERIFICATION_VERDICT.json)
- **Reproducible V2 runner:** [`scripts/verify_v2_public_datasets.py`](../scripts/verify_v2_public_datasets.py)
- **Transparency on data origin:** All 3D Z-stack, pixel classifier, EM, microbiology, FISH, comet, IHC/histology, DICOM/NIfTI codec, and manuscript negative-control runs execute directly on **unmodified real public archives**. Manuscript positive controls apply **controlled adversarial fault injections** to real Public Domain NIH `blobs.gif` and `gel.tif` in `/tmp/`. AVI codec checks use **controlled standard `MJPG` and `BI_RGB` RIFF/AVI round-trips** encoded from real Public Domain NIH `confocal-series.tif` frames. Cavalieri stereology and 3D tumor VOI runs apply derived/geometric binary masks over real Public Domain NIH `mri-stack.tif` and MIT NiBabel `anatomical.nii`.

### 7.1 Suite Summary

| V2 Suite | Pass Rate | Median Latency | Headline Verified Metrics |
| :--- | :---: | ---: | :--- |
| **1. Real 3D Z-Stacks (`deconv`, `objects3d`, `vesselness`)** | **10 / 10 (100%)** | `1,180.71 ms` | RL 3D sharpening **`1.37×–1.41×`** (`confocal-series.tif`, `mitosis.tif`, OME-TIFF) with **`0.00%–0.030%`** flux error; 2D BBBC039 **`1.21×`** (`0.008%` flux error); 2D/3D Frangi & 3D watershed morphometry |
| **2. Classifier, EM, Microbio, FISH *(RUO)* & Comet** | **33 / 33 (100%)** | `59.07 ms` | RF Pixel Classifier OOB **`95.67%–99.58%`** in `40.28–172.58 ms` (held-out BBBC039 transfer: GT `4.53%` vs pred **`4.48%`** in `148.80 ms`); EM vesicles (`5–2,993` particles) & FFT d-spacing (`3.0–10.7 nm`); Microbio (plaques, ELISPOT, X-Gal, Transwell, Organoid); FISH *(4/4 RUO)* & Comet |
| **3. Histology, IHC & Cavalieri Stereology *(RUO)*** | **14 / 14 (100%)** | `77.51 ms` | CMMI `ihc.png` (all 4 IHC modes: Ki-67 `H=217.3`, HER2 `2+`, Allred `7/8`, PD-L1 `TPS 28.2% / CPS 100.0`, OD RMSE **`0.0453`**, `65.91–81.69 ms`) + all 5 special stains (`66.73–116.21 ms`); Aperio `CMU-1-Small-Region.svs` (`1,177.50–1,637.75 ms`); Cavalieri on `mri-stack.tif` (`12.99 ms`); **14/14 RUO verified** |
| **4. Manuscript Integrity Stress Test (`scan-manuscript`)** | **8 / 8 (100%)** | `1,175.72 ms` *(pos)* | **0.0% FP** on 10 distinct real `BBBC039v1` 16-bit TIFFs (`exit 0`, `0` matches, `0` seams, `41,564.11 ms`) & 10 mixed real images (`--no-splice`, `exit 0`, `3,455.16 ms`); **100.0% recall (5/5, `exit 4`)** on exact copy (`NCC 1.0`), 90° rot (`NCC 1.0`), H-flip (`NCC 1.0`), `160×160` crop (exact bbox `NCC 1.0`), vertical blot splice on `gel.tif` (exact `x=138`, `z=40.469`, `seam_count=17` in the `0.1.0` run); `--allow-flagged` → `exit 0` (`4,475.89 ms`) |
| **5. Medical/Video Codecs & Preclinical *(RUO)* / Physio / MolBio** | **17 / 17 (100%)** | `23.02 ms` *(eng)* | **7 / 7** real unmodified DICOM/NIfTI (`ct.dcm`, `ct2.dcm`, `im2.dcm`, `cardio.dcm`, `anatomical.nii`, `example4d.nii.gz`, `example_nifti2.nii.gz`, quantify `4.65–169.32 ms`) + **2 / 2** `MJPG`/`BI_RGB` AVI round-trips (quantify `43.33–53.26 ms`, sniff `6.56–41.51 ms`); Preclinical `micro-ct`/`tumor3d`/`ivis` *(4/4 RUO)*, Physio `beat`/`plant`, MolBio `tlc`/`cytokine-array` |

### 7.2 Selected Per-Workflow Verified Highlights

| Workflow / Assay | Real Public Dataset (License) | Origin | Key Verified Output | Latency |
| :--- | :--- | :--- | :--- | ---: |
| `v2 deconv` (3D RL + TV) | NIH `confocal-series.tif` (`400×400×25`, PD) | Unmodified | Sharpening **`1.405×`**, flux err **`0.030%`** | `17,060.94 ms` |
| `v2 deconv` (3D RL) | NIH `mitosis.tif` (`171×196×5`, PD) | Unmodified | Sharpening **`1.384×`**, flux err **`0.0017%`** | `1,789.39 ms` |
| `v2 deconv` (3D RL) | OME `multi-channel-z-series.ome.tif` (`439×167×5`, CC-BY-4.0) | Unmodified | Sharpening **`1.368×`**, flux err **`0.000%`** | `2,754.85 ms` |
| `v2 objects3d` | NIH `confocal-series.tif` (`400×400×25`, PD) | Unmodified | `29` 3D objects, median sphericity **`0.6472`** | `760.42 ms` |
| `v2 vesselness` (2D / 3D) | NIH `Rat_Hippocampal_Neuron.tif` (`512×512`, PD) | Unmodified | Max response **`0.5967`** (`σ = 1, 2, 3`) | `79.83 ms` |
| `v2 classify-pixels` (RF) | Broad `BBBC039v1` (`3` fields + held-out transfer, 300 sparse GT pixels, CC0) | Unmodified | OOB **`96.67%–99.33%`**; held-out transfer GT `4.53%` vs **`4.48%`** | `148.80–172.58 ms` |
| `v2 classify-pixels` (RF) | Broad `BBBC038v1` (Fluo & H&E, CC0) & NIH `blobs.gif` (PD) | Unmodified | OOB **`97.33%`** (Fluo), **`95.67%`** (H&E), **`99.58%`** (`blobs.gif`) | `40.28–90.48 ms` |
| `v2 em` (`vesicles` & `fft-dspacing`) | NIH `TEM_filter_sample.jpg`, `SmartSEMSample.tif`, `Diatoms.jpg` (PD) | Unmodified | `40`–`806` particles; Bragg/periodic `d = 3.00–10.69 nm` | `35.95–263.48 ms` |
| `v2 pathology` (`ihc` + `stain`) *(RUO)* | CMMI `ihc.png` (BSD-3) & Aperio `CMU-1-Small-Region.svs` (CC0) | Unmodified | Ki-67/HER2/Allred/PD-L1 + 5 stains; **RUO verified**; OD RMSE **`0.0453`** | `65.91–1,637.75 ms` |
| `v2 preclinical` (`micro-ct`, `ivis`, `tumor3d`) *(RUO)* | NiBabel `anatomical.nii` (MIT), NIH `mri-stack.tif` & `PET_Scan.gif` (PD) | Unmodified / VOI mask | `BV/TV 68.25%`, `Tb.Th 84.3 µm`; IVIS `35,913 p/s`; **RUO verified** | `6.64–6,363.56 ms` |
| `scan-manuscript` (Neg. Control) | 10 distinct Broad `BBBC039v1` 16-bit TIFFs (CC0) | Unmodified | **`exit 0`**, `0` matches, `0` seams (**`0.0%` FP**) | `41,564.11 ms` |
| `scan-manuscript` (Pos. Control) | NIH `blobs.gif` & `gel.tif` (PD, 5 injected faults) | Controlled fault injection | **`exit 4`**, **`5 / 5 (100.0%` recall)**: `NCC 1.000` (dup/rot90/flipH/crop), blot splice at exact `x = 138` (`z = 40.469`, `seam_count = 17` in `0.1.0`) | `315.11–2,897.54 ms` |

### 7.3 Newly Cited Permissive Dataset Attribution & Observed Compatibility Notes

- **NiBabel Neuroimaging Test Volumes (MIT License):** `anatomical.nii`, `example4d.nii.gz`, and `example_nifti2.nii.gz` from NiBabel (Brett et al., [doi:10.5281/zenodo.591597](https://doi.org/10.5281/zenodo.591597) · [github.com/nipy/nibabel](https://github.com/nipy/nibabel/tree/master/nibabel/tests/data)). *Used unmodified as external downloaded NIfTI-1/NIfTI-2 verification inputs only.*
- **NIH ImageJ Official Medical DICOM Samples (Public Domain):** `ct.dcm`, `ct2.dcm`, `im2.dcm`, and `cardio.dcm` ([wsr.imagej.net/images](https://wsr.imagej.net/images/)).
- **Honest real-world compatibility notes observed during V2 verification:**
  1. *Blot-splice seam detector on lossy 8-bit JPEG/GIF:* 1D vertical/horizontal blot-splice seam detection produces **0.0% FP** on lossless 16-bit scientific TIFFs (`BBBC039v1`), whereas 8-bit JPEG/GIF images exhibit 8×8 DCT block boundaries and zero-MAD quantized flat backgrounds that can elevate seam Z-scores; blot-splice scanning should target lossless TIFF/PNG blots, while `--no-splice` provides **0.0% FP** cross-/intra-panel duplication screening across mixed JPEG/GIF/PNG/TIFF figures.
  2. *Legacy QuickTime `'jpeg'` AVI & dual-personality TIFF+DICOM polyglots:* NIH ImageJ's legacy `jpeg.avi` uses lowercase QuickTime FourCC `'jpeg'` (handler `'DIB'`), whereas Pixelogy's clean-room AVI decoder targets standard `'MJPG'`, `'BI_RGB'`/`'DIB'`, and `'Y800'`/`'GREY'` streams (verified via MJPG & BI_RGB round-trips from real NIH `confocal-series.tif`). Similarly, dual-personality TIFF+DICOM polyglot test files (`II*\0` TIFF header inside the 128-byte DICOM preamble before `DICM`) match offset-0 TIFF before offset-128 DICOM in the magic-byte router, while all 4 standard PS3.10 NIH ImageJ DICOMs decode natively.
