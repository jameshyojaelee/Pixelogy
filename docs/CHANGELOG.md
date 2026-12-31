# Changelog

All notable changes to **Pixelogy** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Pixelogy adheres to strict MIT / permissive licensing (`0%` GPL/LGPL/non-commercial dependencies) and deterministic `#![forbid(unsafe_code)]` Rust math across Desktop, WASM, and HPC CLI.

---

## [Unreleased] / [0.2.5] - 2026-12-31

### 2D/3D Nuclear Accuracy, IHC Pathology Grading (RUO), Forensics & Hardening
- **2D Fluorescence & Brightfield Nuclear Watershed (`microscopy.rs`, `histology.rs`):** Improved pure-Rust zero-ML nuclear segmentation to **`AP@0.5 = 0.8618`** (`PQ = 0.8447`, `F1@0.5 = 0.9224`, `F1@0.75 = 0.8704`, `AJI = 0.8555`, `Dice = 0.9622`, count Pearson **$r = 0.9824$**) on Broad `BBBC039v1` (`200` fields, `23,617` nuclei), **`AP@0.5 = 0.7931`** (`PQ = 0.7447`, `F1@0.5 = 0.8685`) on `BBBC038v1` train fluorescence (`n = 549`), **`AP@0.5 = 0.6639`** (`r = 0.9791`) on held-out `BBBC038v1` Stage-1 test fluorescence (`n = 53`), and **`AP@0.5 = 0.4907`** (`PQ = 0.4729`, `F1@0.5 = 0.6383`, `Dice = 0.8187`, `r = 0.9368`, up from `0.2196`) on `BBBC038v1` brightfield H&E (`n = 121`). Single-thread 2D fluorescence median latency is **`100.7 ms` wall / `80.0 ms` CPU** (`21.0 MB` peak RSS) across 50 `BBBC038` images.
- **Ki-67 & HER2 IHC Pathology *(RUO)* (`histology.rs`, `pathology.rs`, `v2_commands.rs`):** Reduced DeepLIIF breast Ki-67 MAE to **`4.93` percentage points** (`r = 0.9629`, `0.0%` false-100% tiles, median nuclear recall `0.750`, median Ki-67+ recall `0.833`) across `451` combined tiles (`3.72 pp` val-66, `5.13 pp` train-385, `4.75 pp` unaugmented base-41; cross-organ bladder/lung OOS `n = 91`: `7.70 pp`, `r = 0.9573`), with optional external/BYO-ONNX `--mask` support. Upgraded ADEL HER2 grading across **`418` slides *(RUO)*** from `0.362` to **`0.696` 4-class accuracy**, **`0.826` quadratic weighted kappa** (up from `0.553`), **`0.825` 3+ recall** (up from `0.058`), and **`0.940` binary 3+ accuracy** (up from `0.767`).
- **3D Volumetric Speed, Memory & Calibration Honesty (`objects3d.rs`, `v2_commands.rs`):** Preserved lateral physical scale internally for H-maxima/EDT defaults on deep 3D stacks lacking embedded Z-spacing while strictly emitting `"calibrated": false`, `"voxel_size_um": null`, and zero fabricated physical units. On `BBBC024` simulated 3D LZW stacks (`c00` `n = 30`, `600` nuclei), `v2 objects3d` achieves **`F1_centroid = 0.9992`**, **`F1_bbox_iou50 = 0.9992`** (`29/30` exact stack counts), in **`10.47 s` median wall / `10.03 s` CPU** (`1.02 GB` peak RSS) vs. **`38.65 s` wall / `30.82 s` CPU** (`2.92 GB` RAM) for `scikit-image` (`3.1×` faster CPU, `2.85×` lower RAM).
- **Manuscript Forensics & Multi-Panel Composites (`manuscript_scanner.rs`):** Achieved **`0 / 30` (`0.0%`) clean FPR and `100.0%` (`56 / 56`) duplicate recall** across zero-gutter (`0 px`) and padded (`6 px`) 3-panel composites, **`0 / 60` (`0.0%`) clean FPR and `94.07%` (`111 / 118`) recall** on multi-modality composites, **`0 / 28` (`0.0%`) clean FPR and `90.24%` (`37 / 41`) recall** on adversarial transforms, and **`0 / 120` (`0.0%`) lossless 16-bit TIFF FPR** (single `696×520` panel median `6.35 s` 1-thread vs. `68.42 s` mean/case in `v0.2.4`).
- **CLI, Codec & Export Hardening (`quantify.rs`, `batch.rs`, `lib.rs`, `pixelogy-codecs`, `pixelogy-export`):** Added per-frame lossless binary wound-mask PNG export for `quantify --mode wound --mask-out-prefix`, mode-aware working-set RAM estimation (`~60 B/px + 32 MiB`) for `--max-memory-mb` pre-flight refusal (`exit 3`, `13.8 MB` peak RSS on 4K u16 TIFF under a 512 MB cap), full-resolution Olympus `.vsi`/`.ets` decoding (`366 / 368` real cached bio-imaging files decoded cleanly, `2` proprietary `.oir` returning `exit 3` `ExternalBridgeRequired`), and strict PLOS `>= 8 pt` figure font enforcement (`exit 4` on `7 pt`).

### Pathology, LZW Codec & Scanner Hardening (`2a3a42b`)
- **Dual-Channel Ki-67 & Anti-Shattering Brightfield H&E (`histology.rs`, `pathology.rs`):** Fixed pure-DAB nuclear drop in Ki-67 IHC scoring (`0%` false-100% tiles) and suppressed brightfield chromatin over-splitting, nearly doubling classical zero-ML `BBBC038v1` brightfield H&E `AP@0.5` from `0.2196` to **`0.4232–0.4254`** (`PQ = 0.4377`, `Dice = 0.7906`).
- **Adversarial LZW TIFF & Multi-Modality Forensics (`tiff_io.rs`, `manuscript_scanner.rs`):** Hardened pure-Rust 16-bit LZW early-change/EOI bit-width boundaries and suppressed cross-modality blot/histology/microscopy scanner false positives.

### 6-Pillar V&V Suite, Windows `.bmp`, Calibration Honesty & Signed Updater (`cd488d8`)
- **31-Codec × 14-Domain Comprehensive V&V Suite:** Added 6-pillar reproducible V&V harness (`scripts/vv/run_all.py`, `docs/VALIDATION_MATRIX.md`, `143/144` executed checks PASS), pure-Rust Tier-1 Windows `.bmp` decoder, TIFF `ResolutionUnit=1` unitless calibration honesty, OME-TIFF missing-companion local-IFD fallback, Olympus `.vsi` placeholder OME-XML disambiguation, OME-Zarr HCS plate root & `uint32` label decoding, Ed25519-signed Tauri in-app updater manifest checks (`version`/`os`/`arch`), and anonymous cookie-free Web Studio `studio_open` session ping.

### Documentation, Scientific Honesty & UX Hardening
- **RUO, Privacy, Licensing & Signing Transparency:** Added explicit inline `(RUO)` tags across `README.md`, accurately documented V2 CLI/JSON/MCP `ruo_notice` scope vs. V1 OD primitives, documented transparent privacy disclosures covering the Web Studio `studio_open` ping and Desktop signed-updater manifest check (`NOTICE`, `.github/SECURITY.md`, `README.md`, `USER_GUIDE.md`, `llms.txt`), clarified MIT core + permissive transitive crates (`MPL-2.0` desktop-isolated) + Linux system GTK/WebKitGTK linkage, and distinguished ad-hoc `.dmg` downloads from Ed25519-signed in-app updates (`apps/web/download/index.html`).
- **Benchmark Taxonomy, BYO-ONNX Fixes & First-Run CLI Examples:** Separated `T1a` ground-truth benchmarks from `T1b` format/execution checks (removing screen-DPI calibration citations), labeled `BBBC024` & `BBBC035` as simulated 3D phantoms (`T2`) vs. real wet-lab confocal stacks (`BBBC034`, NIH ImageJ), reconciled all 31 codec tiers across 5 docs, fixed `Spotiflow` `out["heatmaps"][0]` and 3-channel vs. 1-channel `InstanSeg` CLI examples in `docs/BYO_ONNX_EXPORT_GUIDE.md`, and added copy-paste first-run CLI examples.

---

## [0.2.4] - 2026-12-29

### Real-Instrument Codecs, Bidirectional QuPath/Fiji Interop, Security & Scientific Metrology Hardening
- **Real-Instrument Microscopy Codecs (Issue #7):** Fixed Zeiss `.czi` (`ZISRAWDIRECTORY` segment header + scoped channel/distance XML parsing), Nikon `.nd2` (`eCompression` 0=zlib / 1=lossy / 2=uncompressed, real `CLX_LEVEL` framing, `SLxExperiment` Z/T loops, BGR-to-RGB color brightfield, nested camera `uiComp` guard), and Leica `.lif` (depth-scoped `<Element>` XML tracking preventing nested ROI/attachment `MemoryBlockID` clobbering + IEEE-754 `F16` decoding). Verified across 13 published Zenodo microscopy records (21/21 real `.czi`, `.nd2`, and `.lif` files). Hardened LIF, MRXS, OME-TIFF, CZI, ND2, NIfTI, NDPI, SVS, bounded file reads, publication package provenance, and canonical DAG ordering.
- **Bidirectional QuPath `.geojson` & Fiji `.roi`/`.zip` Interop:** Added full QuPath GeoJSON import and export (including interior hole rings mapped to `subtractPoints` and classification colors/names) and full-type Fiji `.roi` / `RoiSet.zip` import and export across Rust, WASM, and Web Studio (`Workbench` ROI Manager + drawer), plus ImageJ subpixel/large-coordinate (`>32,767 px`) encoding.
- **Privacy Shield, Plugin Sandbox & Desktop IPC Hardening:** Defaulted Desktop, MCP, and cloud agent installs to `metrics_only_redaction` with a monotonic upward floor; hardened Browser and Node plugin sandboxes against regex-lexer IIFE breakout and pre-validation raw-pixel transfer; replaced `curl -L` ONNX downloads with HTTPS-only redirect-validated, byte-capped streaming; fixed ChatGPT connector shell quoting, AI CLI secret/path redaction and `attachments` gating, Tauri `O_NOFOLLOW` file safety, MCP HTTP timeouts/413/CORS, and `AsyncLocalStorage` per-request V2 QC state.
- **Scientific Metrology, Honesty & Transpiler/Bridge Fixes (PRs #5/#6):** Fixed 6x to 144x downsampled 3D/time-lapse voxel scaling in Studio WASM panels; removed silent synthetic fallbacks and tautological pathology auto-labels; eliminated fabricated physical calibration defaults across Rust engines, CLI, and Web Studio; calibrated exported scale bars to the actual clipped/rounded raster width (PR #5) and exact pixel-edge Magic Wand / hole-preserving measurements (PR #6); fixed HER2 sector coverage, membranous DAB hematoxylin-only segmentation, `wasm32` EDT overflow, `.ijm` `redirect=[rawTitle]` + Python 3D/RGB transpilation, and SigCurve/FlowCyto/pStash bridge contracts.
- **Core Engine & Forensics Hardening:** Fixed MIL slide-grouped cross-validation, registration convergence and JSON structural validation, empty-arena freezing, N/C zero-cytoplasm floor, apoptotic sub-G1 vs G1 peak assignment, manuscript scanner scale/inversion/splice gates and parameter-bound provenance hashes, Costes/Otsu/FRAP/scratch-wound/RECIST/FLIM edge cases, and aligned docs, benchmark scripts, `NOTICE`, and `tauri-plugin-pixelogy` license/release checks.

---

## [0.2.3] - 2026-12-29

### Whole-Slide Pathology AI, Multi-Modality Embeddings, Registration & WSI Codecs
- **Pure-Rust WSI Codecs (`crates/pixelogy-codecs`):** Added clean-room Hamamatsu `.ndpi` (BigTIFF/JPEG multi-resolution pyramid with macro/map lens filtering) and 3DHISTECH MIRAX `.mrxs` (`Slidedat.ini` + `Index.dat` + `DataXXXX.dat` with strict directory confinement) decoders with zero LGPL OpenSlide linkage.
- **Tumor-Margin Signed Distance Bands (`crates/pixelogy-engine/src/spatial.rs`):** Added exact $O(W \times H)$ Felzenszwalb-Huttenlocher signed Euclidean distance transforms, polygon rasterization, and band area / phenotype density tables (`cells/mm^2` when calibrated; explicit `null` physical-unit refusal when uncalibrated).
- **Tissue Patch Embeddings, Morphology Search & Slide Attention-MIL (`crates/pixelogy-engine/src/embeddings.rs`):** Added brightfield optical-density and multiplex-IF multi-scale patch descriptors, 1-click "Find Similar Tissue" cosine search, 3-channel PCA RGB maps, deterministic k-means clustering, and pure-Rust gated Attention-MIL with automatic slide-level cross-validation.
- **Cell Phenotyping with Leakage-Resistant Validation (`crates/pixelogy-engine/src/phenotyper.rs`):** Added core + microenvironment ring feature extraction and multi-class cell phenotyping with contiguous spatial-gap buffer holdout (`spatial_block_gap`) and leave-slide-out holdout validation.
- **Multi-Stain Serial-Section Registration (`crates/pixelogy-engine/src/registration.rs`):** Added stain-invariant Sobel FFT rigid alignment + Jacobian-guarded local non-rigid warp across H&E, IHC, and multiplex IF serial sections, with plane warping and QuPath `.geojson` ROI transfer.
- **Edge-Aware Smart Tissue Wand (`crates/pixelogy-engine/src/wand.rs`):** Upgraded the Studio Magic Wand (`W`) with multi-channel seeded region growing, Sobel edge-barrier snapping, interior hole filling, Moore contour tracing, and Ramer-Douglas-Peucker simplification.
- **Opt-In Permissive ONNX URL Installer & MCP/CLI Parity:** Added a Desktop opt-in HTTPS ONNX installer (hard-blocked in Air-Gapped mode; allowlisted hosts + mandatory pinned SHA-256 + SPDX permissive check), 4 new `pixelogy-hpc v2` subcommands (`similar-tissue`, `tumor-margin-bands`, `register-slides`, `smart-wand`), and 6 new closed-schema MCP tools (**51 MCP tools** total).

---

## [0.2.2] - 2026-12-26

### Copilot Streaming, Performance & Citation
- **Live Claude CLI Streaming:** Added streaming output with reasoning/tool phase indicators and elapsed timers for personal Claude CLI runs in the Desktop Copilot drawer.
- **Faster Builds, Typechecks & CI:** Added `opt-level = 2` for dev Rust dependencies in `.cargo/config.toml` and `apps/desktop/src-tauri/Cargo.toml`, reused compiled `native_parity_dump` binaries in Vitest parity runs, parallelized `npm run typecheck` across all 7 TypeScript workspaces, capped Vitest forks, and split CI into parallel `nextest`/`mold`, WASM/Web, and Desktop jobs with job timeouts.
- **Citation & Docs:** Added `CITATION.cff`, Zenodo DOI (`10.5281/zenodo.25662509`), updated README commercial video, and synced the user guide book.

---

## [0.2.1] - 2026-12-25

### Metrology, Publication Export & Security Hardening
- **Calibration & Quantitative Metrology:** Enforced `um_per_px: null` (with explicit physical-unit refusals rather than `1.0` fallbacks) on uncalibrated images, added blot SNR and background-oversubtraction guards, improved dark-on-light blot polarity handling, enforced calibrated scale-bar geometry, and tightened Aperio `.svs` associated-IFD classification.
- **Publication Export & Cross-Studio Handoffs:** Added spec-locked `osi.panel.svg/1` and `osi.panel.svg-raster/1` vector handoff bundles with XML/SVG sanitization and PHI metadata scrubbing, fixed 16-bit TIFF raster compositing and overlay z-order, and aligned handoff envelopes to `osi-handoff-v2`.
- **AI Model Picker & Security:** Added multi-generation model and reasoning-effort pickers (including Claude 5.5 and Claude 5 presets with Claude 5.6 science warning chips), tightened MCP closed schemas (`UNKNOWN_ARGUMENT` rejections), per-launch `0600` bearer tokens, atomic symlink-safe file I/O, and `Summary-Only` default MCP privacy.
- **Desktop Release Check & iOS Module:** Added native release checking via `/api/updates/pixelogy` (blocked in Air-Gapped mode), added the decoupled `tauri-plugin-pixelogy` iOS studio module and mobile responsive layout, and respected imported PNG display alpha without altering raw measurements.

---

## [0.2.0] - 2026-12-20: Pixelogy V2

### Clean-Room Vendor, Medical & Video Codecs
- **Pure-Rust Vendor Microscopy & Blot Decoders (`crates/pixelogy-codecs`):** Added clean-room decoders and magic-byte routing for Nikon `.nd2`, Leica `.lif`, Bio-Rad `.scn`, Zeiss `.lsm` (`CZ-LSMINFO` tag `34412`), and Olympus `.oir` / `.vsi` / `.oib`.
- **Medical & Video Formats:** Added pure-Rust NEMA DICOM PS3.10 (`.dcm`), NIfTI-1 / NIfTI-2 (`.nii` / `.nii.gz`), and RIFF/AVI (`.avi` `MJPG` / `BI_RGB` / `Y800`) decoders, plus a browser frame-sampling video loader (`apps/web/src/lib/video.ts`) for `.mp4` and `.webm`.

### 3D Compute Engines, Interactive Pixel Classifier & Local BYO-ONNX
- **3D Deconvolution, Morphometry & Vesselness (`crates/pixelogy-engine`):** Added pure-Rust 2D/3D Richardson–Lucy deconvolution (`deconv.rs`, Gaussian/Gibson–Lanni PSF + TV regularization), 3D connected-components/watershed morphometry (`objects3d.rs`, volume $\mu\text{m}^3$, surface area, sphericity), and multi-scale 2D/3D Frangi vesselness/tubeness (`vesselness.rs`).
- **Interactive Brush-to-Train Random Forest Pixel Classifier (`pixel_classifier.rs`):** Added deterministic `ChaCha8Rng` multi-scale feature extraction (Gaussian, LoG, Hessian eigenvalues, Sobel gradient, local std), OOB accuracy reporting, probability maps, and reusable saved model transfer.
- **Local Bring-Your-Own-ONNX Runtime (0 Bundled Weights):** Integrated MIT/Apache `tract-onnx` inference and a desktop model manager (`~/.pixelogy/models/`) with pure-Rust Tier A decoders (`InstanSeg 2D`, `Spotiflow 2D`, `StarDist 2D`, `CAREamics 2D` Hann-blended denoising, `PanSeg 2D` / `nnU-Net v2 2D` boundary watershed), Tier B opt-in browser `onnxruntime-web` / planned native GPU templates (`Meta SAM 2`, `CellSeg3D WNet3D`, `Spotiflow 3D`, `PanSeg 3D`, `Trackastra BYO`), and mandatory manifest metadata lint + constant-time SHA-256 byte integrity checks.

### Local Manuscript Integrity Scanner & Molecular / Cell Biology Engines
- **Local Manuscript Integrity Scanner (`manuscript_scanner.rs`):** Added cross-panel, cross-folder, and intra-panel duplication detection across $0^\circ/90^\circ/180^\circ/270^\circ$ rotations, horizontal/vertical flips, and partial crops via multi-scale perceptual hashing + NCC, plus 1D vertical/horizontal blot-splice seam detection.
- **Molecular Biology Suite (`molbio.rs`):** Added EMSA / Gel-Shift (bound/unbound fraction + Hill $K_d$), 2D-PAGE / DIGE cross-gel spot matching, Cytokine / Proteome Array Profiler (tilted-grid auto-registration & normalization), and TLC plate quantifier ($R_f$ & integrated area).
- **Cell Biology Suite (`cellbio.rs`):** Added RNAscope / smFISH / DNA-FISH *(RUO)* dots-per-cell & dual-probe ratio/break-apart analysis, Comet Assay (% Tail DNA, Tail Length, Olive Tail Moment), and FRAP double-normalized nonlinear recovery fitting ($M_f, t_{1/2}$).

### Microbiology, Pathology (RUO), EM, Physiology & Preclinical / Biophysics
- **Microbiology & Plates (`microbio.rs`):** Added Kirby–Bauer disk diffusion, viral plaque / FFU (PFU/mL), Blue–White (X-Gal) & GFP colony screening, 96-well ELISPOT / FluoroSpot, hemocytometer & Trypan Blue viability, Transwell invasion (pore rejection), and organoid core–shell radial viability.
- **Histology, IHC & Stereology *(RUO)* (`pathology.rs`):** Added IHC scoring (Ki-67, HER2 0–3+, ER/PR Allred, PD-L1 TPS/CPS), 5 brightfield stain presets (Masson's Trichrome, Picrosirius Red, Oil Red O, Alizarin Red, SA-$\beta$-gal), and Cavalieri + Optical Fractionator stereology with permanent RUO notices.
- **EM, Physiology & Bioengineering (`em.rs`, `physiology.rs`):** Added TEM/SEM mitochondria, myelin g-ratio, vesicle/nanoparticle sizing, and 2D FFT radial $d$-spacing; cardiomyocyte/cilia beat kinetics, overhead arena behavior tracking, CASA motility (VCL/VSL/VAP), dendritic spine typing, miniscope spatial footprints, plant root/leaf morphology, and microfluidic droplet CV% / contact angle.
- **Preclinical 3D *(RUO)* & Biophysics (`preclinical.rs`, `biophysics.rs`):** Added IVIS bioluminescence/fluorescence photon flux, Micro-CT bone morphometry (BV/TV, Tb.Th, Tb.Sp, Tb.N, BMD) & 3D tumor volume *(RUO)*, plus FLIM phasor/lifetime decay and SMLM DBSCAN clustering & Fourier Ring Correlation (FRC).

### Sandboxed Plugin SDK, 8-Mode Studio UI & CLI / MCP Parity
- **Sandboxed `@pixelogy/plugin-sdk`:** Shipped Worker + VM sandboxed JS/WASM plugin runtime (`definePixelogyPlugin`), immutable read-only `RawPlaneView`, permissive SPDX allowlist enforcement, non-destructive overlays/tables, 2 built-in reference plugins (`radial-intensity-profile`, `line-gradient-profile`), and `pixelogy plugin list|validate|run`.
- **8-Mode Studio Workbench (`apps/web`):** Reorganized Studio into 8 clean Studio Modes with an Assay Sub-Picker, interactive brush-painting classifier canvas, manuscript integrity multi-panel viewer, stereology/arena/V2 inspector drawers, and permanent RUO notices on clinical/preclinical views.
- **Full CLI & MCP Parity:** Exposed `pixelogy-hpc scan-manuscript`, `pixelogy-hpc models`, and `pixelogy-hpc v2` (18 native engines; 17 in `@pixelogy/cli` Node/WASM), mirrored V2 commands in `@pixelogy/cli` (`scan-manuscript`, `v2`, `plugin`, `models`), and expanded `@pixelogy/mcp-server` from 30 to **45 MCP tools** (including `pixelogy_models_list` and `pixelogy_models_inspect`) while preserving the 3-Tier Air-Gapped Privacy Shield.

### Public Dataset Verification, Security Hardening & Packaging
- **Public Dataset Verification (`docs/PUBLIC_DATASET_VERIFICATION.md`):** Verified **82 / 82** V2 checks PASS (`100.0%`) on strictly permissive public datasets (Public Domain, CC0 1.0, CC-BY-4.0, BSD-3, MIT) alongside **1,088** V1 files (**1,170 total runs · `100.0%` pass · `0` crashes · `0` NaN/Inf**; `22/22` RUO verified; `5/5` fault-injection recall & `0/10` lossless TIFF FP on real-image manuscript scans).
- **Automated Quality Gates & Packaging:** Hardened codecs, scientific engines, desktop IPC/CSP security, plugin sandboxes, and npm WASM bundling; prepared release-ready static `musl` Linux `pixelogy-hpc` and cross-platform macOS Universal (unsigned / ad-hoc signed), Windows, and Linux installers under the `< 35 MB` budget.

---

## [0.1.0]: Initial Release

- **Deterministic Pure-Rust Core Engine:** `#![forbid(unsafe_code)]`, `ChaCha8Rng` + `libm` math across Tauri v2 Desktop, Browser WASM + SIMD128, and zero-GUI Linux/Slurm `pixelogy-hpc`.
- **16-Bit WebGPU Studio:** Pre-interpolation HiLo saturation clipping, 40-plex tile atlases, Dark Studio & Light Print themes, and immutable SHA-256 / BLAKE3 raw layers with compile-time Display→Quant firewall.
- **Core Workflows & Formats:** Western blot densitometry (Viterbi curved lanes, TPN, MW PCHIP, non-removable splice dividers), DNA/RNA gel matching, 4D confocal Coloc2/puncta/nuclei segmentation, Multiplex IF spatial statistics, Beer–Lambert H&E / H-DAB deconvolution, clonogenic colony / spheroid / scratch-wound assays, and native decoders for TIFF/BigTIFF, OME-TIFF, OME-Zarr v0.4/v0.5, ImageJ/`.roi`/`.zip`, `.czi`, `.svs`, `.qptiff`, `.gel`, and LI-COR.
- **AI Copilot, Integrity & Open BioSuite:** 11-rule Integrity Auditor (`INT-001`–`INT-011`), 30 MCP tools, 6 AI host installers (`claude-code`, `claude-desktop`, `codex`, `antigravity`, `chatgpt`, `ollama`), 3-Tier Air-Gapped Privacy Shield, standalone Python / Fiji `.ijm` transpilation, and live bridges to `SigCurve`, `FlowCyto`, and `pStash`.
- **V1 Public Benchmark:** 1,088 / 1,088 real permissive public bio-imaging files (`662.39 MB`) verified (`100.0%` pass, `0` crashes, `0` NaN/Inf, Broad `BBBC039v1` ground-truth Pearson $r = 0.9491$).
