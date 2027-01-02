# Pixelogy User Guide

Pixelogy (`v0.3.0`) is a compact (`31.9 MiB` macOS `.app` bundle, `< 35 MiB`), MIT-licensed, pure-Rust bio-imaging workbench. The same core math runs across **Desktop**, **WebGPU Browser**, **Slurm HPC (`pixelogy-hpc`)**, and a **58-tool MCP server** without Java, Conda, bundled ML weights, or license dongles.

> **macOS Signing & In-App Updater Note:** Initial macOS `.dmg` / `Pixelogy.app` downloads are **ad-hoc signed** (`codesign --sign -`), **not Apple Developer ID signed or Apple notarized**. After copying `Pixelogy.app` to `/Applications`, either allow it once in **System Settings → Privacy & Security → Open Anyway**, or clear the quarantine attribute once in Terminal: `xattr -cr /Applications/Pixelogy.app`. Subsequent **in-app Tauri updater bundles** (`.app.tar.gz`, Windows `.exe`, Linux `.AppImage`) are **Ed25519-cryptographically signed** and verified against the pinned minisign public key in `tauri.conf.json` before applying updates.

> **Research Use Only (RUO) & CLI/JSON/MCP Scope:** All pathology (`IHC` scoring for `Ki-67`, `HER2`, `ER/PR`, `PD-L1`; brightfield special stains; virtual DAPI staining; Cavalieri/Fractionator stereology; tumor-margin bands; patch similarity; slide Attention-MIL; cell phenotyping), cytogenetics (`FISH`/micronucleus), and preclinical imaging (`IVIS`, `Micro-CT`, `3D tumor volume`) tools are strictly for **Research Use Only (Not for Clinical Diagnosis)**. Across CLI and MCP, V2 clinical-adjacent engines (`v2 pathology`, `v2 fish`, `v2 preclinical`, `v2 similar-tissue`, `v2 tumor-margin-bands`) and their MCP tools embed `ruo_notice` / `ruoNotice` in JSON/MCP payloads and append RUO text to CLI stdout; general-purpose V1 optical-density stain unmixing (`quantify --mode histology`) and geometric `v2 register-slides` / `v2 smart-wand` primitives do not carry a top-level JSON `ruo_notice` field (Studio UI displays permanent RUO banners across Modes 4 and 8).

---

## Core Design

1. **One Rust Core Across Desktop, Browser & HPC:** Native macOS/Windows/Linux desktop app (`31.9 MiB` macOS bundle; zero bundled weights or JVM), browser WebGPU Studio, and static Linux Slurm HPC binary running identical math across **8 Studio modes and 35+ wet-lab assays**.
2. **Display-vs-Quantification Separation & Local Integrity Checks:** Display contrast, gamma, and LUTs never modify raw pixel measurements. Export *Nature/Cell/PLOS* uncropped Source Data packs (with PLOS `"X"` marks and splice dividers), compose publication-ready multi-channel strips with calibrated zoom insets, and run the **local Manuscript Integrity Scanner** across folders of panels or single multi-panel composite figures (`0/238` clean FPR, `204/215` `94.9%` recall, `12/12` blot splices; orthogonal dihedral symmetries only; pass `--no-splice` for abutting non-blot composites or lossy JPEG/GIF) without uploading unpublished figures.
3. **Opt-In Local Neural AI & Reproducible Workspaces:** Pull any of **16 verified ONNX packs** on Hugging Face (8 first-party MIT + 8 permissive upstream, immutable commit `9a3455f9`) or import BioImage.IO `rdf.yaml` packages with mandatory SPDX + constant-time SHA-256 checks. Save complete interactive sessions into portable `.pixelogy-study` bundles (with Python and R SDKs), connect personal AI assistants via **58 MCP tools** behind a **3-tier Privacy Shield**, and eject standalone **Python (`scikit-image`) or ImageJ `.ijm`** scripts.
4. **Optional Bridges to Open Science Infra Apps (`osi-live-v2`):** Loopback-only HMAC-SHA256 authenticated bridges connect [`pStash`](https://github.com/jameshyojaelee/pStash) -> **Pixelogy** -> [`SigCurve`](https://github.com/jameshyojaelee/SigCurve), [`FlowCyto`](https://github.com/jameshyojaelee/FlowCyto), [`FigSmith`](https://github.com/jameshyojaelee/FigSmith), and `OpenScienceInfra-iOS`. For the v0.4 modular crate map (`pixelogy-verify`, `pixelogy-wgpu`, `pixelogy-serve`, `pixelogy-vault`, `pixelogy-py`, `napari-pixelogy`) and BioContainers OCI images, see [ARCHITECTURE_V04.md](ARCHITECTURE_V04.md).

---

## 1. Quickstart, 8 Clean Studio Modes & 36 Bio-Imaging Formats

Pixelogy organizes 35+ wet-lab assays into **8 clean Studio Modes** with automatic file-drop detection, an **Assay Sub-Picker**, and the **`Cmd/Ctrl+K` Command Palette**:

| # | Studio Mode | Core, V2 & v0.3.0 Assays |
| :-: | :--- | :--- |
| **1** | **Blot & Gel** | Western Blot (curved lanes, TPN, MW/Standard Curve, neural band detector), DNA/RNA Gel (`pStash`), EMSA ($K_d$), 2D-PAGE/DIGE, Cytokine/Proteome Array, TLC ($R_f$) |
| **2** | **Fluorescence & 3D** | Multi-ch Z-Stack, WebGPU 3D Volume & Segmented Nuclei Surfaces, 3D FFT Richardson–Lucy Deconvolution, 3D Neural/Classical Objects & Morphometry, Coloc2, Neural 2D/3D Denoising, FRAP, RNAscope/smFISH/DNA-FISH *(RUO)*, FLIM Phasor/Decay, SMLM DBSCAN & FRC |
| **3** | **Spatial IF, AI & Omics** | Visual Model Zoo (16 verified HF packs + BioImage.IO), interactive `SAM 2.1` box/click prompting & Z-propagation, Instance Mask Proofreading, Bidirectional Biaxial Plot↔Cell Lasso Explorer, Spatial Omics Explorer (10x Visium CytAssist, Xenium, `.h5ad`, SpatialData `.zarr`), Multiplex IF Gate Tree (`FlowCyto`), Ripley's $K/L$ & Tumor-Margin Bands *(RUO)*, Brush-to-Train Random Forest Classifier |
| **4** | **Histology & Pathology *(RUO)*** | H-DAB/H&E + Custom Stain Eyedropper, Whole-Slide Pyramid Viewer (`.svs`, `.ndpi`, `.mrxs`), Neural/Classical IHC Scoring (`Ki-67`, `HER2`, `ER/PR`, `PD-L1`), Virtual DAPI Staining, 5 Brightfield Stains, Cavalieri & Optical Fractionator Stereology, Tissue Patch Search, Slide Attention-MIL, Serial-Section Registration, Smart Tissue Wand |
| **5** | **Microbiology & Plates** | 96/384-Well HCS Plate Heatmap & QC, Neural/Classical Scratch-Wound Closure, Clonogenic Colony, Kirby–Bauer Disk Diffusion, Viral Plaque/FFU, Blue–White (X-Gal) & GFP Screening, 96-Well ELISPOT/FluoroSpot, Hemocytometer & Trypan Blue, Transwell Invasion, Organoid Viability |
| **6** | **Live, Kinetics & Behavior** | $\Delta F/F_0$ & FRET, Miniscope Spatial Footprints, LAP Live-Cell Tracking, Cardiomyocyte/Cilia Beat Kinetics, Overhead Arena Behavior Tracking, CASA Motility |
| **7** | **Morphology, EM & Bioeng** | Frangi 2D/3D Vesselness, Neurite Skeleton/Sholl & Dendritic Spines, Comet Assay, Cell-Cycle & Micronucleus, TEM/SEM Suite (Mitochondria, Myelin g-ratio, Vesicles, FFT d-spacing), Plant Root/Leaf, Microfluidic Droplets & Contact Angle |
| **8** | **Preclinical 3D & Integrity *(RUO)*** | Local Manuscript Integrity Scanner, 1-Click Channel-Strip & Zoom-Inset Figure Composer, Portable `.pixelogy-study` Bundles, IVIS Photon Flux, Micro-CT Bone Morphometry & 3D Tumor Volume (DICOM/NIfTI/NRRD), Sandboxed `@pixelogy/plugin-sdk` |

### 36 Recognized Bio-Imaging Formats (35 Native Zero-Java + 1 External Bridge)
Drop files directly into Desktop or Web Studio without a JVM or GPL/LGPL codecs:
- **Tier-1 Native (`27`):** TIFF, BigTIFF, OME-TIFF, OME-Zarr (v0.4/v0.5), ImageJ TIFF, ImageJ `.roi`/`.zip`, Cytiva `.gel`, LI-COR `.tif`/`.zip`, Akoya `.qptiff`, Aperio `.svs` (JPEG & JPEG2000), Zeiss `.czi` & `.lsm`, PNG, JPEG, GIF, Windows `.bmp`, DICOM `.dcm`, NIfTI `.nii`/`.nii.gz`, **`.nrrd`**, RIFF `.avi`, plus pure-Rust **HDF5**-backed **Imaris `.ims`**, **AnnData `.h5ad`**, **10x Visium CytAssist**, and **SpatialData `.zarr`**.
- **Tier-2 Native (`8`):** Nikon `.nd2`, Leica `.lif`, Bio-Rad `.scn`, Hamamatsu `.ndpi`, 3DHISTECH `.mrxs`, Olympus `.vsi`/`.ets`, Olympus `.oib`, and **native Olympus FluoView `REF_LSM0` `.oir`** tiled captures.
- **Tier-3 External Bridge (`1`):** Leica `.scn` WSI (`leica_scn`), returning structured `exit 3` (`ExternalBridgeRequired`) recommending 16-bit OME-TIFF export or user-installed `bioformats2raw`.
- **Browser Video & ROI Interop:** Browser-decoded `.mp4`/`.webm` frame sampling, plus bidirectional **Fiji `.roi`/`.zip`** and **QuPath `.geojson`** import/export and a **Fiji Classic Keymap** preset (`Cmd/Ctrl + /`).
- *PNG transparency is display only.* Transparent pixels render transparently in the viewer and figure previews while measurements, pixel readouts, and histograms preserve every stored pixel value.

### 5 Deterministic 16-Bit Starter Fixtures
Explore workflows immediately without downloading external files (`pixelogy fixtures list`):
- `western_blot_dilution_v1` — 8-lane 3-ch 16-bit Western blot with MW ladder, 2-fold dilution, GAPDH, Total Protein Stain, and deliberate saturated lane 7 to test `INT-001`.
- `dna_gel_digest_v1` — 7-lane 16-bit agarose gel with NEB 1 kb Plus ladder, `EcoRI + BamHI` digests, supercoiled plasmid, `850 bp` PCR, and NTC.
- `confocal_4ch_3d_v1` — 4-ch 16-bit confocal Z-stack (DAPI / GFP / mCherry / Cy5) with colocalized puncta and nuclear/cytoplasmic compartments.
- `multiplex_12plex_roi_v1` — 12-ch 16-bit multiplex IF tissue ROI with clustered CD3+CD8+ nests near panCK+ tumor islands.
- `assays_colony_wound_v1` — Clonogenic colony plate + 0h/6h/12h/24h scratch-wound closure series.

---

## 2. Visual Model Zoo, `SAM 2.1` Prompting & Instance Mask Proofreading

### One-Click Visual Model Zoo & BioImage.IO Importer
Open the **Model Zoo** modal from the Studio toolbar to browse all **16 verified Hugging Face ONNX packs** (`8` first-party MIT + `8` permissive upstream; immutable commit `9a3455f9`) plus 6 BYO-ONNX templates:
- **Dataset-aware recommendations:** Automatically highlights matching 2D fluorescence, 2D brightfield H&E/IHC, 3D anisotropic volume, phase-contrast scratch, denoising, or blot/gel models based on the open image's dimensionality and channels, along with estimated RAM and before/after previews.
- **Zero silent downloads & Air-Gapped safety:** Downloads occur only when you click **Install** (or run `pixelogy-hpc models pull <id>`), verify constant-time SHA-256 + permissive SPDX metadata, and are hard-blocked in Air-Gapped mode.
- **Optional GPU acceleration (`pixelogy-ort`) & BioImage.IO:** Stage a SHA-256-verified `libonnxruntime` shared library for CoreML (macOS), DirectML (Windows), or CUDA (Linux) acceleration (`--backend auto|ort|tract`), or drop a BioImage.IO `rdf.yaml`/`.zip` package to validate and import compatible ONNX models. See the [Model Zoo & ONNX Guide](BYO_ONNX_EXPORT_GUIDE.md).

### Interactive `SAM 2.1` Box/Click Prompting & Z-Propagation
Select the **`SAM 2.1` Prompt** tool in the Mask Proofreading toolbar to segment individual cells, nuclei, organelles, or regions interactively:
1. Draw a **bounding box** around a target object or drop **positive** (`Left-Click`) and **negative** (`Alt/Right-Click`) point prompts (`0.910` mean held-out box-prompt IoU; `82.6 ms` decoder latency on 1 CPU thread).
2. Inspect the live preview mask, then click **Commit** to add the instance with a unique label ID to the active label map.
3. For 3D Z-stacks, click **Propagate Z** to propagate the prompted instance across adjacent Z-planes cleanly without re-drawing every slice.

### Instance Mask Proofreading & Retrain-from-Mask
Refine classical or neural instance segmentations directly on the canvas with the **Mask Proofread Toolbar**:
- **Merge:** Click 2+ touching or over-split object IDs and commit to fuse them into a single instance ID.
- **Split Knife:** Draw a cut line across merged nuclei/cells to cleanly bisect an instance and assign fresh IDs to the resulting fragments.
- **Paint / Erase / Delete:** Freehand brush painting and erasing with adjustable radius, or 1-click instance deletion.
- **Event-Sourced Undo/Redo & Audit Log:** Every edit records a compact `MaskDeltaEntry` with unlimited undo/redo and persists directly into the `.pixelogy-study` human-proofreading audit trail.
- **Retrain from Mask:** Feed curated/proofread labels straight back into the Brush-to-Train Random Forest classifier to refine challenging fields.

---

## 3. Bidirectional Biaxial Plots, 96/384-Well HCS Plates & Spatial Omics

### Bidirectional Biaxial Plot ↔ Cell Lasso Explorer
Open the **Linked Plot Panel** alongside any segmented 2D/3D fluorescence, multiplex IF, or brightfield image:
- Plot any pair of measured single-cell features (mean/integrated channel intensities, area, circularity, N/C ratio, or deterministic **2D PCA** components) with **linear**, **log**, or **arcsinh** (configurable cofactor) axis scaling.
- Draw a freehand **polygon lasso gate** directly on the scatter plot to immediately highlight the corresponding cells on the microscopy canvas and compute live subpopulation statistics (count, % of total, median/IQR per feature).
- Clicking or selecting cells on the canvas highlights their coordinates in the plot simultaneously; export float32 ISAC FCS 3.1/3.2 straight to `FlowCyto` (`:47831`) for live gate sync.

### 96/384-Well HCS Plate Heatmap & QC
Open the **Plate Heatmap Panel** (Mode 5 / HCS assays) for multi-well OME-Zarr HCS stores or batch cohort tables:
- Visualize 96-well (`8×12`) or 384-well (`16×24`) plates across any quantitative readout (nuclei count, positive %, wound closure, intensity) with colorblind-safe perceptual colormaps.
- Automatically compute plate-level **HCS QC metrics** ($Z'$-factor, SSMD, positive/negative control separation, CV%), click any well to inspect raw images/metrics, and export rectangular plate-matrix CSVs.

### Spatial Omics Explorer (Visium CytAssist, Xenium, `.h5ad`, SpatialData `.zarr`)
Open spatial transcriptomics datasets natively in pure Rust with zero Python or AnnData install required:
- **Supported formats:** 10x Visium CytAssist folders (`.h5` feature-barcode matrix + `tissue_positions` + `scalefactors_json.json`), 10x Xenium exports, AnnData `.h5ad` (HDF5 CSR/CSC/dense matrices), and SpatialData `.zarr` stores.
- **Interactive gene overlays:** Overlay spot or cell expression directly onto aligned H&E/IF histology with adjustable spot radius/opacity and perceptual colormaps; switch explicitly between **raw UMI counts** and **log-normalized / named layers** (`layers/`), inspect top expressed genes per spot, and view local spatial neighborhood expression summaries.
- **CLI & MCP parity:** Run `pixelogy-hpc v2 spatial-omics inspect` and `query-gene` (or `pixelogy_spatial_omics_inspect` / `pixelogy_spatial_omics_query_gene` via MCP).

---

## 4. WebGPU 3D Volumes, 3D FFT Deconvolution & 1-Click Figure Composer

### WebGPU 3D Volume Raymarching & Segmented Nuclei Surfaces
Switch any Z-stack (OME-TIFF, `.czi`, `.nd2`, `.lif`, Imaris `.ims`, `.nrrd`, DICOM, NIfTI) to the **3D Volume** view:
- **Hardware-accelerated rendering:** Uses native **WebGPU** 3D texture raymarching (with automatic WebGL2 fallback) supporting 4 real-time shading modes: **MIP**, **Alpha Composite**, **Blinn-Phong Isosurface**, and **Segmented 3D Nuclei Surfaces** rendered directly from `v2 objects3d` / `pixelogy-nuclei-3d` label volumes.
- **Interactive slicing:** Scrub real-time **X, Y, and Z clip planes**, adjust anisotropic Z-scale from physical voxel metadata, and inspect synchronized XY/XZ/YZ ortho views.
- **3D FFT Richardson–Lucy Deconvolution & 3D Morphometry:** Pure-Rust 3D FFT deconvolution (`v2 deconv`) runs `1.31×–1.50×` faster than `scikit-image` on 1 CPU thread (`r = 0.99999`, flux error `< 1e-6`, honoring `--threads 1` natively). `v2 objects3d` supports both ultra-fast classical 3D watershed (`~8.3 s` median on `129×565×807` stacks) and first-party MIT `pixelogy-nuclei-3d` (`--engine neural-3d`, `35/35` exact counts on crowded/low-SNR `BBBC024` stacks).

### 1-Click Channel-Strip & Zoom-Inset Figure Composer
Open the **Figure Strip Composer** to turn calibrated multi-channel microscopy, before/after comparisons, or 3D ortho plates into submission-ready vector figures in one click:
- **3 publication templates:** `channel_strip_inset` (grayscale single channels + colorblind-safe merge + calibrated zoom inset with linked callout box), `before_after_split` (raw vs. denoised/deconvolved/segmented), and `ortho_3d_plate` (XY + XZ + YZ calibrated views).
- **Journal presets & preflight:** Single/double-column millimeter sizing (`Nature`, `Cell`, `Science`, `JBC`, `EMBO`, `eLife`, `PLOS`), automatic CVD-safe LUT verification, minimum `>= 8 pt` typography enforcement, calibrated scale bars recomputed accurately for zoomed insets, and lossless **SVG**, **zero-JPEG vector PDF**, and **PLOS-PACE LZW TIFF** export alongside uncropped journal Source Data packs.

---

## 5. Portable `.pixelogy-study` Workspaces & Python/R SDK

Save an entire interactive session into a self-contained, cryptographically auditable directory bundle (`<name>.pixelogy-study/`):

```text
experiment.pixelogy-study/
  study.json             # Metadata, immutable source refs (SHA-256 + BLAKE3 + calibration),
                         # display LUT/B&C state, ROIs, gates, plot layouts, proofreading audit log,
                         # RUO flags, and canonical provenance DAG
  masks/<mask_id>.tif    # Lossless 8-bit or 16-bit instance label masks
  tables/<table_id>.csv  # UTF-8 RFC-4180 quantitative feature tables
  exports/<name>         # Tracked publication figure exports (SHA-256 + BLAKE3)
```

Verify and query studies from the CLI, MCP, Python (`packages/pixelogy-study-sdk/pixelogy_study.py`, stdlib-only with optional `numpy`/`pandas`/`tifffile`/`anndata`), or R (`packages/pixelogy-study-sdk/pixelogy_study.R`):

```bash
pixelogy-hpc study inspect ./experiment.pixelogy-study --json
pixelogy-hpc study verify ./experiment.pixelogy-study --json      # Full SHA-256 + BLAKE3 + DAG check (exit 4 on failure)
pixelogy-hpc study query ./experiment.pixelogy-study --table cell_features --json
pixelogy-hpc study export ./experiment.pixelogy-study --table cell_features --format csv --out ./features.csv
```

---

## 6. Modes 1, 4–8 Summary: Blots, Pathology (RUO), Microbio, Live/EM & Forensics

- **Mode 1 (Blots & Gels):** Curved Viterbi lane tracking, HiLo pre-interpolation saturation clipping (`INT-001`), Total Protein Normalization (TPN), monotonic PCHIP kDa calibration, optional neural band detection (`v2 blot --engine neural`), `pStash` gel matching, EMSA ($K_d$), 2D-PAGE/DIGE, cytokine arrays, TLC, and *Nature/Cell/PLOS* uncropped Source Data packs.
- **Mode 4 (Histology & Pathology, RUO):** Aperio `.svs`, Hamamatsu `.ndpi`, 3DHISTECH `.mrxs`, Beer–Lambert H&E/H-DAB/custom deconvolution, neural/classical IHC scoring (`Ki-67`, `HER2` 0–3+, `ER/PR` Allred, `PD-L1` TPS/CPS), virtual DAPI staining, 5 brightfield stains, Cavalieri & Optical Fractionator stereology, tissue patch similarity search, slide Attention-MIL, tumor-margin distance bands, cell phenotyping (spatial-gap holdout), serial-section registration, and Smart Tissue Wand (`W`).
- **Modes 5–7 (Microbio, Live/Behavior, EM & Bioeng):** Neural/classical scratch-wound closure (`v2 assays --assay scratch --engine neural`, `IoU 0.913`), clonogenic colonies, Kirby–Bauer, plaques/FFU, X-Gal/GFP, ELISPOT, hemocytometer, Transwell, organoid core–shell viability; $\Delta F/F_0$/FRET, miniscope footprints, LAP tracking, beat kinetics, overhead arena behavior, CASA motility; Frangi 2D/3D vesselness, neurite/Sholl & spines, comet assay, TEM/SEM suite, plant root/leaf, and microfluidics.
- **Mode 8 (Manuscript Integrity Scanner, Preclinical 3D *(RUO)* & Plugins):**
  - **11-Rule Integrity Auditor (`INT-001`–`INT-011`)** & **Local Manuscript Integrity Scanner (`scan-manuscript`):** Detects cross-panel, cross-folder, and intra-panel duplications across all 8 orthogonal dihedral symmetries ($0^\circ/90^\circ/180^\circ/270^\circ$ rotations + flips), rescaling, contrast shifts, JPEG recompression, and partial crops, plus 1D blot-splice seams (`0/238` clean FPR, `204/215` `94.9%` recall, `12/12` splices; pass `--no-splice` for abutting non-blot composites or lossy JPEG/GIF).
  - **Preclinical 3D *(RUO)*:** IVIS photon flux, Micro-CT trabecular bone morphometry, and 3D tumor volume (DICOM/NIfTI/NRRD).
  - **Sandboxed Plugin SDK (`@pixelogy/plugin-sdk`):** Worker + VM isolated JS/WASM plugins receiving immutable read-only `RawPlaneView` (`pixelogy plugin list|validate|run`).

---

## 7. Connecting Personal AI Assistants (58 MCP Tools) & 3-Tier Privacy Shield

Connect your existing **Claude**, **Codex / ChatGPT**, **Gemini**, or local **Ollama** subscription to Pixelogy's **58 MCP tools** (`30` core + `21` V2 + `7` V3 tools: `pixelogy_models_verify`, `pixelogy_models_run`, `pixelogy_study_inspect`, `pixelogy_study_query`, `pixelogy_study_verify`, `pixelogy_spatial_omics_inspect`, `pixelogy_spatial_omics_query_gene`):

```bash
pixelogy init-agent . --with-project-mcp
pixelogy install-agent --host all --dry-run && pixelogy install-agent --host all
pixelogy doctor --json
```

### 3-Tier Privacy Shield & Network Transparency
**Zero image data, file paths, pixel statistics, or personal identifiers ever leave your device** during local analysis, and **zero silent model downloads ever occur**.
- **Metrics-Only (`--privacy metrics_only`, default across Desktop, MCP & cloud hosts):** Hard-blocks all pixel previews (`PRIVACY_PIXEL_REDACTED`) and scrubs PHI tags (`PatientName`, `Operator`, `AcquisitionDate`, local paths).
- **Open Local (`--privacy open`):** Allows downsampled calibrated PNG previews only to your explicitly configured MCP host.
- **Air-Gapped (`--privacy airgapped` / `--airgapped`, default for Ollama):** Hard-blocks all non-loopback network traffic, cloud CLIs, Hugging Face model pulls, runtime downloads, Desktop update checks, and external handoffs; supports loopback Ollama / LM Studio / vLLM and writes metadata-only audit entries to `0600` `~/.pixelogy/mcp-audit.jsonl`.
- **Minimal online requests (when not Air-Gapped):** Deployed HTTPS Web Studio sends one anonymous cookie-free `studio_open` ping per tab session to `openscienceinfra.com/api/event` (never in Desktop/CLI/MCP); Desktop update checks query the Ed25519-signed release manifest (`openscienceinfra.com/api/updates/pixelogy/latest.json`) with version/OS/arch only (disableable in Preferences; `pixelogy-hpc` makes zero unsolicited network calls).
- **Human-in-the-Loop AI Proposals:** AI-proposed lanes, masks, and ROIs enter as dashed `Proposed` geometry requiring explicit researcher Accept/Edit/Reject sign-off.

---

## 8. Headless HPC CLI (`pixelogy-hpc`), Code Ejection & Essential Shortcuts

```bash
# Model Zoo & neural/classical segmentation
pixelogy-hpc models pull pixelogy-nuclei-2d-fluo --json
pixelogy-hpc quantify ./nuclei_16bit.tif --mode segment --engine neural --json
pixelogy-hpc v2 pathology --assay ihc --input ./ki67_tile.png --engine neural --params '{"mode":"ki67"}' --json
pixelogy-hpc v2 objects3d ./confocal.ome.tif --engine neural-3d --json
pixelogy-hpc v2 deconv ./confocal.ome.tif --iterations 10 --json

# Restoration, spatial omics, studies, and forensics
pixelogy-hpc v2 restore ./noisy_fluo.tif --mode denoise-2d --out ./denoised.tif --json
pixelogy-hpc v2 spatial-omics inspect ./visium_sample/ --json
pixelogy-hpc v2 spatial-omics query-gene ./visium_sample/ --gene EPCAM --json
pixelogy-hpc study verify ./experiment.pixelogy-study --json
pixelogy-hpc scan-manuscript ./manuscript_panels/ --json

# Eject standalone scripts & Slurm batch shards
pixelogy recipe transpile analysis.recipe.json --target python --out run_analysis.py
pixelogy recipe transpile analysis.recipe.json --target ijm --out run_analysis.ijm
pixelogy-hpc batch --manifest samples.json --out ./batch_out --json
```

### Essential Shortcuts (`Cmd/Ctrl + /` for full sheet & Fiji Classic toggle)

| Action | Shortcut | Notes |
| :--- | :--- | :--- |
| **Command Palette** | `Cmd/Ctrl + K` or `Cmd/Ctrl + Shift + P` | Search modes, assays, Model Zoo & commands |
| **Plot Profile / B&C / Channels / Measure** | `Shift + K` / `Shift + C` / `Shift + Z` / `Cmd/Ctrl + M` | Display edits never alter raw data |
| **Channels / Solo / Composite** | `1–9` / `Alt + 1–9` (`Alt+Click` eye) / `0` | Instant single-channel inspection |
| **Scrub Z-Slice / Timepoint** | `,` & `.` / `[` & `]` | 60 fps cached scrubbing |
| **Pan / Fit / Native 1:1 / Undo** | `Space + Drag` / `Cmd/Ctrl + 0` / `Cmd/Ctrl + 1` / `Cmd/Ctrl + Z` | Unlimited event-sourced undo |
| **ROI & Classifier Tools** | `V` Select, `R` Rect, `O` Oval, `L` Line, `P` Polygon, `F` Freehand, `B` Brush, `W` Wand, `C` Points | `Alt` subtracts, `Shift` adds |

---

<sub>Pixelogy's clean-room Rust/TypeScript core is MIT-licensed (zero GPL/LGPL/AGPL or non-commercial dependencies/weights) and links standard permissive transitive crates (`MIT`/`Apache-2.0`/`BSD`/`ISC`/`Zlib`/`CC0-1.0`/`SIL OFL-1.1`, plus five isolated file-level `MPL-2.0` upstream Tauri crates in the desktop shell) and host OS shared libraries (`GTK3`/`WebKitGTK`/`Cairo`) on Linux desktop; see [`NOTICE`](../NOTICE). All third-party product names are trademarks of their respective owners. Pixelogy is for Research Use Only (Not for Clinical Diagnosis) and is not affiliated with or endorsed by any commercial vendor.</sub>
