# Pixelogy User Guide

Pixelogy is a compact (`27.3 MiB` macOS `.app` bundle), MIT-licensed, pure-Rust bio-imaging workbench. The same core math runs across **Desktop**, **WebGPU Browser**, **Slurm HPC (`pixelogy-hpc`)**, and a **51-tool MCP server** without Java, Conda, or license dongles.

> **macOS Signing & In-App Updater Note:** Initial macOS `.dmg` / `Pixelogy.app` downloads are **ad-hoc signed** (`codesign --sign -`), **not Apple Developer ID signed or Apple notarized**. After copying `Pixelogy.app` to `/Applications`, either allow it once in **System Settings → Privacy & Security → Open Anyway**, or clear the quarantine attribute once in Terminal: `xattr -cr /Applications/Pixelogy.app`. Subsequent **in-app Tauri updater bundles** (`.app.tar.gz`, Windows `.exe`, Linux `.AppImage`) are **Ed25519-cryptographically signed** and verified against the pinned minisign public key in `tauri.conf.json` before applying updates.

> **Research Use Only (RUO) & CLI/JSON/MCP Scope:** All pathology (`IHC` scoring for `Ki-67`, `HER2`, `ER/PR`, `PD-L1`; brightfield special stains; Cavalieri/Fractionator stereology; tumor-margin bands; patch similarity; slide Attention-MIL; cell phenotyping), cytogenetics (`FISH`/micronucleus), and preclinical imaging (`IVIS`, `Micro-CT`, `3D tumor volume`) tools are strictly for **Research Use Only (Not for Clinical Diagnosis)**. Across CLI and MCP, V2 clinical-adjacent engines (`v2 pathology`, `v2 fish`, `v2 preclinical`, `v2 similar-tissue`, `v2 tumor-margin-bands`) and their MCP tools (`pixelogy_pathology_analyze`, `pixelogy_cellbio_analyze` for `fish_dots`, `pixelogy_preclinical_analyze`, `pixelogy_tumor_margin_bands`, `pixelogy_find_similar_tissue`, `pixelogy_slide_embeddings_mil`, `pixelogy_phenotype_cells`) embed `ruo_notice` / `ruoNotice` in JSON/MCP payloads and append RUO text to CLI stdout; general-purpose V1 optical-density stain unmixing (`quantify --mode histology`) and geometric `v2 register-slides` / `v2 smart-wand` primitives do not carry a top-level JSON `ruo_notice` field (Studio UI displays permanent RUO banners across Modes 4 and 8).

---

## Core Design

1. **One Rust Core Across Desktop, Browser & HPC:** Native macOS/Windows/Linux desktop app (`27.3 MiB` macOS bundle; ad-hoc signed initial `.dmg`, Ed25519-signed in-app updater), browser WebGPU Studio, and static Linux Slurm HPC binary running identical math across **8 Studio modes and 35+ wet-lab assays**, with no JVM heap limits, Conda dependency conflicts, or license dongles.
2. **Display-vs-Quantification Separation & Local Integrity Checks:** Display contrast and gamma never modify raw pixel measurements. Export *Nature/Cell/PLOS* uncropped Source Data packs (with PLOS `"X"` marks and splice dividers) and run the **local Manuscript Integrity Scanner** across folders of separate panels or single multi-panel composite figures to catch $0^\circ/90^\circ/180^\circ/270^\circ$-rotated, flipped, rescaled, or cropped duplicates and 1D blot splices (`0/60` clean multi-modality FPR, `0/30` zero-gutter/padded composite FPR, `0/120` lossless TIFF FPR, `100%` $90^\circ/180^\circ/270^\circ$ rotation & JPEG `Q=60–90` recall; orthogonal dihedral symmetries only—not arbitrary non-$90^\circ$ rotations; pass `--no-splice` for abutting non-blot composites or lossy JPEG/GIF) without uploading unpublished figures.
3. **Reproducible Recipes & Personal AI (MCP):** Every analysis records a deterministic `.pixelogy.recipe.json`, connects to **Claude**, **ChatGPT / Codex**, **Gemini**, or local **Ollama** via **51 MCP tools** behind a **3-tier Privacy Shield**, and exports standalone **Python (`scikit-image`) and ImageJ `.ijm`** scripts.
4. **Optional Bridges to Open Science Infra Apps:** Authenticated localhost bridges connect [`pStash`](https://github.com/jameshyojaelee/pStash) (expected digest bands -> gel ladder) -> **Pixelogy** -> [`SigCurve`](https://github.com/jameshyojaelee/SigCurve) (replicate-first SuperPlots and $K_d$/IC50 curves), [`FlowCyto`](https://github.com/jameshyojaelee/FlowCyto) (single-cell spatial `.fcs` gating), and [`FigSmith`](https://github.com/jameshyojaelee/FigSmith) (calibrated figure panels).

## Switching from Existing Tools

- **Fast start:** Try any image in the browser or install the `27.3 MiB` macOS desktop app (no Java, Python, or license server required).
- **Native formats & ROIs:** 31 binary format codecs (`22` Tier-1 native, `8` Tier-2 native, `1` Tier-3 external bridge): TIFF, BigTIFF, OME-TIFF, OME-Zarr (v0.4/v0.5), ImageJ TIFF, PNG, JPEG, GIF, Windows `.bmp`, `.czi`, `.lsm`, `.nd2`, `.lif`, Bio-Rad `.scn`, `.svs`, `.ndpi`, `.mrxs`, `.qptiff`, `.gel`, LI-COR (`.tif`/`.zip`), `.oir`, `.vsi`, `.oib`, DICOM, NIfTI, AVI, and Tier-3 Leica `.scn` WSI (`leica_scn`), plus browser `.mp4`/`.webm` frame sampling and **bidirectional Fiji `.roi`/`.zip` and QuPath `.geojson`**.
- **Collaborator compatibility:** Built-in **Fiji Classic Keymap** preset (`Cmd/Ctrl + /`) plus standalone **Python (`scikit-image`) and Fiji `.ijm` export** so collaborators can keep their existing workflows.
- **Adopt incrementally:** Start with one task such as Western blot quantification, journal Source Data packs, or local duplication screening, then use additional Studio modes as needed.

---

## 1. Quickstart, 8 Clean Studio Modes & Zero-Download Fixtures

Pixelogy organizes 35+ wet-lab assays into **8 clean Studio Modes** with automatic file-drop detection, an **Assay Sub-Picker**, and the **`Cmd/Ctrl+K` Command Palette**:

| # | Studio Mode | Core & V2 Assays |
| :-: | :--- | :--- |
| **1** | **Blot & Gel** | Western Blot (curved lanes, TPN, MW/Standard Curve), DNA/RNA Gel (`pStash`), EMSA ($K_d$), 2D-PAGE/DIGE, Cytokine/Proteome Array, TLC ($R_f$) |
| **2** | **Fluorescence & 3D** | Multi-ch Z-Stack & 3D MIP, Coloc2, Richardson–Lucy 2D/3D Deconvolution, 3D Objects & Morphometry, FRAP, RNAscope/smFISH/DNA-FISH *(RUO)*, FLIM Phasor/Decay, SMLM DBSCAN & FRC |
| **3** | **Spatial IF & AI** | Multiplex IF Hierarchical Gate Tree (`FlowCyto` live sync), Spatial Neighborhoods, Ripley's $K/L$ & Tumor-Margin Signed Distance Bands, Cell Phenotyping with Spatial-Gap Holdout, Interactive Brush-to-Train Random Forest Pixel Classifier, Bring-Your-Own Local ONNX (14 commercial-safe Tier A & Tier B templates: `InstanSeg 2D`, `Spotiflow 2D`, `StarDist 2D`, `CAREamics 2D`, `PanSeg 2D`, `nnU-Net v2 2D`, `Meta SAM 2`, `CellSeg3D`) |
| **4** | **Histology & Pathology *(RUO)*** | H-DAB/H&E + Custom Stain Eyedropper, Whole-Slide Pyramid Viewer (`.svs`, `.ndpi`, `.mrxs`), IHC Scoring (Ki-67, HER2 0–3+, ER/PR Allred, PD-L1 TPS/CPS), 5 Brightfield Stains, Cavalieri & Optical Fractionator Stereology, Tissue Patch Embeddings & Morphology Search, Slide Attention-MIL, Serial-Section Registration, Smart Tissue Wand |
| **5** | **Microbiology & Plates** | Clonogenic Colony & Wound Scratch, Kirby–Bauer Disk Diffusion, Viral Plaque/FFU, Blue–White (X-Gal) & GFP Screening, 96-Well ELISPOT/FluoroSpot, Hemocytometer & Trypan Blue, Transwell Invasion, Organoid Viability |
| **6** | **Live, Kinetics & Behavior** | $\Delta F/F_0$ & FRET, Miniscope Spatial Footprints, LAP Live-Cell Tracking, Cardiomyocyte/Cilia Beat Kinetics, Overhead Arena Behavior Tracking, CASA Motility |
| **7** | **Morphology, EM & Bioeng** | Frangi 2D/3D Vesselness, Neurite Skeleton/Sholl & Dendritic Spines, Comet Assay, Cell-Cycle & Micronucleus, 96/384-Well HCS QC, TEM/SEM Suite (Mitochondria, Myelin g-ratio, Vesicles, FFT d-spacing), Plant Root/Leaf, Microfluidic Droplets & Contact Angle |
| **8** | **Preclinical 3D & Integrity *(RUO)*** | Local Manuscript Integrity Scanner, IVIS Photon Flux, Micro-CT Bone Morphometry & 3D Tumor Volume (DICOM/NIfTI), Sandboxed `@pixelogy/plugin-sdk` |

### Native Formats & Browser Video
Drop files directly into Desktop or Web Studio without a JVM or GPL/LGPL codecs:
- **Microscopy, WSI & Blots:** `.tif`/BigTIFF, OME-TIFF, OME-Zarr v0.4/v0.5, ImageJ TIFF/`.roi`/`.zip`, PNG/JPEG/GIF/Windows `.bmp`, Zeiss `.czi` & `.lsm`, Nikon `.nd2`, Leica `.lif`, Bio-Rad `.scn` (`bio_rad_scn`), Olympus `.oir`/`.vsi`/`.oib`, Aperio `.svs` (JPEG & JPEG2000), Hamamatsu `.ndpi`, 3DHISTECH `.mrxs`, Akoya `.qptiff`, Cytiva `.gel`, LI-COR `.tif`/`.zip`, and Leica `.scn` WSI (`leica_scn`, Tier-3 external bridge).
  - *Validation status (see [`VALIDATION_MATRIX.md`](VALIDATION_MATRIX.md)):* Verified on real public files (`T1a`/`T1b`) for TIFF (including 16-bit 3D LZW), OME-TIFF, OME-Zarr v0.4 HCS plates, ImageJ 5D TIFF, PNG, JPEG, GIF, `.bmp`, `.svs`, `.qptiff`, `.czi`, `.lsm`, `.nd2`, `.lif`, `.vsi` (primary IFD), DICOM, NIfTI, and AVI. Real tiled Olympus FluoView `REF_LSM0` `.oir` files (`1` honest V&V gap), multi-GB `.vsi` companion `.ets` pyramids, and Tier-3 Leica `.scn` WSI return structured `exit 3` (`ExternalBridgeRequired`) recommending 16-bit OME-TIFF export or user-installed `bioformats2raw`. Cytiva `.gel`, LI-COR (`.tif`/`.zip`), Bio-Rad `.scn`, `.oib`, OME-Zarr v0.5 (`zarr` v3 oracle), standalone >4 GB BigTIFF, and uncached `.ndpi`/`.mrxs` slides remain synthetic- or oracle-verified until tested on local vendor captures—compare initial outputs against vendor software.
  - *PNG transparency is display only.* Transparent pixels stay transparent in the viewer and in saved figure previews. Measurements, the pixel readout and the histogram still use the stored value of every pixel, including hidden ones.
- **Medical & Video:** DICOM `.dcm`, NIfTI `.nii`/`.nii.gz`, RIFF `.avi` (`MJPG`/`BI_RGB`/`Y800`), plus browser-decoded `.mp4`/`.webm` frame sampling.

### 5 Deterministic 16-Bit Starter Fixtures
Explore workflows immediately without downloading external files:

| Fixture ID | Modality | What It Demonstrates |
| :--- | :--- | :--- |
| `western_blot_dilution_v1` | Western Blot (3-ch 16-bit) | 8 lanes: MW ladder, 2-fold serial dilution, GAPDH, Total Protein Stain, plus a deliberate saturated lane (Lane 7) to test `INT-001` |
| `dna_gel_digest_v1` | Agarose DNA Gel (16-bit) | 7 lanes: NEB 1 kb Plus ladder, `EcoRI + BamHI` clone digests, uncut supercoiled plasmid, `850 bp` PCR amplicon, and H2O NTC |
| `confocal_4ch_3d_v1` | Confocal Z-Stack (4-ch 16-bit) | DAPI / GFP / mCherry / Cy5 with ground-truth colocalized puncta and nuclear/cytoplasmic compartments |
| `multiplex_12plex_roi_v1` | Multiplex IF Spatial (12-ch 16-bit) | Clustered CD3+CD8+ immune nests adjacent to panCK+ tumor islands for Ripley's $K$/$L$ and `FlowCyto` gating |
| `assays_colony_wound_v1` | Colony & Wound Assay (16-bit) | Clonogenic plate colonies + 0h/6h/12h/24h scratch-wound closure time-series |

```bash
pixelogy fixtures list
pixelogy fixtures inspect western_blot_dilution_v1 --json
```

---

## 2. Mode 1: Blot, Gel & Molecular Biology Assays

1. **Western Blot Densitometry:** Drop a 16-bit blot (TIFF/OME-TIFF, Bio-Rad `.scn`, Cytiva `.gel` with automatic $\sqrt{I}$ linearization, LI-COR `.tif`/`.zip`, or `western_blot_dilution_v1`). Pixelogy enters **Blot & Gel Mode** in Light Print theme with inverted grayscale and pre-interpolation **HiLo Clipping** active.
2. **Catch saturation first:** Magenta pixels mark exact raw sensor ceiling hits (`255`, `4095`, `16383`, or `65535`) before interpolation.
3. **Trace lanes & normalize:** Press `Cmd/Ctrl+1` for Viterbi curved-lane tracking, subtract background (Sliding Paraboloid, Rolling-Ball, lane-border median, or Valley-to-Valley), calibrate kDa via monotonic `PCHIP`, and normalize via **Total Protein Normalization (TPN)** or housekeeping protein (audited if `CV > 15%`).
4. **Agarose Gel Verification (`pStash`):** Send a digest/PCR plan from `pStash` (`:47851`, `~/.pixelogy/inbox/`, or paste `Cmd/Ctrl+V`) to flag `MATCH_OK`, `MISSING_BAND`, `Likely Partial Digest`, `SUPERCOILED_SHIFT_EXPECTED`, or `NTC_CONTAMINATION`.
5. **V2 MolBio Sub-Assays:** Use the Assay Sub-Picker for **EMSA / Gel-Shift** (bound/unbound fraction + Hill $K_d$), **2D-PAGE / DIGE** cross-gel spot matching, **Cytokine / Proteome Array Profiler** (tilted-grid auto-registration & duplicate normalization), and **TLC Plate** ($R_f$ & integrated spot densitometry).
6. **1-Click Journal Package:** Export lossless vector PDF/SVG/LZW TIFF plus Uncropped Source Data PDF (`Nature`, `Cell`, `Science`, `JBC`, `EMBO`, `eLife`, `PLOS`) with non-removable structural splice dividers and automatic **`"X"`** excluded-lane markers for PLOS `S1_raw_images.pdf`. Push replicate tables straight to **SigCurve (`:47841`)**.

---

## 3. Mode 2: Fluorescence, 3D Deconvolution & Biophysics

Drop multi-channel OME-TIFF, OME-Zarr, ImageJ Hyperstack, `.czi`, `.lsm`, `.nd2`, `.lif`, or `.oir`/`.vsi`:

- **60 fps 16-bit Navigation:** Scrub Z slices (`,` / `.`), timepoints (`[` / `]`), channels (`1–9`, `0` composite, `Alt+Click` eye to solo), line profiles (`L` then `K`), MIP/Sum/Mean/StdDev projections, and XY/XZ/YZ ortho views.
- **Colocalization & Puncta:** Raw-pixel **Coloc2** (Pearson $r$, Manders $tM_1/tM_2$, Costes orthogonal auto-threshold + deterministic `ChaCha8Rng` PSF-block randomization $p$-value, Li ICQ) and LoG/DoG puncta + nuclear/cytoplasmic ratio.
- **3D Deconvolution & 3D Objects:** Run pure-Rust **Richardson–Lucy 2D/3D Deconvolution** (Gaussian or Gibson–Lanni PSF + optional TV regularization) and **3D Connected-Components / Watershed** morphometry (volume $\mu\text{m}^3$, Crofton surface area, sphericity; verified at **`~8.4 s` single-thread vs `19.8 s` `scikit-image`** with **`2.6×` lower peak RAM** and **`F1 = 0.999`** on `BBBC024` simulated 3D HL60 phantoms, alongside `BBBC035` simulated phantoms and real wet-lab confocal stacks `BBBC034` & NIH ImageJ `confocal-series.tif`).
- **FRAP, FISH *(RUO)* & Biophysics:** Fit double-normalized **FRAP** recovery curves ($M_f, t_{1/2}$), count **RNAscope / smFISH / DNA-FISH** dots per cell and dual-probe HER2/CEP17 ratios *(RUO)*, compute **FLIM** $(g, s)$ phasor coordinates & decay $\tau$, and run **SMLM (STORM/PALM)** DBSCAN clustering & Fourier Ring Correlation (FRC).

---

## 4. Mode 3: Spatial IF, Interactive Brush Classifier & Local BYO-ONNX

1. **Multiplex IF & `FlowCyto` Back-Sync:** Composite 40+ channels on GPU (`texture_2d_array`), compute NND and tissue-mask edge-corrected **Ripley's $K(r)$ / Besag's $L(r)-r$**, and export lossless float32 **ISAC FCS 3.1/3.2** to `FlowCyto` (`:47831`). Live polygon/cluster gate updates stream back on `:47851` in `< 22 ms`.
2. **Interactive Brush-to-Train Random Forest Pixel Classifier:** Select the Brush tool (`B`), paint sparse strokes for 2+ classes (e.g., background vs. foreground/stroma), and train a deterministic multi-scale pure-Rust Random Forest (`Gaussian`, `LoG`, `Hessian`, `Sobel`, `local std`) with live probability overlay, OOB accuracy reporting, and reusable model export for batch transfer.
3. **Bring-Your-Own Local ONNX (14 Commercial-Safe Tier A & Tier B Templates, 0 Bundled Weights):**
   - Pixelogy ships no bundled deep-learning weights so the desktop app stays compact (`27.3 MiB`, `< 35 MB`).
   - Users supply their own commercial-safe MIT / BSD-3-Clause / Apache-2.0 `.onnx` weights and pinned SHA-256 manifest stored locally under `0700` `~/.pixelogy/models/` (`0600` files).
   - **Tier A (built-in pure-Rust `tract-onnx`, 0 extra downloads):** `InstanSeg 2D` (H&E/IHC brightfield, DAPI, multiplex IF nuclei + whole-cell; Apache-2.0), `Spotiflow 2D` (subpixel smFISH/puncta using commercial-safe `synth_complex` / `hybiss`; BSD-3-Clause), `StarDist 2D Fluo` (BSD-3-Clause), `CAREamics 2D` (`N2V2`/`CARE` denoising; BSD-3-Clause), `PanSeg 2D` (MIT), and `nnU-Net v2 2D` (Apache-2.0 BYO).
   - **Tier B (browser `onnxruntime-web` today; native Desktop/HPC GPU planned):** Vanilla `Meta SAM 2` (`hvit_t`; Apache-2.0), `CellSeg3D WNet3D` (MIT), `Spotiflow 3D` (BSD-3-Clause), `PanSeg 3D` (MIT), and clean-room `Trackastra` BYO (BSD-3-Clause). Today, Tier B targets browser `onnxruntime-web` (WebGPU/WASM); Desktop currently stages and SHA-256-verifies optional `libonnxruntime` shared libraries in `~/.pixelogy/runtimes/` while native Desktop/HPC GPU execution is planned. See [BYO-ONNX Export Guide](BYO_ONNX_EXPORT_GUIDE.md) and `scripts/export_byo_onnx.py` for export recipes.
   - Every user-supplied model passes a **license-metadata lint + constant-time SHA-256 byte integrity check** (blocking copyleft/NC/restricted dataset tokens in manifest metadata and verifying raw `.onnx` bytes on install and before every run). Verifying true upstream training-data provenance for your local checkpoint remains your responsibility.

```bash
pixelogy models list --json
pixelogy models inspect instanseg-2d-brightfield-nuclei-onnx --json
pixelogy-hpc models list-runtimes --json
# Match input channel count: 3-ch RGB brightfield H&E -> instanseg-2d-brightfield-nuclei-onnx; 1-ch fluo -> instanseg-2d-single-channel-nuclei-onnx
pixelogy-hpc v2 onnx-run --input ./he_biopsy_rgb.tif --model ./instanseg-2d-brightfield-nuclei-onnx.onnx --manifest ./instanseg-2d-brightfield-nuclei-onnx.manifest.json --mode instanseg2d --json
```

---

## 5. Modes 4–7: Pathology (RUO), Microbiology, Live/Behavior & EM/Bioeng

- **Mode 4 (Histology & Pathology, RUO):** Open Aperio `.svs` (JPEG/JPEG2000), Hamamatsu `.ndpi`, 3DHISTECH `.mrxs`, or brightfield slides with Beer–Lambert Ruifrok–Johnston deconvolution (H&E, H-DAB, Custom Eyedropper), **IHC Scoring** (Ki-67 %, HER2 0–3+ membrane completeness, ER/PR Allred, PD-L1 TPS/CPS), 5 brightfield stains (**Masson's Trichrome, Picrosirius Red, Oil Red O, Alizarin Red, SA-$\beta$-gal**), **Unbiased Stereology** (Cavalieri & Optical Fractionator with Gundersen CE), **Tissue Patch Embeddings & Morphology Search** ("Find Similar Tissue"), **Slide Attention-MIL**, **Tumor-Margin Signed Distance Bands**, **Cell Phenotyping** with spatial-gap holdout, **Serial-Section Registration**, and the **Smart Tissue Wand** (`W`).
- **Mode 5 (Microbiology & Plates):** Run **Clonogenic Colony** (PE%/SF), **Scratch-Wound** closure kinetics, **Kirby–Bauer** disk diffusion (halo mm), **Viral Plaque / FFU** (PFU/mL), **Blue–White (X-Gal) & GFP** colony screening, **96-Well ELISPOT / FluoroSpot**, **Hemocytometer & Trypan Blue** viability, **Transwell Invasion** (pore rejection), and **Organoid Core–Shell** radial viability.
- **Mode 6 (Live, Kinetics & Behavior):** Measure $\Delta F/F_0$ & FRET, **Miniscope** spatial footprints, **LAP Live-Cell Tracking**, **Cardiomyocyte / Cilia Beat Frequency** & contraction kinetics, **Overhead Arena Behavior Tracking** (polygon zone editor, dwell time, speed, freezing %, occupancy heatmaps), and **CASA Motility** (VCL, VSL, VAP, LIN, % progressive).
- **Mode 7 (Morphology, EM & Bioengineering):** Compute **Frangi 2D/3D Vesselness**, neurite skeleton/Sholl & **Dendritic Spine Typing**, **Comet Assay** (% Tail DNA, Olive Tail Moment), DNA cell-cycle & micronucleus, 96/384-well HCS QC, **TEM/SEM Suite** (mitochondria, myelin g-ratio, vesicles/nanoparticles, 2D FFT radial $d$-spacing), **Plant Root/Leaf** morphometrics, and **Microfluidic Droplet CV% / Sessile-Drop Contact Angle**.

---

## 6. Mode 8: Local Manuscript Integrity Scanner, Preclinical 3D (RUO) & Plugins

### Catch Image Errors Before Submission
1. **11-Rule Integrity Auditor (`INT-001`–`INT-011`):** Checks sensor saturation (`INT-001`), non-linear gamma (`INT-002`), locked `DisplayGroup` contrast parity (`INT-003`), blot splice markers (`INT-004`), 5-band-width crop margins (`INT-005`), scale bars (`INT-006`), CVD-safe LUTs (`INT-007`), Display→Quant firewall (`INT-008`), duplication screening (`INT-009`), anti-pseudoreplication (`INT-010`), and journal technical preflight (`INT-011`).
2. **Local Manuscript Integrity Scanner (`scan-manuscript`):** Drag either a **folder of separate figure panels** or a **single multi-panel composite figure** into Studio (or run in CI/HPC) to detect cross-panel, cross-folder, and intra-panel/sub-panel duplications across $0^\circ/90^\circ/180^\circ/270^\circ$ rotations, horizontal/vertical flips, rescaling, contrast shifts, JPEG recompression, and partial crops, plus 1D vertical/horizontal blot-splice seams—locally with no cloud upload.
   - *Rotation & geometric scope:* Duplication matching covers all **8 orthogonal dihedral symmetries** ($0^\circ/90^\circ/180^\circ/270^\circ$ rotations + H/V flips), **not arbitrary non-$90^\circ$ free-angle rotations** (e.g., $15^\circ\text{--}45^\circ$ tilts or perspective warps).
   - *When to pass `--no-splice`:* Keep blot-splice detection enabled on uncropped or multi-lane lossless TIFF/PNG blots; pass `--no-splice` when scanning **single multi-panel abutting microscopy/histology composites** (zero-gutter or gridded non-blot layouts) or **lossy 8-bit JPEG/GIF** figures so panel borders and $8\times 8$ JPEG DCT block boundaries are not flagged as 1D blot-splice seams.
   - *Verified benchmarks:* **`0 / 60` (`0.0%`) clean multi-modality FPR**, **`0 / 30` (`0.0%`) clean FPR on Tweet 5 zero-gutter (`0 px`) and padded (`6 px`) 4-panel composites**, **`0.0%` (`0 / 120`) Pillar 4 lossless 16-bit TIFF FPR**, and **`100%` recall on $90^\circ/180^\circ/270^\circ$ rotations (`16/16`) and JPEG `Q = 60–90` (`18/18`)** (`92.37%` `109/118` overall recall).

```bash
# Scan a folder of lossless figure/blot panels (exits 4 on detections; override only after human review via --allow-flagged)
pixelogy-hpc scan-manuscript ./manuscript_panels/ --json

# Scan a single multi-panel composite figure or lossy JPEG/GIF folder without 1D blot-splice seam false positives
pixelogy-hpc scan-manuscript ./figure2_composite.png --no-splice --json
pixelogy scan-manuscript ./mixed_figures/ --no-splice --json

# Enforce 11-rule pre-submission audit in CI
pixelogy audit ./study.pixelogy.json --journal jbc --json
```

### Preclinical 3D *(RUO)*
Load DICOM `.dcm` or NIfTI `.nii`/`.nii.gz` volumes to quantify **IVIS** bioluminescence/fluorescence photon flux ($\text{p/s}$, $\text{p/s/cm}^2/\text{sr}$), **Micro-CT Bone Morphometry** (BV/TV, Tb.Th, Tb.Sp, Tb.N, BMD), and **3D Tumor Volume** *(all permanently labeled RUO)*.

### Sandboxed Plugin SDK (`@pixelogy/plugin-sdk`)
Extend Pixelogy safely with JS/WASM plugins running in Worker + VM isolation:
- Define plugins via `definePixelogyPlugin(manifest, execute)` with a permissive SPDX license (`MIT`, `Apache-2.0`, `BSD-3-Clause`, etc.).
- Plugins receive an immutable read-only `RawPlaneView` (raw pixels can never be mutated) and return non-destructive `PluginResult` overlays, tables, and summary metrics under strict timeout and output-size limits.
- Ships with 2 built-in reference plugins: `radial-intensity-profile` and `line-gradient-profile`.

```bash
pixelogy plugin list --json
pixelogy plugin validate ./my-plugin/manifest.json --json
pixelogy plugin run radial-intensity-profile --fixture confocal_4ch_3d_v1 --json
```

---

## 7. Connecting Personal AI Subscriptions & 3-Tier Air-Gapped Privacy

Use your existing **Claude**, **Codex / ChatGPT**, **Gemini**, or local **Ollama** subscription with Pixelogy's **51 MCP tools** (30 core tools plus 21 V2 tools, including the 6 `v0.2.3` pathology AI tools: `pixelogy_tumor_margin_bands`, `pixelogy_find_similar_tissue`, `pixelogy_slide_embeddings_mil`, `pixelogy_phenotype_cells`, `pixelogy_register_serial_slides`, and `pixelogy_smart_tissue_wand`) with zero extra API fees:

```bash
# 1. Optional: add project-local AI rules (AGENTS.md, CLAUDE.md, SKILL.md, .mcp.json)
pixelogy init-agent . --with-project-mcp

# 2. Register one or all 6 supported AI hosts (creates atomic .bak backups first)
# Hosts: claude-code | claude-desktop | codex | antigravity | chatgpt | ollama | all
pixelogy install-agent --host all --dry-run
pixelogy install-agent --host all
pixelogy doctor --json
```

### 3-Tier Privacy Shield & Network Transparency
**Zero image data, file paths, pixel statistics, or personal identifiers ever leave your device** during local analysis. Two minimal non-identifying network requests occur when online: (1) on deployed HTTPS web origins (`jameshyojaelee.github.io`, `openscienceinfra.com`, `app.openscienceinfra.com`), the browser Web Studio sends one anonymous, cookie-free `studio_open` session ping per `sessionStorage` tab session to `https://openscienceinfra.com/api/event` (never active in Tauri Desktop, CLI, MCP, or localhost builds, alongside optional cookie-free Cloudflare Web Analytics on hosted GitHub Pages); and (2) Desktop update checks query the Ed25519-signed release manifest (`https://openscienceinfra.com/api/updates/pixelogy/latest.json`, with GitHub Releases `latest.json` fallback) sending app version, OS, and CPU architecture only (disableable in Preferences, hard-blocked in Air-Gapped mode, and absent from `pixelogy-hpc`).

- **Open Local (`--privacy open`, `open_local_default`):** Downsampled calibrated PNG previews permitted only to your explicitly configured MCP host. Desktop signed-release update checks enabled unless disabled in Preferences.
- **Metrics-Only / Summary-Only (`--privacy metrics_only`, `metrics_only_redaction`, default across Desktop, MCP, and cloud agent installs):** Enabled by default across Desktop, MCP, and cloud agent installs for unpublished or sensitive images. Hard-blocks all pixel previews (`PRIVACY_PIXEL_REDACTED`) and scrubs PHI metadata (`PatientName`, `Operator`, `AcquisitionDate`, local paths).
- **Air-Gapped (`--privacy airgapped`, `airgapped_local_only`, default for Ollama and selectable anytime):** Built for regulated R&D and offline workstations. Hard-blocks all non-loopback network traffic, cloud CLIs, Desktop update checks, and external URL handoffs; supports local vision via loopback Ollama / LM Studio / vLLM and logs metadata-only calls (no pixels, no PHI) to `0600` `~/.pixelogy/mcp-audit.jsonl`.

### Human-in-the-Loop AI Proposals
Every AI-proposed lane, mask, or ROI enters via `push_proposed_overlay` as dashed **`Proposed`** geometry (`status: "proposed"`). Click **Accept**, **Edit/Nudge**, or **Reject**. AI agents can never unlock shared contrast groups or waive integrity blockers without explicit researcher sign-off.

---

## 8. First-Run CLI Examples, Headless HPC (`pixelogy-hpc v2`), Code Ejection & Shortcuts

Every Studio or AI workflow runs identically on a laptop or Slurm cluster, and exports standalone zero-lock-in **Python** or **Fiji (`.ijm`)** scripts:

```bash
# First-run essentials: 2D fluorescence nuclei, brightfield H&E, Ki-67 IHC (RUO), 3D objects, and manuscript scanner
pixelogy-hpc quantify ./nuclei_16bit.tif --mode segment --json
pixelogy-hpc quantify ./biopsy_he.tif --mode histology --stain he --json
pixelogy-hpc v2 pathology --assay ihc --input ./ki67_tile.png --params '{"mode":"ki67"}' --json
pixelogy-hpc v2 pathology --assay ihc --input ./ki67_tile.png --mask ./nuclei_labels.tif --params '{"mode":"ki67"}' --json
pixelogy-hpc v2 objects3d ./confocal.ome.tif --json
pixelogy-hpc scan-manuscript ./manuscript_panels/ --json
pixelogy-hpc scan-manuscript ./figure2_composite.png --no-splice --json

# Additional V2 pure-Rust engines (22 native subcommands; 17 mirrored in @pixelogy/cli v2 WASM)
pixelogy-hpc v2 deconv ./confocal.ome.tif --iterations 10 --json
pixelogy-hpc v2 similar-tissue ./ihc.png --positive '[[300,360]]' --json
pixelogy-hpc v2 tumor-margin-bands ./ihc.png --polygon '[[100,100],[200,100],[200,200],[100,200]]' --edges '[-25,0,25,50]' --cells '[{"x_px":150,"y_px":150,"phenotype":"CD8+"}]' --json
pixelogy-hpc v2 register-slides --fixed ./he.tif --moving ./ihc.tif --json
pixelogy-hpc v2 smart-wand ./ihc.png --seeds '[[320,410]]' --json
pixelogy-hpc v2 preclinical ./bone.nii.gz --assay micro-ct --json

# Eject standalone scripts & run Slurm array shards
pixelogy recipe transpile analysis.recipe.json --target python --out run_analysis.py
pixelogy recipe transpile analysis.recipe.json --target ijm --out run_analysis.ijm
pixelogy-hpc batch --manifest samples.json --out ./batch_out --json
```

### Essential Shortcuts (`Cmd/Ctrl + /` for full sheet & Fiji Classic toggle)

| Action | Shortcut | Notes |
| :--- | :--- | :--- |
| **Command Palette** | `Cmd/Ctrl + K` or `Cmd/Ctrl + Shift + P` | Search modes, assays & commands |
| **Plot Profile / B&C / Channels / Measure** | `Shift + K` / `Shift + C` / `Shift + Z` / `Cmd/Ctrl + M` | Display edits never alter raw data |
| **Channels / Solo / Composite** | `1–9` / `Alt + 1–9` (`Alt+Click` eye) / `0` | Instant single-channel inspection |
| **Scrub Z-Slice / Timepoint** | `,` & `.` / `[` & `]` | 60 fps cached scrubbing |
| **Pan / Fit / Native 1:1 / Undo** | `Space + Drag` / `Cmd/Ctrl + 0` / `Cmd/Ctrl + 1` / `Cmd/Ctrl + Z` | Unlimited event-sourced undo |
| **ROI & Classifier Tools** | `V` Select, `R` Rect, `O` Oval, `L` Line, `P` Polygon, `F` Freehand, `B` Brush, `W` Wand, `C` Points | `Alt` subtracts, `Shift` adds |

---

<sub>Pixelogy's clean-room Rust/TypeScript core is MIT-licensed (zero GPL/LGPL/AGPL or non-commercial dependencies/weights) and links standard permissive transitive crates (`MIT`/`Apache-2.0`/`BSD`/`ISC`/`Zlib`/`CC0-1.0`/`SIL OFL-1.1`, plus five isolated file-level `MPL-2.0` upstream Tauri crates in the desktop shell) and host OS shared libraries (`GTK3`/`WebKitGTK`/`Cairo`) on Linux desktop; see [`NOTICE`](../NOTICE). All third-party product names are trademarks of their respective owners. Pixelogy is for Research Use Only (Not for Clinical Diagnosis) and is not affiliated with or endorsed by any commercial vendor.</sub>
