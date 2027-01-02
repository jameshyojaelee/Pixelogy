<div align="center">
  <img src="assets/icon.svg" alt="Pixelogy" width="88" height="88" />
  <h1>Pixelogy</h1>
  <p><strong>Open-source image analysis for the wet lab — from Western blots to 3D confocal stacks, whole slides, and spatial omics.</strong><br/>
  Pure-Rust desktop (<code>31.9 MiB</code> macOS app, <code>&lt; 35 MiB</code>, zero bundled ML weights), WebGPU browser Studio, Slurm HPC CLI, and 58-tool MCP server.</p>

  <p>
    <a href="https://jameshyojaelee.github.io/Pixelogy/download/"><img src="assets/btn-download.svg" alt="Download Desktop" height="40" /></a>&nbsp;&nbsp;
    <a href="#cli-and-ai-agents"><img src="assets/btn-cli.svg" alt="CLI &amp; MCP Setup" height="40" /></a>&nbsp;&nbsp;
    <a href="https://jameshyojaelee.github.io/Pixelogy/"><img src="assets/btn-web.svg" alt="Launch Web Studio" height="40" /></a>
  </p>

  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/pixelogy-commercial-poster.png" />
    <img src="assets/pixelogy-commercial.webp" alt="Pixelogy v0.3.0 launch showcase: 3D volumes, neural nuclei segmentation, SAM 2.1 interactive prompting, linked plots, spatial omics, and local manuscript integrity checks" width="100%" />
  </picture>

  <p>
    <img src="https://img.shields.io/badge/release-v0.3.0-1d4ed8.svg" alt="Pixelogy v0.3.0" />
    <img src="https://img.shields.io/badge/license-MIT-1d4ed8.svg" alt="MIT License" />
    <img src="https://img.shields.io/badge/macOS%20App-31.9%20MiB%20(%3C%2035%20MiB)-1d4ed8.svg" alt="macOS app 31.9 MiB" />
    <img src="https://img.shields.io/badge/Codecs-36%20Bio%20Formats-0f766e.svg" alt="36 Bio Formats" />
    <img src="https://img.shields.io/badge/Model%20Zoo-16%20Verified%20ONNX-0f766e.svg" alt="16 Verified ONNX Packs" />
    <img src="https://img.shields.io/badge/MCP-58%20Tools%20%C2%B7%206%20Hosts-b45309.svg" alt="MCP 58 Tools · 6 AI Hosts" />
  </p>
  <p>
    <sub><a href="https://jameshyojaelee.github.io/Pixelogy/guide/">Guide book</a> · <a href="docs/USER_GUIDE.md">User Guide</a> · <a href="docs/ARCHITECTURE_V04.md">v0.4 Architecture</a> · <a href="docs/BYO_ONNX_EXPORT_GUIDE.md">Model Zoo &amp; ONNX</a> · <a href="https://github.com/jameshyojaelee/Pixelogy/releases/latest">Releases</a> · <a href="https://github.com/jameshyojaelee/Pixelogy/releases/latest/download/SHA256SUMS.txt">Checksums</a></sub>
  </p>
</div>

## Interactive Showcase

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/demo-3d-volume-nuclei.webp" alt="WebGPU 3D volume raymarching with clip planes and segmented nuclei surfaces on hiPSC stacks" width="100%" /><br/>
      <sub>WebGPU 3D volume raymarching, Z-clipping, and 3D neural nuclei segmentation</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/demo-dense-nuclei-proofread.webp" alt="Dense brightfield H&E (RUO) and fluorescence nuclei segmentation with interactive split and merge proofreading" width="100%" /><br/>
      <sub>Dense H&amp;E (RUO) &amp; fluorescence nuclei with split-knife and merge proofreading</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="assets/demo-sam-linked-plot.webp" alt="Interactive SAM 2.1 single-box prompting synchronized with bidirectional biaxial scatter plot lasso selection" width="100%" /><br/>
      <sub>SAM 2.1 box/click prompting linked to bidirectional biaxial plot lasso gating</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/demo-model-zoo-spatial.webp" alt="One-click Model Zoo denoising, scratch-wound segmentation, and 10x Visium spatial gene expression overlays" width="100%" /><br/>
      <sub>Model Zoo restoration, phase-contrast scratch assays, and Visium spatial overlays</sub>
    </td>
  </tr>
</table>

## What You Can Analyze

| Mode | Capabilities |
| :--- | :--- |
| **Blots & Gels** | Western blots (curved lanes, TPN, MW PCHIP, neural band detection), DNA/RNA gels, EMSA, 2D-PAGE/DIGE, cytokine arrays, TLC |
| **Fluorescence & 3D** | WebGPU 3D volume & segmented nuclei surfaces, 3D FFT RL deconvolution, 3D neural/classical objects, Coloc2, FRAP, FISH *(RUO)*, FLIM, SMLM |
| **Spatial, AI & Omics** | 1-click Model Zoo (16 HF packs + BioImage.IO), interactive `SAM 2.1` prompting & Z-propagation, mask proofreading, linked biaxial plot↔cell lasso, 10x Visium/Xenium/`.h5ad`/SpatialData overlays, multiplex IF & tumor-margin bands *(RUO)* |
| **Histology *(RUO)*** | H-DAB, H&E, custom stains, WSI (`.svs`/`.ndpi`/`.mrxs`), IHC (`Ki-67`, `HER2`, `ER/PR`, `PD-L1`), fibrosis stains, stereology, patch search, Attention-MIL, serial registration, smart wand |
| **Plates & Microbio** | 96/384-well HCS plate heatmaps, neural scratch-wound closure, colonies, plaques, disk diffusion, ELISPOT, hemocytometer, organoids |
| **Live, EM & Preclinical** | Calcium/FRET traces, LAP tracking, beat kinetics, arena/CASA tracking, neurites/spines, comet, TEM/SEM, `IVIS` & `micro-CT` *(RUO)*, local manuscript integrity scanner |

Display brightness, contrast, and LUT changes never alter underlying pixel measurements.

## Native Codecs, Verified Model Zoo & Portable Studies

- **36 bio-imaging formats (`35` native zero-Java + `1` Leica `.scn` WSI bridge):** TIFF/BigTIFF, OME-TIFF, OME-Zarr (v0.4/v0.5), ImageJ TIFF/`.roi`/`.zip`, PNG/JPEG/GIF/`.bmp`, Zeiss `.czi`/`.lsm`, Nikon `.nd2`, Leica `.lif`, Bio-Rad `.scn`, Aperio `.svs`, Hamamatsu `.ndpi`, 3DHISTECH `.mrxs`, Akoya `.qptiff`, Cytiva `.gel`, LI-COR, Olympus `.vsi`/`.oib` & **native `REF_LSM0` `.oir`** (`368 / 368` = `100.0%` real cached bio-imaging files decoded cleanly), DICOM, NIfTI, AVI, plus new pure-Rust **HDF5**, **Imaris `.ims`**, **`.nrrd`**, **10x Visium CytAssist**, **AnnData `.h5ad`**, and **SpatialData `.zarr`**.
- **16 verified ONNX packs on [Hugging Face](https://huggingface.co/jameshyojaelee/pixelogy-models)** (pinned at immutable commit `9a3455f9e03124e1d53ecef528d6839fa35ae121`, **`8` first-party MIT + `8` permissive upstream**; zero bundled weights keeping the app `< 35 MiB`), plus optional SHA-256-verified `pixelogy-ort` GPU acceleration (CoreML / DirectML / CUDA) and BioImage.IO `rdf.yaml` import — see the [Model Zoo & ONNX guide](docs/BYO_ONNX_EXPORT_GUIDE.md).
- **Reproducible outputs:** 1-click channel-strip & zoom-inset figure composer, uncropped journal Source Data PDFs, Fiji `.roi`/`.zip` & QuPath `.geojson` interop, Python (`scikit-image`) & ImageJ `.ijm` code ejection, and cryptographically verified `.pixelogy-study` bundles (+ Python/R SDK).
- **v0.4 Modular Platform & Ecosystem Crates ([Architecture Guide](docs/ARCHITECTURE_V04.md)):**
  - `pixelogy-verify` — Ed25519 Verified Figure Protocol (`C2PA-for-Science`) with lossless receipt embedding/extraction in PNG (`iTXt`), SVG (`<metadata>`), PDF, and JSON.
  - `pixelogy-wgpu` — Shared WGSL GPU compute crate (Metal/Vulkan/DX12 + Browser WebGPU mirror) with automatic deterministic CPU fallback (`fft3d_rl`, `hessian3d_frangi`, `basic_shading`, `optflow_reg`).
  - `pixelogy-serve` — Single-binary read-only lab NAS pyramid tile & OME-Zarr HTTP server with bounded LRU cache, Bearer token auth, and loopback default (`127.0.0.1:47860`).
  - `pixelogy-vault` — Zero-cloud incremental bio-image vault, 64-dim morphology patch search, and lab-wide pre-submission cross-paper duplication shield.
  - `pixelogy-py` & `napari-pixelogy` — Zero-JVM PyO3 + Maturin Python/NumPy bindings (`pixelogy`) and lightweight `npe2` napari plugin with QuPath GeoJSON ↔ `.pixelogy-study` interop.
  - `osi-live-v2` — Signed loopback-only HMAC-SHA256 bridge connecting Pixelogy with `FlowCyto`, `pStash`, `FigSmith`, `SigCurve`, and `OpenScienceInfra-iOS`.

## Benchmarks (Verified `v0.3.0`)

Evaluated locally on strict zero-leakage held-out public splits (`1` CPU thread, zero borrowed literature numbers), backed by our 7-pillar V&V suite (**`203 / 205` executed checks PASS = `99.02%`**, `5 / 7` pillars PASS, `6` skipped uncached; `0` panics, `0` NaN/Inf). Full methodology, known limits, and tables live in [`VV_MASTER_VERDICT.json`](docs/benchmarks/VV_MASTER_VERDICT.json), [`audited_benchmark_data.json`](docs/benchmarks/audited_benchmark_data.json), [`PUBLIC_DATASET_VERIFICATION.md`](docs/PUBLIC_DATASET_VERIFICATION.md), and [`VALIDATION_MATRIX.md`](docs/VALIDATION_MATRIX.md).

<p align="center">
  <img src="docs/benchmarks/pixelogy-accuracy-benchmarks.png" alt="Pixelogy v0.3.0 Classical and MIT Neural models vs StarDist, Cellpose, QuPath, SimpleITK, and scikit-image across held-out 2D nuclei, DeepLIIF Ki-67 IHC (RUO), and crowded BBBC024 3D volumes" width="100%" /><br/>
  <sub>Held-out 1-thread CPU benchmarks across 2D nuclei (<code>BBBC039</code>, <code>BBBC038</code> fluo &amp; H&amp;E), <code>DeepLIIF Ki-67</code> (RUO; neural leads cross-organ at <code>4.99 pp</code> MAE), and 35 crowded <code>BBBC024</code> 3D stacks (<code>35/35</code> exact counts, <code>F1=1.000</code>).</sub>
</p>

> **Honest caveats:** On held-out `BBBC038` brightfield H&E (`n = 23`), `pixelogy-nuclei-2d-brightfield` reaches **`0.752` F1** (`0.629` AP@0.5) with train-split-calibrated thresholds (`seed=0.35, cluster=0.40`) versus **`0.713` F1** (`0.566` AP@0.5) at default `0.50/0.50`. Track B upstream `instanseg-2d-*` ONNX packs deliver accurate seed counts (`r = 0.945–0.983`, `0` blank-well FP, 0-diff ORT vs `tract-onnx` parity) but narrow exported pixel-bandwidth sigma yields under-radiused mask cores (`AP@0.5 = 0.0`); use first-party MIT `pixelogy-nuclei-2d-*` models for calibrated full-mask segmentation.

<p align="center">
  <img src="docs/benchmarks/pixelogy-forensics-and-speed.png" alt="Pixelogy vs pHash, OpenCV ORB+RANSAC, and scikit-image SSIM on 453 manuscript figures, plus 10 single-task 1-thread CPU speedups including 3D FFT RL deconvolution" width="100%" /><br/>
  <sub>Local manuscript forensics (238 clean + 215 manipulated figures: <code>0.0%</code> FPR, <code>94.9%</code> recall, <code>12/12</code> blot splices) and all <code>10/10</code> single-task 1-thread CPU speedups green (<code>1.03×–42.8×</code>, including 3D FFT RL deconvolution at <code>1.50×</code> CLI / <code>1.36×</code> in-proc for 20-iter and <code>1.31×</code> CLI / <code>1.17×</code> in-proc for 10-iter vs. <code>scikit-image</code>).</sub>
</p>

<p align="center">
  <img src="docs/benchmarks/pixelogy-qualitative-visual-grid.png" alt="Six-panel real-data visual showcase: BBBC038 H&E nuclei, BBBC039 crowded fluorescence, BBBC024 and real hiPSC BBBC034 3D stacks, SAM 2.1 single-box prompt, denoising and scratch wound, and Visium spatial gene overlays" width="100%" /><br/>
  <sub>Real-data qualitative gallery: dense H&amp;E &amp; fluorescence nuclei, crowded 3D <code>BBBC024</code> &amp; real <code>BBBC034</code> hiPSC volumes, <code>SAM 2.1</code> 1-box mask (<code>IoU 0.921</code>), <code>+11–13 dB</code> denoising &amp; scratch closure (<code>IoU 0.913</code>), and Visium gene overlays.</sub>
</p>

## CLI and AI Agents

The Node CLI and **58-tool MCP server** require Node.js 20+:

```bash
git clone https://github.com/jameshyojaelee/Pixelogy.git && cd Pixelogy
npm install && npm run build && npm link -w @pixelogy/cli -w @pixelogy/mcp-server
pixelogy install-agent --host all --dry-run && pixelogy install-agent --host all
```

`pixelogy-hpc` is a zero-GUI Rust binary for workstations, Slurm clusters, and pipelines ([Linux release](https://github.com/jameshyojaelee/Pixelogy/releases/latest/download/pixelogy-hpc-linux-x64.tar.gz) or `cargo build --release -p pixelogy-cli`):

```bash
pixelogy-hpc models pull pixelogy-nuclei-2d-fluo --json                                             # Opt-in SHA-256-verified pull from Hugging Face
pixelogy-hpc quantify ./nuclei_16bit.tif --mode segment --engine neural --json                      # 2D neural fluorescence nuclei (or --engine classical)
pixelogy-hpc v2 objects3d ./confocal_zstack.tif --engine neural-3d --json                           # 3D anisotropic neural nuclei & morphometry
pixelogy-hpc v2 restore ./noisy_fluo.tif --mode denoise-2d --out ./denoised.tif --json              # Neural 2D/3D denoising or virtual DAPI staining
pixelogy-hpc v2 spatial-omics inspect ./visium_sample/ --json                                       # Inspect Visium, .h5ad, or SpatialData .zarr
pixelogy-hpc v2 spatial-omics query-gene ./visium_sample/ --gene EPCAM --json                       # Query raw or normalized gene expression
pixelogy-hpc study inspect ./experiment.pixelogy-study --json                                       # Inspect & verify portable .pixelogy-study bundle
pixelogy-hpc scan-manuscript ./manuscript_panels/ --json                                            # Local manuscript scanner (exit 4 on dup/splice; --no-splice for abutting/JPEG)
```

**Privacy & minimal network transparency:** **Zero image data, file paths, pixel statistics, or personal identifiers ever leave your device** during local analysis. **Zero silent model downloads ever occur:** Hugging Face ONNX weights and optional `pixelogy-ort` runtimes are pulled strictly on explicit user opt-in with constant-time SHA-256 verification and are **hard-blocked in Air-Gapped mode (`--airgapped`)**. Connected cloud AI hosts default to `metrics_only` (blocks pixel previews and scrubs PHI; `airgapped` blocks all non-loopback traffic). The hosted Web Studio sends one anonymous, cookie-free `studio_open` ping per tab session to `openscienceinfra.com/api/event` (never in Desktop, CLI, or MCP); Desktop update checks query the Ed25519-signed release manifest (`openscienceinfra.com/api/updates/pixelogy/latest.json`) with app version, OS, and CPU architecture only (disableable in Preferences and hard-blocked in Air-Gapped mode; `pixelogy-hpc` makes zero unsolicited network calls). See the [User Guide](docs/USER_GUIDE.md), [Security Policy](.github/SECURITY.md), and [Model Zoo & ONNX Guide](docs/BYO_ONNX_EXPORT_GUIDE.md).

## Development, Citation & License

```bash
npm install && npm run build && npm run typecheck && npm test   # Build pixelogy-wasm (+SIMD128), packages & Studio, then verify
```

See the [Changelog](docs/CHANGELOG.md) for full `v0.3.0` release notes. If you use Pixelogy in your research, please cite:

> Lee, J. H., & Pixelogy Contributors. *Pixelogy* [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25662509

Clean-room Rust and TypeScript core licensed under [MIT](LICENSE) (`cargo-deny` enforced: zero GPL, LGPL, AGPL, or non-commercial `CC-BY-NC` dependencies or bundled model weights), built with permissive transitive crates (`MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `Zlib`, `CC0-1.0`, `SIL OFL-1.1`, plus five isolated file-level `MPL-2.0` upstream Tauri crates in the desktop shell) and linking standard OS shared libraries (`GTK3` / `WebKitGTK` / `Cairo`) on Linux desktop; full credits are in [NOTICE](NOTICE). Part of [Open Science Infra](https://openscienceinfra.com) with bridges to [pStash](https://github.com/jameshyojaelee/pStash), [SigCurve](https://github.com/jameshyojaelee/SigCurve), [FlowCyto](https://github.com/jameshyojaelee/FlowCyto), and [FigSmith](https://github.com/jameshyojaelee/FigSmith).

<sub>**Research Use Only (RUO):** Not for clinical diagnosis or patient management. This applies to all pathology/IHC (`Ki-67`, `HER2`, `ER/PR`, `PD-L1`, stereology, pathology AI, virtual staining), cytogenetics (`FISH`, micronucleus), and preclinical (`IVIS`, `micro-CT`, `tumor volume`) modules. Product names are trademarks of their respective owners. Pixelogy is not affiliated with or endorsed by any commercial vendor.</sub>
