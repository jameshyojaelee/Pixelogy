<div align="center">
  <img src="assets/icon.svg" alt="Pixelogy" width="88" height="88" />
  <h1>Pixelogy</h1>
  <p><strong>Open-source image analysis for the wet lab, from Western blots to confocal stacks and whole slides.</strong><br/>
  Pixelogy covers 35+ assays in one <code>27.3 MiB</code> macOS app. It also runs on Windows and Linux, in the browser, and on Slurm clusters.</p>

  <p>
    <a href="https://jameshyojaelee.github.io/Pixelogy/download/"><img src="assets/btn-download.svg" alt="Download Desktop" height="40" /></a>&nbsp;&nbsp;
    <a href="#cli-and-ai-agents"><img src="assets/btn-cli.svg" alt="CLI &amp; MCP Setup" height="40" /></a>&nbsp;&nbsp;
    <a href="https://jameshyojaelee.github.io/Pixelogy/"><img src="assets/btn-web.svg" alt="Launch Web Studio" height="40" /></a>
  </p>

  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/pixelogy-commercial-poster.png" />
    <img src="assets/pixelogy-commercial.webp" alt="Pixelogy analyzing blots, confocal stacks, histology, and live-cell images, and checking manuscript figures for duplicated panels" width="100%" />
  </picture>

  <p>
    <img src="https://img.shields.io/badge/license-MIT-1d4ed8.svg" alt="MIT License" />
    <img src="https://img.shields.io/badge/macOS%20App-27.3%20MiB%20(%3C%2035%20MB)-1d4ed8.svg" alt="macOS app 27.3 MiB" />
    <img src="https://img.shields.io/badge/MCP-51%20Tools%20%C2%B7%206%20Hosts-b45309.svg" alt="MCP 51 Tools · 6 AI Hosts" />
  </p>
  <p>
    <sub><a href="https://jameshyojaelee.github.io/Pixelogy/guide/">Guide book</a> · <a href="https://github.com/jameshyojaelee/Pixelogy/releases/latest">All releases</a> · <a href="https://github.com/jameshyojaelee/Pixelogy/releases/latest/download/SHA256SUMS.txt">Checksums</a></sub>
  </p>
</div>

## What you can analyze

| Mode | Examples |
| :--- | :--- |
| Blots and gels | Western blots with total protein normalization, DNA/RNA gels, EMSA, 2D gels, TLC plates |
| Fluorescence and 3D | Z-stacks, colocalization, deconvolution, 3D segmentation, FRAP, FISH spots *(RUO)*, FLIM |
| Spatial imaging | Multiplex IF gating, neighborhood and tumor-margin distance bands *(RUO)*, cell phenotyping with spatial-gap holdout *(RUO)*, trainable pixel classifier, your own ONNX models |
| Histology *(RUO)* | H-DAB, H&E, and custom stains, whole slides, IHC scoring (`Ki-67`, `HER2`, `ER/PR`, `PD-L1`) *(RUO)*, fibrosis stains *(RUO)*, stereology *(RUO)*, patch embeddings, morphology search *(RUO)*, slide Attention-MIL *(RUO)*, serial-section alignment, smart tissue wand |
| Plates and microbiology | Colonies, scratch wounds, plaques, disk diffusion, ELISPOT, hemocytometer counts, organoids |
| Live imaging and behavior | Calcium and FRET traces, cell tracking, beat kinetics, arena tracking, sperm motility |
| Morphology and EM | Neurites and spines, comet assay, micronuclei *(RUO)*, mitochondria, myelin g-ratio, roots, droplets |
| Preclinical *(RUO)* and figure checks | `IVIS` *(RUO)*, `micro-CT` *(RUO)*, 3D `tumor volume` *(RUO)*; local manuscript duplication and blot-splice scanner |

Changing brightness or contrast only affects the display, never the measurements.

The manuscript scanner checks both **folders of separate figure panels** and **single multi-panel composite figures** locally (no cloud upload) for reused, $90^\circ/180^\circ/270^\circ$-rotated, flipped, rescaled, contrast-shifted, or partially cropped regions, plus 1D blot-splice seams (covers all 8 orthogonal dihedral symmetries, not arbitrary non-$90^\circ$ free-angle rotations; pass `--no-splice` on abutting non-blot composites or lossy JPEG/GIF figures).

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/screenshots/studio-real-histology-hdab.png" alt="H-DAB stain separation on a histology image in Pixelogy light mode (Research Use Only)" width="100%" /><br/>
      <sub>H-DAB stain separation and IHC scoring (RUO)</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/screenshots/studio-dark-confocal.png" alt="Four-channel confocal Z-stack in Pixelogy dark mode" width="100%" /><br/>
      <sub>16-bit, four-channel confocal stack with colocalization</sub>
    </td>
  </tr>
</table>

## Files and exports

Pixelogy includes 31 binary format codecs (`22` Tier-1 native, `8` Tier-2 native, `1` Tier-3 external bridge): TIFF, BigTIFF, OME-TIFF, OME-Zarr (v0.4/v0.5), ImageJ TIFF, PNG, JPEG, GIF, Windows `.bmp`, `.czi`, `.lsm`, `.nd2`, `.lif`, Bio-Rad `.scn`, `.svs`, `.ndpi`, `.mrxs`, `.qptiff`, `.gel`, LI-COR (`.tif`/`.zip`), `.oir`, `.vsi`/`.ets`, `.oib`, DICOM, NIfTI, and AVI, plus Leica `.scn` WSI (`bioformats2raw` bridge). Across our cached public bio-imaging audit, **`366 / 368` real instrument and benchmark files decode cleanly** (`0` unexpected errors, `0` panics); `2` proprietary Olympus FluoView `REF_LSM0` `.oir` captures return structured `exit 3` (`ExternalBridgeRequired`) recommending 16-bit OME-TIFF export or `bioformats2raw`. Cytiva `.gel`, LI-COR (`.tif`/`.zip`), Bio-Rad `.scn`, `.oib`, OME-Zarr v0.5, standalone >4 GB BigTIFF, and uncached `.ndpi`/`.mrxs` slides remain synthetic- or oracle-verified rather than tested on cached vendor captures.

It reads and writes Fiji `.roi`/`.zip` and QuPath `.geojson` regions, includes a Fiji keyboard preset, exports reproducible Python (`scikit-image`) or ImageJ `.ijm` scripts, and saves uncropped source-data files for journal submission.

## Benchmarks

Evaluated head-to-head on identical public ground-truth cohorts with default CLI flags, `1` CPU thread, and zero bundled ML weights (`BBBC039v1`, `BBBC038v1`, `BBBC024`, DeepLIIF Ki-67 *(RUO)*, multi-modality forensics suites, and Python reference libraries). For dense or mixed-stain histology requiring higher instance precision, Pixelogy also supports opt-in local **BYO-ONNX** deep learning (`tract-onnx`) or external `--mask` inputs; full per-dataset tables, `T1a` vs. `T1b` scope boundaries, and known limits are in the [public dataset verification report](docs/PUBLIC_DATASET_VERIFICATION.md) and [31-codec × 14-domain validation matrix](docs/VALIDATION_MATRIX.md).

<p align="center">
  <img src="docs/benchmarks/pixelogy-accuracy-benchmarks.png" alt="Pixelogy vs StarDist, Cellpose, QuPath, SimpleITK, and scikit-image across 2D nuclear segmentation, DeepLIIF Ki-67 IHC (RUO), and BBBC024 3D volumetric segmentation on 1 CPU thread" width="100%" /><br/>
  <sub>Matched 1-thread CPU benchmarks vs. StarDist, Cellpose, QuPath, SimpleITK, and scikit-image across 2D nuclear segmentation (923 images), DeepLIIF Ki-67 IHC (RUO, breast &amp; cross-organ), and BBBC024 3D LZW stacks.</sub>
</p>

<p align="center">
  <img src="docs/benchmarks/pixelogy-forensics-and-speed.png" alt="Pixelogy vs pHash, OpenCV ORB+RANSAC, and scikit-image SSIM on 453 manuscript forensics figures, plus single-task 1-thread CPU speedup and numerical parity vs SciPy, scikit-image, scikit-learn, and SimpleITK" width="100%" /><br/>
  <sub>Local manuscript forensics (238 clean + 215 manipulated figures) vs. pHash, OpenCV ORB+RANSAC, and SSIM, plus single-task 1-thread CPU speedup and numerical parity against Python reference libraries.</sub>
</p>

## CLI and AI agents

The CLI and MCP server need Node.js 20 or later and install from source.

```bash
git clone https://github.com/jameshyojaelee/Pixelogy.git && cd Pixelogy
npm install && npm run build && npm link -w @pixelogy/cli -w @pixelogy/mcp-server

# Connect Claude, Codex, ChatGPT, Ollama, and other clients (preview first)
pixelogy install-agent --host all --dry-run && pixelogy install-agent --host all
```

`pixelogy-hpc` is a zero-GUI binary for workstations, Slurm clusters, and scripts, included in the [Linux command-line build](https://github.com/jameshyojaelee/Pixelogy/releases/latest/download/pixelogy-hpc-linux-x64.tar.gz) (or built locally via `cargo build --release -p pixelogy-cli`):

```bash
pixelogy-hpc quantify ./nuclei_16bit.tif --mode segment --json                                      # 2D fluorescence nuclei
pixelogy-hpc quantify ./biopsy_he.tif --mode histology --stain he --json                            # Brightfield H&E deconvolution
pixelogy-hpc v2 pathology --assay ihc --input ./ki67_tile.png --params '{"mode":"ki67"}' --json     # Ki-67 IHC (RUO; add --mask for external/BYO-ONNX labels)
pixelogy-hpc v2 objects3d ./confocal_zstack.tif --json                                              # 3D volumetric segmentation & morphometry
pixelogy-hpc scan-manuscript ./manuscript_panels/ --json                                            # Local manuscript scanner (exit 4 on dup/splice; add --no-splice for abutting/JPEG)
```

**Privacy & network transparency:** **Zero image data, file paths, pixel statistics, or personal identifiers ever leave your device** during local analysis. If you explicitly connect a cloud AI assistant, the default `metrics_only` privacy tier blocks all image previews and scrubs PHI tags (`open` allows downsampled previews to your chosen host; `airgapped` blocks all non-loopback traffic). The hosted Web Studio sends one anonymous, cookie-free `studio_open` session ping per tab session to `openscienceinfra.com/api/event` (and hosted GitHub Pages may enable cookie-free Cloudflare Web Analytics); Desktop update checks query the Ed25519-signed release manifest (`openscienceinfra.com/api/updates/pixelogy/latest.json`) with app version, OS, and CPU architecture only (disableable in Preferences and hard-blocked in Air-Gapped mode; `pixelogy-hpc` makes zero network calls). See the [user guide](docs/USER_GUIDE.md), [security policy](.github/SECURITY.md), and [BYO-ONNX guide](docs/BYO_ONNX_EXPORT_GUIDE.md).

## Development

```bash
npm install && npm run build          # Build pixelogy-wasm (+SIMD128), packages, and Studio web dist
npm run typecheck && npm test         # Strict TS check + Vitest test suite
```

See the [changelog](docs/CHANGELOG.md) for recent changes.

## Citation

If you use Pixelogy in your research, please cite it:

> Lee, J. H., & Pixelogy Contributors. *Pixelogy* [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25662509

This DOI covers all versions. To cite the exact version you used, take its DOI from the [Zenodo page](https://doi.org/10.5281/zenodo.25662509).

## License

Clean-room Rust and TypeScript core licensed under [MIT](LICENSE) (`cargo-deny` enforced: zero GPL, LGPL, AGPL, or non-commercial `CC-BY-NC` dependencies or bundled model weights), built with standard permissive transitive crates (`MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `Zlib`, `CC0-1.0`, `SIL OFL-1.1`, plus five isolated file-level `MPL-2.0` upstream Tauri crates in the desktop shell) and linking standard OS shared libraries (`GTK3` / `WebKitGTK` / `Cairo`) on Linux desktop; full third-party and dataset credits are in [NOTICE](NOTICE). Pixelogy is part of [Open Science Infra](https://openscienceinfra.com) and can pass data to [pStash](https://github.com/jameshyojaelee/pStash), [SigCurve](https://github.com/jameshyojaelee/SigCurve), [FlowCyto](https://github.com/jameshyojaelee/FlowCyto), and [FigSmith](https://github.com/jameshyojaelee/FigSmith).

<sub>**Research Use Only (RUO):** Not for clinical diagnosis or patient management. This applies to all pathology/IHC (`Ki-67`, `HER2`, `ER/PR`, `PD-L1`, stereology, pathology AI), cytogenetics (`FISH`, micronucleus), and preclinical (`IVIS`, `micro-CT`, `tumor volume`) modules. Product names are trademarks of their respective owners. Pixelogy is not affiliated with or endorsed by any commercial vendor.</sub>
