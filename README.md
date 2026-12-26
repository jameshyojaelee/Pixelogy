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
    <img src="https://img.shields.io/badge/MCP-45%20Tools%20%C2%B7%206%20Hosts-b45309.svg" alt="MCP 45 Tools · 6 AI Hosts" />
  </p>
  <p>
    <sub><a href="https://jameshyojaelee.github.io/Pixelogy/guide/">Guide book</a> · <a href="https://github.com/jameshyojaelee/Pixelogy/releases/latest">All releases</a> · <a href="https://github.com/jameshyojaelee/Pixelogy/releases/latest/download/SHA256SUMS.txt">Checksums</a></sub>
  </p>
</div>

## Install

| Platform | Download | Notes |
| :--- | :--- | :--- |
| macOS | [Pixelogy-macOS.dmg](https://github.com/jameshyojaelee/Pixelogy/releases/latest/download/Pixelogy-macOS.dmg) | The app is unsigned. On first launch, use System Settings → Privacy & Security → Open Anyway, or run `xattr -cr /Applications/Pixelogy.app` |
| Windows 10/11 (x64) | [Pixelogy-Windows-Setup.exe](https://github.com/jameshyojaelee/Pixelogy/releases/latest/download/Pixelogy-Windows-Setup.exe) | |
| Linux (x64) | [.deb](https://github.com/jameshyojaelee/Pixelogy/releases/latest/download/Pixelogy-Linux-x64.deb) or [.AppImage](https://github.com/jameshyojaelee/Pixelogy/releases/latest/download/Pixelogy-Linux-x64.AppImage) | For clusters, use the [command-line build](https://github.com/jameshyojaelee/Pixelogy/releases/latest/download/pixelogy-hpc-linux-x64.tar.gz) |
| Browser | [Launch Web Studio](https://jameshyojaelee.github.io/Pixelogy/) | Works in Chrome, Safari, Edge, and Firefox. Images aren't uploaded |

You don't need Java, Conda, or a license key.

## What you can analyze

| Mode | Examples |
| :--- | :--- |
| Blots and gels | Western blots with total protein normalization, DNA/RNA gels, EMSA, 2D gels, TLC plates |
| Fluorescence and 3D | Z-stacks, colocalization, deconvolution, 3D segmentation, FRAP, FISH spots, FLIM |
| Spatial imaging | Multiplex IF gating, neighborhood analysis, trainable pixel classifier, your own ONNX models |
| Histology | H-DAB and custom stains, whole slides, Ki-67, HER2, ER/PR, PD-L1, fibrosis stains, stereology |
| Plates and microbiology | Colonies, scratch wounds, plaques, disk diffusion, ELISPOT, hemocytometer counts, organoids |
| Live imaging and behavior | Calcium and FRET traces, cell tracking, beat kinetics, arena tracking, sperm motility |
| Morphology and EM | Neurites and spines, comet assay, micronuclei, mitochondria, myelin g-ratio, roots, droplets |
| Preclinical and figure checks | IVIS, micro-CT, tumor volume, manuscript duplication scanner |

Changing brightness or contrast only affects the display, never the measurements.

The manuscript scanner looks for panels that were reused, rotated, flipped, or cropped across a folder of figures, and for blot splices. It runs locally, so unpublished figures stay with you. Use `--no-splice` for JPEG and GIF files because compression can trigger false splice hits.

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/screenshots/studio-real-histology-hdab.png" alt="H-DAB stain separation on a histology image in Pixelogy light mode" width="100%" /><br/>
      <sub>H-DAB stain separation and IHC scoring</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/screenshots/studio-dark-confocal.png" alt="Four-channel confocal Z-stack in Pixelogy dark mode" width="100%" /><br/>
      <sub>16-bit, four-channel confocal stack with colocalization</sub>
    </td>
  </tr>
</table>

## Files and exports

Pixelogy opens TIFF, OME-TIFF, OME-Zarr, `.czi`, `.nd2`, `.lif`, `.scn`, `.lsm`, `.svs`, `.qptiff`, `.gel`, `.oir`, `.vsi`, `.oib`, DICOM, NIfTI, and AVI. The `.nd2`, `.lif`, `.scn`, `.lsm`, `.oir`, `.vsi`, and `.oib` readers have only been tested on synthetic files so far, so compare your first few images with the vendor software.

It reads and writes Fiji `.roi`/`.zip` and QuPath `.geojson` regions, and has a Fiji keyboard preset. Each analysis is saved as a recipe you can rerun or export as a Python (`scikit-image`) or ImageJ `.ijm` script. Blots can be exported as uncropped source-data files for journal submission.

On 23,617 nuclei from the public BBBC039 set, Pixelogy's counts correlate with the ground truth at r = 0.9491. The [verification report](docs/PUBLIC_DATASET_VERIFICATION.md) lists every public dataset and result.

<p align="center">
  <img src="docs/benchmarks/ground-truth-nuclei-accuracy.png" alt="Pixelogy nuclear count accuracy against ground truth on Broad BBBC039v1 (r = 0.9491) and BBBC038v1 (r = 0.9168)" width="100%" />
</p>

## CLI and AI agents

The CLI and MCP server need Node.js 20 or later and install from source.

```bash
git clone https://github.com/jameshyojaelee/Pixelogy.git && cd Pixelogy
npm install && npm run build && npm link -w @pixelogy/cli -w @pixelogy/mcp-server

# Connect Claude, Codex, ChatGPT, Ollama, and other clients (preview first)
pixelogy install-agent --host all --dry-run && pixelogy install-agent --host all
```

`pixelogy-hpc` is a separate binary for clusters and scripts, included in the [Linux command-line build](https://github.com/jameshyojaelee/Pixelogy/releases/latest/download/pixelogy-hpc-linux-x64.tar.gz):

```bash
# Scan a folder of figure panels (exit code 4 if duplicates or splices are found)
pixelogy-hpc scan-manuscript ./manuscript_panels/ --json
```

Image analysis runs locally. If you connect a cloud assistant, it receives the results and any image previews you allow. For unpublished or clinical images, the `metrics_only` privacy setting blocks previews. The [user guide](docs/USER_GUIDE.md) explains the settings, and the [ONNX guide](docs/BYO_ONNX_EXPORT_GUIDE.md) covers adding segmentation models.

## Development

```bash
npm install && npm run build          # Build pixelogy-wasm (+SIMD128), packages, and Studio web dist
npm run typecheck && npm test         # Strict TS check + 307 Vitest tests
```

See the [changelog](CHANGELOG.md) for recent changes.

## Citation

If you use Pixelogy in your research, please cite it:

> Lee, J. H., & Pixelogy Contributors. *Pixelogy* [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25662509

This DOI covers all versions. To cite the exact version you used, take its DOI from the [Zenodo page](https://doi.org/10.5281/zenodo.25662509).

## License

[MIT](LICENSE), with third-party and dataset credits in [NOTICE](NOTICE). Pixelogy is part of [Open Science Infra](https://openscienceinfra.com) and can pass data to [pStash](https://github.com/jameshyojaelee/pStash), [SigCurve](https://github.com/jameshyojaelee/SigCurve), [FlowCyto](https://github.com/jameshyojaelee/FlowCyto), and [FigSmith](https://github.com/jameshyojaelee/FigSmith).

<sub>For research use only, not for clinical diagnosis. This includes the pathology, cytogenetics, and preclinical modules. Product names are trademarks of their respective owners. Pixelogy is not affiliated with or endorsed by any commercial vendor.</sub>
