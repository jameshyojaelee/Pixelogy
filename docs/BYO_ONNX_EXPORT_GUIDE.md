# Pixelogy Model Zoo, GPU Runtime & BYO-ONNX Export Guide

Pixelogy runs local ONNX models with **zero bundled weights** (keeping the macOS app `< 35 MiB`), **zero silent downloads**, and **zero cloud image uploads**. Every model installed via the 1-click **Visual Model Zoo**, `pixelogy-hpc models pull`, BioImage.IO import, or manual Bring-Your-Own ONNX (BYO-ONNX) export passes two mandatory local checks before execution:

1. **Permissive SPDX license-metadata firewall:** Curated and BYO manifests must declare `MIT`, `BSD-3-Clause`, `BSD-2-Clause`, `Apache-2.0`, `ISC`, `CC0-1.0`, or `0BSD` and must not reference restricted copyleft or non-commercial licenses/datasets (`GPL`/`LGPL`/`AGPL`, `CC-BY-NC`, `CC-BY-SA`, `ShareAlike`, `Copyleft`, `All Rights Reserved`, `TissueNet`, `MoNuSeg`, `PanNuke`, `LIVECell`, `DeepCell`/`Mesmer`, `DynamicNuclearNet`, `Cellpose`/`cyto2`/`cyto3`/`cpsam`, `CoNSeP`, `CPM17`, `Lizard`, `EmbedSeg`, `NeurIPS CellSeg`, `Laminar-B`).
2. **Constant-time SHA-256 byte integrity verification:** Every `.onnx` binary is hashed against its pinned 64-character lowercase hex SHA-256 digest before atomic installation into `0700` `~/.pixelogy/models/` (`0600` files) and before every inference run.
3. **Air-Gapped protection:** Passing `--airgapped` (or enabling Air-Gapped mode in Studio) hard-blocks all outbound downloads, including Hugging Face model pulls and runtime staging.
4. **Provenance responsibility:** For user-supplied BYO-ONNX or third-party BioImage.IO checkpoints, the firewall validates manifest metadata and file bytes; verifying upstream training-data provenance remains the user's responsibility.

---

## 1. One-Click Model Zoo & `pixelogy-hpc models pull` (16 Verified Hugging Face Packs)

All **16 verified ONNX packs** (`8` first-party MIT + `8` permissive upstream) are hosted on Hugging Face at:

- **Repository:** `https://huggingface.co/jameshyojaelee/pixelogy-models`
- **Immutable pinned commit:** `9a3455f9e03124e1d53ecef528d6839fa35ae121`

Install any pack in one click from Studio (**Model Zoo** modal) or from the command line:

```bash
# List all curated models and local install status
pixelogy-hpc models list --json

# Pull and SHA-256-verify any curated pack (opt-in HTTPS; blocked in --airgapped)
pixelogy-hpc models pull pixelogy-nuclei-2d-fluo --json
pixelogy-hpc models pull pixelogy-nuclei-3d --json
pixelogy-hpc models pull meta-sam2-hvit-tiny-onnx --json

# Verify or remove a locally installed pack
pixelogy-hpc models verify pixelogy-nuclei-2d-fluo --json
pixelogy-hpc models remove pixelogy-nuclei-2d-fluo --json
```

### Track A: 8 First-Party MIT Native Packs (`pixelogy_mit_first_party`)

Compact opset-17 ONNX models trained strictly on permissive public splits (`CC0-1.0`, `CC-BY-4.0`, and MIT physics-based synthetic generators) with zero train/test leakage.

| Model ID | SPDX | Size (FP32 / FP16) | Runtime Tier | Decoder Task | Verified Held-Out Metrics |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `pixelogy-nuclei-2d-fluo` | `MIT` | `6.72 / 3.41 MB` | Tier A (`tract-onnx` / ORT / Web) | `instanseg_2d` | `BBBC039` eval (`n=39`): `F1@0.5=0.942`, `AP@0.5=0.891`, `r=0.991`; `BBBC038` test fluo (`n=53`): `F1@0.5=0.817`, `AP@0.5=0.718`; `0` blank-well FP |
| `pixelogy-nuclei-2d-brightfield` | `MIT` | `6.73 / 3.41 MB` | Tier A (`tract-onnx` / ORT / Web) | `instanseg_2d` | `BBBC038` H&E eval (`n=23`): **`F1@0.5=0.752`**, `AP@0.5=0.629`, `r=0.989` (train-calibrated `0.35/0.40`; **`0.713` F1** / `0.566` AP@0.5 at default `0.50/0.50`); `DeepLIIF` cross-organ Ki-67 *(RUO, n=91)*: **`4.99 pp` MAE**, `r=0.978` |
| `pixelogy-nuclei-3d` | `MIT` | `8.76 / 4.39 MB` | Tier B (`pixelogy-ort` / WebGPU) | `nuclei_3d_boundary_offset` | `BBBC024` 35 crowded & low-SNR 3D stacks (`700` nuclei): **`1.000` Centroid/BBox/Mask F1**, **`35/35` exact counts**; verified on real `BBBC034` hiPSC Hoechst 3D stacks |
| `pixelogy-cells-2d-dual` | `MIT` | `6.73 / 3.41 MB` | Tier A (`tract-onnx` / ORT / Web) | `instanseg_2d` (8-ch dual head) | Joint nuclei + whole-cell segmentation trained on `BBBC020` (CC0-1.0) + paired cytoplasm/nuclei generator |
| `pixelogy-scratch-2d` | `MIT` | `4.23 / 2.15 MB` | Tier A (`tract-onnx` / ORT / Web) | `scratch_wound_2d` | `ScratchSeg` held-out (`n=92`, `384×384`): **`IoU=0.913`**, **`Dice=0.914`** (`+55.5 pp` IoU over classical) |
| `pixelogy-virtual-dapi-2d` | `MIT` | `4.23 / 2.15 MB` | Tier A (`tract-onnx` / ORT / Web) | `virtual_stain_2d` | `DeepLIIF` `bc_validation` (`n=66`, RUO): **`PSNR=21.84 dB`**, **`r=0.868`** (brightfield-to-DAPI virtual staining for display & localization) |
| `pixelogy-gel-bands-2d` | `MIT` | `4.23 / 2.15 MB` | Tier A (`tract-onnx` / ORT / Web) | `gel_bands_2d` | Synthetic gel held-out (`n=40`): **`F1@0.5=0.997`**, band count **`MAE=0.275`** |
| `pixelogy-denoise-2d` | `MIT` | `5.44 / 2.76 MB` | Tier A (`tract-onnx` / ORT / Web) | `image_to_image_2d` | `BBBC039` held-out (`n=39`): **`+13.21 dB` PSNR** (`21.29 -> 34.49 dB`), `SSIM 0.396 -> 0.948` (`+14.66 dB` under heavy noise) |

### Track B: 8 Verified Permissive Upstream Packs (`permissive_verified_upstream`)

| Model ID | SPDX | Size | Runtime Tier | Decoder Task | Verified Held-Out Metrics & Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `meta-sam2-hvit-tiny-onnx` | `Apache-2.0` | `120.09 MB` (`104.32` enc + `15.78` dec) | Tier B (`pixelogy-ort` / WebGPU) | `sam2_interactive_prompt` / `microsam_mask` | Held-out (`n=20` nuclei box prompts: 10 `BBBC039` + 10 `BBBC038` H&E): **`0.910` mean IoU** (`0.931` median; `0.949` fluo, `0.871` H&E; `82.6 ms` decoder 1T CPU) |
| `spotiflow-2d-synth-complex-onnx` | `BSD-3-Clause` | `36.15 MB` | Tier A (`tract-onnx` / ORT / Web) | `spotiflow_2d` | 20 synthetic 2D puncta fields (`782` spots): **`F1=0.973`** (`P=0.947`, `R=1.000`, localization `RMSE=0.57 px`) |
| `spotiflow-2d-hybiss-onnx` | `BSD-3-Clause` | `36.15 MB` | Tier A (`tract-onnx` / ORT / Web) | `spotiflow_2d` | Commercial-safe `hybiss` subpixel 2D spot detector (`BSD-3-Clause`) |
| `spotiflow-3d-synth-onnx` | `BSD-3-Clause` | `108.49 MB` | Tier B (`pixelogy-ort` / WebGPU) | `spotiflow_3d` / `volume_3d_ort` | Sub-voxel 3D puncta detector (`BSD-3-Clause`) |
| `stardist-2d-versatile-fluo-onnx` | `BSD-3-Clause` | `5.45 MB` | Tier A (`tract-onnx` / ORT / Web) | `stardist_2d` | 2D star-convex fluorescence nuclei model (`BSD-3-Clause`) |
| `instanseg-2d-brightfield-nuclei-onnx` | `Apache-2.0` | `14.58 MB` | Tier A (`tract-onnx` / ORT / Web) | `instanseg_2d` | **Adapter caveat:** Strong seed counting (`BBBC038` H&E `r=0.945`, `0` blank-well FP, 0-diff ORT vs `tract-onnx` parity), but narrow exported pixel-bandwidth sigma (`~1–2 px`) produces under-radiused mask cores (`AP@0.5=0.0`); use `pixelogy-nuclei-2d-brightfield` for full-mask H&E/IHC segmentation |
| `instanseg-2d-single-channel-nuclei-onnx` | `Apache-2.0` | `14.58 MB` | Tier A (`tract-onnx` / ORT / Web) | `instanseg_2d` | **Adapter caveat:** Strong seed counting (`BBBC039` `r=0.967`, `BBBC038` fluo `r=0.983`, `0` blank-well FP, 0-diff ORT vs `tract-onnx` parity), but narrow exported pixel-bandwidth sigma (`~1–2 px`) produces under-radiused mask cores (`AP@0.5=0.0`); use `pixelogy-nuclei-2d-fluo` for full-mask fluorescence segmentation |
| `cellseg3d-wnet3d-onnx` | `MIT` | `391.71 MB` | Tier B (`pixelogy-ort` / WebGPU) | `volume_3d_ort` | 3D lightsheet/confocal WNet3D cell segmentation (`MIT`) |

---

## 2. Optional GPU Runtime (`pixelogy-ort`: CoreML / DirectML / CUDA / CPU)

To keep the native desktop installer under `35 MiB` and keep `pixelogy-wasm` 100% pure Rust, Pixelogy never bundles C/C++ ONNX Runtime binaries.

- **Built-in default (`--backend tract`):** Pure-Rust `tract-onnx` CPU execution works out of the box on every Tier A model with zero extra downloads.
- **Opt-in GPU/CPU acceleration (`pixelogy-ort`, `--backend auto` or `--backend ort`):** Stage and SHA-256-verify an official Microsoft ONNX Runtime shared library (`libonnxruntime.dylib` on macOS for **CoreML**, `onnxruntime.dll` on Windows for **DirectML**, `libonnxruntime.so` on Linux for **CUDA / CPU**) in `0700` `~/.pixelogy/runtimes/`. `pixelogy-ort` enforces `#![forbid(unsafe_code)]`, owner-only permissions, `O_NOFOLLOW` symlink refusal, and constant-time SHA-256 verification against its `.sha256` sidecar before dynamic loading. When absent, `--backend auto` falls back cleanly to `tract-onnx`.

```bash
# Inspect active built-in (tract-onnx) and staged (pixelogy-ort) runtimes
pixelogy-hpc models list-runtimes --json

# Stage & SHA-256-verify an official ONNX Runtime release (replace with official release SHA-256)
pixelogy-hpc models install-runtime \
  --version 1.20.1 \
  --sha256 <64-char-official-release-sha256> \
  --json

# Or manually place libonnxruntime.{dylib,so,dll} + .sha256 sidecar in ~/.pixelogy/runtimes/
shasum -a 256 ~/.pixelogy/runtimes/libonnxruntime.dylib > ~/.pixelogy/runtimes/libonnxruntime.dylib.sha256
```

---

## 3. Universal BioImage.IO (`rdf.yaml` / `.zip`) Importer

Import compatible BioImage.IO Model Zoo packages directly from Studio (**Model Zoo → Import BioImage.IO**) or from the CLI:

```bash
# Validate a BioImage.IO rdf.yaml or .zip archive against Pixelogy's SPDX & tensor contract checks
pixelogy-hpc models import-bioimageio ./my_bioimageio_model.zip --json

# Validate and install embedded/local ONNX weights into ~/.pixelogy/models/
pixelogy-hpc models import-bioimageio ./my_bioimageio_model.zip --install --json

# Opt in explicitly to non-commercial research-only BioImage.IO weights (copyleft remains unconditionally blocked)
pixelogy-hpc models import-bioimageio ./academic_model.zip --allow-research-only --install --json
```

---

## 4. Running Installed Neural Models from `pixelogy-hpc`

Once a model is pulled into `~/.pixelogy/models/` (or supplied locally via `--model`), run it seamlessly across high-level commands or direct ONNX tasks:

```bash
# 2D fluorescence nuclei (neural MIT model; --backend auto uses pixelogy-ort when installed, else tract-onnx)
pixelogy-hpc quantify ./dapi_field.tif --mode segment --engine neural --model pixelogy-nuclei-2d-fluo --json

# 2D brightfield H&E / Ki-67 IHC (RUO)
pixelogy-hpc v2 pathology --assay ihc --input ./ki67_tile.png --engine neural --model pixelogy-nuclei-2d-brightfield --params '{"mode":"ki67"}' --json

# 3D anisotropic neural nuclei segmentation & morphometry
pixelogy-hpc v2 objects3d ./confocal_zstack.tif --engine neural-3d --model pixelogy-nuclei-3d --json

# 2D denoising or virtual DAPI staining
pixelogy-hpc v2 restore ./noisy_fluo.tif --mode denoise-2d --out ./denoised.tif --json
pixelogy-hpc v2 restore ./brightfield_ihc.png --mode virtual-stain --out ./virtual_dapi.tif --json

# Neural scratch-wound closure and neural blot/gel band detection
pixelogy-hpc v2 assays --assay scratch --engine neural ./wound_t24.tif --json
pixelogy-hpc v2 blot --engine neural ./western_blot.tif --json

# Direct local BYO-ONNX execution with explicit manifest
pixelogy-hpc --json models run \
  --model ./my_model.onnx \
  --manifest ./my_model.manifest.json \
  --task instanseg_2d \
  --input ./he_biopsy_rgb.tif
```

---

## 5. Bring-Your-Own ONNX (BYO-ONNX) Custom Model Export Guide

Beyond the 16 hosted Hugging Face packs, Pixelogy maintains **6 additional BYO-ONNX architecture templates** (`22` total catalog entries) and supports custom user-exported `.onnx` models via [`scripts/export_byo_onnx.py`](../scripts/export_byo_onnx.py).

### Additional BYO-ONNX Architecture Templates (User-Supplied Weights)

| Canonical Model ID | SPDX | Tier | Decoder Task | `ModelTask`s |
| :--- | :--- | :--- | :--- | :--- |
| `instanseg-2d-multiplex-if-cells-onnx` | `Apache-2.0` | Tier A | `instanseg_2d` | `multiplex_if_cell_segmentation`, `nuclei_segmentation_fluo` |
| `careamics-n2v2-2d-denoise-onnx` | `BSD-3-Clause` | Tier A | `image_to_image_2d` | `image_denoising_restoration` |
| `panseg-2d-confocal-boundary-onnx` | `MIT` | Tier A | `boundary_watershed_2d` | `cell_boundary_watershed_2d` |
| `nnunet-v2-2d-byo-onnx` | `Apache-2.0` | Tier A | `boundary_watershed_2d` | `cell_boundary_watershed_2d` |
| `panseg-3d-confocal-onnx` | `MIT` | Tier B | `volume_3d_ort` | `cell_segmentation_3d` |
| `trackastra-byo-clean-onnx` | `BSD-3-Clause` | Tier B | `trackastra_ort` | `cell_tracking_transformer` |

### Quick Export with `scripts/export_byo_onnx.py`

Install export dependencies in an isolated Python environment:

```bash
python3 -m pip install --upgrade torch onnx
python3 scripts/export_byo_onnx.py --list
```

Export an ONNX file and generate its matching SHA-256-pinned `.manifest.json` in one step (or use `--manifest-only` for an `.onnx` you already exported):

```bash
python3 scripts/export_byo_onnx.py \
  --model careamics-n2v2-2d-denoise-onnx \
  --checkpoint ./path/to/n2v2_checkpoint.ckpt \
  --out ./careamics-n2v2-2d-denoise-onnx.onnx \
  --opset 17

python3 scripts/export_byo_onnx.py \
  --model nnunet-v2-2d-byo-onnx \
  --out ./my_nnunet_2d.onnx \
  --manifest-only
```

### Sidecar Manifest Schema (`my_model.manifest.json`)

Every manifest generated by `scripts/export_byo_onnx.py` includes a placeholder `training_datasets` entry until you explicitly confirm and supply the verified permissive datasets via `--training-datasets`:

```json
{
  "id": "my-custom-nuclei-2d-onnx",
  "name": "Custom 2D Fluorescence Nuclei (BYO-ONNX)",
  "version": "1.0.0",
  "license": "MIT License",
  "spdx_id": "MIT",
  "commercial_safe": true,
  "expected_sha256": "<64-char lowercase hex sha256 from shasum -a 256>",
  "requires_user_weights": false,
  "size_mb": 6.8,
  "tier": "tier_a_tract",
  "runtime": "tract_onnx_cpu",
  "decoder_task": "instanseg_2d",
  "tasks": ["nuclei_segmentation_fluo"],
  "training_datasets": [
    "VERIFY_UPSTREAM_PROVENANCE_BEFORE_USE (replace with verified commercial-safe permissive training datasets)"
  ],
  "citation": "Author et al. (Year).",
  "source_url": "https://example.org/my-model"
}
```

Validate any custom manifest locally before running:

```bash
pixelogy-hpc --json models validate --manifest my_model.manifest.json
```

### Tensor Contracts by Decoder Task

- **`instanseg_2d`:** Input `[1, C, H, W]` `float32` (`C=3` RGB brightfield, `C=1` fluorescence, or `C=2` dual-head), per-channel percentile-normalized (`p_low=0.1, p_high=99.9`). Output `[1, 4, H, W]` (`[seed, offset_y, offset_x, sigma]`) or `[1, 8, H, W]` for dual-head nuclei + whole-cell.
- **`spotiflow_2d`:** Input `[1, 1, H, W]` `float32`. Output `prob [1, 1, H, W]` (`sigmoid(out["heatmaps"][0])`) and `flow [1, 3, H, W]` (unit-sphere stereographic flow `(s0, s1, s2)`), or concatenated `[1, 4, H, W]`. Use commercial-safe checkpoints (`synth_complex` / `hybiss`), not `general`.
- **`stardist_2d`:** Input `[1, 1, H, W]` (or `[1, H, W, 1]`) `float32`. Output `prob [1, 1, H, W]` and `dist [1, 32, H, W]` (NHWC outputs are transposed automatically).
- **`image_to_image_2d` / `virtual_stain_2d` / `scratch_wound_2d`:** Input `[1, C, H, W]` `float32`. Output `[1, 1, H, W]` `float32` (large images are blended seamlessly across overlapping tiles with 2D raised-cosine Hann weights).
- **`boundary_watershed_2d` / `gel_bands_2d`:** Input `[1, C, H, W]` `float32`. Output `[1, 2, H, W]` (`[foreground_prob, boundary_prob]`), `[1, 3, H, W]` (`[bg, fg, boundary]`), or two `[1, 1, H, W]` tensors.
- **`nuclei_3d_boundary_offset` / `volume_3d_ort` / `spotiflow_3d`:** Input `[1, 1, D, H, W]` `float32`. `nuclei_3d_boundary_offset` outputs 5 channels `[fg_prob, boundary_prob, dz, dy, dx]` tiled smoothly across 3D blocks.
- **`sam2_interactive_prompt` / `microsam_mask`:** Paired encoder + prompt decoder ONNX graphs (`sam2.1_hiera_tiny_encoder.onnx` + `sam2.1_hiera_tiny_decoder.onnx`) supporting positive/negative point clicks, bounding boxes, and Z-slice mask propagation.
- **`trackastra_ort` / `trackastra_link`:** Export only user-trained Trackastra weights trained on synthetic or `CC-BY-4.0` tracks (do not export checkpoints trained on restricted Cell Tracking Challenge subsets), then pin the manifest via `--manifest-only`.

```bash
# Equivalent V2 direct ONNX runner
pixelogy-hpc v2 onnx-run \
  --input ./he_biopsy_rgb.tif \
  --model ./my_instanseg_2d.onnx \
  --manifest ./my_instanseg_2d.manifest.json \
  --mode instanseg2d \
  --json
```
