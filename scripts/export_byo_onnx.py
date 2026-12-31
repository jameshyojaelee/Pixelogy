#!/usr/bin/env python3
"""
Pixelogy Bring-Your-Own ONNX (BYO-ONNX) Export & Manifest Pinning Helper (MIT License).

Exports user-installed, permissive open-source microscopy checkpoints into opset-17
ONNX graphs matching Pixelogy's exact tensor contracts, computes a deterministic SHA-256
digest over the exported `.onnx` bytes, and writes a sibling `.manifest.json`.

Important:
- Pixelogy bundles ZERO model weights.
- Pixelogy's manifest firewall performs a license-metadata lint and a constant-time
  SHA-256 byte integrity check. Verifying the true upstream license and training-data
  provenance of any checkpoint you export remains your responsibility.
- Generated manifests emit a placeholder `training_datasets` field unless you explicitly
  supply verified permissive dataset names via `--training-datasets`.

Usage:
    python3 scripts/export_byo_onnx.py --list
    python3 scripts/export_byo_onnx.py --model spotiflow-2d-synth-complex-onnx --out ./spotiflow_2d.onnx --opset 17
    python3 scripts/export_byo_onnx.py --model instanseg-2d-brightfield-nuclei-onnx --checkpoint ./instanseg.pt --out ./instanseg_2d.onnx
    python3 scripts/export_byo_onnx.py --model stardist-2d-versatile-fluo-onnx --out ./existing_stardist.onnx --manifest-only
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROVENANCE_PLACEHOLDER = (
    "VERIFY_UPSTREAM_PROVENANCE_BEFORE_USE "
    "(replace with verified commercial-safe permissive training datasets)"
)


@dataclass(frozen=True)
class ModelTemplate:
    id: str
    name: str
    version: str
    license: str
    spdx_id: str
    tier: str
    runtime: str
    decoder_task: str
    tasks: tuple[str, ...]
    citation: str
    source_url: str
    upstream_package: str
    default_checkpoint: str
    notes: str


TEMPLATES: dict[str, ModelTemplate] = {
    # -------------------------------------------------------------------------
    # Tier A: Built-in pure-Rust `tract-onnx` CPU runtime (Desktop/HPC) + Browser WASM
    # -------------------------------------------------------------------------
    "instanseg-2d-brightfield-nuclei-onnx": ModelTemplate(
        id="instanseg-2d-brightfield-nuclei-onnx",
        name="InstanSeg 2D Brightfield Nuclei (BYO-ONNX)",
        version="1.0.0",
        license="Apache License 2.0",
        spdx_id="Apache-2.0",
        tier="tier_a_tract",
        runtime="tract_onnx_cpu",
        decoder_task="instanseg_2d",
        tasks=("nuclei_segmentation_he",),
        citation="Goldsborough et al., InstanSeg, arXiv:2408.15954 (2024).",
        source_url="https://github.com/instanseg/instanseg",
        upstream_package="instanseg-torch",
        default_checkpoint="brightfield_nuclei",
        notes="1-head [1, 4, H, W] output ordered [seed, offset_y, offset_x, sigma].",
    ),
    "instanseg-2d-single-channel-nuclei-onnx": ModelTemplate(
        id="instanseg-2d-single-channel-nuclei-onnx",
        name="InstanSeg 2D Fluorescence Nuclei (BYO-ONNX)",
        version="1.0.0",
        license="Apache License 2.0",
        spdx_id="Apache-2.0",
        tier="tier_a_tract",
        runtime="tract_onnx_cpu",
        decoder_task="instanseg_2d",
        tasks=("nuclei_segmentation_fluo",),
        citation="Goldsborough et al., InstanSeg, arXiv:2408.15954 (2024).",
        source_url="https://github.com/instanseg/instanseg",
        upstream_package="instanseg-torch",
        default_checkpoint="fluorescence_nuclei",
        notes="1-head [1, 4, H, W] output ordered [seed, offset_y, offset_x, sigma].",
    ),
    "instanseg-2d-multiplex-if-cells-onnx": ModelTemplate(
        id="instanseg-2d-multiplex-if-cells-onnx",
        name="InstanSeg 2D Multiplex IF Cells (BYO-ONNX)",
        version="1.0.0",
        license="Apache License 2.0",
        spdx_id="Apache-2.0",
        tier="tier_a_tract",
        runtime="tract_onnx_cpu",
        decoder_task="instanseg_2d",
        tasks=("multiplex_if_cell_segmentation", "nuclei_segmentation_fluo"),
        citation="Goldsborough et al., InstanSeg multiplex channel-invariant architecture, bioRxiv (2024).",
        source_url="https://github.com/instanseg/instanseg",
        upstream_package="instanseg-torch",
        default_checkpoint="fluorescence_nuclei_and_cells",
        notes="2-head [1, 8, H, W] output: nuclei [0..4] + whole-cell [4..8].",
    ),
    "spotiflow-2d-synth-complex-onnx": ModelTemplate(
        id="spotiflow-2d-synth-complex-onnx",
        name="Spotiflow 2D Synthetic Complex Puncta (BYO-ONNX)",
        version="1.0.0",
        license="BSD 3-Clause License",
        spdx_id="BSD-3-Clause",
        tier="tier_a_tract",
        runtime="tract_onnx_cpu",
        decoder_task="spotiflow_2d",
        tasks=("spot_detection_2d",),
        citation="Dominguez Mantes et al., Spotiflow, Nature Methods (2025).",
        source_url="https://github.com/weigertlab/spotiflow",
        upstream_package="spotiflow",
        default_checkpoint="synth_complex",
        notes="Uses commercial-safe synth_complex checkpoint (do not use 'general').",
    ),
    "spotiflow-2d-hybiss-onnx": ModelTemplate(
        id="spotiflow-2d-hybiss-onnx",
        name="Spotiflow 2D HybISS Fluorescence Spots (BYO-ONNX)",
        version="1.0.0",
        license="BSD 3-Clause License",
        spdx_id="BSD-3-Clause",
        tier="tier_a_tract",
        runtime="tract_onnx_cpu",
        decoder_task="spotiflow_2d",
        tasks=("spot_detection_2d",),
        citation="Dominguez Mantes et al., Spotiflow, Nature Methods (2025).",
        source_url="https://github.com/weigertlab/spotiflow",
        upstream_package="spotiflow",
        default_checkpoint="hybiss",
        notes="Uses commercial-safe hybiss checkpoint (do not use 'general').",
    ),
    "stardist-2d-versatile-fluo-onnx": ModelTemplate(
        id="stardist-2d-versatile-fluo-onnx",
        name="StarDist 2D Versatile Fluorescence (BYO-ONNX)",
        version="1.0.0",
        license="BSD 3-Clause License",
        spdx_id="BSD-3-Clause",
        tier="tier_a_tract",
        runtime="tract_onnx_cpu",
        decoder_task="stardist_2d",
        tasks=("nuclei_segmentation_fluo",),
        citation="Schmidt et al., Cell Detection with Star-convex Polygons, MICCAI 2018.",
        source_url="https://github.com/stardist/stardist",
        upstream_package="stardist + tf2onnx",
        default_checkpoint="2D_versatile_fluo",
        notes="NCHW input [1, C, H, W] -> NCHW outputs prob [1, 1, H/gy, W/gx] and dist [1, n_rays, H/gy, W/gx].",
    ),
    "careamics-n2v2-2d-denoise-onnx": ModelTemplate(
        id="careamics-n2v2-2d-denoise-onnx",
        name="CAREamics N2V2 2D Denoising (BYO-ONNX)",
        version="1.0.0",
        license="BSD 3-Clause License",
        spdx_id="BSD-3-Clause",
        tier="tier_a_tract",
        runtime="tract_onnx_cpu",
        decoder_task="image_to_image_2d",
        tasks=("image_denoising_restoration",),
        citation="Hock et al., N2V2, ECCV Workshops 2022.",
        source_url="https://github.com/CAREamics/careamics",
        upstream_package="careamics",
        default_checkpoint="<path/to/n2v2_checkpoint.ckpt>",
        notes="Input [1, 1, H, W] -> restored [1, 1, H, W] float32.",
    ),
    "panseg-2d-confocal-boundary-onnx": ModelTemplate(
        id="panseg-2d-confocal-boundary-onnx",
        name="PlantSeg 2D Confocal Boundary (BYO-ONNX)",
        version="1.0.0",
        license="MIT License",
        spdx_id="MIT",
        tier="tier_a_tract",
        runtime="tract_onnx_cpu",
        decoder_task="boundary_watershed_2d",
        tasks=("cell_boundary_watershed_2d",),
        citation="Wolny et al., Accurate and versatile 3D segmentation of plant tissues, eLife 2020.",
        source_url="https://github.com/kreshuklab/plant-seg",
        upstream_package="plantseg",
        default_checkpoint="<path/to/plantseg_2d_checkpoint.pt>",
        notes="Input [1, C, H, W] -> [1, 2, H, W] sigmoid (foreground, boundary).",
    ),
    "nnunet-v2-2d-byo-onnx": ModelTemplate(
        id="nnunet-v2-2d-byo-onnx",
        name="nnU-Net v2 2D PlainConvUNet (BYO-ONNX)",
        version="1.0.0",
        license="Apache License 2.0",
        spdx_id="Apache-2.0",
        tier="tier_a_tract",
        runtime="tract_onnx_cpu",
        decoder_task="boundary_watershed_2d",
        tasks=("cell_boundary_watershed_2d",),
        citation="Isensee et al., nnU-Net, Nature Methods 2021.",
        source_url="https://github.com/MIC-DKFZ/nnUNet",
        upstream_package="nnunetv2",
        default_checkpoint="<path/to/nnunet_v2_2d_fold0.pth>",
        notes="User-trained PlainConvUNet 2D outputting foreground/boundary probabilities.",
    ),
    # -------------------------------------------------------------------------
    # Tier B: Browser `onnxruntime-web` (WebGPU/WASM) today; native GPU planned
    # -------------------------------------------------------------------------
    "meta-sam2-hvit-tiny-onnx": ModelTemplate(
        id="meta-sam2-hvit-tiny-onnx",
        name="Meta SAM 2 Hiera-Tiny Interactive (BYO-ONNX)",
        version="1.0.0",
        license="Apache License 2.0",
        spdx_id="Apache-2.0",
        tier="tier_b_gpu_ort",
        runtime="webgpu_ort",
        decoder_task="microsam_mask",
        tasks=("cell_segmentation_interactive", "instance_embedding"),
        citation="Ravi et al., SAM 2: Segment Anything in Images and Videos, ICLR 2025.",
        source_url="https://github.com/facebookresearch/sam2",
        upstream_package="sam2",
        default_checkpoint="sam2.1_hiera_tiny.pt",
        notes="Tier B browser onnxruntime-web target; native Desktop/HPC GPU execution planned.",
    ),
    "cellseg3d-wnet3d-onnx": ModelTemplate(
        id="cellseg3d-wnet3d-onnx",
        name="CellSeg3D WNet3D Lightsheet/Confocal (BYO-ONNX)",
        version="1.0.0",
        license="MIT License",
        spdx_id="MIT",
        tier="tier_b_gpu_ort",
        runtime="ort_dynamic_gpu",
        decoder_task="volume_3d_ort",
        tasks=("cell_segmentation_3d",),
        citation="Achard et al., CellSeg3D, eLife 2025.",
        source_url="https://github.com/AdaptiveMotorControlLab/CellSeg3D",
        upstream_package="napari-cellseg3d",
        default_checkpoint="<path/to/wnet3d.pth>",
        notes="Tier B browser onnxruntime-web target; native Desktop/HPC GPU execution planned.",
    ),
    "spotiflow-3d-synth-onnx": ModelTemplate(
        id="spotiflow-3d-synth-onnx",
        name="Spotiflow 3D Volumetric Puncta (BYO-ONNX)",
        version="1.0.0",
        license="BSD 3-Clause License",
        spdx_id="BSD-3-Clause",
        tier="tier_b_gpu_ort",
        runtime="ort_dynamic_gpu",
        decoder_task="volume_3d_ort",
        tasks=("spot_detection_3d",),
        citation="Dominguez Mantes et al., Spotiflow, Nature Methods (2025).",
        source_url="https://github.com/weigertlab/spotiflow",
        upstream_package="spotiflow",
        default_checkpoint="synth_3d",
        notes="Tier B browser onnxruntime-web target; native Desktop/HPC GPU execution planned.",
    ),
    "panseg-3d-confocal-onnx": ModelTemplate(
        id="panseg-3d-confocal-onnx",
        name="PlantSeg 3D Confocal/Lightsheet (BYO-ONNX)",
        version="1.0.0",
        license="MIT License",
        spdx_id="MIT",
        tier="tier_b_gpu_ort",
        runtime="ort_dynamic_gpu",
        decoder_task="volume_3d_ort",
        tasks=("cell_segmentation_3d",),
        citation="Wolny et al., Accurate and versatile 3D segmentation of plant tissues, eLife 2020.",
        source_url="https://github.com/kreshuklab/plant-seg",
        upstream_package="plantseg",
        default_checkpoint="<path/to/plantseg_3d_checkpoint.pt>",
        notes="Tier B browser onnxruntime-web target; native Desktop/HPC GPU execution planned.",
    ),
    "trackastra-byo-clean-onnx": ModelTemplate(
        id="trackastra-byo-clean-onnx",
        name="Trackastra Cell Tracking Transformer (BYO-ONNX)",
        version="1.0.0",
        license="BSD 3-Clause License",
        spdx_id="BSD-3-Clause",
        tier="tier_b_gpu_ort",
        runtime="ort_dynamic_gpu",
        decoder_task="trackastra_ort",
        tasks=("cell_tracking_transformer",),
        citation="Gallusser and Weigert, Trackastra, ECCV 2024.",
        source_url="https://github.com/weigertlab/trackastra",
        upstream_package="trackastra",
        default_checkpoint="<path/to/clean_trackastra_checkpoint>",
        notes="User-trained clean synthetic/CC-BY-4.0 checkpoint only. Tier B browser onnxruntime-web target; native Desktop/HPC GPU execution planned.",
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(
    template: ModelTemplate,
    onnx_path: Path,
    training_datasets: list[str] | None,
) -> dict[str, Any]:
    digest = sha256_file(onnx_path)
    size_mb = round(max(onnx_path.stat().st_size / (1024 * 1024), 0.001), 3)
    datasets = training_datasets if training_datasets else [PROVENANCE_PLACEHOLDER]
    return {
        "id": template.id,
        "name": template.name,
        "version": template.version,
        "license": template.license,
        "spdx_id": template.spdx_id,
        "commercial_safe": True,
        "expected_sha256": digest,
        "requires_user_weights": False,
        "size_mb": size_mb,
        "tier": template.tier,
        "runtime": template.runtime,
        "decoder_task": template.decoder_task,
        "tasks": list(template.tasks),
        "training_datasets": datasets,
        "citation": template.citation,
        "source_url": template.source_url,
        "notes": (
            f"{template.notes} Generated by scripts/export_byo_onnx.py. "
            "Verify upstream training provenance before commercial or production use."
        ),
    }


def write_manifest(manifest_path: Path, manifest: dict[str, Any]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _require_torch() -> Any:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch (`torch`) and `onnx` are required to export ONNX weights. "
            "Install them via `python3 -m pip install torch onnx` or pass `--manifest-only` "
            "for an existing .onnx file."
        ) from exc
    return torch


def _torch_onnx_export(torch: Any, *args: Any, **kwargs: Any) -> None:
    """Invoke torch.onnx.export with dynamo=False on PyTorch >= 2.9 for single-file tract-onnx compatibility."""
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs.setdefault("dynamo", False)
    torch.onnx.export(*args, **kwargs)


def _export_spotiflow(
    template: ModelTemplate,
    out_path: Path,
    opset: int,
    checkpoint: str | None,
) -> None:
    torch = _require_torch()
    try:
        from spotiflow.model import Spotiflow  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            f"Missing upstream package `spotiflow` for {template.id}. "
            "Install via `python3 -m pip install spotiflow`."
        ) from exc

    ckpt_name = checkpoint or template.default_checkpoint
    if ckpt_name.strip().lower() == "general":
        raise RuntimeError(
            "Refusing to export Spotiflow 'general' checkpoint; use commercial-safe "
            "'synth_complex', 'hybiss', or 'synth_3d' checkpoints instead."
        )
    model = Spotiflow.from_pretrained(ckpt_name).eval().cpu()

    class SpotiflowWrapper(torch.nn.Module):
        def __init__(self, net: Any) -> None:
            super().__init__()
            self.net = net

        def forward(self, x: Any) -> tuple[Any, Any]:
            out = self.net(x)
            prob = torch.sigmoid(out["heatmaps"][0])
            flow = out["flow"]
            return prob, flow

    is_3d = template.id == "spotiflow-3d-synth-onnx"
    dummy = (
        torch.zeros(1, 1, 32, 64, 64, dtype=torch.float32)
        if is_3d
        else torch.zeros(1, 1, 256, 256, dtype=torch.float32)
    )
    dynamic_axes = (
        {
            "input": {2: "depth", 3: "height", 4: "width"},
            "prob": {2: "depth", 3: "height", 4: "width"},
            "flow": {2: "depth", 3: "height", 4: "width"},
        }
        if is_3d
        else {
            "input": {2: "height", 3: "width"},
            "prob": {2: "height", 3: "width"},
            "flow": {2: "height", 3: "width"},
        }
    )
    _torch_onnx_export(
        torch,
        SpotiflowWrapper(model).eval(),
        dummy,
        str(out_path),
        opset_version=opset,
        input_names=["input"],
        output_names=["prob", "flow"],
        dynamic_axes=dynamic_axes,
    )


def _export_careamics(
    template: ModelTemplate,
    out_path: Path,
    opset: int,
    checkpoint: str | None,
) -> None:
    torch = _require_torch()
    if not checkpoint:
        raise RuntimeError(
            f"{template.id} requires `--checkpoint <path/to/n2v2_checkpoint.ckpt>`."
        )
    try:
        from careamics import CAREamist  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Missing upstream package `careamics`. Install via `python3 -m pip install careamics`."
        ) from exc

    careamist = CAREamist(checkpoint)
    unet = careamist.model.model.eval().cpu()
    dummy = torch.zeros(1, 1, 256, 256, dtype=torch.float32)
    _torch_onnx_export(
        torch,
        unet,
        dummy,
        str(out_path),
        opset_version=opset,
        input_names=["input"],
        output_names=["restored"],
        dynamic_axes={
            "input": {2: "height", 3: "width"},
            "restored": {2: "height", 3: "width"},
        },
    )


def _load_torch_module_safe(
    torch: Any,
    checkpoint: str,
    model_label: str,
) -> Any:
    """
    Load a PyTorch checkpoint safely across PyTorch 2.x and >= 2.16 without crashing on
    deprecated/removed `torch.jit.load` or standard `nn.Module` checkpoints.
    """
    ckpt_path = Path(checkpoint)
    if not ckpt_path.is_file():
        raise RuntimeError(f"{model_label}: checkpoint file not found at '{checkpoint}'.")

    errors: list[str] = []

    # 1. Try torch.export.load for modern PyTorch >= 2.1 / >= 2.16 `.pt2` exported programs.
    export_mod = getattr(torch, "export", None)
    if export_mod is not None and hasattr(export_mod, "load") and ckpt_path.suffix == ".pt2":
        try:
            ep = export_mod.load(str(ckpt_path))
            mod = ep.module() if hasattr(ep, "module") else ep
            if hasattr(mod, "eval"):
                mod = mod.eval()
            return mod
        except Exception as exc:  # noqa: BLE001
            errors.append(f"torch.export.load: {exc}")

    # 2. Try TorchScript only when available in this PyTorch build (guarded against PyTorch >= 2.16).
    jit_mod = getattr(torch, "jit", None)
    if jit_mod is not None and hasattr(jit_mod, "load"):
        try:
            return jit_mod.load(str(ckpt_path), map_location="cpu").eval()
        except Exception as exc:  # noqa: BLE001
            errors.append(f"torch.jit.load: {exc}")

    # 3. Fall back to standard torch.load (full nn.Module or checkpoint dict wrapping a module).
    try:
        load_kwargs: dict[str, Any] = {"map_location": "cpu"}
        if "weights_only" in inspect.signature(torch.load).parameters:
            load_kwargs["weights_only"] = False
        obj = torch.load(str(ckpt_path), **load_kwargs)
        if isinstance(obj, torch.nn.Module):
            return obj.eval()
        if isinstance(obj, dict):
            for key in ("model", "instanseg", "network", "net", "module"):
                cand = obj.get(key)
                if isinstance(cand, torch.nn.Module):
                    return cand.eval()
        errors.append(
            f"torch.load returned {type(obj).__name__} (state_dict-only checkpoints require instantiating the upstream architecture first)"
        )
    except Exception as exc:  # noqa: BLE001
        errors.append(f"torch.load: {exc}")

    raise RuntimeError(
        f"Failed to load PyTorch checkpoint '{checkpoint}' for {model_label}: "
        + "; ".join(errors)
    )


def _load_instanseg_core(
    torch: Any,
    template: ModelTemplate,
    checkpoint: str | None,
) -> tuple[Any, float]:
    """Load an InstanSeg core nn.Module from a local file or upstream preset without requiring torch.jit.load."""
    default_sigma = 1.5
    if checkpoint and Path(checkpoint).is_file():
        core = _load_torch_module_safe(torch, checkpoint, template.id)
        return core, default_sigma

    preset = checkpoint or template.default_checkpoint
    try:
        from instanseg import InstanSeg  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            f"{template.id} requires either a local checkpoint via `--checkpoint <path/to/instanseg.pt>` "
            "or the upstream Apache-2.0 `instanseg-torch` package (`python3 -m pip install instanseg-torch`)."
        ) from exc

    wrapper = InstanSeg(preset, device="cpu")
    for attr in ("instanseg", "model", "net"):
        cand = getattr(wrapper, attr, None)
        if cand is not None:
            inner = getattr(cand, "instanseg", cand)
            if callable(inner):
                if hasattr(inner, "eval"):
                    inner = inner.eval()
                return inner, default_sigma
    raise RuntimeError(
        f"Unable to locate underlying PyTorch module on InstanSeg('{preset}') instance."
    )


def _export_instanseg(
    template: ModelTemplate,
    out_path: Path,
    opset: int,
    checkpoint: str | None,
    in_channels_override: int | None = None,
) -> None:
    torch = _require_torch()
    loaded, default_sigma = _load_instanseg_core(torch, template, checkpoint)
    dual_head = template.id == "instanseg-2d-multiplex-if-cells-onnx"
    if in_channels_override is not None:
        if in_channels_override < 1 or in_channels_override > 64:
            raise RuntimeError(f"--in-channels must be in 1..=64, got {in_channels_override}")
        in_channels = in_channels_override
    elif template.id == "instanseg-2d-brightfield-nuclei-onnx":
        in_channels = 3
    elif template.id == "instanseg-2d-multiplex-if-cells-onnx":
        in_channels = 3
    else:
        in_channels = 1

    class InstanSegWrapper(torch.nn.Module):
        def __init__(self, core: Any, is_dual: bool, fallback_sigma: float) -> None:
            super().__init__()
            self.core = core
            self.is_dual = is_dual
            self.fallback_sigma = float(fallback_sigma)

        def forward(self, x: Any) -> Any:
            raw = self.core(x)
            if isinstance(raw, (tuple, list)):
                raw = raw[0]
            ch = int(raw.shape[1])
            if not self.is_dual:
                if ch >= 4:
                    return torch.cat(
                        [
                            torch.sigmoid(raw[:, 3:4]),
                            raw[:, 0:1],
                            raw[:, 1:2],
                            torch.nn.functional.softplus(raw[:, 2:3]) + 0.5,
                        ],
                        dim=1,
                    )
                if ch == 3:
                    sig = torch.full_like(raw[:, 0:1], self.fallback_sigma)
                    return torch.cat(
                        [torch.sigmoid(raw[:, 2:3]), raw[:, 0:1], raw[:, 1:2], sig],
                        dim=1,
                    )
                raise RuntimeError(f"Unsupported 1-head InstanSeg raw output channels: {ch}")

            if ch >= 8:
                nuc = torch.cat(
                    [
                        torch.sigmoid(raw[:, 3:4]),
                        raw[:, 0:1],
                        raw[:, 1:2],
                        torch.nn.functional.softplus(raw[:, 2:3]) + 0.5,
                    ],
                    dim=1,
                )
                cell = torch.cat(
                    [
                        torch.sigmoid(raw[:, 7:8]),
                        raw[:, 4:5],
                        raw[:, 5:6],
                        torch.nn.functional.softplus(raw[:, 6:7]) + 0.5,
                    ],
                    dim=1,
                )
                return torch.cat([nuc, cell], dim=1)
            if ch == 6:
                # Official 6-channel InstanSeg cells_and_nuclei head: [ny, nx, cy, cx, n_seed, c_seed]
                sig = torch.full_like(raw[:, 0:1], self.fallback_sigma)
                nuc = torch.cat(
                    [torch.sigmoid(raw[:, 4:5]), raw[:, 0:1], raw[:, 1:2], sig],
                    dim=1,
                )
                cell = torch.cat(
                    [torch.sigmoid(raw[:, 5:6]), raw[:, 2:3], raw[:, 3:4], sig],
                    dim=1,
                )
                return torch.cat([nuc, cell], dim=1)
            raise RuntimeError(
                f"Unsupported dual-head InstanSeg raw output channels: {ch} (expected 6 or 8)"
            )

    dummy = torch.zeros(1, in_channels, 256, 256, dtype=torch.float32)
    input_dyn: dict[int, str] = {2: "height", 3: "width"}
    if dual_head and in_channels_override is None:
        # Multiplex IF InstanSeg uses a channel-invariant stem; export with dynamic C when possible.
        input_dyn = {1: "channels", 2: "height", 3: "width"}
    dynamic_axes = {
        "input": input_dyn,
        "output": {2: "height", 3: "width"},
    }
    wrapped = InstanSegWrapper(loaded, dual_head, default_sigma).eval()
    try:
        _torch_onnx_export(
            torch,
            wrapped,
            dummy,
            str(out_path),
            opset_version=opset,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes=dynamic_axes,
        )
    except Exception:
        if 1 in input_dyn:
            # Fallback to fixed input channel count if the user's checkpoint has a fixed Conv2d stem.
            _torch_onnx_export(
                torch,
                wrapped,
                dummy,
                str(out_path),
                opset_version=opset,
                input_names=["input"],
                output_names=["output"],
                dynamic_axes={
                    "input": {2: "height", 3: "width"},
                    "output": {2: "height", 3: "width"},
                },
            )
        else:
            raise


def _export_stardist(
    template: ModelTemplate,
    out_path: Path,
    opset: int,
    checkpoint: str | None,
) -> None:
    try:
        import tensorflow as tf  # type: ignore[import-not-found]
        import tf2onnx  # type: ignore[import-not-found]
        from stardist.models import StarDist2D  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            f"Missing upstream packages (`stardist`, `tensorflow`, `tf2onnx`) for {template.id}. "
            "Install them in an isolated Python environment or convert your StarDist model and "
            "re-run with `--manifest-only`."
        ) from exc

    ckpt_name = checkpoint or template.default_checkpoint
    model = StarDist2D.from_pretrained(ckpt_name)
    cfg = getattr(model, "config", None)
    n_channel_in = int(getattr(cfg, "n_channel_in", 1))
    keras_model = model.keras_model

    # Wrap Keras NHWC StarDist model with explicit NCHW input [1, C, H, W] and NCHW outputs
    # prob [1, 1, H/gy, W/gx] and dist [1, n_rays, H/gy, W/gx] matching Pixelogy's contract.
    @tf.function(
        input_signature=[
            tf.TensorSpec((1, n_channel_in, None, None), tf.float32, name="input")
        ]
    )
    def stardist_nchw(x_nchw: Any) -> dict[str, Any]:
        x_nhwc = tf.transpose(x_nchw, [0, 2, 3, 1])
        raw = keras_model(x_nhwc, training=False)
        if not isinstance(raw, (list, tuple)) or len(raw) < 2:
            raise RuntimeError("StarDist Keras model must emit (prob, dist) outputs")
        out0, out1 = raw[0], raw[1]
        c0 = out0.shape[-1]
        c1 = out1.shape[-1]
        if c0 is not None and c1 is not None and int(c0) > 1 and int(c1) == 1:
            prob_nhwc, dist_nhwc = out1, out0
        else:
            prob_nhwc, dist_nhwc = out0, out1
        prob_nchw = tf.transpose(prob_nhwc, [0, 3, 1, 2], name="prob")
        dist_nchw = tf.transpose(dist_nhwc, [0, 3, 1, 2], name="dist")
        return {"prob": prob_nchw, "dist": dist_nchw}

    tf2onnx.convert.from_function(
        stardist_nchw,
        input_signature=[
            tf.TensorSpec((1, n_channel_in, None, None), tf.float32, name="input")
        ],
        opset=opset,
        output_path=str(out_path),
    )


def _export_sam2(
    template: ModelTemplate,
    out_path: Path,
    opset: int,
    checkpoint: str | None,
    fp16: bool,
) -> None:
    torch = _require_torch()
    if not checkpoint:
        raise RuntimeError(
            f"{template.id} requires `--checkpoint <path/to/sam2.1_hiera_tiny.pt>`."
        )
    try:
        from sam2.build_sam import build_sam2  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Missing upstream package `sam2`. Install from https://github.com/facebookresearch/sam2."
        ) from exc

    sam2 = build_sam2("configs/sam2.1/sam2.1_hiera_t.yaml", checkpoint, device="cpu").eval()

    class Sam2Encoder(torch.nn.Module):
        def __init__(self, core: Any) -> None:
            super().__init__()
            self.core = core

        def forward(self, image: Any) -> Any:
            return self.core.forward_image(image)["vision_features"]

    enc = Sam2Encoder(sam2).eval()
    dtype = torch.float16 if fp16 else torch.float32
    if fp16:
        enc = enc.half()
    dummy = torch.zeros(1, 3, 1024, 1024, dtype=dtype)
    _torch_onnx_export(
        torch,
        enc,
        dummy,
        str(out_path),
        opset_version=opset,
        input_names=["image"],
        output_names=["image_embeddings"],
    )


def _export_torch_checkpoint_generic(
    template: ModelTemplate,
    out_path: Path,
    opset: int,
    checkpoint: str | None,
    in_channels_override: int | None = None,
) -> None:
    torch = _require_torch()
    if not checkpoint:
        raise RuntimeError(
            f"{template.id} requires `--checkpoint <path/to/torchscript_or_module.pt>` "
            f"(from `{template.upstream_package}`), or pass `--manifest-only` on an existing .onnx file. "
            "See docs/BYO_ONNX_EXPORT_GUIDE.md for upstream model export recipes."
        )
    if template.decoder_task == "trackastra_ort":
        raise RuntimeError(
            f"{template.id} uses Trackastra's structured graph/feature inputs. "
            "Export with your upstream Trackastra training script (docs/BYO_ONNX_EXPORT_GUIDE.md) "
            "and pin the SHA-256 manifest via `--manifest-only`."
        )
    model = _load_torch_module_safe(torch, checkpoint, template.id)
    is_3d = template.decoder_task == "volume_3d_ort"
    in_channels = in_channels_override if in_channels_override is not None else 1
    dummy = (
        torch.zeros(1, in_channels, 64, 64, 64, dtype=torch.float32)
        if is_3d
        else torch.zeros(1, in_channels, 256, 256, dtype=torch.float32)
    )
    dynamic_axes = (
        {"input": {2: "depth", 3: "height", 4: "width"}, "output": {2: "depth", 3: "height", 4: "width"}}
        if is_3d
        else {"input": {2: "height", 3: "width"}, "output": {2: "height", 3: "width"}}
    )
    _torch_onnx_export(
        torch,
        model,
        dummy,
        str(out_path),
        opset_version=opset,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=dynamic_axes,
    )


def export_model(
    template: ModelTemplate,
    out_path: Path,
    opset: int,
    checkpoint: str | None,
    fp16: bool,
    in_channels: int | None = None,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if template.id.startswith("spotiflow-"):
        _export_spotiflow(template, out_path, opset, checkpoint)
    elif template.id == "careamics-n2v2-2d-denoise-onnx":
        _export_careamics(template, out_path, opset, checkpoint)
    elif template.id.startswith("instanseg-"):
        _export_instanseg(template, out_path, opset, checkpoint, in_channels)
    elif template.id == "stardist-2d-versatile-fluo-onnx":
        _export_stardist(template, out_path, opset, checkpoint)
    elif template.id == "meta-sam2-hvit-tiny-onnx":
        _export_sam2(template, out_path, opset, checkpoint, fp16)
    else:
        _export_torch_checkpoint_generic(template, out_path, opset, checkpoint, in_channels)


def print_catalog_table() -> None:
    header = f"{'CANONICAL MODEL ID':42} {'TIER':15} {'DECODER TASK':22} {'SPDX':12} {'TASKS'}"
    print(header)
    print("-" * len(header))
    for tpl in TEMPLATES.values():
        tasks_str = ", ".join(tpl.tasks)
        print(f"{tpl.id:42} {tpl.tier:15} {tpl.decoder_task:22} {tpl.spdx_id:12} {tasks_str}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a commercial-safe BYO-ONNX model and pinned SHA-256 manifest for Pixelogy.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all 14 canonical Pixelogy BYO-ONNX catalog template IDs and exit.",
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=sorted(TEMPLATES.keys()),
        help="Exact canonical Pixelogy catalog model ID to export.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Destination .onnx path (defaults to ./<model>.onnx).",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset version (default: 17).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional local checkpoint path or upstream pretrained preset name.",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Export weights in FP16 where supported (for example, Meta SAM 2 Hiera-Tiny).",
    )
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="Skip ONNX export and generate a pinned SHA-256 .manifest.json for an existing --out .onnx file.",
    )
    parser.add_argument(
        "--in-channels",
        type=int,
        default=None,
        help="Optional explicit input channel count override (e.g. 3 for brightfield RGB or N for multiplex IF).",
    )
    parser.add_argument(
        "--training-datasets",
        nargs="+",
        default=None,
        help="Verified permissive training dataset names to record in the manifest (otherwise writes a provenance placeholder).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.list:
        print_catalog_table()
        return 0

    if not args.model:
        print("Error: specify --model <canonical-id> or --list.", file=sys.stderr)
        return 2

    template = TEMPLATES[args.model]
    out_path: Path = args.out if args.out is not None else Path(f"./{template.id}.onnx")
    manifest_path = out_path.with_suffix(".manifest.json")

    if args.manifest_only:
        if not out_path.is_file():
            print(f"Error: --manifest-only requires an existing ONNX file at {out_path}", file=sys.stderr)
            return 1
    else:
        try:
            export_model(template, out_path, args.opset, args.checkpoint, args.fp16, args.in_channels)
        except RuntimeError as exc:
            print(f"Export stopped: {exc}", file=sys.stderr)
            return 1

    manifest = build_manifest(template, out_path, args.training_datasets)
    write_manifest(manifest_path, manifest)

    print(f"Wrote ONNX manifest: {manifest_path}")
    print(f"  Model ID:        {manifest['id']}")
    print(f"  Decoder Task:    {manifest['decoder_task']}")
    print(f"  SPDX License:    {manifest['spdx_id']}")
    print(f"  SHA-256:         {manifest['expected_sha256']}")
    if not args.training_datasets:
        print(
            "  Reminder:        Update `training_datasets` in the manifest after verifying "
            "the upstream checkpoint's license and training data provenance."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
