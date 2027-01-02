#!/usr/bin/env python3
"""
BSD-3-Clause Upstream Cellpose (cyto3 / nuclei / cpsam) -> Pixelogy ONNX Converter.

Exports user-installed upstream BSD-3-Clause Cellpose checkpoints (`cyto3`, `nuclei`,
`cpsam`) to Pixelogy's verified opset-17 ONNX format with:
  - Canonical `gradient_flow_2d` output tensor ordering:
      [B, 3, H, W] = [cellprob_logit, flow_y, flow_x]
    (or raw Cellpose [flow_y, flow_x, cellprob_logit] via `--raw-channel-order`).
  - Strict ONNX graph validation (`onnx.checker.check_model`).
  - Mandatory PyTorch vs. ONNX Runtime numerical parity verification.
  - Optional FP16-weight and dynamic INT8 ONNX exports with parity verification.
  - Pinned SHA-256 `manifest.json` and `<model_id>.manifest.json` (`license: "BSD-3-Clause"`,
    `decoder: "gradient_flow_2d"`).

Note:
  Pixelogy bundles ZERO upstream Cellpose weights. Run this converter in an environment
  where you have installed upstream BSD-3-Clause `cellpose` (`pip install cellpose`),
  or run `--self-test` to validate the export, parity, quantization, and manifest
  packaging pipeline with a lightweight mock Cellpose-signature network.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnx import TensorProto, helper, numpy_helper


@dataclass(frozen=True)
class CellposeModelSpec:
    preset: str
    model_id: str
    display_name: str
    in_channels: int
    default_input_size: int
    dynamic_spatial: bool
    citation: str
    notes: str


CELLPOSE_SPECS: dict[str, CellposeModelSpec] = {
    "cyto3": CellposeModelSpec(
        preset="cyto3",
        model_id="cellpose-cyto3-onnx",
        display_name="Cellpose 3 Cyto3 Generalist (ONNX)",
        in_channels=2,
        default_input_size=256,
        dynamic_spatial=True,
        citation=(
            "Stringer, C., Wang, T., Michaelos, M., & Pachitariu, M. (2021) Cellpose, "
            "Nature Methods; Stringer & Pachitariu (2025) Cellpose3, Nature Methods."
        ),
        notes=(
            "Upstream BSD-3-Clause Cellpose 3 cyto3 model exported to opset-17 ONNX for "
            "Pixelogy's gradient_flow_2d decoder. Input [1, 2, H, W] = [cyto_or_gray, nuc_or_zero]; "
            "output [1, 3, H, W] = [cellprob_logit, flow_y, flow_x]."
        ),
    ),
    "nuclei": CellposeModelSpec(
        preset="nuclei",
        model_id="cellpose-nuclei-onnx",
        display_name="Cellpose Nuclei Specialist (ONNX)",
        in_channels=2,
        default_input_size=256,
        dynamic_spatial=True,
        citation=(
            "Stringer, C., Wang, T., Michaelos, M., & Pachitariu, M. (2021) Cellpose, "
            "Nature Methods."
        ),
        notes=(
            "Upstream BSD-3-Clause Cellpose nuclei model exported to opset-17 ONNX for "
            "Pixelogy's gradient_flow_2d decoder. Input [1, 2, H, W] = [nuclei, zero]; "
            "output [1, 3, H, W] = [cellprob_logit, flow_y, flow_x]."
        ),
    ),
    "cpsam": CellposeModelSpec(
        preset="cpsam",
        model_id="cellpose-cpsam-onnx",
        display_name="Cellpose-SAM (cpsam) Generalist (ONNX)",
        in_channels=3,
        default_input_size=256,
        dynamic_spatial=False,
        citation=(
            "Pachitariu, M., Rariden, M., & Stringer, C. (2025) Cellpose-SAM: superhuman "
            "generalization for cellular segmentation, bioRxiv."
        ),
        notes=(
            "Upstream BSD-3-Clause Cellpose-SAM (cpsam) ViT backbone exported to opset-17 ONNX "
            "for Pixelogy's gradient_flow_2d tiled decoder. Input [1, 3, 256, 256] RGB/replicated "
            "channels; output [1, 3, 256, 256] = [cellprob_logit, flow_y, flow_x]."
        ),
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _torch_onnx_export(
    model: nn.Module,
    dummy: torch.Tensor,
    out_path: Path,
    opset: int,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]] | None,
) -> None:
    kwargs: dict[str, Any] = {
        "opset_version": opset,
        "do_constant_folding": True,
        "input_names": input_names,
        "output_names": output_names,
    }
    if dynamic_axes is not None:
        kwargs["dynamic_axes"] = dynamic_axes
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    torch.onnx.export(model, dummy, str(out_path), **kwargs)


def _convert_fp32_to_fp16_weights(fp32_path: Path, fp16_path: Path) -> Path:
    """Pack multi-dimensional float32 weight tensors to float16 with FP32 Cast nodes."""
    model = onnx.load(str(fp32_path))
    graph = model.graph
    new_inits = []
    cast_nodes = []

    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.ndim >= 2 and arr.size >= 64:
                arr16 = np.clip(arr, -65504.0, 65504.0).astype(np.float16)
                fp16_name = f"{init.name}__fp16"
                new_inits.append(numpy_helper.from_array(arr16, name=fp16_name))
                cast_nodes.append(
                    helper.make_node(
                        "Cast",
                        inputs=[fp16_name],
                        outputs=[init.name],
                        to=TensorProto.FLOAT,
                        name=f"Cast_{fp16_name}",
                    )
                )
                continue
        new_inits.append(init)

    del graph.initializer[:]
    graph.initializer.extend(new_inits)
    existing_nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(cast_nodes + existing_nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(fp16_path))
    return fp16_path


def _convert_fp32_to_dynamic_int8(fp32_path: Path, int8_path: Path) -> Path:
    """Apply dynamic INT8 weight quantization via onnxruntime.quantization."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["Conv", "MatMul", "Gemm"],
    )
    proto = onnx.load(str(int8_path))
    onnx.checker.check_model(proto)
    return int8_path


class CellposeGradientFlowWrapper(nn.Module):
    """
    Wraps an upstream Cellpose 3 (`CPnet`) or Cellpose-SAM (`Transformer`) module to emit
    a single ONNX-friendly tensor of shape `[B, 3, H, W]`:
      - `canonical_order=True` (default): `[cellprob_logit, flow_y, flow_x]`
      - `canonical_order=False`: `[flow_y, flow_x, cellprob_logit]` (raw Cellpose order)
    """

    def __init__(self, core_net: nn.Module, canonical_order: bool = True) -> None:
        super().__init__()
        self.core_net = core_net
        self.canonical_order = canonical_order

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.core_net(x)
        if isinstance(out, (tuple, list)):
            y = out[0]
        else:
            y = out
        if not torch.jit.is_tracing() and (y.ndim != 4 or y.shape[1] < 3):
            raise RuntimeError(
                f"Expected Cellpose network output [B, >=3, H, W], got shape {tuple(y.shape)}"
            )
        # Upstream Cellpose channels are [dY, dX, cellprob]
        dy = y[:, 0:1]
        dx = y[:, 1:2]
        cellprob = y[:, 2:3]
        if self.canonical_order:
            return torch.cat([cellprob, dy, dx], dim=1)
        return torch.cat([dy, dx, cellprob], dim=1)


class _MockCellposeNet(nn.Module):
    """
    Lightweight pure-PyTorch mock matching upstream Cellpose's `(y, style)` return contract
    for `--self-test` verification of export, parity, quantization, and manifest generation.
    """

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(in_channels, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.dec = nn.Sequential(
            nn.Conv2d(32 + 24, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 3, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s0 = self.enc[:3](x)
        s1 = self.enc[3:](s0)
        style = s1.mean(dim=(2, 3))
        up = nn.functional.interpolate(s1, scale_factor=2.0, mode="bilinear", align_corners=False)
        y = self.dec(torch.cat([up, s0], dim=1))
        return y, style


def _load_upstream_cellpose_net(
    spec: CellposeModelSpec,
    weights_path: Path | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load upstream BSD-3-Clause Cellpose PyTorch backbone on CPU."""
    try:
        import cellpose  # type: ignore[import-not-found]
        from cellpose import models as cp_models  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Upstream `cellpose` package is not installed in this Python environment.\n"
            "Install BSD-3-Clause Cellpose in a dedicated conversion environment:\n"
            "  pip install 'cellpose>=3.1' onnx onnxruntime\n"
            "Or run `python3 scripts/training/export_cellpose_onnx.py --self-test` "
            "to validate the ONNX export & parity pipeline without upstream weights."
        ) from exc

    cp_version = str(getattr(cellpose, "__version__", "unknown"))
    init_sig = inspect.signature(cp_models.CellposeModel.__init__).parameters

    if weights_path is not None:
        if not weights_path.is_file():
            raise FileNotFoundError(f"Requested Cellpose weights file not found: {weights_path}")
        if "pretrained_model" in init_sig:
            model = cp_models.CellposeModel(gpu=False, pretrained_model=str(weights_path))
        else:
            model = cp_models.CellposeModel(gpu=False, model_type=str(weights_path))
    else:
        if spec.preset == "cpsam":
            if "pretrained_model" in init_sig:
                model = cp_models.CellposeModel(gpu=False, pretrained_model="cpsam")
            else:
                model = cp_models.CellposeModel(gpu=False, model_type="cpsam")
        else:
            if "model_type" in init_sig:
                model = cp_models.CellposeModel(gpu=False, model_type=spec.preset)
            else:
                model = cp_models.CellposeModel(gpu=False, pretrained_model=spec.preset)

    net = getattr(model, "net", None)
    if net is None or not isinstance(net, nn.Module):
        raise RuntimeError(
            f"Loaded CellposeModel({spec.preset!r}) does not expose a PyTorch `.net` module."
        )
    net = net.eval().cpu().float()
    # Disable any bfloat16/mkldnn flags that interfere with CPU opset-17 tracing.
    if hasattr(net, "mkldnn"):
        net.mkldnn = False
    if hasattr(net, "dtype"):
        net.dtype = torch.float32

    meta = {
        "cellpose_version": cp_version,
        "upstream_class": type(net).__name__,
        "weights_source": str(weights_path) if weights_path else f"upstream:{spec.preset}",
    }
    return net, meta


def verify_onnx_vs_pytorch(
    wrapped: nn.Module,
    onnx_path: Path,
    test_input: torch.Tensor,
    tol: float,
    rel_span_tol: float = 0.0,
    strict: bool = True,
) -> dict[str, Any]:
    """Run PyTorch and ONNX Runtime on identical input and verify exact numerical parity."""
    wrapped.eval()
    with torch.no_grad():
        pt_out = wrapped(test_input).detach().cpu().numpy().astype(np.float32)

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = min(4, max(1, os.cpu_count() or 1))
    sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    in_name = sess.get_inputs()[0].name
    ort_outs = sess.run(None, {in_name: test_input.detach().cpu().numpy().astype(np.float32)})
    if len(ort_outs) != 1:
        raise RuntimeError(f"Expected 1 ONNX output tensor, got {len(ort_outs)}")

    ort_out = np.asarray(ort_outs[0], dtype=np.float32)
    if ort_out.shape != pt_out.shape:
        raise RuntimeError(f"Output shape mismatch: torch={pt_out.shape} vs ort={ort_out.shape}")
    if not np.all(np.isfinite(ort_out)):
        raise RuntimeError(f"Non-finite values detected in ONNX output for {onnx_path.name}")

    diff = np.abs(pt_out - ort_out)
    max_abs = float(diff.max())
    mean_abs = float(diff.mean())
    p99_abs = float(np.percentile(diff, 99.0))
    span = float(pt_out.max() - pt_out.min()) if pt_out.size > 0 else 0.0
    effective_tol = max(tol, rel_span_tol * span)

    passed = max_abs <= effective_tol
    if strict and not passed:
        raise RuntimeError(
            f"Numerical parity check FAILED for {onnx_path.name}: "
            f"max_abs_diff={max_abs:.6g} > tol={effective_tol:.6g}"
        )

    return {
        "status": "PASS" if passed else "WARN_QUANTIZED_DRIFT",
        "max_abs_diff": round(max_abs, 8),
        "mean_abs_diff": round(mean_abs, 8),
        "p99_abs_diff": round(p99_abs, 8),
        "output_span": round(span, 6),
        "effective_tol": round(effective_tol, 8),
        "test_input_shape": list(test_input.shape),
        "output_shape": list(ort_out.shape),
    }


def export_cellpose_model(
    preset: str,
    out_dir: Path,
    opset: int = 17,
    input_size: int | None = None,
    weights_path: Path | None = None,
    export_fp16: bool = False,
    export_int8: bool = False,
    canonical_order: bool = True,
    tol: float = 1e-3,
    self_test_mock: bool = False,
) -> dict[str, Any]:
    if preset not in CELLPOSE_SPECS:
        raise ValueError(f"Unknown Cellpose preset {preset!r}. Choose from {sorted(CELLPOSE_SPECS)}")
    spec = CELLPOSE_SPECS[preset]
    sz = input_size or spec.default_input_size
    if sz % 16 != 0:
        raise ValueError(f"--input-size must be divisible by 16 for Cellpose UNet/ViT parity (got {sz})")

    pack_dir = out_dir / spec.model_id
    pack_dir.mkdir(parents=True, exist_ok=True)

    if self_test_mock:
        torch.manual_seed(42)
        core_net: nn.Module = _MockCellposeNet(spec.in_channels).eval()
        upstream_meta = {
            "cellpose_version": "mock-self-test",
            "upstream_class": "_MockCellposeNet",
            "weights_source": "synthetic_self_test",
        }
    else:
        core_net, upstream_meta = _load_upstream_cellpose_net(spec, weights_path=weights_path)

    wrapped = CellposeGradientFlowWrapper(core_net, canonical_order=canonical_order).eval().cpu()

    torch.manual_seed(123)
    dummy = torch.rand((1, spec.in_channels, sz, sz), dtype=torch.float32)
    dynamic_axes = (
        {"input": {2: "height", 3: "width"}, "output": {2: "height", 3: "width"}}
        if spec.dynamic_spatial
        else None
    )

    fp32_path = pack_dir / f"{spec.model_id}.onnx"
    _torch_onnx_export(
        wrapped,
        dummy,
        fp32_path,
        opset=opset,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=dynamic_axes,
    )
    proto = onnx.load(str(fp32_path))
    onnx.checker.check_model(proto)

    # Test parity on a distinct dynamic rectangular shape when dynamic spatial axes are enabled.
    if spec.dynamic_spatial:
        test_h = max(128, sz - 64)
        test_w = max(128, sz - 32)
    else:
        test_h, test_w = sz, sz
    torch.manual_seed(999)
    test_input = torch.rand((1, spec.in_channels, test_h, test_w), dtype=torch.float32)

    fp32_parity = verify_onnx_vs_pytorch(
        wrapped,
        fp32_path,
        test_input,
        tol=tol,
        rel_span_tol=1e-4,
        strict=True,
    )

    variants: dict[str, Any] = {
        "fp32": {
            "file": fp32_path.name,
            "sha256": sha256_file(fp32_path),
            "size_bytes": fp32_path.stat().st_size,
            "size_mb": round(max(fp32_path.stat().st_size / (1024 * 1024), 0.001), 3),
            "parity": fp32_parity,
        }
    }

    if export_fp16:
        fp16_path = pack_dir / f"{spec.model_id}-fp16.onnx"
        _convert_fp32_to_fp16_weights(fp32_path, fp16_path)
        fp16_parity = verify_onnx_vs_pytorch(
            wrapped,
            fp16_path,
            test_input,
            tol=max(5e-3, 5.0 * tol),
            rel_span_tol=2e-3,
            strict=True,
        )
        variants["fp16"] = {
            "file": fp16_path.name,
            "sha256": sha256_file(fp16_path),
            "size_bytes": fp16_path.stat().st_size,
            "size_mb": round(max(fp16_path.stat().st_size / (1024 * 1024), 0.001), 3),
            "parity": fp16_parity,
        }

    if export_int8:
        int8_path = pack_dir / f"{spec.model_id}-int8.onnx"
        _convert_fp32_to_dynamic_int8(fp32_path, int8_path)
        int8_parity = verify_onnx_vs_pytorch(
            wrapped,
            int8_path,
            test_input,
            tol=0.25,
            rel_span_tol=0.05,
            strict=False,
        )
        variants["int8"] = {
            "file": int8_path.name,
            "sha256": sha256_file(int8_path),
            "size_bytes": int8_path.stat().st_size,
            "size_mb": round(max(int8_path.stat().st_size / (1024 * 1024), 0.001), 3),
            "parity": int8_parity,
        }

    output_channels = (
        ["cellprob_logit", "flow_y", "flow_x"]
        if canonical_order
        else ["flow_y", "flow_x", "cellprob_logit"]
    )
    fp32_sha = variants["fp32"]["sha256"]
    fp32_bytes = variants["fp32"]["size_bytes"]

    manifest: dict[str, Any] = {
        "id": spec.model_id,
        "name": spec.display_name,
        "version": "1.0.0",
        "license": "BSD-3-Clause",
        "spdx_id": "BSD-3-Clause",
        "commercial_safe": True,
        "decoder": "gradient_flow_2d",
        "decoder_task": "gradient_flow_2d",
        "tier": "tier_b_gpu_ort" if preset == "cpsam" else "tier_a_tract",
        "runtime": "ort_dynamic_gpu" if preset == "cpsam" else "tract_onnx_cpu",
        "opset": opset,
        "precision": "fp32",
        "expected_sha256": fp32_sha,
        "sha256": fp32_sha,
        "size_bytes": fp32_bytes,
        "size_mb": variants["fp32"]["size_mb"],
        "input_shape": [1, spec.in_channels, sz, sz],
        "dynamic_spatial": spec.dynamic_spatial,
        "output_channels": output_channels,
        "tasks": ["cell_segmentation_2d", "nuclei_segmentation_2d"],
        "upstream_model": preset,
        "upstream_meta": upstream_meta,
        "training_datasets": [
            f"Upstream BSD-3-Clause Cellpose '{preset}' pretrained weights (user-converted)"
        ],
        "citation": spec.citation,
        "source_url": "https://github.com/MouseLand/cellpose",
        "notes": spec.notes,
        "parity": fp32_parity,
        "variants": variants,
    }

    (pack_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (pack_dir / f"{spec.model_id}.manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    (pack_dir / "parity_report.json").write_text(
        json.dumps({"model_id": spec.model_id, "variants": variants}, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export upstream BSD-3-Clause Cellpose (cyto3, nuclei, cpsam) to verified Pixelogy ONNX."
    )
    parser.add_argument(
        "--model",
        choices=sorted(CELLPOSE_SPECS.keys()),
        default="cyto3",
        help="Upstream Cellpose preset to export (default: cyto3).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Export all supported presets (cyto3, nuclei, cpsam).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("./outputs/cellpose_onnx"),
        help="Output root directory for exported ONNX packs and manifest.json.",
    )
    parser.add_argument(
        "--weights-path",
        type=Path,
        default=None,
        help="Optional path to a local Cellpose checkpoint file (single --model only).",
    )
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17).")
    parser.add_argument(
        "--input-size",
        type=int,
        default=None,
        help="Dummy square spatial size divisible by 16 (default: 256).",
    )
    parser.add_argument("--fp16", action="store_true", help="Also emit FP16-weight ONNX variant.")
    parser.add_argument("--int8", action="store_true", help="Also emit dynamic INT8 ONNX variant.")
    parser.add_argument(
        "--raw-channel-order",
        action="store_true",
        help="Preserve raw Cellpose [flow_y, flow_x, cellprob_logit] channel order instead of canonical Pixelogy order.",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=1e-3,
        help="Maximum absolute PyTorch vs ONNX Runtime tolerance for FP32 parity (default: 1e-3).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run end-to-end export, FP16/INT8 quantization, ORT parity, and SHA-256 manifest verification using a mock Cellpose-signature network.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    presets = ["cyto3", "nuclei", "cpsam"] if (args.all or args.self_test) else [args.model]
    if args.weights_path is not None and len(presets) > 1:
        raise ValueError("--weights-path can only be used with a single --model")

    results: dict[str, Any] = {}
    for preset in presets:
        manifest = export_cellpose_model(
            preset=preset,
            out_dir=args.out_dir,
            opset=args.opset,
            input_size=args.input_size,
            weights_path=args.weights_path,
            export_fp16=(args.fp16 or args.self_test),
            export_int8=(args.int8 or args.self_test),
            canonical_order=(not args.raw_channel_order),
            tol=args.tol,
            self_test_mock=args.self_test,
        )
        results[preset] = {
            "model_id": manifest["id"],
            "license": manifest["license"],
            "decoder": manifest["decoder"],
            "sha256": manifest["sha256"],
            "size_mb": manifest["size_mb"],
            "fp32_max_abs_diff": manifest["parity"]["max_abs_diff"],
            "variants": sorted(manifest["variants"].keys()),
        }
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
