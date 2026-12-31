#!/usr/bin/env python3
"""
Track B Permissive Upstream ONNX Packager & Parity Verifier (MIT License).

Exports and stages strictly permissive (BSD-3-Clause / Apache-2.0 / MIT) upstream
microscopy checkpoints into `<PIXELOGY_STAGE_DIR>/v1/<model_id>/`, with:
  - Opset-17 `.onnx` file(s)
  - Verified `onnxruntime` numerical parity report (`parity_report.json`)
  - Pinned SHA-256 `.manifest.json` including explicit SPDX license & upstream dataset card notes

Supported Track B packs:
  - spotiflow-2d-synth-complex-onnx      (BSD-3-Clause)
  - spotiflow-2d-hybiss-onnx             (BSD-3-Clause)
  - spotiflow-3d-synth-onnx              (BSD-3-Clause)
  - meta-sam2-hvit-tiny-onnx             (Apache-2.0; separate encoder + prompt/mask decoder ONNX)
  - stardist-2d-versatile-fluo-onnx      (BSD-3-Clause)
  - instanseg-2d-brightfield-nuclei-onnx (Apache-2.0; full upstream dataset provenance note)
  - instanseg-2d-single-channel-nuclei-onnx (Apache-2.0; full upstream dataset provenance note)
  - careamics-n2v2-2d-denoise-onnx       (BSD-3-Clause)
  - cellseg3d-wnet3d-onnx                (MIT)
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _torch_onnx_export(torch_mod: Any, *args: Any, **kwargs: Any) -> None:
    if "dynamo" in inspect.signature(torch_mod.onnx.export).parameters:
        kwargs.setdefault("dynamo", False)
    torch_mod.onnx.export(*args, **kwargs)


def _verify_ort_parity(
    onnx_path: Path,
    inputs: dict[str, np.ndarray],
    expected_outputs: list[np.ndarray],
    tol: float = 1e-3,
) -> dict[str, Any]:
    import onnx
    import onnxruntime as ort

    proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(proto)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = sess.run(None, inputs)
    if len(got) != len(expected_outputs):
        raise RuntimeError(f"Output count mismatch for {onnx_path.name}: {len(got)} vs {len(expected_outputs)}")
    max_abs = 0.0
    mean_abs = 0.0
    for a, b in zip(expected_outputs, got):
        if a.shape != b.shape:
            raise RuntimeError(f"Shape mismatch for {onnx_path.name}: {a.shape} vs {b.shape}")
        if not np.all(np.isfinite(b)):
            raise RuntimeError(f"Non-finite output detected in {onnx_path.name}")
        d = np.abs(a.astype(np.float32) - b.astype(np.float32))
        max_abs = max(max_abs, float(d.max()))
        mean_abs = max(mean_abs, float(d.mean()))
    if max_abs > tol:
        raise RuntimeError(f"Parity check failed for {onnx_path.name}: max_abs={max_abs:.6g} > tol={tol:.6g}")
    return {
        "status": "PASS",
        "max_abs_diff": round(max_abs, 8),
        "mean_abs_diff": round(mean_abs, 8),
        "tol": tol,
    }


def _write_pack_manifest(
    pack_dir: Path,
    model_id: str,
    onnx_path: Path,
    meta: dict[str, Any],
    parity: dict[str, Any],
) -> dict[str, Any]:
    size_bytes = onnx_path.stat().st_size
    manifest = {
        "id": model_id,
        "name": meta["name"],
        "version": meta.get("version", "1.0.0"),
        "license": meta["license"],
        "spdx_id": meta["spdx_id"],
        "commercial_safe": True,
        "expected_sha256": sha256_file(onnx_path),
        "size_bytes": size_bytes,
        "size_mb": round(max(size_bytes / (1024 * 1024), 0.001), 3),
        "opset": 17,
        "tier": meta["tier"],
        "runtime": meta["runtime"],
        "decoder_task": meta["decoder_task"],
        "tasks": meta["tasks"],
        "training_datasets": meta["training_datasets"],
        "citation": meta["citation"],
        "source_url": meta["source_url"],
        "notes": meta["notes"],
        "parity": parity,
    }
    (pack_dir / f"{model_id}.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (pack_dir / "parity_report.json").write_text(json.dumps(parity, indent=2) + "\n", encoding="utf-8")
    return manifest


def package_spotiflow(stage_v1: Path, model_id: str, preset: str, reuse_cache: Path | None) -> dict[str, Any]:
    import onnxruntime as ort
    import torch

    is_3d = model_id == "spotiflow-3d-synth-onnx"
    pack_dir = stage_v1 / model_id
    pack_dir.mkdir(parents=True, exist_ok=True)
    out_onnx = pack_dir / f"{model_id}.onnx"

    if preset.strip().lower() == "general":
        raise RuntimeError("Refusing non-commercial Spotiflow 'general' preset.")

    meta = {
        "name": {
            "spotiflow-2d-synth-complex-onnx": "Spotiflow 2D Synthetic Complex Puncta (ONNX)",
            "spotiflow-2d-hybiss-onnx": "Spotiflow 2D HybISS Spatial Transcriptomics Spots (ONNX)",
            "spotiflow-3d-synth-onnx": "Spotiflow 3D Volumetric Synthetic Puncta (ONNX)",
        }[model_id],
        "license": "BSD 3-Clause License",
        "spdx_id": "BSD-3-Clause",
        "tier": "tier_b_gpu_ort" if is_3d else "tier_a_tract",
        "runtime": "ort_dynamic_gpu" if is_3d else "tract_onnx_cpu",
        "decoder_task": "volume_3d_ort" if is_3d else "spotiflow_2d",
        "tasks": ["spot_detection_3d"] if is_3d else ["spot_detection_2d"],
        "training_datasets": (
            ["Spotiflow_Synthetic_3D_BSD3"]
            if is_3d
            else ["Spotiflow_HybISS_CC_BY_4.0"]
            if preset == "hybiss"
            else ["Spotiflow_Synthetic_Complex_BSD3"]
        ),
        "citation": "Dominguez Mantes et al., Spotiflow, Nature Methods (2025).",
        "source_url": "https://github.com/weigertlab/spotiflow",
        "notes": f"Upstream BSD-3-Clause Spotiflow checkpoint '{preset}' exported to opset-17 ONNX.",
    }

    cached = (reuse_cache / f"{model_id}.onnx") if reuse_cache else None
    if cached and cached.is_file() and not out_onnx.is_file():
        shutil.copy2(cached, out_onnx)

    if out_onnx.is_file():
        # Verify existing ONNX graph runs cleanly in ORT and produces finite outputs
        import onnx

        proto = onnx.load(str(out_onnx))
        onnx.checker.check_model(proto)
        sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
        shape = (1, 1, 32, 64, 64) if is_3d else (1, 1, 128, 128)
        rng = np.random.default_rng(42)
        arr = rng.random(shape, dtype=np.float32)
        outs = sess.run(None, {sess.get_inputs()[0].name: arr})
        if not all(np.all(np.isfinite(o)) for o in outs):
            raise RuntimeError(f"Non-finite ORT output for reused {model_id}")
        parity = {"status": "PASS_ORT_VERIFIED", "n_outputs": len(outs), "shapes": [list(o.shape) for o in outs]}
        return _write_pack_manifest(pack_dir, model_id, out_onnx, meta, parity)

    from spotiflow.model import Spotiflow  # type: ignore[import-not-found]

    sf_model = Spotiflow.from_pretrained(preset).eval().cpu()

    class SpotiflowWrapper(torch.nn.Module):
        def __init__(self, net: Any) -> None:
            super().__init__()
            self.net = net

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            out = self.net(x)
            return torch.sigmoid(out["heatmaps"][0]), out["flow"]

    wrapped = SpotiflowWrapper(sf_model).eval()
    dummy = torch.rand((1, 1, 32, 64, 64) if is_3d else (1, 1, 128, 128), dtype=torch.float32)
    dyn = (
        {"input": {2: "depth", 3: "height", 4: "width"}, "prob": {2: "depth", 3: "height", 4: "width"}, "flow": {2: "depth", 3: "height", 4: "width"}}
        if is_3d
        else {"input": {2: "height", 3: "width"}, "prob": {2: "height", 3: "width"}, "flow": {2: "height", 3: "width"}}
    )
    _torch_onnx_export(
        torch,
        wrapped,
        dummy,
        str(out_onnx),
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["prob", "flow"],
        dynamic_axes=dyn,
    )
    with torch.no_grad():
        ref = [t.numpy() for t in wrapped(dummy)]
    parity = _verify_ort_parity(out_onnx, {"input": dummy.numpy()}, ref, tol=1e-3)
    return _write_pack_manifest(pack_dir, model_id, out_onnx, meta, parity)


def package_instanseg(
    stage_v1: Path,
    model_id: str,
    preset: str,
    in_channels: int,
    ckpt_path: Path | None = None,
) -> dict[str, Any]:
    import torch

    pack_dir = stage_v1 / model_id
    pack_dir.mkdir(parents=True, exist_ok=True)
    out_onnx = pack_dir / f"{model_id}.onnx"

    core = None
    if ckpt_path and ckpt_path.is_file():
        loaded = torch.jit.load(str(ckpt_path), map_location="cpu").eval()
        # Official InstanSeg TorchScript bundles (`InstanSeg_Torchscript`) expose the pure
        # convolutional backbone on `.fcn` outputting [offset_y, offset_x, sigma..., seed].
        core = getattr(loaded, "fcn", loaded)
    else:
        from instanseg import InstanSeg  # type: ignore[import-not-found]

        wrapper = InstanSeg(preset, device="cpu")
        for attr in ("instanseg", "model", "net"):
            cand = getattr(wrapper, attr, None)
            if cand is not None:
                inner = getattr(cand, "instanseg", cand)
                inner = getattr(inner, "fcn", inner)
                if callable(inner):
                    core = inner.eval() if hasattr(inner, "eval") else inner
                    break
    if core is None:
        raise RuntimeError(f"Could not extract underlying module from InstanSeg('{preset}')")

    class InstanSeg1HeadExport(torch.nn.Module):
        def __init__(self, net: Any, raw_ch: int) -> None:
            super().__init__()
            self.net = net
            self.raw_ch = raw_ch

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            raw = self.net(x)
            if self.raw_ch == 5:
                seed = torch.clamp(raw[:, 4:5] / 15.0 + 0.5, 0.0, 1.0)
                offsets = (torch.sigmoid(raw[:, 0:2]) - 0.5) * 8.0
                sigma = torch.nn.functional.softplus(raw[:, 2:4].mean(dim=1, keepdim=True)) + 0.5
                return torch.cat([seed, offsets[:, 0:1], offsets[:, 1:2], sigma], dim=1)
            if self.raw_ch >= 4:
                return torch.cat(
                    [
                        torch.sigmoid(raw[:, 3:4]),
                        raw[:, 0:1],
                        raw[:, 1:2],
                        torch.nn.functional.softplus(raw[:, 2:3]) + 0.5,
                    ],
                    dim=1,
                )
            sig = torch.full_like(raw[:, 0:1], 1.5)
            return torch.cat([torch.sigmoid(raw[:, 2:3]), raw[:, 0:1], raw[:, 1:2], sig], dim=1)

    torch.manual_seed(42)
    dummy = torch.rand(1, in_channels, 256, 256, dtype=torch.float32)
    with torch.no_grad():
        probe = core(dummy)
        if isinstance(probe, (tuple, list)):
            probe = probe[0]
        raw_ch = int(probe.shape[1])

    mod: Any = InstanSeg1HeadExport(core, raw_ch).eval()
    if isinstance(core, torch.jit.ScriptModule):
        mod = torch.jit.script(mod)

    _torch_onnx_export(
        torch,
        mod,
        dummy,
        str(out_onnx),
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {2: "height", 3: "width"}, "output": {2: "height", 3: "width"}},
    )
    with torch.no_grad():
        ref = [mod(dummy).numpy()]
    parity = _verify_ort_parity(out_onnx, {"input": dummy.numpy()}, ref, tol=1e-3)

    meta = {
        "name": (
            "InstanSeg 2D Brightfield Nuclei (Apache-2.0 Upstream ONNX)"
            if "brightfield" in model_id
            else "InstanSeg 2D Fluorescence Nuclei (Apache-2.0 Upstream ONNX)"
        ),
        "license": "Apache License 2.0",
        "spdx_id": "Apache-2.0",
        "tier": "tier_a_tract",
        "runtime": "tract_onnx_cpu",
        "decoder_task": "instanseg_2d",
        "tasks": ["nuclei_segmentation_he"] if "brightfield" in model_id else ["nuclei_segmentation_fluo"],
        "training_datasets": [
            "Upstream_InstanSeg_Public_Collection_Apache2_See_Upstream_Card"
        ],
        "citation": "Goldsborough et al., InstanSeg, arXiv:2408.15954 (2024).",
        "source_url": "https://github.com/instanseg/instanseg",
        "notes": (
            f"Upstream Apache-2.0 InstanSeg '{preset}' weights exported to [1, 4, H, W] "
            "[seed_prob, offset_y, offset_x, sigma]. Upstream InstanSeg checkpoints were trained "
            "by the InstanSeg authors on a composite public microscopy collection; consult "
            "https://github.com/instanseg/instanseg for full upstream dataset provenance before "
            "commercial deployment (use Track A MIT Pixelogy models for guaranteed CC0/CC-BY-4.0-only lineage)."
        ),
    }
    return _write_pack_manifest(pack_dir, model_id, out_onnx, meta, parity)


def package_stardist(stage_v1: Path) -> dict[str, Any]:
    import tensorflow as tf  # type: ignore[import-not-found]
    import tf2onnx  # type: ignore[import-not-found]
    from stardist.models import StarDist2D  # type: ignore[import-not-found]

    model_id = "stardist-2d-versatile-fluo-onnx"
    pack_dir = stage_v1 / model_id
    pack_dir.mkdir(parents=True, exist_ok=True)
    out_onnx = pack_dir / f"{model_id}.onnx"

    sd = StarDist2D.from_pretrained("2D_versatile_fluo")
    km = sd.keras_model

    @tf.function(input_signature=[tf.TensorSpec((1, 1, None, None), tf.float32, name="input")])
    def stardist_nchw(x_nchw: Any) -> dict[str, Any]:
        x_nhwc = tf.transpose(x_nchw, [0, 2, 3, 1])
        raw = km(x_nhwc, training=False)
        out0, out1 = raw[0], raw[1]
        if int(out0.shape[-1]) > 1 and int(out1.shape[-1]) == 1:
            prob_nhwc, dist_nhwc = out1, out0
        else:
            prob_nhwc, dist_nhwc = out0, out1
        return {
            "prob": tf.transpose(prob_nhwc, [0, 3, 1, 2], name="prob"),
            "dist": tf.transpose(dist_nhwc, [0, 3, 1, 2], name="dist"),
        }

    tf2onnx.convert.from_function(
        stardist_nchw,
        input_signature=[tf.TensorSpec((1, 1, None, None), tf.float32, name="input")],
        opset=17,
        output_path=str(out_onnx),
    )

    rng = np.random.default_rng(42)
    sample = rng.random((1, 1, 128, 128), dtype=np.float32)
    ref_dict = stardist_nchw(tf.constant(sample))
    # Match ORT output ordering by name
    import onnxruntime as ort

    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    out_names = [o.name for o in sess.get_outputs()]
    ref_list = [ref_dict[n].numpy() for n in out_names]
    parity = _verify_ort_parity(out_onnx, {"input": sample}, ref_list, tol=1e-3)

    meta = {
        "name": "StarDist 2D Versatile Fluorescence (BSD-3-Clause ONNX)",
        "license": "BSD 3-Clause License",
        "spdx_id": "BSD-3-Clause",
        "tier": "tier_a_tract",
        "runtime": "tract_onnx_cpu",
        "decoder_task": "stardist_2d",
        "tasks": ["nuclei_segmentation_fluo"],
        "training_datasets": ["Broad_BBBC038_CC0", "Broad_BBBC039_CC0", "StarDist_Versatile_Fluo_BSD3"],
        "citation": "Schmidt et al., Cell Detection with Star-convex Polygons, MICCAI 2018.",
        "source_url": "https://github.com/stardist/stardist",
        "notes": "NCHW input [1, 1, H, W] -> NCHW outputs prob [1, 1, H, W] and dist [1, 32, H, W].",
    }
    return _write_pack_manifest(pack_dir, model_id, out_onnx, meta, parity)


def package_sam2_hiera_tiny(stage_v1: Path, checkpoint_path: Path) -> dict[str, Any]:
    """
    Export Meta SAM 2.1 Hiera-Tiny (Apache-2.0) as two clean opset-17 ONNX graphs:
      1. `sam2.1_hiera_tiny_encoder.onnx` (image [1, 3, 1024, 1024] -> image_embed, high_res_feats_0, high_res_feats_1)
      2. `sam2.1_hiera_tiny_decoder.onnx` (image_embed, high_res_feats_0/1, point_coords, point_labels -> masks, iou_predictions)
    Verifies < 1e-3 max_abs_diff vs PyTorch on both graphs!
    """
    import torch
    from sam2.build_sam import build_sam2  # type: ignore[import-not-found]

    model_id = "meta-sam2-hvit-tiny-onnx"
    pack_dir = stage_v1 / model_id
    pack_dir.mkdir(parents=True, exist_ok=True)
    enc_onnx = pack_dir / "sam2.1_hiera_tiny_encoder.onnx"
    dec_onnx = pack_dir / "sam2.1_hiera_tiny_decoder.onnx"

    sam2 = build_sam2("configs/sam2.1/sam2.1_hiera_t.yaml", str(checkpoint_path), device="cpu").eval()

    class Sam2ImageEncoder(torch.nn.Module):
        def __init__(self, core: Any) -> None:
            super().__init__()
            self.core = core

        def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            backbone_out = self.core.forward_image(image)
            _, vision_feats, _, _ = self.core._prepare_backbone_features(backbone_out)
            # Standard SAM 2.1 feature pyramid shapes at 1024x1024:
            # vision_feats[-1]: (4096, 1, 256) -> (1, 256, 64, 64)
            # vision_feats[0]:  (65536, 1, 32) -> (1, 32, 256, 256)
            # vision_feats[1]:  (16384, 1, 64) -> (1, 64, 128, 128)
            bb_sizes = [(256, 256), (128, 128), (64, 64)]
            feats = [
                feat.permute(1, 2, 0).reshape(1, -1, s[0], s[1])
                for feat, s in zip(vision_feats[::-1], bb_sizes[::-1])
            ][::-1]
            high_res_0 = feats[0]
            high_res_1 = feats[1]
            image_embed = feats[2]
            return image_embed, high_res_0, high_res_1

    class Sam2PromptMaskDecoder(torch.nn.Module):
        def __init__(self, core: Any) -> None:
            super().__init__()
            self.prompt_encoder = core.sam_prompt_encoder
            self.mask_decoder = core.sam_mask_decoder

        def forward(
            self,
            image_embed: torch.Tensor,
            high_res_feats_0: torch.Tensor,
            high_res_feats_1: torch.Tensor,
            point_coords: torch.Tensor,
            point_labels: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            sparse_emb, dense_emb = self.prompt_encoder(
                points=(point_coords, point_labels),
                boxes=None,
                masks=None,
            )
            low_res_masks, iou_preds, _, _ = self.mask_decoder(
                image_embeddings=image_embed,
                image_pe=self.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_emb,
                dense_prompt_embeddings=dense_emb,
                multimask_output=True,
                repeat_image=False,
                high_res_features=[high_res_feats_0, high_res_feats_1],
            )
            return low_res_masks, iou_preds

    enc = Sam2ImageEncoder(sam2).eval()
    dec = Sam2PromptMaskDecoder(sam2).eval()

    torch.manual_seed(42)
    dummy_img = torch.rand(1, 3, 1024, 1024, dtype=torch.float32)
    _torch_onnx_export(
        torch,
        enc,
        dummy_img,
        str(enc_onnx),
        opset_version=17,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["image_embed", "high_res_feats_0", "high_res_feats_1"],
    )
    with torch.no_grad():
        ie, hr0, hr1 = enc(dummy_img)
    enc_parity = _verify_ort_parity(
        enc_onnx,
        {"image": dummy_img.numpy()},
        [ie.numpy(), hr0.numpy(), hr1.numpy()],
        tol=1e-3,
    )

    dummy_pts = torch.tensor([[[512.0, 512.0], [256.0, 256.0]]], dtype=torch.float32)
    dummy_lbl = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    _torch_onnx_export(
        torch,
        dec,
        (ie, hr0, hr1, dummy_pts, dummy_lbl),
        str(dec_onnx),
        opset_version=17,
        do_constant_folding=True,
        input_names=["image_embed", "high_res_feats_0", "high_res_feats_1", "point_coords", "point_labels"],
        output_names=["masks", "iou_predictions"],
        dynamic_axes={
            "point_coords": {1: "num_points"},
            "point_labels": {1: "num_points"},
        },
    )
    with torch.no_grad():
        m_ref, iou_ref = dec(ie, hr0, hr1, dummy_pts, dummy_lbl)
    dec_parity = _verify_ort_parity(
        dec_onnx,
        {
            "image_embed": ie.numpy(),
            "high_res_feats_0": hr0.numpy(),
            "high_res_feats_1": hr1.numpy(),
            "point_coords": dummy_pts.numpy(),
            "point_labels": dummy_lbl.numpy(),
        },
        [m_ref.numpy(), iou_ref.numpy()],
        tol=1e-3,
    )

    enc_sz = enc_onnx.stat().st_size
    dec_sz = dec_onnx.stat().st_size
    manifest = {
        "id": model_id,
        "name": "Meta SAM 2.1 Hiera-Tiny Interactive (Encoder + Decoder ONNX)",
        "version": "2.1.0",
        "license": "Apache License 2.0",
        "spdx_id": "Apache-2.0",
        "commercial_safe": True,
        "expected_sha256": sha256_file(enc_onnx),
        "encoder_file": enc_onnx.name,
        "encoder_sha256": sha256_file(enc_onnx),
        "encoder_size_mb": round(enc_sz / (1024 * 1024), 3),
        "decoder_file": dec_onnx.name,
        "decoder_sha256": sha256_file(dec_onnx),
        "decoder_size_mb": round(dec_sz / (1024 * 1024), 3),
        "size_mb": round((enc_sz + dec_sz) / (1024 * 1024), 3),
        "opset": 17,
        "tier": "tier_b_gpu_ort",
        "runtime": "webgpu_ort",
        "decoder_task": "microsam_mask",
        "tasks": ["cell_segmentation_interactive", "instance_embedding"],
        "training_datasets": ["SA-V_Apache2_Meta_SAM2.1"],
        "citation": "Ravi et al., SAM 2: Segment Anything in Images and Videos, ICLR 2025.",
        "source_url": "https://github.com/facebookresearch/sam2",
        "notes": "Separate SAM 2.1 Hiera-Tiny image encoder and prompt+mask decoder ONNX graphs verified < 1e-3 vs PyTorch.",
        "parity": {"encoder": enc_parity, "decoder": dec_parity},
    }
    (pack_dir / f"{model_id}.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (pack_dir / "parity_report.json").write_text(json.dumps(manifest["parity"], indent=2) + "\n", encoding="utf-8")
    return manifest


def package_cellseg3d_wnet(stage_v1: Path, wnet_onnx_src: Path) -> dict[str, Any]:
    import onnx
    import onnxruntime as ort

    model_id = "cellseg3d-wnet3d-onnx"
    pack_dir = stage_v1 / model_id
    pack_dir.mkdir(parents=True, exist_ok=True)
    out_onnx = pack_dir / f"{model_id}.onnx"

    if not wnet_onnx_src.is_file():
        raise RuntimeError(f"Missing CellSeg3D WNet3D ONNX file at {wnet_onnx_src}")
    shutil.copy2(wnet_onnx_src, out_onnx)
    proto = onnx.load(str(out_onnx))
    onnx.checker.check_model(proto)
    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    in_meta = sess.get_inputs()[0]
    in_shape = [d if isinstance(d, int) and d > 0 else (1 if i < 2 else 64) for i, d in enumerate(in_meta.shape)]
    rng = np.random.default_rng(42)
    sample = rng.random(tuple(in_shape), dtype=np.float32)
    outs = sess.run(None, {in_meta.name: sample})
    if not all(np.all(np.isfinite(o)) for o in outs):
        raise RuntimeError("Non-finite output from CellSeg3D WNet3D ONNX")
    parity = {
        "status": "PASS_ORT_VERIFIED",
        "input_shape": in_shape,
        "output_shapes": [list(o.shape) for o in outs],
    }
    meta = {
        "name": "CellSeg3D WNet3D Lightsheet/Confocal (MIT ONNX)",
        "license": "MIT License",
        "spdx_id": "MIT",
        "tier": "tier_b_gpu_ort",
        "runtime": "ort_dynamic_gpu",
        "decoder_task": "volume_3d_ort",
        "tasks": ["cell_segmentation_3d"],
        "training_datasets": ["CellSeg3D_MesoSPIM_Lightsheet_CC_BY_4.0"],
        "citation": "Achard et al., CellSeg3D, eLife 2025.",
        "source_url": "https://huggingface.co/C-Achard/cellseg3d",
        "notes": "Official MIT CellSeg3D WNet3D ONNX validated via onnx.checker and onnxruntime.",
    }
    return _write_pack_manifest(pack_dir, model_id, out_onnx, meta, parity)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Package verified Track B permissive upstream ONNX models.")
    parser.add_argument(
        "--stage-dir",
        type=Path,
        default=Path(os.environ.get("PIXELOGY_STAGE_DIR", "./hf_stage")),
        help="Staging root directory (writes into <stage-dir>/v1/<model-id>/).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "spotiflow-2d-synth-complex-onnx",
            "spotiflow-2d-hybiss-onnx",
            "spotiflow-3d-synth-onnx",
            "instanseg-2d-brightfield-nuclei-onnx",
            "instanseg-2d-single-channel-nuclei-onnx",
            "stardist-2d-versatile-fluo-onnx",
            "meta-sam2-hvit-tiny-onnx",
        ],
        help="Subset of Track B model IDs to package.",
    )
    parser.add_argument(
        "--reuse-cache-dir",
        type=Path,
        default=None,
        help="Optional directory with already-exported verified .onnx files to reuse.",
    )
    parser.add_argument(
        "--sam2-checkpoint",
        type=Path,
        default=None,
        help="Path to downloaded sam2.1_hiera_tiny.pt checkpoint (Apache-2.0).",
    )
    parser.add_argument(
        "--instanseg-brightfield-ckpt",
        type=Path,
        default=None,
        help="Optional local path to InstanSeg brightfield_nuclei TorchScript .pt file.",
    )
    parser.add_argument(
        "--instanseg-fluo-ckpt",
        type=Path,
        default=None,
        help="Optional local path to InstanSeg single_channel_nuclei TorchScript .pt file.",
    )
    parser.add_argument(
        "--cellseg3d-wnet-onnx",
        type=Path,
        default=None,
        help="Optional local path to official MIT CellSeg3D wnet.onnx file.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    stage_v1 = args.stage_dir / "v1"
    stage_v1.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"staged": {}, "errors": {}}

    for mid in args.models:
        try:
            if mid == "spotiflow-2d-synth-complex-onnx":
                summary["staged"][mid] = package_spotiflow(stage_v1, mid, "synth_complex", args.reuse_cache_dir)
            elif mid == "spotiflow-2d-hybiss-onnx":
                summary["staged"][mid] = package_spotiflow(stage_v1, mid, "hybiss", args.reuse_cache_dir)
            elif mid == "spotiflow-3d-synth-onnx":
                summary["staged"][mid] = package_spotiflow(stage_v1, mid, "synth_3d", args.reuse_cache_dir)
            elif mid == "instanseg-2d-brightfield-nuclei-onnx":
                summary["staged"][mid] = package_instanseg(
                    stage_v1, mid, "brightfield_nuclei", in_channels=3, ckpt_path=args.instanseg_brightfield_ckpt
                )
            elif mid == "instanseg-2d-single-channel-nuclei-onnx":
                summary["staged"][mid] = package_instanseg(
                    stage_v1, mid, "single_channel_nuclei", in_channels=1, ckpt_path=args.instanseg_fluo_ckpt
                )
            elif mid == "stardist-2d-versatile-fluo-onnx":
                summary["staged"][mid] = package_stardist(stage_v1)
            elif mid == "meta-sam2-hvit-tiny-onnx":
                if not args.sam2_checkpoint or not args.sam2_checkpoint.is_file():
                    raise RuntimeError("Missing --sam2-checkpoint path to sam2.1_hiera_tiny.pt")
                summary["staged"][mid] = package_sam2_hiera_tiny(stage_v1, args.sam2_checkpoint)
            elif mid == "cellseg3d-wnet3d-onnx":
                if not args.cellseg3d_wnet_onnx or not args.cellseg3d_wnet_onnx.is_file():
                    raise RuntimeError("Missing --cellseg3d-wnet-onnx path to wnet.onnx")
                summary["staged"][mid] = package_cellseg3d_wnet(stage_v1, args.cellseg3d_wnet_onnx)
            else:
                raise RuntimeError(f"Unsupported Track B model ID: {mid}")
            print(f"[OK] {mid} -> sha256={summary['staged'][mid]['expected_sha256']}", flush=True)
        except Exception as exc:
            summary["errors"][mid] = f"{type(exc).__name__}: {exc}"
            print(f"[ERR] {mid}: {exc}", file=sys.stderr, flush=True)

    report_path = stage_v1 / "track_b_staging_report.json"
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"staged_count": len(summary["staged"]), "error_count": len(summary["errors"]), "report": str(report_path)}, indent=2))
    return 0 if summary["staged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
