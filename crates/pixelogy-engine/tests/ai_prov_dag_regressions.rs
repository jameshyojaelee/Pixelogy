#![forbid(unsafe_code)]

//! Regression suite verifying ONNX, embeddings, MIL, pixel-classifier, provenance, and DAG fixes across:
//! - `onnx.rs` (OOM/0-input/panic guards, StarDist NHWC/NCHW & strided grid=(2,2) & 32x32 NHWC,
//!   InstanSeg peak NMS / scale-aware radius / dual-head contiguous IDs, percentile preprocessing,
//!   anti-guillotine seam stitching, placeholder & Cyrillic/Greek homoglyph firewall,
//!   micro-SAM NaN box validation, StarDist min_area_px pre-filtering)
//! - `embeddings.rs` (discriminative centered similar-tissue, NaN safety, 1-hot-pixel fluorescence
//!   tissue mask, inverse Beer-Lambert deconvolution, OOB query validation, rank-deficient PCA,
//!   Attention-MIL NaN learning_rate guard & stratified slide-grouped CV)
//! - `pixel_classifier.rs` (bounded-memory tiled/streaming parity, brightfield exposure & bit-depth
//!   normalization, duplicate (x,y) OOB deduplication, hardened model validation, LocalStdDev at
//!   sigma < 0.35)
//! - `provenance.rs` (zero-copy little-endian hashing parity, calibration & bit-depth sealing,
//!   manifest delimiter collision immunity, Merkle proof forgery rejection)
//! - `dag.rs` (empty/whitespace ID rejection, min>=max & gamma<=0 rejection, token-bounded
//!   stamp/burn patterns preserving `acquire.timestamp`).

use std::collections::{BTreeMap, BTreeSet};

use pixelogy_codecs::types::{
    DecodedImage, DetectedFormat, ImagePlane, PhysicalCalibration, PixelBuffer, PixelType,
};
use pixelogy_engine::dag::{
    is_forbidden_retouch_op, validate_pipeline, DisplayChannelSetting, DisplayDag, DisplayGroup,
    DisplayInputRef, DisplayNode, DisplayNodeId, DisplayOp, PipelineEdge, QuantDag, QuantInputRef,
    QuantNode, QuantNodeId, QuantOp, RawAssetId,
};
use pixelogy_engine::embeddings::{
    compute_embedding_pca_rgb, extract_patch_embeddings, find_similar_tissue, train_attention_mil,
    AttentionMilConfig, PatchEmbeddingGrid, PatchEmbeddingRecord, SlideEmbeddingBag,
};
use pixelogy_engine::error::EngineError;
use pixelogy_engine::math::{det_cos, det_exp, det_sin, deterministic_rng, next_normal_f64, TAU};
use pixelogy_engine::onnx::{
    decode_instanseg_2d, decode_instanseg_2d_dual_head, decode_microsam_mask, decode_stardist_2d,
    normalize_nchw_percentile, normalize_percentile_channel, plan_overlap_tiles, run_onnx_f32_nchw,
    run_stardist_2d_onnx, stitch_tile_instances, validate_model_manifest, InstanSeg2DParams,
    MicroSamBoxPrompt, MicroSamParams, OnnxModelManifest, StarDist2DParams, TileInstanceLabels,
    MAX_ONNX_BATCH_CHANNELS, MAX_ONNX_TARGET_PIXELS,
};
use pixelogy_engine::pixel_classifier::{
    extract_features, normalize_brightfield_tile_channels, predict_pixel_classifier,
    train_and_predict_from_mask, train_pixel_classifier_from_mask,
    train_pixel_classifier_from_samples, BrushSample, FeatureConfig, PixelClassifierParams,
};
use pixelogy_engine::provenance::{
    compute_chunk_inclusion_proof, compute_chunk_merkle_root, hash_bytes_sha256,
    hash_decoded_image, hash_pixel_buffer, verify_chunk_inclusion_proof, verify_decoded_image,
    ChunkEntry, ChunkInclusionProof, MerkleSibling,
};

// ---------------------------------------------------------------------------
// Minimal Pure-Rust ONNX Protobuf Wire Helpers
// ---------------------------------------------------------------------------

fn pb_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            break;
        } else {
            out.push(byte | 0x80);
        }
    }
}

fn pb_tag(out: &mut Vec<u8>, field: u32, wire: u32) {
    pb_varint(out, ((field as u64) << 3) | (wire as u64));
}

fn pb_bytes(out: &mut Vec<u8>, field: u32, data: &[u8]) {
    pb_tag(out, field, 2);
    pb_varint(out, data.len() as u64);
    out.extend_from_slice(data);
}

fn pb_str(out: &mut Vec<u8>, field: u32, s: &str) {
    pb_bytes(out, field, s.as_bytes());
}

fn pb_int64(out: &mut Vec<u8>, field: u32, v: i64) {
    pb_tag(out, field, 0);
    pb_varint(out, v as u64);
}

fn pb_attr_ints(name: &str, vals: &[i64]) -> Vec<u8> {
    let mut attr = Vec::new();
    pb_str(&mut attr, 1, name);
    for &v in vals {
        pb_int64(&mut attr, 8, v);
    }
    pb_int64(&mut attr, 20, 7);
    attr
}

fn pb_attr_tensor(name: &str, tensor_proto: &[u8]) -> Vec<u8> {
    let mut attr = Vec::new();
    pb_str(&mut attr, 1, name);
    pb_bytes(&mut attr, 5, tensor_proto);
    pb_int64(&mut attr, 20, 4);
    attr
}

fn pb_tensor_f32(name: &str, dims: &[i64], values: &[f32]) -> Vec<u8> {
    let mut t = Vec::new();
    for &d in dims {
        pb_int64(&mut t, 1, d);
    }
    pb_int64(&mut t, 2, 1);
    let mut raw = Vec::with_capacity(values.len() * 4);
    for &v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    if !name.is_empty() {
        pb_str(&mut t, 8, name);
    }
    pb_bytes(&mut t, 9, &raw);
    t
}

/// Build an ONNX `ValueInfoProto` supporting both concrete (`Some(d)`) and symbolic (`None`) dims.
fn pb_value_info_f32_opt(name: &str, dims: &[Option<i64>]) -> Vec<u8> {
    let mut shape = Vec::new();
    for (i, d_opt) in dims.iter().enumerate() {
        let mut dim = Vec::new();
        match d_opt {
            Some(d) => pb_int64(&mut dim, 1, *d),
            None => pb_str(&mut dim, 2, &format!("d{i}")),
        }
        pb_bytes(&mut shape, 1, &dim);
    }
    let mut tt = Vec::new();
    pb_int64(&mut tt, 1, 1);
    pb_bytes(&mut tt, 2, &shape);
    let mut tp = Vec::new();
    pb_bytes(&mut tp, 1, &tt);
    let mut vi = Vec::new();
    pb_str(&mut vi, 1, name);
    pb_bytes(&mut vi, 2, &tp);
    vi
}

fn pb_node(
    inputs: &[&str],
    outputs: &[&str],
    name: &str,
    op_type: &str,
    attrs: &[Vec<u8>],
) -> Vec<u8> {
    let mut node = Vec::new();
    for inp in inputs {
        pb_str(&mut node, 1, inp);
    }
    for out in outputs {
        pb_str(&mut node, 2, out);
    }
    pb_str(&mut node, 3, name);
    pb_str(&mut node, 4, op_type);
    for a in attrs {
        pb_bytes(&mut node, 5, a);
    }
    node
}

fn pb_model(graph: &[u8], opset_version: i64) -> Vec<u8> {
    let mut opset = Vec::new();
    pb_str(&mut opset, 1, "");
    pb_int64(&mut opset, 2, opset_version);
    let mut model = Vec::new();
    pb_int64(&mut model, 1, 7);
    pb_bytes(&mut model, 7, graph);
    pb_bytes(&mut model, 8, &opset);
    model
}

fn clean_manifest(id: &str, bytes: &[u8]) -> OnnxModelManifest {
    OnnxModelManifest {
        id: id.to_string(),
        name: format!("Regression {id}"),
        version: "1.0.0".to_string(),
        license: "Apache License 2.0".to_string(),
        spdx_id: "Apache-2.0".to_string(),
        commercial_safe: true,
        expected_sha256: Some(hash_bytes_sha256(bytes)),
        size_mb: 0.01,
        tasks: vec!["nuclei_segmentation_fluo".to_string()],
        training_datasets: vec!["Broad BBBC038v1 (CC0)".to_string()],
        citation: "Pixelogy Regression Suite".to_string(),
        source_url: "https://example.org/models/regression.onnx".to_string(),
        notes: Some("Synthetic ONNX regression graph".to_string()),
    }
}

/// Build an NHWC-input / NHWC-output strided `grid=(2,2)` StarDist 2D ONNX graph with 32 rays:
///   input [1, H, W, 1] -> Transpose NCHW -> Conv(stride=2, 1x1) -> Sigmoid -> prob_nchw [1, 1, H/2, W/2]
///   -> Conv(1x1, 32 rays with asymmetric ray 0) -> dist_nchw [1, 32, H/2, W/2]
///   -> Transpose both outputs back to NHWC: prob [1, H/2, W/2, 1], dist [1, H/2, W/2, 32]!
fn build_nhwc_strided_stardist_32ray_onnx() -> Vec<u8> {
    let n_rays = 32usize;
    let w_prob = pb_tensor_f32("w_prob", &[1, 1, 1, 1], &[12.0]);
    let b_prob = pb_tensor_f32("b_prob", &[1], &[-6.0]);
    let mut w_dist_vals = vec![4.0f32; n_rays];
    w_dist_vals[0] = 7.0; // Distinct ray-0 length to verify NHWC->NCHW ray layout integrity
    let w_dist = pb_tensor_f32("w_dist", &[n_rays as i64, 1, 1, 1], &w_dist_vals);
    let b_dist = pb_tensor_f32("b_dist", &[n_rays as i64], &vec![0.5f32; n_rays]);

    let to_nchw = pb_node(
        &["input"],
        &["x_nchw"],
        "to_nchw",
        "Transpose",
        &[pb_attr_ints("perm", &[0, 3, 1, 2])],
    );
    let conv_prob = pb_node(
        &["x_nchw", "w_prob", "b_prob"],
        &["prob_logits"],
        "conv_prob",
        "Conv",
        &[
            pb_attr_ints("kernel_shape", &[1, 1]),
            pb_attr_ints("strides", &[2, 2]),
        ],
    );
    let sig_prob = pb_node(&["prob_logits"], &["prob_nchw"], "sig_prob", "Sigmoid", &[]);
    let conv_dist = pb_node(
        &["prob_nchw", "w_dist", "b_dist"],
        &["dist_nchw"],
        "conv_dist",
        "Conv",
        &[pb_attr_ints("kernel_shape", &[1, 1])],
    );
    let prob_nhwc = pb_node(
        &["prob_nchw"],
        &["prob"],
        "prob_to_nhwc",
        "Transpose",
        &[pb_attr_ints("perm", &[0, 2, 3, 1])],
    );
    let dist_nhwc = pb_node(
        &["dist_nchw"],
        &["dist"],
        "dist_to_nhwc",
        "Transpose",
        &[pb_attr_ints("perm", &[0, 2, 3, 1])],
    );

    let mut graph = Vec::new();
    for n in [
        &to_nchw, &conv_prob, &sig_prob, &conv_dist, &prob_nhwc, &dist_nhwc,
    ] {
        pb_bytes(&mut graph, 1, n);
    }
    pb_str(&mut graph, 2, "stardist_nhwc_grid2x2_32ray");
    for init in [&w_prob, &b_prob, &w_dist, &b_dist] {
        pb_bytes(&mut graph, 5, init);
    }
    pb_bytes(
        &mut graph,
        11,
        &pb_value_info_f32_opt("input", &[Some(1), None, None, Some(1)]),
    );
    pb_bytes(
        &mut graph,
        12,
        &pb_value_info_f32_opt("prob", &[Some(1), None, None, Some(1)]),
    );
    pb_bytes(
        &mut graph,
        12,
        &pb_value_info_f32_opt("dist", &[Some(1), None, None, Some(32)]),
    );
    pb_model(&graph, 13)
}

/// Build an NCHW StarDist graph tuned for [0, 1] normalized inputs (background ~0 -> prob ~0.002,
/// nucleus ~1 -> prob ~0.998; raw 8-bit/16-bit background > 1 would explode to prob=1.0 everywhere).
fn build_normalized_stardist_nchw_onnx() -> Vec<u8> {
    let n_rays = 8usize;
    let w_prob = pb_tensor_f32("w_prob", &[1, 1, 1, 1], &[12.0]);
    let b_prob = pb_tensor_f32("b_prob", &[1], &[-6.0]);
    let w_dist = pb_tensor_f32("w_dist", &[n_rays as i64, 1, 1, 1], &vec![3.5f32; n_rays]);
    let b_dist = pb_tensor_f32("b_dist", &[n_rays as i64], &vec![0.5f32; n_rays]);

    let conv_prob = pb_node(
        &["input", "w_prob", "b_prob"],
        &["prob_logits"],
        "conv_prob",
        "Conv",
        &[pb_attr_ints("kernel_shape", &[1, 1])],
    );
    let sig_prob = pb_node(&["prob_logits"], &["prob"], "sig_prob", "Sigmoid", &[]);
    let conv_dist = pb_node(
        &["prob", "w_dist", "b_dist"],
        &["dist"],
        "conv_dist",
        "Conv",
        &[pb_attr_ints("kernel_shape", &[1, 1])],
    );

    let mut graph = Vec::new();
    pb_bytes(&mut graph, 1, &conv_prob);
    pb_bytes(&mut graph, 1, &sig_prob);
    pb_bytes(&mut graph, 1, &conv_dist);
    pb_str(&mut graph, 2, "stardist_norm_nchw");
    for init in [&w_prob, &b_prob, &w_dist, &b_dist] {
        pb_bytes(&mut graph, 5, init);
    }
    pb_bytes(
        &mut graph,
        11,
        &pb_value_info_f32_opt("input", &[Some(1), Some(1), None, None]),
    );
    pb_bytes(
        &mut graph,
        12,
        &pb_value_info_f32_opt("prob", &[Some(1), Some(1), None, None]),
    );
    pb_bytes(
        &mut graph,
        12,
        &pb_value_info_f32_opt("dist", &[Some(1), Some(8), None, None]),
    );
    pb_model(&graph, 13)
}

// ---------------------------------------------------------------------------
// 1. ONNX Runtime Guards (0-input, 0-output, malformed opset, OOM bombs)
// ---------------------------------------------------------------------------

#[test]
fn onnx_guards_oom_zero_input_zero_output_and_malformed_opset() {
    // Valid minimal graph bytes for shape bomb tests
    let model = build_normalized_stardist_nchw_onnx();
    let manifest = clean_manifest("oom-guard-test", &model);

    // 1. Spatial OOM bomb (> MAX_ONNX_TARGET_PIXELS) rejected cleanly before tract
    let err_hw = run_onnx_f32_nchw(&model, &manifest, &[], [1, 1, 10_000, 10_000])
        .expect_err("spatial pixel bomb must be rejected");
    assert!(
        err_hw.to_string().contains("exceeds maximum"),
        "unexpected error: {err_hw}"
    );
    assert_eq!(MAX_ONNX_TARGET_PIXELS, 64_000_000);

    // 2. Batch * channel bomb (n * c > 64) rejected cleanly before tract
    let err_nc = run_onnx_f32_nchw(
        &model,
        &manifest,
        &[],
        [1, MAX_ONNX_BATCH_CHANNELS + 1, 4, 4],
    )
    .expect_err("n*c > 64 must be rejected");
    assert!(
        err_nc.to_string().contains("exceeds maximum"),
        "unexpected error: {err_nc}"
    );

    // 3. 0-input ONNX graph (Constant-only) must return clean Err without panicking
    let c_tensor = pb_tensor_f32("", &[1, 1], &[1.0]);
    let c_node = pb_node(
        &[],
        &["out"],
        "const_only",
        "Constant",
        &[pb_attr_tensor("value", &c_tensor)],
    );
    let mut g_zero_in = Vec::new();
    pb_bytes(&mut g_zero_in, 1, &c_node);
    pb_str(&mut g_zero_in, 2, "zero_input_graph");
    pb_bytes(
        &mut g_zero_in,
        12,
        &pb_value_info_f32_opt("out", &[Some(1), Some(1)]),
    );
    let zero_in_bytes = pb_model(&g_zero_in, 13);
    let zero_in_manifest = clean_manifest("zero-input-onnx", &zero_in_bytes);
    let err_0in = run_onnx_f32_nchw(&zero_in_bytes, &zero_in_manifest, &[0.0; 16], [1, 1, 4, 4])
        .expect_err("0-input ONNX graph must return Err without panic");
    assert!(
        err_0in.to_string().contains("exactly 1 input tensor"),
        "unexpected error: {err_0in}"
    );

    // 4. 0-output ONNX graph must return clean Err without panicking
    let mut g_zero_out = Vec::new();
    pb_str(&mut g_zero_out, 2, "zero_output_graph");
    pb_bytes(
        &mut g_zero_out,
        11,
        &pb_value_info_f32_opt("input", &[Some(1), Some(1), Some(4), Some(4)]),
    );
    let zero_out_bytes = pb_model(&g_zero_out, 13);
    let zero_out_manifest = clean_manifest("zero-output-onnx", &zero_out_bytes);
    let err_0out = run_onnx_f32_nchw(
        &zero_out_bytes,
        &zero_out_manifest,
        &[0.0; 16],
        [1, 1, 4, 4],
    )
    .expect_err("0-output ONNX graph must return Err without panic");
    assert!(
        err_0out.to_string().contains("0 output tensors")
            || err_0out.to_string().contains("parse ONNX"),
        "unexpected error: {err_0out}"
    );

    // 5. Malformed opset / corrupt protobuf must return clean Err without panicking
    let bad_opset = pb_model(&g_zero_in, -99999);
    let bad_opset_manifest = clean_manifest("bad-opset-onnx", &bad_opset);
    assert!(run_onnx_f32_nchw(&bad_opset, &bad_opset_manifest, &[0.0; 16], [1, 1, 4, 4]).is_err());

    let corrupt = b"\x08\xff\xff\xff\xff\xff\xff\xff\xff\xff\x01\x3a\x05corrupt";
    let corrupt_manifest = clean_manifest("corrupt-onnx", corrupt);
    assert!(run_onnx_f32_nchw(corrupt, &corrupt_manifest, &[0.0; 16], [1, 1, 4, 4]).is_err());
}

// ---------------------------------------------------------------------------
// 2. ONNX End-to-End Tensor Contracts, Percentile Norm, InstanSeg, Seam Stitch & Firewall
// ---------------------------------------------------------------------------

#[test]
fn stardist_nhwc_strided_grid2x2_and_32x32_nhwc_contract() {
    let model = build_nhwc_strided_stardist_32ray_onnx();
    let manifest = clean_manifest("stardist-nhwc-grid2", &model);

    // 64x64 input -> stride-2 output is [1, 32, 32, 1] (prob) and [1, 32, 32, 32] (dist NHWC!)
    // Previously [1, 32, 32, 32] was misclassified as NCHW, scrambling all 32 rays!
    let (h64, w64) = (64usize, 64usize);
    let mut img64 = vec![0.0f32; h64 * w64];
    img64[24 * w64 + 30] = 1.0; // grid cell (12, 15) -> full-res center (24, 30)
    let out64 = run_stardist_2d_onnx(
        &model,
        &manifest,
        &img64,
        [1, 1, h64, w64],
        &StarDist2DParams {
            prob_thresh: 0.7,
            min_area_px: 10,
            ..StarDist2DParams::default()
        },
    )
    .expect("64x64 NHWC grid=(2,2) StarDist must succeed");
    assert_eq!(out64.segmentation.height, 64);
    assert_eq!(out64.segmentation.width, 64);
    assert_eq!(out64.segmentation.n_rays, 32);
    assert_eq!(out64.segmentation.object_count, 1);
    let inst = &out64.segmentation.instances[0];
    assert!((inst.center_y - 24.0).abs() < 1e-6);
    assert!((inst.center_x - 30.0).abs() < 1e-6);
    // Ray 0 (angle 0 -> +x) must have the distinct longer length (~7.5 vs ~4.5 for ray 16)
    let r0 = inst.polygon[0][0] - inst.center_x;
    let r16 = inst.center_x - inst.polygon[16][0];
    assert!(
        r0 > r16 + 2.0,
        "NHWC [1, 32, 32, 32] dist tensor must transpose cleanly: r0={r0:.2}, r16={r16:.2}"
    );

    // Non-16-aligned 50x50 input -> auto-padded to 64x64 -> 32x32 NHWC -> cropped to 25x25 NHWC -> 50x50!
    let (h50, w50) = (50usize, 50usize);
    let mut img50 = vec![0.0f32; h50 * w50];
    img50[20 * w50 + 26] = 1.0;
    let out50 = run_stardist_2d_onnx(
        &model,
        &manifest,
        &img50,
        [1, 1, h50, w50],
        &StarDist2DParams {
            prob_thresh: 0.7,
            min_area_px: 10,
            ..StarDist2DParams::default()
        },
    )
    .expect("50x50 padded NHWC grid=(2,2) StarDist must succeed");
    assert_eq!(out50.segmentation.height, 50);
    assert_eq!(out50.segmentation.width, 50);
    assert_eq!(out50.segmentation.object_count, 1);
    assert!((out50.segmentation.instances[0].center_y - 20.0).abs() < 1e-6);
    assert!((out50.segmentation.instances[0].center_x - 26.0).abs() < 1e-6);
}

#[test]
fn onnx_percentile_normalization_prevents_8bit_and_16bit_fp_explosion() {
    let model = build_normalized_stardist_nchw_onnx();
    let manifest = clean_manifest("stardist-norm-test", &model);
    let (h, w) = (32usize, 32usize);

    // Raw 8-bit image: background = 20, single Gaussian-peaked nucleus centered at (16, 16) peaking at 220
    let mut raw8 = vec![20.0f32; h * w];
    for y in 0..h {
        for x in 0..w {
            let d2 = ((y as f64) - 16.0).powi(2) + ((x as f64) - 16.0).powi(2);
            let peak = 200.0 * det_exp(-d2 / 2.5);
            raw8[y * w + x] = (20.0 + peak) as f32;
        }
    }

    // Proof of BEFORE hazard: raw unnormalized 8-bit fed directly to `run_onnx_f32_nchw`
    // saturates prob=1.0 everywhere (massive false-positive explosion across background!)
    let raw_exec = run_onnx_f32_nchw(&model, &manifest, &raw8, [1, 1, h, w]).unwrap();
    let raw_decoded = decode_stardist_2d(
        &raw_exec.outputs[0].data,
        &raw_exec.outputs[1].data,
        h,
        w,
        8,
        &StarDist2DParams {
            prob_thresh: 0.7,
            min_area_px: 10,
            ..StarDist2DParams::default()
        },
    )
    .unwrap();
    assert!(
        raw_decoded.object_count >= 10,
        "unnormalized 8-bit baseline should trigger FP explosion, got {}",
        raw_decoded.object_count
    );

    // AFTER fix: `run_stardist_2d_onnx` auto-normalizes via `normalize_percentile_channel` -> exact 1 nucleus!
    let out8 = run_stardist_2d_onnx(
        &model,
        &manifest,
        &raw8,
        [1, 1, h, w],
        &StarDist2DParams {
            prob_thresh: 0.7,
            min_area_px: 10,
            ..StarDist2DParams::default()
        },
    )
    .expect("8-bit StarDist inference");
    assert_eq!(
        out8.segmentation.object_count, 1,
        "raw 8-bit image must normalize cleanly without FP explosion"
    );

    // Raw 16-bit image: background = 500, single bright Gaussian nucleus peaking at 45000
    let raw16: Vec<f32> = raw8
        .iter()
        .map(|&v| 500.0 + (v - 20.0) * (44500.0 / 200.0))
        .collect();
    let out16 = run_stardist_2d_onnx(
        &model,
        &manifest,
        &raw16,
        [1, 1, h, w],
        &StarDist2DParams {
            prob_thresh: 0.7,
            min_area_px: 10,
            ..StarDist2DParams::default()
        },
    )
    .expect("16-bit StarDist inference");
    assert_eq!(
        out16.segmentation.object_count, 1,
        "raw 16-bit image must normalize cleanly without FP explosion"
    );

    // Ultra-sparse spot plane (< 0.1% foreground) must NOT collapse to all zeros
    let mut sparse = vec![100.0f32; 4096];
    sparse[2000] = 5000.0;
    let norm_sparse = normalize_percentile_channel(&sparse, 0.1, 99.9).unwrap();
    assert!((norm_sparse[2000] - 1.0).abs() < 1e-5);
    assert!(norm_sparse[0].abs() < 1e-5);

    let multi = normalize_nchw_percentile(
        &[10.0, 20.0, 30.0, 40.0, 100.0, 200.0, 300.0, 400.0],
        [1, 2, 2, 2],
        0.0,
        100.0,
    )
    .unwrap();
    assert_eq!(multi.len(), 8);
    assert!((multi[0] - 0.0).abs() < 1e-5 && (multi[3] - 1.0).abs() < 1e-5);
    assert!((multi[4] - 0.0).abs() < 1e-5 && (multi[7] - 1.0).abs() < 1e-5);
}

#[test]
fn instanseg_peak_nms_scale_radius_and_dual_head_contiguous_ids() {
    let (h, w) = (32usize, 32usize);
    let hw = h * w;

    // 1. Two noisy 3x3 peaks 2 px apart inside the SAME cell must collapse via peak NMS to 1 object!
    let mut seed = vec![0.0f32; hw];
    let mut oy = vec![100.0f32; hw];
    let mut ox = vec![100.0f32; hw];
    let sigma = vec![1.5f32; hw];
    for y in 9..=15 {
        for x in 9..=17 {
            oy[y * w + x] = 12.0 - (y as f32);
            ox[y * w + x] = 13.0 - (x as f32);
        }
    }
    seed[12 * w + 12] = 0.95;
    seed[12 * w + 14] = 0.88; // 2 px away, same cell basin!
                              // Stray noisy pixel 18 px away pointing to (12, 13): scale-aware radius (4*1.5 = 6 px) must NOT grab it!
    oy[12 * w + 30] = 0.0;
    ox[12 * w + 30] = -17.0;

    let res = decode_instanseg_2d(
        &seed,
        &oy,
        &ox,
        &sigma,
        h,
        w,
        &InstanSeg2DParams {
            seed_threshold: 0.5,
            cluster_threshold: 0.5,
            min_area_px: 4,
            max_cluster_radius_px: 32,
            ..InstanSeg2DParams::default()
        },
    )
    .unwrap();
    assert_eq!(res.object_count, 1, "noisy twin peaks must merge via NMS");
    assert_eq!(res.labels[12 * w + 30], 0);

    // 2. Dual-head contiguous IDs with unpaired nuclei AND unpaired cells:
    //    3 nuclei at x=5 (unpaired), x=15 (paired), x=26 (unpaired)
    //    2 cells at x=15 (paired with nucleus at x=15) and x=26? No, x=15 (paired) & y=26,x=5 (unpaired)!
    let mut n_seed = vec![0.0f32; hw];
    let mut n_oy = vec![100.0f32; hw];
    let mut n_ox = vec![100.0f32; hw];
    let mut c_seed = vec![0.0f32; hw];
    let mut c_oy = vec![100.0f32; hw];
    let mut c_ox = vec![100.0f32; hw];
    let sig = vec![1.5f32; hw];

    let paint_blob = |s: &mut [f32],
                      by: &mut [f32],
                      bx: &mut [f32],
                      cy: usize,
                      cx: usize,
                      r: usize,
                      score: f32| {
        s[cy * w + cx] = score;
        for y in cy.saturating_sub(r)..=(cy + r).min(h - 1) {
            for x in cx.saturating_sub(r)..=(cx + r).min(w - 1) {
                by[y * w + x] = (cy as f32) - (y as f32);
                bx[y * w + x] = (cx as f32) - (x as f32);
            }
        }
    };
    // Nuclei: #1 at (6, 5) [score 0.99, UNPAIRED], #2 at (6, 15) [score 0.90, PAIRED], #3 at (6, 25) [score 0.80, UNPAIRED]
    paint_blob(&mut n_seed, &mut n_oy, &mut n_ox, 6, 5, 2, 0.99);
    paint_blob(&mut n_seed, &mut n_oy, &mut n_ox, 6, 15, 2, 0.90);
    paint_blob(&mut n_seed, &mut n_oy, &mut n_ox, 6, 25, 2, 0.80);
    // Cells: one paired at (6, 15) [score 0.85], one unpaired at (24, 15) [score 0.96]
    paint_blob(&mut c_seed, &mut c_oy, &mut c_ox, 6, 15, 3, 0.85);
    paint_blob(&mut c_seed, &mut c_oy, &mut c_ox, 24, 15, 3, 0.96);

    let dual = decode_instanseg_2d_dual_head(
        &n_seed,
        &n_oy,
        &n_ox,
        &sig,
        &c_seed,
        &c_oy,
        &c_ox,
        &sig,
        h,
        w,
        &InstanSeg2DParams::default(),
    )
    .unwrap();
    assert_eq!(dual.object_count, 3);
    assert_eq!(dual.cell_object_count, Some(2));
    let cell_labels = dual.cell_labels.as_ref().unwrap();
    let nuc_ids: BTreeSet<u32> = dual.labels.iter().copied().filter(|&v| v > 0).collect();
    let cell_ids: BTreeSet<u32> = cell_labels.iter().copied().filter(|&v| v > 0).collect();
    assert_eq!(
        nuc_ids,
        BTreeSet::from([1, 2, 3]),
        "nuclei IDs must be strictly contiguous 1..=3"
    );
    assert_eq!(
        cell_ids,
        BTreeSet::from([1, 2]),
        "cell IDs must be strictly contiguous 1..=2 (no gap from unpaired nuclei!)"
    );
    // Paired biological object at (6, 15) must have IDENTICAL ID (1) in both masks!
    assert_eq!(dual.labels[6 * w + 15], 1);
    assert_eq!(cell_labels[6 * w + 15], 1);
}

#[test]
fn stitch_tile_instances_anti_guillotine_and_border_clipped_merge() {
    let (h, w) = (64usize, 96usize);
    let tiles = plan_overlap_tiles(h, w, 64, 32).unwrap();
    assert_eq!(tiles.len(), 2); // Tile 0: x in [0..64) core [0..48), Tile 1: x in [32..96) core [48..96)

    let mut lbl0 = vec![0u32; tiles[0].height * tiles[0].width];
    let mut lbl1 = vec![0u32; tiles[1].height * tiles[1].width];

    // Cell A at (y=20, x=45, radius=8 -> x in [37..53]) crosses seam x=48.
    // Tile 0 sees the complete cell; Tile 1 MISSED it completely!
    for y in 0..h {
        for x in 0..w {
            let d2 = ((y as f64) - 20.0).powi(2) + ((x as f64) - 45.0).powi(2);
            if d2 <= 64.0 && x < tiles[0].x0 + tiles[0].width {
                lbl0[y * tiles[0].width + (x - tiles[0].x0)] = 1;
            }
        }
    }

    // Cell B at (y=46, x=44, radius=9 -> x in [35..53]) crosses seam x=48.
    // Tile 0 detects full cell; Tile 1 only detects a small border-clipped right cap x in [48..53]
    // whose overlap IoU with Tile 0 in [32..64) is ~0.22 < 0.30, yet containment is 1.0!
    for y in 0..h {
        for x in 0..w {
            let d2 = ((y as f64) - 46.0).powi(2) + ((x as f64) - 44.0).powi(2);
            if d2 <= 81.0 {
                if x < tiles[0].x0 + tiles[0].width {
                    lbl0[y * tiles[0].width + (x - tiles[0].x0)] = 2;
                }
                if x >= 48 && x >= tiles[1].x0 {
                    lbl1[y * tiles[1].width + (x - tiles[1].x0)] = 7;
                }
            }
        }
    }

    let stitched = stitch_tile_instances(
        h,
        w,
        &[
            TileInstanceLabels {
                tile: tiles[0].clone(),
                labels: lbl0,
            },
            TileInstanceLabels {
                tile: tiles[1].clone(),
                labels: lbl1,
            },
        ],
        0.30,
    )
    .unwrap();

    assert_eq!(
        stitched.object_count, 2,
        "seam cells must neither be duplicated nor dropped"
    );
    // Cell A must NOT be guillotined at x=48: pixels at x=45 and x=51 must share the same label!
    let a_left = stitched.labels[20 * w + 45];
    let a_right = stitched.labels[20 * w + 51];
    assert!(
        a_left > 0 && a_left == a_right,
        "Cell A was guillotined at seam!"
    );

    // Cell B's border-clipped cap must merge with Cell B's body into 1 label!
    let b_left = stitched.labels[46 * w + 42];
    let b_right = stitched.labels[46 * w + 51];
    assert!(
        b_left > 0 && b_left == b_right,
        "Cell B was duplicated across seam!"
    );
    assert_ne!(a_left, b_left);
}

#[test]
fn manifest_firewall_blocks_placeholders_and_cyrillic_greek_homoglyphs() {
    let dummy = build_normalized_stardist_nchw_onnx();
    let base = clean_manifest("homoglyph-test", &dummy);
    assert!(validate_model_manifest(&base).valid);

    for bad_ds in [
        "VERIFY_UPSTREAM_PROVENANCE_BEFORE_USE (replace with verified commercial-safe permissive training datasets)",
        "TODO",
        "TBD",
        "placeholder dataset",
        "<insert_dataset_here>",
        "unverified_weights",
        "N/A",
    ] {
        let mut m = base.clone();
        m.training_datasets = vec![bad_ds.to_string()];
        assert!(
            !validate_model_manifest(&m).valid,
            "placeholder dataset '{bad_ds}' must be rejected"
        );
    }

    for bad_sha in ["0".repeat(64), "f".repeat(64)] {
        let mut m = base.clone();
        m.expected_sha256 = Some(bad_sha.clone());
        assert!(
            !validate_model_manifest(&m).valid,
            "dummy sentinel SHA '{bad_sha}' must be rejected"
        );
    }

    // Cyrillic & Greek confusable homoglyph spoofs
    for spoof in [
        "C\u{0435}llpose",               // Cyrillic е
        "G\u{0420}L-3.0",                // Cyrillic Р
        "\u{0422}issueNet",              // Cyrillic Т
        "\u{0421}\u{0421}-BY-N\u{0421}", // Cyrillic С
        "P\u{0430}nNuke",                // Cyrillic а
        "M\u{043E}NuSeg",                // Cyrillic о
        "LIVE\u{0421}\u{0435}ll",        // Cyrillic С, е
        "Cellp\u{03BF}se",               // Greek ο
        "G\u{03A1}L-3.0",                // Greek Ρ
    ] {
        let mut m = base.clone();
        m.notes = Some(format!("Derived from {spoof}"));
        assert!(
            !validate_model_manifest(&m).valid,
            "homoglyph spoof '{spoof}' must be blocked"
        );
    }
}

#[test]
fn microsam_nan_box_prompt_and_stardist_min_area_prefilter() {
    // 1. micro-SAM NaN / Inf box_prompt rejected
    let logits = vec![2.0f32; 16];
    let nan_box = MicroSamParams {
        box_prompt: Some(MicroSamBoxPrompt {
            x0: f64::NAN,
            y0: 0.0,
            x1: 10.0,
            y1: 10.0,
        }),
        ..MicroSamParams::default()
    };
    assert!(decode_microsam_mask(&logits, 4, 4, 16, 16, Some(0.9), &nan_box).is_err());

    let inf_box = MicroSamParams {
        box_prompt: Some(MicroSamBoxPrompt {
            x0: 0.0,
            y0: 0.0,
            x1: f64::INFINITY,
            y1: 10.0,
        }),
        ..MicroSamParams::default()
    };
    assert!(decode_microsam_mask(&logits, 4, 4, 16, 16, Some(0.9), &inf_box).is_err());

    // 2. StarDist min_area_px pre-filtering before max_instances & NMS:
    //    With max_instances=1 and min_area_px=20, a higher-prob (0.99) tiny spike (r=0.8)
    //    must be discarded BEFORE consuming the sole max_instances slot so the real nucleus
    //    (prob=0.85, r=4.0) survives!
    let (h, w, n_rays) = (32usize, 32usize, 16usize);
    let mut prob = vec![0.0f32; h * w];
    let mut dist = vec![0.0f32; n_rays * h * w];
    prob[8 * w + 8] = 0.99;
    prob[18 * w + 18] = 0.85;
    for k in 0..n_rays {
        dist[k * h * w + 8 * w + 8] = 0.8;
        dist[k * h * w + 18 * w + 18] = 4.0;
    }
    let res = decode_stardist_2d(
        &prob,
        &dist,
        h,
        w,
        n_rays,
        &StarDist2DParams {
            prob_thresh: 0.5,
            min_area_px: 20,
            max_instances: 1,
            ..StarDist2DParams::default()
        },
    )
    .unwrap();
    assert_eq!(res.object_count, 1);
    assert!((res.instances[0].center_x - 18.0).abs() < 1e-6);
}

// ---------------------------------------------------------------------------
// 3. Embeddings & Attention-MIL Regressions
// ---------------------------------------------------------------------------

#[test]
fn embeddings_similar_tissue_discriminative_nan_hotpixel_beer_lambert_oob_pca() {
    // 1. Subtle pale brightfield tissue (mimicking HER2 0-negative slide) must NOT saturate at 1.000
    let (w, h) = (128usize, 128usize);
    let mut r = vec![242.0_f64; w * h];
    let mut g = vec![238.0_f64; w * h];
    let mut b = vec![244.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if x < 48 {
                // Slightly more hematoxylin-rich subtle gland region
                let tex = if (x + y) % 3 == 0 { 12.0 } else { 0.0 };
                r[idx] = 225.0 - tex;
                g[idx] = 215.0 - tex;
                b[idx] = 235.0;
            } else {
                // Pale faintly pink stroma
                r[idx] = 240.0;
                g[idx] = 226.0;
                b[idx] = 234.0;
            }
        }
    }
    let grid = extract_patch_embeddings(&[&r, &g, &b], w, h, 16, true, None).unwrap();
    let sim = find_similar_tissue(&grid, &[(16.0, 32.0)], &[(96.0, 64.0)], 16).unwrap();
    assert!(
        sim.high_similarity_fraction > 0.15 && sim.high_similarity_fraction < 0.70,
        "high_similarity_fraction must be discriminative, got {:.4}",
        sim.high_similarity_fraction
    );
    assert!(sim.top_matches.iter().all(|m| m.x_px < 48));

    // Also test externally provided uncentered positive-orthant grid passed directly to find_similar_tissue
    let ext_grid = PatchEmbeddingGrid {
        image_width: 32,
        image_height: 16,
        channels: 1,
        patch_size: 16,
        grid_cols: 2,
        grid_rows: 1,
        embedding_dim: 4,
        tissue_patch_count: 2,
        modality: "external".into(),
        patches: vec![
            PatchEmbeddingRecord {
                patch_index: 0,
                grid_x: 0,
                grid_y: 0,
                x_px: 0,
                y_px: 0,
                width_px: 16,
                height_px: 16,
                is_tissue: true,
                embedding: vec![0.99, 0.98, 0.97, 0.96],
            },
            PatchEmbeddingRecord {
                patch_index: 1,
                grid_x: 1,
                grid_y: 0,
                x_px: 16,
                y_px: 0,
                width_px: 16,
                height_px: 16,
                is_tissue: true,
                embedding: vec![0.96, 0.97, 0.98, 0.99],
            },
        ],
    };
    let ext_sim = find_similar_tissue(&ext_grid, &[(4.0, 4.0)], &[], 2).unwrap();
    assert!(
        ext_sim.high_similarity_fraction < 0.99,
        "mean-centered similar tissue must not saturate at 1.0 on anisotropic positive-orthant grids"
    );

    // 2. Out-of-bounds query points must error (never silently clamp to corner!)
    assert!(find_similar_tissue(&grid, &[(9999.0, 9999.0)], &[], 4).is_err());
    assert!(find_similar_tissue(&grid, &[(w as f64, 0.0)], &[], 4).is_err());
    assert!(find_similar_tissue(&grid, &[(4.0, 4.0)], &[(9999.0, 10.0)], 4).is_err());

    // 3. NaN/Inf pixel injection must never poison the grid
    let mut r_nan = r.clone();
    r_nan[0] = f64::NAN;
    r_nan[17] = f64::INFINITY;
    r_nan[500] = f64::NEG_INFINITY;
    let nan_grid = extract_patch_embeddings(&[&r_nan, &g, &b], w, h, 16, true, None).unwrap();
    assert!(nan_grid.validate().is_ok());

    // 4. 1-hot-pixel fluorescence must NOT wipe out the tissue mask!
    let mut fluo = vec![10.0_f64; 64 * 64];
    for y in 0..64 {
        for x in 0..32 {
            fluo[y * 64 + x] = 800.0;
        }
    }
    fluo[63 * 64 + 63] = 65535.0; // Single hot camera pixel
    let fluo_grid = extract_patch_embeddings(&[&fluo], 64, 64, 8, false, None).unwrap();
    assert!(
        fluo_grid.tissue_patch_count >= 32,
        "1 hot pixel must not wipe out 32 real fluorescence tissue patches, got {}",
        fluo_grid.tissue_patch_count
    );

    // 5. Inverse Beer-Lambert stain deconvolution on pure Eosin vs pure Hematoxylin
    //    Pure Eosin RGB = 255 * exp(-[0.072, 0.990, 0.105]) = [237.3, 94.8, 229.6]
    let e_r = vec![255.0 * det_exp(-0.072); 16 * 16];
    let e_g = vec![255.0 * det_exp(-0.990); 16 * 16];
    let e_b = vec![255.0 * det_exp(-0.105); 16 * 16];
    let eosin_grid = extract_patch_embeddings(&[&e_r, &e_g, &e_b], 16, 16, 16, true, None).unwrap();
    let emb = &eosin_grid.patches[0].embedding;
    let hema_feat = emb[24];
    let eosin_feat = emb[25];
    assert!(
        eosin_feat > 0.05 && hema_feat < 0.05 * eosin_feat,
        "pure Eosin must deconvolve with near-zero Hematoxylin bleed-through: hema={hema_feat}, eosin={eosin_feat}"
    );

    // 6. Rank-1 embedding grid must NOT stretch floating-point noise across G/B PCA RGB channels
    let rank1_grid = PatchEmbeddingGrid {
        image_width: 32,
        image_height: 32,
        channels: 1,
        patch_size: 16,
        grid_cols: 2,
        grid_rows: 2,
        embedding_dim: 4,
        tissue_patch_count: 4,
        modality: "rank1".into(),
        patches: vec![
            PatchEmbeddingRecord {
                patch_index: 0,
                grid_x: 0,
                grid_y: 0,
                x_px: 0,
                y_px: 0,
                width_px: 16,
                height_px: 16,
                is_tissue: true,
                embedding: vec![-1.0, 0.0, 0.0, 0.0],
            },
            PatchEmbeddingRecord {
                patch_index: 1,
                grid_x: 1,
                grid_y: 0,
                x_px: 16,
                y_px: 0,
                width_px: 16,
                height_px: 16,
                is_tissue: true,
                embedding: vec![-0.3, 0.0, 0.0, 0.0],
            },
            PatchEmbeddingRecord {
                patch_index: 2,
                grid_x: 0,
                grid_y: 1,
                x_px: 0,
                y_px: 16,
                width_px: 16,
                height_px: 16,
                is_tissue: true,
                embedding: vec![0.4, 0.0, 0.0, 0.0],
            },
            PatchEmbeddingRecord {
                patch_index: 3,
                grid_x: 1,
                grid_y: 1,
                x_px: 16,
                y_px: 16,
                width_px: 16,
                height_px: 16,
                is_tissue: true,
                embedding: vec![1.0, 0.0, 0.0, 0.0],
            },
        ],
    };
    let pca = compute_embedding_pca_rgb(&rank1_grid, 42).unwrap();
    assert!(pca.explained_variance_ratio[0] > 0.99);
    assert_eq!(pca.explained_variance_ratio[1], 0.0);
    assert_eq!(pca.explained_variance_ratio[2], 0.0);
    for p in 0..4 {
        assert_eq!(
            pca.rgb_bytes[p * 3 + 1],
            128,
            "degenerate PC2 must stay constant 128"
        );
        assert_eq!(
            pca.rgb_bytes[p * 3 + 2],
            128,
            "degenerate PC3 must stay constant 128"
        );
    }
}

#[test]
fn attention_mil_nan_lr_guard_and_stratified_kfold_cv() {
    // 25 slides with ALL class-1 slides placed at indices 0, 5, 10, 15, 20 (worst case for unstratified `s % 5`)
    let mut bags = Vec::new();
    for s in 0..25usize {
        let is_pos = s % 5 == 0;
        let mut patches = vec![vec![0.0_f32, 0.9, 0.1, 0.0]; 3];
        patches.push(if is_pos {
            vec![0.98_f32, 0.02, 0.0, 0.0]
        } else {
            vec![0.02_f32, 0.96, 0.02, 0.0]
        });
        bags.push(SlideEmbeddingBag {
            slide_id: format!("slide_{s:02}"),
            label: usize::from(is_pos),
            patch_embeddings: patches,
        });
    }

    // NaN / non-positive learning_rate and NaN / negative l2_reg must fail cleanly
    for bad_cfg in [
        AttentionMilConfig {
            learning_rate: f64::NAN,
            ..AttentionMilConfig::default()
        },
        AttentionMilConfig {
            learning_rate: 0.0,
            ..AttentionMilConfig::default()
        },
        AttentionMilConfig {
            l2_reg: f64::NAN,
            ..AttentionMilConfig::default()
        },
        AttentionMilConfig {
            l2_reg: -0.01,
            ..AttentionMilConfig::default()
        },
    ] {
        assert!(train_attention_mil(&bags, &bad_cfg).is_err());
    }

    // Stratified 5-fold CV must evaluate ALL 25 slides across both classes (not skip fold 0!)
    let rep = train_attention_mil(&bags, &AttentionMilConfig::default()).unwrap();
    let total_cv: usize = rep.cv_confusion_matrix.iter().flat_map(|r| r.iter()).sum();
    assert_eq!(total_cv, 25, "stratified CV must evaluate all 25 slides");
    let pos_eval: usize = rep.cv_confusion_matrix[1].iter().sum();
    assert_eq!(pos_eval, 5, "all 5 positive slides must be evaluated in CV");
    assert!(rep.cv_balanced_accuracy.unwrap() >= 0.85);
}

// ---------------------------------------------------------------------------
// 4. Pixel Classifier Regressions
// ---------------------------------------------------------------------------

#[test]
fn pixel_classifier_streaming_exposure_dedup_validate_and_small_sigma_std() {
    // 1. LocalStdDev at sigma < 0.35 must be non-zero on textured/ramp data and 0 on constant data
    let (w, h) = (16usize, 16usize);
    let mut ramp = vec![0.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            ramp[y * w + x] = (x as f64) * 10.0 + (y as f64) * 5.0;
        }
    }
    let small_cfg = FeatureConfig {
        sigmas: vec![0.05, 0.25],
        include_raw: false,
        include_sobel: false,
        include_gaussian: false,
        include_gradient: false,
        include_log: false,
        include_hessian: false,
        include_local_std: true,
    };
    let stack_ramp = extract_features(&[&ramp], w, h, &small_cfg).unwrap();
    assert_eq!(stack_ramp.num_features(), 2);
    for (f, plane) in stack_ramp.planes.iter().enumerate() {
        assert!(
            plane[8 * w + 8] > 1e-3,
            "LocalStdDev at sigma < 0.35 must not collapse to zero (plane {f} got {})",
            plane[8 * w + 8]
        );
    }
    let constant = vec![42.0_f64; w * h];
    let stack_const = extract_features(&[&constant], w, h, &small_cfg).unwrap();
    assert!(stack_const
        .planes
        .iter()
        .all(|p| p.iter().all(|&v| v == 0.0)));

    // 2. Duplicate (x, y) brush samples must be deduplicated BEFORE OOB splits
    let mut rng = deterministic_rng(123);
    let noise: Vec<f64> = (0..32 * 32).map(|_| next_normal_f64(&mut rng)).collect();
    let mut dup_samples = Vec::new();
    for x in 0..10 {
        // Repeat each exact pixel 10 times
        for _ in 0..10 {
            dup_samples.push(BrushSample {
                x,
                y: 2,
                class_id: 1,
            });
            dup_samples.push(BrushSample {
                x,
                y: 20,
                class_id: 2,
            });
        }
    }
    let trained_dup = train_pixel_classifier_from_samples(
        &[&noise],
        32,
        32,
        &dup_samples,
        &PixelClassifierParams {
            num_trees: 20,
            ..PixelClassifierParams::default()
        },
    )
    .unwrap();
    assert_eq!(
        trained_dup.diagnostics.total_train_samples, 20,
        "200 duplicated samples covering 20 unique pixels must deduplicate to 20"
    );

    // 3. Multi-tile (> 256x256) streaming training & prediction + brightfield exposure / bit-depth invariance
    let (bw, bh) = (280usize, 280usize); // crosses 256x256 tile boundary!
    let bn = bw * bh;
    let mut r8 = vec![0.0_f64; bn];
    let mut g8 = vec![0.0_f64; bn];
    let mut b8 = vec![0.0_f64; bn];
    let mut gt = vec![1u8; bn];
    let mut mask = vec![0u8; bn];
    let mut brng = deterministic_rng(777);
    for y in 0..bh {
        for x in 0..bw {
            let idx = y * bw + x;
            let is_nuclei = x >= 140;
            gt[idx] = if is_nuclei { 2 } else { 1 };
            let n0 = 2.0 * next_normal_f64(&mut brng);
            if is_nuclei {
                r8[idx] = (115.0 + n0).clamp(1.0, 255.0);
                g8[idx] = (80.0 + n0).clamp(1.0, 255.0);
                b8[idx] = (170.0 + n0).clamp(1.0, 255.0);
            } else {
                r8[idx] = (238.0 + n0).clamp(1.0, 255.0);
                g8[idx] = (234.0 + n0).clamp(1.0, 255.0);
                b8[idx] = (240.0 + n0).clamp(1.0, 255.0);
            }
            if (20..30).contains(&y) && (20..60).contains(&x) {
                mask[idx] = 1;
            } else if (20..30).contains(&y) && (200..240).contains(&x) {
                mask[idx] = 2;
            }
        }
    }
    let bf_params = PixelClassifierParams {
        features: FeatureConfig {
            sigmas: vec![1.0],
            ..FeatureConfig::default()
        },
        num_trees: 16,
        seed: 42,
        ..PixelClassifierParams::default()
    };
    let trained_bf = train_pixel_classifier_from_mask(&[&r8, &g8, &b8], bw, bh, &mask, &bf_params)
        .expect("streaming multi-tile brightfield training");
    assert!(trained_bf.model.channel_norms[0].white_point_p99.is_some());

    // Predict on 0.65x dimmer brightfield exposure tile AND 16-bit rescaled (x257) tile!
    let r_dim: Vec<f64> = r8.iter().map(|&v| v * 0.65).collect();
    let g_dim: Vec<f64> = g8.iter().map(|&v| v * 0.65).collect();
    let b_dim: Vec<f64> = b8.iter().map(|&v| v * 0.65).collect();
    let pred_dim =
        predict_pixel_classifier(&trained_bf.model, &[&r_dim, &g_dim, &b_dim], bw, bh).unwrap();
    let acc_dim = pred_dim
        .class_map
        .iter()
        .zip(gt.iter())
        .filter(|(&p, &t)| p == t)
        .count() as f64
        / (bn as f64);
    assert!(
        acc_dim >= 0.98,
        "brightfield 0.65x exposure shift must stay accurate, got {acc_dim:.4}"
    );

    let r16: Vec<f64> = r8.iter().map(|&v| v * 257.0).collect();
    let g16: Vec<f64> = g8.iter().map(|&v| v * 257.0).collect();
    let b16: Vec<f64> = b8.iter().map(|&v| v * 257.0).collect();
    let pred_16 = predict_pixel_classifier(&trained_bf.model, &[&r16, &g16, &b16], bw, bh).unwrap();
    let acc_16 = pred_16
        .class_map
        .iter()
        .zip(gt.iter())
        .filter(|(&p, &t)| p == t)
        .count() as f64
        / (bn as f64);
    assert!(
        acc_16 >= 0.98,
        "brightfield 8-bit -> 16-bit scaling must stay accurate, got {acc_16:.4}"
    );

    // Explicit helper cancels exposure shift algebraically
    let n_base = normalize_brightfield_tile_channels(&[&r8, &g8, &b8]).unwrap();
    let n_dim = normalize_brightfield_tile_channels(&[&r_dim, &g_dim, &b_dim]).unwrap();
    for c in 0..3 {
        let max_diff = n_base[c]
            .iter()
            .zip(n_dim[c].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_diff < 1e-9, "exposure normalization diff {max_diff}");
    }

    // 4. Hardened TrainedPixelClassifier::validate catches tampered descriptors / std_dev / num_trees / leaf sum
    let mut bad_std = trained_bf.model.clone();
    bad_std.channel_norms[0].std_dev = -1.0;
    assert!(bad_std.validate().is_err());

    let mut bad_trees = trained_bf.model.clone();
    bad_trees.num_trees += 1;
    assert!(bad_trees.validate().is_err());

    let mut bad_desc = trained_bf.model.clone();
    bad_desc.feature_descriptors.swap(0, 1);
    assert!(bad_desc.validate().is_err());

    // Confirm streaming prediction matches single-pass train_and_predict bit-for-bit on a 32x32 image
    let mut img32 = vec![0.0_f64; 32 * 32];
    let mut m32 = vec![0u8; 32 * 32];
    for y in 0..32 {
        for x in 0..32 {
            img32[y * 32 + x] =
                50.0 + 40.0 * det_sin(TAU * (x as f64) / 8.0) * det_cos(TAU * (y as f64) / 8.0);
            if y < 6 && x < 12 {
                m32[y * 32 + x] = 1;
            } else if y > 25 && x > 20 {
                m32[y * 32 + x] = 2;
            }
        }
    }
    let tap = train_and_predict_from_mask(&[&img32], 32, 32, &m32, &bf_params).unwrap();
    let streamed = predict_pixel_classifier(&tap.model, &[&img32], 32, 32).unwrap();
    assert_eq!(tap.prediction, streamed);
}

// ---------------------------------------------------------------------------
// 5. Provenance & DAG Regressions
// ---------------------------------------------------------------------------

#[test]
fn provenance_zero_copy_calibration_delimiter_and_merkle_forgery() {
    // 1. Zero-copy bytemuck::cast_slice produces exact canonical LE bytes for all PixelBuffer variants
    for buf in [
        PixelBuffer::U8(vec![1, 2, 255]),
        PixelBuffer::U16(vec![0, 258, 65535]),
        PixelBuffer::I16(vec![-32768, -1, 0, 12345]),
        PixelBuffer::F32(vec![-1.5, 0.0, 3.25, 1e6]),
    ] {
        let p = hash_pixel_buffer(&buf);
        let expected_le = buf.to_le_bytes();
        assert_eq!(p.sha256, hash_bytes_sha256(&expected_le));
        assert_eq!(p.byte_len, expected_le.len());
    }

    // 2. Calibration & effective_bit_depth tampering MUST invalidate hash_decoded_image
    let make_img = |size_x: Option<f64>, bit_depth: u8| DecodedImage {
        format: DetectedFormat::OmeTiff,
        name: "cal_test".into(),
        size_x: 4,
        size_y: 4,
        size_z: 1,
        size_c: 1,
        size_t: 1,
        dimension_order: "XYCZT".into(),
        source_pixel_type: PixelType::U16,
        effective_bit_depth: bit_depth,
        calibration: PhysicalCalibration {
            size_x,
            size_y: size_x,
            size_z: None,
            unit: "um".into(),
            time_increment_s: None,
            source: "ome_xml".into(),
        },
        channels: Vec::new(),
        pyramid_levels: Vec::new(),
        planes: vec![ImagePlane {
            c: 0,
            z: 0,
            t: 0,
            width: 4,
            height: 4,
            samples_per_pixel: 1,
            source_pixel_type: PixelType::U16,
            effective_bit_depth: bit_depth,
            pixels: PixelBuffer::U16((0..16).collect()),
            label: None,
        }],
        linearization_applied: None,
        metadata: BTreeMap::new(),
        embedded_rois: Vec::new(),
    };
    let img_base = make_img(Some(0.5), 12);
    let prov_base = hash_decoded_image(&img_base);
    assert!(verify_decoded_image(&img_base, &prov_base));

    let img_tampered_cal = make_img(Some(5.0), 12);
    assert!(
        !verify_decoded_image(&img_tampered_cal, &prov_base),
        "tampering physical calibration must invalidate provenance seal"
    );
    let img_tampered_bd = make_img(Some(0.5), 16);
    assert!(
        !verify_decoded_image(&img_tampered_bd, &prov_base),
        "tampering effective_bit_depth must invalidate provenance seal"
    );

    // 3. Manifest delimiter collision immunity (`\t` and `\n` embedded in chunk path)
    let e_a = ChunkEntry::from_bytes("a", b"alpha");
    let e_b = ChunkEntry::from_bytes("b", b"beta");
    let m_two = compute_chunk_merkle_root(&[e_a.clone(), e_b.clone()]);
    let injected_path = format!("a\t{}\t{}\t{}\nb", e_a.byte_len, e_a.sha256, e_a.blake3);
    let e_injected = ChunkEntry {
        path: injected_path,
        byte_len: e_b.byte_len,
        sha256: e_b.sha256.clone(),
        blake3: e_b.blake3.clone(),
    };
    let m_one = compute_chunk_merkle_root(&[e_injected]);
    assert_ne!(
        m_two.canonical_manifest_sha256, m_one.canonical_manifest_sha256,
        "embedded tab/newline in chunk path must not collide with two-entry manifest"
    );
    assert_ne!(m_two.merkle_root_blake3, m_one.merkle_root_blake3);

    // 4. Merkle proof forgery rejection: 3-leaf tree [A, B, C] must reject forged 2-leaf proof for C!
    let c0 = ChunkEntry::from_bytes("0/a", b"alpha");
    let c1 = ChunkEntry::from_bytes("0/b", b"beta");
    let c2 = ChunkEntry::from_bytes("0/c", b"gamma");
    let m3 = compute_chunk_merkle_root(&[c0, c1, c2]);
    let real_c2 = compute_chunk_inclusion_proof(&m3.entries, "0/c").unwrap();
    assert!(verify_chunk_inclusion_proof(
        &real_c2,
        &m3.merkle_root_blake3
    ));

    // Forge a proof claiming total_leaves=2, leaf_index=1 using the exact same sibling hash!
    let forged_2leaf = ChunkInclusionProof {
        entry: real_c2.entry.clone(),
        leaf_index: 1,
        total_leaves: 2,
        siblings: real_c2.siblings.clone(),
    };
    assert!(
        !verify_chunk_inclusion_proof(&forged_2leaf, &m3.merkle_root_blake3),
        "forged 2-leaf proof against 3-leaf Merkle root must be rejected"
    );

    // Also test 6-leaf tree rejecting forged 4-leaf proof for leaf index 4 -> claimed index 2!
    let entries6: Vec<ChunkEntry> = (0..6)
        .map(|i| ChunkEntry::from_bytes(format!("0/{i}"), format!("chunk-{i}").as_bytes()))
        .collect();
    let m6 = compute_chunk_merkle_root(&entries6);
    let real_4 = compute_chunk_inclusion_proof(&m6.entries, "0/4").unwrap();
    assert!(verify_chunk_inclusion_proof(
        &real_4,
        &m6.merkle_root_blake3
    ));
    let forged_4leaf = ChunkInclusionProof {
        entry: real_4.entry.clone(),
        leaf_index: 2,
        total_leaves: 4,
        siblings: real_4.siblings.clone(),
    };
    assert!(
        !verify_chunk_inclusion_proof(&forged_4leaf, &m6.merkle_root_blake3),
        "forged 4-leaf proof against 6-leaf Merkle root must be rejected"
    );
    // Invalid hex sibling or root rejected cleanly
    assert!(!verify_chunk_inclusion_proof(&real_4, "not-valid-hex"));
    let mut bad_sib = real_4.clone();
    bad_sib.siblings.push(MerkleSibling {
        hash_hex: "00".repeat(32),
        is_right: true,
    });
    assert!(!verify_chunk_inclusion_proof(
        &bad_sib,
        &m6.merkle_root_blake3
    ));
}

#[test]
fn dag_rejects_empty_ids_bad_contrast_gamma_and_allows_acquire_timestamp() {
    // 1. Token-bounded retouch filter: benign scientific names must NEVER be falsely flagged
    for benign in [
        "acquire.timestamp",
        "metadata.timestamp_utc",
        "frame.time_stamp",
        "camera.TimeStamp",
        "mcmc.burnin",
        "mcmc.burn_in",
    ] {
        assert!(
            !is_forbidden_retouch_op(benign),
            "legitimate op '{benign}' must NOT be falsely flagged as forbidden retouching"
        );
    }
    for bad in [
        "stamp",
        "photoshop.stamp",
        "clone_stamp",
        "Photoshop::CloneStamp",
        "rubberStamp",
        "burn",
        "retouch.burn",
        "dodgeBurn",
        "burn_tool",
        "dodge",
        "dodge_tool",
    ] {
        assert!(
            is_forbidden_retouch_op(bad),
            "retouch op '{bad}' MUST be blocked"
        );
    }

    // Valid pipeline using `acquire.timestamp` passes validation cleanly
    let raw = vec![RawAssetId("raw_01".into())];
    let q_ok = QuantDag {
        nodes: vec![QuantNode {
            id: QuantNodeId("q_ts".into()),
            op: QuantOp::Custom("acquire.timestamp".into()),
            inputs: vec![QuantInputRef::RawAsset {
                asset_id: RawAssetId("raw_01".into()),
                channel: 0,
            }],
            params: serde_json::json!({}),
        }],
    };
    assert!(validate_pipeline(&raw, &q_ok, &DisplayDag::default(), &[]).is_ok());

    // 2. Empty / whitespace IDs rejected across raw, quant, display group, display node, and edges
    assert!(matches!(
        validate_pipeline(
            &[RawAssetId("   ".into())],
            &QuantDag::default(),
            &DisplayDag::default(),
            &[]
        ),
        Err(EngineError::DagFirewallViolation(_))
    ));
    let q_empty_id = QuantDag {
        nodes: vec![QuantNode {
            id: QuantNodeId("".into()),
            op: QuantOp::ThresholdAuto,
            inputs: vec![],
            params: serde_json::Value::Null,
        }],
    };
    assert!(matches!(
        validate_pipeline(&raw, &q_empty_id, &DisplayDag::default(), &[]),
        Err(EngineError::DagFirewallViolation(_))
    ));
    let d_empty_group = DisplayDag {
        display_groups: vec![DisplayGroup {
            group_id: " \t ".into(),
            locked_contrast: true,
            channel_settings: BTreeMap::new(),
        }],
        nodes: vec![],
    };
    assert!(matches!(
        validate_pipeline(&raw, &QuantDag::default(), &d_empty_group, &[]),
        Err(EngineError::DagFirewallViolation(_))
    ));
    assert!(matches!(
        validate_pipeline(
            &raw,
            &QuantDag::default(),
            &DisplayDag::default(),
            &[PipelineEdge {
                from: " ".into(),
                to: "raw_01".into(),
            }],
        ),
        Err(EngineError::DagFirewallViolation(_))
    ));

    // 3. Invalid DisplayChannelSetting (`min >= max`, `gamma <= 0`, `NaN`) rejected
    for bad_setting in [
        DisplayChannelSetting {
            min: 100.0,
            max: 100.0,
            gamma: 1.0,
            invert: false,
            lut: "gray".into(),
        },
        DisplayChannelSetting {
            min: 500.0,
            max: 100.0,
            gamma: 1.0,
            invert: false,
            lut: "gray".into(),
        },
        DisplayChannelSetting {
            min: 0.0,
            max: 100.0,
            gamma: 0.0,
            invert: false,
            lut: "gray".into(),
        },
        DisplayChannelSetting {
            min: 0.0,
            max: 100.0,
            gamma: -1.5,
            invert: false,
            lut: "gray".into(),
        },
        DisplayChannelSetting {
            min: f64::NAN,
            max: 100.0,
            gamma: 1.0,
            invert: false,
            lut: "gray".into(),
        },
    ] {
        let mut settings = BTreeMap::new();
        settings.insert(0, bad_setting);
        let d_bad = DisplayDag {
            display_groups: vec![DisplayGroup {
                group_id: "g_bad".into(),
                locked_contrast: true,
                channel_settings: settings,
            }],
            nodes: vec![],
        };
        assert!(matches!(
            validate_pipeline(&raw, &QuantDag::default(), &d_bad, &[]),
            Err(EngineError::DagFirewallViolation(_))
        ));
    }

    // 4. Invalid DisplayNode params (`min >= max` or `gamma <= 0`) rejected
    for bad_params in [
        serde_json::json!({ "min": 200, "max": 200 }),
        serde_json::json!({ "min": 500, "max": 100 }),
        serde_json::json!({ "gamma": 0.0 }),
        serde_json::json!({ "gamma": -2.2 }),
    ] {
        let d_bad_node = DisplayDag {
            display_groups: vec![],
            nodes: vec![DisplayNode {
                id: DisplayNodeId("d_bad".into()),
                op: DisplayOp::LinearWindowLut,
                inputs: vec![DisplayInputRef::RawAsset {
                    asset_id: RawAssetId("raw_01".into()),
                    channel: 0,
                }],
                display_group: None,
                params: bad_params,
            }],
        };
        assert!(matches!(
            validate_pipeline(&raw, &QuantDag::default(), &d_bad_node, &[]),
            Err(EngineError::DagFirewallViolation(_))
        ));
    }
}
