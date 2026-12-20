//! End-to-end real ONNX execution tests (pure-Rust `tract-onnx` + StarDist 2D & micro-SAM
//! decoders + overlap-tile stitching + mandatory SPDX & SHA-256 firewall).
//!
//! ZERO large weights are committed to git: minimal valid ONNX opset-13 binary protobuf
//! (`ModelProto`) graphs are synthesized directly in memory and executed live.

use pixelogy_engine::onnx::{
    decode_microsam_mask, decode_stardist_2d, plan_overlap_tiles, run_microsam_onnx,
    run_onnx_f32_nchw, run_stardist_2d_onnx, stitch_tile_instances, validate_model_manifest,
    verify_model_manifest_and_bytes, MicroSamBoxPrompt, MicroSamParams, MicroSamPointPrompt,
    OnnxModelManifest, StarDist2DParams, TileInstanceLabels,
};
use pixelogy_engine::provenance::hash_bytes_sha256;

// ---------------------------------------------------------------------------
// Minimal Pure-Rust ONNX Protobuf (`ModelProto`, Opset 13) Wire Encoder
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
        pb_int64(&mut attr, 8, v); // ints = tag 8
    }
    pb_int64(&mut attr, 20, 7); // AttributeType::INTS = 7
    attr
}

fn pb_attr_tensor(name: &str, tensor_proto: &[u8]) -> Vec<u8> {
    let mut attr = Vec::new();
    pb_str(&mut attr, 1, name);
    pb_bytes(&mut attr, 5, tensor_proto); // t
    pb_int64(&mut attr, 20, 4); // AttributeType::TENSOR = 4
    attr
}

fn pb_tensor_f32(name: &str, dims: &[i64], values: &[f32]) -> Vec<u8> {
    let mut t = Vec::new();
    for &d in dims {
        pb_int64(&mut t, 1, d); // dims
    }
    pb_int64(&mut t, 2, 1); // data_type = FLOAT (1)
    let mut raw = Vec::with_capacity(values.len() * 4);
    for &v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    if !name.is_empty() {
        pb_str(&mut t, 8, name); // name
    }
    pb_bytes(&mut t, 9, &raw); // raw_data
    t
}

fn pb_value_info_f32(name: &str, dims: &[i64]) -> Vec<u8> {
    let mut shape = Vec::new();
    for &d in dims {
        let mut dim = Vec::new();
        pb_int64(&mut dim, 1, d); // dim_value
        pb_bytes(&mut shape, 1, &dim);
    }
    let mut tensor_type = Vec::new();
    pb_int64(&mut tensor_type, 1, 1); // elem_type = FLOAT
    pb_bytes(&mut tensor_type, 2, &shape);

    let mut type_proto = Vec::new();
    pb_bytes(&mut type_proto, 1, &tensor_type);

    let mut vi = Vec::new();
    pb_str(&mut vi, 1, name);
    pb_bytes(&mut vi, 2, &type_proto);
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
    pb_int64(&mut model, 1, 7); // ir_version = 7
    pb_bytes(&mut model, 7, graph);
    pb_bytes(&mut model, 8, &opset);
    model
}

/// Build a real ONNX opset-13 StarDist 2D graph:
///   input [1, 1, 24, 24]
///     -> Conv(3x3 smoothing, pad=1) -> Sigmoid -> prob [1, 1, 24, 24]
///     -> Conv(1x1, 8 rays, scale=3.5, bias=0.5) -> dist [1, 8, 24, 24]
fn build_synthetic_stardist_onnx(height: i64, width: i64, n_rays: usize) -> Vec<u8> {
    let w_prob = pb_tensor_f32(
        "w_prob",
        &[1, 1, 3, 3],
        &[
            0.05, 0.10, 0.05, //
            0.10, 0.40, 0.10, //
            0.05, 0.10, 0.05,
        ],
    );
    let b_prob = pb_tensor_f32("b_prob", &[1], &[0.0]);
    let w_dist = pb_tensor_f32("w_dist", &[n_rays as i64, 1, 1, 1], &vec![3.5f32; n_rays]);
    let b_dist = pb_tensor_f32("b_dist", &[n_rays as i64], &vec![0.5f32; n_rays]);

    let conv_prob = pb_node(
        &["input", "w_prob", "b_prob"],
        &["prob_logits"],
        "conv_prob",
        "Conv",
        &[
            pb_attr_ints("kernel_shape", &[3, 3]),
            pb_attr_ints("pads", &[1, 1, 1, 1]),
        ],
    );
    let sigmoid_prob = pb_node(&["prob_logits"], &["prob"], "sigmoid_prob", "Sigmoid", &[]);
    let conv_dist = pb_node(
        &["prob", "w_dist", "b_dist"],
        &["dist"],
        "conv_dist",
        "Conv",
        &[pb_attr_ints("kernel_shape", &[1, 1])],
    );

    let mut graph = Vec::new();
    pb_bytes(&mut graph, 1, &conv_prob);
    pb_bytes(&mut graph, 1, &sigmoid_prob);
    pb_bytes(&mut graph, 1, &conv_dist);
    pb_str(&mut graph, 2, "stardist_2d_synthetic");
    pb_bytes(&mut graph, 5, &w_prob);
    pb_bytes(&mut graph, 5, &b_prob);
    pb_bytes(&mut graph, 5, &w_dist);
    pb_bytes(&mut graph, 5, &b_dist);
    pb_bytes(
        &mut graph,
        11,
        &pb_value_info_f32("input", &[1, 1, height, width]),
    );
    pb_bytes(
        &mut graph,
        12,
        &pb_value_info_f32("prob", &[1, 1, height, width]),
    );
    pb_bytes(
        &mut graph,
        12,
        &pb_value_info_f32("dist", &[1, n_rays as i64, height, width]),
    );

    pb_model(&graph, 13)
}

/// Build a real ONNX opset-13 micro-SAM decoder graph:
///   input [1, 1, 16, 16]
///     -> Conv(2x2 avg pool, stride=2) -> Add(bias) -> mask_logits [1, 1, 8, 8]
///     -> Constant -> iou_predictions [1, 1] = [0.93]
fn build_synthetic_microsam_onnx() -> Vec<u8> {
    let w_down = pb_tensor_f32("w_down", &[1, 1, 2, 2], &[0.25, 0.25, 0.25, 0.25]);
    let b_down = pb_tensor_f32("b_down", &[1], &[0.0]);
    let add_bias = pb_tensor_f32("add_bias", &[1, 1, 1, 1], &[0.0]);
    let iou_const_tensor = pb_tensor_f32("", &[1, 1], &[0.93]);

    let conv_down = pb_node(
        &["input", "w_down", "b_down"],
        &["pooled_logits"],
        "conv_down",
        "Conv",
        &[
            pb_attr_ints("kernel_shape", &[2, 2]),
            pb_attr_ints("strides", &[2, 2]),
        ],
    );
    let add_node = pb_node(
        &["pooled_logits", "add_bias"],
        &["mask_logits"],
        "add_bias_node",
        "Add",
        &[],
    );
    let iou_node = pb_node(
        &[],
        &["iou_predictions"],
        "iou_const_node",
        "Constant",
        &[pb_attr_tensor("value", &iou_const_tensor)],
    );

    let mut graph = Vec::new();
    pb_bytes(&mut graph, 1, &conv_down);
    pb_bytes(&mut graph, 1, &add_node);
    pb_bytes(&mut graph, 1, &iou_node);
    pb_str(&mut graph, 2, "microsam_decoder_synthetic");
    pb_bytes(&mut graph, 5, &w_down);
    pb_bytes(&mut graph, 5, &b_down);
    pb_bytes(&mut graph, 5, &add_bias);
    pb_bytes(&mut graph, 11, &pb_value_info_f32("input", &[1, 1, 16, 16]));
    pb_bytes(
        &mut graph,
        12,
        &pb_value_info_f32("mask_logits", &[1, 1, 8, 8]),
    );
    pb_bytes(
        &mut graph,
        12,
        &pb_value_info_f32("iou_predictions", &[1, 1]),
    );

    pb_model(&graph, 13)
}

fn permissive_manifest(id: &str, spdx: &str, bytes: &[u8]) -> OnnxModelManifest {
    OnnxModelManifest {
        id: id.to_string(),
        name: format!("Synthetic {id}"),
        version: "1.0.0".to_string(),
        license: format!("{spdx} License"),
        spdx_id: spdx.to_string(),
        commercial_safe: true,
        expected_sha256: Some(hash_bytes_sha256(bytes)),
        size_mb: 0.01,
        tasks: vec!["nuclei_segmentation_fluo".to_string()],
        training_datasets: vec!["Broad BBBC038v1 (CC0)".to_string()],
        citation: "Pixelogy Synthetic ONNX Test".to_string(),
        source_url: "https://example.org/models/synthetic.onnx".to_string(),
        notes: Some("Clean-room synthetic ONNX graph".to_string()),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn end_to_end_tract_onnx_stardist_2d_execution_and_decoding() {
    let h = 24usize;
    let w = 24usize;
    let n_rays = 8usize;
    let model_bytes = build_synthetic_stardist_onnx(h as i64, w as i64, n_rays);
    let manifest = permissive_manifest("stardist-2d-synthetic", "BSD-3-Clause", &model_bytes);

    // Synthesize two well-separated fluorescent nuclei at (7, 7) and (17, 16).
    let mut img = vec![-5.0f32; h * w];
    for &(cy, cx) in &[(7.0f64, 7.0f64), (16.0f64, 17.0f64)] {
        for y in 0..h {
            for x in 0..w {
                let d2 = ((x as f64) - cx).powi(2) + ((y as f64) - cy).powi(2);
                if d2 <= 9.0 {
                    let val = (8.0 - 0.8 * d2) as f32;
                    img[y * w + x] = img[y * w + x].max(val);
                }
            }
        }
    }

    let params = StarDist2DParams {
        prob_thresh: 0.75,
        nms_thresh: 0.35,
        min_area_px: 10,
        ..StarDist2DParams::default()
    };

    let out1 = run_stardist_2d_onnx(&model_bytes, &manifest, &img, [1, 1, h, w], &params)
        .expect("StarDist ONNX inference must succeed");
    let out2 = run_stardist_2d_onnx(&model_bytes, &manifest, &img, [1, 1, h, w], &params)
        .expect("Repeated inference must succeed");

    // Bit-identical determinism across runs.
    assert_eq!(out1, out2);
    assert_eq!(out1.verified.model_id, "stardist-2d-synthetic");
    assert_eq!(out1.verified.spdx_id, "BSD-3-Clause");
    assert_eq!(out1.segmentation.object_count, 2);
    assert_eq!(out1.segmentation.n_rays, n_rays);
    assert_eq!(out1.segmentation.labels.len(), h * w);

    // Verify both synthetic nuclei centroids, areas, polygons, and probabilities.
    let mut found_first = false;
    let mut found_second = false;
    for inst in &out1.segmentation.instances {
        assert_eq!(inst.polygon.len(), n_rays);
        assert!(inst.prob > 0.85, "expected high prob, got {}", inst.prob);
        assert!(
            inst.area_px >= 25 && inst.area_px <= 65,
            "unexpected area {}",
            inst.area_px
        );
        if (inst.centroid_x - 7.0).abs() < 1.0 && (inst.centroid_y - 7.0).abs() < 1.0 {
            found_first = true;
        }
        if (inst.centroid_x - 17.0).abs() < 1.0 && (inst.centroid_y - 16.0).abs() < 1.0 {
            found_second = true;
        }
    }
    assert!(
        found_first && found_second,
        "missing expected nuclei: {:?}",
        out1.segmentation.instances
    );
}

#[test]
fn end_to_end_tract_onnx_microsam_with_point_and_box_prompts() {
    let model_bytes = build_synthetic_microsam_onnx();
    let manifest = permissive_manifest("microsam-synthetic", "MIT", &model_bytes);

    // Build 16x16 input with TWO distinct positive logit regions:
    // Left cell: x in [2..6), y in [4..12)
    // Right cell: x in [10..14), y in [4..12)
    let mut input = vec![-4.0f32; 16 * 16];
    for y in 4..12 {
        for x in 2..6 {
            input[y * 16 + x] = 4.0;
        }
        for x in 10..14 {
            input[y * 16 + x] = 4.0;
        }
    }

    // 1. Positive point prompt on left cell (target upsampled to 32x32 -> left x in [4..12), y in [8..24)).
    let left_params = MicroSamParams {
        points: vec![MicroSamPointPrompt {
            x: 8.0,
            y: 16.0,
            positive: true,
        }],
        ..MicroSamParams::default()
    };
    let left_out = run_microsam_onnx(
        &model_bytes,
        &manifest,
        &input,
        [1, 1, 16, 16],
        32,
        32,
        &left_params,
    )
    .expect("micro-SAM left point prompt inference must succeed");
    assert_eq!(left_out.segmentation.object_count, 1);
    assert!((left_out.segmentation.iou_confidence - 0.93).abs() < 1e-4);
    assert!(
        left_out.segmentation.centroid_x < 14.0,
        "expected left centroid, got {}",
        left_out.segmentation.centroid_x
    );
    assert!(left_out.segmentation.area_px >= 60);

    // 2. Box prompt isolating right cell only.
    let right_box_params = MicroSamParams {
        box_prompt: Some(MicroSamBoxPrompt {
            x0: 16.0,
            y0: 4.0,
            x1: 31.0,
            y1: 28.0,
        }),
        ..MicroSamParams::default()
    };
    let right_out = run_microsam_onnx(
        &model_bytes,
        &manifest,
        &input,
        [1, 1, 16, 16],
        32,
        32,
        &right_box_params,
    )
    .expect("micro-SAM box prompt inference must succeed");
    assert_eq!(right_out.segmentation.object_count, 1);
    assert!(
        right_out.segmentation.centroid_x > 18.0,
        "expected right centroid, got {}",
        right_out.segmentation.centroid_x
    );

    // 3. Negative point prompt on right cell excludes right cell and preserves left cell.
    let neg_params = MicroSamParams {
        points: vec![MicroSamPointPrompt {
            x: 24.0,
            y: 16.0,
            positive: false,
        }],
        ..MicroSamParams::default()
    };
    let neg_out = run_microsam_onnx(
        &model_bytes,
        &manifest,
        &input,
        [1, 1, 16, 16],
        32,
        32,
        &neg_params,
    )
    .expect("micro-SAM negative prompt inference must succeed");
    assert_eq!(neg_out.segmentation.object_count, 1);
    assert!(neg_out.segmentation.centroid_x < 14.0);
}

#[test]
fn enforces_sha256_mismatch_and_spdx_license_firewall_before_execution() {
    let model_bytes = build_synthetic_microsam_onnx();
    let base = permissive_manifest("firewall-test-model", "Apache-2.0", &model_bytes);

    // Valid bytes + manifest passes verification.
    let verified = verify_model_manifest_and_bytes(&base, &model_bytes).expect("valid");
    assert_eq!(
        Some(verified.sha256.as_str()),
        base.expected_sha256.as_deref()
    );

    // 1-bit tamper MUST fail SHA-256 verification before ONNX execution.
    let mut tampered = model_bytes.clone();
    tampered[model_bytes.len() / 2] ^= 0x01;
    let err = run_onnx_f32_nchw(&tampered, &base, &vec![0.0f32; 256], [1, 1, 16, 16])
        .expect_err("tampered ONNX bytes must be rejected");
    assert!(
        err.to_string().contains("SHA-256"),
        "unexpected error: {err}"
    );

    // Forbidden SPDX licenses & restricted datasets MUST all be hard-rejected.
    let mut blocked_cases: Vec<(&str, OnnxModelManifest)> = Vec::new();
    let mut push_case = |label: &'static str, mutator: fn(&mut OnnxModelManifest)| {
        let mut m = base.clone();
        mutator(&mut m);
        blocked_cases.push((label, m));
    };

    push_case("GPL-3.0", |m| {
        m.spdx_id = "GPL-3.0-only".into();
        m.license = "GNU General Public License v3.0".into();
    });
    push_case("LGPL-2.1", |m| {
        m.spdx_id = "LGPL-2.1-only".into();
        m.license = "LGPL 2.1".into();
    });
    push_case("AGPL-3.0", |m| {
        m.spdx_id = "AGPL-3.0-or-later".into();
        m.license = "AGPL 3.0".into();
    });
    push_case("CC-BY-NC-4.0", |m| {
        m.spdx_id = "CC-BY-NC-4.0".into();
        m.license = "Creative Commons Attribution Non-Commercial 4.0".into();
    });
    push_case("Commons Clause", |m| {
        m.license = "Apache-2.0 with Commons Clause".into();
    });
    push_case("TissueNet", |m| {
        m.training_datasets = vec!["TissueNet v1.1".into()];
    });
    push_case("MoNuSeg", |m| {
        m.training_datasets = vec!["MoNuSeg 2018".into()];
    });
    push_case("PanNuke", |m| {
        m.notes = Some("Fine-tuned on PanNuke".into());
    });
    push_case("LIVECell", |m| {
        m.training_datasets = vec!["LIVECell phase contrast".into()];
    });
    push_case("commercial_safe=false", |m| {
        m.commercial_safe = false;
    });
    push_case("http URL", |m| {
        m.source_url = "http://insecure.example.org/model.onnx".into();
    });
    push_case("path traversal ID", |m| {
        m.id = "../escape".into();
    });

    for (label, manifest) in blocked_cases {
        let rep = validate_model_manifest(&manifest);
        assert!(!rep.valid, "Expected {label} manifest to be rejected");
        assert!(
            run_onnx_f32_nchw(&model_bytes, &manifest, &vec![0.0f32; 256], [1, 1, 16, 16]).is_err(),
            "Expected {label} execution to be blocked"
        );
    }
}

#[test]
fn stardist_2d_polygon_iou_nms_suppresses_duplicates_and_keeps_adjacent_objects() {
    let h = 32usize;
    let w = 32usize;
    let n_rays = 16usize;
    let mut prob = vec![0.0f32; h * w];
    let mut dist = vec![0.0f32; n_rays * h * w];

    // Place a strong candidate at (10, 10) radius 4.5, a nearly overlapping duplicate at (11, 10)
    // radius 4.5 (lower prob -> MUST be suppressed by polygon-IoU NMS), and a distinct neighbor
    // at (21, 10) radius 4.5 (MUST be kept).
    let set_cand = |prob: &mut [f32], dist: &mut [f32], y: usize, x: usize, p: f32, r: f32| {
        prob[y * w + x] = p;
        for k in 0..n_rays {
            dist[k * h * w + y * w + x] = r;
        }
    };
    set_cand(&mut prob, &mut dist, 10, 10, 0.95, 4.5);
    set_cand(&mut prob, &mut dist, 10, 11, 0.80, 4.5);
    set_cand(&mut prob, &mut dist, 10, 21, 0.90, 4.5);

    let res = decode_stardist_2d(&prob, &dist, h, w, n_rays, &StarDist2DParams::default())
        .expect("decode_stardist_2d");
    assert_eq!(res.object_count, 2);
    assert_eq!(res.instances[0].id, 1);
    assert_eq!(res.instances[1].id, 2);
    assert!((res.instances[0].center_x - 10.0).abs() < 1e-6);
    assert!((res.instances[1].center_x - 21.0).abs() < 1e-6);
}

#[test]
fn microsam_bilinear_upsampling_and_empty_mask_edge_case() {
    let logits = vec![-2.0f32; 4 * 4];
    let res = decode_microsam_mask(&logits, 4, 4, 16, 16, Some(0.9), &MicroSamParams::default())
        .expect("empty micro-SAM mask");
    assert_eq!(res.object_count, 0);
    assert_eq!(res.area_px, 0);
    assert_eq!(res.bbox, None);
    assert_eq!(res.iou_confidence, 0.0);
}

#[test]
fn overlap_tile_planning_and_iou_instance_stitching_across_seams() {
    let img_h = 96usize;
    let img_w = 96usize;
    let tiles = plan_overlap_tiles(img_h, img_w, 64, 16).expect("plan_overlap_tiles");
    assert_eq!(tiles.len(), 4);

    // Verify core partitions cover the entire 96x96 canvas with zero overlap and zero gaps.
    let mut coverage = vec![0u32; img_h * img_w];
    for t in &tiles {
        for y in t.core_y0..t.core_y1 {
            for x in t.core_x0..t.core_x1 {
                coverage[y * img_w + x] += 1;
            }
        }
    }
    assert!(coverage.iter().all(|&c| c == 1));

    // 5 ground-truth circles:
    // - 2 interior objects: (20, 20), (76, 76)
    // - 1 straddling vertical seam x=48: (20, 48)
    // - 1 straddling horizontal seam y=48: (48, 20)
    // - 1 straddling the 4-way corner intersection (48, 48)
    let circles: &[(f64, f64, f64)] = &[
        (20.0, 20.0, 6.0),
        (76.0, 76.0, 6.0),
        (20.0, 48.0, 6.0),
        (48.0, 20.0, 6.0),
        (48.0, 48.0, 6.5),
    ];

    // Assign independent, intentionally distinct local label IDs inside each tile.
    let mut tile_inputs = Vec::with_capacity(tiles.len());
    for (ti, spec) in tiles.iter().enumerate() {
        let mut local = vec![0u32; spec.height * spec.width];
        let mut next_local = 10u32 + (ti as u32) * 100;
        for &(cy, cx, rad) in circles {
            let mut touched = false;
            let assigned = next_local;
            for ly in 0..spec.height {
                let gy = spec.y0 + ly;
                for lx in 0..spec.width {
                    let gx = spec.x0 + lx;
                    let d2 = ((gy as f64) - cy).powi(2) + ((gx as f64) - cx).powi(2);
                    if d2 <= rad * rad {
                        local[ly * spec.width + lx] = assigned;
                        touched = true;
                    }
                }
            }
            if touched {
                next_local += 1;
            }
        }
        tile_inputs.push(TileInstanceLabels {
            tile: spec.clone(),
            labels: local,
        });
    }

    let stitched = stitch_tile_instances(img_h, img_w, &tile_inputs, 0.3).expect("stitch");
    assert_eq!(stitched.object_count, 5);
    assert!(
        stitched.merged_pair_count >= 5,
        "expected seam merges across 2-way and 4-way boundaries, got {}",
        stitched.merged_pair_count
    );

    // Every single circle must have exactly 1 unique non-zero label across all its pixels!
    let mut seen_ids = std::collections::BTreeSet::new();
    for &(cy, cx, rad) in circles {
        let mut circle_ids = std::collections::BTreeSet::new();
        for y in 0..img_h {
            for x in 0..img_w {
                let d2 = ((y as f64) - cy).powi(2) + ((x as f64) - cx).powi(2);
                if d2 <= (rad - 0.5).powi(2) {
                    let lbl = stitched.labels[y * img_w + x];
                    assert!(lbl > 0, "missing foreground pixel at ({x}, {y})");
                    circle_ids.insert(lbl);
                }
            }
        }
        assert_eq!(
            circle_ids.len(),
            1,
            "object at ({cx}, {cy}) fractured across tile seam into IDs {:?}",
            circle_ids
        );
        seen_ids.extend(circle_ids);
    }
    assert_eq!(seen_ids.len(), 5);
}
