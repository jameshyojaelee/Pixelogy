//! Comprehensive tests for Pixelogy V2 Tier A ONNX models & provenance firewall:
//! - Hardened SPDX + restricted dataset/weight provenance firewall regression suite
//! - InstanSeg 2D preprocessing (`normalize_percentile_channel`), 1-head & 2-head decoding,
//!   overlap-tile stitching, and live `tract-onnx` execution
//! - Spotiflow 2D inverse stereographic projection (`flow_to_vector`), singularity clamping,
//!   subpixel refinement, overlap-tile Euclidean NMS deduplication, and live `tract-onnx` execution
//! - Image-to-Image 2D (CAREamics N2V2) 2D Hann-window seamless tile blending, SNR delta, and live `tract-onnx`
//! - Boundary-Watershed 2D (PanSeg 2D) ridge-respecting seeded watershed, fragment filtering,
//!   overlap-tile stitching, and live `tract-onnx` execution
//! - Unified `run_onnx_segmentation_from_bytes` across all 6 Tier A tasks + 0-bit determinism checks.

use pixelogy_engine::onnx::{
    blend_image_to_image_tiles, decode_boundary_watershed_2d, decode_instanseg_2d,
    decode_instanseg_2d_dual_head, decode_spotiflow_2d, flow_to_vector,
    normalize_percentile_channel, plan_overlap_tiles, run_onnx_segmentation_from_bytes,
    stitch_spotiflow_tiles, stitch_tile_instances, validate_model_manifest,
    BoundaryWatershed2DParams, ImageToImageTile, InstanSeg2DParams, MicroSamParams,
    MicroSamPointPrompt, OnnxModelManifest, OnnxSegmentationParams, OnnxSegmentationTask,
    Spotiflow2DParams, SpotiflowSpot, StarDist2DParams, TileInstanceLabels, ALLOWED_MODEL_SPDX_IDS,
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
        pb_int64(&mut attr, 8, v);
    }
    pb_int64(&mut attr, 20, 7);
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

fn pb_value_info_f32(name: &str, dims: &[i64]) -> Vec<u8> {
    let mut shape = Vec::new();
    for &d in dims {
        let mut dim = Vec::new();
        pb_int64(&mut dim, 1, d);
        pb_bytes(&mut shape, 1, &dim);
    }
    let mut tensor_type = Vec::new();
    pb_int64(&mut tensor_type, 1, 1);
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
    pb_int64(&mut model, 1, 7);
    pb_bytes(&mut model, 7, graph);
    pb_bytes(&mut model, 8, &opset);
    model
}

fn build_identity_onnx(channels: i64, height: i64, width: i64) -> Vec<u8> {
    let id_node = pb_node(&["input"], &["output"], "identity_node", "Identity", &[]);
    let mut graph = Vec::new();
    pb_bytes(&mut graph, 1, &id_node);
    pb_str(&mut graph, 2, "identity_nchw");
    pb_bytes(
        &mut graph,
        11,
        &pb_value_info_f32("input", &[1, channels, height, width]),
    );
    pb_bytes(
        &mut graph,
        12,
        &pb_value_info_f32("output", &[1, channels, height, width]),
    );
    pb_model(&graph, 13)
}

/// 3x3 Gaussian-like denoising Conv ONNX graph for ImageToImage2d testing.
fn build_denoiser_conv_onnx(height: i64, width: i64) -> Vec<u8> {
    let w = pb_tensor_f32(
        "w_denoise",
        &[1, 1, 3, 3],
        &[
            0.0625, 0.125, 0.0625, //
            0.125, 0.25, 0.125, //
            0.0625, 0.125, 0.0625,
        ],
    );
    let b = pb_tensor_f32("b_denoise", &[1], &[0.0]);
    let conv = pb_node(
        &["input", "w_denoise", "b_denoise"],
        &["restored"],
        "conv_denoise",
        "Conv",
        &[
            pb_attr_ints("kernel_shape", &[3, 3]),
            pb_attr_ints("pads", &[1, 1, 1, 1]),
        ],
    );
    let mut graph = Vec::new();
    pb_bytes(&mut graph, 1, &conv);
    pb_str(&mut graph, 2, "careamics_denoise_synthetic");
    pb_bytes(&mut graph, 5, &w);
    pb_bytes(&mut graph, 5, &b);
    pb_bytes(
        &mut graph,
        11,
        &pb_value_info_f32("input", &[1, 1, height, width]),
    );
    pb_bytes(
        &mut graph,
        12,
        &pb_value_info_f32("restored", &[1, 1, height, width]),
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
        tasks: vec!["tier_a_2d".to_string()],
        training_datasets: vec!["Broad BBBC038v1 (CC0)".to_string()],
        citation: "Pixelogy V2 Synthetic ONNX Test".to_string(),
        source_url: "https://example.org/models/v2.onnx".to_string(),
        notes: Some("Clean-room synthetic ONNX graph".to_string()),
    }
}

// ---------------------------------------------------------------------------
// 1. Provenance Firewall Hardening Regression Tests
// ---------------------------------------------------------------------------

#[test]
fn firewall_keeps_strict_permissive_spdx_allowlist_and_blocks_all_new_forbidden_tokens() {
    assert_eq!(
        ALLOWED_MODEL_SPDX_IDS,
        &[
            "MIT",
            "BSD-3-Clause",
            "BSD-2-Clause",
            "Apache-2.0",
            "ISC",
            "CC0-1.0",
            "0BSD",
        ]
    );

    let dummy = build_identity_onnx(1, 4, 4);
    let base = permissive_manifest("clean-instanseg-2d", "Apache-2.0", &dummy);
    assert!(validate_model_manifest(&base).valid);

    let forbidden_tokens = [
        "deepcell",
        "DeepCell-TF v0.12",
        "dynamicnuclearnet",
        "DynamicNuclearNet2021",
        "cellpose",
        "Cellpose3",
        "embedseg",
        "EmbedSeg-2D",
        "neurips-cellseg",
        "neurips_cellseg",
        "neurips cellseg",
        "cc-by-nc-nd",
        "CC-BY-NC-ND-4.0",
        "cc by-nc-nd",
        "research-use-only",
        "Research Use Only",
        "laminar-b",
        "Laminar-B-v1",
    ];

    for tok in forbidden_tokens {
        // Test rejection when appearing in training_datasets.
        let mut m_ds = base.clone();
        m_ds.training_datasets = vec![tok.to_string()];
        let r_ds = validate_model_manifest(&m_ds);
        assert!(
            !r_ds.valid,
            "Expected forbidden token '{tok}' in training_datasets to be rejected"
        );

        // Test rejection when appearing in notes.
        let mut m_notes = base.clone();
        m_notes.notes = Some(format!("Weights derived from {tok}"));
        let r_notes = validate_model_manifest(&m_notes);
        assert!(
            !r_notes.valid,
            "Expected forbidden token '{tok}' in notes to be rejected"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. InstanSeg 2D Preprocessing, 1-Head / 2-Head Decoding, Stitching & tract-onnx
// ---------------------------------------------------------------------------

#[test]
fn instanseg_percentile_normalization_is_deterministic_and_handles_outliers() {
    let mut plane: Vec<f32> = (0..1000).map(|i| i as f32).collect();
    plane[0] = -10_000.0;
    plane[999] = 100_000.0;

    let norm1 = normalize_percentile_channel(&plane, 0.1, 99.9).unwrap();
    let norm2 = normalize_percentile_channel(&plane, 0.1, 99.9).unwrap();
    assert_eq!(norm1, norm2);
    assert_eq!(norm1.len(), 1000);
    assert_eq!(norm1[0], 0.0);
    assert_eq!(norm1[999], 1.0);
    assert!(norm1[500] > 0.45 && norm1[500] < 0.55);

    // Constant plane maps cleanly to all zeros without NaN.
    let constant = normalize_percentile_channel(&[42.0; 16], 0.1, 99.9).unwrap();
    assert!(constant.iter().all(|&v| v == 0.0));
}

#[test]
fn instanseg_2d_single_and_dual_head_and_tile_stitching() {
    let h = 32usize;
    let w = 32usize;
    let hw = h * w;

    let build_head = |centers: &[(f64, f64, f64)]| -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut seed = vec![0.0f32; hw];
        let mut oy = vec![0.0f32; hw];
        let mut ox = vec![0.0f32; hw];
        let mut sigma = vec![1.5f32; hw];
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                // Assign pixel to nearest disk if inside radius.
                let mut best: Option<(f64, f64, f64, f64)> = None;
                for &(cy, cx, r) in centers {
                    let dy = (y as f64) - cy;
                    let dx = (x as f64) - cx;
                    let d = (dy * dy + dx * dx).sqrt();
                    if d <= r && best.is_none_or(|b| d < b.0) {
                        best = Some((d, cy, cx, r));
                    }
                }
                if let Some((d, cy, cx, r)) = best {
                    seed[idx] = (1.0 - (d / (r + 1.0)) * 0.6) as f32;
                    oy[idx] = (cy - (y as f64)) as f32;
                    ox[idx] = (cx - (x as f64)) as f32;
                    sigma[idx] = 2.0;
                } else {
                    // Push background far away from every seed.
                    oy[idx] = 100.0;
                    ox[idx] = 100.0;
                }
            }
        }
        (seed, oy, ox, sigma)
    };

    let (ns, noy, nox, nsig) = build_head(&[(8.0, 8.0, 3.2), (22.0, 22.0, 3.2)]);
    let (cs, coy, cox, csig) = build_head(&[(8.0, 8.0, 5.2), (22.0, 22.0, 5.2)]);

    let params = InstanSeg2DParams {
        seed_threshold: 0.6,
        cluster_threshold: 0.5,
        min_area_px: 8,
        ..InstanSeg2DParams::default()
    };

    // 1-head decode
    let single = decode_instanseg_2d(&ns, &noy, &nox, &nsig, h, w, &params).unwrap();
    assert_eq!(single.object_count, 2);
    assert!(single.cell_labels.is_none());

    // 2-head (nuclei + whole-cell) decode
    let dual = decode_instanseg_2d_dual_head(
        &ns, &noy, &nox, &nsig, &cs, &coy, &cox, &csig, h, w, &params,
    )
    .unwrap();
    assert_eq!(dual.object_count, 2);
    assert_eq!(dual.cell_object_count, Some(2));
    let cell_px = dual
        .cell_labels
        .as_ref()
        .unwrap()
        .iter()
        .filter(|&&v| v > 0)
        .count();
    let nuc_px = dual.labels.iter().filter(|&&v| v > 0).count();
    assert!(
        cell_px > nuc_px,
        "whole-cell masks should be larger than nuclei"
    );

    // End-to-end live tract-onnx execution with 8-channel dual-head output!
    let mut nchw_8ch = Vec::with_capacity(8 * hw);
    for slice in [&ns, &noy, &nox, &nsig, &cs, &coy, &cox, &csig] {
        nchw_8ch.extend_from_slice(slice);
    }
    let model = build_identity_onnx(8, h as i64, w as i64);
    let manifest = permissive_manifest("instanseg-2d-dual", "Apache-2.0", &model);
    let res = run_onnx_segmentation_from_bytes(
        &model,
        &manifest,
        OnnxSegmentationTask::InstanSeg2d,
        &nchw_8ch,
        [1, 8, h, w],
        &OnnxSegmentationParams {
            instanseg: Some(params.clone()),
            ..OnnxSegmentationParams::default()
        },
    )
    .unwrap();
    assert_eq!(res.task, OnnxSegmentationTask::InstanSeg2d);
    assert_eq!(res.object_count, 2);
    assert_eq!(res.instanseg.as_ref().unwrap().cell_object_count, Some(2));

    // Verify seamless integration with overlap-tile stitching across a seam cell at (16, 16).
    let (seam_s, seam_oy, seam_ox, seam_sig) = build_head(&[(16.0, 16.0, 4.0)]);
    let tiles = plan_overlap_tiles(h, w, 24, 12).unwrap();
    let mut tile_labels = Vec::with_capacity(tiles.len());
    for spec in &tiles {
        let tw = spec.width;
        let th = spec.height;
        let mut ts = Vec::with_capacity(th * tw);
        let mut toy = Vec::with_capacity(th * tw);
        let mut tox = Vec::with_capacity(th * tw);
        let mut tsig = Vec::with_capacity(th * tw);
        for ly in 0..th {
            let gy = spec.y0 + ly;
            for lx in 0..tw {
                let gx = spec.x0 + lx;
                let idx = gy * w + gx;
                ts.push(seam_s[idx]);
                toy.push(seam_oy[idx]);
                tox.push(seam_ox[idx]);
                tsig.push(seam_sig[idx]);
            }
        }
        let decoded = decode_instanseg_2d(&ts, &toy, &tox, &tsig, th, tw, &params).unwrap();
        tile_labels.push(TileInstanceLabels {
            tile: spec.clone(),
            labels: decoded.labels,
        });
    }
    let stitched = stitch_tile_instances(h, w, &tile_labels, 0.3).unwrap();
    assert_eq!(stitched.object_count, 1);
}

// ---------------------------------------------------------------------------
// 3. Spotiflow 2D Inverse Stereographic Projection, Subpixel NMS & tract-onnx
// ---------------------------------------------------------------------------

#[test]
fn spotiflow_stereographic_singularity_and_subpixel_refinement_and_onnx() {
    // Singularity guard when normalized 1 + u0 <= 1e-6 or zero vector: must never return NaN or Inf.
    let (dy0, dx0) = flow_to_vector(-1.0, 0.0, 0.0);
    assert_eq!((dy0, dx0), (0.0, 0.0));
    let (dy1, dx1) = flow_to_vector(-0.9999999, 0.0001, 0.0);
    assert_eq!((dy1, dx1), (0.0, 0.0));
    assert_eq!(flow_to_vector(0.0, 0.0, 0.0), (0.0, 0.0));

    // Exact forward stereographic projection from (dy, dx) onto unit sphere S^2:
    // s0 = (1 - r^2)/(1 + r^2), s1 = 2*dy/(1 + r^2), s2 = 2*dx/(1 + r^2).
    let to_s2 = |dy: f64, dx: f64| -> (f32, f32, f32) {
        let r2 = dy * dy + dx * dx;
        let denom = 1.0 + r2;
        (
            ((1.0 - r2) / denom) as f32,
            ((2.0 * dy) / denom) as f32,
            ((2.0 * dx) / denom) as f32,
        )
    };
    let (u0, u1, u2) = to_s2(0.25, -0.2);
    let (dy, dx) = flow_to_vector(u0, u1, u2);
    assert!((dy - 0.25).abs() < 1e-6);
    assert!((dx - (-0.2)).abs() < 1e-6);
    // Scaling invariance after unit-sphere S^2 normalization:
    let (dy_scaled, dx_scaled) = flow_to_vector(u0 * 3.5, u1 * 3.5, u2 * 3.5);
    assert!((dy_scaled - 0.25).abs() < 1e-6);
    assert!((dx_scaled - (-0.2)).abs() < 1e-6);

    let h = 24usize;
    let w = 24usize;
    let hw = h * w;
    let mut prob = vec![0.0f32; hw];
    let mut s0 = vec![1.0f32; hw];
    let mut s1 = vec![0.0f32; hw];
    let mut s2 = vec![0.0f32; hw];

    // Spot 1 at (6, 8) shifted by (+0.3, -0.25) -> (6.3, 7.75)
    prob[6 * w + 8] = 0.94;
    let (f0, f1, f2) = to_s2(0.30, -0.25);
    s0[6 * w + 8] = f0;
    s1[6 * w + 8] = f1;
    s2[6 * w + 8] = f2;

    // Close weaker duplicate at (6, 10) -> within min_distance_px=3, MUST be suppressed!
    prob[6 * w + 10] = 0.70;

    // Spot 2 at (18, 16) shifted by (-0.2, +0.4) -> (17.8, 16.4)
    prob[18 * w + 16] = 0.88;
    let (g0, g1, g2) = to_s2(-0.20, 0.40);
    s0[18 * w + 16] = g0;
    s1[18 * w + 16] = g1;
    s2[18 * w + 16] = g2;

    let det = decode_spotiflow_2d(&prob, &s0, &s1, &s2, h, w, 0.5, 3).unwrap();
    assert_eq!(det.spot_count, 2);
    assert!((det.spots[0].y - 6.3).abs() < 1e-4);
    assert!((det.spots[0].x - 7.75).abs() < 1e-4);
    assert!((det.spots[1].y - 17.8).abs() < 1e-4);
    assert!((det.spots[1].x - 16.4).abs() < 1e-4);
    assert!(det.labels[6 * w + 8] == 1);
    assert!(det.labels[18 * w + 16] == 2);

    // Deduplicate overlap-tile detections via Euclidean NMS.
    let tiles = plan_overlap_tiles(32, 32, 24, 12).unwrap();
    let tile_spots = vec![
        (
            tiles[0].clone(),
            vec![SpotiflowSpot {
                y: 16.0,
                x: 16.0,
                probability: 0.95,
            }],
        ),
        (
            tiles[1].clone(),
            vec![SpotiflowSpot {
                y: 16.1,
                x: 16.0 - (tiles[1].x0 as f64) + 0.1,
                probability: 0.89,
            }],
        ),
    ];
    let stitched = stitch_spotiflow_tiles(32, 32, &tile_spots, 2.0).unwrap();
    assert_eq!(stitched.spot_count, 1);
    assert!((stitched.spots[0].probability - 0.95).abs() < 1e-9);

    // Live tract-onnx execution via unified run_onnx_segmentation_from_bytes!
    let mut nchw_4ch = Vec::with_capacity(4 * hw);
    nchw_4ch.extend_from_slice(&prob);
    nchw_4ch.extend_from_slice(&s0);
    nchw_4ch.extend_from_slice(&s1);
    nchw_4ch.extend_from_slice(&s2);
    let model = build_identity_onnx(4, h as i64, w as i64);
    let manifest = permissive_manifest("spotiflow-2d-synthetic", "BSD-3-Clause", &model);
    let res = run_onnx_segmentation_from_bytes(
        &model,
        &manifest,
        OnnxSegmentationTask::Spotiflow2d,
        &nchw_4ch,
        [1, 4, h, w],
        &OnnxSegmentationParams {
            spotiflow: Some(Spotiflow2DParams {
                prob_thresh: 0.5,
                min_distance_px: 3,
                ..Spotiflow2DParams::default()
            }),
            ..OnnxSegmentationParams::default()
        },
    )
    .unwrap();
    assert_eq!(res.task, OnnxSegmentationTask::Spotiflow2d);
    assert_eq!(res.object_count, 2);
    assert_eq!(res.spots.len(), 2);
    assert_eq!(res.label_map.len(), hw);
}

// ---------------------------------------------------------------------------
// 4. Image-to-Image 2D (CAREamics N2V2) Hann Tile Blending & Live Denoise ONNX
// ---------------------------------------------------------------------------

#[test]
fn image_to_image_2d_hann_blending_eliminates_seams_and_onnx_improves_snr() {
    let full_h = 64usize;
    let full_w = 64usize;
    let tiles = plan_overlap_tiles(full_h, full_w, 40, 16).unwrap();
    assert_eq!(tiles.len(), 4);

    // Smooth ground-truth ramp across full image: blended tiles must reconstruct it with < 1e-5 error!
    let gt = |y: usize, x: usize| -> f32 { 0.25 + 0.008 * (y as f32) + 0.005 * (x as f32) };

    let mut tile_inputs = Vec::with_capacity(tiles.len());
    for spec in &tiles {
        let mut plane = Vec::with_capacity(spec.height * spec.width);
        for ly in 0..spec.height {
            for lx in 0..spec.width {
                plane.push(gt(spec.y0 + ly, spec.x0 + lx));
            }
        }
        tile_inputs.push(ImageToImageTile {
            tile: spec.clone(),
            plane,
        });
    }

    let blended = blend_image_to_image_tiles(&tile_inputs, full_h, full_w).unwrap();
    assert_eq!(blended.len(), full_h * full_w);
    for y in 0..full_h {
        for x in 0..full_w {
            let err = (blended[y * full_w + x] - gt(y, x)).abs();
            assert!(err < 1e-5, "Hann tile seam error {err} at ({x}, {y})");
        }
    }

    // Live tract-onnx 3x3 denoiser execution on checkerboard-noisy signal -> positive SNR delta (dB)!
    let h = 24usize;
    let w = 24usize;
    let mut noisy = vec![0.0f32; h * w];
    for y in 0..h {
        for x in 0..w {
            let base = 100.0f32 + (y as f32);
            let noise = if (x + y) % 2 == 0 { 12.0 } else { -12.0 };
            noisy[y * w + x] = base + noise;
        }
    }
    let model = build_denoiser_conv_onnx(h as i64, w as i64);
    let manifest = permissive_manifest("careamics-n2v2-synthetic", "BSD-3-Clause", &model);
    let res = run_onnx_segmentation_from_bytes(
        &model,
        &manifest,
        OnnxSegmentationTask::ImageToImage2d,
        &noisy,
        [1, 1, h, w],
        &OnnxSegmentationParams::default(),
    )
    .unwrap();
    assert_eq!(res.task, OnnxSegmentationTask::ImageToImage2d);
    assert_eq!(res.object_count, 0);
    assert!(res.label_map.is_empty());
    assert_eq!(res.restored_plane.as_ref().unwrap().len(), h * w);
    let snr_delta = res.restored_snr_delta_db.unwrap();
    assert!(
        snr_delta > 6.0,
        "Expected substantial SNR improvement in dB, got {snr_delta}"
    );
}

// ---------------------------------------------------------------------------
// 5. Boundary-Watershed 2D (PanSeg 2D) Seeded Watershed, Stitching & tract-onnx
// ---------------------------------------------------------------------------

#[test]
fn boundary_watershed_2d_splits_touching_cells_and_stitches_and_runs_onnx() {
    let h = 24usize;
    let w = 32usize;
    let hw = h * w;
    let mut fg = vec![0.0f32; hw];
    let mut bd = vec![0.0f32; hw];

    // Two touching rectangular cells in [4..20, 4..28) separated by a 2-px boundary ridge at x=15..=16.
    for y in 4..20 {
        for x in 4..28 {
            fg[y * w + x] = 0.92;
            if x == 15 || x == 16 || x == 4 || x == 27 || y == 4 || y == 19 {
                bd[y * w + x] = 0.88;
            } else {
                bd[y * w + x] = 0.08;
            }
        }
    }
    // Add a tiny 2-pixel fragment at (1, 1..3) that should be filtered out by min_area_px=10.
    fg[w + 1] = 0.95;
    fg[w + 2] = 0.95;

    let decoded = decode_boundary_watershed_2d(&fg, &bd, h, w, 0.5, 10).unwrap();
    assert_eq!(decoded.object_count, 2);
    assert_eq!(decoded.labels[w + 1], 0);
    let left_lbl = decoded.labels[12 * w + 9];
    let right_lbl = decoded.labels[12 * w + 22];
    assert!(left_lbl > 0 && right_lbl > 0 && left_lbl != right_lbl);

    // Live tract-onnx execution via unified run_onnx_segmentation_from_bytes!
    let mut nchw_2ch = Vec::with_capacity(2 * hw);
    nchw_2ch.extend_from_slice(&fg);
    nchw_2ch.extend_from_slice(&bd);
    let model = build_identity_onnx(2, h as i64, w as i64);
    let manifest = permissive_manifest("panseg-2d-synthetic", "MIT", &model);
    let res = run_onnx_segmentation_from_bytes(
        &model,
        &manifest,
        OnnxSegmentationTask::BoundaryWatershed2d,
        &nchw_2ch,
        [1, 2, h, w],
        &OnnxSegmentationParams {
            boundary_watershed: Some(BoundaryWatershed2DParams {
                fg_thresh: 0.5,
                min_area_px: 10,
                ..BoundaryWatershed2DParams::default()
            }),
            ..OnnxSegmentationParams::default()
        },
    )
    .unwrap();
    assert_eq!(res.task, OnnxSegmentationTask::BoundaryWatershed2d);
    assert_eq!(res.object_count, 2);
    assert_eq!(res.label_map, decoded.labels);

    // Verify overlap-tile stitching merges a cell straddling the tile seam.
    let tiles = plan_overlap_tiles(h, w, 20, 8).unwrap();
    let mut tile_labels = Vec::with_capacity(tiles.len());
    for spec in &tiles {
        let mut tfg = Vec::with_capacity(spec.height * spec.width);
        let mut tbd = Vec::with_capacity(spec.height * spec.width);
        for ly in 0..spec.height {
            for lx in 0..spec.width {
                let idx = (spec.y0 + ly) * w + (spec.x0 + lx);
                tfg.push(fg[idx]);
                tbd.push(bd[idx]);
            }
        }
        let sub =
            decode_boundary_watershed_2d(&tfg, &tbd, spec.height, spec.width, 0.5, 4).unwrap();
        tile_labels.push(TileInstanceLabels {
            tile: spec.clone(),
            labels: sub.labels,
        });
    }
    let stitched = stitch_tile_instances(h, w, &tile_labels, 0.25).unwrap();
    assert_eq!(stitched.object_count, 2);
}

// ---------------------------------------------------------------------------
// 6. Backward Compatibility Check: StarDist2d & MicroSamMask in Unified Entrypoint
// ---------------------------------------------------------------------------

#[test]
fn unified_entrypoint_supports_legacy_stardist_and_microsam_deterministically() {
    // MicroSamMask through unified run_onnx_segmentation_from_bytes
    let h = 8usize;
    let w = 8usize;
    let model = build_identity_onnx(1, h as i64, w as i64);
    let manifest = permissive_manifest("microsam-unified", "MIT", &model);
    let mut logits = vec![-2.0f32; h * w];
    for y in 2..6 {
        for x in 2..6 {
            logits[y * w + x] = 3.0;
        }
    }
    let params = OnnxSegmentationParams {
        target_height: Some(16),
        target_width: Some(16),
        microsam: Some(MicroSamParams {
            points: vec![MicroSamPointPrompt {
                x: 7.5,
                y: 7.5,
                positive: true,
            }],
            ..MicroSamParams::default()
        }),
        ..OnnxSegmentationParams::default()
    };
    let r1 = run_onnx_segmentation_from_bytes(
        &model,
        &manifest,
        OnnxSegmentationTask::MicroSamMask,
        &logits,
        [1, 1, h, w],
        &params,
    )
    .unwrap();
    let r2 = run_onnx_segmentation_from_bytes(
        &model,
        &manifest,
        OnnxSegmentationTask::MicroSamMask,
        &logits,
        [1, 1, h, w],
        &params,
    )
    .unwrap();
    assert_eq!(r1, r2);
    assert_eq!(r1.object_count, 1);

    // StarDist2d single-tensor [1, 1 + 4_rays, 16, 16] through unified entrypoint
    let sh = 16usize;
    let sw = 16usize;
    let shw = sh * sw;
    let sd_model = build_identity_onnx(5, sh as i64, sw as i64);
    let sd_manifest = permissive_manifest("stardist-unified", "BSD-3-Clause", &sd_model);
    let mut sd_input = vec![0.0f32; 5 * shw];
    sd_input[8 * sw + 8] = 0.95; // prob peak at (8, 8)
    for ray in 0..4 {
        sd_input[(1 + ray) * shw + 8 * sw + 8] = 3.5;
    }
    let sd_res = run_onnx_segmentation_from_bytes(
        &sd_model,
        &sd_manifest,
        OnnxSegmentationTask::StarDist2d,
        &sd_input,
        [1, 5, sh, sw],
        &OnnxSegmentationParams {
            stardist: Some(StarDist2DParams {
                prob_thresh: 0.5,
                min_area_px: 4,
                ..StarDist2DParams::default()
            }),
            ..OnnxSegmentationParams::default()
        },
    )
    .unwrap();
    assert_eq!(sd_res.task, OnnxSegmentationTask::StarDist2d);
    assert_eq!(sd_res.object_count, 1);
}
