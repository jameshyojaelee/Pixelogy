//! Comprehensive tests for 3D ONNX execution, 3D overlap tiling/stitching/Hann blending,
//! 2.5D ortho-plane Z-stack stitching, true 3D boundary/offset nuclei decoding, 3D Spotiflow,
//! interactive SAM2 prompt decoding, and BioImage.IO `rdf.yaml` provenance validation.

use pixelogy_engine::error::EngineError;
use pixelogy_engine::onnx::{
    blend_image_to_image_tiles_3d, decode_nuclei_3d_boundary_offset, decode_sam2_prompt,
    decode_spotiflow_3d, flow_to_vector_3d, fuse_ortho_probabilities_3d, parse_bioimageio_rdf_yaml,
    plan_overlap_tiles_3d, run_onnx_f32_ncdhw, run_onnx_f32_nchw, run_onnx_f32_nchw_auto_pad16,
    segment_3d_25d_ortho_stitch, stitch_tile_instances_3d, CompiledTractNchwPlan,
    ImageToImageTile3d, Nuclei3dBoundaryOffsetParams, OnnxModelManifest, OnnxSegmentationTask,
    OrthoStitchParams, Sam2PromptBox, Sam2PromptParams, Sam2PromptPoint, Spotiflow3dParams,
    TileInstanceLabels3d, MAX_ONNX_3D_VOXELS,
};
use pixelogy_engine::provenance::hash_bytes_sha256;
use std::collections::BTreeSet;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Minimal Pure-Rust ONNX Protobuf (`ModelProto`, Opset 13) 5D Wire Encoder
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

fn pb_value_info_f32(name: &str, dims: &[i64]) -> Vec<u8> {
    let mut shape = Vec::new();
    for &d in dims {
        let mut dim = Vec::new();
        pb_int64(&mut dim, 1, d);
        pb_bytes(&mut shape, 1, &dim);
    }
    let mut tensor_type = Vec::new();
    pb_int64(&mut tensor_type, 1, 1); // FLOAT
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

fn build_5d_identity_onnx(channels: i64, depth: i64, height: i64, width: i64) -> Vec<u8> {
    let id_node = pb_node(&["input"], &["output"], "identity_5d", "Identity", &[]);
    let mut graph = Vec::new();
    pb_bytes(&mut graph, 1, &id_node);
    pb_str(&mut graph, 2, "identity_ncdhw");
    pb_bytes(
        &mut graph,
        11,
        &pb_value_info_f32("input", &[1, channels, depth, height, width]),
    );
    pb_bytes(
        &mut graph,
        12,
        &pb_value_info_f32("output", &[1, channels, depth, height, width]),
    );
    pb_model(&graph, 13)
}

fn build_5d_two_input_onnx(depth: i64, height: i64, width: i64) -> Vec<u8> {
    let add_node = pb_node(&["a", "b"], &["out"], "add_5d", "Add", &[]);
    let mut graph = Vec::new();
    pb_bytes(&mut graph, 1, &add_node);
    pb_str(&mut graph, 2, "two_input_5d");
    pb_bytes(
        &mut graph,
        11,
        &pb_value_info_f32("a", &[1, 1, depth, height, width]),
    );
    pb_bytes(
        &mut graph,
        11,
        &pb_value_info_f32("b", &[1, 1, depth, height, width]),
    );
    pb_bytes(
        &mut graph,
        12,
        &pb_value_info_f32("out", &[1, 1, depth, height, width]),
    );
    pb_model(&graph, 13)
}

fn permissive_manifest(id: &str, bytes: &[u8]) -> OnnxModelManifest {
    OnnxModelManifest {
        id: id.to_string(),
        name: format!("Synthetic {id}"),
        version: "1.0.0".to_string(),
        license: "MIT License".to_string(),
        spdx_id: "MIT".to_string(),
        commercial_safe: true,
        expected_sha256: Some(hash_bytes_sha256(bytes)),
        size_mb: 0.01,
        tasks: vec!["nuclei_3d_boundary_offset".to_string()],
        training_datasets: vec!["Broad BBBC038v1 (CC0)".to_string()],
        citation: "Synthetic 3D ONNX Verification".to_string(),
        source_url: "https://example.org/models/synth_5d.onnx".to_string(),
        notes: Some("Clean-room synthetic 5D ONNX graph".to_string()),
    }
}

// ---------------------------------------------------------------------------
// 1. OnnxSegmentationTask Serde Backwards Compatibility + New Variants
// ---------------------------------------------------------------------------

#[test]
fn onnx_segmentation_task_serde_preserves_existing_and_supports_new_variants() {
    let pairs = [
        (OnnxSegmentationTask::StarDist2d, "\"stardist_2d\""),
        (OnnxSegmentationTask::MicroSamMask, "\"microsam\""),
        (OnnxSegmentationTask::InstanSeg2d, "\"instanseg_2d\""),
        (OnnxSegmentationTask::Spotiflow2d, "\"spotiflow_2d\""),
        (
            OnnxSegmentationTask::ImageToImage2d,
            "\"image_to_image_2d\"",
        ),
        (
            OnnxSegmentationTask::BoundaryWatershed2d,
            "\"boundary_watershed_2d\"",
        ),
        (
            OnnxSegmentationTask::Nuclei25dOrthoStitch,
            "\"nuclei_25d_ortho_stitch\"",
        ),
        (
            OnnxSegmentationTask::Nuclei3dBoundaryOffset,
            "\"nuclei_3d_boundary_offset\"",
        ),
        (OnnxSegmentationTask::Spotiflow3d, "\"spotiflow_3d\""),
        (
            OnnxSegmentationTask::ImageToImage3d,
            "\"image_to_image_3d\"",
        ),
        (
            OnnxSegmentationTask::Sam2InteractivePrompt,
            "\"sam2_interactive_prompt\"",
        ),
        (OnnxSegmentationTask::GelBands2d, "\"gel_bands_2d\""),
        (OnnxSegmentationTask::ScratchWound2d, "\"scratch_wound_2d\""),
        (OnnxSegmentationTask::VirtualStain2d, "\"virtual_stain_2d\""),
        (OnnxSegmentationTask::TrackastraLink, "\"trackastra_link\""),
    ];

    for (variant, expected_json) in pairs {
        let ser = serde_json::to_string(&variant).expect("serialize task");
        assert_eq!(ser, expected_json);
        let de: OnnxSegmentationTask = serde_json::from_str(&ser).expect("deserialize task");
        assert_eq!(de, variant);
    }
}

// ---------------------------------------------------------------------------
// 2. True 3D Dense-Nuclei Boundary/Offset Decoder (2-ch and 5-ch)
// ---------------------------------------------------------------------------

#[test]
fn nuclei_3d_boundary_offset_splits_touching_spheres_in_2ch_and_5ch_modes() {
    let d = 24usize;
    let h = 24usize;
    let w = 36usize;
    let hw = h * w;
    let dhw = d * hw;

    // Two touching 3D spheres of radius 6.5 centered at (z=12, y=12, x=11) and (z=12, y=12, x=23)
    // (centers 12 voxels apart, radii sum to 13 -> 1 voxel overlap / touching interface at x=17).
    let c1 = (12.0f64, 12.0f64, 11.0f64);
    let c2 = (12.0f64, 12.0f64, 23.0f64);
    let radius = 6.5f64;

    let mut fg = vec![0.0f32; dhw];
    let mut boundary_2ch = vec![0.0f32; dhw];
    let mut boundary_weak = vec![0.0f32; dhw];
    let mut dz = vec![0.0f32; dhw];
    let mut dy = vec![0.0f32; dhw];
    let mut dx = vec![0.0f32; dhw];

    for z in 0..d {
        for y in 0..h {
            for x in 0..w {
                let idx = z * hw + y * w + x;
                let d1 = libm::sqrt(
                    (z as f64 - c1.0).powi(2)
                        + (y as f64 - c1.1).powi(2)
                        + (x as f64 - c1.2).powi(2),
                );
                let d2 = libm::sqrt(
                    (z as f64 - c2.0).powi(2)
                        + (y as f64 - c2.1).powi(2)
                        + (x as f64 - c2.2).powi(2),
                );
                let min_d = d1.min(d2);
                if min_d <= radius {
                    fg[idx] = 0.95;
                    let on_shell = min_d >= radius - 1.2 || (d1 - d2).abs() <= 1.2;
                    boundary_2ch[idx] = if on_shell { 0.85 } else { 0.05 };
                    // Weak boundary (below threshold 0.5) so 5-ch mode must rely on EDT + offsets!
                    boundary_weak[idx] = if on_shell { 0.35 } else { 0.05 };

                    let target = if d1 <= d2 { c1 } else { c2 };
                    dz[idx] = (target.0 - z as f64) as f32;
                    dy[idx] = (target.1 - y as f64) as f32;
                    dx[idx] = (target.2 - x as f64) as f32;
                }
            }
        }
    }

    let params = Nuclei3dBoundaryOffsetParams {
        min_voxels: 50,
        min_seed_distance_um: 3.0,
        ..Nuclei3dBoundaryOffsetParams::default()
    };
    let spacing = [0.5, 0.5, 1.0]; // anisotropic [dx, dy, dz]

    // A) 2-channel `[fg, boundary]`
    let mut out_2ch = Vec::with_capacity(2 * dhw);
    out_2ch.extend_from_slice(&fg);
    out_2ch.extend_from_slice(&boundary_2ch);
    let res2 = decode_nuclei_3d_boundary_offset(&out_2ch, 2, d, h, w, spacing, &params)
        .expect("2-ch decode");
    assert_eq!(
        res2.object_count, 2,
        "2-ch should split touching 3D spheres"
    );
    let lbl_c1 = res2.labels[12 * hw + 12 * w + 11];
    let lbl_c2 = res2.labels[12 * hw + 12 * w + 23];
    assert_ne!(lbl_c1, 0);
    assert_ne!(lbl_c2, 0);
    assert_ne!(lbl_c1, lbl_c2);
    for inst in &res2.instances {
        let expected_vol = (inst.voxel_count as f64) * 0.5 * 0.5 * 1.0;
        assert!((inst.volume_um3 - expected_vol).abs() < 1e-6);
    }

    // B) 5-channel `[fg, boundary, dz, dy, dx]` even with weak boundary < 0.5
    let mut out_5ch = Vec::with_capacity(5 * dhw);
    out_5ch.extend_from_slice(&fg);
    out_5ch.extend_from_slice(&boundary_weak);
    out_5ch.extend_from_slice(&dz);
    out_5ch.extend_from_slice(&dy);
    out_5ch.extend_from_slice(&dx);
    let res5 = decode_nuclei_3d_boundary_offset(&out_5ch, 5, d, h, w, spacing, &params)
        .expect("5-ch decode");
    assert_eq!(
        res5.object_count, 2,
        "5-ch should split touching 3D spheres via offset convergence + EDT"
    );
    let l5_c1 = res5.labels[12 * hw + 12 * w + 11];
    let l5_c2 = res5.labels[12 * hw + 12 * w + 23];
    assert_ne!(l5_c1, 0);
    assert_ne!(l5_c2, 0);
    assert_ne!(l5_c1, l5_c2);

    // Centroids should accurately track sphere centers (< 1.0 vx error).
    let mut xs: Vec<f64> = res5
        .instances
        .iter()
        .map(|i| i.centroid_zyx_vox[2])
        .collect();
    xs.sort_by(f64::total_cmp);
    assert!((xs[0] - 11.0).abs() < 1.0, "left centroid x={}", xs[0]);
    assert!((xs[1] - 23.0).abs() < 1.0, "right centroid x={}", xs[1]);
}

// ---------------------------------------------------------------------------
// 3. 3D Overlap Tiling, 3D Instance Stitching & 3D Hann Blending
// ---------------------------------------------------------------------------

#[test]
fn overlap_tiling_3d_covers_volume_and_stitches_seam_crossing_spheres_consistently() {
    let d = 24usize;
    let h = 28usize;
    let w = 28usize;
    let specs = plan_overlap_tiles_3d(d, h, w, [16, 18, 18], [6, 6, 6]).expect("plan 3d tiles");
    assert!(specs.len() >= 8);

    // Verify disjoint cores partition the full 3D volume exactly once.
    let mut coverage = vec![0u32; d * h * w];
    for s in &specs {
        for z in s.core_z0..s.core_z1 {
            for y in s.core_y0..s.core_y1 {
                for x in s.core_x0..s.core_x1 {
                    coverage[z * h * w + y * w + x] += 1;
                }
            }
        }
    }
    assert!(
        coverage.iter().all(|&c| c == 1),
        "3D tile cores must form an exact disjoint partition"
    );

    // Synthesize 3 ground-truth 3D spheres: one directly on the 3-way tile seam center (12, 14, 14),
    // and two inside separate quadrants (5, 6, 6) and (19, 22, 22).
    let centers = [
        (12.0f64, 14.0f64, 14.0f64),
        (5.0, 6.0, 6.0),
        (19.0, 22.0, 22.0),
    ];
    let radius = 3.6f64;

    let mut tiles = Vec::with_capacity(specs.len());
    for (ti, spec) in specs.iter().enumerate() {
        let mut lbls = vec![0u32; spec.depth * spec.height * spec.width];
        // Give each tile intentionally permuted local IDs so stitching MUST match geometrically.
        let id_offset = ((ti as u32) + 1) * 10;
        for lz in 0..spec.depth {
            let gz = spec.z0 + lz;
            for ly in 0..spec.height {
                let gy = spec.y0 + ly;
                for lx in 0..spec.width {
                    let gx = spec.x0 + lx;
                    for (ci, &(cz, cy, cx)) in centers.iter().enumerate() {
                        let dist = libm::sqrt(
                            (gz as f64 - cz).powi(2)
                                + (gy as f64 - cy).powi(2)
                                + (gx as f64 - cx).powi(2),
                        );
                        if dist <= radius {
                            lbls[lz * spec.height * spec.width + ly * spec.width + lx] =
                                id_offset + (ci as u32) + 1;
                        }
                    }
                }
            }
        }
        tiles.push(TileInstanceLabels3d {
            tile: spec.clone(),
            labels: lbls,
        });
    }

    let stitched = stitch_tile_instances_3d(d, h, w, &tiles, 0.35).expect("stitch 3d");
    assert_eq!(stitched.object_count, 3);
    assert!(stitched.merged_pair_count >= 1);

    // Every voxel inside the central seam-crossing sphere must carry ONE consistent ID.
    let mut seam_ids = BTreeSet::new();
    for z in 0..d {
        for y in 0..h {
            for x in 0..w {
                let dist = libm::sqrt(
                    (z as f64 - 12.0).powi(2)
                        + (y as f64 - 14.0).powi(2)
                        + (x as f64 - 14.0).powi(2),
                );
                if dist <= 2.5 {
                    seam_ids.insert(stitched.labels[z * h * w + y * w + x]);
                }
            }
        }
    }
    assert_eq!(seam_ids.len(), 1);
    assert!(!seam_ids.contains(&0));
}

#[test]
fn hann_blend_3d_preserves_energy_and_seam_continuity() {
    let d = 20usize;
    let h = 24usize;
    let w = 24usize;
    let specs = plan_overlap_tiles_3d(d, h, w, [14, 16, 16], [6, 6, 6]).expect("plan 3d tiles");

    // 1. Constant field -> exact energy preservation across all seams & corners.
    let const_tiles: Vec<ImageToImageTile3d> = specs
        .iter()
        .map(|s| ImageToImageTile3d {
            tile: s.clone(),
            volume: vec![3.25f32; s.depth * s.height * s.width],
        })
        .collect();
    let const_out = blend_image_to_image_tiles_3d(&const_tiles, d, h, w).expect("blend const");
    for &v in &const_out {
        assert!((v - 3.25).abs() < 1e-5, "constant field drift: {v}");
    }

    // 2. Smooth 3D sinusoid with slight per-tile DC offset -> C1-smooth seam transition.
    let smooth_field = |z: usize, y: usize, x: usize| -> f32 {
        (0.5 + 0.3 * libm::sin(0.25 * z as f64)
            + 0.2 * libm::cos(0.2 * y as f64)
            + 0.1 * libm::sin(0.15 * x as f64)) as f32
    };
    let smooth_tiles: Vec<ImageToImageTile3d> = specs
        .iter()
        .map(|s| {
            let mut vol = Vec::with_capacity(s.depth * s.height * s.width);
            for lz in 0..s.depth {
                for ly in 0..s.height {
                    for lx in 0..s.width {
                        vol.push(smooth_field(s.z0 + lz, s.y0 + ly, s.x0 + lx));
                    }
                }
            }
            ImageToImageTile3d {
                tile: s.clone(),
                volume: vol,
            }
        })
        .collect();
    let blended = blend_image_to_image_tiles_3d(&smooth_tiles, d, h, w).expect("blend smooth");
    let mut max_err = 0.0f32;
    for z in 0..d {
        for y in 0..h {
            for x in 0..w {
                let expected = smooth_field(z, y, x);
                let got = blended[z * h * w + y * w + x];
                max_err = max_err.max((got - expected).abs());
            }
        }
    }
    assert!(
        max_err < 1e-5,
        "3D Hann blend must reconstruct smooth field without seam error (max_err={max_err})"
    );
}

// ---------------------------------------------------------------------------
// 4. 2.5D Ortho-Plane Z-Stack Stitcher + Split Rejection + Probability Fusion
// ---------------------------------------------------------------------------

#[test]
fn ortho_stitch_25d_links_shifted_slices_rejects_splits_and_filters_short_z() {
    let d = 6usize;
    let h = 24usize;
    let w = 32usize;
    let hw = h * w;
    let mut xy = vec![0u32; d * hw];

    // Object A: drifts smoothly by +1 px in x per Z-slice across z=0..6 (radius 4).
    for z in 0..d {
        let cx = 6.0 + (z as f64);
        let cy = 7.0;
        for y in 0..h {
            for x in 0..w {
                if ((x as f64 - cx).powi(2) + (y as f64 - cy).powi(2)) <= 16.0 {
                    xy[z * hw + y * w + x] = 1;
                }
            }
        }
    }

    // Split scenario: on z=1, one wide cell covers x in [18..28], y in [14..20];
    // on z=2..5, it splits into TWO distinct side-by-side cells: left [18..22] and right [24..28].
    // Optimal 1-to-1 matching links at most ONE daughter to the z=1 parent -> total 2 objects here,
    // never merging the two daughters together!
    for y in 14..20 {
        for x in 18..28 {
            xy[hw + y * w + x] = 2;
        }
    }
    for z in 2..5 {
        for y in 14..20 {
            for x in 18..22 {
                xy[z * hw + y * w + x] = 10;
            }
            for x in 24..28 {
                xy[z * hw + y * w + x] = 20;
            }
        }
    }

    // Single-slice noise speckle on z=0 only (must be rejected when min_z_slices = 2).
    for y in 18..22 {
        for x in 2..6 {
            xy[y * w + x] = 99;
        }
    }

    let params = OrthoStitchParams {
        min_z_slices: 2,
        ..OrthoStitchParams::default()
    };
    let res = segment_3d_25d_ortho_stitch(&xy, None, None, d, h, w, &params).expect("2.5d stitch");

    assert_eq!(
        res.object_count, 3,
        "Expected 1 shifted track + 2 distinct split objects (not merged)"
    );
    assert_eq!(res.rejected_short_z_objects, 1);

    // Verify shifted object A has identical ID from z=0 to z=5.
    let id_z0 = res.labels[7 * w + 6];
    let id_z5 = res.labels[5 * hw + 7 * w + 11];
    assert_ne!(id_z0, 0);
    assert_eq!(id_z0, id_z5);

    // Verify the two daughter cells on z=3 have distinct non-zero IDs.
    let left_daughter = res.labels[3 * hw + 16 * w + 20];
    let right_daughter = res.labels[3 * hw + 16 * w + 26];
    assert_ne!(left_daughter, 0);
    assert_ne!(right_daughter, 0);
    assert_ne!(left_daughter, right_daughter);

    // Test XZ/YZ probability gap splitting two vertically stacked cells across z=2 -> z=3.
    let mut stacked = vec![0u32; 4 * hw];
    for z in 0..4 {
        for y in 8..14 {
            for x in 8..14 {
                stacked[z * hw + y * w + x] = 1;
            }
        }
    }
    let mut xz_prob = vec![0.9f32; 4 * hw];
    // Drop XZ probability along z=1 and z=2 interface to signal two stacked cells.
    for y in 8..14 {
        for x in 8..14 {
            xz_prob[hw + y * w + x] = 0.05;
            xz_prob[2 * hw + y * w + x] = 0.05;
        }
    }
    let res_gap = segment_3d_25d_ortho_stitch(
        &stacked,
        Some(&xz_prob),
        None,
        4,
        h,
        w,
        &OrthoStitchParams {
            min_z_slices: 2,
            ortho_prob_min_support: 0.25,
            ..OrthoStitchParams::default()
        },
    )
    .expect("gap stitch");
    assert_eq!(
        res_gap.object_count, 2,
        "XZ probability gap should split vertically stacked cells"
    );

    // Verify fuse_ortho_probabilities_3d deterministic weighted fusion.
    let xy_p = vec![0.8f32; 8];
    let xz_p = vec![0.4f32; 8];
    let yz_p = vec![0.2f32; 8];
    let fused =
        fuse_ortho_probabilities_3d(&xy_p, Some(&xz_p), Some(&yz_p), 2, 2, 2, [0.5, 0.25, 0.25])
            .expect("fuse ortho");
    for &v in &fused {
        assert!((v - 0.55).abs() < 1e-6);
    }
}

// ---------------------------------------------------------------------------
// 5. 3D Spotiflow Stereographic Sub-Voxel Decoder (< 0.15 vx accuracy)
// ---------------------------------------------------------------------------

#[test]
fn spotiflow_3d_achieves_subvoxel_accuracy_and_nms_deduplication() {
    let d = 16usize;
    let h = 20usize;
    let w = 20usize;
    let hw = h * w;
    let dhw = d * hw;

    // Ground-truth off-grid 3D spots (with fractional offsets inside [-0.45, +0.45]).
    let gt_spots = [
        (4.32f64, 6.74f64, 5.21f64, 0.96f32),
        (11.68f64, 13.28f64, 14.81f64, 0.92f32),
    ];

    let mut prob = vec![0.0f32; dhw];
    let mut flow = vec![0.0f32; 4 * dhw];
    // Default north pole (1, 0, 0, 0) -> zero vector
    for slot in flow.iter_mut().take(dhw) {
        *slot = 1.0;
    }

    let sigma = 1.0f64;
    for &(gz, gy, gx, peak_p) in &gt_spots {
        let pz = libm::round(gz) as usize;
        let py = libm::round(gy) as usize;
        let px = libm::round(gx) as usize;
        let idx = pz * hw + py * w + px;
        prob[idx] = peak_p;

        // Forward stereographic projection onto unit 3-sphere S^3:
        let dz = (gz - pz as f64) / sigma;
        let dy = (gy - py as f64) / sigma;
        let dx = (gx - px as f64) / sigma;
        let r2 = dz * dz + dy * dy + dx * dx;
        let denom = 1.0 + r2;
        flow[idx] = ((1.0 - r2) / denom) as f32;
        flow[dhw + idx] = ((2.0 * dz) / denom) as f32;
        flow[2 * dhw + idx] = ((2.0 * dy) / denom) as f32;
        flow[3 * dhw + idx] = ((2.0 * dx) / denom) as f32;
    }

    // Add a weaker duplicate peak 2 voxels away in x (not 26-adjacent, but within min_distance_zyx)
    // to verify 3D NMS deduplication.
    let dup_idx = 4 * hw + 7 * w + 7;
    prob[dup_idx] = 0.65;

    let params = Spotiflow3dParams {
        prob_thresh: 0.5,
        min_distance_zyx: [2.0, 2.5, 2.5],
        flow_sigma: sigma,
        max_spots: 100,
    };
    let res = decode_spotiflow_3d(&prob, &flow, d, h, w, &params).expect("spotiflow 3d");
    assert_eq!(
        res.spot_count, 2,
        "Expected 2 deduplicated spots (duplicate suppressed by 3D NMS)"
    );

    for (detected, &(gz, gy, gx, _)) in res.spots.iter().zip(gt_spots.iter()) {
        let err = libm::sqrt(
            (detected.z - gz).powi(2) + (detected.y - gy).powi(2) + (detected.x - gx).powi(2),
        );
        assert!(
            err < 0.15,
            "Spotiflow 3D sub-voxel error {err:.4} vx exceeds 0.15 vx threshold"
        );
    }

    // South-pole singularity & NaN safety.
    assert_eq!(flow_to_vector_3d(-1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0));
    assert_eq!(flow_to_vector_3d(f32::NAN, 0.1, 0.2, 0.3), (0.0, 0.0, 0.0));
}

// ---------------------------------------------------------------------------
// 6. Interactive Cached-Embedding SAM2 Prompt Decoder + < 5 ms Release Perf
// ---------------------------------------------------------------------------

#[test]
fn sam2_prompt_decoder_selects_prompt_consistent_mask_extracts_contour_and_meets_5ms_budget() {
    let n_masks = 3usize;
    let lh = 256usize;
    let lw = 256usize;
    let th = 1024usize;
    let tw = 1024usize;
    let lhw = lh * lw;

    // Mask 0: high IoU (0.95) covering BOTH left circle (x=64) and right circle (x=192) -> violates negative prompt at right!
    // Mask 1: good IoU (0.89) covering ONLY left circle (x=64, y=128, r=32) -> satisfies both prompts!
    // Mask 2: lower IoU (0.72) covering ONLY left circle (x=64, y=128, r=16) -> lower IoU than mask 1!
    let mut logits = vec![-4.0f32; n_masks * lhw];
    for y in 0..lh {
        for x in 0..lw {
            let d_left = libm::sqrt((x as f64 - 64.0).powi(2) + (y as f64 - 128.0).powi(2));
            let d_right = libm::sqrt((x as f64 - 192.0).powi(2) + (y as f64 - 128.0).powi(2));
            let idx = y * lw + x;
            if d_left <= 32.0 || d_right <= 32.0 {
                logits[idx] = 4.0;
            }
            if d_left <= 32.0 {
                logits[lhw + idx] = 4.0;
            }
            if d_left <= 16.0 {
                logits[2 * lhw + idx] = 4.0;
            }
        }
    }
    let iou_preds = [0.95f32, 0.89f32, 0.72f32];
    let params = Sam2PromptParams {
        mask_threshold: 0.0,
        min_area_px: 10,
        clip_to_box: true,
        keep_prompted_or_largest_component: true,
        contour_simplify_eps: 1.0,
        points: vec![
            Sam2PromptPoint {
                x: 256.0,
                y: 512.0,
                positive: true,
            },
            Sam2PromptPoint {
                x: 768.0,
                y: 512.0,
                positive: false,
            },
        ],
        box_prompt: Some(Sam2PromptBox {
            x0: 80.0,
            y0: 320.0,
            x1: 440.0,
            y1: 704.0,
        }),
    };

    // Warm up once, then measure median latency across 5 calls.
    let res =
        decode_sam2_prompt(&logits, &iou_preds, n_masks, lh, lw, th, tw, &params).expect("sam2");
    assert_eq!(
        res.selected_mask_index, 1,
        "Must pick prompt-consistent mask 1 over higher-IoU mask 0"
    );
    assert!((res.selected_iou - 0.89).abs() < 1e-5);
    assert!(
        res.area_px > 45_000 && res.area_px < 60_000,
        "area_px={}",
        res.area_px
    );
    assert!((res.centroid_x - 256.0).abs() < 4.0);
    assert!((res.centroid_y - 512.0).abs() < 4.0);
    assert_eq!(
        res.contours.len(),
        1,
        "Should extract 1 clean outer polygon contour"
    );
    assert!(res.contours[0].len() >= 8);

    let mut timings_ms = Vec::with_capacity(5);
    for _ in 0..5 {
        let t0 = Instant::now();
        let out = decode_sam2_prompt(&logits, &iou_preds, n_masks, lh, lw, th, tw, &params)
            .expect("sam2 bench");
        timings_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(out.area_px, res.area_px);
    }
    timings_ms.sort_by(f64::total_cmp);
    let median_ms = timings_ms[timings_ms.len() / 2];
    #[cfg(not(debug_assertions))]
    assert!(
        median_ms < 5.0,
        "SAM2 256x256->1024x1024 decode median {median_ms:.3} ms exceeded 5.0 ms budget"
    );
    let _ = median_ms;
}

// ---------------------------------------------------------------------------
// 7. Clean-Room BioImage.IO `rdf.yaml` Validator
// ---------------------------------------------------------------------------

#[test]
fn bioimageio_rdf_yaml_enforces_commercial_firewall_and_opt_in_byo_tier() {
    let valid_sha = "a1b2c3d4e5f60718293a4b5c6d7e8f90123456789abcdef0123456789abcdef0";

    let build_rdf = |name: &str, license: &str, dataset: &str| -> String {
        format!(
            r#"
format_version: 0.5.3
name: "{name}"
license: {license}
description: Clean-room test bioimage model
cite:
  - text: Test Author et al. 2025
training_data:
  id: "{dataset}"
inputs:
  - name: raw_image
    axes: bcyx
    preprocessing:
      - id: zero_mean_unit_variance
      - id: scale_linear
outputs:
  - name: mask_prob
    axes: bcyx
weights:
  onnx:
    source: https://zenodo.org/records/123456/files/model.onnx
    sha256: {valid_sha}
test_inputs:
  - test_input.npy
test_outputs:
  - test_output.npy
"#
        )
    };

    // 1. Permissive licenses (MIT, Apache-2.0, BSD-3-Clause) pass by default.
    for lic in ["MIT", "Apache-2.0", "BSD-3-Clause"] {
        let yaml = build_rdf("StarDist Clean Nuclei", lic, "Broad BBBC038v1 (CC0)");
        let summary = parse_bioimageio_rdf_yaml(&yaml, false).expect("permissive should pass");
        assert_eq!(summary.license, lic);
        assert_eq!(summary.provenance_tier, "commercial_permissive_verified");
        assert!(summary.manifest.commercial_safe);
        assert_eq!(summary.onnx_sha256, valid_sha);
        assert_eq!(summary.inputs.len(), 1);
        assert_eq!(summary.outputs.len(), 1);
        assert_eq!(
            summary.preprocessing,
            vec!["zero_mean_unit_variance", "scale_linear"]
        );
        assert_eq!(summary.test_inputs, vec!["test_input.npy"]);
        assert_eq!(summary.test_outputs, vec!["test_output.npy"]);
    }

    // 2. GPL is blocked BOTH by default AND with allow_research_only_noncommercial = true!
    let gpl_yaml = build_rdf("GPL Copyleft Seg", "GPL-3.0-only", "Broad BBBC038v1");
    assert!(matches!(
        parse_bioimageio_rdf_yaml(&gpl_yaml, false),
        Err(EngineError::ForbiddenOperation(_))
    ));
    assert!(matches!(
        parse_bioimageio_rdf_yaml(&gpl_yaml, true),
        Err(EngineError::ForbiddenOperation(_))
    ));

    // 3. CC-BY-NC-4.0 is blocked by default, permitted with opt-in & stamped `community_noncommercial_byo`.
    let nc_yaml = build_rdf("Community NC Model", "CC-BY-NC-4.0", "Open Fluo Dataset");
    assert!(matches!(
        parse_bioimageio_rdf_yaml(&nc_yaml, false),
        Err(EngineError::ForbiddenOperation(_))
    ));
    let nc_summary = parse_bioimageio_rdf_yaml(&nc_yaml, true).expect("opt-in NC allowed");
    assert_eq!(nc_summary.provenance_tier, "community_noncommercial_byo");
    assert!(!nc_summary.manifest.commercial_safe);

    // 4. TissueNet training dataset is blocked by default even under MIT, permitted under opt-in BYO.
    let tn_yaml = build_rdf("TissueNet Trained Model", "MIT", "TissueNet v1.1");
    assert!(matches!(
        parse_bioimageio_rdf_yaml(&tn_yaml, false),
        Err(EngineError::ForbiddenOperation(_))
    ));
    let tn_summary = parse_bioimageio_rdf_yaml(&tn_yaml, true).expect("opt-in TissueNet allowed");
    assert_eq!(tn_summary.provenance_tier, "community_noncommercial_byo");
    assert!(!tn_summary.manifest.commercial_safe);

    // 5. Absolute path traversal, parent-dir traversal, drive prefixes, backslashes, and control chars
    //    in `weights.onnx.source` MUST be rejected at parse time!
    for bad_source in [
        "/etc/passwd",
        "../secret.onnx",
        "weights/../../secret.onnx",
        "C:\\Windows\\System32\\model.onnx",
        "C:model.onnx",
        "weights\\model.onnx",
        "./model.onnx",
        "http://example.com/model.onnx",
    ] {
        let bad_yaml = format!(
            "format_version: 0.5.3\nname: Bad Path Model\nlicense: MIT\ninputs:\n  - name: raw\n    axes: bcyx\noutputs:\n  - name: out\n    axes: bcyx\nweights:\n  onnx:\n    source: \"{bad_source}\"\n    sha256: {valid_sha}\n"
        );
        let err = parse_bioimageio_rdf_yaml(&bad_yaml, true)
            .expect_err(&format!("must reject unsafe source {bad_source:?}"));
        assert!(
            matches!(err, EngineError::InvalidInput(_)),
            "expected InvalidInput for {bad_source:?}, got {err:?}"
        );
    }

    // Safe nested relative path passes
    let ok_rel_yaml = format!(
        "format_version: 0.5.3\nname: Safe Rel Model\nlicense: MIT\ninputs:\n  - name: raw\n    axes: bcyx\noutputs:\n  - name: out\n    axes: bcyx\nweights:\n  onnx:\n    source: weights/model.onnx\n    sha256: {valid_sha}\n"
    );
    let rel_summary = parse_bioimageio_rdf_yaml(&ok_rel_yaml, false).expect("safe rel path passes");
    assert_eq!(rel_summary.onnx_source, "weights/model.onnx");
}

// ---------------------------------------------------------------------------
// 8. Native 5D `NCDHW` `tract-onnx` Execution + OOM & Malformed Graph Trapping
// ---------------------------------------------------------------------------

#[test]
fn native_5d_ncdhw_execution_and_oom_malformed_guards() {
    let shape = [1usize, 2, 4, 6, 8];
    let model = build_5d_identity_onnx(2, 4, 6, 8);
    let manifest = permissive_manifest("identity-5d-ncdhw", &model);
    let total = 2 * 4 * 6 * 8;
    let input: Vec<f32> = (0..total).map(|i| (i as f32) * 0.125 - 2.0).collect();

    let report = run_onnx_f32_ncdhw(&model, &manifest, &input, shape).expect("5D identity run");
    assert_eq!(report.input_shape, shape.to_vec());
    assert_eq!(report.outputs.len(), 1);
    assert_eq!(report.outputs[0].shape, shape.to_vec());
    assert_eq!(report.outputs[0].data, input);

    // Pre-exec OOM guard: exceeds MAX_ONNX_3D_VOXELS without allocating anything.
    let huge_shape = [1usize, 1, 512, 512, 256];
    assert!(huge_shape[2] * huge_shape[3] * huge_shape[4] > MAX_ONNX_3D_VOXELS);
    let oom_err = run_onnx_f32_ncdhw(&model, &manifest, &[], huge_shape).unwrap_err();
    assert!(matches!(oom_err, EngineError::InvalidInput(_)));
    assert!(oom_err.to_string().contains("exceeds maximum"));

    // Multi-input 5D graph must be rejected cleanly by single-input 5D executor.
    let two_in = build_5d_two_input_onnx(2, 2, 2);
    let two_in_manifest = permissive_manifest("two-in-5d", &two_in);
    let multi_err =
        run_onnx_f32_ncdhw(&two_in, &two_in_manifest, &[1.0; 8], [1, 1, 2, 2, 2]).unwrap_err();
    assert!(matches!(multi_err, EngineError::InvalidInput(_)));
    assert!(multi_err.to_string().contains("exactly 1 input"));

    // Corrupted ONNX bytes must be trapped cleanly without panicking.
    let corrupt = b"not-a-valid-onnx-protobuf-binary-payload-1234567890";
    let corrupt_manifest = permissive_manifest("corrupt-5d", corrupt);
    let corrupt_err =
        run_onnx_f32_ncdhw(corrupt, &corrupt_manifest, &[0.0; 8], [1, 1, 2, 2, 2]).unwrap_err();
    assert!(matches!(
        corrupt_err,
        EngineError::InvalidInput(_) | EngineError::NumericalError(_)
    ));
}

// ---------------------------------------------------------------------------
// 9. CompiledTractNchwPlan Reuse Parity & Non-Multiple-of-16 Auto-Pad16
// ---------------------------------------------------------------------------

fn build_4d_dynamic_identity_onnx(channels: i64) -> Vec<u8> {
    fn pb_vi_dyn_hw(name: &str, channels: i64) -> Vec<u8> {
        let mut shape = Vec::new();
        for d in [1i64, channels] {
            let mut dim = Vec::new();
            pb_int64(&mut dim, 1, d);
            pb_bytes(&mut shape, 1, &dim);
        }
        for sym in ["H", "W"] {
            let mut dim = Vec::new();
            pb_str(&mut dim, 2, sym); // dim_param
            pb_bytes(&mut shape, 1, &dim);
        }
        let mut tt = Vec::new();
        pb_int64(&mut tt, 1, 1); // FLOAT
        pb_bytes(&mut tt, 2, &shape);
        let mut tp = Vec::new();
        pb_bytes(&mut tp, 1, &tt);
        let mut vi = Vec::new();
        pb_str(&mut vi, 1, name);
        pb_bytes(&mut vi, 2, &tp);
        vi
    }

    let id_node = pb_node(&["input"], &["output"], "identity_4d_dyn", "Identity", &[]);
    let mut graph = Vec::new();
    pb_bytes(&mut graph, 1, &id_node);
    pb_str(&mut graph, 2, "identity_nchw_dyn");
    pb_bytes(&mut graph, 11, &pb_vi_dyn_hw("input", channels));
    pb_bytes(&mut graph, 12, &pb_vi_dyn_hw("output", channels));
    pb_model(&graph, 13)
}

#[test]
fn compiled_tract_nchw_plan_reuse_and_auto_pad16_bit_identical() {
    let model = build_4d_dynamic_identity_onnx(1);
    let manifest = permissive_manifest("identity-4d-dyn", &model);

    // 1. CompiledTractNchwPlan reuse produces bit-identical outputs to `run_onnx_f32_nchw`
    let shape16 = [1usize, 1, 16, 16];
    let plan = CompiledTractNchwPlan::compile(&model, &manifest, shape16).expect("compile plan");
    assert_eq!(plan.shape(), shape16);
    assert_eq!(plan.verified().model_id, "identity-4d-dyn");

    for seed in 0..3usize {
        let input: Vec<f32> = (0..256)
            .map(|i| ((i + seed * 37) as f32) * 0.03125 - 1.5)
            .collect();
        let ref_rep = run_onnx_f32_nchw(&model, &manifest, &input, shape16).expect("ref run");
        let cached_rep = plan.run(&input).expect("cached plan run");
        assert_eq!(cached_rep.outputs.len(), ref_rep.outputs.len());
        assert_eq!(cached_rep.outputs[0].shape, ref_rep.outputs[0].shape);
        let ref_bits: Vec<u32> = ref_rep.outputs[0]
            .data
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let cached_bits: Vec<u32> = cached_rep.outputs[0]
            .data
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(cached_bits, ref_bits, "cached plan must be bit-identical");
    }

    // 2. Border tile smaller than compiled plan (11x13 <= 16x16) pads & crops back bit-identically
    let small_shape = [1usize, 1, 11, 13];
    let small_in: Vec<f32> = (0..(11 * 13)).map(|i| (i as f32) * 0.25).collect();
    let crop_rep = plan
        .run_padded_and_crop(&small_in, small_shape)
        .expect("padded border tile run");
    assert_eq!(crop_rep.input_shape, small_shape.to_vec());
    assert_eq!(crop_rep.outputs[0].shape, small_shape.to_vec());
    assert_eq!(crop_rep.outputs[0].data, small_in);

    // 3. Public `run_onnx_f32_nchw_auto_pad16` handles non-multiple-of-16 input cleanly
    let auto_rep = run_onnx_f32_nchw_auto_pad16(&model, &manifest, &small_in, small_shape)
        .expect("auto_pad16");
    assert_eq!(auto_rep.input_shape, small_shape.to_vec());
    assert_eq!(auto_rep.outputs[0].shape, small_shape.to_vec());
    assert_eq!(auto_rep.outputs[0].data, small_in);

    // 4. Tampered manifest SHA-256 is rejected at compile time
    let mut bad_manifest = manifest.clone();
    bad_manifest.expected_sha256 = Some("0".repeat(64));
    assert!(CompiledTractNchwPlan::compile(&model, &bad_manifest, shape16).is_err());
}
