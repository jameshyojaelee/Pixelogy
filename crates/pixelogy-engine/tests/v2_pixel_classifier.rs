//! Comprehensive test suite for the pure-Rust deterministic Random Forest Pixel Classifier
//! (`pixelogy_engine::pixel_classifier`).

use std::time::Instant;

use pixelogy_engine::math::{det_cos, det_exp, det_sin, deterministic_rng, next_normal_f64, TAU};
use pixelogy_engine::pixel_classifier::{
    describe_features, extract_features, predict_pixel_classifier, train_and_predict_from_mask,
    train_and_predict_from_samples, train_pixel_classifier_from_mask,
    train_pixel_classifier_from_samples, BrushSample, ClassWeightMode, FeatureConfig,
    PixelClassifierParams, TrainedPixelClassifier,
};
use pixelogy_engine::provenance::hash_bytes_sha256;
use pixelogy_engine::EngineError;

/// Build a deterministic `256x256` 3-class synthetic tissue phantom:
/// - Class `1`: Smooth dark background (`~25`) with subtle illumination gradient + noise
/// - Class `2`: Textured stroma / membrane bands (`~115` with high-frequency woven texture)
/// - Class `3`: Bright smooth elliptical nuclei (`~215`) scattered across the field
///
/// Returns `(image, ground_truth_class_map, sparse_brush_mask)`.
fn build_tissue_phantom_256() -> (Vec<f64>, Vec<u8>, Vec<u8>) {
    let w = 256usize;
    let h = 256usize;
    let n = w * h;
    let mut img = vec![0.0_f64; n];
    let mut gt = vec![1u8; n];
    let mut rng = deterministic_rng(2026);

    // Define 20 well-separated nuclei (cx, cy, rx, ry)
    let nuclei: &[(f64, f64, f64, f64)] = &[
        (36.0, 36.0, 12.0, 11.0),
        (96.0, 40.0, 11.0, 13.0),
        (160.0, 38.0, 13.0, 11.0),
        (218.0, 42.0, 11.0, 11.0),
        (42.0, 96.0, 12.0, 12.0),
        (104.0, 92.0, 11.0, 10.0),
        (158.0, 98.0, 12.0, 12.0),
        (216.0, 94.0, 13.0, 11.0),
        (38.0, 156.0, 11.0, 12.0),
        (98.0, 152.0, 12.0, 11.0),
        (164.0, 158.0, 11.0, 12.0),
        (220.0, 154.0, 12.0, 11.0),
        (40.0, 214.0, 12.0, 11.0),
        (102.0, 218.0, 11.0, 12.0),
        (156.0, 212.0, 13.0, 11.0),
        (214.0, 216.0, 11.0, 12.0),
    ];

    for y in 0..h {
        let yf = y as f64;
        for x in 0..w {
            let xf = x as f64;
            let idx = y * w + x;

            // Gentle illumination vignette
            let vignette = 4.0 * det_sin(TAU * xf / 512.0) * det_cos(TAU * yf / 512.0);

            // Check nuclei first (Class 3)
            let mut in_nucleus = false;
            let mut nuc_profile = 0.0_f64;
            for &(cx, cy, rx, ry) in nuclei {
                let d2 = ((xf - cx) / rx).powi(2) + ((yf - cy) / ry).powi(2);
                if d2 <= 1.0 {
                    in_nucleus = true;
                    nuc_profile = 195.0 + 35.0 * det_exp(-1.2 * d2);
                    break;
                }
            }

            if in_nucleus {
                gt[idx] = 3;
                img[idx] = nuc_profile + vignette + 2.5 * next_normal_f64(&mut rng);
            } else {
                // Textured tissue/membrane compartment (Class 2) in two wide curved tissue regions
                let band_center = 128.0 + 28.0 * det_sin(TAU * xf / 256.0);
                let in_stroma = (yf - band_center).abs() < 64.0;
                if in_stroma {
                    gt[idx] = 2;
                    let texture = 32.0 * det_sin(TAU * xf / 6.0) * det_cos(TAU * yf / 6.0);
                    img[idx] = 112.0 + texture + vignette + 2.5 * next_normal_f64(&mut rng);
                } else {
                    gt[idx] = 1;
                    img[idx] = 26.0 + vignette + 2.0 * next_normal_f64(&mut rng);
                }
            }
        }
    }

    // Paint realistic SPARSE brush strokes (~3% of image):
    // - Class 1 (Background): horizontal interior strokes + short strokes near tissue & nucleus borders
    // - Class 2 (Textured stroma): thin strokes through stroma including near tissue border
    // - Class 3 (Nuclei): cross-diameter brush strokes across ONLY 4 of the 16 nuclei
    //   (12 entire nuclei remain completely unlabeled to test full-field generalization!)
    let mut brush = vec![0u8; n];
    // Background strokes (interior + vertical transect up to the stroma edge)
    for y in 10..14 {
        for x in 15..120 {
            if gt[y * w + x] == 1 {
                brush[y * w + x] = 1;
            }
        }
    }
    for y in 242..246 {
        for x in 130..240 {
            if gt[y * w + x] == 1 {
                brush[y * w + x] = 1;
            }
        }
    }
    for x in 68..72 {
        for y in 16..95 {
            if gt[y * w + x] == 1 {
                brush[y * w + x] = 1;
            }
        }
    }
    for x in 186..190 {
        for y in 165..245 {
            if gt[y * w + x] == 1 {
                brush[y * w + x] = 1;
            }
        }
    }
    // Stroma / membrane strokes (horizontal interior + vertical crossing toward borders)
    for y in 124..128 {
        for x in 12..140 {
            if gt[y * w + x] == 2 {
                brush[y * w + x] = 2;
            }
        }
    }
    for y in 132..136 {
        for x in 175..245 {
            if gt[y * w + x] == 2 {
                brush[y * w + x] = 2;
            }
        }
    }
    for x in 130..134 {
        for y in 60..200 {
            if gt[y * w + x] == 2 {
                brush[y * w + x] = 2;
            }
        }
    }
    // Nuclei strokes across the diameter of only 4 nuclei (indices 0, 5, 10, 15)
    for &nuc_idx in &[0usize, 5, 10, 15] {
        let (cx, cy, rx, ry) = nuclei[nuc_idx];
        let cx_i = cx as usize;
        let cy_i = cy as usize;
        let rx_i = rx as usize;
        let ry_i = ry as usize;
        for dx in 0..=(2 * rx_i) {
            for dy in 0..3usize {
                let x = cx_i + dx - rx_i;
                let y = cy_i + dy - 1;
                if x < w && y < h && gt[y * w + x] == 3 {
                    brush[y * w + x] = 3;
                }
            }
        }
        for dy in 0..=(2 * ry_i) {
            for dx in 0..3usize {
                let x = cx_i + dx - 1;
                let y = cy_i + dy - ry_i;
                if x < w && y < h && gt[y * w + x] == 3 {
                    brush[y * w + x] = 3;
                }
            }
        }
    }

    (img, gt, brush)
}

#[test]
fn phantom_256x256_sparse_brush_achieves_high_accuracy_oob_and_speed() {
    let w = 256usize;
    let h = 256usize;
    let (img, gt, brush) = build_tissue_phantom_256();

    let params = PixelClassifierParams::default();
    let t0 = Instant::now();
    let run = train_and_predict_from_mask(&[&img], w, h, &brush, &params)
        .expect("train and predict 256x256 phantom");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 1. Check OOB accuracy >= 95%
    assert!(
        run.diagnostics.oob_accuracy >= 0.95,
        "expected OOB accuracy >= 0.95, got {:.4}",
        run.diagnostics.oob_accuracy
    );
    assert_eq!(run.diagnostics.class_ids, vec![1, 2, 3]);
    assert_eq!(run.diagnostics.confusion_matrix.len(), 3);
    let cm_total: usize = run
        .diagnostics
        .confusion_matrix
        .iter()
        .flat_map(|row| row.iter())
        .sum();
    assert_eq!(cm_total, run.diagnostics.oob_evaluated_samples);

    // Feature importance sanity
    let n_feats = run.model.num_features();
    assert_eq!(run.diagnostics.feature_importances.len(), n_feats);
    let imp_sum: f64 = run.diagnostics.feature_importances.iter().sum();
    assert!(
        (imp_sum - 1.0).abs() < 1e-9,
        "feature importances should sum to 1.0, got {imp_sum}"
    );
    assert!(run
        .diagnostics
        .feature_importances
        .iter()
        .all(|&v| v.is_finite() && v >= 0.0));

    // 2. Check full-image accuracy >= 95% (including generalization to the 12 unlabeled nuclei!)
    let mut correct = 0usize;
    let mut class_total = [0usize; 3];
    let mut class_correct = [0usize; 3];
    for i in 0..(w * h) {
        let truth = gt[i];
        let pred = run.prediction.class_map[i];
        let c_idx = usize::from(truth - 1);
        class_total[c_idx] += 1;
        if pred == truth {
            correct += 1;
            class_correct[c_idx] += 1;
        }
    }
    let full_acc = (correct as f64) / ((w * h) as f64);
    assert!(
        full_acc >= 0.95,
        "expected full-image accuracy >= 0.95, got {full_acc:.4} (per-class: c1={:.3}, c2={:.3}, c3={:.3})",
        class_correct[0] as f64 / class_total[0] as f64,
        class_correct[1] as f64 / class_total[1] as f64,
        class_correct[2] as f64 / class_total[2] as f64,
    );
    // Ensure every individual class (especially minority nuclei) generalizes cleanly
    for c in 0..3 {
        let recall = (class_correct[c] as f64) / (class_total[c] as f64);
        assert!(
            recall >= 0.90,
            "class {} recall too low: {:.4}",
            c + 1,
            recall
        );
    }

    // 3. Verify probability maps sum to 1.0 at every pixel and match argmax class_map
    let n = w * h;
    assert_eq!(run.prediction.probabilities.len(), 3 * n);
    let p0 = run.prediction.class_probability_map(0).unwrap();
    let p1 = run.prediction.class_probability_map(1).unwrap();
    let p2 = run.prediction.class_probability_map(2).unwrap();
    for i in 0..n {
        let sum = p0[i] + p1[i] + p2[i];
        assert!(
            (sum - 1.0).abs() < 1e-5,
            "pixel {i} probability sum {sum} != 1.0"
        );
        assert!(p0[i] >= 0.0 && p1[i] >= 0.0 && p2[i] >= 0.0);
        let max_p = p0[i].max(p1[i]).max(p2[i]);
        let pred_idx = usize::from(run.prediction.class_map[i] - 1);
        let pred_p = [p0[i], p1[i], p2[i]][pred_idx];
        assert!(
            (pred_p - max_p).abs() <= 1e-6,
            "class_map at {i} disagrees with probability argmax"
        );
    }

    // 4. Performance guardrail: < 250 ms in release builds
    eprintln!(
        "[v2_pixel_classifier] 256x256 phantom: acc={:.4}, oob={:.4}, trees={}, features={}, elapsed={:.2} ms",
        full_acc, run.diagnostics.oob_accuracy, run.model.num_trees, n_feats, elapsed_ms
    );
    #[cfg(not(debug_assertions))]
    assert!(
        elapsed_ms < 250.0,
        "release train+predict on 256x256 exceeded 250 ms budget: {elapsed_ms:.2} ms"
    );
}

#[test]
fn exact_determinism_and_mask_vs_samples_parity() {
    let w = 64usize;
    let h = 64usize;
    let mut img = vec![0.0_f64; w * h];
    let mut brush = vec![0u8; w * h];
    let mut rng = deterministic_rng(77);
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let val = if x < 32 { 20.0 } else { 180.0 };
            img[idx] = val + 4.0 * next_normal_f64(&mut rng);
            if y == 10 && (4..24).contains(&x) {
                brush[idx] = 1;
            } else if y == 50 && (40..60).contains(&x) {
                brush[idx] = 2;
            }
        }
    }

    let params = PixelClassifierParams {
        num_trees: 30,
        seed: 12345,
        ..PixelClassifierParams::default()
    };

    let run_a = train_and_predict_from_mask(&[&img], w, h, &brush, &params).unwrap();
    let run_b = train_and_predict_from_mask(&[&img], w, h, &brush, &params).unwrap();
    assert_eq!(run_a.model, run_b.model);
    assert_eq!(run_a.diagnostics, run_b.diagnostics);
    assert_eq!(run_a.prediction.class_map, run_b.prediction.class_map);
    assert_eq!(
        run_a.prediction.probabilities,
        run_b.prediction.probabilities
    );

    // Explicit BrushSample list extracted in row-major order must match mask training bit-for-bit.
    let mut samples = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let cid = brush[y * w + x];
            if cid != 0 {
                samples.push(BrushSample {
                    x,
                    y,
                    class_id: cid,
                });
            }
        }
    }
    let run_samples = train_and_predict_from_samples(&[&img], w, h, &samples, &params).unwrap();
    assert_eq!(run_a.model, run_samples.model);
    assert_eq!(run_a.diagnostics, run_samples.diagnostics);
    assert_eq!(run_a.prediction.class_map, run_samples.prediction.class_map);
    assert_eq!(
        run_a.prediction.probabilities,
        run_samples.prediction.probabilities
    );
}

#[test]
fn json_serialize_deserialize_has_zero_diff_prediction_parity() {
    let w = 96usize;
    let h = 96usize;
    let mut img = vec![0.0_f64; w * h];
    let mut brush = vec![0u8; w * h];
    let mut rng = deterministic_rng(999);
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let dx = (x as f64) - 48.0;
            let dy = (y as f64) - 48.0;
            let r = (dx * dx + dy * dy).sqrt();
            img[idx] = if r < 22.0 {
                220.0
            } else if r < 38.0 {
                110.0 + 25.0 * det_sin(TAU * (x as f64) / 4.0)
            } else {
                20.0
            } + 3.0 * next_normal_f64(&mut rng);

            if (44..52).contains(&x) && (44..52).contains(&y) {
                brush[idx] = 7; // non-contiguous class IDs!
            } else if (44..52).contains(&x) && (16..22).contains(&y) {
                brush[idx] = 4;
            } else if (4..14).contains(&x) && (4..14).contains(&y) {
                brush[idx] = 2;
            }
        }
    }

    let params = PixelClassifierParams {
        num_trees: 35,
        seed: 777,
        ..PixelClassifierParams::default()
    };
    let trained = train_pixel_classifier_from_mask(&[&img], w, h, &brush, &params).unwrap();
    assert_eq!(trained.model.class_ids, vec![2, 4, 7]);

    let pred_before = predict_pixel_classifier(&trained.model, &[&img], w, h).unwrap();
    let json = trained.model.to_json().expect("serialize model to json");
    let restored = TrainedPixelClassifier::from_json(&json).expect("deserialize model from json");
    assert_eq!(trained.model, restored);

    let pred_after = restored.predict(&[&img], w, h).unwrap();
    assert_eq!(pred_before.class_ids, pred_after.class_ids);
    assert_eq!(pred_before.class_map, pred_after.class_map);
    assert_eq!(
        pred_before.probabilities.len(),
        pred_after.probabilities.len()
    );
    let mut diff_count = 0usize;
    let mut max_prob_diff = 0.0_f32;
    for (a, b) in pred_before
        .probabilities
        .iter()
        .zip(pred_after.probabilities.iter())
    {
        let d = (a - b).abs();
        if d > 0.0 {
            diff_count += 1;
            if d > max_prob_diff {
                max_prob_diff = d;
            }
        }
    }
    assert_eq!(diff_count, 0, "expected 0 prob diffs after JSON roundtrip");
    assert_eq!(max_prob_diff, 0.0);

    // Every class_map value must belong to {2, 4, 7}
    assert!(pred_after
        .class_map
        .iter()
        .all(|&c| c == 2 || c == 4 || c == 7));
}

#[test]
fn multichannel_4class_fluorescence_classification_succeeds() {
    // 3-channel multiplex fluorescence where NO single channel separates all 4 classes:
    // Class 1 (bg):     (10,  10,  10)
    // Class 2 (DAPI+):  (200, 15,  15)
    // Class 3 (Double+):(200, 210, 15)
    // Class 4 (CD3+):   (15,  15,  220)
    let w = 64usize;
    let h = 64usize;
    let n = w * h;
    let mut ch0 = vec![0.0_f64; n];
    let mut ch1 = vec![0.0_f64; n];
    let mut ch2 = vec![0.0_f64; n];
    let mut gt = vec![1u8; n];
    let mut brush = vec![0u8; n];
    let mut rng = deterministic_rng(31415);

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let (cls, c0, c1, c2) = match (x < 32, y < 32) {
                (true, true) => (1u8, 10.0, 10.0, 10.0),
                (false, true) => (2u8, 200.0, 15.0, 15.0),
                (true, false) => (3u8, 200.0, 210.0, 15.0),
                (false, false) => (4u8, 15.0, 15.0, 220.0),
            };
            gt[idx] = cls;
            ch0[idx] = c0 + 5.0 * next_normal_f64(&mut rng);
            ch1[idx] = c1 + 5.0 * next_normal_f64(&mut rng);
            ch2[idx] = c2 + 5.0 * next_normal_f64(&mut rng);

            // Small sparse 6x6 brush patches in each quadrant
            if (10..16).contains(&x) && (10..16).contains(&y) {
                brush[idx] = 1;
            } else if (44..50).contains(&x) && (10..16).contains(&y) {
                brush[idx] = 2;
            } else if (10..16).contains(&x) && (44..50).contains(&y) {
                brush[idx] = 3;
            } else if (44..50).contains(&x) && (44..50).contains(&y) {
                brush[idx] = 4;
            }
        }
    }

    let params = PixelClassifierParams {
        features: FeatureConfig {
            sigmas: vec![1.0, 2.0],
            ..FeatureConfig::default()
        },
        num_trees: 30,
        seed: 99,
        ..PixelClassifierParams::default()
    };
    let run = train_and_predict_from_mask(&[&ch0, &ch1, &ch2], w, h, &brush, &params).unwrap();
    assert_eq!(run.model.num_channels, 3);
    assert_eq!(run.model.class_ids, vec![1, 2, 3, 4]);
    assert!(run.diagnostics.oob_accuracy >= 0.98);

    let correct = run
        .prediction
        .class_map
        .iter()
        .zip(gt.iter())
        .filter(|(&p, &t)| p == t)
        .count();
    let acc = (correct as f64) / (n as f64);
    assert!(
        acc >= 0.95,
        "expected >= 0.95 multi-channel accuracy, got {acc:.4}"
    );
}

#[test]
fn balanced_weights_protect_thin_foreground_stroke_against_broad_background() {
    let w = 64usize;
    let h = 64usize;
    let n = w * h;
    let mut img = vec![0.0_f64; n];
    let mut gt = vec![1u8; n];
    let mut brush = vec![0u8; n];
    let mut rng = deterministic_rng(555);

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let is_fg = (28..36).contains(&x) && (10..54).contains(&y);
            gt[idx] = if is_fg { 2 } else { 1 };
            img[idx] = if is_fg { 160.0 } else { 30.0 } + 4.0 * next_normal_f64(&mut rng);

            // Huge background brush (~1000 px) vs tiny thin foreground stroke (16 px)
            if x < 20 && (5..55).contains(&y) {
                brush[idx] = 1;
            } else if x == 32 && (20..36).contains(&y) {
                brush[idx] = 2;
            }
        }
    }

    let params = PixelClassifierParams {
        num_trees: 40,
        class_weight: ClassWeightMode::Balanced,
        seed: 7,
        ..PixelClassifierParams::default()
    };
    let run = train_and_predict_from_mask(&[&img], w, h, &brush, &params).unwrap();
    let fg_total = gt.iter().filter(|&&c| c == 2).count();
    let fg_hit = gt
        .iter()
        .zip(run.prediction.class_map.iter())
        .filter(|(&t, &p)| t == 2 && p == 2)
        .count();
    let fg_recall = (fg_hit as f64) / (fg_total as f64);
    assert!(
        fg_recall >= 0.90,
        "balanced weights should retain high recall on thin foreground class, got {fg_recall:.4}"
    );
}

#[test]
fn degenerate_inputs_nan_inf_tiny_images_and_tampered_json_are_safe() {
    let params = PixelClassifierParams::default();

    // Empty channels
    assert!(matches!(
        train_pixel_classifier_from_mask(&[], 4, 4, &[0u8; 16], &params),
        Err(EngineError::EmptyData(_))
    ));

    // Zero dimensions
    assert!(matches!(
        train_pixel_classifier_from_mask(&[&[]], 0, 4, &[], &params),
        Err(EngineError::InvalidInput(_))
    ));

    // Empty brush mask (all zeros)
    let img4 = vec![10.0_f64; 16];
    assert!(matches!(
        train_pixel_classifier_from_mask(&[&img4], 4, 4, &[0u8; 16], &params),
        Err(EngineError::EmptyData(_))
    ));

    // Empty samples list
    assert!(matches!(
        train_pixel_classifier_from_samples(&[&img4], 4, 4, &[], &params),
        Err(EngineError::EmptyData(_))
    ));

    // Single class (< 2 classes)
    let mut single_mask = vec![0u8; 16];
    single_mask[0] = 1;
    single_mask[5] = 1;
    assert!(matches!(
        train_pixel_classifier_from_mask(&[&img4], 4, 4, &single_mask, &params),
        Err(EngineError::InvalidInput(_))
    ));

    // Sample with class_id 0 or out-of-bounds
    assert!(matches!(
        train_pixel_classifier_from_samples(
            &[&img4],
            4,
            4,
            &[
                BrushSample {
                    x: 0,
                    y: 0,
                    class_id: 0
                },
                BrushSample {
                    x: 1,
                    y: 0,
                    class_id: 1
                },
            ],
            &params
        ),
        Err(EngineError::InvalidInput(_))
    ));
    assert!(matches!(
        train_pixel_classifier_from_samples(
            &[&img4],
            4,
            4,
            &[
                BrushSample {
                    x: 4,
                    y: 0,
                    class_id: 1
                },
                BrushSample {
                    x: 1,
                    y: 0,
                    class_id: 2
                },
            ],
            &params
        ),
        Err(EngineError::InvalidInput(_))
    ));

    // Invalid params
    let bad_sigma = PixelClassifierParams {
        features: FeatureConfig {
            sigmas: vec![-1.0],
            ..FeatureConfig::default()
        },
        ..PixelClassifierParams::default()
    };
    let mut two_mask = vec![0u8; 16];
    two_mask[0] = 1;
    two_mask[15] = 2;
    assert!(matches!(
        train_pixel_classifier_from_mask(&[&img4], 4, 4, &two_mask, &bad_sigma),
        Err(EngineError::InvalidInput(_))
    ));
    let zero_trees = PixelClassifierParams {
        num_trees: 0,
        ..PixelClassifierParams::default()
    };
    assert!(matches!(
        train_pixel_classifier_from_mask(&[&img4], 4, 4, &two_mask, &zero_trees),
        Err(EngineError::InvalidInput(_))
    ));
    let no_feats = FeatureConfig {
        sigmas: vec![],
        include_raw: false,
        include_sobel: false,
        include_gaussian: false,
        include_gradient: false,
        include_log: false,
        include_hessian: false,
        include_local_std: false,
    };
    assert!(matches!(
        describe_features(1, &no_feats),
        Err(EngineError::InvalidInput(_))
    ));

    // Tiny 1x1 image (cannot have 2 distinct classes in mask -> clean error)
    assert!(matches!(
        train_pixel_classifier_from_mask(&[&[5.0]], 1, 1, &[1u8], &params),
        Err(EngineError::InvalidInput(_))
    ));

    // Tiny 2x1 and 2x2 images -> must work cleanly with no panics!
    let tiny_img = vec![10.0, 200.0];
    let tiny_mask = vec![1u8, 2u8];
    let tiny_run = train_and_predict_from_mask(&[&tiny_img], 2, 1, &tiny_mask, &params)
        .expect("2x1 tiny image should train and predict cleanly");
    assert_eq!(tiny_run.prediction.class_map.len(), 2);
    assert!(tiny_run
        .prediction
        .probabilities
        .iter()
        .all(|p| p.is_finite() && *p >= 0.0 && *p <= 1.0));

    // NaN / +Inf / -Inf inputs -> zero NaN propagation, valid probabilities summing to 1.0!
    let mut nan_img = vec![10.0_f64; 64];
    nan_img[32..64].fill(200.0);
    nan_img[0] = f64::NAN;
    nan_img[7] = f64::INFINITY;
    nan_img[40] = f64::NEG_INFINITY;
    let mut nan_mask = vec![0u8; 64];
    nan_mask[1..10].fill(1);
    nan_mask[45..55].fill(2);
    let nan_stack = extract_features(&[&nan_img], 8, 8, &params.features).unwrap();
    assert!(nan_stack
        .planes
        .iter()
        .all(|pl| pl.iter().all(|v| v.is_finite())));
    let nan_run = train_and_predict_from_mask(&[&nan_img], 8, 8, &nan_mask, &params).unwrap();
    assert!(nan_run
        .prediction
        .probabilities
        .iter()
        .all(|p| p.is_finite() && *p >= 0.0 && *p <= 1.0));

    // All-NaN image -> safe constant-fallback prediction with zero panics
    let all_nan = vec![f64::NAN; 16];
    let all_nan_run = train_and_predict_from_mask(&[&all_nan], 4, 4, &two_mask, &params).unwrap();
    assert!(all_nan_run
        .prediction
        .probabilities
        .iter()
        .all(|p| p.is_finite()));

    // Constant image -> safe prediction
    let const_run = train_and_predict_from_mask(&[&img4], 4, 4, &two_mask, &params).unwrap();
    assert!(const_run
        .prediction
        .probabilities
        .iter()
        .all(|p| p.is_finite()));

    // Tampered cyclic / out-of-bounds JSON model rejected safely
    let tampered = r#"{
      "schema_version": 1,
      "num_channels": 1,
      "class_ids": [1, 2],
      "feature_config": {
        "sigmas": [],
        "include_raw": true,
        "include_sobel": false,
        "include_gaussian": false,
        "include_gradient": false,
        "include_log": false,
        "include_hessian": false,
        "include_local_std": false
      },
      "feature_descriptors": [{"channel":0,"sigma":null,"kind":"raw_intensity","name":"c0_raw"}],
      "channel_norms": [{"mean":0.0,"std_dev":1.0,"inv_scale":1.0}],
      "num_trees": 1,
      "max_depth": 2,
      "min_samples_leaf": 1,
      "max_features_used": 1,
      "class_weight": "balanced",
      "seed": 42,
      "trees": [{"nodes":[{"type":"split","feature_index":0,"threshold":0.0,"left":0,"right":0}]}]
    }"#;
    assert!(matches!(
        TrainedPixelClassifier::from_json(tampered),
        Err(EngineError::InvalidInput(_))
    ));
}

#[test]
fn iso_mean_texture_vs_smooth_requires_and_leverages_multiscale_features() {
    // Class 1 (left half) and Class 2 (right half) share the EXACT SAME mean intensity (100.0),
    // differing only in local texture (high-frequency sinusoid -> LocalStdDev / Sobel / Hessian).
    let w = 96usize;
    let h = 96usize;
    let n = w * h;
    let mut img = vec![0.0_f64; n];
    let mut gt = vec![1u8; n];
    let mut brush = vec![0u8; n];
    let mut rng = deterministic_rng(4242);

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if x < 48 {
                gt[idx] = 1;
                img[idx] = 100.0 + 2.0 * next_normal_f64(&mut rng);
            } else {
                gt[idx] = 2;
                let tex = 42.0 * det_sin(TAU * (x as f64) / 4.0) * det_cos(TAU * (y as f64) / 4.0);
                img[idx] = 100.0 + tex + 2.0 * next_normal_f64(&mut rng);
            }
            if (8..36).contains(&x) && (40..46).contains(&y) {
                brush[idx] = 1;
            } else if (60..88).contains(&x) && (40..46).contains(&y) {
                brush[idx] = 2;
            }
        }
    }

    let params = PixelClassifierParams {
        num_trees: 30,
        seed: 2026,
        ..PixelClassifierParams::default()
    };
    let run = train_and_predict_from_mask(&[&img], w, h, &brush, &params).unwrap();
    let correct = run
        .prediction
        .class_map
        .iter()
        .zip(gt.iter())
        .filter(|(&p, &t)| p == t)
        .count();
    let acc = (correct as f64) / (n as f64);
    assert!(
        acc >= 0.95,
        "iso-mean texture separation should achieve >= 0.95 via multi-scale features, got {acc:.4}"
    );
    assert!(run.diagnostics.oob_accuracy >= 0.98);
    // Raw intensity alone cannot separate iso-mean regions cleanly; verify non-raw features carry
    // the dominant share of Gini importance.
    let raw_imp = run.diagnostics.feature_importances[0];
    assert!(
        raw_imp < 0.25,
        "expected spatial/texture features to dominate importance, but raw importance was {raw_imp:.4}"
    );
}

#[test]
fn cross_target_golden_hash_matches_wasm_bit_for_bit() {
    // Integer-exact 16x16 3-class grid shared identically with `v2-classifier-parity.test.ts`
    // to prove 0-bit Native <-> WASM drift across feature extraction, RF training, and inference.
    let w = 16usize;
    let h = 16usize;
    let mut img = vec![0.0_f64; w * h];
    let mut mask = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let val = if x >= 10 && y >= 10 {
                220.0
            } else if (5..11).contains(&y) {
                if (x + y) % 2 == 0 {
                    135.0
                } else {
                    85.0
                }
            } else {
                20.0
            };
            img[idx] = val;
            if y < 3 && (2..12).contains(&x) {
                mask[idx] = 1;
            } else if (6..9).contains(&y) && (2..8).contains(&x) {
                mask[idx] = 2;
            } else if (11..15).contains(&y) && (11..15).contains(&x) {
                mask[idx] = 3;
            }
        }
    }
    let params = PixelClassifierParams {
        features: FeatureConfig {
            sigmas: vec![1.0, 2.0],
            ..FeatureConfig::default()
        },
        num_trees: 20,
        max_depth: 8,
        min_samples_leaf: 1,
        max_features: None,
        class_weight: ClassWeightMode::Balanced,
        seed: 42,
    };
    let run = train_and_predict_from_mask(&[&img], w, h, &mask, &params).unwrap();
    let map_sha = hash_bytes_sha256(&run.prediction.class_map);
    let model_sha = hash_bytes_sha256(run.model.to_json().unwrap().as_bytes());
    eprintln!(
        "[v2_pixel_classifier] golden 16x16: class_map_sha256={map_sha} model_sha256={model_sha} oob={:.6}",
        run.diagnostics.oob_accuracy
    );
    assert!(run.diagnostics.oob_accuracy >= 0.95);
    assert_eq!(
        map_sha,
        "2641bb3febe9812c81fd681e2e1262ecab4e7e4050aaa60150f152b8b93df810"
    );
    assert_eq!(
        model_sha,
        "be5e97ebcb5b5619842e20fc8021736ed99cd08e04fa4efa5bcc31ac34483afd"
    );
}
