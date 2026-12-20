import { createHash } from 'node:crypto';
import { describe, expect, it } from 'vitest';
import {
  describePixelClassifierFeaturesWasm,
  predictPixelClassifierWasm,
  trainAndPredictPixelClassifierSamplesWasm,
  trainAndPredictPixelClassifierWasm,
  trainPixelClassifierFromMaskWasm,
  type BrushSample,
} from '../src/v2-classifier-bridge.js';

function buildSyntheticTissue128(): {
  width: number;
  height: number;
  image: Float64Array;
  groundTruth: Uint8Array;
  brushMask: Uint8Array;
} {
  const width = 128;
  const height = 128;
  const n = width * height;
  const image = new Float64Array(n);
  const groundTruth = new Uint8Array(n);
  const brushMask = new Uint8Array(n);

  const nuclei: Array<[number, number, number]> = [
    [24, 24, 9],
    [64, 26, 9],
    [102, 24, 9],
    [26, 64, 9],
    [66, 62, 9],
    [104, 66, 9],
    [24, 102, 9],
    [64, 104, 9],
    [102, 102, 9],
  ];

  // Deterministic LCG noise
  let state = 1337 >>> 0;
  const nextNoise = (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return (state / 0xffffffff - 0.5) * 6.0;
  };

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const idx = y * width + x;
      let inNuc = false;
      for (const [cx, cy, r] of nuclei) {
        const dx = x - cx;
        const dy = y - cy;
        if (dx * dx + dy * dy <= r * r) {
          inNuc = true;
          break;
        }
      }
      if (inNuc) {
        groundTruth[idx] = 3;
        image[idx] = 215 + nextNoise();
      } else if (Math.abs(y - (64 + 12 * Math.sin((2 * Math.PI * x) / 128))) < 30) {
        groundTruth[idx] = 2;
        const tex = 28 * Math.sin((2 * Math.PI * x) / 5) * Math.cos((2 * Math.PI * y) / 5);
        image[idx] = 112 + tex + nextNoise();
      } else {
        groundTruth[idx] = 1;
        image[idx] = 24 + nextNoise();
      }
    }
  }

  // Sparse strokes on background (interior + toward border), textured stroma, and 3 of 9 nuclei
  for (let y = 4; y < 8; y += 1) {
    for (let x = 10; x < 90; x += 1) {
      if (groundTruth[y * width + x] === 1) brushMask[y * width + x] = 1;
    }
  }
  for (let x = 44; x < 47; x += 1) {
    for (let y = 10; y < 44; y += 1) {
      if (groundTruth[y * width + x] === 1) brushMask[y * width + x] = 1;
    }
  }
  for (let y = 60; y < 64; y += 1) {
    for (let x = 36; x < 54; x += 1) {
      if (groundTruth[y * width + x] === 2) brushMask[y * width + x] = 2;
    }
    for (let x = 78; x < 92; x += 1) {
      if (groundTruth[y * width + x] === 2) brushMask[y * width + x] = 2;
    }
  }
  for (let x = 82; x < 85; x += 1) {
    for (let y = 30; y < 96; y += 1) {
      if (groundTruth[y * width + x] === 2) brushMask[y * width + x] = 2;
    }
  }
  for (const nucIdx of [0, 4, 8]) {
    const [cx, cy, r] = nuclei[nucIdx]!;
    for (let dx = -r; dx <= r; dx += 1) {
      for (let dy = -1; dy <= 1; dy += 1) {
        const idx = (cy + dy) * width + (cx + dx);
        if (groundTruth[idx] === 3) brushMask[idx] = 3;
      }
    }
    for (let dy = -r; dy <= r; dy += 1) {
      for (let dx = -1; dx <= 1; dx += 1) {
        const idx = (cy + dy) * width + (cx + dx);
        if (groundTruth[idx] === 3) brushMask[idx] = 3;
      }
    }
  }

  return { width, height, image, groundTruth, brushMask };
}

describe('Wave V2-2 Track 2B — Deterministic Random Forest Pixel Classifier (WASM)', () => {
  it('enumerates default multi-scale feature descriptors', async () => {
    const descs = await describePixelClassifierFeaturesWasm(1);
    // raw + sobel + 3 sigmas * (gauss + grad + log + 4 hessian + local_std) = 26
    expect(descs).toHaveLength(26);
    expect(descs[0]!.kind).toBe('raw_intensity');
    expect(descs[1]!.kind).toBe('sobel_gradient_magnitude');
    expect(descs.some((d) => d.kind === 'laplacian_of_gaussian')).toBe(true);
    expect(descs.some((d) => d.kind === 'hessian_lambda1')).toBe(true);
    expect(descs.some((d) => d.kind === 'hessian_determinant')).toBe(true);
    expect(descs.some((d) => d.kind === 'local_std_dev')).toBe(true);
  });

  it('trains & predicts a 3-class tissue phantom with >=95% accuracy, OOB >=95%, and valid probabilities', async () => {
    const { width, height, image, groundTruth, brushMask } = buildSyntheticTissue128();
    const run = await trainAndPredictPixelClassifierWasm([image], width, height, brushMask, {
      num_trees: 40,
      max_depth: 12,
      seed: 42,
    });

    expect(run.diagnostics.class_ids).toEqual([1, 2, 3]);
    expect(run.diagnostics.oob_accuracy).toBeGreaterThanOrEqual(0.95);
    expect(run.diagnostics.confusion_matrix).toHaveLength(3);
    const impSum = run.diagnostics.feature_importances.reduce((a, b) => a + b, 0);
    expect(impSum).toBeCloseTo(1.0, 6);

    const { classMap, probabilities, classProbabilityMaps, classIds } = run.prediction;
    expect(Array.from(classIds)).toEqual([1, 2, 3]);
    expect(classMap).toBeInstanceOf(Uint8Array);
    expect(classMap.length).toBe(width * height);
    expect(probabilities).toBeInstanceOf(Float32Array);
    expect(probabilities.length).toBe(3 * width * height);
    expect(classProbabilityMaps).toHaveLength(3);

    let correct = 0;
    for (let i = 0; i < width * height; i += 1) {
      if (classMap[i] === groundTruth[i]) correct += 1;
      const sum =
        classProbabilityMaps[0]![i]! + classProbabilityMaps[1]![i]! + classProbabilityMaps[2]![i]!;
      expect(Math.abs(sum - 1.0)).toBeLessThan(1e-5);
    }
    const accuracy = correct / (width * height);
    expect(accuracy).toBeGreaterThanOrEqual(0.95);
  });

  it('produces bit-for-bit identical predictions across repeated WASM runs, samples API, and JSON persistence', async () => {
    const { width, height, image, brushMask } = buildSyntheticTissue128();
    const params = { num_trees: 25, max_depth: 10, seed: 2026 };

    const run1 = await trainAndPredictPixelClassifierWasm([image], width, height, brushMask, params);
    const run2 = await trainAndPredictPixelClassifierWasm([image], width, height, brushMask, params);

    expect(run1.modelJson).toBe(run2.modelJson);
    expect(run1.prediction.summary.class_map_sha256).toBe(run2.prediction.summary.class_map_sha256);
    expect(run1.prediction.classMap).toEqual(run2.prediction.classMap);
    expect(run1.prediction.probabilities).toEqual(run2.prediction.probabilities);

    // JSON round-trip prediction parity (0 diff)
    const repred = await predictPixelClassifierWasm(run1.modelJson, [image], width, height);
    expect(repred.summary.class_map_sha256).toBe(run1.prediction.summary.class_map_sha256);
    expect(repred.classMap).toEqual(run1.prediction.classMap);
    expect(repred.probabilities).toEqual(run1.prediction.probabilities);

    // Explicit BrushSample[] API matches mask API bit-for-bit
    const samples: BrushSample[] = [];
    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        const cid = brushMask[y * width + x]!;
        if (cid !== 0) {
          samples.push({ x, y, class_id: cid });
        }
      }
    }
    const sampleRun = await trainAndPredictPixelClassifierSamplesWasm(
      [image],
      width,
      height,
      samples,
      params,
    );
    expect(sampleRun.modelJson).toBe(run1.modelJson);
    expect(sampleRun.prediction.classMap).toEqual(run1.prediction.classMap);
    expect(sampleRun.prediction.probabilities).toEqual(run1.prediction.probabilities);
  });

  it('supports multi-channel images and rejects degenerate <2 class masks safely', async () => {
    const w = 32;
    const h = 32;
    const n = w * h;
    const ch0 = new Float64Array(n);
    const ch1 = new Float64Array(n);
    const mask = new Uint8Array(n);
    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        const idx = y * w + x;
        ch0[idx] = x < 16 ? 200 : 15;
        ch1[idx] = y < 16 ? 200 : 15;
        if (x >= 4 && x < 10 && y >= 4 && y < 10) mask[idx] = 1;
        if (x >= 20 && x < 26 && y >= 4 && y < 10) mask[idx] = 2;
        if (x >= 4 && x < 10 && y >= 20 && y < 26) mask[idx] = 3;
      }
    }

    const trained = await trainPixelClassifierFromMaskWasm([ch0, ch1], w, h, mask, {
      features: { sigmas: [1.0, 2.0] },
      num_trees: 20,
      seed: 11,
    });
    expect(trained.diagnostics.oob_accuracy).toBeGreaterThanOrEqual(0.95);
    const pred = await predictPixelClassifierWasm(trained.modelJson, [ch0, ch1], w, h);
    expect(Array.from(pred.classIds)).toEqual([1, 2, 3]);
    expect(pred.classMap[5 * w + 5]).toBe(1);
    expect(pred.classMap[5 * w + 24]).toBe(2);
    expect(pred.classMap[24 * w + 5]).toBe(3);

    // Degenerate single-class mask throws cleanly
    const singleClassMask = new Uint8Array(n);
    singleClassMask[0] = 1;
    singleClassMask[1] = 1;
    await expect(
      trainPixelClassifierFromMaskWasm([ch0], w, h, singleClassMask),
    ).rejects.toThrow();

    // Empty mask throws cleanly
    await expect(
      trainPixelClassifierFromMaskWasm([ch0], w, h, new Uint8Array(n)),
    ).rejects.toThrow();
  });

  it('proves 0-bit Native <-> WASM parity against native Rust golden SHA-256 digests', async () => {
    const w = 16;
    const h = 16;
    const img = new Float64Array(w * h);
    const mask = new Uint8Array(w * h);
    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        const idx = y * w + x;
        img[idx] =
          x >= 10 && y >= 10
            ? 220
            : y >= 5 && y < 11
              ? (x + y) % 2 === 0
                ? 135
                : 85
              : 20;
        if (y < 3 && x >= 2 && x < 12) mask[idx] = 1;
        else if (y >= 6 && y < 9 && x >= 2 && x < 8) mask[idx] = 2;
        else if (y >= 11 && y < 15 && x >= 11 && x < 15) mask[idx] = 3;
      }
    }

    const run = await trainAndPredictPixelClassifierWasm([img], w, h, mask, {
      features: { sigmas: [1.0, 2.0] },
      num_trees: 20,
      max_depth: 8,
      min_samples_leaf: 1,
      class_weight: 'balanced',
      seed: 42,
    });

    const modelSha = createHash('sha256').update(run.modelJson, 'utf8').digest('hex');
    expect(run.prediction.summary.class_map_sha256).toBe(
      '2641bb3febe9812c81fd681e2e1262ecab4e7e4050aaa60150f152b8b93df810',
    );
    expect(modelSha).toBe('be5e97ebcb5b5619842e20fc8021736ed99cd08e04fa4efa5bcc31ac34483afd');
  });
});
