import { describe, expect, it } from 'vitest';
import {
  blendImageToImageTiles3dWasm,
  blendImageToImageTilesWasm,
  decodeBoundaryWatershed2dWasm,
  decodeInstanSeg2dWasm,
  decodeMicroSamMaskWasm,
  decodeNuclei3dBoundaryOffsetWasm,
  decodeSam2PromptWasm,
  decodeSpotiflow2dWasm,
  decodeSpotiflow3dWasm,
  decodeStarDist2dWasm,
  parseBioImageIoRdfYamlWasm,
  planOverlapTiles3dWasm,
  planOverlapTilesWasm,
  runDendriticSpinesWasm,
  runEmMitochondriaWasm,
  runExtractCellTableWasm,
  runOrganoidViabilityWasm,
  runSpatialMetricsWasm,
  runSpectralUnmixWasm,
  runStereologyCavalieriMasksWasm,
  segment3d25dOrthoStitchWasm,
  stitchTileInstances3dWasm,
  stitchTileInstancesWasm,
  validateOnnxManifestWasm,
  validateOnnxModelManifestWasm,
  verifyOnnxModelManifestAndBytesWasm,
  type ImageToImageTileInput,
  type OnnxManifestInput,
} from '../src/index.js';

const VALID_SHA256 = 'a'.repeat(64);

function makeCleanManifest(overrides: Partial<OnnxManifestInput> = {}): OnnxManifestInput {
  return {
    id: 'instanseg-2d-brightfield-nuclei-onnx',
    name: 'InstanSeg 2D Brightfield Nuclei',
    version: '1.0.0',
    license: 'Apache License 2.0',
    spdx_id: 'Apache-2.0',
    commercial_safe: true,
    expected_sha256: VALID_SHA256,
    size_mb: 15.8,
    tasks: ['nuclei_segmentation_he'],
    training_datasets: ['TNBC 2018 (CC-BY-4.0)', 'LyNSeC (CC-BY-4.0)'],
    citation: 'Goldsborough et al., InstanSeg (2024).',
    source_url: 'https://github.com/instanseg/instanseg',
    ...overrides,
  };
}

describe('ONNX Tier A Pure-Rust WASM Decoders & Manifest Firewall', () => {
  it('validates clean commercial-safe manifests and hard-rejects cellpose, deepcell, and laminar-b', async () => {
    const clean = await validateOnnxManifestWasm(makeCleanManifest());
    expect(clean.valid).toBe(true);
    expect(clean.reasons).toHaveLength(0);

    const blockedCases: Array<{ label: string; patch: Partial<OnnxManifestInput> }> = [
      {
        label: 'cellpose',
        patch: {
          id: 'custom-cellpose3-cyto',
          name: 'Cellpose3 Cyto Model',
          training_datasets: ['Cellpose3 generalist'],
        },
      },
      {
        label: 'deepcell',
        patch: {
          id: 'deepcell-mesmer-2d',
          name: 'DeepCell Mesmer',
          training_datasets: ['DeepCell Multiplex'],
        },
      },
      {
        label: 'laminar-b',
        patch: {
          id: 'spatial-laminar-b-model',
          name: 'Laminar-B Nuclei',
          training_datasets: ['Laminar-B restricted cohort'],
        },
      },
    ];

    for (const tc of blockedCases) {
      const report = await validateOnnxManifestWasm(makeCleanManifest(tc.patch));
      expect(report.valid, `expected ${tc.label} to be rejected`).toBe(false);
      expect(report.reasons.length).toBeGreaterThan(0);
    }
  });

  it('decodes synthetic 2-cell InstanSeg 2D embeddings into 2 distinct instances', async () => {
    const height = 32;
    const width = 32;
    const n = height * width;
    const seedMap = new Float32Array(n);
    const offsetY = new Float32Array(n);
    const offsetX = new Float32Array(n);
    const sigmaMap = new Float32Array(n).fill(2.5);

    const cells: Array<[number, number, number]> = [
      [10, 9, 4],
      [22, 23, 4],
    ];

    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        const idx = y * width + x;
        for (const [cy, cx, r] of cells) {
          const dy = cy - y;
          const dx = cx - x;
          const d2 = dy * dy + dx * dx;
          if (d2 <= r * r) {
            seedMap[idx] = Math.exp(-d2 / (2 * 2.2 * 2.2));
            offsetY[idx] = dy;
            offsetX[idx] = dx;
            sigmaMap[idx] = 2.0;
          }
        }
      }
    }

    const res = await decodeInstanSeg2dWasm(seedMap, offsetY, offsetX, sigmaMap, height, width, {
      seed_threshold: 0.7,
      cluster_threshold: 0.5,
      min_area_px: 10,
      max_cluster_radius_px: 8,
    });

    expect(res.width).toBe(width);
    expect(res.height).toBe(height);
    expect(res.object_count).toBe(2);
    expect(res.instances).toHaveLength(2);
    expect(res.labels).toBeInstanceOf(Uint32Array);
    expect(res.labels.length).toBe(n);

    const labelA = res.labels[10 * width + 9]!;
    const labelB = res.labels[22 * width + 23]!;
    expect(labelA).toBeGreaterThan(0);
    expect(labelB).toBeGreaterThan(0);
    expect(labelA).not.toBe(labelB);

    const centroids = res.instances
      .map((inst) => ({ y: inst.centroid_y, x: inst.centroid_x }))
      .sort((a, b) => a.y - b.y);
    expect(Math.abs(centroids[0]!.y - 10)).toBeLessThan(0.5);
    expect(Math.abs(centroids[0]!.x - 9)).toBeLessThan(0.5);
    expect(Math.abs(centroids[1]!.y - 22)).toBeLessThan(0.5);
    expect(Math.abs(centroids[1]!.x - 23)).toBeLessThan(0.5);
  });

  it('decodes Spotiflow 2D peaks with stereographic subpixel flow refinement', async () => {
    const height = 24;
    const width = 24;
    const n = height * width;
    const probMap = new Float32Array(n);
    const flowS0 = new Float32Array(n).fill(1.0);
    const flowS1 = new Float32Array(n);
    const flowS2 = new Float32Array(n);

    // Inverse stereographic projection: v = (s1, s2) / (1 + s0)
    // Forward projection from (dy, dx): r2 = dy^2 + dx^2; s0 = (1 - r2)/(1 + r2); s1 = 2*dy/(1 + r2); s2 = 2*dx/(1 + r2)
    const setSpot = (y: number, x: number, prob: number, dy: number, dx: number) => {
      const idx = y * width + x;
      probMap[idx] = prob;
      const r2 = dy * dy + dx * dx;
      flowS0[idx] = (1 - r2) / (1 + r2);
      flowS1[idx] = (2 * dy) / (1 + r2);
      flowS2[idx] = (2 * dx) / (1 + r2);
    };

    setSpot(6, 7, 0.95, 0.35, -0.25);
    setSpot(17, 16, 0.88, -0.4, 0.3);

    const res = await decodeSpotiflow2dWasm(probMap, flowS0, flowS1, flowS2, height, width, 0.5, 3);

    expect(res.width).toBe(width);
    expect(res.height).toBe(height);
    expect(res.spot_count).toBe(2);
    expect(res.spots).toHaveLength(2);
    expect(res.labels).toBeInstanceOf(Uint32Array);
    expect(res.labels.length).toBe(n);

    // Sorted by descending probability
    expect(res.spots[0]!.probability).toBeCloseTo(0.95, 4);
    expect(res.spots[0]!.y).toBeCloseTo(6.35, 4);
    expect(res.spots[0]!.x).toBeCloseTo(6.75, 4);
    expect(res.spots[1]!.probability).toBeCloseTo(0.88, 4);
    expect(res.spots[1]!.y).toBeCloseTo(16.6, 4);
    expect(res.spots[1]!.x).toBeCloseTo(16.3, 4);
  });

  it('blends overlapping CAREamics image-to-image tiles cleanly with 2D Hann weights', async () => {
    const fullH = 24;
    const fullW = 24;
    const tileSpecs = [
      { tile_index: 0, row: 0, col: 0, y0: 0, x0: 0, height: 16, width: 16, core_y0: 0, core_x0: 0, core_y1: 12, core_x1: 12 },
      { tile_index: 1, row: 0, col: 1, y0: 0, x0: 8, height: 16, width: 16, core_y0: 0, core_x0: 12, core_y1: 12, core_x1: 24 },
      { tile_index: 2, row: 1, col: 0, y0: 8, x0: 0, height: 16, width: 16, core_y0: 12, core_x0: 0, core_y1: 24, core_x1: 12 },
      { tile_index: 3, row: 1, col: 1, y0: 8, x0: 8, height: 16, width: 16, core_y0: 12, core_x0: 12, core_y1: 24, core_x1: 24 },
    ];

    const constantTiles: ImageToImageTileInput[] = tileSpecs.map((spec) => ({
      tile: spec,
      plane: new Float32Array(spec.height * spec.width).fill(42.5),
    }));

    const blended = await blendImageToImageTilesWasm(constantTiles, fullH, fullW);
    expect(blended).toBeInstanceOf(Float32Array);
    expect(blended.length).toBe(fullH * fullW);
    for (let i = 0; i < blended.length; i += 1) {
      expect(Number.isFinite(blended[i]!)).toBe(true);
      expect(blended[i]!).toBeCloseTo(42.5, 4);
    }

    // Smooth cross-tile blend when left/right tiles have distinct intensities
    const rampTiles: ImageToImageTileInput[] = tileSpecs.map((spec) => ({
      tile: spec,
      plane: new Float32Array(spec.height * spec.width).fill(spec.col === 0 ? 10.0 : 30.0),
    }));
    const rampBlended = await blendImageToImageTilesWasm(rampTiles, fullH, fullW);
    expect(rampBlended[0]!).toBeCloseTo(10.0, 3);
    expect(rampBlended[fullW - 1]!).toBeCloseTo(30.0, 3);
    // Mid-overlap column x = 12 should smoothly transition between 10 and 30
    expect(rampBlended[12]!).toBeGreaterThan(12.0);
    expect(rampBlended[12]!).toBeLessThan(28.0);
  });

  it('separates adjacent cells across a boundary ridge via PanSeg boundary watershed 2D', async () => {
    const height = 24;
    const width = 24;
    const n = height * width;
    const fgProb = new Float32Array(n);
    const boundaryProb = new Float32Array(n);

    // One large foreground rectangle split vertically at x = 11..12 by a high-probability boundary ridge
    for (let y = 4; y < 20; y += 1) {
      for (let x = 3; x < 21; x += 1) {
        const idx = y * width + x;
        fgProb[idx] = 0.92;
        if (x === 11 || x === 12) {
          boundaryProb[idx] = 0.95;
        } else {
          boundaryProb[idx] = 0.05;
        }
      }
    }

    const res = await decodeBoundaryWatershed2dWasm(fgProb, boundaryProb, height, width, 0.5, 16);

    expect(res.width).toBe(width);
    expect(res.height).toBe(height);
    expect(res.object_count).toBe(2);
    expect(res.instances).toHaveLength(2);
    expect(res.labels).toBeInstanceOf(Uint32Array);
    expect(res.labels.length).toBe(n);

    const leftLabel = res.labels[12 * width + 7]!;
    const rightLabel = res.labels[12 * width + 16]!;
    expect(leftLabel).toBeGreaterThan(0);
    expect(rightLabel).toBeGreaterThan(0);
    expect(leftLabel).not.toBe(rightLabel);

    const sorted = [...res.instances].sort((a, b) => a.centroid_x - b.centroid_x);
    expect(sorted[0]!.centroid_x).toBeLessThan(11);
    expect(sorted[1]!.centroid_x).toBeGreaterThan(12);
  });

  it('exposes all 6 v2_onnx WASM functions via v2-onnx-bridge.ts', async () => {
    const manifestReport = await validateOnnxModelManifestWasm(makeCleanManifest());
    expect(manifestReport.valid).toBe(true);

    const bytes = new Uint8Array([0x08, 0x07, 0x12, 0x04, 0x74, 0x65, 0x73, 0x74]);
    const crypto = await import('node:crypto');
    const actualSha = crypto.createHash('sha256').update(bytes).digest('hex');
    const verified = await verifyOnnxModelManifestAndBytesWasm(
      makeCleanManifest({ expected_sha256: actualSha }),
      bytes,
    );
    expect(verified.sha256).toBe(actualSha);
    expect(verified.byte_len).toBe(bytes.byteLength);

    await expect(
      verifyOnnxModelManifestAndBytesWasm(makeCleanManifest({ expected_sha256: '0'.repeat(64) }), bytes),
    ).rejects.toThrow();

    // decodeStarDist2dWasm
    const h = 16;
    const w = 16;
    const nRays = 8;
    const prob = new Float32Array(h * w);
    prob[8 * w + 8] = 0.95;
    const dist = new Float32Array(nRays * h * w).fill(3.5);
    const sd = await decodeStarDist2dWasm(prob, dist, h, w, nRays, {
      prob_thresh: 0.5,
      min_area_px: 4,
    });
    expect(sd.object_count).toBe(1);
    expect(sd.labels).toBeInstanceOf(Uint32Array);

    // decodeMicroSamMaskWasm
    const logits = new Float32Array(16).fill(-2.0);
    logits[5] = 4.0;
    logits[6] = 4.0;
    logits[9] = 4.0;
    logits[10] = 4.0;
    const sam = await decodeMicroSamMaskWasm(logits, 4, 4, 8, 8, { predictedIou: 0.92 });
    expect(sam.object_count).toBeGreaterThanOrEqual(1);
    expect(sam.mask).toBeInstanceOf(Uint8Array);
    expect(sam.labels).toBeInstanceOf(Uint32Array);

    // planOverlapTilesWasm + stitchTileInstancesWasm
    const tiles = await planOverlapTilesWasm(32, 32, 20, 4);
    expect(tiles.length).toBeGreaterThanOrEqual(4);
    const stitched = await stitchTileInstancesWasm(
      32,
      32,
      tiles.map((tile, idx) => {
        const labels = new Uint32Array(tile.height * tile.width);
        const cy = Math.floor(tile.height / 2);
        const cx = Math.floor(tile.width / 2);
        labels[cy * tile.width + cx] = idx + 1;
        return { tile, labels };
      }),
      0.5,
    );
    expect(stitched.height).toBe(32);
    expect(stitched.width).toBe(32);
    expect(stitched.labels).toBeInstanceOf(Uint32Array);
    expect(stitched.object_count).toBeGreaterThanOrEqual(1);
  });

  it('validates wasm-bridge dimensions/matrix/seed and preserves label 256 in binary mask conversion', async () => {
    await expect(
      runExtractCellTableWasm({
        nucLabels: new Uint32Array(4),
        width: 0,
        height: 4,
        pixelSizeUm: 0.5,
        channels: [],
      }),
    ).rejects.toThrow(RangeError);

    await expect(
      runSpectralUnmixWasm(
        [new Float64Array(4), new Float64Array(4)],
        [
          [1, 0],
          [0, 1, 2],
        ],
        2,
        2,
      ),
    ).rejects.toThrow(RangeError);

    await expect(
      runSpectralUnmixWasm([new Float64Array(4)], [[1]], -2, 2),
    ).rejects.toThrow(RangeError);

    await expect(
      runSpatialMetricsWasm({
        pointsA: [[1, 1]],
        tissueMask: new Uint8Array(16).fill(1),
        maskWidth: 4,
        maskHeight: 4,
        pixelSizeUm: 1,
        radiiUm: [2],
        seed: -1,
      }),
    ).rejects.toThrow(RangeError);

    await expect(
      runSpatialMetricsWasm({
        pointsA: [[1, 1]],
        tissueMask: new Uint8Array(16).fill(1),
        maskWidth: 4,
        maskHeight: 4,
        pixelSizeUm: 1,
        radiiUm: [2],
        seed: 1.5,
      }),
    ).rejects.toThrow(RangeError);

    // Binary mask label 256 must NOT wrap mod-256 to 0
    const mask256 = new Array<number>(16 * 16).fill(0);
    for (let y = 4; y < 12; y += 1) {
      for (let x = 4; x < 12; x += 1) {
        mask256[y * 16 + x] = 256;
      }
    }
    const calcein = new Float32Array(16 * 16).fill(10);
    const pi = new Float32Array(16 * 16).fill(2);
    const org = await runOrganoidViabilityWasm(calcein, pi, 16, 16, { organoidMask: mask256 });
    expect(org.detected).toBe(true);
    expect(org.area_px).toBe(64);

    const cav = await runStereologyCavalieriMasksWasm(mask256, 1, 16, 16, {
      section_spacing_um: 10,
      pixel_size_um: 1,
      grid_spacing_px: 2,
    });
    expect(cav.total_points).toBeGreaterThan(0);

    const mitoMask = new Uint32Array(16 * 16);
    for (let y = 5; y < 10; y += 1) {
      for (let x = 5; x < 10; x += 1) {
        mitoMask[y * 16 + x] = 1;
      }
    }
    const erMask256 = new Array<number>(16 * 16).fill(0);
    for (let y = 5; y < 10; y += 1) {
      erMask256[y * 16 + 10] = 256;
    }
    const em = await runEmMitochondriaWasm(mitoMask, 16, 16, { erMask: erMask256 });
    expect(em.has_er_mask).toBe(true);
    expect(em.mito_in_er_contact_count).toBeGreaterThanOrEqual(1);

    const dendrite256 = new Array<number>(20 * 20).fill(0);
    for (let x = 2; x < 18; x += 1) {
      dendrite256[10 * 20 + x] = 256;
      dendrite256[11 * 20 + x] = 256;
    }
    const spines = await runDendriticSpinesWasm(dendrite256, 20, 20, { shaftMask: dendrite256 });
    expect(spines.dendrite_length_um).toBeGreaterThan(0);
  });

  it('exposes all new 3D, 2.5D, SAM2, and BioImage.IO v2_onnx WASM wrappers', async () => {
    // 1. planOverlapTiles3dWasm + stitchTileInstances3dWasm + blendImageToImageTiles3dWasm
    const tiles3d = await planOverlapTiles3dWasm(12, 16, 16, [8, 12, 12], [2, 2, 2]);
    expect(tiles3d.length).toBeGreaterThanOrEqual(4);

    const stitched3d = await stitchTileInstances3dWasm(
      12,
      16,
      16,
      tiles3d.map((tile, idx) => {
        const labels = new Uint32Array(tile.depth * tile.height * tile.width);
        const cz = Math.floor(tile.depth / 2);
        const cy = Math.floor(tile.height / 2);
        const cx = Math.floor(tile.width / 2);
        labels[cz * tile.height * tile.width + cy * tile.width + cx] = idx + 1;
        return { tile, labels };
      }),
      0.5,
    );
    expect(stitched3d.depth).toBe(12);
    expect(stitched3d.labels).toBeInstanceOf(Uint32Array);
    expect(stitched3d.object_count).toBeGreaterThanOrEqual(1);

    const blended3d = await blendImageToImageTiles3dWasm(
      12,
      16,
      16,
      tiles3d.map((tile) => ({
        tile,
        volume: new Float32Array(tile.depth * tile.height * tile.width).fill(7.5),
      })),
    );
    expect(blended3d).toBeInstanceOf(Float32Array);
    expect(blended3d.length).toBe(12 * 16 * 16);
    expect(blended3d[0]).toBeCloseTo(7.5, 4);

    // 2. segment3d25dOrthoStitchWasm
    const d = 4;
    const h = 12;
    const w = 12;
    const xyLabels = new Uint32Array(d * h * w);
    for (let z = 0; z < d; z += 1) {
      for (let y = 4; y < 8; y += 1) {
        for (let x = 4; x < 8; x += 1) {
          xyLabels[z * h * w + y * w + x] = z + 1;
        }
      }
    }
    const stitchedOrtho = await segment3d25dOrthoStitchWasm(xyLabels, d, h, w, {
      params: { iou_thresh: 0.3, min_z_slices: 2, min_voxel_count: 8 },
    });
    expect(stitchedOrtho.object_count).toBe(1);
    expect(stitchedOrtho.labels).toBeInstanceOf(Uint32Array);
    expect(stitchedOrtho.stitched_links).toBeGreaterThanOrEqual(3);

    // 3. decodeNuclei3dBoundaryOffsetWasm (2-channel [fg, boundary] with 2 separated 3D nuclei)
    const nd = 10;
    const nh = 16;
    const nw = 16;
    const volLen = nd * nh * nw;
    const out2ch = new Float32Array(2 * volLen);
    for (let z = 2; z < 8; z += 1) {
      for (let y = 5; y < 11; y += 1) {
        for (let x = 2; x < 7; x += 1) {
          out2ch[z * nh * nw + y * nw + x] = 0.95;
        }
        for (let x = 9; x < 14; x += 1) {
          out2ch[z * nh * nw + y * nw + x] = 0.95;
        }
      }
    }
    const nuc3d = await decodeNuclei3dBoundaryOffsetWasm(out2ch, 2, nd, nh, nw, [0.5, 0.5, 1.0], {
      fg_thresh: 0.5,
      min_voxels: 8,
    });
    expect(nuc3d.object_count).toBe(2);
    expect(nuc3d.labels).toBeInstanceOf(Uint32Array);
    expect(nuc3d.instances).toHaveLength(2);

    // 4. decodeSpotiflow3dWasm
    const sd = 8;
    const sh = 12;
    const sw = 12;
    const sdhw = sd * sh * sw;
    const sProb = new Float32Array(sdhw);
    const sFlow = new Float32Array(4 * sdhw);
    sFlow.fill(1.0, 0, sdhw);
    sProb[4 * sh * sw + 6 * sw + 6] = 0.96;
    const sf3d = await decodeSpotiflow3dWasm(sProb, sFlow, sd, sh, sw, { prob_thresh: 0.5 });
    expect(sf3d.spot_count).toBe(1);
    expect(sf3d.spots[0]?.z).toBeCloseTo(4, 1);

    // 5. decodeSam2PromptWasm
    const multiLogits = new Float32Array(2 * 16).fill(-2.0);
    for (const idx of [5, 6, 9, 10]) {
      multiLogits[16 + idx] = 4.0;
    }
    const sam2 = await decodeSam2PromptWasm(
      multiLogits,
      new Float32Array([0.4, 0.95]),
      2,
      4,
      4,
      8,
      8,
      { points: [{ x: 4, y: 4, positive: true }] },
    );
    expect(sam2.selected_mask_index).toBe(1);
    expect(sam2.area_px).toBeGreaterThan(0);
    expect(sam2.mask).toBeInstanceOf(Uint8Array);
    expect(sam2.contours.length).toBeGreaterThan(0);

    // 6. parseBioImageIoRdfYamlWasm
    const rdfYaml = `
name: "Test MIT BioImage.IO Model"
license: MIT
inputs:
  - name: raw
    axes: bcyx
outputs:
  - name: mask
    axes: bcyx
weights:
  onnx:
    source: https://example.org/model.onnx
    sha256: ${VALID_SHA256}
`;
    const parsedRdf = await parseBioImageIoRdfYamlWasm(rdfYaml, false);
    expect(parsedRdf.name).toBe('Test MIT BioImage.IO Model');
    expect(parsedRdf.onnx_sha256).toBe(VALID_SHA256);
    expect(parsedRdf.validation.valid).toBe(true);
  });
});
