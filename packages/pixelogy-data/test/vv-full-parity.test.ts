import { execFileSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import {
  clusterPatchEmbeddingsWasm,
  computeEmbeddingPcaRgbWasm,
  computeTumorMarginBandsWasm,
  decodeImageJRoiWasm,
  decodeImageJRoiZipWasm,
  encodeImageJRoiWasm,
  encodeImageJRoiZipWasm,
  extractCellFeaturesWasm,
  extractPatchEmbeddingsWasm,
  findSimilarTissueWasm,
  initPixelogyWasm,
  predictAttentionMilWasm,
  rasterizePolygonMaskWasm,
  registerSerialSlidesWasm,
  runSmartTissueWandWasm,
  sniffFormatWasm,
  trainAttentionMilWasm,
  trainValidateCellPhenotyperWasm,
  transferPolygonsWasm,
  warpPlaneToFixedWasm,
  type ImageJRoi,
  type ImageJRoiType,
  type SlideEmbeddingBag,
} from '../src/index.js';

const testDir = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(testDir, '../../..');
const cliCandidates = [
  path.join(repoRoot, 'target', 'release', 'pixelogy-hpc'),
  path.join(repoRoot, 'target', 'debug', 'pixelogy-hpc'),
];
const cliBinary = cliCandidates.find((p) => fs.existsSync(p)) ?? null;

const tempDirs: string[] = [];

function makeTempDir(prefix: string): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

/**
 * Write an uncompressed baseline little-endian 8-bit TIFF (grayscale or RGB)
 * with optional OME/TIFF XResolution/YResolution calibration in pixels per cm
 * (so `pixelogy-codecs` decodes the exact pixels without any lossy compression).
 */
function writeUncompressedTiff8(
  filePath: string,
  width: number,
  height: number,
  channels: Uint8Array[],
): void {
  const spp = channels.length;
  if (spp !== 1 && spp !== 3) {
    throw new Error(`Unsupported samples per pixel: ${spp}`);
  }
  const pixelBytes = width * height * spp;
  const interleaved = new Uint8Array(pixelBytes);
  if (spp === 1) {
    interleaved.set(channels[0]!);
  } else {
    for (let i = 0; i < width * height; i += 1) {
      interleaved[i * 3] = channels[0]![i]!;
      interleaved[i * 3 + 1] = channels[1]![i]!;
      interleaved[i * 3 + 2] = channels[2]![i]!;
    }
  }

  const numEntries = 10;
  const headerSize = 8;
  const ifdSize = 2 + numEntries * 12 + 4;
  const bpsOffset = headerSize + ifdSize;
  const bpsExtraSize = spp === 3 ? 6 : 0;
  const stripOffset = bpsOffset + bpsExtraSize;
  const totalSize = stripOffset + pixelBytes;
  const buf = new ArrayBuffer(totalSize);
  const bytes = new Uint8Array(buf);
  const dv = new DataView(buf);

  // Little-endian TIFF header
  bytes[0] = 0x49;
  bytes[1] = 0x49;
  dv.setUint16(2, 42, true);
  dv.setUint32(4, headerSize, true);

  let pos = headerSize;
  dv.setUint16(pos, numEntries, true);
  pos += 2;

  const writeTag = (tag: number, type: number, count: number, valueOrOffset: number) => {
    dv.setUint16(pos, tag, true);
    dv.setUint16(pos + 2, type, true);
    dv.setUint32(pos + 4, count, true);
    if (type === 3 && count === 1) {
      dv.setUint16(pos + 8, valueOrOffset, true);
      dv.setUint16(pos + 10, 0, true);
    } else {
      dv.setUint32(pos + 8, valueOrOffset, true);
    }
    pos += 12;
  };

  // Tags must be in ascending order
  writeTag(256, 4, 1, width); // ImageWidth
  writeTag(257, 4, 1, height); // ImageLength
  if (spp === 3) {
    writeTag(258, 3, 3, bpsOffset); // BitsPerSample
  } else {
    writeTag(258, 3, 1, 8);
  }
  writeTag(259, 3, 1, 1); // Compression = None
  writeTag(262, 3, 1, spp === 3 ? 2 : 1); // PhotometricInterpretation = RGB / MinIsBlack
  writeTag(273, 4, 1, stripOffset); // StripOffsets
  writeTag(277, 3, 1, spp); // SamplesPerPixel
  writeTag(278, 4, 1, height); // RowsPerStrip
  writeTag(279, 4, 1, pixelBytes); // StripByteCounts
  writeTag(284, 3, 1, 1); // PlanarConfiguration = Chunky

  // Next IFD = 0
  dv.setUint32(pos, 0, true);

  if (spp === 3) {
    dv.setUint16(bpsOffset, 8, true);
    dv.setUint16(bpsOffset + 2, 8, true);
    dv.setUint16(bpsOffset + 4, 8, true);
  }
  bytes.set(interleaved, stripOffset);
  fs.writeFileSync(filePath, bytes);
}

function runCliJson(args: string[]): Record<string, unknown> {
  if (!cliBinary) {
    throw new Error('pixelogy-hpc binary not built');
  }
  const stdout = execFileSync(cliBinary, args, {
    cwd: repoRoot,
    encoding: 'utf8',
    maxBuffer: 16 * 1024 * 1024,
    timeout: 60_000,
  });
  return JSON.parse(stdout) as Record<string, unknown>;
}

/** Deterministic 3-channel synthetic tissue image (96x96) with two distinct morphological regions. */
function makeSyntheticTissueRgb(width = 96, height = 96): [Uint8Array, Uint8Array, Uint8Array] {
  const n = width * height;
  const r = new Uint8Array(n);
  const g = new Uint8Array(n);
  const b = new Uint8Array(n);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const idx = y * width + x;
      const inBorder = x < 4 || y < 4 || x >= width - 4 || y >= height - 4;
      if (inBorder) {
        r[idx] = 246;
        g[idx] = 246;
        b[idx] = 246;
      } else if (x < width / 2) {
        // Hematoxylin-rich tumor nest (blue-purple with cellular texture)
        const wave = ((x * 7 + y * 5) % 19) - 9;
        r[idx] = Math.max(0, Math.min(255, 105 + wave));
        g[idx] = Math.max(0, Math.min(255, 85 + wave));
        b[idx] = Math.max(0, Math.min(255, 178 + Math.floor(wave / 2)));
      } else {
        // Eosin/stroma region (pinkish-tan with distinct texture)
        const wave = ((x * 3 + y * 11) % 15) - 7;
        r[idx] = Math.max(0, Math.min(255, 205 + wave));
        g[idx] = Math.max(0, Math.min(255, 130 + wave));
        b[idx] = Math.max(0, Math.min(255, 145 + wave));
      }
    }
  }
  return [r, g, b];
}

/** Deterministic grayscale tissue plane with asymmetric structural landmarks for registration testing. */
function makeRegistrationPair(width = 80, height = 80, shiftX = 3, shiftY = -2): {
  fixed: Uint8Array;
  moving: Uint8Array;
} {
  const sampleVal = (x: number, y: number): number => {
    const cx1 = 26;
    const cy1 = 28;
    const cx2 = 54;
    const cy2 = 48;
    const cx3 = 34;
    const cy3 = 58;
    const g1 = 160 * Math.exp(-((x - cx1) ** 2 + (y - cy1) ** 2) / 55);
    const g2 = 130 * Math.exp(-((x - cx2) ** 2 + (y - cy2) ** 2) / 80);
    const g3 = 110 * Math.exp(-((x - cx3) ** 2 + (y - cy3) ** 2) / 36);
    const ridge = Math.abs(x - 40) < 3 && y > 16 && y < 64 ? 65 : 0;
    return Math.max(0, Math.min(255, Math.round(25 + g1 + g2 + g3 + ridge)));
  };

  const fixed = new Uint8Array(width * height);
  const moving = new Uint8Array(width * height);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      fixed[y * width + x] = sampleVal(x, y);
      moving[y * width + x] = sampleVal(x - shiftX, y - shiftY);
    }
  }
  return { fixed, moving };
}

beforeAll(async () => {
  await initPixelogyWasm();
}, 60_000);

afterAll(() => {
  while (tempDirs.length > 0) {
    const d = tempDirs.pop()!;
    fs.rmSync(d, { recursive: true, force: true });
  }
});

describe('Full V0.2.3 Pathology AI & ROI Interop Native <-> WASM Parity Suite', () => {
  it('matches CLI and WASM for findSimilarTissueWasm, PCA RGB, and tissue clustering', async () => {
    const width = 96;
    const height = 96;
    const [r, g, b] = makeSyntheticTissueRgb(width, height);

    const gridA = await extractPatchEmbeddingsWasm([r, g, b], width, height, 16, true);
    const gridB = await extractPatchEmbeddingsWasm([r, g, b], width, height, 16, true);
    expect(gridA).toEqual(gridB);
    expect(gridA.grid_cols).toBe(6);
    expect(gridA.grid_rows).toBe(6);
    expect(gridA.tissue_patch_count).toBeGreaterThanOrEqual(8);

    const pos: Array<[number, number]> = [[24, 48]];
    const neg: Array<[number, number]> = [[72, 48]];
    const simWasm = await findSimilarTissueWasm(gridA, pos, neg, 24);
    const simWasmRepeat = await findSimilarTissueWasm(gridA, pos, neg, 24);
    expect(simWasm).toEqual(simWasmRepeat);
    expect(simWasm.top_matches.length).toBeGreaterThan(0);

    const pcaWasm = await computeEmbeddingPcaRgbWasm(gridA, 42);
    const clusterWasm = await clusterPatchEmbeddingsWasm(gridA, 3, 42);
    expect(pcaWasm.explained_variance_ratio).toHaveLength(3);
    expect(clusterWasm.k).toBe(3);

    if (cliBinary) {
      const tmp = makeTempDir('pixelogy-vv-sim-');
      const tifPath = path.join(tmp, 'tissue_rgb.tif');
      writeUncompressedTiff8(tifPath, width, height, [r, g, b]);

      const cliOut = runCliJson([
        'v2',
        '--json',
        'similar-tissue',
        tifPath,
        '--positive',
        JSON.stringify(pos),
        '--negative',
        JSON.stringify(neg),
        '--patch-size',
        '16',
        '--clusters',
        '3',
        '--brightfield',
      ]);
      const cliRes = cliOut.result as {
        grid_cols: number;
        grid_rows: number;
        tissue_patch_count: number;
        mean_tissue_similarity: number;
        high_similarity_fraction: number;
        top_matches: Array<{ patch_index: number; similarity: number }>;
        pca_explained_variance_ratio: [number, number, number];
        clusters: { k: number; mean_intra_cosine: number } | null;
      };

      expect(cliRes.grid_cols).toBe(gridA.grid_cols);
      expect(cliRes.grid_rows).toBe(gridA.grid_rows);
      expect(cliRes.tissue_patch_count).toBe(gridA.tissue_patch_count);
      expect(cliRes.mean_tissue_similarity).toBeCloseTo(simWasm.mean_tissue_similarity, 9);
      expect(cliRes.high_similarity_fraction).toBeCloseTo(simWasm.high_similarity_fraction, 9);
      expect(cliRes.top_matches.length).toBe(simWasm.top_matches.length);
      for (let i = 0; i < Math.min(8, cliRes.top_matches.length); i += 1) {
        expect(cliRes.top_matches[i]!.patch_index).toBe(simWasm.top_matches[i]!.patch_index);
        expect(cliRes.top_matches[i]!.similarity).toBeCloseTo(simWasm.top_matches[i]!.similarity, 9);
      }
      for (let k = 0; k < 3; k += 1) {
        expect(cliRes.pca_explained_variance_ratio[k]).toBeCloseTo(
          pcaWasm.explained_variance_ratio[k]!,
          9,
        );
      }
      expect(cliRes.clusters).not.toBeNull();
      expect(cliRes.clusters!.mean_intra_cosine).toBeCloseTo(clusterWasm.mean_intra_cosine, 9);
    }
  });

  it('matches CLI and WASM for computeTumorMarginBandsWasm and enforces calibrated vs uncalibrated rules', async () => {
    const width = 96;
    const height = 96;
    const polygon: Array<[number, number]> = [
      [20, 20],
      [60, 20],
      [60, 60],
      [20, 60],
    ];
    const edges = [-15, 0, 15, 30];
    const cells = [
      { x_px: 40, y_px: 40, phenotype: 'Tumor' },
      { x_px: 52, y_px: 40, phenotype: 'Tumor' },
      { x_px: 68, y_px: 40, phenotype: 'CD8_T' },
      { x_px: 80, y_px: 40, phenotype: 'CD8_T' },
    ];

    const mask = await rasterizePolygonMaskWasm(polygon, width, height);
    expect(mask.length).toBe(width * height);

    // 1. Calibrated mode (0.5 um/px) produces physical mm^2 and cells/mm^2
    const calReport = await computeTumorMarginBandsWasm(mask, width, height, 0.5, edges, cells);
    expect(calReport.calibration_status).toBe('calibrated');
    expect(calReport.distance_units).toBe('um');
    expect(calReport.ruo_notice).toContain('Research Use Only');
    expect(calReport.bands).toHaveLength(3);
    expect(calReport.region_area_mm2).not.toBeNull();
    expect(calReport.bands.some((band) => band.cells_per_mm2 !== null && band.cells_per_mm2 > 0)).toBe(true);

    // 2. Uncalibrated mode refuses physical mm^2 / cells/mm^2
    const uncalReport = await computeTumorMarginBandsWasm(mask, width, height, null, edges, cells);
    expect(uncalReport.calibration_status).toBe('refused');
    expect(uncalReport.distance_units).toBe('px');
    expect(uncalReport.region_area_mm2).toBeNull();
    for (const band of uncalReport.bands) {
      expect(band.cells_per_mm2).toBeNull();
    }

    // 3. Exact Native CLI parity against uncalibrated baseline TIFF
    if (cliBinary) {
      const tmp = makeTempDir('pixelogy-vv-margin-');
      const tifPath = path.join(tmp, 'blank_u8.tif');
      writeUncompressedTiff8(tifPath, width, height, [new Uint8Array(width * height).fill(128)]);
      const cliOut = runCliJson([
        'v2',
        '--json',
        'tumor-margin-bands',
        tifPath,
        '--polygon',
        JSON.stringify(polygon),
        '--edges',
        JSON.stringify(edges),
        '--cells',
        JSON.stringify(cells),
      ]);
      const cliRes = cliOut.result as typeof uncalReport;
      expect(cliRes.calibration_status).toBe(uncalReport.calibration_status);
      expect(cliRes.region_area_px).toBe(uncalReport.region_area_px);
      expect(cliRes.bands.length).toBe(uncalReport.bands.length);
      for (let i = 0; i < cliRes.bands.length; i += 1) {
        expect(cliRes.bands[i]!.total_cells).toBe(uncalReport.bands[i]!.total_cells);
        expect(cliRes.bands[i]!.area_px).toBe(uncalReport.bands[i]!.area_px);
      }
    }
  });

  it('matches CLI and WASM for registerSerialSlidesWasm, warpPlaneToFixedWasm, and transferPolygonsWasm', async () => {
    const width = 80;
    const height = 80;
    const { fixed, moving } = makeRegistrationPair(width, height, 3, -2);

    const cfg = { max_rotation_deg: 6, enable_nonrigid: false };
    const trWasm = await registerSerialSlidesWasm([fixed], width, height, [moving], width, height, cfg);
    const trWasmRepeat = await registerSerialSlidesWasm([fixed], width, height, [moving], width, height, cfg);
    expect(trWasm).toEqual(trWasmRepeat);
    expect(trWasm.ncc_after_rigid).toBeGreaterThan(trWasm.ncc_before);
    expect(trWasm.ncc_after_rigid).toBeGreaterThan(0.95);

    const warped = await warpPlaneToFixedWasm(moving, trWasm);
    expect(warped).toBeInstanceOf(Float64Array);
    expect(warped.length).toBe(width * height);

    const polys = [{ name: 'Lesion_A', vertices: [[20, 20], [50, 20], [50, 50], [20, 50]] as Array<[number, number]> }];
    const transferred = await transferPolygonsWasm(trWasm, polys, true);
    expect(transferred).toHaveLength(1);
    expect(transferred[0]!.vertices).toHaveLength(4);

    if (cliBinary) {
      const tmp = makeTempDir('pixelogy-vv-reg-');
      const fixedPath = path.join(tmp, 'fixed.tif');
      const movingPath = path.join(tmp, 'moving.tif');
      writeUncompressedTiff8(fixedPath, width, height, [fixed]);
      writeUncompressedTiff8(movingPath, width, height, [moving]);

      const cliOut = runCliJson([
        'v2',
        '--json',
        'register-slides',
        '--fixed',
        fixedPath,
        '--moving',
        movingPath,
        '--max-rotation-deg',
        '6',
        '--rigid-only',
      ]);
      const cliTr = cliOut.result as typeof trWasm;
      expect(cliTr.rotation_deg).toBeCloseTo(trWasm.rotation_deg, 9);
      expect(cliTr.tx_px).toBeCloseTo(trWasm.tx_px, 9);
      expect(cliTr.ty_px).toBeCloseTo(trWasm.ty_px, 9);
      expect(cliTr.ncc_before).toBeCloseTo(trWasm.ncc_before, 9);
      expect(cliTr.ncc_after_rigid).toBeCloseTo(trWasm.ncc_after_rigid, 9);
    }
  });

  it('matches CLI and WASM for runSmartTissueWandWasm', async () => {
    const width = 96;
    const height = 96;
    const [r, g, b] = makeSyntheticTissueRgb(width, height);
    const seeds: Array<[number, number]> = [[24, 48]];

    const wandWasm = await runSmartTissueWandWasm([r, g, b], width, height, seeds, {
      tolerance: 2.4,
      edge_weight: 0.65,
    });
    const wandRepeat = await runSmartTissueWandWasm([r, g, b], width, height, seeds, {
      tolerance: 2.4,
      edge_weight: 0.65,
    });
    expect(wandWasm).toEqual(wandRepeat);
    expect(wandWasm.area_px).toBeGreaterThan(200);
    expect(wandWasm.polygon.length).toBeGreaterThanOrEqual(3);

    if (cliBinary) {
      const tmp = makeTempDir('pixelogy-vv-wand-');
      const tifPath = path.join(tmp, 'wand_rgb.tif');
      writeUncompressedTiff8(tifPath, width, height, [r, g, b]);

      const cliOut = runCliJson([
        'v2',
        '--json',
        'smart-wand',
        tifPath,
        '--seeds',
        JSON.stringify(seeds),
        '--tolerance',
        '2.4',
        '--edge-weight',
        '0.65',
      ]);
      const cliWand = cliOut.result as typeof wandWasm;
      expect(cliWand.area_px).toBe(wandWasm.area_px);
      expect(cliWand.bbox_x).toBe(wandWasm.bbox_x);
      expect(cliWand.bbox_y).toBe(wandWasm.bbox_y);
      expect(cliWand.bbox_w).toBe(wandWasm.bbox_w);
      expect(cliWand.bbox_h).toBe(wandWasm.bbox_h);
      expect(cliWand.mask_rle).toEqual(wandWasm.mask_rle);
    }
  });

  it('verifies deterministic 0-drift WASM execution for trainValidateCellPhenotyperWasm and trainAttentionMilWasm', async () => {
    const width = 96;
    const height = 96;
    const [r, g, b] = makeSyntheticTissueRgb(width, height);

    // Build 24 cells across two clearly distinct compartments (left = Tumor, right = Stroma)
    const cellInputs: Array<{ cell_id: number; x_px: number; y_px: number; label: string | null }> = [];
    for (let i = 0; i < 12; i += 1) {
      cellInputs.push({
        cell_id: i + 1,
        x_px: 12 + (i % 3) * 10,
        y_px: 12 + Math.floor(i / 3) * 20,
        label: i < 10 ? 'Tumor' : null,
      });
    }
    for (let i = 0; i < 12; i += 1) {
      cellInputs.push({
        cell_id: 13 + i,
        x_px: 56 + (i % 3) * 10,
        y_px: 12 + Math.floor(i / 3) * 20,
        label: i < 10 ? 'Stroma' : null,
      });
    }

    const featsA = await extractCellFeaturesWasm([r, g, b], width, height, cellInputs, 'slide_01', 4.0, 9.0);
    const featsB = await extractCellFeaturesWasm([r, g, b], width, height, cellInputs, 'slide_01', 4.0, 9.0);
    expect(featsA).toEqual(featsB);
    expect(featsA).toHaveLength(24);

    const phenoCfg = {
      epochs: 60,
      learning_rate: 0.08,
      l2_reg: 1e-3,
      seed: 42,
      holdout: { mode: 'spatial_block_gap' as const, val_fraction: 0.3, gap_px: 6 },
    };
    const phenoA = await trainValidateCellPhenotyperWasm(featsA, phenoCfg);
    const phenoB = await trainValidateCellPhenotyperWasm(featsA, phenoCfg);
    expect(phenoA).toEqual(phenoB);
    expect(phenoA.ruo_notice).toContain('Research Use Only');
    expect(phenoA.predictions).toHaveLength(24);
    expect(phenoA.validation.accuracy).toBeGreaterThanOrEqual(0.75);

    // Attention-MIL binary slide classification
    const bags: SlideEmbeddingBag[] = Array.from({ length: 8 }, (_, idx) => {
      const pos = idx % 2 === 1;
      return {
        slide_id: `slide_${idx}`,
        label: pos ? 1 : 0,
        patch_embeddings: pos
          ? [
              [0.95, 0.05, 0.02, 0.0],
              [0.12, 0.88, 0.04, 0.01],
              [0.10, 0.86, 0.05, 0.02],
            ]
          : [
              [0.08, 0.92, 0.02, 0.0],
              [0.11, 0.89, 0.03, 0.01],
              [0.07, 0.91, 0.04, 0.02],
            ],
      };
    });
    const milA = await trainAttentionMilWasm(bags, { hidden_dim: 8, epochs: 50, seed: 42 });
    const milB = await trainAttentionMilWasm(bags, { hidden_dim: 8, epochs: 50, seed: 42 });
    expect(milA).toEqual(milB);
    expect(milA.ruo_notice).toContain('Research Use Only');
    expect(milA.train_accuracy).toBeGreaterThanOrEqual(0.85);

    const predA = await predictAttentionMilWasm(milA.model, bags[1]!, 3);
    const predB = await predictAttentionMilWasm(milB.model, bags[1]!, 3);
    expect(predA).toEqual(predB);
    expect(predA.predicted_class).toBe(1);
    const attnSum = predA.patch_attention.reduce((a, bVal) => a + bVal, 0);
    expect(attnSum).toBeCloseTo(1.0, 5);
  });

  it('verifies deterministic ImageJ .roi and RoiSet.zip encode/decode round-trip and SHA-256 stability', async () => {
    const types: ImageJRoiType[] = [
      'Polygon',
      'Freehand',
      'PolyLine',
      'FreeLine',
      'Traced',
      'Angle',
      'Point',
    ];
    const roiInputs: Partial<ImageJRoi>[] = types.map((roiType, idx) => ({
      name: `VV_${roiType}_${idx}`,
      roi_type: roiType,
      coordinates: [
        [12.5 + idx, 24.25],
        [45_000.5, 18_250.75],
        [33_120.25, 41_900.0],
      ],
      stroke_color: 0xff0072b2,
      stroke_width: 2.0,
      position: idx + 1,
      c_position: 1,
      z_position: 2,
      t_position: 1,
    }));

    // Individual .roi round-trip + deterministic SHA-256
    for (const roi of roiInputs) {
      const bytes1 = await encodeImageJRoiWasm(roi);
      const bytes2 = await encodeImageJRoiWasm(roi);
      const sha1 = crypto.createHash('sha256').update(bytes1).digest('hex');
      const sha2 = crypto.createHash('sha256').update(bytes2).digest('hex');
      expect(sha1).toBe(sha2);

      const sniffed = await sniffFormatWasm(bytes1, `${roi.name}.roi`);
      expect(sniffed.format).toBe('image_j_roi');

      const decoded = await decodeImageJRoiWasm(bytes1);
      expect(decoded.name).toBe(roi.name);
      expect(decoded.roi_type).toBe(roi.roi_type);
      expect(decoded.coordinates).toEqual(roi.coordinates);
    }

    // RoiSet.zip archive round-trip
    const zipBytes1 = await encodeImageJRoiZipWasm(roiInputs);
    const zipBytes2 = await encodeImageJRoiZipWasm(roiInputs);
    expect(crypto.createHash('sha256').update(zipBytes1).digest('hex')).toBe(
      crypto.createHash('sha256').update(zipBytes2).digest('hex'),
    );
    const zipSniff = await sniffFormatWasm(zipBytes1, 'RoiSet_vv.zip');
    expect(zipSniff.format).toBe('image_j_roi_zip');

    const zipDecoded = await decodeImageJRoiZipWasm(zipBytes1);
    expect(zipDecoded).toHaveLength(roiInputs.length);
    expect(zipDecoded.map((r) => r.name)).toEqual(roiInputs.map((r) => r.name));
  });
});
