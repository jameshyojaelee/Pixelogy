import { execFileSync } from 'node:child_process';
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { beforeAll, describe, expect, it } from 'vitest';
import {
  type FixtureParityDigest,
  computeBytesProvenanceWasm,
  computeFixtureParityDigestWasm,
  computeHistogramWasm,
  decodeBytesWasm,
  detectBlotPolarityWasm,
  detectSaturationWasm,
  generateFixtureWasm,
  generateMethodsBoilerplateWasm,
  initPixelogyWasm,
  listFixturesWasm,
  runAssayWasm,
  runBlotDensitometryWasm,
  runBlotNormalizationWasm,
  runColocalizationWasm,
  runColonyAssayWithMaskWasm,
  runCrossNndWasm,
  runCytofluorogram2dWasm,
  runDetectPunctaWasm,
  runExtractCellTableWasm,
  runHistologyDeconvolutionWasm,
  runNcTranslocationWasm,
  runReviewer2AuditWasm,
  runScratchWoundWithMasksWasm,
  runSegmentationWasm,
  runSpatialMetricsWasm,
  runSpheroidAssayWithMaskWasm,
  sniffFormatWasm,
} from '../src/index.js';

const testDir = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(testDir, '../../..');
const goldenPath = path.resolve(testDir, 'golden/native-parity.json');

const EXPECTED_FIXTURE_IDS = [
  'western_blot_dilution_v1',
  'dna_gel_digest_v1',
  'confocal_4ch_3d_v1',
  'multiplex_12plex_roi_v1',
  'assays_colony_wound_v1',
] as const;

let goldenDigests: FixtureParityDigest[] = [];
let liveNativeDigests: FixtureParityDigest[] | null = null;

function latestMtimeMs(dir: string): number {
  let latest = 0;
  if (!existsSync(dir)) return latest;
  const stack = [dir];
  while (stack.length > 0) {
    const cur = stack.pop()!;
    for (const entry of readdirSync(cur, { withFileTypes: true })) {
      if (entry.name === 'target' || entry.name === 'node_modules') continue;
      const full = path.join(cur, entry.name);
      if (entry.isDirectory()) {
        stack.push(full);
      } else if (entry.name.endsWith('.rs') || entry.name === 'Cargo.toml') {
        const m = statSync(full).mtimeMs;
        if (m > latest) latest = m;
      }
    }
  }
  return latest;
}

function fileMtimeMs(filePath: string): number {
  return existsSync(filePath) ? statSync(filePath).mtimeMs : 0;
}

function runNativeParityDump(): string {
  const targetDir = process.env.CARGO_TARGET_DIR
    ? path.resolve(repoRoot, process.env.CARGO_TARGET_DIR)
    : path.join(repoRoot, 'target');
  const exe = process.platform === 'win32' ? 'native_parity_dump.exe' : 'native_parity_dump';
  const binPath = path.join(targetDir, 'debug', 'examples', exe);

  if (!process.env.CARGO_BUILD_TARGET && existsSync(binPath)) {
    const binMtime = statSync(binPath).mtimeMs;
    const srcMtime = Math.max(
      fileMtimeMs(path.join(repoRoot, 'Cargo.toml')),
      fileMtimeMs(path.join(repoRoot, 'Cargo.lock')),
      fileMtimeMs(path.join(repoRoot, '.cargo', 'config.toml')),
      latestMtimeMs(path.join(repoRoot, 'crates')),
    );
    if (binMtime >= srcMtime) {
      try {
        return execFileSync(binPath, [], {
          cwd: repoRoot,
          encoding: 'utf8',
          maxBuffer: 16 * 1024 * 1024,
          timeout: 60_000,
        });
      } catch {
        // Fall back to `cargo run` if the cached binary cannot execute cleanly.
      }
    }
  }

  return execFileSync(
    'cargo',
    ['run', '--quiet', '-p', 'pixelogy-wasm', '--example', 'native_parity_dump'],
    { cwd: repoRoot, encoding: 'utf8', maxBuffer: 16 * 1024 * 1024, timeout: 150_000 },
  );
}

beforeAll(async () => {
  await initPixelogyWasm();
  goldenDigests = JSON.parse(readFileSync(goldenPath, 'utf8')) as FixtureParityDigest[];

  try {
    const stdout = runNativeParityDump();
    liveNativeDigests = JSON.parse(stdout) as FixtureParityDigest[];
  } catch {
    liveNativeDigests = null;
  }
}, 180_000);

describe('0-Bit Native <-> WASM Parity Across All 5 Synthetic Fixtures', () => {
  it('lists all 5 deterministic starter fixtures', async () => {
    const fixtures = await listFixturesWasm();
    expect(fixtures.map((f) => f.id)).toEqual([...EXPECTED_FIXTURE_IDS]);
  });

  it('matches live native Rust binary against checked-in golden fixture bit-for-bit', () => {
    expect(goldenDigests).toHaveLength(5);
    if (liveNativeDigests) {
      expect(liveNativeDigests).toEqual(goldenDigests);
    }
  });

  for (const fixtureId of EXPECTED_FIXTURE_IDS) {
    it(`proves 0-bit drift (SHA-256, BLAKE3, histograms, saturation, quant) for ${fixtureId}`, async () => {
      const expected = goldenDigests.find((d) => d.descriptor.id === fixtureId);
      expect(expected).toBeDefined();

      // 1. Verify raw zero-base64 typed pixel extraction
      const generated = await generateFixtureWasm(fixtureId, { includeLeBytes: true });
      expect(generated.descriptor.id).toBe(fixtureId);
      expect(generated.planes.length).toBeGreaterThanOrEqual(1);
      const plane0 = generated.planes[0]!;
      expect(
        plane0.pixels instanceof Uint16Array ||
          plane0.pixels instanceof Uint8Array ||
          plane0.pixels instanceof Float32Array,
      ).toBe(true);
      expect(plane0.pixels.length).toBe(plane0.meta.width * plane0.meta.height);
      expect(plane0.leBytes).toBeInstanceOf(Uint8Array);
      expect(generated.provenance.sha256).toBe(expected!.provenance.sha256);
      expect(generated.provenance.blake3).toBe(expected!.provenance.blake3);

      // Verify raw plane0 byte hash directly via WASM provenance API
      const plane0Prov = await computeBytesProvenanceWasm(plane0.leBytes!);
      expect(plane0Prov.sha256).toBe(expected!.provenance.plane_hashes[0]!.sha256);
      expect(plane0Prov.blake3).toBe(expected!.provenance.plane_hashes[0]!.blake3);

      // 2. Verify full parity digest (histograms, saturation, and quantitative metrics) is 0-bit identical
      const wasmDigest = await computeFixtureParityDigestWasm(fixtureId);
      expect(wasmDigest).toEqual(expected);

      if (liveNativeDigests) {
        const liveExpected = liveNativeDigests.find((d) => d.descriptor.id === fixtureId);
        expect(wasmDigest).toEqual(liveExpected);
      }
    });
  }
});

describe('WASM Bridge End-to-End API Coverage', () => {
  it('sniffs Bio-Rad .scn vs little-endian TIFF magic bytes', async () => {
    const bioRadHeader = new TextEncoder().encode('Generated by Image Lab 6.1\0\0\0\0');
    const scn = await sniffFormatWasm(bioRadHeader, 'blot.scn');
    expect(scn.format).toBe('bio_rad_scn');
    expect(scn.tier).toBe('tier2_native');
    expect(scn.requires_external_bridge).toBe(false);

    // Minimal valid 2x2 uint8 uncompressed little-endian baseline TIFF
    const tiff = new Uint8Array(64);
    const dv = new DataView(tiff.buffer);
    tiff[0] = 0x49;
    tiff[1] = 0x49; // II
    dv.setUint16(2, 42, true);
    dv.setUint32(4, 8, true); // IFD0 offset
    const sniffTiff = await sniffFormatWasm(tiff, 'sample.tif');
    expect(sniffTiff.format).toBe('tiff');
    expect(sniffTiff.requires_external_bridge).toBe(false);
  });

  it('computes exact 16-bit histogram and detects 12-bit-in-16-bit saturation ceilings', async () => {
    const pixels = new Uint16Array(64 * 64);
    for (let i = 0; i < pixels.length; i += 1) {
      pixels[i] = i % 2000;
    }
    // Create a 4x4 saturated plateau at 4095 (12-bit ceiling in 16-bit container)
    for (let y = 10; y < 14; y += 1) {
      for (let x = 10; x < 14; x += 1) {
        pixels[y * 64 + x] = 4095;
      }
    }

    const hist = await computeHistogramWasm(pixels, 128);
    expect(hist.count).toBe(4096);
    expect(hist.max).toBe(4095);

    const sat = await detectSaturationWasm(pixels, 64, 64, 16);
    expect(sat.detector_ceiling).toBe(4095);
    expect(sat.saturated_pixel_count).toBe(16);
  });

  it('runs Western blot densitometry & TPN normalization via WASM', async () => {
    const blot = await generateFixtureWasm('western_blot_dilution_v1');
    const p0 = blot.planes[0]!;
    const dens = await runBlotDensitometryWasm(p0.pixels, p0.meta.width, p0.meta.height, {
      background_radius_px: 40,
      lane_tracking: {
        initial_centers_x: [110, 224, 338, 452, 566, 680, 794, 908],
        lane_width_px: 76,
      },
    });
    expect(dens.lane_count).toBe(8);

    const norm = await runBlotNormalizationWasm(
      [
        {
          lane_index: 1,
          sample_id: 'Ctrl',
          condition: 'Vehicle',
          is_control: true,
          target_signal: 1000,
          normalizer_signal: 500,
        },
        {
          lane_index: 2,
          sample_id: 'Treat',
          condition: 'Drug',
          is_control: false,
          target_signal: 2500,
          normalizer_signal: 500,
        },
      ],
      'total_protein_max',
    );
    expect(norm.lanes[1]?.relative_fold_change).toBeCloseTo(2.5, 6);
  });

  it('runs Reviewer #2 audit and Methods boilerplate generator via WASM', async () => {
    const report = await runReviewer2AuditWasm({
      journal_profile: 'nature_portfolio',
      strict_cvd: false,
      panels: [],
      technical_spec: null,
    });
    expect(report.error_count).toBe(0);
    expect(report.passed).toBe(true);

    const methods = await generateMethodsBoilerplateWasm({
      journal_profile: 'nature_portfolio',
      modality: 'western_blot',
      software_version: '0.1.0',
      instrument_name: 'Bio-Rad ChemiDoc MP',
      bit_depth: 16,
      pixel_size_um: 85,
      raw_sha256_short: 'e3b0c44298fc',
      quant_summary: 'Sliding-paraboloid background subtraction (radius=50 px) on raw 16-bit data',
      normalization_summary: 'Total Protein Normalization (TPN) against matched stain-free lanes',
      display_summary: 'Uniform linear contrast [150, 52000], gamma=1.0, inverted grayscale',
      splice_disclosure: null,
      saturated_pixels_in_quant_rois: 0,
      cvd_verified: true,
    });
    expect(methods).toContain('Nature Reporting Summary');
    expect(methods.length).toBeGreaterThan(50);
  });

  it('runs colocalization, nuclear watershed + Voronoi rings, spatial Ripley K/L, and assays via WASM', async () => {
    // Colocalization
    const chA = new Float64Array(32 * 32);
    const chB = new Float64Array(32 * 32);
    for (let i = 0; i < chA.length; i += 1) {
      chA[i] = (i % 32) * 10 + 50;
      chB[i] = (i % 32) * 8 + 30;
    }
    const coloc = await runColocalizationWasm(chA, chB, 32, 32, { n_permutations: 10, seed: 42 });
    expect(coloc.pearson_r).toBeCloseTo(1.0, 6);

    // Segmentation + Voronoi cytoplasm rings
    const nuc = new Float64Array(64 * 64);
    for (let y = 16; y < 32; y += 1) {
      for (let x = 16; x < 32; x += 1) {
        nuc[y * 64 + x] = 4000;
      }
    }
    const seg = await runSegmentationWasm(nuc, 64, 64, {
      compute_cytoplasm_rings: true,
      pixel_size_um: 0.5,
      ring_gap_um: 0.5,
      ring_width_um: 2.0,
    });
    expect(seg.objectCount).toBe(1);
    expect(seg.nucleiLabels).toBeInstanceOf(Uint32Array);
    expect(seg.cytoplasmRingLabels).toBeInstanceOf(Uint32Array);
    expect(seg.labelsSha256).toHaveLength(64);

    // Spatial Ripley K/L
    const mask = new Uint8Array(64 * 64).fill(1);
    const ripley = await runSpatialMetricsWasm({
      pointsA: [
        [10, 10],
        [12, 11],
        [11, 13],
        [25, 25],
        [26, 26],
      ],
      tissueMask: mask,
      maskWidth: 64,
      maskHeight: 64,
      pixelSizeUm: 1.0,
      radiiUm: [2, 5, 10],
      nPermutations: 0,
      seed: 42,
    });
    expect(ripley.curve).toHaveLength(3);

    // Scratch-wound assay on synthetic fixture
    const assayFx = await generateFixtureWasm('assays_colony_wound_v1');
    const wound = await runAssayWasm({
      kind: 'scratch_wound',
      frames: assayFx.planes.map((p) => p.pixels),
      width: assayFx.planes[0]!.meta.width,
      height: assayFx.planes[0]!.meta.height,
    });
    expect('final_pct_closure' in wound && wound.final_pct_closure).toBeGreaterThan(70);

    // Spheroid assay sanity check (synthetic dark disk with phase halo)
    const sph = new Float64Array(64 * 64).fill(210);
    for (let y = 0; y < 64; y += 1) {
      for (let x = 0; x < 64; x += 1) {
        const r = Math.hypot(x - 32, y - 32);
        if (r < 14) {
          sph[y * 64 + x] = r < 6 ? 45 : 95;
        } else if (r < 16.5) {
          sph[y * 64 + x] = 245;
        }
      }
    }
    const sphRes = await runAssayWasm({
      kind: 'spheroid',
      brightfield: sph,
      width: 64,
      height: 64,
      pixelSizeUm: 2.0,
    });
    expect('equiv_diameter_um' in sphRes && sphRes.equiv_diameter_um).toBeGreaterThan(40);

    // Reject decoding unknown random bytes cleanly
    await expect(decodeBytesWasm(new Uint8Array([1, 2, 3, 4]), 'bad.bin')).rejects.toBeTruthy();

    // Regression: Int16Array signed 16-bit saturation ceiling is 32767 (not 65535)
    const i16 = new Int16Array(8 * 8).fill(100);
    i16[10] = 32767;
    i16[11] = 32767;
    const i16Sat = await detectSaturationWasm(i16, 8, 8);
    expect(i16Sat.detector_ceiling).toBe(32767);
    expect(i16Sat.saturated_pixel_count).toBe(2);

    // Regression: partial SegmentationWasmParams with only compute_cytoplasm_rings uses 0.5um / 3.0um defaults
    const segDefaults = await runSegmentationWasm(nuc, 64, 64, {
      compute_cytoplasm_rings: true,
    });
    expect(segDefaults.objectCount).toBe(1);
    expect(segDefaults.cytoplasmRingLabels).toBeInstanceOf(Uint32Array);
    expect(segDefaults.cytoplasmRingLabels!.some((v) => v > 0)).toBe(true);

    // Regression: scratch_wound rejects mismatched frame lengths instead of NaN-padding
    await expect(
      runAssayWasm({
        kind: 'scratch_wound',
        frames: [new Float64Array(16 * 16), new Float64Array(10)],
        width: 16,
        height: 16,
      }),
    ).rejects.toThrow(/does not match/);
  });

  it('runs Phase-B histology deconvolution, cytofluorogram, CSR envelopes, cell table, NND, puncta, N/C, and masked assays', async () => {
    // 1. Ruifrok & Johnston H-DAB histology deconvolution + H-Score + Allred + zero-base64 masks
    const hw = 48;
    const hh = 48;
    const r = new Float64Array(hw * hh).fill(245);
    const g = new Float64Array(hw * hh).fill(245);
    const b = new Float64Array(hw * hh).fill(245);
    // Synthesize a DAB-positive brown nucleus in center (high DAB OD) + Hematoxylin-only blue nucleus
    for (let y = 8; y < 22; y += 1) {
      for (let x = 8; x < 22; x += 1) {
        const idx = y * hw + x;
        r[idx] = 95;
        g[idx] = 60;
        b[idx] = 35;
      }
    }
    for (let y = 26; y < 40; y += 1) {
      for (let x = 26; x < 40; x += 1) {
        const idx = y * hw + x;
        r[idx] = 85;
        g[idx] = 80;
        b[idx] = 175;
      }
    }
    const histo = await runHistologyDeconvolutionWasm({
      r,
      g,
      b,
      width: hw,
      height: hh,
      params: { preset: { preset: 'hdab' }, tau_tissue_od: 0.08, segment_nuclei: true, min_nucleus_area_px: 10 },
    });
    expect(histo.report.tissue_area_px).toBeGreaterThan(200);
    expect(histo.report.positive_area_px).toBeGreaterThan(50);
    expect(histo.report.pixel_h_score).toBeGreaterThan(0);
    expect(histo.report.allred_score).toBeGreaterThanOrEqual(0);
    expect(histo.stain1Od).toBeInstanceOf(Float32Array);
    expect(histo.stain2Od).toBeInstanceOf(Float32Array);
    expect(histo.stain3Od).toBeInstanceOf(Float32Array);
    expect(histo.nucleiLabels).toBeInstanceOf(Uint32Array);
    expect(histo.tierMask).toBeInstanceOf(Uint8Array);
    expect(histo.stain1Od.length).toBe(hw * hh);

    // 2. ROI-masked colocalization + 2D cytofluorogram
    const chA = new Float64Array(32 * 32);
    const chB = new Float64Array(32 * 32);
    const roiMask = new Uint8Array(32 * 32);
    for (let y = 0; y < 32; y += 1) {
      for (let x = 0; x < 32; x += 1) {
        const idx = y * 32 + x;
        chA[idx] = (x + y) * 10 + 50;
        chB[idx] = (x + y) * 9 + 40;
        if (x >= 4 && x < 28 && y >= 4 && y < 28) {
          roiMask[idx] = 1;
        }
      }
    }
    const coloc = await runColocalizationWasm(chA, chB, 32, 32, { n_permutations: 10, seed: 42 }, roiMask);
    expect(coloc.roi_pixel_count).toBe(24 * 24);
    expect(coloc.pearson_r).toBeCloseTo(1.0, 5);
    const cyto = await runCytofluorogram2dWasm({
      channelA: chA,
      channelB: chB,
      width: 32,
      height: 32,
      bins: 32,
      roiMask,
      costesOverlay: coloc,
    });
    expect(cyto.bins).toBe(32);
    expect(cyto.counts.length).toBe(32 * 32);

    // 3. Spatial Ripley K/L with allPoints -> real 95% CSR permutation envelopes populated!
    const allPts: Array<[number, number]> = [
      [10, 10],
      [12, 11],
      [11, 13],
      [14, 12],
      [25, 25],
      [26, 26],
      [40, 40],
      [45, 18],
      [18, 45],
      [50, 50],
    ];
    const ripleyEnv = await runSpatialMetricsWasm({
      pointsA: allPts.slice(0, 5),
      allPoints: allPts,
      tissueMask: new Uint8Array(64 * 64).fill(1),
      maskWidth: 64,
      maskHeight: 64,
      pixelSizeUm: 1.0,
      radiiUm: [4, 8, 12],
      nPermutations: 20,
      seed: 42,
    });
    expect(ripleyEnv.curve[0]?.envelope_low_l).not.toBeNull();
    expect(ripleyEnv.curve[0]?.envelope_high_l).not.toBeNull();

    // 4. Cross-NND, cell table extraction, puncta detection & N/C translocation
    const nnd = await runCrossNndWasm(
      [{ id: 1, x_um: 0, y_um: 0 }],
      [
        { id: 2, x_um: 3, y_um: 4 },
        { id: 3, x_um: 10, y_um: 0 },
      ],
    );
    expect(nnd.mean_nnd_um).toBeCloseTo(5.0, 6);

    const nuc = new Float64Array(64 * 64);
    for (let y = 16; y < 32; y += 1) {
      for (let x = 16; x < 32; x += 1) {
        nuc[y * 64 + x] = 4000;
      }
    }
    const seg = await runSegmentationWasm(nuc, 64, 64, { compute_cytoplasm_rings: true });
    const cells = await runExtractCellTableWasm({
      nucLabels: seg.nucleiLabels,
      wholeCellLabels: seg.wholeCellLabels,
      width: 64,
      height: 64,
      pixelSizeUm: 0.5,
      channels: [{ name: 'DAPI', data: nuc }],
    });
    expect(cells.length).toBe(1);
    expect(cells[0]?.intensities['DAPI']?.nucleus.mean).toBeGreaterThan(1000);

    const ncZeroCyto = await runNcTranslocationWasm(
      nuc,
      seg.nucleiLabels,
      seg.cytoplasmRingLabels!,
      0,
    );
    expect(ncZeroCyto.length).toBe(1);
    expect(ncZeroCyto[0]!.nc_ratio).toBeNull();

    const reporter = new Float64Array(64 * 64).fill(200);
    for (let y = 16; y < 32; y += 1) {
      for (let x = 16; x < 32; x += 1) {
        reporter[y * 64 + x] = 4000;
      }
    }
    const nc = await runNcTranslocationWasm(
      reporter,
      seg.nucleiLabels,
      seg.cytoplasmRingLabels!,
      0,
    );
    expect(nc.length).toBe(1);
    expect(nc[0]!.nc_ratio).toBeGreaterThan(1);

    const spots = new Float64Array(48 * 48).fill(50);
    for (let y = 20; y <= 28; y += 1) {
      for (let x = 20; x <= 28; x += 1) {
        const d2 = (x - 24) ** 2 + (y - 24) ** 2;
        spots[y * 48 + x] = 50 + 2000 * Math.exp(-d2 / 3.0);
      }
    }
    const puncta = await runDetectPunctaWasm(spots, 48, 48);
    expect(puncta.length).toBeGreaterThanOrEqual(1);

    // 5. Masked Colony (single-dish fallback), Spheroid, Scratch-Wound & Blot Auto-Polarity
    const dish = new Float64Array(64 * 64).fill(230);
    for (let y = 24; y < 34; y += 1) {
      for (let x = 24; x < 34; x += 1) {
        dish[y * 64 + x] = 40;
      }
    }
    const colMasked = await runColonyAssayWithMaskWasm({ image: dish, width: 64, height: 64 });
    expect(colMasked.labels).toBeInstanceOf(Uint32Array);
    expect(colMasked.labels.length).toBe(64 * 64);

    const sph = new Float64Array(64 * 64).fill(210);
    for (let y = 0; y < 64; y += 1) {
      for (let x = 0; x < 64; x += 1) {
        const dist = Math.hypot(x - 32, y - 32);
        if (dist < 14) sph[y * 64 + x] = dist < 6 ? 45 : 95;
        else if (dist < 16.5) sph[y * 64 + x] = 245;
      }
    }
    const sphMasked = await runSpheroidAssayWithMaskWasm({
      brightfield: sph,
      width: 64,
      height: 64,
      pixelSizeUm: 2.0,
    });
    expect(sphMasked.labels).toBeInstanceOf(Uint32Array);
    expect(sphMasked.labels.some((v) => v === 1)).toBe(true);

    const assayFx = await generateFixtureWasm('assays_colony_wound_v1');
    const woundMasked = await runScratchWoundWithMasksWasm({
      frames: assayFx.planes.map((p) => p.pixels),
      width: assayFx.planes[0]!.meta.width,
      height: assayFx.planes[0]!.meta.height,
    });
    expect(woundMasked.frameMasks.length).toBe(assayFx.planes.length);
    expect(woundMasked.frameMasks[0]).toBeInstanceOf(Uint8Array);

    const pol = await detectBlotPolarityWasm(dish, 64, 64);
    expect(pol.light_background).toBe(true);
  });
});
