import { describe, expect, it } from 'vitest';
import {
  computeHistogramWasm,
  detectBlotPolarityWasm,
  runCellCycleDnaWasm,
  runCytofluorogram2dWasm,
  runDetectPunctaWasm,
  runDriftCorrect2dWasm,
  runEstimateStainVectorsWasm,
  runFlatFieldCorrectWasm,
  runHcsPlateQcWasm,
  runKineticsDfF0Wasm,
  runMagicWandWasm,
  runRatiometricPlaneWasm,
  runSkeletonShollWasm,
  runSpectralUnmixWasm,
  runStandardCurveWasm,
  runTrackObjectsWasm,
} from '../src/wasm-bridge.js';

describe('Wave 1 Track A — Pure-Rust WASM Engine Bridges', () => {
  it('runs 2D subpixel phase cross-correlation drift correction', async () => {
    const w = 64;
    const h = 64;
    const ref = new Float64Array(w * h);
    const mov = new Float64Array(w * h);
    const shiftX = 3.5;
    const shiftY = -2.25;
    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        const rx = x - 32;
        const ry = y - 32;
        ref[y * w + x] = 20 + 800 * Math.exp(-(rx * rx + ry * ry) / 18);
        const mx = x - (32 - shiftX);
        const my = y - (32 - shiftY);
        mov[y * w + x] = 20 + 800 * Math.exp(-(mx * mx + my * my) / 18);
      }
    }
    const res = await runDriftCorrect2dWasm(ref, mov, w, h, 20, true);
    expect(Math.abs(res.dx - shiftX)).toBeLessThan(0.25);
    expect(Math.abs(res.dy - shiftY)).toBeLessThan(0.25);
    expect(res.peakResponse).toBeGreaterThan(0);
  });

  it('runs prospective flat-field & dark-frame illumination correction', async () => {
    const w = 16;
    const h = 16;
    const n = w * h;
    const dark = new Float64Array(n).fill(10);
    const flat = new Float64Array(n);
    const raw = new Float64Array(n);
    for (let i = 0; i < n; i += 1) {
      const illum = 0.5 + 0.5 * (i / n);
      flat[i] = 10 + 1000 * illum;
      raw[i] = 10 + 400 * illum;
    }
    const corr = await runFlatFieldCorrectWasm(raw, dark, flat, w, h);
    expect(corr).toBeInstanceOf(Float32Array);
    expect(corr.length).toBe(n);
    const spread = Math.max(...corr) - Math.min(...corr);
    expect(spread).toBeLessThan(1e-2);
  });

  it('runs Lawson-Hanson NNLS spectral unmixing', async () => {
    const w = 8;
    const h = 8;
    const n = w * h;
    const trueA = new Float64Array(n).fill(100);
    const trueB = new Float64Array(n).fill(250);
    // 2x2 mixing matrix: ch0 = 1.0*A + 0.2*B, ch1 = 0.1*A + 1.0*B
    const ch0 = new Float64Array(n);
    const ch1 = new Float64Array(n);
    for (let i = 0; i < n; i += 1) {
      ch0[i] = 1.0 * trueA[i]! + 0.2 * trueB[i]!;
      ch1[i] = 0.1 * trueA[i]! + 1.0 * trueB[i]!;
    }
    const unmixed = await runSpectralUnmixWasm(
      [ch0, ch1],
      [
        [1.0, 0.2],
        [0.1, 1.0],
      ],
      w,
      h,
    );
    expect(unmixed).toHaveLength(2);
    expect(unmixed[0]![0]).toBeCloseTo(100, 1);
    expect(unmixed[1]![0]).toBeCloseTo(250, 1);
    expect(unmixed.condition_number).toBeGreaterThanOrEqual(1);
    expect(unmixed.condition_number).toBeLessThan(15);
    expect(unmixed.conditioning_warning).toBeNull();

    // Near-collinear mixing matrix surfaces condition_number > 15 and conditioning_warning
    const illConditioned = await runSpectralUnmixWasm(
      [ch0, ch1],
      [
        [1.0, 0.99],
        [1.0, 0.98],
      ],
      w,
      h,
    );
    expect(illConditioned.condition_number).toBeGreaterThan(30);
    expect(illConditioned.conditioning_warning).toMatch(/collinearity|overlap/i);
  });

  it('fits linear standard curve and estimates Beer-Lambert stain vectors', async () => {
    const curve = await runStandardCurveWasm([1, 2, 4, 8], [15, 25, 45, 85]);
    expect(curve.slope).toBeCloseTo(10, 6);
    expect(curve.intercept).toBeCloseTo(5, 6);
    expect(curve.r_squared).toBeCloseTo(1, 6);

    const mat = await runEstimateStainVectorsWasm([55, 52, 128], [115, 68, 34]);
    expect(mat).toHaveLength(3);
    for (const row of mat) {
      const norm = Math.hypot(row[0], row[1], row[2]);
      expect(norm).toBeCloseTo(1, 6);
    }
  });

  it('runs magic wand 8-connected flood-fill with Moore outer contour', async () => {
    const w = 32;
    const h = 32;
    const plane = new Float64Array(w * h).fill(20);
    for (let y = 10; y < 18; y += 1) {
      for (let x = 8; x < 18; x += 1) {
        plane[y * w + x] = 400;
      }
    }
    const wand = await runMagicWandWasm(plane, w, h, 12, 13, 15);
    expect(wand.areaPx).toBe(80);
    expect(wand.bbox).toEqual([8, 10, 10, 8]);
    expect(wand.mask).toBeInstanceOf(Uint8Array);
    expect(wand.contour.length).toBeGreaterThanOrEqual(16);
  });

  it('tracks live cells with LAP gap closing and MSD curve', async () => {
    const frames = Array.from({ length: 6 }, (_, t) => {
      const dets = [{ x_px: 10 + t * 4, y_px: 15 }];
      if (t !== 2) {
        dets.push({ x_px: 50, y_px: 10 + t * 5 });
      }
      return dets;
    });
    const rep = await runTrackObjectsWasm(frames, {
      max_link_dist_px: 15,
      max_gap_frames: 2,
      dt_hours: 0.5,
      pixel_size_um: 1.0,
    });
    expect(rep.track_count).toBe(2);
    expect(rep.msd_curve.length).toBeGreaterThan(0);
    expect(rep.median_straightness).toBeGreaterThan(0.99);
  });

  it('traces neurite skeleton, enclosed loops, and Sholl intersections', async () => {
    const w = 96;
    const h = 96;
    const img = new Float64Array(w * h).fill(5);
    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        const dx = x - 48;
        const dy = y - 48;
        if (dx * dx + dy * dy <= 25 || (Math.abs(dy) <= 1 && Math.abs(dx) <= 35) || (Math.abs(dx) <= 1 && Math.abs(dy) <= 35)) {
          img[y * w + x] = 900;
        }
      }
    }
    const rep = await runSkeletonShollWasm(img, w, h, { pixel_size_um: 0.5, sholl_step_px: 10 });
    expect(rep.skeletonMask).toBeInstanceOf(Uint8Array);
    expect(rep.endpoints.length).toBe(4);
    expect(rep.max_intersections).toBe(4);
    expect(rep.total_length_um).toBeGreaterThan(50);
  });

  it('computes ΔF/F0 calcium spikes and safe FRET ratiometric planes', async () => {
    const trace = Array.from({ length: 80 }, (_, t) => {
      const base = 100 + (t % 2 === 0 ? 0.5 : -0.5);
      const s1 = 150 * Math.exp(-0.5 * ((t - 30) / 2) ** 2);
      const s2 = 180 * Math.exp(-0.5 * ((t - 60) / 2) ** 2);
      return base + s1 + s2;
    });
    const kin = await runKineticsDfF0Wasm([{ roi_id: 'cell_1', values: trace }], {
      baseline_frames: 15,
      dt_seconds: 0.2,
      min_prominence_sd: 5,
    });
    expect(kin.rois[0]!.peak_frames).toEqual([30, 60]);
    expect(kin.rois[0]!.frequency_hz).toBeCloseTo(2 / 16, 4);

    const ratio = await runRatiometricPlaneWasm([100, 50, 20], [50, 0, 10], 5);
    expect(ratio).toBeInstanceOf(Float32Array);
    expect(ratio[0]).toBeCloseTo(2, 4);
    expect(ratio[1]).toBeCloseTo(10, 4);
  });

  it('computes HCS plate Z-prime QC and DNA content cell-cycle phases', async () => {
    const wells = [
      ...Array.from({ length: 6 }, (_, i) => ({
        well_id: `A${i + 1}`,
        row: 0,
        col: i,
        role: 'positive_control' as const,
        value: 100 + (i - 2.5) * 1.2,
      })),
      ...Array.from({ length: 6 }, (_, i) => ({
        well_id: `H${i + 1}`,
        row: 7,
        col: i,
        role: 'negative_control' as const,
        value: 10 + (i - 2.5) * 0.8,
      })),
      { well_id: 'D5', row: 3, col: 4, role: 'sample' as const, value: 55 },
    ];
    const plate = await runHcsPlateQcWasm(wells);
    expect(plate.verdict).toBe('excellent');
    expect(plate.z_prime).toBeGreaterThan(0.75);

    const dapi: number[] = [];
    const areas: number[] = [];
    for (let i = 0; i < 60; i += 1) {
      dapi.push(1000 + ((i % 7) - 3) * 15);
      areas.push(120);
    }
    for (let i = 0; i < 30; i += 1) {
      dapi.push(2000 + ((i % 7) - 3) * 20);
      areas.push(180);
    }
    for (let i = 0; i < 4; i += 1) {
      dapi.push(300);
      areas.push(15);
    }
    const cc = await runCellCycleDnaWasm(dapi, areas);
    expect(cc.total_nuclei).toBe(94);
    expect(cc.g2_g1_ratio).toBeCloseTo(2.0, 0);
    expect(cc.micronucleus_count).toBe(4);
  });

  it('honors numBins for Uint8Array histograms and matches Rust Punctum, Cytofluorogram2D, and BlotPolarityReport fields', async () => {
    const u8 = new Uint8Array(256);
    for (let i = 0; i < 256; i += 1) u8[i] = i;
    const h16 = await computeHistogramWasm(u8, 16);
    expect(h16.bins).toHaveLength(16);
    expect(h16.bin_edges).toHaveLength(17);
    expect(h16.bins.reduce((a, b) => a + b, 0)).toBe(256);
    const h256 = await computeHistogramWasm(u8);
    expect(h256.bins).toHaveLength(256);

    const w = 32;
    const h = 32;
    const img = new Float64Array(w * h).fill(10);
    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        const dx = x - 16;
        const dy = y - 16;
        img[y * w + x] = 10 + 500 * Math.exp(-(dx * dx + dy * dy) / (2 * 2.0 * 2.0));
      }
    }
    const puncta = await runDetectPunctaWasm(img, w, h, { sigma_min: 1.2, sigma_max: 3.0, min_snr: 3.0 });
    expect(puncta.length).toBeGreaterThanOrEqual(1);
    expect(Number.isFinite(puncta[0]!.sigma)).toBe(true);
    expect(Number.isFinite(puncta[0]!.radius_px)).toBe(true);
    expect(Number.isFinite(puncta[0]!.integrated_flux)).toBe(true);

    const cyto = await runCytofluorogram2dWasm({ channelA: img, channelB: img, width: w, height: h, bins: 16 });
    expect(cyto.total_pixels).toBe(w * h);
    expect(cyto.max_bin_count).toBeGreaterThan(0);

    const pol = await detectBlotPolarityWasm(img, w, h);
    expect(Number.isFinite(pol.image_median)).toBe(true);
    expect(Number.isFinite(pol.p01)).toBe(true);
    expect(Number.isFinite(pol.p99)).toBe(true);
  });
});
