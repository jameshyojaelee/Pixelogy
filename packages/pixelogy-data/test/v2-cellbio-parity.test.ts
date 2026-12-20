import { describe, expect, it } from 'vitest';
import {
  SigCurveTableSchema,
  runCometAssayWasm,
  runFishDotsWasm,
  runFrapStackWasm,
  runFrapTracesWasm,
} from '../src/index.js';

function quant1024(v: number): number {
  return Math.round(v * 1024) / 1024;
}

function addGaussianSpotF32(
  buf: Float32Array,
  width: number,
  height: number,
  cx: number,
  cy: number,
  amp: number,
  sigma: number,
  quantize = false,
): void {
  const r = Math.ceil(sigma * 4.5);
  const x0 = Math.max(0, Math.floor(cx) - r);
  const x1 = Math.min(width - 1, Math.ceil(cx) + r);
  const y0 = Math.max(0, Math.floor(cy) - r);
  const y1 = Math.min(height - 1, Math.ceil(cy) + r);
  const inv2s2 = 0.5 / (sigma * sigma);
  for (let y = y0; y <= y1; y += 1) {
    const dy = y - cy;
    for (let x = x0; x <= x1; x += 1) {
      const dx = x - cx;
      const v = amp * Math.exp(-(dx * dx + dy * dy) * inv2s2);
      buf[y * width + x] = buf[y * width + x]! + (quantize ? quant1024(v) : v);
    }
  }
}

function paintDiskLabel(
  mask: Uint32Array,
  width: number,
  height: number,
  cx: number,
  cy: number,
  radius: number,
  label: number,
): void {
  const r2 = radius * radius;
  for (let y = 0; y < height; y += 1) {
    const dy = y - cy;
    for (let x = 0; x < width; x += 1) {
      const dx = x - cx;
      if (dx * dx + dy * dy <= r2) {
        mask[y * width + x] = label;
      }
    }
  }
}

function paintComet(
  buf: Float32Array,
  width: number,
  height: number,
  hx: number,
  hy: number,
  sigmaH: number,
  headFlux: number,
  tailOffsetX: number,
  sigmaTx: number,
  sigmaTy: number,
  tailFlux: number,
  pixelSizeUm: number,
  quantize = false,
): { tailDnaPct: number; oliveTailMoment: number } {
  const headBuf = new Float64Array(width * height);
  const tailBuf = new Float64Array(width * height);
  const inv2sh2 = 0.5 / (sigmaH * sigmaH);
  let hSum = 0;
  for (let y = 0; y < height; y += 1) {
    const dy = y - hy;
    for (let x = 0; x < width; x += 1) {
      const dx = x - hx;
      const r2 = dx * dx + dy * dy;
      if (r2 <= 25 * sigmaH * sigmaH) {
        const v = Math.exp(-r2 * inv2sh2);
        headBuf[y * width + x] = v;
        hSum += v;
      }
    }
  }
  const hScale = hSum > 0 ? headFlux / hSum : 0;

  const dir = tailOffsetX >= 0 ? 1 : -1;
  const txCenter = hx + tailOffsetX;
  const inv2stx2 = 0.5 / (sigmaTx * sigmaTx);
  const inv2sty2 = 0.5 / (sigmaTy * sigmaTy);
  let tSum = 0;
  if (tailFlux > 0) {
    for (let y = 0; y < height; y += 1) {
      const dy = y - hy;
      for (let x = 0; x < width; x += 1) {
        if (dir * (x - hx) <= 0) continue;
        const dx = x - txCenter;
        const e = Math.exp(-(dx * dx) * inv2stx2 - (dy * dy) * inv2sty2);
        if (e > 1e-12) {
          tailBuf[y * width + x] = e;
          tSum += e;
        }
      }
    }
  }
  const tScale = tSum > 0 ? tailFlux / tSum : 0;

  let exactH = 0;
  let exactT = 0;
  let exactTxNum = 0;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const idx = y * width + x;
      const hv = headBuf[idx]! * hScale;
      const tv = tailBuf[idx]! * tScale;
      exactH += hv;
      exactT += tv;
      exactTxNum += tv * x;
      const add = hv + tv;
      buf[idx] = buf[idx]! + (quantize ? quant1024(add) : add);
    }
  }
  const total = exactH + exactT;
  const tailDnaPct = total > 0 ? (100 * exactT) / total : 0;
  const xTail = exactT > 0 ? exactTxNum / exactT : hx;
  const oliveTailMoment = Math.abs(xTail - hx) * pixelSizeUm * (tailDnaPct / 100);
  return { tailDnaPct, oliveTailMoment };
}

describe('Wave V2-3 Track 3C — FISH/RNAscope, Comet Assay & FRAP WASM Parity', () => {
  it('runs RNAscope bins/H-score and Dual-Probe HER2/CEP17 + Break-Apart FISH with mandatory RUO notice', async () => {
    // 5 cells spanning all 5 RNAscope bins (0, 2, 6, 12, 16 dots => 1 cell/bin => exact H-score = 200)
    const width = 320;
    const height = 80;
    const mask = new Uint32Array(width * height);
    const p1 = new Float32Array(width * height).fill(10);
    const p2 = new Float32Array(width * height).fill(10);
    const counts = [0, 2, 6, 12, 16];
    const centersX = [32, 96, 160, 224, 288];

    for (let i = 0; i < 5; i += 1) {
      const cx = centersX[i]!;
      const cy = 40;
      paintDiskLabel(mask, width, height, cx, cy, 24, i + 1);
      const n = counts[i]!;
      const cols = n <= 4 ? 2 : n <= 9 ? 3 : 4;
      const rows = Math.ceil(n / cols);
      for (let k = 0; k < n; k += 1) {
        const r = Math.floor(k / cols);
        const c = k % cols;
        const dx = cx + (c - 0.5 * (cols - 1)) * 6.2;
        const dy = cy + (r - 0.5 * (rows - 1)) * 6.2;
        addGaussianSpotF32(p1, width, height, dx, dy, 260, 1.1);
      }
      // 2 secondary control signals in cells 2..5 (1 fused, 1 split by 7.5 px in cells 4 & 5)
      if (n >= 2) {
        addGaussianSpotF32(p2, width, height, cx - 3.1, cy - 3.1, 260, 1.1);
        const splitX = i >= 3 ? cx + 10.6 : cx + 3.1;
        addGaussianSpotF32(p2, width, height, splitX, cy + 3.1, 260, 1.1);
      }
    }

    const rep = await runFishDotsWasm(mask, p1, width, height, {
      secondaryProbe: p2,
      params: { pixel_size_um: 0.2, break_apart_threshold_um: 1.0, min_snr: 5.0 },
    });

    expect(rep.ruo_notice).toContain('Research Use Only');
    expect(rep.ruo_notice).toContain('Not for Clinical Diagnosis');
    expect(rep.dual_probe?.ruo_notice).toBe(rep.ruo_notice);
    expect(rep.cell_count).toBe(5);
    expect(rep.rnascope_bin_counts).toEqual([1, 1, 1, 1, 1]);
    expect(rep.rnascope_h_score).toBeCloseTo(200.0, 9);
    expect(rep.total_primary_dots_in_cells).toBe(36);
    expect(rep.total_secondary_dots_in_cells).toBe(8);
    expect(rep.dual_probe?.her2_cep17_total_ratio).toBeCloseTo(4.5, 4);
    expect(rep.dual_probe?.amplification_flag).toBe(true);
    expect(rep.dual_probe?.rearranged_cell_count).toBeGreaterThanOrEqual(2);
  });

  it('runs Comet Assay with Auto Right/Left skewness, < 3% OTM error, border rejection & Uint32Array labels', async () => {
    const width = 220;
    const height = 140;
    const img = new Float32Array(width * height).fill(15);
    const gtUndam = paintComet(img, width, height, 55.2, 45.0, 5.5, 90000, 20, 5, 5, 0, 0.5);
    const gtDam = paintComet(img, width, height, 130.4, 45.0, 5.5, 60000, 25, 6, 5, 40000, 0.5);
    // Border object on separate row (rejected)
    paintComet(img, width, height, 5.0, 115.0, 5.0, 60000, 15, 4, 4, 15000, 0.5);

    const res = await runCometAssayWasm(img, width, height, {
      pixel_size_um: 0.5,
      tail_direction: 'auto',
      min_comet_area_px: 40,
    });
    expect(res.labels).toBeInstanceOf(Uint32Array);
    expect(res.labels.length).toBe(width * height);
    expect(res.report.resolved_tail_direction).toBe('right');
    expect(res.report.comet_count).toBe(2);
    expect(res.report.rejected_border_count).toBe(1);

    const [c0, c1] = res.report.comets;
    expect(Math.abs(c0!.tail_dna_pct - gtUndam.tailDnaPct)).toBeLessThan(1.5);
    expect(Math.abs(c1!.tail_dna_pct - gtDam.tailDnaPct) / gtDam.tailDnaPct).toBeLessThan(0.03);
    expect(Math.abs(c1!.olive_tail_moment - gtDam.oliveTailMoment) / gtDam.oliveTailMoment).toBeLessThan(0.03);
    expect(res.report.cohort_summary).not.toBeNull();

    // Horizontally mirrored slide must auto-detect Left direction with matching OTM
    const imgLeft = new Float32Array(width * height);
    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        imgLeft[y * width + (width - 1 - x)] = img[y * width + x]!;
      }
    }
    const resLeft = await runCometAssayWasm(imgLeft, width, height, {
      pixel_size_um: 0.5,
      tail_direction: 'auto',
      min_comet_area_px: 40,
    });
    expect(resLeft.report.resolved_tail_direction).toBe('left');
    expect(resLeft.report.comet_count).toBe(2);
  });

  it('runs FRAP traces & raw stack with photobleaching correction, AICc model selection & SigCurve schema', async () => {
    const frames = 60;
    const bIdx = 5;
    const timeS = Float64Array.from({ length: frames }, (_, i) => i * 0.75);
    const tB = timeS[bIdx]!;
    const trueMf = 0.80;
    const trueK = 0.10;
    const trueTHalf = Math.LN2 / trueK;

    const bleach = new Float64Array(frames);
    const ref = new Float64Array(frames);
    const bg = new Float64Array(frames);
    for (let i = 0; i < frames; i += 1) {
      const t = timeS[i]!;
      const drift = Math.exp(-0.01 * t);
      bg[i] = 100;
      ref[i] = 100 + 1600 * drift;
      const rec = i < bIdx ? 1.0 : 0.2 + trueMf * 0.8 * (1 - Math.exp(-trueK * (t - tB)));
      bleach[i] = 100 + 1000 * drift * rec;
    }

    const rep = await runFrapTracesWasm(timeS, bleach, {
      reference: ref,
      background: bg,
      params: { bleach_frame_idx: bIdx },
    });
    expect(rep.preferred_model).toBe('single_exponential');
    expect(Math.abs(rep.mobile_fraction - trueMf) / trueMf).toBeLessThan(0.02);
    expect(Math.abs(rep.t_half_s - trueTHalf) / trueTHalf).toBeLessThan(0.02);
    expect(rep.single_exp.r_squared).toBeGreaterThan(0.999);

    // Validate SigCurveTableSchema wire contract!
    const parsedTable = SigCurveTableSchema.parse(rep.sigcurve_table);
    expect(parsedTable.kind).toBe('xy');
    expect(parsedTable.columns.length).toBe(5);

    // Raw (T, H, W) stack parity check
    const w = 8;
    const h = 8;
    const stack = new Float32Array(frames * w * h);
    const bMask = new Uint8Array(w * h);
    const rMask = new Uint8Array(w * h);
    const bgMask = new Uint8Array(w * h);
    bMask[9] = 1;
    bMask[10] = 1;
    rMask[13] = 1;
    rMask[14] = 1;
    bgMask[62] = 1;
    bgMask[63] = 1;
    for (let f = 0; f < frames; f += 1) {
      const off = f * w * h;
      stack.fill(bg[f]!, off, off + w * h);
      stack[off + 9] = bleach[f]!;
      stack[off + 10] = bleach[f]!;
      stack[off + 13] = ref[f]!;
      stack[off + 14] = ref[f]!;
    }
    const stackRep = await runFrapStackWasm(stack, frames, w, h, timeS, bMask, {
      referenceMask: rMask,
      backgroundMask: bgMask,
      params: { bleach_frame_idx: bIdx },
    });
    expect(Math.abs(stackRep.mobile_fraction - trueMf) / trueMf).toBeLessThan(0.02);
    expect(Math.abs(stackRep.t_half_s - trueTHalf) / trueTHalf).toBeLessThan(0.02);

    // Degenerate NaN/Inf safety across FISH & Comet WASM
    const dirty = new Float32Array(16 * 16);
    dirty[0] = Number.NaN;
    dirty[1] = Number.POSITIVE_INFINITY;
    const dMask = new Uint32Array(16 * 16);
    paintDiskLabel(dMask, 16, 16, 8, 8, 4, 1);
    const dFish = await runFishDotsWasm(dMask, dirty, 16, 16);
    expect(dFish.total_primary_dots_in_cells).toBe(0);
    const dComet = await runCometAssayWasm(dirty, 16, 16);
    expect(dComet.report.comet_count).toBe(0);
  });

  it('achieves 0-bit native <-> WASM SHA-256 parity across FISH, Comet Assay & FRAP', async () => {
    // Golden Fixture 1: Dual-probe DNA-FISH (2 cells, 64x40, quantized inputs for 0-bit identical buffer)
    const fw = 64;
    const fh = 40;
    const fMask = new Uint32Array(fw * fh);
    const fP1 = new Float32Array(fw * fh).fill(10);
    const fP2 = new Float32Array(fw * fh).fill(10);
    paintDiskLabel(fMask, fw, fh, 18, 20, 14, 1);
    paintDiskLabel(fMask, fw, fh, 46, 20, 14, 2);
    for (const [x, y] of [
      [13.2, 15.4],
      [22.6, 15.3],
      [13.4, 24.7],
      [22.5, 24.6],
    ] as const) {
      addGaussianSpotF32(fP1, fw, fh, x, y, 250, 1.1, true);
    }
    for (const [x, y] of [
      [13.4, 15.5],
      [22.4, 24.5],
    ] as const) {
      addGaussianSpotF32(fP2, fw, fh, x, y, 250, 1.1, true);
    }
    addGaussianSpotF32(fP1, fw, fh, 40.3, 16.2, 250, 1.1, true);
    addGaussianSpotF32(fP2, fw, fh, 40.5, 16.3, 250, 1.1, true);
    addGaussianSpotF32(fP1, fw, fh, 43.2, 24.5, 250, 1.1, true);
    addGaussianSpotF32(fP2, fw, fh, 50.7, 24.5, 250, 1.1, true);

    const fishRep = await runFishDotsWasm(fMask, fP1, fw, fh, {
      secondaryProbe: fP2,
      params: { pixel_size_um: 0.2, break_apart_threshold_um: 1.0, min_snr: 5.0 },
    });

    // Golden Fixture 2: Comet Assay (100x60, 1 damaged comet, quantized inputs)
    const cw = 100;
    const ch = 60;
    const cImg = new Float32Array(cw * ch).fill(15);
    paintComet(cImg, cw, ch, 35, 30, 5, 65000, 20, 5.5, 4.5, 35000, 0.5, true);
    const cometRes = await runCometAssayWasm(cImg, cw, ch, {
      pixel_size_um: 0.5,
      tail_direction: 'auto',
      min_comet_area_px: 30,
    });

    // Golden Fixture 3: FRAP bi-exponential traces (50 frames, quantized inputs)
    const frapT = Float64Array.from({ length: 50 }, (_, i) => i * 0.8);
    const frapBl = new Float64Array(50);
    const frapRef = new Float64Array(50);
    const frapBg = new Float64Array(50);
    for (let i = 0; i < 50; i += 1) {
      const t = frapT[i]!;
      const drift = Math.exp(-0.01 * t);
      const bg = 50;
      const rf = quant1024(bg + 1500 * drift);
      const rec =
        i < 5
          ? 1.0
          : 0.2 + 0.32 * (1 - Math.exp(-0.4 * (t - 4.0))) + 0.36 * (1 - Math.exp(-0.045 * (t - 4.0)));
      const bl = quant1024(bg + 1000 * drift * rec);
      frapBl[i] = bl;
      frapRef[i] = rf;
      frapBg[i] = bg;
    }
    const frapRep = await runFrapTracesWasm(frapT, frapBl, {
      reference: frapRef,
      background: frapBg,
      params: { bleach_frame_idx: 5 },
    });

    // Deterministic replay
    const frapRep2 = await runFrapTracesWasm(frapT, frapBl, {
      reference: frapRef,
      background: frapBg,
      params: { bleach_frame_idx: 5 },
    });
    expect(frapRep.report_sha256).toBe(frapRep2.report_sha256);

    // Exact 0-bit golden SHA-256 assertions (pinned to native cargo test)
    expect(fishRep.report_sha256).toBe(
      'bd59c0ed6b1f58c94f1e00b44023124d9aefb1cb6ca6b63fffbb187dd071607b',
    );
    expect(cometRes.report.labels_sha256).toBe(
      'c945479a5e7d3df8f0b65b7525f99fb3fbf3997900cca177872f2eac4bb1b034',
    );
    expect(cometRes.report.report_sha256).toBe(
      '404d5f9f114aa0023b498d745df0b0abac9ceeaf011766d92273e92030c54a15',
    );
    expect(frapRep.report_sha256).toBe(
      '55108a2c6c7d5650b305a7cc90a0b3e59a3c947b728e9c684804d113445fe341',
    );
  });
});
