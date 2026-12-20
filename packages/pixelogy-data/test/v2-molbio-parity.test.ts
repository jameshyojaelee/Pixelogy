import { describe, expect, it } from 'vitest';
import {
  runAnalyze2dPageDigeWasm,
  runAnalyzeCytokineArrayWasm,
  runAnalyzeEmsaWasm,
  runAnalyzeTlcPlateWasm,
  runFitHillIsothermWasm,
} from '../src/index.js';

/** Purely algebraic C1 bump `(1 - q)^2` using only +,-,*,/ -> 0-bit identical in Rust and JS. */
function algebraicBump(dx: number, dy: number, rx: number, ry: number): number {
  const q = (dx * dx) / (rx * rx) + (dy * dy) / (ry * ry);
  if (q >= 1.0) {
    return 0.0;
  }
  const t = 1.0 - q;
  return t * t;
}

describe('Wave V2-3 Track 3B — Molbio WASM Execution & 0-Bit Native Parity', () => {
  it('runs EMSA / Gel-Shift binding assay and Hill isotherm fitting with < 3% Kd accuracy', async () => {
    const w = 240;
    const h = 140;
    const concs = [0.0, 0.5, 2.0, 6.0, 12.5, 25.0, 60.0, 200.0];
    const trueKd = 12.5;
    const trueN = 1.6;
    const img = new Float64Array(w * h);
    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        img[y * w + x] = 120.0 + 0.25 * x + 0.35 * y;
      }
    }
    for (let i = 0; i < concs.length; i += 1) {
      const c = concs[i]!;
      const cx = 18.0 + i * 29.0;
      const cn = c <= 0 ? 0 : Math.pow(c, trueN);
      const fb = c <= 0 ? 0 : cn / (Math.pow(trueKd, trueN) + cn);
      for (let y = 0; y < h; y += 1) {
        const dyB = y - 40.0;
        const dyU = y - 102.0;
        const gB = Math.exp(-(dyB * dyB) / (2 * 3.8 * 3.8));
        const gU = Math.exp(-(dyU * dyU) / (2 * 3.8 * 3.8));
        for (let x = 0; x < w; x += 1) {
          const dx = x - cx;
          const gX = Math.exp(-(dx * dx) / (2 * 3.8 * 3.8));
          img[y * w + x] = img[y * w + x]! + 3500.0 * gX * (fb * gB + (1 - fb) * gU);
        }
      }
    }

    const res = await runAnalyzeEmsaWasm(img, w, h, {
      concentrations_nm: concs,
      constrain_bounds: true,
      polarity: 'auto',
    });

    expect(res.lanes).toHaveLength(concs.length);
    expect(res.fit.converged).toBe(true);
    expect(Math.abs(res.fit.kd - trueKd) / trueKd).toBeLessThan(0.03);
    expect(Math.abs(res.fit.hill_n - trueN) / trueN).toBeLessThan(0.05);
    expect(res.fit.r_squared).toBeGreaterThan(0.995);
    expect(res.sigcurve_dose_nm).toEqual(concs);
    expect(res.sigcurve_curve_x_nm).toHaveLength(64);
    expect(res.sigcurve_curve_y).toHaveLength(64);

    // Direct Hill fit helper matches
    const direct = await runFitHillIsothermWasm(concs, res.sigcurve_response, true);
    expect(direct.kd).toBeCloseTo(res.fit.kd, 10);
    expect(direct.hill_n).toBeCloseTo(res.fit.hill_n, 10);
  });

  it('runs 2D-PAGE / DIGE spot matching with affine alignment & Cy2 normalization', async () => {
    const w = 160;
    const h = 160;
    const ref = new Float64Array(w * h).fill(80.0);
    const test = new Float64Array(w * h).fill(90.0);
    const cy2Ref = new Float64Array(w * h).fill(70.0);
    const cy2Test = new Float64Array(w * h).fill(75.0);

    const spots: Array<[number, number, number, number]> = [
      [30, 30, 1400, 1.0],
      [75, 28, 1200, 2.5],
      [120, 34, 1500, 0.4],
      [34, 78, 1300, 3.0],
      [82, 82, 1600, 1.0],
      [124, 80, 1100, 0.5],
      [36, 124, 1250, 2.0],
      [84, 126, 1450, 1.0],
      [122, 122, 1350, 0.35],
    ];

    const addSpot = (arr: Float64Array, cx: number, cy: number, amp: number, s = 2.6) => {
      for (let y = 0; y < h; y += 1) {
        const dy = y - cy;
        for (let x = 0; x < w; x += 1) {
          const dx = x - cx;
          arr[y * w + x] = arr[y * w + x]! + amp * Math.exp(-(dx * dx + dy * dy) / (2 * s * s));
        }
      }
    };

    for (const [sx, sy, amp, fc] of spots) {
      addSpot(ref, sx, sy, amp);
      // Shifted (+6.5, -5.0) + 1.4x loading gain compensated by Cy2
      addSpot(test, sx + 6.5, sy - 5.0, amp * fc * 1.4);
      addSpot(cy2Ref, sx, sy, 1800);
      addSpot(cy2Test, sx + 6.5, sy - 5.0, 1800 * 1.4);
    }

    const res = await runAnalyze2dPageDigeWasm(ref, test, w, h, {
      cy2Ref,
      cy2Test,
      params: {
        polarity: 'light_on_dark',
        sigma_min: 1.5,
        sigma_max: 4.5,
        max_match_dist_px: 12.0,
        alignment_mode: 'auto_affine',
      },
    });

    expect(res.summary.cy2_normalized).toBe(true);
    expect(res.matched_spots).toHaveLength(spots.length);
    for (const m of res.matched_spots) {
      const gt = spots.find(([sx, sy]) => Math.abs(sx - m.ref_xy[0]) < 1.5 && Math.abs(sy - m.ref_xy[1]) < 1.5);
      expect(gt).toBeDefined();
      const errPct = (100 * Math.abs(m.fold_change - gt![3])) / gt![3];
      expect(errPct).toBeLessThan(3.0);
    }
  });

  it('runs Cytokine Array on a 3-degree tilted membrane and TLC Plate Quantifier', async () => {
    // 3-degree tilted 6x8 cytokine array with auto-detected grid
    const cw = 260;
    const ch = 200;
    const rows = 6;
    const cols = 8;
    const tiltRad = (3.0 * Math.PI) / 180;
    const ct = Math.cos(tiltRad);
    const st = Math.sin(tiltRad);

    const makeMembrane = (lvls: number[][], expScale: number) => {
      const img = new Float64Array(cw * ch).fill(100);
      for (let r = 0; r < rows; r += 1) {
        for (let c = 0; c < cols; c += 1) {
          const lv = lvls[r]![Math.floor(c / 2)]!;
          if (lv <= 0) continue;
          const u = (c - 3.5) * 24.0;
          const v = (r - 2.5) * 24.0;
          const sx = 130 + u * ct - v * st;
          const sy = 100 + u * st + v * ct;
          for (let y = 0; y < ch; y += 1) {
            for (let x = 0; x < cw; x += 1) {
              const r2 = (x - sx) ** 2 + (y - sy) ** 2;
              if (r2 < 120) {
                img[y * cw + x] = img[y * cw + x]! + 3000 * expScale * lv * Math.exp(-r2 / 8.0);
              }
            }
          }
        }
      }
      return img;
    };

    const ctrlLvls = [
      [1.0, 0.4, 0.5, 1.0],
      [0.3, 0.5, 0.6, 0.4],
      [0.5, 0.25, 0.8, 0.5],
      [0.4, 0.6, 0.4, 0.3],
      [0.5, 0.4, 0.5, 0.6],
      [1.0, 0.4, 0.5, 0.0],
    ];
    const treatLvls = [
      [1.0, 0.4, 0.5, 1.0],
      [0.9, 0.5, 0.3, 0.4],
      [0.5, 1.0, 0.2, 0.5],
      [0.4, 0.6, 0.4, 0.3],
      [0.5, 0.4, 0.5, 0.6],
      [1.0, 0.4, 0.5, 0.0],
    ];

    const cyto = await runAnalyzeCytokineArrayWasm(
      makeMembrane(treatLvls, 1.0),
      cw,
      ch,
      {
        rows,
        cols,
        spot_radius_px: 5.5,
        duplicate_axis: 'horizontal',
        positive_ref_spots: [
          [0, 0],
          [0, 1],
          [0, 6],
          [0, 7],
          [5, 0],
          [5, 1],
        ],
        negative_ref_spots: [
          [5, 6],
          [5, 7],
        ],
        analyte_labels: { '2,2': 'IL-6', '2,4': 'CXCL10' },
        polarity: 'light_on_dark',
      },
      makeMembrane(ctrlLvls, 1.25),
    );
    expect(cyto.grid_auto_detected).toBe(true);
    expect(Math.abs(cyto.estimated_tilt_deg - 3.0)).toBeLessThan(0.15);
    const il6 = cyto.analytes.find((a) => a.label === 'IL-6');
    const cxcl10 = cyto.analytes.find((a) => a.label === 'CXCL10');
    expect(il6).toBeDefined();
    expect(cxcl10).toBeDefined();
    expect(Math.abs(il6!.fold_change! - 4.0) / 4.0).toBeLessThan(0.02);
    expect(Math.abs(cxcl10!.fold_change! - 0.25) / 0.25).toBeLessThan(0.02);
    expect(cyto.median_duplicate_cv_pct).toBeLessThan(2.0);

    // TLC plate with auto-detected origin & front
    const tw = 160;
    const th = 220;
    const tImg = new Float64Array(tw * th).fill(220);
    for (let x = 0; x < tw; x += 1) {
      tImg[22 * tw + x] = 175;
      tImg[198 * tw + x] = 172;
    }
    const span = 198 - 22;
    const addTlcSpot = (cx: number, rf: number, relPct: number) => {
      const cy = 198 - rf * span;
      const amp = relPct * 2.0;
      for (let y = 0; y < th; y += 1) {
        for (let x = 0; x < tw; x += 1) {
          const g = Math.exp(-((x - cx) ** 2) / 32 - ((y - cy) ** 2) / 24);
          tImg[y * tw + x] = tImg[y * tw + x]! - amp * g;
        }
      }
    };
    addTlcSpot(48, 0.25, 30);
    addTlcSpot(48, 0.72, 70);
    addTlcSpot(112, 0.50, 100);

    const tlc = await runAnalyzeTlcPlateWasm(tImg, tw, th, {
      expected_lanes: 2,
      polarity: 'auto',
    });
    expect(tlc.origin_auto_detected).toBe(true);
    expect(tlc.front_auto_detected).toBe(true);
    expect(tlc.lanes).toHaveLength(2);
    expect(tlc.lanes[0]!.spots).toHaveLength(2);
    expect(Math.abs(tlc.lanes[0]!.spots[0]!.rf - 0.25)).toBeLessThan(0.01);
    expect(Math.abs(tlc.lanes[0]!.spots[1]!.rf - 0.72)).toBeLessThan(0.01);
    expect(Math.abs(tlc.lanes[0]!.spots[0]!.relative_area_pct - 30) / 30).toBeLessThan(0.03);
    expect(Math.abs(tlc.lanes[0]!.spots[1]!.relative_area_pct - 70) / 70).toBeLessThan(0.03);
  });

  it('handles NaN / Inf / zero planes safely without panics or NaN outputs', async () => {
    const dirty = new Float64Array(40 * 40).fill(0);
    dirty[0] = Number.NaN;
    dirty[1] = Number.POSITIVE_INFINITY;
    dirty[2] = Number.NEGATIVE_INFINITY;

    const e = await runAnalyzeEmsaWasm(dirty, 40, 40, { concentrations_nm: [0, 1, 10, 100] });
    expect(Number.isFinite(e.fit.kd)).toBe(true);
    const d = await runAnalyze2dPageDigeWasm(dirty, dirty, 40, 40);
    expect(d.matched_spots).toHaveLength(0);
    const c = await runAnalyzeCytokineArrayWasm(dirty, 40, 40, {
      rows: 4,
      cols: 4,
      spot_radius_px: 3,
    });
    expect(Number.isFinite(c.positive_ref_mean)).toBe(true);
    const t = await runAnalyzeTlcPlateWasm(dirty, 40, 40);
    expect(t.total_spots).toBe(0);
  });

  it('achieves 0-bit Native <-> WASM SHA-256 parity across all 4 molbio engines', async () => {
    // 1. EMSA golden algebraic phantom
    const ew = 120;
    const eh = 80;
    const econcs = [0.0, 2.0, 8.0, 20.0, 60.0, 250.0];
    const eimg = new Float64Array(ew * eh).fill(100.0);
    for (let i = 0; i < econcs.length; i += 1) {
      const c = econcs[i]!;
      const cx = 14.0 + i * 18.0;
      const fb = c / (15.0 + c);
      for (let y = 0; y < eh; y += 1) {
        for (let x = 0; x < ew; x += 1) {
          const b = algebraicBump(x - cx, y - 24.0, 6.0, 6.0);
          const u = algebraicBump(x - cx, y - 58.0, 6.0, 6.0);
          eimg[y * ew + x] = eimg[y * ew + x]! + 2000.0 * (fb * b + (1.0 - fb) * u);
        }
      }
    }
    const emsaRes = await runAnalyzeEmsaWasm(eimg, ew, eh, {
      concentrations_nm: econcs,
      polarity: 'light_on_dark',
      constrain_bounds: true,
    });

    // 2. 2D-PAGE golden algebraic phantom
    const dw = 96;
    const dh = 96;
    const dref = new Float64Array(dw * dh).fill(50.0);
    const dtest = new Float64Array(dw * dh).fill(50.0);
    const dspots: Array<[number, number, number, number]> = [
      [20.0, 22.0, 1000.0, 1.0],
      [52.0, 20.0, 1200.0, 2.0],
      [76.0, 28.0, 900.0, 0.5],
      [24.0, 62.0, 1500.0, 1.0],
      [56.0, 66.0, 1100.0, 3.0],
      [74.0, 72.0, 1300.0, 0.4],
    ];
    for (const [sx, sy, amp, fc] of dspots) {
      for (let y = 0; y < dh; y += 1) {
        for (let x = 0; x < dw; x += 1) {
          dref[y * dw + x] = dref[y * dw + x]! + amp * algebraicBump(x - sx, y - sy, 6.0, 6.0);
          dtest[y * dw + x] =
            dtest[y * dw + x]! + amp * fc * algebraicBump(x - (sx + 4.0), y - (sy - 3.0), 6.0, 6.0);
        }
      }
    }
    const digeRes = await runAnalyze2dPageDigeWasm(dref, dtest, dw, dh, {
      params: {
        polarity: 'light_on_dark',
        sigma_min: 1.5,
        sigma_max: 4.0,
        num_scales: 4,
        min_snr: 4.0,
        nms_radius_px: 4,
        max_match_dist_px: 10.0,
        alignment_mode: 'auto_affine',
        fold_change_threshold: 1.5,
      },
    });

    // 3. Cytokine array golden algebraic phantom
    const cw = 120;
    const ch = 96;
    const cTreat = new Float64Array(cw * ch).fill(40.0);
    const cCtrl = new Float64Array(cw * ch).fill(40.0);
    const cLvlsCtrl = [
      [1.0, 1.0],
      [0.4, 0.5],
      [0.6, 0.25],
      [1.0, 0.0],
    ];
    const cLvlsTreat = [
      [1.0, 1.0],
      [1.2, 0.5],
      [0.3, 0.75],
      [1.0, 0.0],
    ];
    for (let r = 0; r < 4; r += 1) {
      for (let c = 0; c < 4; c += 1) {
        const u = c / 3.0;
        const v = r / 3.0;
        const cx = 24.0 + u * 72.0 - v * 3.0;
        const cy = 20.0 + u * 4.0 + v * 54.0;
        const lc = cLvlsCtrl[r]![Math.floor(c / 2)]!;
        const lt = cLvlsTreat[r]![Math.floor(c / 2)]!;
        for (let y = 0; y < ch; y += 1) {
          for (let x = 0; x < cw; x += 1) {
            const b = algebraicBump(x - cx, y - cy, 5.5, 5.5);
            cCtrl[y * cw + x] = cCtrl[y * cw + x]! + 1000.0 * lc * b;
            cTreat[y * cw + x] = cTreat[y * cw + x]! + 1000.0 * lt * b;
          }
        }
      }
    }
    const cytoRes = await runAnalyzeCytokineArrayWasm(
      cTreat,
      cw,
      ch,
      {
        rows: 4,
        cols: 4,
        spot_radius_px: 5.5,
        duplicate_axis: 'horizontal',
        corners: {
          top_left: [24.0, 20.0],
          top_right: [96.0, 24.0],
          bottom_left: [21.0, 74.0],
          bottom_right: [93.0, 78.0],
        },
        positive_ref_spots: [
          [0, 0],
          [0, 1],
          [3, 0],
          [3, 1],
        ],
        negative_ref_spots: [
          [3, 2],
          [3, 3],
        ],
        polarity: 'light_on_dark',
      },
      cCtrl,
    );

    // 4. TLC golden algebraic phantom
    const tw = 80;
    const th = 120;
    const timg = new Float64Array(tw * th).fill(200.0);
    const tSpots: Array<[number, number, number]> = [
      [24.0, 108.0 - 0.25 * 96.0, 60.0],
      [24.0, 108.0 - 0.75 * 96.0, 90.0],
      [56.0, 108.0 - 0.5 * 96.0, 80.0],
    ];
    for (const [sx, sy, amp] of tSpots) {
      for (let y = 0; y < th; y += 1) {
        for (let x = 0; x < tw; x += 1) {
          timg[y * tw + x] = timg[y * tw + x]! - amp * algebraicBump(x - sx, y - sy, 6.0, 6.0);
        }
      }
    }
    const tlcRes = await runAnalyzeTlcPlateWasm(timg, tw, th, {
      y_origin: 108.0,
      y_front: 12.0,
      expected_lanes: 2,
      polarity: 'dark_on_light',
    });

    // Lock exact 0-bit Native Rust <-> WASM golden SHA-256 digests
    expect(emsaRes.result_sha256).toBe(
      'd9559d4526436ccf2a8e6eaecd01a54c1bcf82a2ad556f4614df75f577375de9',
    );
    expect(digeRes.result_sha256).toBe(
      '106a94bf82a7b0b7952bef878570318dceee691537aeb124c6c361c366f22b78',
    );
    expect(cytoRes.result_sha256).toBe(
      '263bb5658bde3acd0f8fc088499d7920fcc7fe67d8b3f01bd4f856b6afb0c0a4',
    );
    expect(tlcRes.result_sha256).toBe(
      '46d0539125efb392d0a58deeadade53ab2f233619e72ea1d9869bdc416e2c4e0',
    );
  });
});
