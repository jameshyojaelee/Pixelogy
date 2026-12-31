import { describe, expect, it } from 'vitest';
import {
  SigCurveTableSchema,
  runFlimDecayWasm,
  runFlimPhasorWasm,
  runIvisFluxWasm,
  runMicroCtBoneWasm,
  runSmlmDbscanWasm,
  runSmlmFrcWasm,
  runTumorVolume3dWasm,
} from '../src/index.js';

function quant1024(v: number): number {
  return Math.round(v * 1024) / 1024;
}

/** Simple deterministic Mulberry32 PRNG for synthetic JS SMLM tests. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function nextNormal(rand: () => number): number {
  const u1 = Math.max(rand(), 1e-12);
  const u2 = rand();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

describe('Wave V2-4 Track 4C — Preclinical 3D (RUO) & Biophysics (FLIM/SMLM) WASM Parity', () => {
  it('runs IVIS radiance calibration, ROI integration, RUO notice & SigCurve cohort table', async () => {
    const w = 48;
    const h = 48;
    const fovCm = 9.6; // 0.2 cm/px => 0.04 cm^2/px
    const pxArea = (fovCm / w) * (fovCm / h);
    const bgRad = 1.0e4;
    const lesionRad = 2.0e6;
    const exposureS = 10.0;
    const fStop = 2.0;
    const efficiency = 0.4;
    const darkOffset = 50.0;
    const sensorWidthCm = 12.8;
    const mag = sensorWidthCm / fovCm;
    const omegaLens = mag * mag * (Math.PI / (4 * fStop * fStop));

    const rawCounts = new Float64Array(w * h);
    let circlePx = 0;
    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        const dx = x - 16;
        const dy = y - 16;
        const rad = dx * dx + dy * dy <= 25 ? lesionRad : bgRad;
        if (dx * dx + dy * dy <= 25) circlePx += 1;
        rawCounts[y * w + x] = darkOffset + rad * exposureS * pxArea * omegaLens * efficiency;
      }
    }

    const rep = await runIvisFluxWasm(rawCounts, w, h, {
      fov_cm: fovCm,
      calibration: {
        mode: 'raw_counts',
        exposure_s: exposureS,
        binning: 1,
        f_stop: fStop,
        efficiency,
        dark_offset_counts: darkOffset,
      },
      rois: [
        {
          id: 'bg',
          label: 'Background',
          is_background: true,
          geometry: { shape: 'rect', x: 32, y: 32, width: 10, height: 10 },
        },
        {
          id: 'm1',
          label: 'Mouse_1',
          group: 'Vehicle',
          geometry: { shape: 'circle', cx: 16, cy: 16, radius_px: 5 },
        },
        {
          id: 'm2',
          label: 'Mouse_2',
          group: 'Treated',
          geometry: {
            shape: 'polygon',
            vertices: [
              [30.5, 5.5],
              [38.5, 5.5],
              [38.5, 13.5],
              [30.5, 13.5],
            ],
          },
        },
      ],
    });

    expect(rep.ruo_notice).toBe('Research Use Only — Not for Clinical Diagnosis (RUO)');
    expect(rep.rois[1]!.pixel_count).toBe(circlePx);
    const expectedFlux = lesionRad * circlePx * pxArea * 4 * Math.PI;
    expect(Math.abs(rep.rois[1]!.average_radiance - lesionRad) / lesionRad).toBeLessThan(1e-9);
    expect(Math.abs(rep.rois[1]!.total_flux_p_s - expectedFlux) / expectedFlux).toBeLessThan(1e-9);
    expect(rep.rois[1]!.sbr).toBeCloseTo(lesionRad / bgRad, 6);

    const parsedTable = SigCurveTableSchema.parse(rep.sigcurve_table);
    expect(parsedTable.kind).toBe('column');
    expect(parsedTable.columns.length).toBe(2);
  });

  it('runs Micro-CT 3D bone morphometry (BV/TV, BS/BV, Tb.Th, Tb.Sp, Tb.N, BMD) with RUO notice', async () => {
    const w = 32;
    const h = 32;
    const d = 32;
    const vol = new Float64Array(w * h * d);
    // 2 bone slabs of 8 voxels (80 um): z in [4..12) and [20..28) => BV/TV = 50%, Tb.Th = 80 um, Tb.Sp = 80 um
    for (let z = 0; z < d; z += 1) {
      const isBone = (z >= 4 && z < 12) || (z >= 20 && z < 28);
      const hu = isBone ? 1000 : 0;
      vol.fill(hu, z * w * h, (z + 1) * w * h);
    }

    const rep = await runMicroCtBoneWasm(vol, w, h, d, {
      params: {
        voxel_size_um: [10, 10, 10],
        bmd_phantom_points: [
          { hu: 0, density_mg_ha_cm3: 0 },
          { hu: 1200, density_mg_ha_cm3: 600 },
        ],
      },
    });

    expect(rep.ruo_notice).toBe('Research Use Only — Not for Clinical Diagnosis (RUO)');
    expect(Math.abs(rep.bv_tv_pct - 50) / 50).toBeLessThan(0.01);
    expect(Math.abs(rep.tb_th_um - 80) / 80).toBeLessThan(0.05);
    expect(Math.abs(rep.tb_sp_um - 80) / 80).toBeLessThan(0.05);
    expect(Math.abs(rep.tb_n_per_mm - 6.25) / 6.25).toBeLessThan(0.05);
    expect(rep.bmd_mg_ha_cm3).toBeCloseTo(250.0, 6);
    expect(rep.tmd_mg_ha_cm3).toBeCloseTo(500.0, 6);
  });

  it('runs 3D Tumor VOI volume, sphericity, RECIST 3D diameter & necrosis core fraction with RUO notice', async () => {
    const w = 36;
    const h = 36;
    const d = 36;
    const rMm = 10;
    const sp = 0.75;
    const center = 18 * sp;
    const vol = new Float64Array(w * h * d);
    const mask = new Uint8Array(w * h * d);
    for (let z = 0; z < d; z += 1) {
      const dz = z * sp - center;
      for (let y = 0; y < h; y += 1) {
        const dy = y * sp - center;
        for (let x = 0; x < w; x += 1) {
          const dx = x * sp - center;
          const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
          const idx = (z * h + y) * w + x;
          if (dist <= rMm) {
            mask[idx] = 1;
            vol[idx] = dist <= 5 ? 10 : 100;
          }
        }
      }
    }

    const rep = await runTumorVolume3dWasm(vol, mask, w, h, d, {
      voxel_size_mm: [sp, sp, sp],
      necrosis_threshold: 40,
    });

    const trueVol = (4 / 3) * Math.PI * rMm ** 3;
    expect(rep.ruo_notice).toBe('Research Use Only — Not for Clinical Diagnosis (RUO)');
    expect(Math.abs(rep.volume_mm3 - trueVol) / trueVol).toBeLessThan(0.02);
    expect(Math.abs(rep.recist_3d_longest_diameter_mm - 20) / 20).toBeLessThan(0.02);
    expect(Math.abs(rep.sphericity - 1.0)).toBeLessThan(0.03);
    expect(Math.abs(rep.necrosis_core_fraction - 0.125)).toBeLessThan(0.02);
    expect(rep.max_intensity).toBe(100);
  });

  it('runs FLIM phasor (universal semicircle & 2-component tie-line) and LM decay fitting via WASM', async () => {
    const bins = 128;
    const freqMhz = 80;
    const periodNs = 1000 / freqMhz;
    const dt = periodNs / bins;
    const tauTrue = 2.5;
    const stack = new Float64Array(bins * 4);
    for (let k = 0; k < bins; k += 1) {
      const t = (k + 0.5) * dt;
      const v = 5000 * Math.exp(-t / tauTrue);
      for (let p = 0; p < 4; p += 1) {
        stack[k * 4 + p] = v;
      }
    }

    const ph = await runFlimPhasorWasm(stack, bins, 2, 2, {
      params: { freq_mhz: freqMhz },
    });
    expect(ph.gMap).toBeInstanceOf(Float64Array);
    expect(ph.sMap).toBeInstanceOf(Float64Array);
    expect(ph.report.mean_semicircle_distance).toBeLessThan(1e-3);
    expect(Math.abs(ph.report.mean_tau_phi_ns - tauTrue) / tauTrue).toBeLessThan(0.01);
    expect(Math.abs(ph.report.mean_tau_m_ns - tauTrue) / tauTrue).toBeLessThan(0.01);

    // Bi-exponential decay fit
    const n = 128;
    const timeNs = Float64Array.from({ length: n }, (_, i) => i * 0.1);
    const counts = Float64Array.from(
      { length: n },
      (_, i) => 6000 * Math.exp(-timeNs[i]! / 0.6) + 4000 * Math.exp(-timeNs[i]! / 3.2) + 20,
    );
    const dec = await runFlimDecayWasm(timeNs, counts);
    expect(dec.preferred_model).toBe('bi_exponential');
    expect(Math.abs(dec.bi_exp.tau1_ns - 0.6) / 0.6).toBeLessThan(0.01);
    expect(Math.abs(dec.bi_exp.tau2_ns - 3.2) / 3.2).toBeLessThan(0.01);
  });

  it('runs SMLM DBSCAN (2D/3D) and FRC resolution (sigma=15 nm tighter than sigma=40 nm)', async () => {
    const x: number[] = [];
    const y: number[] = [];
    for (const [cx, cy] of [
      [100, 100],
      [500, 100],
      [300, 450],
    ] as const) {
      for (let k = 0; k < 20; k += 1) {
        const ang = (2 * Math.PI * k) / 20;
        const r = 10 + (k % 4) * 4;
        x.push(cx + r * Math.cos(ang));
        y.push(cy + r * Math.sin(ang));
      }
    }
    x.push(800, 820);
    y.push(800, 50);

    const db = await runSmlmDbscanWasm(x, y, {
      params: { eps_nm: 30, min_pts: 5, use_3d: false },
    });
    expect(db.clusterLabels).toBeInstanceOf(Uint32Array);
    expect(db.report.cluster_count).toBe(3);
    expect(db.report.clustered_localizations).toBe(60);
    expect(db.report.noise_localizations).toBe(2);

    // FRC comparison on synthetic crossing filaments with sigma=15 vs sigma=40 nm
    const makeFilaments = (sigma: number, seed: number) => {
      const rand = mulberry32(seed);
      const fx: number[] = [];
      const fy: number[] = [];
      for (let l = 0; l < 6; l += 1) {
        const off = 180 + l * 220;
        for (let k = 0; k < 1500; k += 1) {
          const s = 120 + 1200 * rand();
          const tx = l % 2 === 0 ? s : off;
          const ty = l % 2 === 0 ? off : s;
          fx.push(tx + sigma * nextNormal(rand));
          fy.push(ty + sigma * nextNormal(rand));
        }
      }
      return { fx, fy };
    };

    const s15 = makeFilaments(15, 101);
    const s40 = makeFilaments(40, 202);
    const frc15 = await runSmlmFrcWasm(s15.fx, s15.fy, {
      pixel_size_nm: 6,
      grid_size: 256,
      seed: 20260401,
    });
    const frc40 = await runSmlmFrcWasm(s40.fx, s40.fy, {
      pixel_size_nm: 6,
      grid_size: 256,
      seed: 20260401,
    });
    expect(frc15.threshold_crossed).toBe(true);
    expect(frc40.threshold_crossed).toBe(true);
    expect(frc40.resolution_nm).toBeGreaterThan(frc15.resolution_nm * 1.8);
    expect(frc15.resolution_nm).toBeGreaterThan(2.355 * 15 * 0.7);
    expect(frc15.resolution_nm).toBeLessThan(2.355 * 15 * 1.7);
  });

  it('achieves 0-bit native <-> WASM SHA-256 parity across all 7 Preclinical & Biophysics assays', async () => {
    // Fixture 1: IVIS Direct Radiance (16x16)
    const ivisImg = new Float64Array(16 * 16).fill(100);
    for (let y = 2; y < 7; y += 1) {
      for (let x = 2; x < 7; x += 1) {
        ivisImg[y * 16 + x] = 50_000;
      }
    }
    for (let y = 9; y < 14; y += 1) {
      for (let x = 9; x < 14; x += 1) {
        ivisImg[y * 16 + x] = 15_000;
      }
    }
    const ivisRep = await runIvisFluxWasm(ivisImg, 16, 16, {
      fov_cm: 12.8,
      calibration: { mode: 'direct_radiance' },
      rois: [
        {
          id: 'bg',
          label: 'BG',
          is_background: true,
          geometry: { shape: 'rect', x: 10, y: 1, width: 4, height: 4 },
        },
        {
          id: 'v1',
          label: 'Vehicle_1',
          group: 'Vehicle',
          geometry: { shape: 'circle', cx: 4, cy: 4, radius_px: 2.5 },
        },
        {
          id: 't1',
          label: 'Treated_1',
          group: 'Treated',
          geometry: {
            shape: 'polygon',
            vertices: [
              [8.5, 8.5],
              [13.5, 8.5],
              [13.5, 13.5],
              [8.5, 13.5],
            ],
          },
        },
      ],
    });

    // Fixture 2: Micro-CT Bone Morphometry (16x16x16)
    const ctVol = new Float64Array(16 * 16 * 16);
    for (let z = 0; z < 16; z += 1) {
      if ((z >= 2 && z < 6) || (z >= 10 && z < 14)) {
        ctVol.fill(1000, z * 256, (z + 1) * 256);
      }
    }
    const ctRep = await runMicroCtBoneWasm(ctVol, 16, 16, 16, {
      params: {
        voxel_size_um: [10, 10, 10],
        bmd_phantom_points: [
          { hu: 0, density_mg_ha_cm3: 0 },
          { hu: 1200, density_mg_ha_cm3: 600 },
        ],
      },
    });

    // Fixture 3: 3D Tumor Volume (20x20x20 sphere R=6 with R=3 necrotic core)
    const tVol = new Float64Array(20 * 20 * 20);
    const tMask = new Uint8Array(20 * 20 * 20);
    for (let z = 0; z < 20; z += 1) {
      for (let y = 0; y < 20; y += 1) {
        for (let x = 0; x < 20; x += 1) {
          const d2 = (x - 10) ** 2 + (y - 10) ** 2 + (z - 10) ** 2;
          if (d2 <= 36) {
            const idx = (z * 20 + y) * 20 + x;
            tMask[idx] = 1;
            tVol[idx] = d2 <= 9 ? 15 : 90;
          }
        }
      }
    }
    const tumorRep = await runTumorVolume3dWasm(tVol, tMask, 20, 20, 20, {
      voxel_size_mm: [1, 1, 1],
      necrosis_threshold: 40,
    });

    // Fixture 4: FLIM Phasor (64 bins, 2x2, quantized)
    const flimStack = new Float64Array(64 * 4);
    const dt = 12.5 / 64;
    for (let k = 0; k < 64; k += 1) {
      const t = (k + 0.5) * dt;
      const v = quant1024(400 * Math.exp(-t / 0.5) + 600 * Math.exp(-t / 3.5));
      for (let p = 0; p < 4; p += 1) {
        flimStack[k * 4 + p] = v;
      }
    }
    const phasorRes = await runFlimPhasorWasm(flimStack, 64, 2, 2, {
      params: { freq_mhz: 80, two_component_tau_ns: [0.5, 3.5] },
    });

    // Fixture 5: FLIM Decay (64 bins quantized)
    const decT = Float64Array.from({ length: 64 }, (_, k) => k * 0.125);
    const decY = Float64Array.from(decT, (t) =>
      quant1024(5000 * Math.exp(-t / 0.6) + 3000 * Math.exp(-t / 3.2) + 25),
    );
    const decayRep = await runFlimDecayWasm(decT, decY);

    // Fixture 6 & 7: SMLM DBSCAN & FRC (quantized)
    const sx: number[] = [];
    const sy: number[] = [];
    for (const [cx, cy] of [
      [100, 100],
      [350, 100],
      [225, 320],
    ] as const) {
      for (let k = 0; k < 16; k += 1) {
        const ang = (2 * Math.PI * k) / 16;
        const r = 10 + (k % 4) * 5;
        sx.push(quant1024(cx + r * Math.cos(ang)));
        sy.push(quant1024(cy + r * Math.sin(ang)));
      }
    }
    sx.push(450);
    sy.push(450);
    const dbscanRes = await runSmlmDbscanWasm(sx, sy, {
      params: { eps_nm: 30, min_pts: 4, use_3d: false },
    });
    const frcRep = await runSmlmFrcWasm(sx, sy, {
      pixel_size_nm: 8,
      grid_size: 64,
      seed: 42,
      num_splits: 1,
    });

    // Exact 0-bit golden SHA-256 assertions (pinned identically to native cargo test)
    expect(ivisRep.report_sha256).toBe(
      'fbcd8b4d2dcf14927d83216a1d0b8fc97d8b7ebd22d1eb270fcb8eea63dbfccf',
    );
    expect(ctRep.report_sha256).toBe(
      '8a34b3b72d564b1b1fce087e214351bafc5ae739e60393f466dbce187d251dbb',
    );
    expect(tumorRep.report_sha256).toBe(
      '2b93172d90373a6c1a4882968440a178fadfc16087b41f9fc6b2d2ca64ddc677',
    );
    expect(phasorRes.report.report_sha256).toBe(
      'ef6af010d0f112c0532dc478dce24be239a018e516b12548bc723d2934101719',
    );
    expect(decayRep.report_sha256).toBe(
      '60ac8956761b58f696f0fc8991172aa05d1a960807ee43c73326ddb4bad5c2cc',
    );
    expect(dbscanRes.report.report_sha256).toBe(
      '264d5895e8d59d9cd776b517b96e66854f4de6b5d32abc4d2d721c8412b89614',
    );
    expect(frcRep.report_sha256).toBe(
      'b62ef1f80ed6f06097618b268bbed818b5c29d7c998c91df8f78ed7b42061e8a',
    );
  });
});
