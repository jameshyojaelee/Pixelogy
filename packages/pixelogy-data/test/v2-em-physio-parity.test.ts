import { describe, expect, it } from 'vitest';
import {
  runArenaBehaviorWasm,
  runBeatKineticsWasm,
  runCasaMotilityStackWasm,
  runCasaMotilityWasm,
  runContactAngleWasm,
  runDendriticSpinesWasm,
  runEmMitochondriaWasm,
  runFftDSpacingWasm,
  runMicrofluidicDropletsWasm,
  runMiniscopeCnmfWasm,
  runMyelinGRatioWasm,
  runPlantMorphologyWasm,
  runVesiclesNanoparticlesWasm,
} from '../src/index.js';

function quant1024(v: number): number {
  return Math.round(v * 1024) / 1024;
}

function paintDiskF32(
  buf: Float32Array,
  w: number,
  h: number,
  cx: number,
  cy: number,
  r: number,
  val: number,
): void {
  const r2 = r * r;
  for (let y = 0; y < h; y += 1) {
    const dy = y - cy;
    for (let x = 0; x < w; x += 1) {
      const dx = x - cx;
      if (dx * dx + dy * dy <= r2) {
        buf[y * w + x] = val;
      }
    }
  }
}

function renderSessileDrop(
  width: number,
  height: number,
  thetaDeg: number,
  radiusPx: number,
  baselineY: number,
  includeSubstrate: boolean,
  quantize: boolean,
): Float32Array {
  const cx = width * 0.5;
  const thetaRad = (thetaDeg * Math.PI) / 180;
  const cy = baselineY + radiusPx * Math.cos(thetaRad);
  const img = new Float32Array(width * height).fill(240);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      let darkHits = 0;
      for (let sy = 0; sy < 4; sy += 1) {
        const py = y + (sy - 1.5) * 0.25;
        for (let sx = 0; sx < 4; sx += 1) {
          const px = x + (sx - 1.5) * 0.25;
          const inSub = includeSubstrate && py >= baselineY;
          const inDrop = py <= baselineY && Math.hypot(px - cx, py - cy) <= radiusPx;
          if (inSub || inDrop) {
            darkHits += 1;
          }
        }
      }
      const frac = darkHits / 16;
      const v = 240 * (1 - frac) + 20 * frac;
      img[y * width + x] = quantize ? quant1024(v) : v;
    }
  }
  return img;
}

describe('Wave V2-4 Track 4B — EM Suite & Physiology/Behavior/Bioeng WASM Parity', () => {
  it('runs EM Suite: Mitochondria + ER contacts, Myelin g-ratio, Vesicles/Nanoparticles & 2D FFT d-spacing', async () => {
    // 1. EM Mitochondria + ER contact
    const mw = 128;
    const mh = 96;
    const mito = new Uint32Array(mw * mh);
    const er = new Uint8Array(mw * mh);
    for (let y = 0; y < mh; y += 1) {
      for (let x = 0; x < mw; x += 1) {
        const dx = x - 64;
        const dy = y - 36;
        if ((dx / 20) * (dx / 20) + (dy / 8) * (dy / 8) <= 1) {
          mito[y * mw + x] = 1;
        }
        if (y >= 49 && y <= 52 && x >= 44 && x <= 84) {
          er[y * mw + x] = 1;
        }
      }
    }
    const mitoRep = await runEmMitochondriaWasm(mito, mw, mh, {
      erMask: er,
      params: { nm_per_px: 5.0, er_contact_threshold_nm: 30.0 },
    });
    expect(mitoRep.mitochondria_count).toBe(1);
    expect(Math.abs(mitoRep.mitochondria[0]!.aspect_ratio - 2.5) / 2.5).toBeLessThan(0.05);
    expect(Math.abs(mitoRep.mitochondria[0]!.er_distance_px! - 5.0)).toBeLessThan(1.5);
    expect(mitoRep.mitochondria[0]!.in_er_contact).toBe(true);

    // 2. Myelin g-ratio
    const ax = new Uint32Array(96 * 96);
    const my = new Uint32Array(96 * 96);
    for (let y = 0; y < 96; y += 1) {
      for (let x = 0; x < 96; x += 1) {
        const r = Math.hypot(x - 48, y - 48);
        if (r <= 14) {
          ax[y * 96 + x] = 1;
        } else if (r <= 20) {
          my[y * 96 + x] = 1;
        }
      }
    }
    const myRep = await runMyelinGRatioWasm(ax, my, 96, 96, { nm_per_px: 10.0 });
    expect(myRep.fiber_count).toBe(1);
    expect(Math.abs(myRep.fibers[0]!.g_ratio - 0.7)).toBeLessThan(0.02);

    // 3. Vesicles / Nanoparticles watershed split
    const vw = 120;
    const vh = 80;
    const vImg = new Float32Array(vw * vh).fill(220);
    paintDiskF32(vImg, vw, vh, 30, 40, 8, 35);
    paintDiskF32(vImg, vw, vh, 45, 40, 8, 35); // touching dimer
    paintDiskF32(vImg, vw, vh, 90, 40, 8, 35);
    const vRes = await runVesiclesNanoparticlesWasm(vImg, vw, vh, {
      nm_per_px: 2.0,
      gaussian_smooth_sigma: 0.5,
      h_maxima_px: 1.0,
      min_area_px: 25,
    });
    expect(vRes.labels).toBeInstanceOf(Uint32Array);
    expect(vRes.labels.length).toBe(vw * vh);
    expect(vRes.report.particle_count).toBe(3);
    expect(Math.abs(vRes.report.d50_nm - 32.0) / 32.0).toBeLessThan(0.05);

    // 4. 2D FFT d-spacing
    const fw = 128;
    const fh = 128;
    const fImg = new Float32Array(fw * fh);
    const nmPerPx = 0.05;
    const trueD = 0.235;
    for (let y = 0; y < fh; y += 1) {
      for (let x = 0; x < fw; x += 1) {
        const proj = x * nmPerPx * Math.cos(0.4) + y * nmPerPx * Math.sin(0.4);
        fImg[y * fw + x] = 100 + 40 * Math.cos((2 * Math.PI * proj) / trueD);
      }
    }
    const fRes = await runFftDSpacingWasm(fImg, fw, fh, { nm_per_px: nmPerPx });
    expect(fRes.powerSpectrumLog).toBeInstanceOf(Float32Array);
    expect(fRes.powerSpectrumLog.length).toBe(fw * fh);
    expect(Math.abs(fRes.report.primary_d_spacing_nm! - trueD) / trueD).toBeLessThan(0.02);
  });

  it('runs Physiology Suite: Beat Kinetics, Arena Behavior, CASA, Dendritic Spines, Miniscope CNMF, Plant, Droplets & Contact Angle', async () => {
    // 5. Beat Kinetics (60 BPM = 1.0 Hz over 150 frames @ 30 fps)
    const bw = 24;
    const bh = 24;
    const bf = 150;
    const bStack = new Float32Array(bf * bw * bh).fill(20);
    const beatTimes = [0.5, 1.5, 2.5, 3.5, 4.5];
    for (let t = 0; t < bf; t += 1) {
      const ts = t / 30;
      let disp = 0;
      for (const tb of beatTimes) {
        const dt = ts - tb;
        if (dt > -0.15 && dt < 0.6) {
          const s = dt < 0 ? Math.exp(-0.5 * (dt / 0.045) ** 2) : Math.exp(-dt / 0.14);
          if (s > disp) disp = s;
        }
      }
      const off = t * bw * bh;
      for (let y = 0; y < bh; y += 1) {
        for (let x = 0; x < bw; x += 1) {
          const dx = x - (12 + 2.2 * disp);
          const dy = y - 12;
          bStack[off + y * bw + x] = 20 + 180 * Math.exp(-(dx * dx + dy * dy) / 30);
        }
      }
    }
    const bRep = await runBeatKineticsWasm(bStack, bf, bw, bh, { fps: 30 });
    expect(bRep.beat_count).toBe(5);
    expect(Math.abs(bRep.bpm - 60) / 60).toBeLessThan(0.02);

    // 6. Arena Behavior (40 frames, moving then freezing)
    const aw = 64;
    const ah = 64;
    const af = 41;
    const aStack = new Float32Array(af * aw * ah).fill(220);
    for (let t = 0; t < af; t += 1) {
      const mx = t <= 20 ? 12 + t * 2 : 52;
      const off = t * aw * ah;
      for (let y = 0; y < ah; y += 1) {
        for (let x = 0; x < aw; x += 1) {
          const d2 = (x - mx) ** 2 + (y - 32) ** 2;
          aStack[off + y * aw + x] = 220 - 160 * Math.exp(-d2 / 8);
        }
      }
    }
    const aRes = await runArenaBehaviorWasm(aStack, af, aw, ah, {
      zones: [
        {
          name: 'right_half',
          polygon_px: [
            [32, 0],
            [64, 0],
            [64, 64],
            [32, 64],
          ],
        },
      ],
      params: { fps: 10, px_per_cm: 4, freezing_speed_threshold_cm_s: 0.3, freezing_min_duration_s: 0.5 },
    });
    expect(aRes.occupancyHeatmap).toBeInstanceOf(Float32Array);
    expect(aRes.occupancyHeatmap.length).toBe(aw * ah);
    expect(Math.abs(aRes.report.total_distance_cm - 10) / 10).toBeLessThan(0.03);
    expect(Math.abs(aRes.report.freezing_pct - 50)).toBeLessThan(3.0);

    // 7. CASA Motility (trajectories & stack)
    const casaStack = new Float32Array(20 * 64 * 32).fill(10);
    for (let t = 0; t < 20; t += 1) {
      const sx = 10 + t * 2.0;
      const off = t * 64 * 32;
      for (let y = 0; y < 32; y += 1) {
        for (let x = 0; x < 64; x += 1) {
          casaStack[off + y * 64 + x] = 10 + 200 * Math.exp(-((x - sx) ** 2 + (y - 16) ** 2) / 3);
        }
      }
    }
    const casaStackRep = await runCasaMotilityStackWasm(casaStack, 20, 64, 32, {
      casa: { fps: 20, pixel_size_um: 1.0 },
      max_link_dist_px: 8,
    });
    expect(casaStackRep.track_count).toBe(1);
    expect(Math.abs(casaStackRep.mean_vsl_um_s - 40) / 40).toBeLessThan(0.02);

    // 8. Dendritic Spines (4/4 classes)
    const sw = 200;
    const sh = 110;
    const sMask = new Uint8Array(sw * sh);
    for (let y = 60; y <= 72; y += 1) {
      for (let x = 20; x <= 180; x += 1) sMask[y * sw + x] = 1;
    }
    for (let y = 49; y <= 59; y += 1) {
      for (let x = 44; x <= 46; x += 1) sMask[y * sw + x] = 1;
    }
    for (let y = 0; y < sh; y += 1) {
      for (let x = 0; x < sw; x += 1) {
        if (Math.hypot(x - 45, y - 45) <= 5.5) sMask[y * sw + x] = 1;
      }
    }
    for (let y = 54; y <= 59; y += 1) {
      for (let x = 81; x <= 88; x += 1) sMask[y * sw + x] = 1;
    }
    for (let y = 49; y <= 59; y += 1) {
      for (let x = 125; x <= 126; x += 1) sMask[y * sw + x] = 1;
    }
    for (let y = 46; y <= 49; y += 1) {
      for (let x = 124; x <= 127; x += 1) sMask[y * sw + x] = 1;
    }
    for (let y = 34; y <= 59; y += 1) {
      for (let x = 159; x <= 161; x += 1) sMask[y * sw + x] = 1;
    }
    const sRep = await runDendriticSpinesWasm(sMask, sw, sh, { params: { pixel_size_um: 0.1 } });
    expect(sRep.mushroom_count).toBe(1);
    expect(sRep.stubby_count).toBe(1);
    expect(sRep.thin_count).toBe(1);
    expect(sRep.filopodia_count).toBe(1);

    // 9. Plant Root + Leaf
    const rootImg = new Float32Array(220 * 40).fill(240);
    for (let y = 18; y <= 22; y += 1) {
      for (let x = 10; x <= 210; x += 1) rootImg[y * 220 + x] = 25;
    }
    const leafRgb = new Uint8Array(60 * 60 * 3).fill(250);
    for (let y = 10; y < 50; y += 1) {
      for (let x = 10; x < 50; x += 1) {
        const off = (y * 60 + x) * 3;
        if (y < 38) {
          leafRgb[off] = 40;
          leafRgb[off + 1] = 155;
          leafRgb[off + 2] = 45;
        } else {
          leafRgb[off] = 220;
          leafRgb[off + 1] = 195;
          leafRgb[off + 2] = 30;
        }
      }
    }
    const pRes = await runPlantMorphologyWasm({
      rootImage: rootImg,
      rootWidth: 220,
      rootHeight: 40,
      leafRgb,
      leafWidth: 60,
      leafHeight: 60,
      params: { pixel_size_mm: 0.1 },
    });
    expect(pRes.leafClassMask).toBeInstanceOf(Uint8Array);
    expect(Math.abs(pRes.report.root!.total_length_mm - 20.0) / 20.0).toBeLessThan(0.03);
    expect(Math.abs(pRes.report.leaf!.healthy_pct - 70.0)).toBeLessThan(0.5);

    // 10. Microfluidic Droplets + Encapsulation
    const dw = 120;
    const dh = 80;
    const dImg = new Float32Array(dw * dh).fill(10);
    const cImg = new Float32Array(dw * dh).fill(5);
    paintDiskF32(dImg, dw, dh, 25, 40, 14, 220); // 0 cells
    paintDiskF32(dImg, dw, dh, 60, 40, 14, 220); // 1 cell
    paintDiskF32(cImg, dw, dh, 60, 40, 3, 250);
    paintDiskF32(dImg, dw, dh, 95, 40, 14, 220); // 2 cells
    paintDiskF32(cImg, dw, dh, 90, 40, 2.5, 250);
    paintDiskF32(cImg, dw, dh, 100, 40, 2.5, 250);
    const dRes = await runMicrofluidicDropletsWasm(dImg, dw, dh, {
      cellChannel: cImg,
      params: { pixel_size_um: 1.0, min_droplet_area_px: 50 },
    });
    expect(dRes.labels).toBeInstanceOf(Uint32Array);
    expect(dRes.report.droplet_count).toBe(3);
    expect(dRes.report.encapsulation?.histogram).toEqual([1, 1, 1]);

    // 11. Contact Angle (acute 55 deg + obtuse 135 deg)
    const acute = renderSessileDrop(160, 120, 55, 42, 98, true, false);
    const caAcute = await runContactAngleWasm(acute, 160, 120);
    expect(Math.abs(caAcute.mean_contact_angle_deg - 55)).toBeLessThan(2.0);
    const obtuse = renderSessileDrop(160, 120, 135, 36, 98, true, false);
    const caObtuse = await runContactAngleWasm(obtuse, 160, 120);
    expect(Math.abs(caObtuse.mean_contact_angle_deg - 135)).toBeLessThan(2.0);
  });

  it('achieves exact 0-bit native <-> WASM SHA-256 parity across EM, CASA, Miniscope CNMF & Contact Angle', async () => {
    // Fixture 1: EM Mitochondria + ER (64x64)
    const mMask = new Uint32Array(64 * 64);
    const erMask = new Uint8Array(64 * 64);
    for (let y = 0; y < 64; y += 1) {
      for (let x = 0; x < 64; x += 1) {
        const dx = x - 32;
        const dy = y - 24;
        if ((dx / 14) * (dx / 14) + (dy / 6) * (dy / 6) <= 1.0) {
          mMask[y * 64 + x] = 1;
        }
        if (y >= 34 && y <= 37 && x >= 20 && x <= 44) {
          erMask[y * 64 + x] = 1;
        }
      }
    }
    const mitoRep = await runEmMitochondriaWasm(mMask, 64, 64, {
      erMask,
      params: { nm_per_px: 5.0, er_contact_threshold_nm: 30.0, min_area_px: 10 },
    });

    // Fixture 2: Myelin g-Ratio (64x64)
    const ax = new Uint32Array(64 * 64);
    const my = new Uint32Array(64 * 64);
    for (let y = 0; y < 64; y += 1) {
      for (let x = 0; x < 64; x += 1) {
        const r = Math.hypot(x - 32, y - 32);
        if (r <= 12.0) ax[y * 64 + x] = 1;
        else if (r <= 18.0) my[y * 64 + x] = 1;
      }
    }
    const myelinRep = await runMyelinGRatioWasm(ax, my, 64, 64, { nm_per_px: 10.0 });

    // Fixture 3: Vesicles / Nanoparticles (64x64)
    const ves = new Float32Array(64 * 64).fill(220);
    paintDiskF32(ves, 64, 64, 20, 32, 7, 40);
    paintDiskF32(ves, 64, 64, 44, 32, 7, 40);
    const vesRes = await runVesiclesNanoparticlesWasm(ves, 64, 64, {
      nm_per_px: 2.0,
      gaussian_smooth_sigma: 0.5,
      min_area_px: 20,
    });

    // Fixture 4: FFT d-spacing (64x64 quantized cosine lattice)
    const lat = new Float32Array(64 * 64);
    for (let y = 0; y < 64; y += 1) {
      for (let x = 0; x < 64; x += 1) {
        lat[y * 64 + x] = quant1024(100 + 40 * Math.cos((2 * Math.PI * x) / 6));
      }
    }
    const fftRes = await runFftDSpacingWasm(lat, 64, 64, { nm_per_px: 0.05 });

    // Fixture 5: CASA Motility (quantized sinusoidal track)
    const casaPts = Array.from({ length: 31 }, (_, t) => ({
      frame: t,
      x_px: quant1024(t * 1.5),
      y_px: quant1024(20 + 3 * Math.sin((2 * Math.PI * t) / 5)),
    }));
    const casaRep = await runCasaMotilityWasm([{ track_id: 1, points: casaPts }], {
      fps: 50.0,
      pixel_size_um: 1.0,
      vap_smooth_window: 5,
    });

    // Fixture 6: Sessile-Drop Contact Angle (120x96 quantized 115 deg obtuse drop)
    const dropImg = renderSessileDrop(120, 96, 115, 28, 76, true, true);
    const caRep = await runContactAngleWasm(dropImg, 120, 96);

    // Fixture 7: Miniscope CNMF-lite (16x16x40 quantized 2-neuron movie)
    const mini = new Float32Array(40 * 16 * 16);
    for (let t = 0; t < 40; t += 1) {
      const c0 = t >= 6 ? 160 * Math.exp(-(t - 6) / 4) : 0;
      const c1 = t >= 22 ? 160 * Math.exp(-(t - 22) / 4) : 0;
      for (let y = 0; y < 16; y += 1) {
        for (let x = 0; x < 16; x += 1) {
          const g0 = Math.exp(-((x - 5) ** 2 + (y - 8) ** 2) / 5);
          const g1 = Math.exp(-((x - 10) ** 2 + (y - 8) ** 2) / 5);
          mini[t * 256 + y * 16 + x] = quant1024(50 + g0 * c0 + g1 * c1);
        }
      }
    }
    const miniRes = await runMiniscopeCnmfWasm(mini, 40, 16, 16, {
      max_components: 4,
      min_corr: 0.4,
      min_pnr: 3.0,
      neuron_radius_px: 2,
      max_iters: 25,
    });
    expect(miniRes.corrImage).toBeInstanceOf(Float32Array);
    expect(miniRes.pnrImage).toBeInstanceOf(Float32Array);
    expect(miniRes.backgroundSpatial).toBeInstanceOf(Float32Array);

    // Exact 0-bit golden SHA-256 assertions (pinned to native cargo test)
    expect(mitoRep.report_sha256).toBe(
      '4d502b16555b1a91e0638a7aa46df349e42469edd1a1271355b59f8fece65e3e',
    );
    expect(myelinRep.report_sha256).toBe(
      '56ce27d610266e52ee37803cd769f22d481b8ec702cb54a6775e60c4255fab06',
    );
    expect(vesRes.report.labels_sha256).toBe(
      '00aea6fde3f1130d06645115890ff29011671a95759daff5ebe9c1baa19fdd6d',
    );
    expect(vesRes.report.report_sha256).toBe(
      'bfbe40bd3edb17ef3c6d2d576116a57ddcc7d81cbc457acabf44b274dda6210e',
    );
    expect(fftRes.report.report_sha256).toBe(
      '753497831808f52762219eb3b7a10da6fed9c85ca90b9be0dbfc302a44923f49',
    );
    expect(casaRep.report_sha256).toBe(
      '219f390f3436774f65281f96c555958c2dbeb720cae07fcabe3503731526c819',
    );
    expect(caRep.report_sha256).toBe(
      '24a038cd5a24994d5ae6709b856a74397f0885cd841d0440402790cf72e0d058',
    );
    expect(miniRes.report.report_sha256).toBe(
      '807045a9d0ec5a534b2949f0b19a63e937c6e8e55386ec2ebef0897237b5b3a4',
    );
  });
});
