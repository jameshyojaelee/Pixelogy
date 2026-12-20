import { describe, expect, it } from 'vitest';
import {
  generateGibsonLanniPsf3dWasm,
  runDeconv2dWasm,
  runDeconv3dWasm,
  runDeconvCustomPsfWasm,
  runFrangiVesselness2dWasm,
  runFrangiVesselness3dWasm,
  runMeasureObjects3dWasm,
  runSegmentObjects3dWasm,
} from '../src/index.js';

function measure1dFwhm(profile: number[]): number {
  let peakIdx = 0;
  let peakVal = -Infinity;
  for (let i = 0; i < profile.length; i += 1) {
    if (profile[i]! > peakVal) {
      peakVal = profile[i]!;
      peakIdx = i;
    }
  }
  const half = 0.5 * peakVal;
  let left = 0;
  for (let i = peakIdx - 1; i >= 0; i -= 1) {
    if (profile[i]! <= half) {
      const denom = profile[i + 1]! - profile[i]!;
      left = i + (denom > 1e-15 ? (half - profile[i]!) / denom : 0);
      break;
    }
  }
  let right = profile.length - 1;
  for (let i = peakIdx + 1; i < profile.length; i += 1) {
    if (profile[i]! <= half) {
      const denom = profile[i - 1]! - profile[i]!;
      right = i - 1 + (denom > 1e-15 ? (profile[i - 1]! - half) / denom : 0);
      break;
    }
  }
  return Math.max(0, right - left);
}

describe('Wave V2-2 Track 2A — 3D Deconvolution, 3D Objects & Frangi Vesselness WASM Parity', () => {
  it('runs 2D & 3D Richardson-Lucy deconvolution with Gaussian & Gibson-Lanni PSFs and deterministic replay', async () => {
    // 2D Gaussian-blurred bead (sigma_total = sqrt(1.1^2 + 2.5^2) = 2.7313)
    const w = 48;
    const h = 48;
    const sigmaTotal = Math.hypot(1.1, 2.5);
    const blurred2d = new Float64Array(w * h);
    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        const r2 = (x - 24) ** 2 + (y - 24) ** 2;
        blurred2d[y * w + x] = 500 * Math.exp(-r2 / (2 * sigmaTotal * sigmaTotal));
      }
    }

    const resA = await runDeconv2dWasm(
      blurred2d,
      w,
      h,
      { kind: 'gaussian2d', size_x: 15, size_y: 15, sigma_x: 2.5, sigma_y: 2.5 },
      { iterations: 25, tv_lambda: 0.0, boundary: 'reflective' },
    );
    const resB = await runDeconv2dWasm(
      blurred2d,
      w,
      h,
      { kind: 'gaussian2d', size_x: 15, size_y: 15, sigma_x: 2.5, sigma_y: 2.5 },
      { iterations: 25, tv_lambda: 0.0, boundary: 'reflective' },
    );

    expect(resA.restoredF32).toBeInstanceOf(Float32Array);
    expect(resA.restoredF64).toBeInstanceOf(Float64Array);
    expect(resA.restoredF64.length).toBe(w * h);
    expect(resA.report.restored_sha256).toBe(resB.report.restored_sha256);
    expect(resA.report.flux_relative_error).toBeLessThan(0.01);
    expect(resA.report.sharpening_ratio).toBeGreaterThan(2.0);

    const blurRow = Array.from({ length: w }, (_, x) => blurred2d[24 * w + x]!);
    const restRow = Array.from({ length: w }, (_, x) => resA.restoredF64[24 * w + x]!);
    expect(measure1dFwhm(restRow)).toBeLessThan(measure1dFwhm(blurRow) * 0.65);

    // 3D Gibson-Lanni PSF generation + 3D RL deconvolution (both spec & custom PSF)
    const glPsf = await generateGibsonLanniPsf3dWasm({
      size_x: 9,
      size_y: 9,
      size_z: 9,
      na: 1.2,
      wavelength_nm: 520,
      ni: 1.518,
      ns: 1.47,
      dx_um: 0.1,
      dy_um: 0.1,
      dz_um: 0.25,
    });
    expect(glPsf).toBeInstanceOf(Float32Array);
    expect(glPsf.length).toBe(9 * 9 * 9);
    let psfSum = 0;
    for (let i = 0; i < glPsf.length; i += 1) {
      expect(glPsf[i]).toBeGreaterThanOrEqual(0);
      psfSum += glPsf[i]!;
    }
    expect(psfSum).toBeCloseTo(1.0, 5);

    const [w3, h3, d3] = [16, 16, 12];
    const vol = new Float64Array(w3 * h3 * d3);
    for (let z = 0; z < d3; z += 1) {
      for (let y = 0; y < h3; y += 1) {
        for (let x = 0; x < w3; x += 1) {
          const r2 = (x - 8) ** 2 + (y - 8) ** 2 + (z - 6) ** 2;
          vol[(z * h3 + y) * w3 + x] = 800 * Math.exp(-r2 / (2 * 2.0 * 2.0));
        }
      }
    }

    const r3d = await runDeconv3dWasm(
      vol,
      w3,
      h3,
      d3,
      { kind: 'gaussian3d', size_x: 7, size_y: 7, size_z: 7, sigma_x: 1.4, sigma_y: 1.4, sigma_z: 1.4 },
      { iterations: 15, tv_lambda: 0.002 },
    );
    expect(r3d.report.sharpening_ratio).toBeGreaterThan(1.5);
    expect(r3d.report.flux_relative_error).toBeLessThan(0.02);

    const rCustom = await runDeconvCustomPsfWasm(vol, w3, h3, d3, glPsf, 9, 9, 9, {
      iterations: 8,
    });
    expect(rCustom.report.iterations_run).toBe(8);
    expect(rCustom.report.flux_relative_error).toBeLessThan(0.01);
  });

  it('segments analytical anisotropic 3D sphere (< 2% error) and splits touching spheres via 3D watershed', async () => {
    // Anisotropic sphere: voxel = [0.5, 0.5, 1.0] um, R = 8.0 um
    const w = 44;
    const h = 44;
    const d = 24;
    const spacing: [number, number, number] = [0.5, 0.5, 1.0];
    const R = 8.0;
    const vol = new Float64Array(w * h * d).fill(10);
    for (let z = 0; z < d; z += 1) {
      const dz = z * spacing[2] - 12.0;
      for (let y = 0; y < h; y += 1) {
        const dy = y * spacing[1] - 11.0;
        for (let x = 0; x < w; x += 1) {
          const dx = x * spacing[0] - 11.0;
          if (dx * dx + dy * dy + dz * dz <= R * R) {
            vol[(z * h + y) * w + x] = 900;
          }
        }
      }
    }

    const seg = await runSegmentObjects3dWasm(vol, w, h, d, {
      voxel_size_um: spacing,
      h_maxima_h_um: 2.0,
    });
    expect(seg.labels).toBeInstanceOf(Uint32Array);
    expect(seg.report.object_count).toBe(1);
    const obj = seg.report.objects[0]!;
    const trueVol = (4 / 3) * Math.PI * R ** 3;
    const trueArea = 4 * Math.PI * R ** 2;
    expect(Math.abs(obj.volume_um3 - trueVol) / trueVol).toBeLessThan(0.02);
    expect(Math.abs(obj.surface_area_um2 - trueArea) / trueArea).toBeLessThan(0.02);
    expect(Math.abs(obj.sphericity - 1.0)).toBeLessThan(0.02);
    expect(obj.elongation).toBeLessThan(1.05);
    expect(obj.flatness).toBeLessThan(1.05);

    // Direct measure API matches segment_and_measure_3d exactly
    const measured = await runMeasureObjects3dWasm(seg.labels, w, h, d, spacing, vol);
    expect(measured).toHaveLength(1);
    expect(measured[0]!.volume_um3).toBeCloseTo(obj.volume_um3, 9);
    expect(measured[0]!.surface_area_um2).toBeCloseTo(obj.surface_area_um2, 9);

    // Touching 3D spheres split by H-maxima watershed
    const tw = 36;
    const th = 22;
    const td = 22;
    const touchVol = new Float64Array(tw * th * td).fill(5);
    for (let z = 0; z < td; z += 1) {
      for (let y = 0; y < th; y += 1) {
        for (let x = 0; x < tw; x += 1) {
          const d1 = (x - 12) ** 2 + (y - 11) ** 2 + (z - 11) ** 2;
          const d2 = (x - 22.5) ** 2 + (y - 11) ** 2 + (z - 11) ** 2;
          if (d1 <= 36 || d2 <= 36) {
            touchVol[(z * th + y) * tw + x] = 750;
          }
        }
      }
    }
    const ws = await runSegmentObjects3dWasm(touchVol, tw, th, td, {
      use_watershed: true,
      h_maxima_h_um: 1.0,
      min_voxel_count: 30,
    });
    expect(ws.report.object_count).toBe(2);
  });

  it('computes 2D & 3D Frangi vesselness separating bright/dark tubes from blobs and sheets', async () => {
    // 2D vessel + blob
    const w = 48;
    const h = 48;
    const img = new Float64Array(w * h).fill(10);
    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        const dy = y - 16;
        const tube = 400 * Math.exp(-(dy * dy) / 8);
        const blob = 400 * Math.exp(-((x - 24) ** 2 + (y - 36) ** 2) / 8);
        img[y * w + x] += tube + blob;
      }
    }
    const v2 = await runFrangiVesselness2dWasm(img, w, h, {
      sigmas: [1.0, 2.0, 3.0],
      polarity: 'bright_tubes',
    });
    expect(v2.vesselness).toBeInstanceOf(Float32Array);
    expect(v2.bestScale).toBeInstanceOf(Float32Array);
    const tube2 = v2.vesselness[16 * w + 24]!;
    const blob2 = v2.vesselness[36 * w + 24]!;
    const bg2 = v2.vesselness[3 * w + 3]!;
    expect(tube2).toBeGreaterThan(0.7);
    expect(tube2).toBeGreaterThan(blob2 * 3.5);
    expect(bg2).toBeLessThan(0.01);

    // 3D bright cylinder vs flat sheet
    const s = 24;
    const vol = new Float64Array(s * s * s).fill(5);
    for (let z = 0; z < s; z += 1) {
      for (let y = 0; y < s; y += 1) {
        for (let x = 0; x < s; x += 1) {
          const tube = 500 * Math.exp(-((x - 8) ** 2 + (y - 8) ** 2) / 6);
          const sheet = 500 * Math.exp(-((y - 18) ** 2) / 6);
          vol[(z * s + y) * s + x] += tube + sheet;
        }
      }
    }
    const v3 = await runFrangiVesselness3dWasm(vol, s, s, s, {
      sigmas: [1.5, 2.2],
      polarity: 'bright_tubes',
    });
    const idx = (x: number, y: number, z: number) => (z * s + y) * s + x;
    expect(v3.vesselness[idx(8, 8, 12)]!).toBeGreaterThan(0.65);
    expect(v3.vesselness[idx(12, 18, 12)]!).toBeLessThan(0.02);
    expect(v3.vesselness[idx(2, 2, 2)]!).toBeLessThan(0.01);

    // Zero & NaN safety across all 3 WASM engines
    const dirty = new Float64Array(8 * 8 * 8);
    dirty[0] = Number.NaN;
    dirty[1] = Number.POSITIVE_INFINITY;
    const zDeconv = await runDeconv3dWasm(dirty, 8, 8, 8, {
      kind: 'gaussian3d',
      size_x: 3,
      size_y: 3,
      size_z: 3,
      sigma_x: 1,
      sigma_y: 1,
      sigma_z: 1,
    });
    expect(zDeconv.report.flux_relative_error).toBe(0);
    const zSeg = await runSegmentObjects3dWasm(dirty, 8, 8, 8);
    expect(zSeg.report.object_count).toBe(0);
    const zFrangi = await runFrangiVesselness3dWasm(dirty, 8, 8, 8, { sigmas: [1.0] });
    expect(zFrangi.report.max_response).toBe(0);
  });

  it('achieves 0-bit native <-> WASM SHA-256 parity across 3D RL Gibson-Lanni, 3D Objects, and 3D Frangi', async () => {
    const w = 16;
    const h = 16;
    const d = 12;
    const vol = new Float64Array(w * h * d);
    for (let z = 0; z < d; z += 1) {
      for (let y = 0; y < h; y += 1) {
        for (let x = 0; x < w; x += 1) {
          const dx1 = x - 5;
          const dy1 = y - 8;
          const dz1 = z - 6;
          const dx2 = x - 11;
          const dy2 = y - 8;
          const dz2 = z - 6;
          const idx = (z * h + y) * w + x;
          if (dx1 * dx1 + dy1 * dy1 + dz1 * dz1 <= 12 || dx2 * dx2 + dy2 * dy2 + dz2 * dz2 <= 12) {
            vol[idx] = 500;
          } else if ((x - 8) ** 2 + (y - 3) ** 2 <= 2) {
            vol[idx] = 400;
          } else {
            vol[idx] = 10;
          }
        }
      }
    }

    const deconv = await runDeconv3dWasm(
      vol,
      w,
      h,
      d,
      {
        kind: 'gibson_lanni3d',
        size_x: 7,
        size_y: 7,
        size_z: 7,
        na: 1.2,
        wavelength_nm: 520.0,
        ni: 1.518,
        ni0: 1.518,
        ns: 1.33,
        particle_depth_um: 5.0,
        dx_um: 0.1,
        dy_um: 0.1,
        dz_um: 0.25,
        num_pupil_samples: 32,
      },
      { iterations: 6, tv_lambda: 0.005 },
    );
    expect(deconv.report.restored_sha256).toBe(
      '4f09dadb6e4481348e039239341e18515ed7f2c00276fbe5d5812fdc78dd4866',
    );

    const seg = await runSegmentObjects3dWasm(vol, w, h, d, {
      voxel_size_um: [0.5, 0.5, 1.0],
      h_maxima_h_um: 0.6,
      min_voxel_count: 10,
    });
    expect(seg.report.labels_sha256).toBe(
      '971dd7f2f9652a2cd9246d3c93578b370648348e5a9c2946a0a23c974765f8cd',
    );

    const fr = await runFrangiVesselness3dWasm(vol, w, h, d, {
      sigmas: [1.0, 2.0],
      voxel_size_um: [1.0, 1.0, 1.0],
    });
    expect(fr.report.vesselness_sha256).toBe(
      'e30eada47ce3cdf649dcb3c8505a3ae9c4414f5060435d026495d08870381c83',
    );
  });
});
