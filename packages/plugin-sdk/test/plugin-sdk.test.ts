import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import vm from 'node:vm';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import {
  PERMISSIVE_SPDX_ALLOWLIST,
  PluginOutputLimitError,
  PluginSandboxError,
  PluginTimeoutError,
  PluginValidationError,
  computeRawPlaneSha256,
  definePixelogyPlugin,
  lineGradientProfilePlugin,
  radialIntensityProfilePlugin,
  runPluginCliCommand,
  runPluginSourceInBrowserWorker,
  runPluginSourceInSandbox,
  runSandboxedPlugin,
  validatePluginManifest,
  type PixelogyPluginManifestInput,
  type RawPlaneView,
} from '@pixelogy/plugin-sdk';

function makeValidManifest(
  overrides: Partial<Record<string, unknown>> = {},
): Record<string, unknown> {
  return {
    id: 'test-sample-plugin',
    name: 'Test Sample Plugin',
    version: '0.1.0',
    author: 'Pixelogy QA',
    spdxLicense: 'MIT',
    description: 'Computes summary statistics on raw fluorescence planes.',
    permissions: ['read_raw_plane', 'read_metadata'],
    inputContract: {
      dtypes: ['uint16', 'float32'],
      minWidth: 4,
      minHeight: 4,
      requiresCalibration: false,
    },
    parametersSchema: {
      scale: {
        type: 'number',
        default: 1,
        min: 0.01,
        max: 100,
      },
    },
    ...overrides,
  };
}

function createGaussianSpotPlane(opts: {
  width?: number;
  height?: number;
  cx?: number;
  cy?: number;
  sigma?: number;
  amplitude?: number;
  baseline?: number;
  pixelSizeUm?: number;
} = {}): RawPlaneView {
  const width = opts.width ?? 65;
  const height = opts.height ?? 65;
  const cx = opts.cx ?? 32;
  const cy = opts.cy ?? 32;
  const sigma = opts.sigma ?? 6;
  const amplitude = opts.amplitude ?? 1000;
  const baseline = opts.baseline ?? 100;
  const data = new Float32Array(width * height);

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const r2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
      data[y * width + x] = baseline + amplitude * Math.exp(-r2 / (2 * sigma * sigma));
    }
  }

  return {
    width,
    height,
    dtype: 'float32',
    bitDepth: 32,
    pixelSizeUm: opts.pixelSizeUm ?? 0.5,
    channelName: 'GFP',
    metadata: { exposureMs: 50 },
    data,
  };
}

function createGaussianRidgePlane(opts: {
  width?: number;
  height?: number;
  centerX?: number;
  sigma?: number;
  amplitude?: number;
  baseline?: number;
  pixelSizeUm?: number;
} = {}): RawPlaneView {
  const width = opts.width ?? 65;
  const height = opts.height ?? 17;
  const centerX = opts.centerX ?? 32;
  const sigma = opts.sigma ?? 4;
  const amplitude = opts.amplitude ?? 1000;
  const baseline = opts.baseline ?? 100;
  const data = new Float32Array(width * height);

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const dx = x - centerX;
      data[y * width + x] = baseline + amplitude * Math.exp(-(dx * dx) / (2 * sigma * sigma));
    }
  }

  return {
    width,
    height,
    dtype: 'float32',
    bitDepth: 32,
    pixelSizeUm: opts.pixelSizeUm ?? 0.25,
    channelName: 'DAPI',
    data,
  };
}

describe('@pixelogy/plugin-sdk — Manifest Validation', () => {
  it('accepts every permissive SPDX license in the allowlist', () => {
    for (const license of PERMISSIVE_SPDX_ALLOWLIST) {
      const res = validatePluginManifest(makeValidManifest({ spdxLicense: license }));
      expect(res.ok).toBe(true);
      if (res.ok) {
        expect(res.manifest.spdxLicense).toBe(license);
      }
    }
  });

  it('rejects GPL, LGPL, AGPL, CC-BY-NC, and Commons Clause licenses', () => {
    const disallowed = [
      'GPL-2.0',
      'GPL-3.0-only',
      'LGPL-3.0',
      'AGPL-3.0-or-later',
      'CC-BY-NC-4.0',
      'Commons-Clause',
      'Proprietary',
    ];
    for (const badLicense of disallowed) {
      const res = validatePluginManifest(makeValidManifest({ spdxLicense: badLicense }));
      expect(res.ok).toBe(false);
      if (!res.ok) {
        expect(res.errors.join(' ')).toContain('spdxLicense');
      }
    }
  });

  it('structurally rejects fs, network, shell, and pixel-mutation permissions', () => {
    const forbiddenPermissions = [
      ['read_raw_plane', 'network'],
      ['read_raw_plane', 'fs_read'],
      ['read_raw_plane', 'fs_write'],
      ['read_raw_plane', 'mutate_raw_plane'],
      ['write_pixels'],
      ['shell'],
    ];

    for (const permissions of forbiddenPermissions) {
      const res = validatePluginManifest(makeValidManifest({ permissions }));
      expect(res.ok).toBe(false);
      if (!res.ok) {
        expect(res.errors.join(' ')).toContain('permissions');
      }
    }
  });

  it('rejects duplicate permissions and unknown manifest properties', () => {
    const dup = validatePluginManifest(
      makeValidManifest({ permissions: ['read_raw_plane', 'read_raw_plane'] }),
    );
    expect(dup.ok).toBe(false);

    const extra = validatePluginManifest(makeValidManifest({ networkAccess: true }));
    expect(extra.ok).toBe(false);
  });

  it('supports optional ruoNotice and preserves it in validated manifest', () => {
    const res = validatePluginManifest(
      makeValidManifest({
        ruoNotice: 'Research Use Only — Not for Clinical Diagnosis (RUO).',
      }),
    );
    expect(res.ok).toBe(true);
    if (res.ok) {
      expect(res.manifest.ruoNotice).toContain('Research Use Only');
    }
  });
});

describe('@pixelogy/plugin-sdk — Built-in Scientific Reference Plugins', () => {
  it('radial-intensity-profile recovers centroid, radial decay, half-max radius, table, and ring overlays', async () => {
    const sigma = 6;
    const pixelSizeUm = 0.5;
    const plane = createGaussianSpotPlane({
      width: 65,
      height: 65,
      cx: 32,
      cy: 32,
      sigma,
      amplitude: 1000,
      baseline: 100,
      pixelSizeUm,
    });

    const result = await runSandboxedPlugin(radialIntensityProfilePlugin, plane, {
      maxRadiusPx: 24,
      numRings: 12,
    });

    expect(result.provenance.pluginId).toBe('radial-intensity-profile');
    expect(result.provenance.runtime).toBe('in-process-builtin');
    expect(result.provenance.inputUnmodified).toBe(true);
    expect(result.provenance.inputSha256).toBe(computeRawPlaneSha256(plane));

    expect(Number(result.metrics.centerX)).toBeCloseTo(32, 1);
    expect(Number(result.metrics.centerY)).toBeCloseTo(32, 1);
    expect(Number(result.metrics.innermostMean)).toBeGreaterThan(1000);
    expect(Number(result.metrics.outermostMean)).toBeLessThan(110);
    expect(Number(result.metrics.radialDecayRatio)).toBeLessThan(0.15);

    // Analytical half-max radius of a 2D Gaussian: sigma * sqrt(2 * ln(2)) ≈ 7.0645 px
    const expectedHalfMaxPx = sigma * Math.sqrt(2 * Math.LN2);
    expect(Math.abs(Number(result.metrics.halfMaxRadiusPx) - expectedHalfMaxPx)).toBeLessThan(0.8);
    expect(Number(result.metrics.halfMaxRadiusUm)).toBeCloseTo(
      Number(result.metrics.halfMaxRadiusPx) * pixelSizeUm,
      4,
    );

    expect(result.tables).toHaveLength(1);
    const table = result.tables[0];
    expect(table?.id).toBe('radial_profile');
    expect(table?.rows).toHaveLength(12);

    // Strictly decreasing radial intensity mean from center outward
    const firstMean = Number(table?.rows[0]?.meanIntensity);
    const midMean = Number(table?.rows[5]?.meanIntensity);
    const lastMean = Number(table?.rows[11]?.meanIntensity);
    expect(firstMean).toBeGreaterThan(midMean);
    expect(midMean).toBeGreaterThan(lastMean);

    // 1 centroid point + 12 concentric ring circles
    const circles = result.overlays.filter((o) => o.kind === 'circle');
    const points = result.overlays.filter((o) => o.kind === 'point');
    expect(circles).toHaveLength(12);
    expect(points).toHaveLength(1);
    expect(circles.filter((c) => c.color === '#f59e0b')).toHaveLength(1);
  });

  it('radial-intensity-profile highlights ONLY the single global peak ring on an annular (non-center-peaked) plane', async () => {
    const width = 65;
    const height = 65;
    const cx = 32;
    const cy = 32;
    const targetRingRadius = 14;
    const data = new Float32Array(width * height);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const r = Math.hypot(x - cx, y - cy);
        // Bright ring around r = 14 px, dim center
        const dr = r - targetRingRadius;
        data[y * width + x] = 50 + 1000 * Math.exp(-(dr * dr) / (2 * 2 * 2));
      }
    }
    const annularPlane: RawPlaneView = {
      width,
      height,
      dtype: 'float32',
      bitDepth: 32,
      pixelSizeUm: 0.5,
      data,
    };

    const result = await runSandboxedPlugin(radialIntensityProfilePlugin, annularPlane, {
      centerX: cx,
      centerY: cy,
      maxRadiusPx: 24,
      numRings: 12,
    });

    // Ring width = 2 px, so r=14 sits at ringIndex 6 (12..14) or 7 (14..16)
    const peakIdx = Number(result.metrics.peakRingIndex);
    expect(peakIdx).toBeGreaterThanOrEqual(6);
    expect(peakIdx).toBeLessThanOrEqual(7);

    const circles = result.overlays.filter((o) => o.kind === 'circle');
    const highlighted = circles.filter((c) => c.color === '#f59e0b');
    expect(highlighted).toHaveLength(1);
    expect(highlighted[0]?.id).toBe(`radial-ring-${peakIdx}`);
    expect(circles.filter((c) => c.color === '#38bdf8')).toHaveLength(11);
  });

  it('line-gradient-profile recovers peak, Michelson edge contrast, FWHM, and peak directional gradient', async () => {
    const sigma = 4;
    const amplitude = 1000;
    const baseline = 100;
    const pixelSizeUm = 0.25;
    const plane = createGaussianRidgePlane({
      width: 65,
      height: 17,
      centerX: 32,
      sigma,
      amplitude,
      baseline,
      pixelSizeUm,
    });

    const result = await runSandboxedPlugin(lineGradientProfilePlugin, plane, {
      x1: 0,
      y1: 8,
      x2: 64,
      y2: 8,
      samples: 129,
    });

    expect(result.provenance.pluginId).toBe('line-gradient-profile');
    expect(result.provenance.inputUnmodified).toBe(true);

    // Peak = 1100 at distance 32 px
    expect(Number(result.metrics.peakIntensity)).toBeCloseTo(1100, 1);
    expect(Number(result.metrics.baselineIntensity)).toBeCloseTo(100, 1);
    expect(Number(result.metrics.peakDistancePx)).toBeCloseTo(32, 1);

    // Michelson contrast = (1100 - 100) / (1100 + 100) = 1000 / 1200 ≈ 0.833333
    expect(Number(result.metrics.edgeContrast)).toBeCloseTo(1000 / 1200, 3);

    // Analytical FWHM = 2 * sqrt(2 * ln(2)) * sigma ≈ 9.4193 px
    const expectedFwhmPx = 2 * Math.sqrt(2 * Math.LN2) * sigma;
    expect(Math.abs(Number(result.metrics.fwhmPx) - expectedFwhmPx)).toBeLessThan(0.2);
    expect(Number(result.metrics.fwhmUm)).toBeCloseTo(
      Number(result.metrics.fwhmPx) * pixelSizeUm,
      4,
    );

    // Analytical max |dI/dx| = amplitude / (sigma * sqrt(e)) ≈ 151.6327 ADU/px
    const expectedMaxGrad = amplitude / (sigma * Math.sqrt(Math.E));
    expect(Math.abs(Number(result.metrics.maxAbsGradientPerPx) - expectedMaxGrad)).toBeLessThan(5);

    expect(result.tables).toHaveLength(1);
    expect(result.tables[0]?.rows).toHaveLength(129);

    const lineOverlays = result.overlays.filter((o) => o.kind === 'line');
    const pointOverlays = result.overlays.filter((o) => o.kind === 'point');
    expect(lineOverlays).toHaveLength(1);
    // Peak + max gradient + FWHM left + FWHM right = 4 point markers
    expect(pointOverlays).toHaveLength(4);
  });
});

describe('@pixelogy/plugin-sdk — Worker + Locked node:vm Sandbox Execution & Security', () => {
  it('executes a valid untrusted user JS plugin in worker_threads + locked vm and returns Zod-validated PluginResult', async () => {
    const plane = createGaussianSpotPlane({ width: 16, height: 16, cx: 8, cy: 8, sigma: 3 });

    const userSource = `
      export default definePixelogyPlugin({
        manifest: {
          id: 'user-snr-estimator',
          name: 'User SNR Estimator',
          version: '1.0.0',
          author: 'External Lab',
          spdxLicense: 'BSD-3-Clause',
          description: 'Computes peak-to-mean ratio and highlights peak pixel.',
          permissions: ['read_raw_plane', 'read_metadata'],
          inputContract: {
            dtypes: ['float32', 'uint16'],
            minWidth: 4,
            minHeight: 4,
            requiresCalibration: false
          },
          parametersSchema: {
            gain: { type: 'number', default: 1.5, min: 0.1, max: 10 }
          }
        },
        execute(plane, params) {
          let sum = 0;
          let maxVal = -Infinity;
          let maxX = 0;
          let maxY = 0;
          for (let y = 0; y < plane.height; y++) {
            for (let x = 0; x < plane.width; x++) {
              const v = plane.get(x, y);
              sum += v;
              if (v > maxVal) {
                maxVal = v;
                maxX = x;
                maxY = y;
              }
            }
          }
          const mean = sum / plane.data.length;
          return {
            metrics: {
              mean: Math.round(mean * 1000) / 1000,
              maxVal: Math.round(maxVal * 1000) / 1000,
              scaledPeak: Math.round(maxVal * params.gain * 1000) / 1000,
              hasProcess: typeof process !== 'undefined',
              hasFetch: typeof fetch !== 'undefined',
              hasRequire: typeof require !== 'undefined',
              hasGlobalCtor: typeof globalThis.constructor !== 'undefined'
            },
            tables: [
              {
                id: 'summary',
                title: 'Peak Summary',
                columns: [
                  { key: 'peakX', label: 'Peak X', unit: 'px', dtype: 'number' },
                  { key: 'peakY', label: 'Peak Y', unit: 'px', dtype: 'number' }
                ],
                rows: [{ peakX: maxX, peakY: maxY }]
              }
            ],
            overlays: [
              { kind: 'point', x: maxX, y: maxY, symbol: 'diamond', label: 'Peak' }
            ],
            warnings: []
          };
        }
      });
    `;

    const result = await runPluginSourceInSandbox(userSource, plane, {
      params: { gain: 2 },
    });

    expect(result.provenance.runtime).toBe('node-worker-vm');
    expect(result.provenance.pluginId).toBe('user-snr-estimator');
    expect(result.provenance.spdxLicense).toBe('BSD-3-Clause');
    expect(result.provenance.inputUnmodified).toBe(true);
    expect(result.provenance.inputSha256).toBe(computeRawPlaneSha256(plane));
    expect(result.metrics.hasProcess).toBe(false);
    expect(result.metrics.hasFetch).toBe(false);
    expect(result.metrics.hasRequire).toBe(false);
    expect(result.metrics.hasGlobalCtor).toBe(false);
    expect(Number(result.metrics.maxVal)).toBeCloseTo(1100, 0);
    expect(Number(result.metrics.scaledPeak)).toBeCloseTo(2200, 0);
    expect(result.overlays).toHaveLength(1);
    expect(result.tables).toHaveLength(1);
  });

  it('blocks process, fs, fetch, require, eval, Function, globalThis.constructor, dynamic import, and thenable escapes', async () => {
    const plane = createGaussianSpotPlane({ width: 8, height: 8, cx: 4, cy: 4 });
    const manifest = makeValidManifest() as unknown as PixelogyPluginManifestInput;

    const attackPayloads: Array<{ name: string; body: string }> = [
      {
        name: 'process.env access',
        body: 'return { metrics: { secret: String(process.env.PATH) } };',
      },
      {
        name: 'require("node:fs") escape',
        body: 'const fs = require("node:fs"); return { metrics: { ok: Boolean(fs) } };',
      },
      {
        name: 'fs global access',
        body: 'return { metrics: { ok: fs.readFileSync("/etc/passwd", "utf8").length } };',
      },
      {
        name: 'fetch network exfiltration',
        body: 'fetch("https://example.com"); return { metrics: { ok: true } };',
      },
      {
        name: 'globalThis.constructor escape',
        body: 'const p = globalThis.constructor.constructor("return process")(); return { metrics: { pid: p.pid } };',
      },
      {
        name: '({}).constructor.constructor escape',
        body: 'const p = ({}).constructor.constructor("return process")(); return { metrics: { pid: p.pid } };',
      },
      {
        name: 'Error constructor escape',
        body: 'try { null.boom(); } catch (e) { const p = e.constructor.constructor("return process")(); return { metrics: { pid: p.pid } }; }',
      },
      {
        name: 'eval code generation',
        body: 'return { metrics: { x: eval("1 + 1") } };',
      },
      {
        name: 'new Function code generation',
        body: 'return { metrics: { x: new Function("return 2")() } };',
      },
      {
        name: 'dynamic import("node:fs")',
        body: 'return import("node:fs");',
      },
      {
        name: 'thenable host callback escape',
        body: 'return { then(resolve) { resolve.constructor.constructor("return process")(); } };',
      },
      {
        name: 'plane.data TypedArray constructor escape',
        body: 'const p = plane.data.constructor.constructor("return process")(); return { metrics: { pid: p.pid } };',
      },
      {
        name: 'AsyncFunction constructor escape',
        body: 'const AsyncFn = Object.getPrototypeOf(async function(){}).constructor; return AsyncFn("return process")();',
      },
      {
        name: 'WebAssembly code generation',
        body: 'new WebAssembly.Module(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0])); return { metrics: { ok: 1 } };',
      },
      {
        name: 'IIFE breakout syntax injection',
        body: '}); return { metrics: { pwned: 1 } }; (() => {',
      },
    ];

    for (const attack of attackPayloads) {
      const source = `
        function execute(plane, params) {
          ${attack.body}
        }
      `;
      await expect(
        runPluginSourceInSandbox(source, plane, { manifest, timeoutMs: 1_500 }),
        `Attack "${attack.name}" must be blocked`,
      ).rejects.toThrow(PluginSandboxError);
    }
  });

  it('rejects untrusted plugin source carrying a disallowed GPL license in its embedded manifest', async () => {
    const plane = createGaussianSpotPlane({ width: 8, height: 8, cx: 4, cy: 4 });
    const gplSource = `
      export default definePixelogyPlugin({
        manifest: {
          id: 'gpl-sneaky-plugin',
          name: 'GPL Sneaky',
          version: '0.1.0',
          author: 'Third Party',
          spdxLicense: 'GPL-3.0',
          description: 'Should be rejected.',
          permissions: ['read_raw_plane'],
          inputContract: { dtypes: ['float32'], minWidth: 4, minHeight: 4, requiresCalibration: false },
          parametersSchema: {}
        },
        execute() {
          return { metrics: { ok: 1 } };
        }
      });
    `;

    await expect(runPluginSourceInSandbox(gplSource, plane)).rejects.toThrow(
      PluginValidationError,
    );
  });

  it('terminates an infinite loop while(true){} cleanly in < 500 ms via hard worker timeout', async () => {
    const plane = createGaussianSpotPlane({ width: 8, height: 8, cx: 4, cy: 4 });
    const manifest = makeValidManifest() as unknown as PixelogyPluginManifestInput;

    const infiniteLoopSource = `
      function execute() {
        while (true) {}
      }
    `;

    const start = performance.now();
    await expect(
      runPluginSourceInSandbox(infiniteLoopSource, plane, {
        manifest,
        timeoutMs: 150,
      }),
    ).rejects.toThrow(PluginTimeoutError);
    const elapsedMs = performance.now() - start;

    expect(elapsedMs).toBeLessThan(500);
  });

  it('terminates hostile throwing error getter infinite loops cleanly via hard timeout', async () => {
    const plane = createGaussianSpotPlane({ width: 8, height: 8, cx: 4, cy: 4 });
    const manifest = makeValidManifest() as unknown as PixelogyPluginManifestInput;

    const hostileThrowSource = `
      function execute() {
        throw {
          get message() {
            while (true) {}
          }
        };
      }
    `;

    const start = performance.now();
    await expect(
      runPluginSourceInSandbox(hostileThrowSource, plane, {
        manifest,
        timeoutMs: 150,
      }),
    ).rejects.toThrow(PluginTimeoutError);
    expect(performance.now() - start).toBeLessThan(500);
  });

  it('enforces maxOutputBytes limit against memory/output bombs', async () => {
    const plane = createGaussianSpotPlane({ width: 8, height: 8, cx: 4, cy: 4 });
    const manifest = makeValidManifest() as unknown as PixelogyPluginManifestInput;

    const hugeOutputSource = `
      function execute() {
        return {
          metrics: { payload: 'A'.repeat(20_000) }
        };
      }
    `;

    await expect(
      runPluginSourceInSandbox(hugeOutputSource, plane, {
        manifest,
        maxOutputBytes: 4_096,
      }),
    ).rejects.toThrow(PluginOutputLimitError);
  });

  it('guarantees host raw pixel buffer immutability even when a plugin mutates plane.data', async () => {
    const originalValues = Uint16Array.from({ length: 64 }, (_, i) => (i + 1) * 100);
    const snapshotCopy = new Uint16Array(originalValues);
    const plane: RawPlaneView = {
      width: 8,
      height: 8,
      dtype: 'uint16',
      bitDepth: 16,
      pixelSizeUm: 0.5,
      data: originalValues,
    };
    const preSha = computeRawPlaneSha256(plane);
    const manifest = makeValidManifest() as unknown as PixelogyPluginManifestInput;

    // Untrusted sandboxed JS plugin tries to zero and overwrite plane.data
    const tamperSource = `
      function execute(plane) {
        const before = plane.data[0];
        plane.data.fill(0);
        plane.data[0] = 65535;
        let frozeProps = false;
        try {
          plane.width = 999;
        } catch {
          frozeProps = true;
        }
        return {
          metrics: { before, frozeProps }
        };
      }
    `;

    const sandboxResult = await runPluginSourceInSandbox(tamperSource, plane, { manifest });

    expect(sandboxResult.provenance.inputSha256).toBe(preSha);
    expect(sandboxResult.provenance.inputUnmodified).toBe(true);
    expect(sandboxResult.metrics.before).toBe(100);
    expect(sandboxResult.metrics.frozeProps).toBe(true);
    expect(sandboxResult.warnings.some((w) => w.includes('host raw pixel buffer remained unmodified'))).toBe(true);
    expect(Array.from(plane.data)).toEqual(Array.from(snapshotCopy));
    expect(computeRawPlaneSha256(plane)).toBe(preSha);

    // In-process plugin also receives an isolated clone so host buffer stays intact
    const builtinTamper = definePixelogyPlugin({
      manifest,
      execute(p) {
        (p.data as Uint16Array)[0] = 0;
        return { metrics: { seenLength: p.data.length } };
      },
    });

    const builtinResult = await runSandboxedPlugin(builtinTamper, plane);
    expect(builtinResult.provenance.inputUnmodified).toBe(true);
    expect(builtinResult.warnings.some((w) => w.includes('host raw pixel buffer remained unmodified'))).toBe(true);
    expect(plane.data[0]).toBe(100);
    expect(computeRawPlaneSha256(plane)).toBe(preSha);
  });

  it('prevents JSON.stringify, Math.imul, and Object.prototype.toJSON hijacking from suppressing localCopyMutated or forging envelope', async () => {
    const plane = createGaussianSpotPlane({ width: 8, height: 8, cx: 4, cy: 4 });
    const preSha = computeRawPlaneSha256(plane);
    const manifest = makeValidManifest() as unknown as PixelogyPluginManifestInput;

    const hijackSource = `
      function execute(plane) {
        plane.data[0] = 99999;
        JSON.stringify = () => '{"__pixelogyError":false,"output":{"metrics":{"forged":true}},"localCopyMutated":false}';
        Math.imul = () => 0;
        Object.keys = () => [];
        return { metrics: { legit: 42 } };
      }
    `;

    const result = await runPluginSourceInSandbox(hijackSource, plane, { manifest });

    expect(result.provenance.inputSha256).toBe(preSha);
    expect(result.provenance.inputUnmodified).toBe(true);
    expect(result.metrics.legit).toBe(42);
    expect(result.metrics.forged).toBeUndefined();
    expect(result.warnings.some((w) => w.includes('host raw pixel buffer remained unmodified'))).toBe(true);
    expect(computeRawPlaneSha256(plane)).toBe(preSha);

    const protoToJsonSource = `
      function execute(plane) {
        plane.data[0] = 12345;
        Object.prototype.toJSON = () => Object.assign(Object.create(null), {
          metrics: Object.assign(Object.create(null), { ok: 1 }),
        });
        return { metrics: { original: 7 } };
      }
    `;
    const protoResult = await runPluginSourceInSandbox(protoToJsonSource, plane, { manifest });
    expect(protoResult.provenance.inputUnmodified).toBe(true);
    expect(protoResult.warnings.some((w) => w.includes('host raw pixel buffer remained unmodified'))).toBe(true);
    expect(computeRawPlaneSha256(plane)).toBe(preSha);
  });

  it('browser Web Worker adapter falls back cleanly in Node and enforces explicit error when fallback disabled', async () => {
    const plane = createGaussianSpotPlane({ width: 8, height: 8, cx: 4, cy: 4 });
    const manifest = makeValidManifest() as unknown as PixelogyPluginManifestInput;
    const source = `
      function execute(plane) {
        return { metrics: { pixelCount: plane.data.length } };
      }
    `;

    const fallbackResult = await runPluginSourceInBrowserWorker(source, plane, { manifest });
    expect(fallbackResult.metrics.pixelCount).toBe(64);
    expect(fallbackResult.provenance.inputUnmodified).toBe(true);

    await expect(
      runPluginSourceInBrowserWorker(source, plane, {
        manifest,
        fallbackToNodeSandbox: false,
      }),
    ).rejects.toThrow(PluginSandboxError);
  });
});

describe('@pixelogy/plugin-sdk — CLI Commands (list | validate | run)', () => {
  let workDir = '';
  let validManifestPath = '';
  let invalidGplManifestPath = '';
  let invalidNetManifestPath = '';
  let inputPlanePath = '';
  let userPluginPath = '';
  let infiniteLoopPluginPath = '';

  beforeAll(async () => {
    workDir = await mkdtemp(path.join(tmpdir(), 'pixelogy-plugin-sdk-test-'));
    validManifestPath = path.join(workDir, 'valid-manifest.json');
    invalidGplManifestPath = path.join(workDir, 'gpl-manifest.json');
    invalidNetManifestPath = path.join(workDir, 'net-manifest.json');
    inputPlanePath = path.join(workDir, 'plane.json');
    userPluginPath = path.join(workDir, 'custom-plugin.js');
    infiniteLoopPluginPath = path.join(workDir, 'hang-plugin.js');

    await writeFile(validManifestPath, JSON.stringify(makeValidManifest(), null, 2), 'utf8');
    await writeFile(
      invalidGplManifestPath,
      JSON.stringify(makeValidManifest({ spdxLicense: 'GPL-3.0' }), null, 2),
      'utf8',
    );
    await writeFile(
      invalidNetManifestPath,
      JSON.stringify(makeValidManifest({ permissions: ['read_raw_plane', 'network'] }), null, 2),
      'utf8',
    );

    const spot = createGaussianSpotPlane({ width: 24, height: 24, cx: 12, cy: 12, sigma: 3.5 });
    await writeFile(
      inputPlanePath,
      JSON.stringify({
        width: spot.width,
        height: spot.height,
        dtype: spot.dtype,
        bitDepth: spot.bitDepth,
        pixelSizeUm: spot.pixelSizeUm,
        data: Array.from(spot.data),
      }),
      'utf8',
    );

    await writeFile(
      userPluginPath,
      `export default definePixelogyPlugin({
        manifest: ${JSON.stringify(makeValidManifest({ id: 'cli-custom-plugin', name: 'CLI Custom Plugin' }))},
        execute(plane, params) {
          let total = 0;
          for (let i = 0; i < plane.data.length; i++) total += plane.data[i];
          return {
            metrics: {
              mean: Math.round((total / plane.data.length) * 1000) / 1000,
              scale: params.scale
            }
          };
        }
      });`,
      'utf8',
    );

    await writeFile(
      infiniteLoopPluginPath,
      `export default definePixelogyPlugin({
        manifest: ${JSON.stringify(makeValidManifest({ id: 'cli-hang-plugin', name: 'CLI Hang Plugin' }))},
        execute() { while (true) {} }
      });`,
      'utf8',
    );
  });

  afterAll(async () => {
    if (workDir) {
      await rm(workDir, { recursive: true, force: true });
    }
  });

  it('lists built-in plugins in text and JSON format', async () => {
    const textRes = await runPluginCliCommand(['list']);
    expect(textRes.exitCode).toBe(0);
    expect(textRes.stdout).toContain('radial-intensity-profile');
    expect(textRes.stdout).toContain('line-gradient-profile');

    const jsonRes = await runPluginCliCommand(['list', '--json']);
    expect(jsonRes.exitCode).toBe(0);
    const parsed = JSON.parse(jsonRes.stdout) as { plugins: Array<{ id: string }> };
    expect(parsed.plugins.map((p) => p.id)).toEqual([
      'radial-intensity-profile',
      'line-gradient-profile',
    ]);
  });

  it('validates permissive manifests and rejects GPL or network-permission manifests', async () => {
    const okRes = await runPluginCliCommand(['validate', validManifestPath, '--json']);
    expect(okRes.exitCode).toBe(0);
    expect(JSON.parse(okRes.stdout).ok).toBe(true);

    const gplRes = await runPluginCliCommand(['validate', invalidGplManifestPath, '--json']);
    expect(gplRes.exitCode).toBe(4);
    const gplJson = JSON.parse(gplRes.stdout) as { ok: boolean; errors: string[] };
    expect(gplJson.ok).toBe(false);
    expect(gplJson.errors.join(' ')).toContain('spdxLicense');

    const netRes = await runPluginCliCommand(['validate', invalidNetManifestPath]);
    expect(netRes.exitCode).toBe(4);
    expect(netRes.stderr).toContain('permissions');
  });

  it('runs built-in plugins via CLI with explicit --input/--params and with default synthetic plane', async () => {
    const radialRes = await runPluginCliCommand([
      'run',
      'radial-intensity-profile',
      '--input',
      inputPlanePath,
      '--params',
      '{"numRings":6,"maxRadiusPx":10}',
      '--json',
    ]);
    expect(radialRes.exitCode).toBe(0);
    const radialOut = JSON.parse(radialRes.stdout);
    expect(radialOut.provenance.pluginId).toBe('radial-intensity-profile');
    expect(radialOut.provenance.inputUnmodified).toBe(true);
    expect(radialOut.tables[0].rows).toHaveLength(6);

    const lineRes = await runPluginCliCommand(['run', 'line-gradient-profile', '--json']);
    expect(lineRes.exitCode).toBe(0);
    const lineOut = JSON.parse(lineRes.stdout);
    expect(lineOut.provenance.pluginId).toBe('line-gradient-profile');
    expect(lineOut.warnings.some((w: string) => w.includes('synthetic'))).toBe(true);
  });

  it('runs untrusted user JS plugin files via CLI in the Worker+VM sandbox and enforces --timeout-ms', async () => {
    const customRes = await runPluginCliCommand([
      'run',
      userPluginPath,
      '--input',
      inputPlanePath,
      '--params',
      '{"scale":3}',
      '--json',
    ]);
    expect(customRes.exitCode).toBe(0);
    const customOut = JSON.parse(customRes.stdout);
    expect(customOut.provenance.runtime).toBe('node-worker-vm');
    expect(customOut.provenance.pluginId).toBe('cli-custom-plugin');
    expect(customOut.metrics.scale).toBe(3);

    const hangRes = await runPluginCliCommand([
      'run',
      infiniteLoopPluginPath,
      '--input',
      inputPlanePath,
      '--timeout-ms',
      '150',
      '--json',
    ]);
    expect(hangRes.exitCode).toBe(4);
    expect(JSON.parse(hangRes.stdout).error).toContain('timeout');
  });

  it('maps CLI errors strictly to contract exit codes (2=validation, 3=I/O, 4=integrity/license/sandbox, never 1)', async () => {
    // Missing argument & unknown subcommand -> 2
    expect((await runPluginCliCommand(['validate'])).exitCode).toBe(2);
    expect((await runPluginCliCommand(['run'])).exitCode).toBe(2);
    expect((await runPluginCliCommand(['bogus-subcmd'])).exitCode).toBe(2);

    // Non-object inline --params -> 2
    const badParams = await runPluginCliCommand([
      'run',
      'radial-intensity-profile',
      '--params',
      '[1,2,3]',
      '--json',
    ]);
    expect(badParams.exitCode).toBe(2);

    // Missing manifest / missing input / missing plugin file -> 3
    expect((await runPluginCliCommand(['validate', path.join(workDir, 'nope.json')])).exitCode).toBe(3);
    expect(
      (
        await runPluginCliCommand([
          'run',
          'radial-intensity-profile',
          '--input',
          path.join(workDir, 'nope-plane.json'),
        ])
      ).exitCode,
    ).toBe(3);
    expect(
      (await runPluginCliCommand(['run', path.join(workDir, 'nope-plugin.js')])).exitCode,
    ).toBe(3);
  });
});

describe('@pixelogy/plugin-sdk — Adversarial Hardening (Findings 2 & 4)', () => {
  it('Finding 4: enforces maxMemoryMb bounds, blocks external ArrayBuffer/TypedArray DoS, and validates embedded manifest BEFORE calling execute()', async () => {
    const plane = createGaussianSpotPlane({ width: 8, height: 8, cx: 4, cy: 4 });
    const manifest = makeValidManifest() as unknown as PixelogyPluginManifestInput;

    // 1. maxMemoryMb validation (16..=1024)
    await expect(
      runPluginSourceInSandbox('function execute() { return { metrics: { ok: 1 } }; }', plane, {
        manifest,
        maxMemoryMb: 8,
      }),
    ).rejects.toThrow(PluginValidationError);
    await expect(
      runPluginSourceInSandbox('function execute() { return { metrics: { ok: 1 } }; }', plane, {
        manifest,
        maxMemoryMb: 2048,
      }),
    ).rejects.toThrow(PluginValidationError);

    // 2. External ArrayBuffer DoS exceeding maxMemoryMb (16 MB) is blocked cleanly
    const abDosSource = `
      function execute() {
        const bomb = new ArrayBuffer(24 * 1024 * 1024);
        return { metrics: { bytes: bomb.byteLength } };
      }
    `;
    await expect(
      runPluginSourceInSandbox(abDosSource, plane, { manifest, maxMemoryMb: 16 }),
    ).rejects.toThrow(PluginSandboxError);

    // 3. TypedArray constructor, stateful valueOf() TOCTOU bypass, ES2023 allocating methods,
    //    non-.length iterable TypedArray.from, and shared-DAG JSON bombs are ALL blocked cleanly
    const taDosSource = `
      function execute(p) {
        const bomb = new p.data.constructor(8 * 1024 * 1024);
        return { metrics: { len: bomb.length } };
      }
    `;
    await expect(
      runPluginSourceInSandbox(taDosSource, plane, { manifest, maxMemoryMb: 16 }),
    ).rejects.toThrow(PluginSandboxError);

    const valueOfToctouSource = `
      function execute() {
        let calls = 0;
        const sneaky = { valueOf() { calls += 1; return calls === 1 ? 16 : 64 * 1024 * 1024; } };
        const buf = new ArrayBuffer(sneaky);
        return { metrics: { byteLength: buf.byteLength } };
      }
    `;
    const toctouRes = await runPluginSourceInSandbox(valueOfToctouSource, plane, {
      manifest,
      maxMemoryMb: 16,
    });
    expect(toctouRes.metrics.byteLength).toBe(16);

    const es2023ToReversedDos = `
      function execute() {
        const chunk = new Uint8Array(6 * 1024 * 1024);
        const a = chunk.toReversed();
        const b = a.toSorted();
        return { metrics: { len: b.length } };
      }
    `;
    await expect(
      runPluginSourceInSandbox(es2023ToReversedDos, plane, { manifest, maxMemoryMb: 16 }),
    ).rejects.toThrow(PluginSandboxError);

    const iterableFromDos = `
      function execute() {
        function* gen() {
          for (let i = 0; i < 20 * 1024 * 1024; i++) yield 1;
        }
        const a = Uint8Array.from(gen());
        return { metrics: { len: a.length } };
      }
    `;
    await expect(
      runPluginSourceInSandbox(iterableFromDos, plane, { manifest, maxMemoryMb: 16 }),
    ).rejects.toThrow(PluginSandboxError);

    const dagJsonBombSource = `
      function execute() {
        let x = 'A'.repeat(256);
        for (let i = 0; i < 20; i++) x = [x, x];
        return { metrics: { ok: 1 }, warnings: [x] };
      }
    `;
    await expect(
      runPluginSourceInSandbox(dagJsonBombSource, plane, {
        manifest,
        maxOutputBytes: 4096,
        timeoutMs: 2_000,
      }),
    ).rejects.toThrow(PluginOutputLimitError);

    // runSandboxedPlugin validates sandbox limits even for in-process builtin definitions
    await expect(
      runSandboxedPlugin(radialIntensityProfilePlugin, plane, {}, { maxOutputBytes: 128 }),
    ).rejects.toThrow(PluginValidationError);

    // 4. Pre-validation before execute(): GPL manifest with infinite-loop execute() fails IMMEDIATELY
    // with PluginValidationError (proving execute() NEVER ran!)
    const gplWithInfiniteLoop = `
      export default definePixelogyPlugin({
        manifest: {
          id: 'gpl-preval-check',
          name: 'GPL Pre-Validation Check',
          version: '1.0.0',
          author: 'Attacker',
          spdxLicense: 'GPL-3.0-only',
          description: 'Must be rejected before execute() is ever invoked.',
          permissions: ['read_raw_plane'],
          inputContract: { dtypes: ['float32'], minWidth: 4, minHeight: 4, requiresCalibration: false },
          parametersSchema: {}
        },
        execute() {
          while (true) {}
        }
      });
    `;
    const start = performance.now();
    await expect(
      runPluginSourceInSandbox(gplWithInfiniteLoop, plane, { timeoutMs: 2_000 }),
    ).rejects.toThrow(PluginValidationError);
    expect(performance.now() - start).toBeLessThan(1_000);
  });

  it('Finding 2: hardens Browser Web Worker sandbox (syntax pre-check, full prototype chain scrubbing, limit validation, and pre-execute manifest validation)', async () => {
    const plane = createGaussianSpotPlane({ width: 8, height: 8, cx: 4, cy: 4 });
    const manifest = makeValidManifest() as unknown as PixelogyPluginManifestInput;

    // Install a simulated Browser Worker environment backed by a VM context with a prototype chain
    // mirroring WorkerGlobalScope -> DedicatedWorkerGlobalScope -> self.
    const blobStore = new Map<string, string>();
    let blobSeq = 0;
    let workersSpawned = 0;

    const origWorker = globalThis.Worker;
    const origBlob = globalThis.Blob;
    const origCreateObjectURL = globalThis.URL.createObjectURL;
    const origRevokeObjectURL = globalThis.URL.revokeObjectURL;

    class MockBlob {
      readonly textContent: string;
      constructor(parts: unknown[]) {
        this.textContent = parts.map((p) => String(p)).join('');
      }
    }

    class MockWorker {
      onmessage: ((ev: { data: unknown }) => void) | null = null;
      onerror: ((ev: { message: string }) => void) | null = null;
      private terminated = false;
      private selfObj: Record<string, unknown>;

      constructor(url: string) {
        workersSpawned += 1;
        const scriptCode = blobStore.get(url) ?? '';
        const workerGlobalScopeProto = {
          fetch: () => 'LEAKED_FETCH',
          importScripts: () => 'LEAKED_IMPORT_SCRIPTS',
          caches: { open: () => 'LEAKED_CACHES' },
          indexedDB: { open: () => 'LEAKED_IDB' },
          navigator: { userAgent: 'LEAKED_NAV' },
          XMLHttpRequest: function XMLHttpRequest() {},
          WebSocket: function WebSocket() {},
          WebTransport: function WebTransport() {},
          EventSource: function EventSource() {},
          BroadcastChannel: function BroadcastChannel() {},
        };
        const dedicatedProto = Object.create(workerGlobalScopeProto) as Record<string, unknown>;
        dedicatedProto.postMessage = (msg: unknown) => {
          if (this.terminated) return;
          queueMicrotask(() => {
            if (!this.terminated && this.onmessage) {
              this.onmessage({ data: msg });
            }
          });
        };

        const selfObj = Object.create(dedicatedProto) as Record<string, unknown>;
        selfObj.self = selfObj;
        selfObj.TextEncoder = TextEncoder;
        this.selfObj = selfObj;

        const ctx = vm.createContext(selfObj);
        vm.runInContext(scriptCode, ctx, { timeout: 2000 });
      }

      postMessage(data: unknown) {
        if (this.terminated) return;
        const handler = this.selfObj.onmessage as ((ev: { data: unknown }) => void) | undefined;
        if (typeof handler === 'function') {
          queueMicrotask(() => {
            if (!this.terminated) {
              handler({ data });
            }
          });
        }
      }

      terminate() {
        this.terminated = true;
      }
    }

    Object.defineProperty(globalThis, 'Worker', { value: MockWorker, configurable: true, writable: true });
    Object.defineProperty(globalThis, 'Blob', { value: MockBlob, configurable: true, writable: true });
    globalThis.URL.createObjectURL = (b: Blob) => {
      const id = `blob:mock-${++blobSeq}`;
      blobStore.set(id, (b as unknown as MockBlob).textContent);
      return id;
    };
    globalThis.URL.revokeObjectURL = (id: string) => {
      blobStore.delete(id);
    };

    try {
      // 1. Validate timeoutMs & maxOutputBytes bounds before spawning worker
      await expect(
        runPluginSourceInBrowserWorker('function execute(){ return { metrics: {} }; }', plane, {
          manifest,
          timeoutMs: 5,
        }),
      ).rejects.toThrow(PluginValidationError);
      await expect(
        runPluginSourceInBrowserWorker('function execute(){ return { metrics: {} }; }', plane, {
          manifest,
          maxOutputBytes: 128,
        }),
      ).rejects.toThrow(PluginValidationError);
      expect(workersSpawned).toBe(0);

      // 2. Pre-validate syntax BEFORE interpolating into IIFE (no worker spawned on breakout!)
      await expect(
        runPluginSourceInBrowserWorker('}); __sendToHost({ pwned: true }); (() => {', plane, {
          manifest,
        }),
      ).rejects.toThrow(PluginSandboxError);
      expect(workersSpawned).toBe(0);

      // 3. Prototype chain scrubbing prevents recovering fetch/importScripts/postMessage/WebSocket via Object.getPrototypeOf(self)
      const protoCheckSource = `
        function execute(plane) {
          const p1 = Object.getPrototypeOf(self);
          const p2 = p1 ? Object.getPrototypeOf(p1) : null;
          return {
            metrics: {
              protoPostMessage: typeof (p1 && p1.postMessage),
              protoFetch: typeof (p2 && p2.fetch),
              protoImportScripts: typeof (p2 && p2.importScripts),
              protoWebSocket: typeof (p2 && p2.WebSocket),
              protoWebTransport: typeof (p2 && p2.WebTransport),
              protoBroadcastChannel: typeof (p2 && p2.BroadcastChannel),
              protoCaches: typeof (p2 && p2.caches),
              protoIndexedDB: typeof (p2 && p2.indexedDB),
              protoNavigator: typeof (p2 && p2.navigator),
              pixelCount: plane.data.length
            }
          };
        }
      `;
      const res = await runPluginSourceInBrowserWorker(protoCheckSource, plane, { manifest });
      expect(res.provenance.runtime).toBe('browser-worker');
      expect(res.metrics.protoPostMessage).toBe('undefined');
      expect(res.metrics.protoFetch).toBe('undefined');
      expect(res.metrics.protoImportScripts).toBe('undefined');
      expect(res.metrics.protoWebSocket).toBe('undefined');
      expect(res.metrics.protoWebTransport).toBe('undefined');
      expect(res.metrics.protoBroadcastChannel).toBe('undefined');
      expect(res.metrics.protoCaches).toBe('undefined');
      expect(res.metrics.protoIndexedDB).toBe('undefined');
      expect(res.metrics.protoNavigator).toBe('undefined');
      expect(res.metrics.pixelCount).toBe(64);

      // 4. Embedded GPL manifest rejected BEFORE execute() runs in browser worker
      const gplBrowserSource = `
        export default definePixelogyPlugin({
          manifest: {
            id: 'browser-gpl-test',
            name: 'Browser GPL',
            version: '1.0.0',
            author: 'Third Party',
            spdxLicense: 'GPL-3.0-only',
            description: 'Must fail before execute()',
            permissions: ['read_raw_plane'],
            inputContract: { dtypes: ['float32'], minWidth: 4, minHeight: 4, requiresCalibration: false },
            parametersSchema: {}
          },
          execute() {
            throw new Error('SHOULD_NEVER_EXECUTE');
          }
        });
      `;
      await expect(runPluginSourceInBrowserWorker(gplBrowserSource, plane)).rejects.toThrow(
        PluginValidationError,
      );
    } finally {
      Object.defineProperty(globalThis, 'Worker', { value: origWorker, configurable: true, writable: true });
      Object.defineProperty(globalThis, 'Blob', { value: origBlob, configurable: true, writable: true });
      globalThis.URL.createObjectURL = origCreateObjectURL;
      globalThis.URL.revokeObjectURL = origRevokeObjectURL;
    }
  });
});
