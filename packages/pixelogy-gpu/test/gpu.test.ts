import { existsSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import {
  createTileRenderer,
  evaluateLutRgb,
  extractOrthoSlice,
  linearToSrgb,
  LUT_NAMES,
  projectStack,
  simulateCvdLinearRgb,
  simulateCvdSrgb,
  SpringCameraController,
  srgbToLinear,
} from '../src/index.js';
import { displayGlsl, compositeGlsl, vertexGlsl } from '../src/shaders/glsl.js';
import { displayWgsl, compositeWgsl, vertexWgsl } from '../src/shaders/wgsl.js';
import { TexturePool } from '../src/textures.js';
import { frame, type Scene } from '../src/scene.js';
import { verifyBrowser } from './browser.js';

const chrome = process.env.PIXELOGY_CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
it.skipIf(!existsSync(chrome))(
  'compiles and draws actual WGSL/GLSL variants with and without optional features',
  () => verifyBrowser(chrome),
  60000,
);

describe('shader contracts', () => {
  it('declares the same 8-layer ABI and tests the nearest raw sample before LUT lookup', () => {
    expect(vertexGlsl.startsWith('#version 300 es')).toBe(true);
    expect(vertexWgsl).toContain('@vertex');
    for (const format of ['r16uint', 'r16unorm', 'r32float'] as const) {
      for (const filterFloat of [true, false]) {
        const gl = compositeGlsl({ format, filterFloat });
        const wg = compositeWgsl({ format, filterFloat });
        expect(gl).toContain('channels[8]');
        expect(wg).toContain('array<Channel,8>');
        expect(gl).toContain('sampler2DArray');
        expect(wg).toContain('texture_2d_array');
        expect(wg).toContain('textureLoad(planes');
        expect(gl).toContain('texelFetch(planes');
        for (const source of [wg, gl]) {
          expect(source).toMatch(/raw >= d.y[\s\S]+raw <= d.x[\s\S]+bilinear\(xy,i\)[\s\S]+pow\(t,w.z\)/);
          if (format !== 'r32float' || !filterFloat) expect(source.match(/rawAt\(/g)).toHaveLength(6);
        }
      }
    }
    for (const source of [displayWgsl, displayGlsl]) {
      expect(source).toContain('sobel');
      expect(source).toContain('0.0031308');
      expect(source).toContain('1.01277');
      expect(source).toContain('0.11238');
      expect(source).toContain('0.29275');
    }
  });
});

describe('display color', () => {
  it('interpolates PNG opacity without leaking hidden color or touching the raw samples', async () => {
    const r = createTileRenderer();
    await r.init();
    r.replacePlanes([
      { channel: 0, width: 2, height: 1, data: Uint16Array.of(255, 0) },
      { channel: 1, width: 2, height: 1, data: Uint16Array.of(0, 255) },
    ]);
    r.setChannels([
      { channel: 0, lut: 'red', displayMax: 255 },
      { channel: 1, lut: 'green', displayMax: 255 },
    ]);
    r.setOverlays({ sourceAlpha: Uint8Array.of(0, 128) });
    const pixels = r.renderToPixels(6, 3);
    expect([...pixels.slice(4, 16)]).toEqual([0, 0, 0, 0, 0, 255, 0, 43, 0, 255, 0, 85]);
    expect(r.readPixel(0, 0)?.values).toEqual({ 0: 255, 1: 0 });
    r.setOverlays({});
    expect([...r.renderToPixels(2, 1)]).toEqual([255, 0, 0, 255, 0, 255, 0, 255]);
    r.dispose();
  });

  it('outlines detected regions over transparent pixels without revealing the pixels inside', () => {
    const r = createTileRenderer();
    r.uploadPlane({ channel: 0, width: 5, height: 5, data: new Uint16Array(25).fill(65535) });
    const labels = new Uint32Array(25);
    for (const y of [1, 2, 3]) for (const x of [1, 2, 3]) labels[y * 5 + x] = 7;
    r.setOverlays({ sourceAlpha: new Uint8Array(25), labels, hiLo: true });
    const pixels = r.renderToPixels();
    const at = (x: number, y: number) => [...pixels.slice((y * 5 + x) * 4, (y * 5 + x) * 4 + 4)];
    expect(at(1, 1)).toEqual([0, 255, 255, 255]);
    expect(at(2, 2)).toEqual([0, 0, 0, 0]);
    expect(at(0, 0)).toEqual([0, 0, 0, 0]);
    r.setOverlays({ sourceAlpha: new Uint8Array(25), labels, contours: false });
    expect(Math.max(...r.renderToPixels())).toBe(0);
  });

  it('samples 13 complete normalized sRGB tables at the published indices', () => {
    expect(new Set(LUT_NAMES).size).toBe(13);
    for (const name of LUT_NAMES)
      for (let i = 0; i < 256; i++) {
        const rgb = evaluateLutRgb(name, i / 255);
        expect(rgb.every((c) => c >= 0 && c <= 1)).toBe(true);
      }
    expect(evaluateLutRgb('viridis', 0)).toEqual([0.267004, 0.004874, 0.329415]);
    expect(evaluateLutRgb('magma', 128 / 255)).toEqual([0.716387, 0.214982, 0.47529]);
    expect(evaluateLutRgb('inferno', 1)).toEqual([0.988362, 0.998364, 0.644924]);
    expect(evaluateLutRgb('fire', 8 / 255)).toEqual([0, 0, 61 / 255]);
    expect(evaluateLutRgb('grays-inverted', 0)).toEqual([1, 1, 1]);
    expect(evaluateLutRgb('hi-lo', 1)).toEqual([1, 0, 1]);
  });
  it('applies Viénot and both Brettel planes in linear light', () => {
    expect(srgbToLinear(0.5)).toBeCloseTo(0.21404114048, 10);
    expect(linearToSrgb(0.003)).toBeCloseTo(0.03876, 10);
    expect(simulateCvdLinearRgb([1, 0, 0], 'deuteranopia')).toEqual([0.29275, 0.29275, 0]);
    expect(simulateCvdLinearRgb([1, 0, 0], 'protanopia')).toEqual([0.11238, 0.11238, 0.00401]);
    expect(simulateCvdLinearRgb([1, 0, 0], 'tritanopia')).toEqual([1, 0, 0.07589]);
    expect(simulateCvdLinearRgb([0, 0, 1], 'tritanopia')).toEqual([0, 0.1232, 0.24796]);
    expect(simulateCvdSrgb([0.5, 0, 0], 'deuteranopia')[0]).toBeCloseTo(
      linearToSrgb(0.21404114048 * 0.29275),
      9,
    );
  });
});

describe('raw planes and display', () => {
  it('flags a one-pixel 12-bit peak that bilinear interpolation would hide', async () => {
    const r = createTileRenderer();
    await r.init();
    expect(r.backend).toBe('canvas2d-fallback');
    const data = new Uint16Array([2000, 4095, 2000]);
    r.uploadPlane({ channel: 0, width: 3, height: 1, data });
    r.setChannels([{ channel: 0, displayMax: 4095, detectorCeiling: 4095 }]);
    const smooth = r.renderToPixels(6, 2);
    expect(smooth[8]).toBeLessThan(255);
    expect(smooth[8]).toBeGreaterThan(200);
    r.setOverlays({ hiLo: true });
    expect([...r.renderToPixels(6, 2).slice(8, 16)]).toEqual([255, 0, 255, 255, 255, 0, 255, 255]);
    r.setChannels([{ channel: 0, lut: 'hi-lo', displayMax: 1000, detectorCeiling: 4095 }]);
    expect([...(r.render() as Uint8ClampedArray).slice(0, 4)]).toEqual([255, 255, 255, 255]);
    expect(r.readPixel(1, 0)?.values[0]).toBe(4095);
    expect(Array.from(data)).toEqual([2000, 4095, 2000]);
    expect(r.readPixel(3, 0)).toBeNull();
  });
  it('resolves adjacent high raw counts and fractional values, including subarrays', () => {
    const r = createTileRenderer('canvas2d-fallback');
    for (const [data, lo, hi] of [
      [new Uint16Array([4, 60000, 60001]).subarray(1), 60000, 60001],
      [new Float32Array([0.25, 0.250001]), 0.25, 0.250001],
    ] as const) {
      r.uploadPlane({ channel: 3, width: 2, height: 1, data });
      r.setChannels([{ channel: 3, displayMin: lo, displayMax: hi }]);
      expect([...r.renderToPixels()]).toEqual([0, 0, 0, 255, 255, 255, 255, 255]);
      expect(r.readPixel(1, 0)?.values[3]).toBe(data[1]);
    }
    expect(() => r.uploadPlane({ channel: 1, width: 1, height: 2, data: new Uint16Array(2) })).toThrow();
    r.clear();
    expect(r.readPixel(0, 0)).toBeNull();
  });
  it('keeps uncalibrated float data separate from detector clipping', () => {
    const r = createTileRenderer();
    r.uploadPlane({ channel: 0, width: 3, height: 1, data: new Float32Array([-1, 2, NaN]) });
    r.setOverlays({ hiLo: true });
    expect([...r.renderToPixels()]).toEqual([0, 0, 0, 255, 255, 255, 255, 255, 0, 0, 0, 255]);
    r.setChannels([{ channel: 0, detectorFloor: -1, detectorCeiling: 2 }]);
    expect([...r.renderToPixels()]).toEqual([0, 0, 255, 255, 255, 0, 255, 255, 0, 0, 0, 255]);
    expect(r.readPixel(2, 0)?.values[0]).toBeNaN();
  });
  it('presents software output directly on a restricted 2D canvas', async () => {
    const r = createTileRenderer('canvas2d-fallback');
    let image: Uint8ClampedArray | undefined;
    const ctx = {
      createImageData: () => ({ width: 1, height: 1, data: new Uint8ClampedArray(4) }),
      putImageData: (data: ImageData) => {
        image = data.data;
      },
    };
    await r.init({ width: 1, height: 1, getContext: () => ctx } as unknown as HTMLCanvasElement);
    r.uploadPlane({ channel: 0, width: 1, height: 1, data: new Uint16Array([65535]) });
    r.render();
    expect(image).toEqual(new Uint8ClampedArray([255, 255, 255, 255]));
    r.dispose();
  });
  it('composites in linear light and applies high > low > contour > gate priority across batches', () => {
    const r = createTileRenderer();
    for (let channel = 0; channel < 65; channel++)
      r.uploadPlane({
        channel,
        width: 3,
        height: 1,
        data: new Uint16Array([channel === 64 ? 65535 : 0, 0, channel < 2 ? 65535 : 0]),
      });
    r.setChannels([
      { channel: 0, opacity: 0.5 },
      { channel: 1, opacity: 0.5 },
    ]);
    for (const [blendMode, value] of [
      ['additive', 255],
      ['screen', 225],
      ['max', 188],
    ] as const) {
      r.setOverlays({ blendMode });
      expect(r.renderToPixels()[8]).toBe(value);
    }
    const labels = new Uint32Array([0, 0xffffffff, 0xfffffffe]);
    r.setOverlays({ labels });
    expect([...r.renderToPixels().slice(4, 8)]).toEqual([0, 255, 255, 255]);
    r.setOverlays({ hiLo: true, labels });
    expect([...r.renderToPixels().slice(0, 8)]).toEqual([255, 0, 255, 255, 0, 0, 255, 255]);
    const gateColors = new Uint8Array(1024);
    gateColors.set([255, 100, 0, 255], 4);
    r.setOverlays({
      labels: new Uint32Array([0, 2, 0]),
      contours: false,
      gateLut: new Uint8Array([0, 0, 1]),
      gateColors,
    });
    expect([...r.renderToPixels().slice(4, 8)]).toEqual([255, 100, 0, 255]);
  });
});

describe('projections and orthogonal sections', () => {
  it('preserves offsets, negative maxima, compensated sums and explicit SD denominators', () => {
    const planes = [65533, 65534, 65535].map((x) => new Uint16Array([x]));
    expect(projectStack(planes, 'mip')).toEqual(new Uint16Array([65535]));
    expect(projectStack(planes, 'slice', 1)).toEqual(planes[1]);
    expect(projectStack(planes, 'sum')[0]).toBe(196602);
    expect(projectStack(planes, 'mean')[0]).toBe(65534);
    expect(projectStack(planes, 'stddev')[0]).toBeCloseTo(Math.sqrt(2 / 3), 6);
    expect(projectStack(planes, 'stddev', 0, 1)[0]).toBe(1);
    expect(
      projectStack(
        [-4, -2, -3].map((x) => new Float32Array([x])),
        'mip',
      )[0],
    ).toBe(-2);
    expect(
      projectStack(
        [1e20, 1, -1e20].map((x) => new Float32Array([x])),
        'sum',
      )[0],
    ).toBe(1);
    expect(() => projectStack([], 'mean')).toThrow();
    expect(() => projectStack([planes[0]!, new Float32Array(1)], 'mip')).toThrow();
  });
  it('uses x-fastest orientation and preserves storage type', () => {
    const stack = [new Uint16Array([1, 2, 3, 4, 5, 6]), new Uint16Array([7, 8, 9, 10, 11, 12])];
    expect(extractOrthoSlice(stack, 3, 2, 'xz', 1)).toEqual(new Uint16Array([4, 5, 6, 10, 11, 12]));
    expect(extractOrthoSlice(stack, 3, 2, 'yz', 1)).toEqual(new Uint16Array([2, 5, 8, 11]));
    expect(() => extractOrthoSlice(stack, 3, 2, 'xz', 2)).toThrow();
  });
});

describe('spring camera', () => {
  it('fits, holds the cursor throughout zoom and settles at a pixel-aligned native view', () => {
    const c = new SpringCameraController();
    expect(c.fitToCanvas(100, 50, 300, 300)).toEqual({ zoom: 3, panX: 0, panY: 75 });
    const p = c.screenToImage(33, 90);
    c.wheelZoom(33, 90, -300);
    for (let i = 0; i < 100; ++i) {
      const z = c.camera.zoom;
      c.step(1 / 60);
      expect(c.camera.zoom).toBeGreaterThanOrEqual(z);
      expect(c.camera.zoom).toBeLessThanOrEqual(c.target.zoom);
      expect(c.screenToImage(33, 90).x).toBeCloseTo(p.x, 9);
      expect(c.screenToImage(33, 90).y).toBeCloseTo(p.y, 9);
    }
    expect(c.moving).toBe(false);
    c.nativeZoom(300, 300);
    expect(c.step(2).zoom).toBe(1);
    expect(Number.isInteger(c.camera.panX)).toBe(true);
  });
  it('centers an ROI with padding and respects reduced motion', () => {
    const c = new SpringCameraController(undefined, true);
    expect(c.focusOnROI({ x: 5, y: 15, width: 20, height: 10 }, 240, 140, 20)).toEqual({
      zoom: 10,
      panX: -30,
      panY: -130,
    });
    expect(c.panBy(4, -5)).toEqual({ zoom: 10, panX: -26, panY: -135 });
    expect(c.moving).toBe(false);
    expect(() => c.step(-1)).toThrow();
  });

  it('rejects negative padding / zero viewports and settles at extreme pan coordinates', () => {
    const c = new SpringCameraController();
    expect(() => c.focusOnROI({ x: 0, y: 0, width: 10, height: 10 }, 0, 0, -50)).toThrow();
    expect(() => c.focusOnROI({ x: 0, y: 0, width: 10, height: 10 }, 100, 100, -1)).toThrow();
    c.panBy(1e13, 0);
    for (let i = 0; i < 120; ++i) c.step(1 / 60);
    expect(c.moving).toBe(false);
    expect(c.camera.panX).toBe(1e13);
  });
});

describe('bug-fix regressions', () => {
  it('preserves signed infinities in sum and mean projections', () => {
    expect(projectStack([new Float32Array([Infinity]), new Float32Array([1])], 'sum')[0]).toBe(Infinity);
    expect(projectStack([new Float32Array([Infinity]), new Float32Array([1])], 'mean')[0]).toBe(Infinity);
    expect(projectStack([new Float32Array([-Infinity]), new Float32Array([1])], 'sum')[0]).toBe(-Infinity);
    expect(projectStack([new Float32Array([-Infinity]), new Float32Array([1])], 'mean')[0]).toBe(-Infinity);
  });

  it('clamps zero-weight bilinear taps so NaN/Inf neighbors do not poison valid rows', () => {
    const r = createTileRenderer('canvas2d-fallback');
    r.uploadPlane({ channel: 0, width: 2, height: 2, data: new Float32Array([0.2, 0.8, Number.NaN, 0.4]) });
    r.setChannels([{ channel: 0, displayMin: 0, displayMax: 1 }]);
    const px = r.renderToPixels(8, 8);
    // Row 0, pixel 2 sits at fy=0, fx=0.125 -> linear blend 0.2*(0.875) + 0.8*(0.125) = 0.275 -> sRGB 70
    expect(px[2 * 4]).toBe(70);
  });

  it('renders offscreen pixels without throwing when an attached canvas is 0x0', async () => {
    const r = createTileRenderer('canvas2d-fallback');
    const stubCanvas = {
      width: 0,
      height: 0,
      getContext: () => ({
        createImageData: (w: number, h: number) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }),
        putImageData: () => {},
      }),
    };
    await r.init(stubCanvas as never);
    r.uploadPlane({ channel: 0, width: 2, height: 2, data: new Uint16Array([0, 32768, 65535, 16384]) });
    expect(r.renderToPixels().length).toBe(2 * 2 * 4);
  });

  it('replacePlanes switches dimensions without RangeError and clears stale RGB channels on Stain OD', () => {
    const r = createTileRenderer('canvas2d-fallback');
    r.setCamera({ zoom: 2, panX: 4, panY: 6 });
    // Upload 3-channel 2x2 RGB planes (saturated G/B)
    r.replacePlanes([
      { channel: 0, width: 2, height: 2, data: new Uint16Array([0, 0, 0, 0]) },
      { channel: 1, width: 2, height: 2, data: new Uint16Array([65535, 65535, 65535, 65535]) },
      { channel: 2, width: 2, height: 2, data: new Uint16Array([65535, 65535, 65535, 65535]) },
    ]);
    r.setOverlays({ labels: new Uint32Array(4) });
    // Switch to 1-channel Float32 Histology Stain OD (same dimensions) — stale G/B must NOT leak
    r.replacePlanes([{ channel: 0, width: 2, height: 2, data: new Float32Array([0, 0, 0, 0]) }]);
    r.setChannels([{ channel: 0, lut: 'grays', displayMin: 0, displayMax: 1 }]);
    expect(r.readPixel(0, 0)?.values).toEqual({ 0: 0 });
    const odPixels = r.renderToPixels(2, 2);
    // All pixels should be black (0,0,0,255), NOT cyan from stale G/B channels
    expect(Array.from(odPixels.slice(0, 4))).toEqual([0, 0, 0, 255]);

    // Switch to completely different image dimensions (3x1) — must not throw RangeError
    expect(() =>
      r.replacePlanes([{ channel: 0, width: 3, height: 1, data: new Uint16Array([65535, 0, 65535]) }]),
    ).not.toThrow();
    expect(r.readPixel(2, 0)?.values).toEqual({ 0: 65535 });
    expect(r.renderToPixels(3, 1).length).toBe(3 * 1 * 4);
  });

  it('TexturePool caches plane layers by plane.data identity rather than wrapper object identity', () => {
    let writes = 0;
    const pool = new TexturePool(
      {
        create: (spec) => ({ spec }),
        write: (_tex, spec) => {
          if (spec.layers) writes += 1;
        },
        destroy: () => {},
      },
      { u16: 'r16uint', f32: 'r32float' },
    );
    const bufA = new Uint16Array([10, 20, 30, 40]);
    const bufB = new Uint16Array([50, 60, 70, 80]);
    const scene1: Scene = {
      planes: new Map([[0, { channel: 0, width: 2, height: 2, data: bufA }]]),
      channels: new Map(),
      overlays: {},
    };
    pool.sync(frame(scene1, 2, 2));
    expect(writes).toBe(1);

    // Fresh PlaneUploadInput wrapper referencing the exact same TypedArray must NOT re-upload
    const scene2: Scene = {
      planes: new Map([[0, { channel: 0, width: 2, height: 2, data: bufA }]]),
      channels: new Map(),
      overlays: {},
    };
    pool.sync(frame(scene2, 2, 2));
    expect(writes).toBe(1);

    // Swapping to a new TypedArray triggers exactly one layer upload
    const scene3: Scene = {
      planes: new Map([[0, { channel: 0, width: 2, height: 2, data: bufB }]]),
      channels: new Map(),
      overlays: {},
    };
    pool.sync(frame(scene3, 2, 2));
    expect(writes).toBe(2);
    pool.clear();
  });

  it('TexturePool caches empty gate LUT across frames instead of re-uploading every frame', () => {
    let gateWrites = 0;
    const pool = new TexturePool(
      {
        create: (spec) => ({ spec }),
        write: (_tex, spec) => {
          if (spec.format === 'r8uint') gateWrites += 1;
        },
        destroy: () => {},
      },
      { u16: 'r16uint', f32: 'r32float' },
    );
    const buf = new Uint16Array([10, 20, 30, 40]);
    const mkScene = (gateLut?: Uint8Array): Scene => ({
      planes: new Map([[0, { channel: 0, width: 2, height: 2, data: buf }]]),
      channels: new Map(),
      overlays: gateLut ? { gateLut } : {},
    });
    pool.sync(frame(mkScene(), 2, 2));
    pool.sync(frame(mkScene(), 2, 2));
    expect(gateWrites).toBe(1);

    pool.sync(frame(mkScene(new Uint8Array([0, 1])), 2, 2));
    expect(gateWrites).toBe(2);
    pool.clear();
  });

  it('SpringCameraController.rescale preserves image anchor across DPR transitions', () => {
    const c = new SpringCameraController({ zoom: 2, panX: 20, panY: 40 }, true);
    const before = c.screenToImage(100, 60);
    c.rescale(2);
    expect(c.camera).toEqual({ zoom: 4, panX: 40, panY: 80 });
    expect(c.target).toEqual({ zoom: 4, panX: 40, panY: 80 });
    const after = c.screenToImage(200, 120);
    expect(after.x).toBeCloseTo(before.x, 9);
    expect(after.y).toBeCloseTo(before.y, 9);
  });
});
