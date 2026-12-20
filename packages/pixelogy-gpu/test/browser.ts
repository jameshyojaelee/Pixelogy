import { chromium } from 'playwright-core';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';
import { expect } from 'vitest';

type Library = typeof import('../src/index.js');

/** Use the actual GPU compilers and presentation path. No network or dev server. */
export async function verifyBrowser(executablePath: string) {
  const browser = await chromium.launch({
    executablePath,
    headless: true,
  });
  try {
    const page = await browser.newPage();
    const errors: string[] = [];
    page.on('pageerror', (error) => errors.push(error.message));
    page.on('console', (msg) => {
      if (msg.type() === 'error') errors.push(msg.text());
    });
    await page.route('**/*', async (route) => {
      const path = new URL(route.request().url()).pathname;
      if (path === '/')
        return route.fulfill({
          contentType: 'text/html',
          body: '<!doctype html><link rel="icon" href="data:,"><script type="module">import * as lib from "/index.js"; window.lib = lib;</script>',
        });
      if (!/^\/(shaders\/)?[\w-]+\.js$/.test(path)) return route.abort();
      const file = new URL('../src' + path.replace(/\.js$/, '.ts'), import.meta.url);
      const source = await readFile(file, 'utf8');
      const { outputText } = ts.transpileModule(source, {
        compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext },
      });
      await route.fulfill({ contentType: 'text/javascript', body: outputText });
    });
    await page.goto('https://pixelogy.test/');
    const checks = await page.evaluate(async () => {
      const { createTileRenderer } = (window as typeof window & { lib: Library }).lib;
      let count = 0;
      for (const forceCore of [false, true]) {
        if (forceCore) {
          // Force the universal integer and non-filterable float variants.
          const request = GPUAdapter.prototype.requestDevice;
          GPUAdapter.prototype.requestDevice = function () {
            return request.call(this, { requiredFeatures: [] });
          };
          const get = WebGL2RenderingContext.prototype.getExtension;
          WebGL2RenderingContext.prototype.getExtension = function (
            this: WebGL2RenderingContext,
            name: string,
          ) {
            return ['EXT_texture_norm16', 'OES_texture_float_linear'].includes(name)
              ? null
              : get.call(this, name);
          } as typeof get;
        }
        for (const backend of ['webgpu', 'webgl2', 'canvas2d-fallback'] as const) {
          const canvas = document.createElement('canvas');
          const copy = document.createElement('canvas');
          const ctx = copy.getContext('2d', { willReadFrequently: true })!;
          const r = createTileRenderer(backend);
          await r.init(canvas);
          const check = (w: number, h: number, tolerance = 1) => {
            copy.width = canvas.width = w;
            copy.height = canvas.height = h;
            r.render();
            if (r.backend !== backend) throw Error(backend + ' degraded: ' + r.fallbackReason);
            ctx.drawImage(canvas, 0, 0);
            const actual = ctx.getImageData(0, 0, w, h).data;
            const expected = r.renderToPixels();
            for (let i = 0; i < expected.length; ++i)
              if (Math.abs(actual[i]! - expected[i]!) > tolerance)
                throw Error(
                  JSON.stringify({ backend, forceCore, count, i, actual: actual[i], expected: expected[i] }),
                );
            ++count;
          };
          const peak = new Uint16Array([0, 60000, 60001, 65535]);
          r.uploadPlane({ channel: 0, width: 4, height: 1, data: peak });
          r.setChannels([{ channel: 0, displayMin: 59999, displayMax: 60001, hiLo: true }]);
          check(8, 2, 0);
          r.clear();
          r.uploadPlane({ channel: 0, width: 2, height: 2, data: new Float32Array([0.2, 0.8, Number.NaN, 0.4]) });
          r.setChannels([{ channel: 0, displayMin: 0, displayMax: 1 }]);
          check(8, 8, 1);
          r.clear();
          r.uploadPlane({ channel: 0, width: 2, height: 2, data: new Float32Array([-2e38, 0, 1e38, 2e38]) });
          r.setChannels([{ channel: 0, displayMin: -2e38, displayMax: 2e38 }]);
          check(4, 4, 2);
          r.clear();
          r.uploadPlane({ channel: 0, width: 2, height: 2, data: new Float32Array([-0.5, 0, 0.25, 0.5]) });
          r.setChannels([{ channel: 0, displayMin: -0.5, displayMax: 0.5, lut: 'magma' }]);
          check(8, 8, 2);
          r.clear();
          const labels = new Uint32Array([
            1, 1, 1, 0xffffffff, 1, 1, 1, 0xfffffffe, 1, 1, 1, 4098, 1, 1, 1, 4098,
          ]);
          const gateLut = new Uint8Array(4099);
          gateLut[1] = 1;
          gateLut[4098] = 2;
          for (let channel = 0; channel < 65; channel++) {
            const data = new Uint16Array(16).fill(4096 + channel);
            if (channel === 0) data[3] = 65535;
            if (channel === 64) {
              data[3] = 0;
              data[8] = 65535;
            }
            r.uploadPlane({ channel, width: 4, height: 4, data });
          }
          r.uploadPlane({ channel: 65, width: 4, height: 4, data: new Float32Array(16).fill(0.125) });
          for (const blendMode of ['additive', 'screen', 'max'] as const) {
            for (const cvd of ['none', 'deuteranopia', 'protanopia', 'tritanopia'] as const) {
              r.setOverlays({ hiLo: true, labels, gateLut, contours: cvd !== 'none', blendMode, cvd });
              check(4, 4, 2);
            }
          }
          gateLut[1] = 3;
          r.setOverlays({ labels, gateLut, contours: false });
          check(12, 12, 2);
          await new Promise(requestAnimationFrame);
          if (r.backend !== backend) throw Error(r.fallbackReason);
          r.dispose();
        }
      }
      // Verify 20 WebGL2 dispose cycles do not evict a separate live WebGL2 renderer
      const liveCanvas = document.createElement('canvas');
      liveCanvas.width = liveCanvas.height = 8;
      const live = createTileRenderer('webgl2');
      await live.init(liveCanvas);
      live.uploadPlane({ channel: 0, width: 2, height: 2, data: new Uint16Array([0, 20000, 40000, 65535]) });
      live.render();
      for (let i = 0; i < 20; ++i) {
        const tmpCanvas = document.createElement('canvas');
        tmpCanvas.width = tmpCanvas.height = 8;
        const tmp = createTileRenderer('webgl2');
        await tmp.init(tmpCanvas);
        tmp.uploadPlane({ channel: 0, width: 2, height: 2, data: new Uint16Array([0, 1, 2, 3]) });
        tmp.render();
        tmp.dispose();
      }
      live.render();
      if (live.backend !== 'webgl2') throw Error('live webgl2 evicted: ' + live.fallbackReason);
      live.dispose();
      return count;
    });
    expect(errors).toEqual([]);
    expect(checks).toBe(102);
  } finally {
    await browser.close();
  }
}
