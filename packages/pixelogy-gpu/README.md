# @pixelogy/gpu

MIT · 0.2.0 · TypeScript ES modules · No runtime dependencies

```ts
import { createTileRenderer, SpringCameraController } from '@pixelogy/gpu';

const renderer = createTileRenderer();
await renderer.init(canvas);
renderer.uploadPlane({ channel: 0, width, height, data: counts });
renderer.setChannels([{
  channel: 0, lut: 'grays-inverted', displayMin: 150, displayMax: 3900,
  detectorFloor: 0, detectorCeiling: 4095, hiLo: true,
}]);
const camera = new SpringCameraController();
renderer.setCamera(camera.fitToCanvas(width, height, canvas.width, canvas.height));
renderer.render();
const sample = renderer.readPixel(0, 0)?.values[0];
// Call renderer.dispose() on teardown.
```

## Integration contract

- Supply one co-registered tile per channel as a row-major `Uint16Array` or `Float32Array`. A repeated channel replaces its previous plane. Re-submit changed planes and keep other buffers immutable. Call `clear()` before changing dimensions or removing planes. Schedule viewport tiles and bound their working set in the caller.
- Use a fresh canvas, set its backing dimensions, then await `init`. Inspect `backend` and `fallbackReason` after rendering. Automatic selection tries WebGPU, WebGL2, then Canvas2D. No canvas selects the headless path. `renderToPixels(w,h)` always computes software RGBA8 display bytes. Obtain quantitative values from `readPixel` or the source arrays.
- Camera coordinates use backing pixels with a top-left origin. Drive `step` with seconds. Use `panBy(dx,dy,false)` for direct gestures. `zoomAt(x,y,zoom)` takes an absolute scale. Set reduced motion on the controller to snap transitions.
- Each `setChannels` or `setOverlays` replaces those settings. Unsigned samples default to 0–65535. Supply the actual ceiling for 12/14-bit acquisitions. Float samples default to a display window of 0–1 and need an explicit detector ceiling for HiLo. Hidden and zero-opacity channels do not contribute. The nearest raw sample determines clipping. At reduced zoom the overlay cannot detect unsampled pixels. Audit the native ROI separately.
- `evaluateLutRgb` returns normalized sRGB triples. The 256-entry maps are indexed after window, inversion and gamma. `hi-lo` shows its endpoint colors in the legend. Rendering applies those colors only for raw detector clipping. Blend and `simulateCvdLinearRgb` use linear light. `simulateCvdSrgb` wraps the sRGB transfer. Hardware uses half-float intermediate color and may differ slightly from software near palette or rounding boundaries.
- `projectStack(planes, mode, slice, ddof)` computes on CPU using double precision, compensated sums and shifted Welford variance. The default SD divisor is N. Pass 1 for N − 1. Slice and MIP retain the input type. The remaining reductions round once to Float32. `extractOrthoSlice(planes,w,h,'xz'|'yz',index)` returns one row per Z at fixed Y or X respectively. Use calibrated spacing when displaying the section.

## Verification

From the workspace root, run

```sh
npx tsc -p packages/pixelogy-gpu/tsconfig.json --noEmit
npx vitest run packages/pixelogy-gpu/test/gpu.test.ts
npm run build -w @pixelogy/gpu
```

The real shader test looks for installed macOS Chrome or the executable named by `PIXELOGY_CHROME`. On machines without that binary it skips the browser case. To exercise both GPU paths, use a Chromium build with WebGPU and WebGL2 HDR render targets. The test rejects unexpected software fallback. Each backend is checked with native features and again with optional formats and float filtering disabled.

### Local render-loop check

Headless Chromium 160, Metal 3. A synthetic unsigned 16-bit ramp was uploaded to each array layer once. Each iteration panned by 2.5 backing pixels at 1.25× with HiLo enabled, rendered and synchronously sampled the top-left red byte from a canvas copy. Compare that byte with `renderToPixels(1,1)` under the same explicit camera. Each case had 140 draws, including warmup. Timing uses the final 120 animation-frame intervals. There were 91 distinct sampled values per case.

| Backend | Resident planes | Output | Draws/s | p95 interval | Largest red-byte difference |
|---|---|---|---:|---:|---:|
| WebGPU | 3 × 2048² | 880 × 576 | 60.0 | 16.8 ms | 0 |
| WebGL2 | 3 × 2048² | 880 × 576 | 60.0 | 16.7 ms | 0 |
| WebGPU | 65 × 512² | 512 × 512 | 60.0 | 16.7 ms | 1 |
| WebGL2 | 65 × 512² | 512 × 512 | 60.0 | 16.7 ms | 1 |

These are local warm-cache measurements. The timing excludes decoding, fresh uploads, projection, application UI and physical scanout. Full-frame comparisons belong to the separate browser test.
