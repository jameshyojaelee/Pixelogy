import { clamp, linearToSrgb, linearLuts, simulateCvdLinearRgb } from './luts.js';
import { gatePalette, type Frame } from './scene.js';
import type { Surface } from './types.js';

function edge(labels: Uint32Array, id: number, x: number, y: number, w: number, h: number) {
  // Binary membership avoids subtracting arbitrary IDs (including IDs > 2^24).
  const membership = (dx: number, dy: number) =>
    Number(labels[Math.max(0, Math.min(y + dy, h - 1)) * w + Math.max(0, Math.min(x + dx, w - 1))] === id);
  const a = membership(-1, -1),
    b = membership(0, -1),
    c = membership(1, -1);
  const d = membership(-1, 0),
    e = membership(1, 0);
  const f = membership(-1, 1),
    g = membership(0, 1),
    h1 = membership(1, 1);
  const gx = c + 2 * e + h1 - a - 2 * d - f,
    gy = f + 2 * g + h1 - a - 2 * b - c;
  // Symmetric 1-pixel objects can have zero gradient.
  return gx !== 0 || gy !== 0 || b + d + e + g < 4;
}

export function softwareFrame(f: Frame, out = new Uint8ClampedArray(4 * f.width * f.height)) {
  const { width, height, camera, sourceWidth: w, sourceHeight: h, overlays: o } = f;
  const gates = gatePalette(o.gateColors);
  const layers = f.batches.flatMap((b) => b.layers).filter((l) => l.alpha > 0);
  const acc = [0, 0, 0];
  out.fill(0);
  for (let j = 0; j < height; ++j) {
    const py = (j + 0.5 - camera.panY) / camera.zoom;
    const y = Math.floor(py);
    const fy = Math.max(0, Math.min(h - 1, py - 0.5)),
      y0 = Math.floor(fy),
      v = fy - y0,
      y1 = v > 0 ? Math.min(y0 + 1, h - 1) : y0;
    for (let i = 0; i < width; ++i) {
      const k = (j * width + i) * 4;
      out[k + 3] = 255;
      const px = (i + 0.5 - camera.panX) / camera.zoom;
      const x = Math.floor(px);
      if (x < 0 || y < 0 || x >= w || y >= h) continue;
      const fx = Math.max(0, Math.min(w - 1, px - 0.5)),
        x0 = Math.floor(fx),
        u = fx - x0,
        x1 = u > 0 ? Math.min(x0 + 1, w - 1) : x0;
      const nearest = y * w + x;
      let flag = 0;
      acc.fill(0);
      for (const l of layers) {
        const data = l.plane.data;
        const raw = data[nearest]!;
        if (!Number.isFinite(raw)) continue;
        if (l.clip) {
          if (raw >= l.ceiling) flag = 2;
          else if (raw <= l.floor && !flag) flag = 1;
        }
        const a = (1 - u) * data[y0 * w + x0]! + u * data[y0 * w + x1]!;
        const b = (1 - u) * data[y1 * w + x0]! + u * data[y1 * w + x1]!;
        const value = (1 - v) * a + v * b;
        const t = clamp(((Number.isFinite(value) ? value : raw) - l.lo) / (l.hi - l.lo));
        const idx = 4 * (l.row * 256 + Math.round(255 * (l.invert ? 1 - t : t) ** l.gamma));
        for (let n = 0; n < 3; ++n) {
          const color = linearLuts[idx + n]! * l.alpha,
            prev = acc[n]!;
          acc[n] =
            o.blendMode === 'max'
              ? Math.max(prev, color)
              : o.blendMode === 'screen'
                ? 1 - (1 - prev) * (1 - color)
                : prev + color;
        }
      }
      for (let n = 0; n < 3; ++n) acc[n] = clamp(acc[n]!);
      const id = o.labels?.[nearest] ?? 0;
      if (id && o.labels) {
        const gate = o.gateLut?.[id] ?? 0;
        if (gate) {
          const alpha = gates[gate * 4 + 3]!;
          for (let n = 0; n < 3; ++n) acc[n] = acc[n]! * (1 - alpha) + gates[gate * 4 + n]! * alpha;
        }
        if (o.contours !== false && edge(o.labels, id, x, y, w, h)) {
          acc[0] = 0;
          acc[1] = 1;
          acc[2] = 1;
        }
      }
      if (flag) {
        acc[0] = flag === 2 ? 1 : 0;
        acc[1] = 0;
        acc[2] = 1;
      }
      const color =
        o.cvd && o.cvd !== 'none' ? simulateCvdLinearRgb([acc[0]!, acc[1]!, acc[2]!], o.cvd) : acc;
      for (let n = 0; n < 3; ++n) out[k + n] = Math.round(255 * linearToSrgb(color[n]!));
    }
  }
  return out;
}

export function canvasRenderer(canvas: Surface) {
  const ctx = canvas.getContext('2d', { alpha: false }) as
    CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D | null;
  if (!ctx) throw new Error('2D context unavailable');
  let image: ImageData | undefined;
  return {
    draw(f: Frame) {
      if (image?.width !== f.width || image.height !== f.height)
        image = ctx.createImageData(f.width, f.height);
      softwareFrame(f, image.data);
      ctx.putImageData(image, 0, 0);
    },
    dispose() {
      image = undefined;
    },
  };
}
