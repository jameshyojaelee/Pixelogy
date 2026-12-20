import { clamp, fixtures, type Dataset } from './model'

// Seeded demonstrations only. No image import is routed through this generator.
export function syntheticFallback(fixture: number, thumb = false): Dataset {
  const { name, mode } = fixtures[fixture]
  const width = thumb ? 336 : 768,
    height = thumb ? 210 : 480,
    scale = width / 768
  const names = [
    ['Chemiluminescence', 'Loading control', 'Total protein'],
    ['DNA'],
    ['DAPI', 'Tubulin', 'Actin', 'Puncta'],
    ['DAPI', 'CD3', 'PanCK', 'CD8', 'CD20', 'CD4', 'CD68', 'FOXP3', 'Ki67', 'PD-L1', 'SMA', 'CD31'],
    ['Transmitted light'],
    ['Red', 'Green', 'Blue'],
  ][fixture]
  let seed = 32601
  const rand = () => (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 4294967296
  const ceiling = fixture === 0 ? 4095 : 65535
  const ladder =
    fixture === 0 || fixture === 1
      ? [48, 83, 111, 159, 205, 241, 274, 296, 325, 349, 370, 390, 408, 423].map((y) => {
          const value =
            fixture === 0 ? 250 * (15 / 250) ** ((y - 48) / 375) : 10000 * (250 / 10000) ** ((y - 48) / 375)
          return [Math.round(value), y]
        })
      : undefined
  const depth = fixture === 2 && !thumb ? 15 : 1
  const planes = Array.from({ length: depth }, () => names.map(() => new Uint16Array(width * height)))
  const a = planes[0]
  const weights = new Float64Array(depth)
  function generate() {
    seed = 384
    function draw(
      cx: number,
      cy: number,
      rx: number,
      ry: number,
      angle: number,
      fn: (index: number, r: number, x: number, y: number) => void,
    ) {
      const r = Math.max(rx, ry),
        c = Math.cos(angle),
        s = Math.sin(angle)
      for (let j = Math.max(0, Math.floor((cy - r) * scale)); j < Math.min(height, (cy + r) * scale); j++) {
        for (let i = Math.max(0, Math.floor((cx - r) * scale)); i < Math.min(width, (cx + r) * scale); i++) {
          const x = i / scale - cx,
            y = j / scale - cy,
            u = (x * c + y * s) / rx,
            v = (y * c - x * s) / ry
          const d = Math.sqrt(u * u + v * v)
          if (d <= 1) fn(j * width + i, d, u, v)
        }
      }
    }
    function add(ch: number, i: number, f: number) {
      if (depth === 1) {
        a[ch][i] = clamp(a[ch][i] + f * ceiling, 0, ceiling)
        return
      }
      // Compute XY texture once. The axial envelope varies per object.
      for (let z = 0; z < depth; z++) {
        const pixels = planes[z][ch]
        pixels[i] = Math.min(ceiling, pixels[i] + f * weights[z])
      }
    }
    for (let i = 0; i < width * height; i++) {
      const x = i % width,
        y = i / width
      if (fixture < 2)
        a[0][i] =
          ceiling *
          (0.06 +
            rand() * 0.06 +
            0.02 * Math.sin(x * 0.034) +
            0.015 * Math.sin(y * 0.1) +
            0.015 * Math.cos((x - y) * 0.017))
      if (fixture === 0) {
        a[1][i] = a[0][i]
        a[2][i] = a[0][i]
      }
      if (fixture === 4) a[0][i] = ceiling * (0.89 + rand() * 0.08)
      if (fixture === 5) a.forEach((ch) => (ch[i] = (1 - rand() * 0.03) * ceiling))
    }
    if (fixture < 2) {
      for (let lane = 0; lane < 9; lane++) {
        const x = 67 + 79 * lane
        const bands =
          lane === 0
            ? ladder!.map((b) => b[1])
            : fixture === 0
              ? [100, 183, 295, 369]
              : [82 + rand() * 65, 166 + rand() * 130, 302 + rand() * 100]
        bands.forEach((y, j) => {
          const f =
            lane === 0
              ? 0.35 + rand() * 0.52
              : fixture === 0
                ? j === 1
                  ? 1.08 * Math.pow(0.77, lane - 1)
                  : j === 2
                    ? 0.48
                    : 0.12 + rand() * 0.1
                : 0.4 + rand() * 0.46
          const bw = lane === 0 ? 31 : 35 + rand() * 4,
            bh = (lane === 0 ? 6 : 11) + rand() * 5
          draw(x, y + Math.sin(lane) * 3, bw, bh * 1.9, rand() * 0.07 - 0.035, (i, _, u, v) => {
            const t = v * 1.9 + 0.16 * Math.cos(4 * u) + 0.05 * Math.sin(18 * u) + rand() * 0.1
            const signal = (0.94 + rand() * 0.12) * Math.exp(-1.8 * u ** 6 - 2 * t * t)
            add(0, i, f * signal)
            if (fixture === 0) {
              if (j === 2 || lane === 0) add(1, i, 0.48 * signal)
              add(2, i, 0.4 * signal)
            }
          })
        })
      }
    } else if (fixture === 4) {
      for (let k = 0; k < 6; k++) {
        const x = 145 + (k % 3) * 239,
          y = 122 + Math.floor(k / 3) * 237
        draw(x, y, 112, 112, 0, (i, r) => add(0, i, -0.24 * Math.exp(-((r - 0.95) ** 2) * 900) - 0.04 * r))
        for (let m = 0; m < 95 - k * 12; m++) {
          const t = rand() * 6.28,
            r = rand() ** 0.5 * 96,
            size = 2 + rand() * 9
          draw(x + Math.cos(t) * r, y + Math.sin(t) * r, size, size * 0.85, t, (i, d) =>
            add(0, i, -(0.72 + rand() * 0.17) * (1 - d ** 4)),
          )
        }
      }
    } else {
      const dense = fixture !== 2
      for (let k = 0; k < (dense ? 1450 : 44); k++) {
        const cx = rand() * 780,
          cy = rand() * 490,
          angle = rand() * Math.PI,
          r = (dense ? 6 : 25) * (0.66 + rand() * 0.9),
          z0 = (rand() - 0.5) * 9,
          focus = depth === 1 ? Math.exp(-(z0 ** 2) / 34) : 1
        if (depth > 1)
          for (let z = 0; z < depth; z++)
            weights[z] = ceiling * Math.exp(-((z0 - z + (depth - 1) / 2) ** 2) / 34)
        if (dense && Math.sin(cx * 0.029) + Math.sin(cy * 0.043) + 0.45 * Math.cos((cx + cy) * 0.058) < -1.03)
          continue
        if (fixture === 5) {
          draw(cx, cy, r * 3, r * 1.7, angle, (i, d) => {
            const f = (1 - d) * (0.8 + rand() * 0.3)
            add(0, i, -0.07 * f)
            add(1, i, -0.27 * f)
            add(2, i, -0.13 * f)
          })
          draw(cx, cy, r, r * 0.6, angle, (i, d) => {
            const f = (1 - d ** 4) * (0.64 + rand() * 0.34)
            add(0, i, -0.58 * f)
            add(1, i, -0.69 * f)
            add(2, i, -0.32 * f)
          })
          continue
        }
        const ch = dense ? 1 + Math.floor(rand() * 11) : 1
        draw(cx, cy, r * 1.22, r * 0.81, angle, (i, d, u, v) => {
          add(0, i, (0.23 + rand() * 0.65 + 0.08 * Math.sin(22 * (u + v))) * (1 - d ** 7) * focus)
        })
        draw(cx, cy, r * 3.4, r * 2, angle, (i, d, u, v) => {
          const membrane = Math.exp(-110 * (d - 0.64 - 0.06 * Math.sin(11 * u + 5 * v)) ** 2)
          const fibers = Math.sin(44 * v + Math.sin(6 * u) * 4 + Math.sin(v * 8 + u * 3)) ** 12
          const value = focus * (0.42 + rand() * 0.7)
          add(ch, i, value * (0.16 + membrane * 0.57 + fibers * 0.31) * (1 - d * d))
          if (!dense) {
            add(2, i, value * (membrane * 0.33 + fibers * 0.41) * (1 - d))
            if (rand() < 0.009) add(3, i, value * 0.98)
          }
        })
      }
    }
  }
  generate()
  const well = fixture === 4 ? { seeded: 100, radius: 0.47 } : undefined
  const wound =
    fixture === 4 && !thumb
      ? {
          width: 320,
          dt: 2,
          frames: Array.from({ length: 13 }, (_, t) => {
            const frame = new Uint16Array(320 * 210)
            for (let i = 0; i < frame.length; i++) {
              const gap = Math.abs((i % 320) - 160) < 60 - t * 4.5 + Math.sin(Math.floor(i / 320) * 0.06) * 3
              frame[i] = (0.52 + (rand() - 0.5) * (gap ? 0.025 : 0.4)) * ceiling
            }
            return frame
          }),
        }
      : undefined
  return {
    name,
    mode,
    width,
    height,
    names,
    planes,
    ceiling,
    sourceDtype: 'u16',
    fixture,
    ladder,
    well,
    wound,
    dna: fixture === 1,
    pixelSize: fixture === 2 || fixture === 3 ? 0.325 : undefined,
    engine: 'Synthetic · JS',
  }
}
