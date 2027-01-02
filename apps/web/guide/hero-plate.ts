/**
 * Live microscopy plate for the guide hero.
 *
 * A 12-bit field is synthesised once per Z plane into a Uint16Array and never written again. Display
 * controls only rebuild a 4096-entry lookup table. Counts and integrated density are re-summed from
 * the raw buffer after every change, so the "raw quant" delta on screen is measured, not asserted.
 * The instance mask is a small seeded watershed that runs on those same raw pixels.
 */

import { reducedMotion } from './motion'

export type PlateMode = 'split' | 'fluorescence' | 'mask' | 'zstack3d'
export type PlateLut = 'gray' | 'cyan' | 'viridis' | 'hilo'

export interface PlateIds {
  /** Element or id of the card that receives the plate. */
  root?: string | HTMLElement
  mode?: PlateMode
  lut?: PlateLut
  /** Play the opening sweep when the plate first renders. Default true. */
  intro?: boolean
}

export interface PlateTelemetry {
  mode: PlateMode
  lut: PlateLut
  /** One-based Z plane. */
  z: number
  nuclei: number
  rawIntegratedDensity: number
  /** Percent change of the raw integrated density against the same plane at load. */
  rawDeltaPct: number
  /** Percent change you would get by measuring the 8-bit display instead. */
  displayDeltaPct: number
  saturatedPixels: number
}

export interface PlateHandle {
  root: HTMLElement
  setMode(mode: PlateMode): void
  setLut(lut: PlateLut): void
  /** Display gain in percent, 40 to 220. */
  setBrightness(percent: number): void
  /** Display gamma, 0.4 to 2.2. */
  setGamma(gamma: number): void
  /** One-based Z plane, 1 to 24. */
  setZ(z: number): void
  toggleLoupe(on?: boolean): void
  replay(): void
  getTelemetry(): PlateTelemetry
  destroy(): void
}

/* ---------------------------------------------------------------- field synthesis */

const W = 640
const H = 400
const PLANES = 24
const FOCAL = 12
const CEILING = 4095
const PX_UM = 0.325
const LOUPE_ZOOM = 2.5
const SEED = 20260

interface Nucleus {
  x: number
  y: number
  /** Z centre, in planes. */
  z: number
  rx: number
  ry: number
  cos: number
  sin: number
  e2: number
  e3: number
  p2: number
  p3: number
  amp: number
  hue: number
}

export interface PlateObject {
  label: number
  area: number
  perimeter: number
  circularity: number
  sum: number
  mean: number
  peak: number
  saturated: number
  cx: number
  cy: number
  hue: number
  path: Path2D | null
}

interface Plane {
  raw: Uint16Array
  labels: Uint8Array
  objects: PlateObject[]
  rawBaseline: number
  displayBaseline: number
  saturated: number
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

// Instance colours follow the saturated, evenly spaced hues Pixelogy uses for label maps.
const HUES: ReadonlyArray<readonly [number, number, number]> = [
  [56, 189, 248],
  [244, 114, 182],
  [163, 230, 53],
  [251, 146, 60],
  [129, 140, 248],
  [45, 212, 191],
  [250, 204, 21],
  [232, 121, 249],
  [74, 222, 128],
  [248, 113, 113],
  [96, 165, 250],
  [217, 249, 157],
]
const rgb = (i: number, alpha: number) => {
  const [r, g, b] = HUES[i % HUES.length] ?? HUES[0]!
  return `rgba(${r}, ${g}, ${b}, ${alpha})`
}

export function synthesiseNuclei(): Nucleus[] {
  const rand = mulberry32(SEED)
  const nuclei: Nucleus[] = []
  const make = (x: number, y: number, r: number, z: number, angle: number): Nucleus => {
    const stretch = 1.06 + rand() * 0.26
    return {
      x,
      y,
      z,
      rx: r * stretch,
      ry: r / stretch,
      cos: Math.cos(angle),
      sin: Math.sin(angle),
      e2: (rand() - 0.5) * 0.09,
      e3: (rand() - 0.5) * 0.08,
      p2: rand() * Math.PI * 2,
      p3: rand() * Math.PI * 2,
      amp: 1350 + rand() * 1500,
      hue: (nuclei.length * 5) % HUES.length,
    }
  }
  const clear = (x: number, y: number, r: number) =>
    nuclei.every((n) => Math.hypot(n.x - x, n.y - y) > r + Math.max(n.rx, n.ry) + 9)
  const planeOf = () => FOCAL + (rand() + rand() - 1) * 7

  // Touching pairs first, while there is room for them.
  let tries = 0
  while (nuclei.length < 14 && tries < 4000) {
    tries += 1
    const r = 17 + rand() * 4
    const x = 46 + rand() * (W - 92)
    const y = 46 + rand() * (H - 92)
    const angle = rand() * Math.PI * 2
    if (!clear(x, y, r * 2.1)) continue
    const gap = r * 0.93
    const z = planeOf()
    const a = make(x - Math.cos(angle) * gap, y - Math.sin(angle) * gap, r, z, angle + Math.PI / 2)
    nuclei.push(a)
    const b = make(
      x + Math.cos(angle) * gap,
      y + Math.sin(angle) * gap,
      r * (0.9 + rand() * 0.12),
      z + (rand() - 0.5) * 2,
      angle + Math.PI / 2 + (rand() - 0.5) * 0.5,
    )
    b.amp = a.amp * (0.72 + rand() * 0.25)
    nuclei.push(b)
  }
  tries = 0
  while (nuclei.length < 46 && tries < 9000) {
    tries += 1
    const r = 15 + rand() * 7
    const x = 24 + rand() * (W - 48)
    const y = 24 + rand() * (H - 48)
    if (clear(x, y, r)) nuclei.push(make(x, y, r, planeOf(), rand() * Math.PI))
  }
  // Three over-exposed nuclei pass the 12-bit ceiling.
  // Singles only, one of them in the left half so the split view shows clipping on both sides.
  const singles = nuclei.slice(14)
  const hot = [singles.find((n) => n.x > 120 && n.x < 260), ...singles.filter((n) => n.x > W * 0.55).slice(3, 5)]
  hot.forEach((n, i) => {
    if (!n) return
    n.amp = 4480 + i * 130
    n.z = FOCAL + i - 1
  })
  return nuclei
}

/** Two octaves of value noise, used for chromatin texture. */
function textureField(): Float32Array {
  const rand = mulberry32(SEED + 7)
  const out = new Float32Array(W * H)
  for (const [cell, weight] of [
    [9, 0.62],
    [4, 0.38],
  ] as const) {
    const gw = Math.ceil(W / cell) + 2
    const gh = Math.ceil(H / cell) + 2
    const grid = new Float32Array(gw * gh)
    for (let i = 0; i < grid.length; i += 1) grid[i] = rand() * 2 - 1
    for (let y = 0; y < H; y += 1) {
      const gy = Math.floor(y / cell)
      let fy = y / cell - gy
      fy = fy * fy * (3 - 2 * fy)
      for (let x = 0; x < W; x += 1) {
        const gx = Math.floor(x / cell)
        let fx = x / cell - gx
        fx = fx * fx * (3 - 2 * fx)
        const k = gy * gw + gx
        const top = grid[k]! * (1 - fx) + grid[k + 1]! * fx
        const bottom = grid[k + gw]! * (1 - fx) + grid[k + gw + 1]! * fx
        out[y * W + x]! += weight * (top * (1 - fy) + bottom * fy)
      }
    }
  }
  return out
}

let normals: Float32Array | null = null

/** 32,768 standard normal draws, resampled for shot noise. */
function normalTable(): Float32Array {
  if (normals) return normals
  const rand = mulberry32(SEED + 3)
  normals = Float32Array.from(
    { length: 32768 },
    () => Math.sqrt(-2 * Math.log(rand() + 1e-9)) * Math.cos(Math.PI * 2 * rand()),
  )
  return normals
}

/** Renders one 12-bit plane. `z` is one-based. */
export function synthesisePlane(nuclei: Nucleus[], texture: Float32Array, z: number): Uint16Array {
  const body = new Float32Array(W * H)
  const glow = new Float32Array(W * H)
  for (const n of nuclei) {
    const dz = Math.abs(z - n.z)
    const reach = 7.5
    const s = Math.sqrt(Math.max(0.2, 1 - (dz / reach) ** 2))
    const blur = 0.75 + dz * 0.62
    const amp = n.amp / (1 + (dz / 6.2) ** 2.6)
    const size = (n.rx + n.ry) / 2
    const cp2 = Math.cos(n.p2)
    const sp2 = Math.sin(n.p2)
    const cp3 = Math.cos(n.p3)
    const sp3 = Math.sin(n.p3)
    const ext = Math.ceil(Math.max(n.rx, n.ry) * 1.15 + 30 + blur * 3)
    const x0 = Math.max(0, Math.floor(n.x - ext))
    const x1 = Math.min(W - 1, Math.ceil(n.x + ext))
    const y0 = Math.max(0, Math.floor(n.y - ext))
    const y1 = Math.min(H - 1, Math.ceil(n.y + ext))
    for (let y = y0; y <= y1; y += 1) {
      for (let x = x0; x <= x1; x += 1) {
        const dx = x - n.x
        const dy = y - n.y
        const u = (dx * n.cos + dy * n.sin) / n.rx
        const v = (dy * n.cos - dx * n.sin) / n.ry
        const radius = Math.sqrt(u * u + v * v)
        // Second and third angular harmonics by identity; a full atan2 per pixel is much slower.
        const c1 = radius > 0 ? u / radius : 1
        const s1 = radius > 0 ? v / radius : 0
        const c2 = c1 * c1 - s1 * s1
        const s2 = 2 * c1 * s1
        const c3 = c2 * c1 - s2 * s1
        const s3 = s2 * c1 + c2 * s1
        const rho = radius / (1 + n.e2 * (c2 * cp2 - s2 * sp2) + n.e3 * (c3 * cp3 - s3 * sp3))
        const inside = (s - rho) * size
        const k = y * W + x
        const q = inside / blur
        const edge = q > 9 ? 1 : q < -6 ? 0 : 1 / (1 + Math.exp(-q))
        if (edge > 0.004) {
          const dome = 0.7 + 0.3 * Math.sqrt(Math.max(0, 1 - (rho / s) ** 2))
          const grain = 1 + (0.2 * texture[k]!) / (1 + dz * 0.35)
          const value = amp * edge * dome * grain
          if (value > body[k]!) body[k] = value
        }
        if (inside < 2) {
          const out = Math.max(0, -inside)
          // Scattered light, plus the faint cytoplasmic rim just outside the nucleus.
          const rim = Math.abs(out - 8) < 9 ? Math.exp(-(((out - 8) / 3.2) ** 2)) / (1 + dz * 0.5) : 0
          glow[k]! += n.amp * (0.045 * Math.exp(-out / 13) + 0.04 * rim)
        }
      }
    }
  }

  const rand = mulberry32(SEED + 101 * z)
  const normal = normalTable()
  const raw = new Uint16Array(W * H)
  for (let y = 0; y < H; y += 1) {
    for (let x = 0; x < W; x += 1) {
      const k = y * W + x
      const light = 150 + 26 * Math.cos((x - W * 0.45) / 300) * Math.cos((y - H * 0.5) / 240)
      const signal = light + body[k]! + glow[k]!
      const gauss = normal[(rand() * normal.length) | 0]!
      const value = signal + gauss * Math.sqrt(signal * 2.1 + 150)
      raw[k] = value <= 0 ? 0 : value >= CEILING ? CEILING : Math.round(value)
    }
  }
  return raw
}

/* ---------------------------------------------------------------- seeded watershed */

function boxBlur(src: Float32Array, radius: number): Float32Array {
  const tmp = new Float32Array(src.length)
  const out = new Float32Array(src.length)
  const size = radius * 2 + 1
  for (let y = 0; y < H; y += 1) {
    let sum = 0
    for (let i = -radius; i <= radius; i += 1) sum += src[y * W + Math.min(W - 1, Math.max(0, i))]!
    for (let x = 0; x < W; x += 1) {
      tmp[y * W + x] = sum / size
      sum += src[y * W + Math.min(W - 1, x + radius + 1)]! - src[y * W + Math.max(0, x - radius)]!
    }
  }
  for (let x = 0; x < W; x += 1) {
    let sum = 0
    for (let i = -radius; i <= radius; i += 1) sum += tmp[Math.min(H - 1, Math.max(0, i)) * W + x]!
    for (let y = 0; y < H; y += 1) {
      out[y * W + x] = sum / size
      sum += tmp[Math.min(H - 1, y + radius + 1) * W + x]! - tmp[Math.max(0, y - radius) * W + x]!
    }
  }
  return out
}

const THRESHOLD = 640
const MIN_AREA = 190

/** Returns a label map (0 is background) computed from raw intensities only. */
export function segmentPlane(raw: Uint16Array): { labels: Uint8Array; count: number } {
  const smooth = boxBlur(boxBlur(Float32Array.from(raw), 2), 1)
  const dist = new Float32Array(W * H)
  for (let k = 0; k < dist.length; k += 1) {
    const x = k % W
    const border = x === 0 || x === W - 1 || k < W || k >= W * (H - 1)
    dist[k] = smooth[k]! > THRESHOLD ? (border ? 1 : 1e6) : 0
  }
  const D = Math.SQRT2
  for (let y = 1; y < H - 1; y += 1) {
    for (let x = 1; x < W - 1; x += 1) {
      const k = y * W + x
      if (dist[k] === 0) continue
      dist[k] = Math.min(dist[k]!, dist[k - 1]! + 1, dist[k - W]! + 1, dist[k - W - 1]! + D, dist[k - W + 1]! + D)
    }
  }
  for (let y = H - 2; y > 0; y -= 1) {
    for (let x = W - 2; x > 0; x -= 1) {
      const k = y * W + x
      if (dist[k] === 0) continue
      dist[k] = Math.min(dist[k]!, dist[k + 1]! + 1, dist[k + W]! + 1, dist[k + W + 1]! + D, dist[k + W - 1]! + D)
    }
  }
  const depth = boxBlur(dist, 1)

  // Seeds: regional peaks of the distance map, merged unless a real neck separates them.
  const peaks: Array<{ x: number; y: number; d: number }> = []
  for (let y = 2; y < H - 2; y += 1) {
    for (let x = 2; x < W - 2; x += 1) {
      const d = depth[y * W + x]!
      if (d < 5) continue
      let top = true
      for (let j = -5; j <= 5 && top; j += 1) {
        for (let i = -5; i <= 5; i += 1) {
          const yy = y + j
          const xx = x + i
          if (yy < 0 || xx < 0 || yy >= H || xx >= W) continue
          if (depth[yy * W + xx]! > d) {
            top = false
            break
          }
        }
      }
      if (top) peaks.push({ x, y, d })
    }
  }
  peaks.sort((a, b) => b.d - a.d)
  const seeds: typeof peaks = []
  for (const p of peaks) {
    const merged = seeds.some((q) => {
      const length = Math.hypot(p.x - q.x, p.y - q.y)
      if (length > 46) return false
      let neck = Infinity
      for (let t = 0; t <= length; t += 1) {
        const x = Math.round(q.x + ((p.x - q.x) * t) / (length || 1))
        const y = Math.round(q.y + ((p.y - q.y) * t) / (length || 1))
        neck = Math.min(neck, depth[y * W + x]!)
      }
      return neck > p.d * 0.84
    })
    if (!merged && seeds.length < 250) seeds.push(p)
  }

  // Flood from the deepest level outwards, one bucket per quarter pixel of distance.
  const labels = new Uint8Array(W * H)
  const buckets: number[][] = []
  const level = (k: number) => Math.floor(depth[k]! * 4)
  const push = (k: number, cap: number) => {
    const b = Math.min(cap, level(k))
    ;(buckets[b] ??= []).push(k)
  }
  let max = 0
  seeds.forEach((s, i) => {
    const k = s.y * W + s.x
    labels[k] = i + 1
    max = Math.max(max, level(k))
    push(k, 1e6)
  })
  for (let b = max; b >= 0; b -= 1) {
    const queue = buckets[b]
    if (!queue) continue
    for (let head = 0; head < queue.length; head += 1) {
      const k = queue[head]!
      const x = k % W
      for (const n of [x > 0 ? k - 1 : -1, x < W - 1 ? k + 1 : -1, k - W, k + W]) {
        if (n < 0 || n >= labels.length || labels[n] !== 0 || smooth[n]! <= THRESHOLD) continue
        labels[n] = labels[k]!
        push(n, b)
      }
    }
  }

  const area = new Uint32Array(256)
  for (const l of labels) area[l]! += 1
  const remap = new Uint8Array(256)
  let count = 0
  for (let l = 1; l < 256; l += 1) if (area[l]! >= MIN_AREA) remap[l] = ++count
  for (let k = 0; k < labels.length; k += 1) labels[k] = remap[labels[k]!]!
  return { labels, count }
}

/** Walks the pixel edges of one label and returns a lightly smoothed closed outline. */
function outline(labels: Uint8Array, label: number, start: number): Array<[number, number]> {
  const is = (x: number, y: number) => x >= 0 && y >= 0 && x < W && y < H && labels[y * W + x] === label
  const sx = start % W
  const sy = Math.floor(start / W)
  const pts: Array<[number, number]> = []
  let x = sx
  let y = sy
  let dir = 0
  do {
    pts.push([x, y])
    if (dir === 0) x += 1
    else if (dir === 1) y += 1
    else if (dir === 2) x -= 1
    else y -= 1
    const left = dir === 0 ? is(x, y - 1) : dir === 1 ? is(x, y) : dir === 2 ? is(x - 1, y) : is(x - 1, y - 1)
    const right = dir === 0 ? is(x, y) : dir === 1 ? is(x - 1, y) : dir === 2 ? is(x - 1, y - 1) : is(x, y - 1)
    if (left) dir = (dir + 3) % 4
    else if (!right) dir = (dir + 1) % 4
  } while ((x !== sx || y !== sy || dir !== 0) && pts.length < 4000)

  const n = pts.length
  const reach = 3
  return pts.map((_, i) => {
    let px = 0
    let py = 0
    for (let j = -reach; j <= reach; j += 1) {
      const p = pts[(i + j + n) % n]!
      px += p[0]
      py += p[1]
    }
    return [px / (reach * 2 + 1), py / (reach * 2 + 1)] as [number, number]
  })
}

export function measureObjects(
  raw: Uint16Array,
  labels: Uint8Array,
  count: number,
  nuclei: Nucleus[],
): PlateObject[] {
  const first = new Int32Array(count + 1).fill(-1)
  const objects: PlateObject[] = Array.from({ length: count }, (_, i) => ({
    label: i + 1,
    area: 0,
    perimeter: 0,
    circularity: 0,
    sum: 0,
    mean: 0,
    peak: 0,
    saturated: 0,
    cx: 0,
    cy: 0,
    hue: 0,
    path: null,
  }))
  for (let k = 0; k < labels.length; k += 1) {
    const l = labels[k]!
    if (l === 0) continue
    const o = objects[l - 1]!
    if (first[l] === -1) first[l] = k
    const v = raw[k]!
    o.area += 1
    o.sum += v
    o.cx += k % W
    o.cy += Math.floor(k / W)
    if (v > o.peak) o.peak = v
    if (v >= CEILING) o.saturated += 1
  }
  for (const o of objects) {
    o.cx /= o.area
    o.cy /= o.area
    o.mean = o.sum / o.area
    const pts = outline(labels, o.label, first[o.label]!)
    pts.forEach((p, i) => {
      const q = pts[(i + 1) % pts.length]!
      o.perimeter += Math.hypot(q[0] - p[0], q[1] - p[1])
    })
    o.circularity = Math.min(1, (4 * Math.PI * o.area) / o.perimeter ** 2)
    let best = Infinity
    for (const n of nuclei) {
      const d = Math.hypot(n.x - o.cx, n.y - o.cy)
      if (d < best) {
        best = d
        o.hue = n.hue
      }
    }
    if (typeof Path2D !== 'undefined') {
      o.path = new Path2D()
      pts.forEach((p, i) => (i === 0 ? o.path!.moveTo(p[0], p[1]) : o.path!.lineTo(p[0], p[1])))
      o.path.closePath()
    }
  }
  return objects
}

/* ---------------------------------------------------------------- display only */

const WINDOW_LO = 110
const WINDOW_HI = 3600
const STOPS: Record<Exclude<PlateLut, 'hilo'>, ReadonlyArray<readonly [number, number, number]>> = {
  gray: [
    [0, 0, 0],
    [255, 255, 255],
  ],
  cyan: [
    [0, 0, 0],
    [6, 78, 112],
    [56, 189, 248],
    [224, 247, 255],
  ],
  viridis: [
    [68, 1, 84],
    [71, 44, 122],
    [59, 81, 139],
    [44, 113, 142],
    [33, 144, 141],
    [39, 173, 129],
    [92, 200, 99],
    [170, 220, 50],
    [253, 231, 37],
  ],
}

/** Screen grey level (0 to 255) for each raw value, under the current display settings. */
function displayCurve(brightness: number, gamma: number): Uint8Array {
  const out = new Uint8Array(CEILING + 1)
  for (let v = 0; v <= CEILING; v += 1) {
    const t = Math.min(1, Math.max(0, ((v - WINDOW_LO) / (WINDOW_HI - WINDOW_LO)) * (brightness / 100)))
    out[v] = Math.round(255 * t ** gamma)
  }
  return out
}

function colourTable(curve: Uint8Array, lut: PlateLut): Uint32Array {
  const ramp = new Uint32Array(256)
  const stops = STOPS[lut === 'hilo' ? 'gray' : lut]
  for (let i = 0; i < 256; i += 1) {
    const at = (i / 255) * (stops.length - 1)
    const k = Math.min(stops.length - 2, Math.floor(at))
    const f = at - k
    const a = stops[k]!
    const b = stops[k + 1]!
    const c = (n: 0 | 1 | 2) => Math.round(a[n] + (b[n] - a[n]) * f)
    ramp[i] = ((255 << 24) | (c(2) << 16) | (c(1) << 8) | c(0)) >>> 0
  }
  const out = new Uint32Array(CEILING + 1)
  for (let v = 0; v <= CEILING; v += 1) out[v] = ramp[curve[v]!]!
  if (lut === 'hilo') {
    out[CEILING] = 0xffff00ff // magenta: at the detector ceiling
    out[0] = 0xffff0000 // blue: at the detector floor
  }
  return out
}

/* ---------------------------------------------------------------- markup */

const MODES: ReadonlyArray<readonly [PlateMode, string]> = [
  ['split', 'Split'],
  ['fluorescence', 'Fluorescence'],
  ['mask', 'Mask'],
  ['zstack3d', 'Z-stack'],
]
const LUTS: ReadonlyArray<readonly [PlateLut, string]> = [
  ['gray', 'Gray'],
  ['cyan', 'Cyan'],
  ['viridis', 'Viridis'],
  ['hilo', 'HiLo'],
]

const TEMPLATE = `
<div class="plate-toolbar">
  <div class="segmented" role="group" aria-label="Plate view">${MODES.map(
    ([id, label]) => `<button type="button" data-plate-mode="${id}" aria-pressed="false">${label}</button>`,
  ).join('')}</div>
  <div class="segmented" role="group" aria-label="Display lookup table">${LUTS.map(
    ([id, label]) => `<button type="button" data-plate-lut="${id}" aria-pressed="false">${label}</button>`,
  ).join('')}</div>
</div>
<div class="plate-stage" data-plate="stage">
  <canvas class="plate-canvas" data-plate="canvas" tabindex="0" role="img"></canvas>
  <span class="plate-tag plate-tag-start" data-plate="tag-start">Raw channel</span>
  <span class="plate-tag plate-tag-end" data-plate="tag-end">Instance mask</span>
  <button type="button" class="plate-divider" data-plate="divider" role="slider" aria-label="Raw and mask divider" aria-valuemin="0" aria-valuemax="100"></button>
  <div class="plate-loupe" data-plate="loupe" aria-hidden="true" hidden><canvas></canvas></div>
  <div class="plate-hud" data-plate="hud" hidden></div>
  <div class="plate-scale" data-plate="scale" aria-hidden="true"><i></i><span>20 µm</span></div>
</div>
<div class="plate-controls">
  <label class="plate-slider" data-plate="z-row" hidden><span>Z plane</span><input class="param-range" type="range" data-plate="z" min="1" max="${PLANES}" step="1" /><output data-plate="z-out"></output></label>
  <label class="plate-slider"><span>Brightness</span><input class="param-range" type="range" data-plate="brightness" min="40" max="220" step="2" /><output data-plate="brightness-out"></output></label>
  <label class="plate-slider"><span>Gamma</span><input class="param-range" type="range" data-plate="gamma" min="0.4" max="2.2" step="0.05" /><output data-plate="gamma-out"></output></label>
  <div class="plate-actions">
    <button type="button" class="plate-btn" data-plate="loupe-toggle" aria-pressed="false" aria-keyshortcuts="L">2.5× loupe <kbd>L</kbd></button>
    <button type="button" class="plate-btn" data-plate="reset">Reset display</button>
    <button type="button" class="plate-btn" data-plate="replay">Replay ↻</button>
  </div>
</div>
<dl class="plate-telemetry">
  <div><dt>Nuclei</dt><dd data-plate="t-count"></dd></div>
  <div><dt>Raw integrated density</dt><dd data-plate="t-density"></dd></div>
  <div class="is-ok" data-plate="t-raw-cell"><dt>Δ Raw Quant</dt><dd data-plate="t-raw"></dd></div>
  <div data-plate="t-screen-cell"><dt>Δ if read off the screen</dt><dd data-plate="t-screen"></dd></div>
  <div data-plate="t-clip-cell"><dt>Pixels at 4095</dt><dd data-plate="t-clip"></dd></div>
</dl>
<p class="plate-note">Simulated 12-bit field. The mask is a seeded watershed computed in this page from the raw buffer.</p>
<p class="sr-only" data-plate="live" aria-live="polite"></p>`

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))
const signed = (v: number, digits: number) => {
  const text = Math.abs(v).toFixed(digits)
  return Number(text) === 0 ? `${text}%` : `${v > 0 ? '+' : '−'}${text}%`
}

function resolveRoot(target?: string | HTMLElement | PlateIds): HTMLElement | null {
  const ref =
    typeof target === 'string' || target instanceof HTMLElement ? target : (target?.root ?? undefined)
  if (ref instanceof HTMLElement) return ref
  if (typeof ref === 'string') return document.getElementById(ref.replace(/^#/, ''))
  return document.querySelector<HTMLElement>('#hero-plate, .hero-plate-card')
}

/**
 * Builds the plate inside an empty `.hero-plate-card` (or `#hero-plate`). Existing children are
 * kept and the plate is appended after them, so the host page can supply its own title row.
 */
export function initHeroPlate(rootOrIds?: string | HTMLElement | PlateIds): PlateHandle | null {
  const host = resolveRoot(rootOrIds)
  if (!host || host.dataset.plateReady === '1') return null
  const options: PlateIds =
    typeof rootOrIds === 'object' && !(rootOrIds instanceof HTMLElement) ? rootOrIds : {}

  const probe = document.createElement('canvas').getContext('2d')
  if (!probe) return null
  const root: HTMLElement = host
  root.dataset.plateReady = '1'
  root.classList.add('hero-plate-card')
  const holder = document.createElement('div')
  holder.className = 'plate'
  holder.innerHTML = TEMPLATE
  root.appendChild(holder)

  const part = <T extends HTMLElement>(name: string) =>
    holder.querySelector<T>(`[data-plate="${name}"]`) as T
  const stage = part<HTMLDivElement>('stage')
  const canvas = part<HTMLCanvasElement>('canvas')
  const ctx = canvas.getContext('2d') as CanvasRenderingContext2D
  const divider = part<HTMLButtonElement>('divider')
  const loupe = part<HTMLDivElement>('loupe')
  const loupeCanvas = loupe.querySelector('canvas') as HTMLCanvasElement
  const loupeCtx = loupeCanvas.getContext('2d') as CanvasRenderingContext2D
  const hud = part<HTMLDivElement>('hud')
  const brightnessInput = part<HTMLInputElement>('brightness')
  const gammaInput = part<HTMLInputElement>('gamma')
  const zInput = part<HTMLInputElement>('z')
  const live = part<HTMLParagraphElement>('live')

  const nuclei = synthesiseNuclei()
  const texture = textureField()
  const baseCurve = displayCurve(100, 1)
  const planes = new Map<number, Plane>()

  const sumThrough = (plane: Plane, curve?: Uint8Array) => {
    let sum = 0
    const { raw, labels } = plane
    for (let k = 0; k < raw.length; k += 1) {
      if (labels[k] !== 0) sum += curve ? curve[raw[k]!]! : raw[k]!
    }
    return sum
  }

  const planeAt = (z: number): Plane => {
    const cached = planes.get(z)
    if (cached) return cached
    const raw = synthesisePlane(nuclei, texture, z)
    const { labels, count } = segmentPlane(raw)
    const plane: Plane = {
      raw,
      labels,
      objects: measureObjects(raw, labels, count, nuclei),
      rawBaseline: 0,
      displayBaseline: 0,
      saturated: 0,
    }
    for (const v of raw) if (v >= CEILING) plane.saturated += 1
    plane.rawBaseline = sumThrough(plane)
    plane.displayBaseline = sumThrough(plane, baseCurve)
    planes.set(z, plane)
    return plane
  }

  let mode: PlateMode = options.mode ?? 'split'
  let lut: PlateLut = options.lut ?? 'gray'
  let brightness = 100
  let gamma = 1
  let z = FOCAL
  let split = 0.5
  let loupeOn = false
  let pointer = { x: W * 0.62, y: H * 0.46 }
  let hover = 0
  let curve = baseCurve
  let telemetry: PlateTelemetry | null = null

  const field = document.createElement('canvas')
  field.width = W
  field.height = H
  const fieldCtx = field.getContext('2d') as CanvasRenderingContext2D
  const image = fieldCtx.createImageData(W, H)
  const pixels = new Uint32Array(image.data.buffer)

  const activeZ = () => (mode === 'zstack3d' ? z : FOCAL)

  function paintField(): void {
    const { raw } = planeAt(activeZ())
    const table = colourTable(curve, lut)
    for (let k = 0; k < raw.length; k += 1) pixels[k] = table[raw[k]!]!
    fieldCtx.putImageData(image, 0, 0)
  }

  function drawObjects(c: CanvasRenderingContext2D, scale: number, fill: number, stroke: number): void {
    for (const o of planeAt(activeZ()).objects) {
      if (!o.path) continue
      const focused = o.label === hover
      // Hover adds an outline only where there is no fill, so raw pixels are never tinted.
      if (fill > 0) {
        c.fillStyle = rgb(o.hue, focused ? fill + 0.16 : fill)
        c.fill(o.path)
      }
      if (stroke > 0 || focused) {
        c.strokeStyle = focused ? '#ffffff' : rgb(o.hue, 0.95)
        c.lineWidth = (focused ? 2.2 : stroke) / scale
        c.stroke(o.path)
      }
    }
  }

  /** Draws the scene in field coordinates; the caller sets the transform. */
  function drawScene(c: CanvasRenderingContext2D, scale: number, smooth: boolean): void {
    c.imageSmoothingEnabled = smooth
    c.imageSmoothingQuality = 'high'
    c.drawImage(field, 0, 0)
    c.lineJoin = 'round'
    if (mode === 'mask') {
      c.fillStyle = 'rgba(9, 9, 11, 0.62)'
      c.fillRect(0, 0, W, H)
      drawObjects(c, scale, 0.58, 1.5)
    } else if (mode === 'split') {
      c.save()
      c.beginPath()
      c.rect(split * W, 0, W, H)
      c.clip()
      // HiLo must stay readable through the overlay, so only outlines are drawn.
      drawObjects(c, scale, lut === 'hilo' ? 0 : 0.3, 1.6)
      c.restore()
    } else if (mode === 'zstack3d') {
      drawObjects(c, scale, 0, 1.3)
    } else {
      drawObjects(c, scale, 0, 0)
    }
  }

  /** Side view of the stack: where each nucleus sits in Z, and the plane on screen. */
  function drawSideView(width: number, height: number): void {
    const w = Math.min(230, width * 0.42)
    const h = Math.round(w * 0.34)
    const pad = 12
    const x = pad
    const y = height - h - pad
    ctx.save()
    ctx.beginPath()
    ctx.roundRect(x, y, w, h, 5)
    ctx.fillStyle = 'rgba(9, 9, 11, 0.86)'
    ctx.fill()
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.18)'
    ctx.lineWidth = 1
    ctx.stroke()
    ctx.clip()
    const sx = w / W
    const sz = (h - 10) / (PLANES - 1)
    for (const n of nuclei) {
      const near = Math.abs(n.z - z) < 4
      ctx.beginPath()
      ctx.ellipse(x + n.x * sx, y + 5 + (n.z - 1) * sz, n.rx * sx, 3.4 * sz, 0, 0, Math.PI * 2)
      ctx.fillStyle = rgb(n.hue, near ? 0.75 : 0.22)
      ctx.fill()
    }
    const line = y + 5 + (z - 1) * sz
    ctx.strokeStyle = '#38bdf8'
    ctx.lineWidth = 1.5
    ctx.beginPath()
    ctx.moveTo(x, line)
    ctx.lineTo(x + w, line)
    ctx.stroke()
    ctx.restore()
  }

  function draw(): void {
    const width = stage.clientWidth
    const height = stage.clientHeight
    if (width === 0 || height === 0) return
    const dpr = clamp(window.devicePixelRatio || 1, 1, 3)
    const bw = Math.round(width * dpr)
    const bh = Math.round(height * dpr)
    if (canvas.width !== bw || canvas.height !== bh) {
      canvas.width = bw
      canvas.height = bh
    }
    const scale = width / W
    ctx.setTransform(dpr * scale, 0, 0, (dpr * height) / H, 0, 0)
    drawScene(ctx, scale, true)
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    if (mode === 'zstack3d') drawSideView(width, height)
    if (loupeOn) drawLoupe(width, height, dpr)
  }

  function drawLoupe(width: number, height: number, dpr: number): void {
    const size = loupe.clientWidth || 168
    const side = Math.round(size * dpr)
    if (loupeCanvas.width !== side) {
      loupeCanvas.width = side
      loupeCanvas.height = side
    }
    const scale = (width / W) * LOUPE_ZOOM
    loupeCtx.setTransform(1, 0, 0, 1, 0, 0)
    loupeCtx.fillStyle = '#09090b'
    loupeCtx.fillRect(0, 0, side, side)
    loupeCtx.setTransform(
      dpr * scale,
      0,
      0,
      dpr * scale,
      (size / 2 - pointer.x * scale) * dpr,
      (size / 2 - pointer.y * scale) * dpr,
    )
    drawScene(loupeCtx, scale, false)
    loupe.style.left = `${(pointer.x / W) * width}px`
    loupe.style.top = `${(pointer.y / H) * height}px`
  }

  let frame = 0
  let repaint = true
  const queue = (pixelsChanged = false) => {
    repaint ||= pixelsChanged
    if (frame) return
    frame = requestAnimationFrame(() => {
      frame = 0
      if (repaint) {
        paintField()
        repaint = false
      }
      draw()
    })
  }

  const number = new Intl.NumberFormat('en-US')
  let announce = 0
  function measure(): PlateTelemetry {
    const plane = planeAt(activeZ())
    const raw = sumThrough(plane)
    const screen = sumThrough(plane, curve)
    telemetry = {
      mode,
      lut,
      z: activeZ(),
      nuclei: plane.objects.length,
      rawIntegratedDensity: raw,
      rawDeltaPct: plane.rawBaseline ? ((raw - plane.rawBaseline) / plane.rawBaseline) * 100 : 0,
      displayDeltaPct: plane.displayBaseline
        ? ((screen - plane.displayBaseline) / plane.displayBaseline) * 100
        : 0,
      saturatedPixels: plane.saturated,
    }
    part('t-count').textContent = String(telemetry.nuclei)
    part('t-density').textContent = number.format(raw)
    part('t-raw').textContent = signed(telemetry.rawDeltaPct, 2)
    part('t-raw-cell').classList.toggle('is-ok', telemetry.rawDeltaPct === 0)
    part('t-screen').textContent = signed(telemetry.displayDeltaPct, 1)
    part('t-screen-cell').classList.toggle('is-warn', Math.abs(telemetry.displayDeltaPct) >= 0.05)
    part('t-clip').textContent = number.format(plane.saturated)
    part('t-clip-cell').classList.toggle('is-clip', lut === 'hilo' && plane.saturated > 0)
    window.clearTimeout(announce)
    const t = telemetry
    announce = window.setTimeout(() => {
      live.textContent = `${t.nuclei} nuclei. Raw quantification change ${signed(t.rawDeltaPct, 2)}. Screen reading change ${signed(t.displayDeltaPct, 1)}.`
    }, 700)
    return telemetry
  }

  function syncControls(): void {
    holder.dataset.mode = mode
    holder.dataset.lut = lut
    for (const [attr, value] of [
      ['plateMode', mode],
      ['plateLut', lut],
    ] as const) {
      const name = attr === 'plateMode' ? 'data-plate-mode' : 'data-plate-lut'
      holder.querySelectorAll<HTMLButtonElement>(`[${name}]`).forEach((b) => {
        const on = String(b.dataset[attr] === value)
        if (b.getAttribute('aria-pressed') !== on) b.setAttribute('aria-pressed', on)
      })
    }
    const range = (input: HTMLInputElement, value: number, text: string) => {
      input.value = String(value)
      input.style.setProperty(
        '--fill',
        String((value - Number(input.min)) / (Number(input.max) - Number(input.min))),
      )
      input.setAttribute('aria-valuetext', text)
      part(`${input.dataset.plate}-out`).textContent = text
    }
    range(brightnessInput, brightness, `${brightness}%`)
    range(gammaInput, gamma, gamma.toFixed(2))
    range(zInput, z, `${z} / ${PLANES}`)
    part('z-row').hidden = mode !== 'zstack3d'
    part('tag-start').hidden = mode !== 'split'
    part('tag-end').hidden = mode !== 'split'
    part('scale').classList.toggle('is-end', mode === 'zstack3d')
    divider.hidden = mode !== 'split'
    placeDivider()
    loupe.hidden = !loupeOn
    part('loupe-toggle').setAttribute('aria-pressed', String(loupeOn))
    canvas.setAttribute(
      'aria-label',
      `Simulated nuclei field, ${MODES.find(([id]) => id === mode)?.[1] ?? mode} view, ${lut} display. Press L for the loupe.`,
    )
  }

  function placeDivider(): void {
    divider.style.left = `${split * 100}%`
    const percent = Math.round(split * 100)
    divider.setAttribute('aria-valuenow', String(percent))
    divider.setAttribute('aria-valuetext', `Raw channel ${percent}%, mask ${100 - percent}%`)
    part('tag-start').classList.toggle('is-covered', split < 0.2)
    part('tag-end').classList.toggle('is-covered', split > 0.78)
  }

  function change(pixelsChanged: boolean): void {
    syncControls()
    measure()
    queue(pixelsChanged)
  }

  /* hover and HUD */

  function hideHud(): void {
    hud.hidden = true
    if (hover !== 0) {
      hover = 0
      queue()
    }
  }

  function inspect(announce = false): void {
    const plane = planeAt(activeZ())
    const k = Math.floor(pointer.y) * W + Math.floor(pointer.x)
    const label = plane.labels[k] ?? 0
    const o = label ? plane.objects[label - 1] : undefined
    if (hover !== label) {
      hover = label
      queue()
    }
    if (!o) {
      hud.hidden = true
      if (announce) {
        live.textContent = `Loupe at x ${Math.round(pointer.x)}, y ${Math.round(pointer.y)}: background.`
      }
      return
    }
    const areaUm2 = (o.area * PX_UM * PX_UM).toFixed(1)
    const circ = o.circularity.toFixed(2)
    const rawMean = number.format(Math.round(o.mean))
    const peak = number.format(o.peak)
    hud.innerHTML =
      `<strong>Nucleus ${o.label}</strong><dl>` +
      `<div><dt>Area</dt><dd>${areaUm2} µm²</dd></div>` +
      `<div><dt>Circularity</dt><dd>${circ}</dd></div>` +
      `<div><dt>Raw mean</dt><dd>${rawMean}</dd></div>` +
      `<div><dt>Peak</dt><dd>${peak}</dd></div></dl>` +
      (o.saturated > 0
        ? `<p class="is-clip">${number.format(o.saturated)} px saturated</p>`
        : '<p class="is-ok">No saturated pixels</p>')
    hud.hidden = false
    if (announce) {
      live.textContent = `Nucleus ${o.label}: area ${areaUm2} µm², circularity ${circ}, raw mean ${rawMean}, peak ${peak}, ${
        o.saturated > 0 ? `${number.format(o.saturated)} saturated pixels` : 'no saturated pixels'
      }.`
    }
    const width = stage.clientWidth
    const height = stage.clientHeight
    const gap = loupeOn ? (loupe.clientWidth || 168) / 2 + 10 : 18
    const px = (pointer.x / W) * width
    const py = (pointer.y / H) * height
    const onRight = px + gap + hud.offsetWidth + 8 <= width
    const left = onRight ? px + gap : px - gap - hud.offsetWidth
    hud.style.left = `${clamp(left, 8, Math.max(8, width - hud.offsetWidth - 8))}px`
    hud.style.top = `${clamp(py - hud.offsetHeight / 2, 8, Math.max(8, height - hud.offsetHeight - 8))}px`
  }

  const moveTo = (event: PointerEvent) => {
    const box = canvas.getBoundingClientRect()
    pointer = {
      x: clamp(((event.clientX - box.left) / box.width) * W, 0, W - 1),
      y: clamp(((event.clientY - box.top) / box.height) * H, 0, H - 1),
    }
    inspect()
    if (loupeOn) queue()
  }

  /* opening sweep */

  let sweep = 0
  const stopSweep = () => {
    if (sweep) cancelAnimationFrame(sweep)
    sweep = 0
  }
  function replay(): void {
    stopSweep()
    mode = 'split'
    hideHud()
    if (reducedMotion()) {
      split = 0.5
      change(true)
      return
    }
    split = 1
    change(true)
    const started = performance.now()
    const step = (now: number) => {
      const t = clamp((now - started) / 1500, 0, 1)
      // Travel to 12%, then settle on the middle, so both halves are shown once.
      split = t < 0.68 ? 1 - 0.88 * ease(t / 0.68) : 0.12 + 0.38 * ease((t - 0.68) / 0.32)
      placeDivider()
      queue()
      sweep = t < 1 ? requestAnimationFrame(step) : 0
    }
    sweep = requestAnimationFrame(step)
  }
  const ease = (t: number) => (t < 0.5 ? 2 * t * t : 1 - (2 - 2 * t) ** 2 / 2)

  const setSplit = (value: number) => {
    stopSweep()
    split = clamp(value, 0, 1)
    placeDivider()
    queue()
  }

  const toggleLoupe = (on = !loupeOn) => {
    loupeOn = on
    syncControls()
    if (on) inspect()
    else hideHud()
    queue()
  }

  /* events */

  const abort = new AbortController()
  const on = <K extends keyof HTMLElementEventMap>(
    el: HTMLElement,
    type: K,
    fn: (event: HTMLElementEventMap[K]) => void,
  ) => el.addEventListener(type, fn, { signal: abort.signal })

  on(holder, 'click', (event) => {
    const button = (event.target as HTMLElement).closest('button')
    if (!button) return
    if (button.dataset.plateMode) handle.setMode(button.dataset.plateMode as PlateMode)
    else if (button.dataset.plateLut) handle.setLut(button.dataset.plateLut as PlateLut)
    else if (button.dataset.plate === 'loupe-toggle') toggleLoupe()
    else if (button.dataset.plate === 'replay') replay()
    else if (button.dataset.plate === 'reset') {
      brightness = 100
      gamma = 1
      curve = baseCurve
      change(true)
    }
  })
  on(brightnessInput, 'input', () => handle.setBrightness(Number(brightnessInput.value)))
  on(gammaInput, 'input', () => handle.setGamma(Number(gammaInput.value)))
  on(zInput, 'input', () => handle.setZ(Number(zInput.value)))

  on(canvas, 'pointermove', moveTo)
  on(canvas, 'pointerdown', moveTo)
  on(canvas, 'pointerleave', () => {
    if (!loupeOn) hideHud()
  })

  on(divider, 'pointerdown', (event) => {
    event.preventDefault()
    divider.focus({ preventScroll: true })
    divider.setPointerCapture(event.pointerId)
    hideHud()
  })
  on(divider, 'pointermove', (event) => {
    if (!divider.hasPointerCapture(event.pointerId)) return
    const box = canvas.getBoundingClientRect()
    setSplit((event.clientX - box.left) / box.width)
  })
  on(divider, 'keydown', (event) => {
    const step = event.shiftKey ? 0.1 : 0.02
    const to = { ArrowLeft: split - step, ArrowRight: split + step, Home: 0, End: 1 }[event.key]
    if (to === undefined) return
    event.preventDefault()
    event.stopPropagation()
    setSplit(to)
  })

  // Shortcuts work while the plate has focus or the pointer is over it, never page-wide.
  let pointerInside = false
  on(root, 'pointerenter', () => (pointerInside = true))
  on(root, 'pointerleave', () => (pointerInside = false))
  window.addEventListener(
    'keydown',
    (event) => {
      if (event.metaKey || event.ctrlKey || event.altKey) return
      const target = event.target as HTMLElement | null
      const inside = target !== null && root.contains(target)
      if (!inside && !(pointerInside && target === document.body)) return
      if (event.key === 'l' || event.key === 'L') {
        event.preventDefault()
        toggleLoupe()
        if (loupeOn) canvas.focus({ preventScroll: true })
      } else if (event.key === 'Escape' && loupeOn) {
        event.preventDefault()
        event.stopPropagation()
        toggleLoupe(false)
      } else if (loupeOn && (target === canvas || target === part('loupe-toggle')) && event.key.startsWith('Arrow')) {
        event.preventDefault()
        const step = event.shiftKey ? 24 : 6
        pointer = {
          x: clamp(pointer.x + (event.key === 'ArrowRight' ? step : event.key === 'ArrowLeft' ? -step : 0), 0, W - 1),
          y: clamp(pointer.y + (event.key === 'ArrowDown' ? step : event.key === 'ArrowUp' ? -step : 0), 0, H - 1),
        }
        inspect(true)
        queue()
      }
    },
    { signal: abort.signal },
  )

  const placeScale = () => {
    part('scale').style.setProperty('--bar', `${((20 / PX_UM) * stage.clientWidth) / W}px`)
  }
  const ro =
    typeof ResizeObserver === 'undefined'
      ? null
      : new ResizeObserver(() => {
          placeScale()
          queue()
        })
  ro?.observe(stage)

  /** Builds the remaining planes one at a time while idle, so scrubbing stays smooth. */
  let idle = 0
  const warm = () => {
    let next = 0
    for (let d = 1; d < PLANES && !next; d += 1) {
      for (const candidate of [FOCAL + d, FOCAL - d]) {
        if (candidate >= 1 && candidate <= PLANES && !planes.has(candidate)) {
          next = candidate
          break
        }
      }
    }
    if (!next || abort.signal.aborted) return
    planeAt(next)
    idle = window.setTimeout(warm, 24)
  }

  const handle: PlateHandle = {
    root,
    setMode(next) {
      stopSweep()
      if (split < 0.04 || split > 0.96) split = 0.5
      mode = next
      hideHud()
      change(true)
      if (next === 'zstack3d' && !idle) idle = window.setTimeout(warm, 120)
    },
    setLut(next) {
      lut = next
      change(true)
    },
    setBrightness(percent) {
      brightness = clamp(Math.round(percent), 40, 220)
      curve = displayCurve(brightness, gamma)
      change(true)
    },
    setGamma(value) {
      gamma = clamp(Math.round(value * 100) / 100, 0.4, 2.2)
      curve = displayCurve(brightness, gamma)
      change(true)
    },
    setZ(value) {
      z = clamp(Math.round(value), 1, PLANES)
      hideHud()
      change(true)
    },
    toggleLoupe,
    replay,
    getTelemetry: () => telemetry ?? measure(),
    destroy() {
      abort.abort()
      stopSweep()
      if (frame) cancelAnimationFrame(frame)
      window.clearTimeout(idle)
      window.clearTimeout(announce)
      ro?.disconnect()
      holder.remove()
      delete root.dataset.plateReady
    },
  }

  placeScale()
  if (options.intro === false || mode !== 'split') change(true)
  else replay()
  return handle
}
