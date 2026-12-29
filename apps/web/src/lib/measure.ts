import {
  effectivePixelSize,
  lightBackground,
  clamp,
  modes,
  pct,
  stats,
  type Dataset,
  type Roi,
  type Samples,
  type Stage,
} from './model'

export function profile(a: Samples, w: number, roi?: Roi) {
  const h = a.length / w
  const r = roi ?? { x: 0, y: Math.floor(h / 2), w: w - 1, h: 0 }
  const n = 1 + Math.max(Math.abs(r.w), Math.abs(r.h))
  return Array.from({ length: n }, (_, j) => {
    const u = j / Math.max(n - 1, 1)
    return a[clamp(Math.round(r.y + r.h * u), 0, h - 1) * w + clamp(Math.round(r.x + r.w * u), 0, w - 1)]
  })
}

export function detect(data: Dataset, z: number, darkBands = false, ch = 0): Roi[] {
  const { width: w, height: h } = data,
    a = data.planes[z][ch]
  const source = data.fixture === 0 && data.engine.includes('WASM') ? (data.planes[z][1] ?? a) : a
  const columns = new Float64Array(w)
  // Column variation removes additive illumination bias before peak detection.
  const means = new Float64Array(w)
  for (let i = 0; i < source.length; i++) {
    const x = i % w,
      delta = source[i] - means[x]
    means[x] += delta / (Math.floor(i / w) + 1)
    columns[x] += delta * (source[i] - means[x])
  }
  const smoothed = columns.map((_, x) => {
    const local = columns.subarray(Math.max(0, x - 3), x + 4)
    return local.reduce((s, v) => s + Math.sqrt(v / h), 0) / local.length
  })
  const sorted = smoothed.slice().sort()
  const cut = sorted[Math.floor(w * 0.1)] * 0.76 + sorted[Math.floor(w * 0.9)] * 0.24
  const rois: Roi[] = []
  for (let x = 0; x < w; x++) {
    if (smoothed[x] <= cut) continue
    const start = x
    while (x < w && smoothed[x] > cut) x++
    if (x - start < w * 0.02) continue
    rois.push({ kind: 'Lane', x: start, y: 0, w: x - start, h })
    const rows = new Float64Array(h)
    for (let j = 0; j < h; j++)
      for (let k = start; k < x; k++) rows[j] += ((darkBands ? -1 : 1) * a[j * w + k]) / (x - start)
    const ranked = rows.slice().sort(),
      threshold = ranked[Math.floor(h / 2)] * 0.68 + ranked[h - 1] * 0.32
    for (let j = 0; j < h; j++)
      if (rows[j] > threshold) {
        const y = j
        while (j < h && rows[j] > threshold) j++
        if (j - y > 1) rois.push({ kind: 'Band', x: start, w: x - start, y, h: j - y })
      }
  }
  return rois
}

export function isPolygonRoi(r: Roi): boolean {
  return (r.kind === 'Polygon' || r.kind === 'Freehand' || r.kind === 'Wand') && (r.points?.length ?? 0) >= 3
}

function crossingX(py: number, xi: number, yi: number, xj: number, yj: number) {
  return ((xj - xi) * (py - yi)) / (yj - yi + 1e-12) + xi
}

export function pointInPolygon(px: number, py: number, pts: readonly [number, number][]): boolean {
  let inside = false
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const xi = pts[i]![0],
      yi = pts[i]![1]
    const xj = pts[j]![0],
      yj = pts[j]![1]
    const intersects = yi > py !== yj > py && px < crossingX(py, xi, yi, xj, yj)
    if (intersects) inside = !inside
  }
  return inside
}

export function pointInRoiPolygon(px: number, py: number, r: Roi): boolean {
  if (!r.points || r.points.length < 3) return false
  if (!pointInPolygon(px, py, r.points)) return false
  if (r.subtractPoints) {
    for (const hole of r.subtractPoints) {
      if (hole.length >= 3 && pointInPolygon(px, py, hole)) return false
    }
  }
  return true
}

export function polygonBounds(
  pts: readonly [number, number][],
  maxW?: number,
  maxH?: number,
): { x: number; y: number; w: number; h: number } {
  let minX = Infinity,
    minY = Infinity,
    maxX = -Infinity,
    maxY = -Infinity
  for (const [px, py] of pts) {
    if (px < minX) minX = px
    if (py < minY) minY = py
    if (px > maxX) maxX = px
    if (py > maxY) maxY = py
  }
  if (!Number.isFinite(minX)) return { x: 0, y: 0, w: 1, h: 1 }
  const x = Math.max(0, Math.floor(minX))
  const y = Math.max(0, Math.floor(minY))
  const x2 = maxW != null ? Math.min(maxW, Math.ceil(maxX) + 1) : Math.ceil(maxX) + 1
  const y2 = maxH != null ? Math.min(maxH, Math.ceil(maxY) + 1) : Math.ceil(maxY) + 1
  return { x, y, w: Math.max(1, x2 - x), h: Math.max(1, y2 - y) }
}

export function simplifyPolylineRdp(
  pts: readonly [number, number][],
  epsilon = 1.25,
): [number, number][] {
  if (pts.length <= 3) return pts.map(([x, y]) => [x, y])
  let maxDist = -1
  let idx = 0
  const [x1, y1] = pts[0]!
  const [x2, y2] = pts[pts.length - 1]!
  const dx = x2 - x1
  const dy = y2 - y1
  const lenSq = dx * dx + dy * dy
  for (let i = 1; i < pts.length - 1; i++) {
    const [px, py] = pts[i]!
    const dist =
      lenSq < 1e-9
        ? Math.hypot(px - x1, py - y1)
        : Math.abs(dy * px - dx * py + x2 * y1 - y2 * x1) / Math.sqrt(lenSq)
    if (dist > maxDist) {
      maxDist = dist
      idx = i
    }
  }
  if (maxDist > epsilon) {
    const left = simplifyPolylineRdp(pts.slice(0, idx + 1), epsilon)
    const right = simplifyPolylineRdp(pts.slice(idx), epsilon)
    return [...left.slice(0, -1), ...right]
  }
  return [
    [x1, y1],
    [x2, y2],
  ]
}

// Trace an 8-connected Moore-neighbor outer boundary around a binary mask and simplify into a clean polygon.
function traceMaskContour(
  mask: Uint8Array,
  w: number,
  h: number,
  minX: number,
  minY: number,
  maxX: number,
  maxY: number,
): [number, number][] {
  let startX = -1,
    startY = -1
  outer: for (let y = minY; y <= maxY; y++) {
    const row = y * w
    for (let x = minX; x <= maxX; x++) {
      if (mask[row + x]) {
        startX = x
        startY = y
        break outer
      }
    }
  }
  if (startX < 0) return []

  const dirs: readonly [number, number][] = [
    [-1, 0],
    [-1, -1],
    [0, -1],
    [1, -1],
    [1, 0],
    [1, 1],
    [0, 1],
    [-1, 1],
  ]
  const at = (x: number, y: number) => x >= 0 && x < w && y >= 0 && y < h && mask[y * w + x] === 1

  const boundary: [number, number][] = [[startX + 0.5, startY + 0.5]]
  let cx = startX,
    cy = startY
  let enterDir = 0 // came from west (empty)
  const maxSteps = Math.min(20000, Math.max(64, (maxX - minX + maxY - minY + 4) * 6))
  for (let step = 0; step < maxSteps; step++) {
    let found = false
    for (let k = 0; k < 8; k++) {
      const dir = (enterDir + k) & 7
      const nx = cx + dirs[dir]![0]
      const ny = cy + dirs[dir]![1]
      if (at(nx, ny)) {
        cx = nx
        cy = ny
        enterDir = (dir + 5) & 7
        if (cx === startX && cy === startY && boundary.length > 2) {
          found = false
          break
        }
        boundary.push([cx + 0.5, cy + 0.5])
        found = true
        break
      }
    }
    if (!found) break
  }

  if (boundary.length < 3) {
    return [
      [minX, minY],
      [maxX + 1, minY],
      [maxX + 1, maxY + 1],
      [minX, maxY + 1],
    ]
  }
  const simplified = simplifyPolylineRdp(boundary, boundary.length > 250 ? 1.8 : 1.0)
  return simplified.length >= 3 ? simplified : boundary.slice(0, Math.min(boundary.length, 64))
}

// An 8-connected fill has one outer walk, plus a walk for each enclosed gap.
// Follow pixel edges with the fill to the right. At a diagonal contact turn
// left into the touching pixel. A ring can revisit a corner but never an edge.
function wandContours(mask: Uint8Array, w: number, filled: Int32Array) {
  const inside = (x: number, y: number) => x >= 0 && x < w && !!mask[y * w + x]
  const dx = [1, 0, -1, 0]
  const dy = [0, 1, 0, -1]
  function trace(start: number) {
    const ring: [number, number][] = []
    let x = start % w, y = Math.floor(start / w), dir = 0
    do {
      if (dir === 0) mask[y * w + x] = 2 // east-going edge visited
      x += dx[dir]!
      y += dy[dir]!
      const frontX = x - (dir >= 2 ? 1 : 0)
      const frontY = y - (dir === 0 || dir === 3 ? 1 : 0)
      const next = inside(frontX, frontY)
        ? (dir + 3) % 4
        : inside(frontX - dy[dir]!, frontY + dx[dir]!) ? dir : (dir + 1) % 4
      if (next !== dir) ring.push([x, y])
      dir = next
    } while (dir !== 0 || y * w + x !== start)
    return ring
  }

  const points = trace(filled.reduce((min, i) => Math.min(min, i)))
  const subtractPoints: [number, number][][] = []
  for (const i of filled) {
    if (mask[i] === 1 && !mask[i - w]) subtractPoints.push(trace(i))
  }
  return { points, subtractPoints }
}

// Exact pixel-edge outline of one connected mask given as [start, length, ...] runs.
export function wandOutlineFromRuns(runs: readonly number[], w: number, h: number) {
  const mask = new Uint8Array(w * h)
  let count = 0
  for (let r = 0; r + 1 < runs.length; r += 2) count += runs[r + 1]!
  const filled = new Int32Array(count)
  let n = 0
  for (let r = 0; r + 1 < runs.length; r += 2) {
    const end = runs[r]! + runs[r + 1]!
    mask.fill(1, runs[r]!, end)
    for (let i = runs[r]!; i < end; i++) filled[n++] = i
  }
  return wandContours(mask, w, filled)
}

export function magicWandRegion(
  plane: Samples,
  w: number,
  h: number,
  seedX: number,
  seedY: number,
  tolerance: number,
): Roi | null {
  const sx = clamp(Math.floor(seedX), 0, w - 1)
  const sy = clamp(Math.floor(seedY), 0, h - 1)
  const seedVal = plane[sy * w + sx]
  if (!Number.isFinite(seedVal)) return null

  let lo = Infinity,
    hi = -Infinity
  const stride = Math.max(1, Math.floor(plane.length / 8192))
  for (let i = 0; i < plane.length; i += stride) {
    const v = plane[i]!
    if (Number.isFinite(v)) {
      if (v < lo) lo = v
      if (v > hi) hi = v
    }
  }
  const range = Number.isFinite(hi - lo) && hi > lo ? hi - lo : 255
  const tolAbs = (clamp(tolerance, 0.5, 100) / 100) * range

  const mask = new Uint8Array(w * h)
  const queue = new Int32Array(w * h)
  let head = 0,
    tail = 0
  const startIdx = sy * w + sx
  mask[startIdx] = 1
  queue[tail++] = startIdx

  let minX = sx,
    maxX = sx,
    minY = sy,
    maxY = sy
  let count = 0
  const maxPixels = Math.min(w * h, 400_000)

  while (head < tail && count < maxPixels) {
    const idx = queue[head++]!
    const x = idx % w
    const y = (idx - x) / w
    count++
    if (x < minX) minX = x
    if (x > maxX) maxX = x
    if (y < minY) minY = y
    if (y > maxY) maxY = y

    for (let dy = -1; dy <= 1; dy++) {
      const ny = y + dy
      if (ny < 0 || ny >= h) continue
      const row = ny * w
      for (let dx = -1; dx <= 1; dx++) {
        if (dx === 0 && dy === 0) continue
        const nx = x + dx
        if (nx < 0 || nx >= w) continue
        const nIdx = row + nx
        if (mask[nIdx]) continue
        const v = plane[nIdx]!
        if (Number.isFinite(v) && Math.abs(v - seedVal) <= tolAbs) {
          mask[nIdx] = 1
          queue[tail++] = nIdx
        }
      }
    }
  }

  if (count === 0 || head < tail) return null
  return {
    kind: 'Wand',
    name: `Wand (${count} px)`,
    x: minX,
    y: minY,
    w: Math.max(1, maxX - minX + 1),
    h: Math.max(1, maxY - minY + 1),
    ...wandContours(mask, w, queue.subarray(0, count)),
  }
}

function roiToOuterPoints(r: Roi): [number, number][] {
  if (r.points && r.points.length >= 3) return r.points.map(([x, y]) => [x, y])
  if (r.kind === 'Oval') {
    const pts: [number, number][] = []
    const cx = r.x + r.w / 2,
      cy = r.y + r.h / 2,
      rx = r.w / 2,
      ry = r.h / 2
    for (let i = 0; i < 24; i++) {
      const th = (i / 24) * Math.PI * 2
      pts.push([cx + rx * Math.cos(th), cy + ry * Math.sin(th)])
    }
    return pts
  }
  return [
    [r.x, r.y],
    [r.x + r.w, r.y],
    [r.x + r.w, r.y + r.h],
    [r.x, r.y + r.h],
  ]
}

// Join an outline and its holes into one ring, so cutting it out leaves the holes in place.
// The joins run along x or y and are walked twice, so they cancel exactly in the crossing test.
function roiToSingleRing(r: Roi): [number, number][] {
  const ring = roiToOuterPoints(r)
  const [x0, y0] = ring[0]!
  for (const hole of r.subtractPoints ?? []) {
    if (hole.length < 3) continue
    const [x, y] = hole[0]!
    ring.push([x0, y0], [x0, y], ...hole.map(([hx, hy]): [number, number] => [hx, hy]), [x, y], [x0, y])
  }
  return ring
}

export function combineRoisBoolean(
  a: Roi,
  b: Roi,
  op: 'union' | 'subtract',
  w: number,
  h: number,
): Roi {
  const maskA = roiMask(a, w, h)
  const maskB = roiMask(b, w, h)
  // A cut can overlap earlier holes while staying inside the outer ring.
  const outerA = op === 'subtract' && a.subtractPoints?.length
    ? roiMask({ ...a, subtractPoints: undefined }, w, h)
    : maskA
  const combined = new Uint8Array(w * h)
  let minX = w,
    minY = h,
    maxX = -1,
    maxY = -1
  let bStrictlyInsideA = op === 'subtract'
  let bCount = 0

  for (let y = 0; y < h; y++) {
    const row = y * w
    for (let x = 0; x < w; x++) {
      const i = row + x
      const inA = maskA[i] === 1
      const inB = maskB[i] === 1
      if (inB) {
        bCount++
        if (!outerA[i]) bStrictlyInsideA = false
      }
      const keep = op === 'union' ? inA || inB : inA && !inB
      if (keep) {
        combined[i] = 1
        if (x < minX) minX = x
        if (x > maxX) maxX = x
        if (y < minY) minY = y
        if (y > maxY) maxY = y
      }
    }
  }

  if (maxX < minX || maxY < minY) {
    return { ...a, name: `${a.name || a.kind} ${op === 'union' ? '∪' : '−'} ${b.name || b.kind}` }
  }

  // Exact hole preservation when B sits cleanly inside A during Boolean Subtract
  if (op === 'subtract' && bStrictlyInsideA && bCount > 0) {
    const outer = roiToOuterPoints(a)
    const hole = roiToSingleRing(b)
    const bounds = polygonBounds(outer, w, h)
    return {
      kind: 'Polygon',
      name: `${a.name || a.kind} − ${b.name || b.kind}`,
      color: a.color,
      ...bounds,
      points: outer,
      subtractPoints: [...(a.subtractPoints ?? []), hole],
    }
  }

  const points = traceMaskContour(combined, w, h, minX, minY, maxX, maxY)
  return {
    kind: 'Polygon',
    name: `${a.name || a.kind} ${op === 'union' ? '∪' : '−'} ${b.name || b.kind}`,
    color: a.color,
    x: minX,
    y: minY,
    w: Math.max(1, maxX - minX + 1),
    h: Math.max(1, maxY - minY + 1),
    points,
    subtractPoints: op === 'subtract' ? a.subtractPoints : undefined,
  }
}

export function hitRoi(r: Roi, x: number, y: number, tolerance: number): boolean {
  if (r.hidden) return false
  if (r.kind === 'Line') {
    const dx = x - r.x,
      dy = y - r.y
    const length2 = r.w ** 2 + r.h ** 2
    const t = length2 ? clamp((dx * r.w + dy * r.h) / length2, 0, 1) : 0
    return Math.hypot(dx - t * r.w, dy - t * r.h) <= tolerance
  }
  if (isPolygonRoi(r)) {
    if (x < r.x - tolerance || x > r.x + r.w + tolerance || y < r.y - tolerance || y > r.y + r.h + tolerance)
      return false
    return pointInRoiPolygon(x, y, r)
  }
  if (r.kind === 'Oval') {
    if (r.w <= 0 || r.h <= 0) return false
    return ((x - r.x) / r.w - 0.5) ** 2 + ((y - r.y) / r.h - 0.5) ** 2 <= 0.25
  }
  return x >= r.x && x < r.x + r.w && y >= r.y && y < r.y + r.h
}

// Pair crossings within each ring. Holes can overlap or extend past an edited
// outline, so clear them independently instead of toggling the combined path.
function visitPolygon(r: Roi, width: number, height: number, visit: (index: number) => void) {
  const y0 = clamp(Math.floor(r.y), 0, height - 1)
  const y1 = clamp(Math.ceil(r.y + r.h), 0, height)
  const x0 = clamp(Math.floor(r.x), 0, width - 1)
  const x1 = clamp(Math.ceil(r.x + r.w), 0, width)
  if (!r.points || x0 >= x1 || y0 >= y1) return

  const rows = new Map<number, Map<number, number[]>>()
  for (const [id, ring] of [r.points, ...(r.subtractPoints ?? [])].entries()) {
    if (ring.length < 3) continue
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
      const [xi, yi] = ring[i]!
      const [xj, yj] = ring[j]!
      const start = Math.max(y0, Math.ceil(Math.min(yi, yj) - 0.5))
      const end = Math.min(y1, Math.ceil(Math.max(yi, yj) - 0.5))
      for (let y = start; y < end; y++) {
        let row = rows.get(y)
        if (!row) rows.set(y, row = new Map())
        let xs = row.get(id)
        if (!xs) row.set(id, xs = [])
        xs.push(crossingX(y + 0.5, xi, yi, xj, yj))
      }
    }
  }

  const pixels = new Uint8Array(x1 - x0)
  for (let y = y0; y < y1; y++) {
    const row = rows.get(y)
    if (!row?.has(0)) continue
    pixels.fill(0)
    for (const [id, xs] of row) {
      xs.sort((a, b) => a - b)
      for (let i = 0; i + 1 < xs.length; i += 2) {
        const start = Math.max(x0, Math.ceil(xs[i]! - 0.5))
        const end = Math.min(x1, Math.ceil(xs[i + 1]! - 0.5))
        if (end > start) pixels.fill(id === 0 ? 1 : 0, start - x0, end - x0)
      }
    }
    for (let x = x0; x < x1; x++) if (pixels[x - x0]) visit(y * width + x)
  }
}

export function measure(a: Samples, w: number, r: Roi) {
  const h = Math.floor(a.length / w)
  let sum = 0,
    n = 0,
    low = Infinity,
    mean = 0,
    m2 = 0,
    peak = -Infinity
  const add = (v: number) => {
    if (Number.isFinite(v)) {
      sum += v
      n++
      const delta = v - mean
      mean += delta / n
      m2 += delta * (v - mean)
      low = Math.min(low, v)
      peak = Math.max(peak, v)
    }
  }
  if (r.kind === 'Line') profile(a, w, r).forEach(add)
  else if (isPolygonRoi(r)) {
    visitPolygon(r, w, h, i => add(a[i]!))
  } else {
    const y0 = clamp(Math.floor(r.y), 0, h - 1)
    const y1 = clamp(Math.ceil(r.y + r.h), 0, h)
    const x0 = clamp(Math.floor(r.x), 0, w - 1)
    const x1 = clamp(Math.ceil(r.x + r.w), 0, w)
    for (let y = y0; y < y1; y++)
      for (let x = x0; x < x1; x++) {
        if (
          r.kind === 'Oval' &&
          ((x - r.x + 0.5) / r.w - 0.5) ** 2 + ((y - r.y + 0.5) / r.h - 0.5) ** 2 > 0.25
        )
          continue
        add(a[y * w + x]!)
      }
  }
  return { n, low, peak, sum, mean: n ? sum / n : NaN, sd: n > 1 ? Math.sqrt(m2 / (n - 1)) : NaN }
}

export function roiMask(r: Roi, width: number, height: number) {
  const mask = new Uint8Array(width * height)
  if (r.kind === 'Line') {
    const n = Math.max(1, Math.abs(r.w), Math.abs(r.h))
    for (let i = 0; i <= n; i++) {
      const px = clamp(Math.round(r.x + (r.w * i) / n), 0, width - 1)
      const py = clamp(Math.round(r.y + (r.h * i) / n), 0, height - 1)
      mask[py * width + px] = 1
    }
  } else if (isPolygonRoi(r)) {
    visitPolygon(r, width, height, i => { mask[i] = 1 })
  } else {
    const y0 = clamp(Math.floor(r.y), 0, height - 1)
    const y1 = clamp(Math.ceil(r.y + r.h), 0, height)
    const x0 = clamp(Math.floor(r.x), 0, width - 1)
    const x1 = clamp(Math.ceil(r.x + r.w), 0, width)
    for (let y = y0; y < y1; y++)
      for (let x = x0; x < x1; x++) {
        if (
          r.kind !== 'Oval' ||
          ((x - r.x + 0.5) / r.w - 0.5) ** 2 + ((y - r.y + 0.5) / r.h - 0.5) ** 2 <= 0.25
        )
          mask[y * width + x] = 1
      }
  }
  return mask
}

function pearson(a: Samples, b: Samples, mask?: Uint8Array) {
  if (!b) return NaN
  let x = 0,
    y = 0,
    s = 0,
    p = 0,
    q = 0,
    n = 0
  for (let i = 0; i < a.length; i++) {
    if (mask && !mask[i]) continue
    const dx = a[i] - x,
      dy = b[i] - y
    x += dx / ++n
    y += dy / n
    s += dx * (b[i] - y)
    p += dx * (a[i] - x)
    q += dy * (b[i] - y)
  }
  return s / Math.sqrt(p * q)
}

export function wells(d: Dataset, s: Stage) {
  if (s.layout === '6-Well 2×3' && d.colonyWells)
    return d.colonyWells.map((w) => ({ ...w, rx: w.radius_px, ry: w.radius_px }))
  const [rows, cols] = s.layout === 'Single Dish' ? [1, 1] : s.layout === '6-Well 2×3' ? [2, 3] : [3, 4]
  const width = d.width / cols,
    height = d.height / rows
  const ovals = s.layout === 'Oval ROIs' ? s.rois.filter((r) => r.kind === 'Oval') : null
  return Array.from({ length: ovals?.length ?? rows * cols }, (_, i) => {
    const r = ovals?.[i],
      col = i % cols,
      row = Math.floor(i / cols)
    const radius_px = r ? Math.min(r.w, r.h) / 2 : Math.min(width, height) * 0.48
    return {
      well_id: r ? 'ROI ' + (i + 1) : String.fromCharCode(65 + row) + (col + 1),
      center_x: r ? r.x + r.w / 2 : width * (col + 0.5),
      center_y: r ? r.y + r.h / 2 : height * (row + 0.5),
      rx: r ? r.w / 2 : radius_px,
      ry: r ? r.h / 2 : radius_px,
      radius_px,
      dose_uM: 0,
      seeded_cells: 0,
      is_control: false,
    }
  })
}

export function components(
  a: Samples,
  w: number,
  cut: number,
  dark: boolean,
  rim = 0,
  dishes?: ReturnType<typeof wells>,
) {
  const labels = new Uint32Array(a.length),
    stack = new Uint32Array(a.length)
  const points: { x: number; y: number; area: number }[] = []
  const small = new Uint32Array(8)
  let count = 0
  for (let i = 0; i < a.length; i++) {
    if (dishes) {
      const x = (i % w) + 0.5,
        y = Math.floor(i / w) + 0.5
      if (
        !dishes.some(
          (o) => ((x - o.center_x) / o.rx) ** 2 + ((y - o.center_y) / o.ry) ** 2 <= (1 - rim / 100) ** 2,
        )
      )
        continue
    }
    if (dark ? a[i] < cut : a[i] > cut) labels[i] = 0xffffffff
  }
  for (let i = 0; i < a.length; i++) {
    if (labels[i] !== 0xffffffff) continue
    count++
    let n = 0,
      x = 0,
      y = 0,
      size = 1
    stack[0] = i
    labels[i] = count
    function visit(j: number) {
      if (labels[j] === 0xffffffff) {
        labels[j] = count
        stack[size++] = j
      }
    }
    while (size) {
      const j = stack[--size]
      x += j % w
      y += Math.floor(j / w)
      if (n < 8) small[n] = j
      n++
      if (j % w) visit(j - 1)
      if (j % w !== w - 1) visit(j + 1)
      visit(j - w)
      visit(j + w)
    }
    if (n >= 8) points.push({ x: x / n, y: y / n, area: n })
    else {
      // Remove small components from the visible mask as well as the count.
      for (let j = 0; j < n; j++) labels[small[j]] = 0
    }
  }
  return { points, labels }
}

export function laneSelection(s: Stage) {
  const lanes = s.rois.filter((r) => r.kind === 'Lane')
  const laneIdx = clamp(s.lane, 0, Math.max(0, lanes.length - 1))
  const lane = lanes[laneIdx]
  const bands = s.rois.filter((r) => {
    const center = r.x + r.w / 2
    return r.kind === 'Band' && lane && center >= lane.x && center <= lane.x + lane.w
  })
  const targetIdx = clamp(s.target, 0, Math.max(0, bands.length - 1))
  return { lanes, laneIdx, lane, bands, targetIdx }
}

const p10Cache=new WeakMap<Samples,number>()
export function fluorescenceBackground(a:Samples,width:number,rois:Roi[]) {
  let sum=0,n=0
  for(const r of rois) if(r.background){
    const measured=measure(a,width,r)
    sum+=measured.sum
    n+=measured.n
  }
  if(n) return sum/n
  const cached=p10Cache.get(a)
  if(cached!==undefined)return cached
  const sorted=a.filter(Number.isFinite).sort()
  const position=(sorted.length-1)*.1, left=Math.floor(position)
  const bg=sorted[left]+(sorted[Math.ceil(position)]-sorted[left])*(position-left)
  p10Cache.set(a,bg)
  return bg
}

export function quantify(d: Dataset, s: Stage, ch: number, scope?: Roi) {
  const a = d.planes[s.z][ch],
    w = d.width
  const mask = scope ? roiMask(scope, w, d.height) : undefined
  const summary = stats(mask ? a.filter((_, i) => !!mask[i]) : a, d.ceiling)
  const cut = ((Number.isFinite(d.ceiling) ? d.ceiling : summary.high) * s.threshold) / 100
  const assay = d.mode === modes[4] && !s.woundView,
    spatial = d.mode === modes[2]
  const regions =
    spatial || assay
      ? components(
          spatial ? d.planes[s.z][s.nuclear] : a,
          w,
          cut,
          assay && (s.spheroid || lightBackground(d, s.z, s.polarity, ch)),
          s.rim,
          assay && !s.spheroid && s.layout !== 'Single Dish' ? wells(d, s) : undefined,
        )
      : undefined
  const points = regions?.points ?? []
  const raw = s.rois.map((roi) => measure(a, w, roi))
  const bg = raw.reduce((m, r, i) => (s.rois[i].background ? { n: m.n + r.n, sum: m.sum + r.sum } : m), {
    n: 0,
    sum: 0,
  })
  const background=bg.n?bg.sum/bg.n:d.mode===modes[1]?fluorescenceBackground(a,w,[]):NaN
  const rows = raw.map((r, i) => ({
    label: s.rois[i].name || s.rois[i].kind + ' ' + (i + 1),
    ...r,
    corrected: r.sum-r.n*background,
  }))
  const measures: Record<string, string> = {}
  const r = d.mode === modes[1] ? pearson(d.planes[s.z][s.channelA], d.planes[s.z][s.channelB], mask) : NaN
  if (d.mode === modes[0]) {
    const { lanes, lane, bands, targetIdx } = laneSelection(s)
    measures['Lanes'] = String(lanes.length)
    measures['Bands'] = String(s.rois.filter((r) => r.kind === 'Band').length)
    if (!d.dna && d.fixture === 0) {
      const ref = d.planes[s.z][s.norm === 'TPN' ? 2 : 1]
      const denominator = lane && ref ? measure(ref, w, lane).sum : 0
      const target = bands[targetIdx]
      const ratio = target && denominator ? measure(d.planes[s.z][0], w, target).sum / denominator : NaN
      measures['Target / ' + s.norm] = Number.isFinite(ratio) ? ratio.toFixed(4) : 'N/A'
    }
  } else if (d.mode === modes[1]) {
    if (d.names.length > 1) measures['Pearson r'] = Number.isFinite(r) ? r.toFixed(4) : 'N/A'
    measures['Peak'] = String(summary.high)
  } else if (spatial) {
    let pairs = 0
    const n = points.length
    measures['Objects'] = String(n)
    if (n > 1 && n <= 5000) {
      for (const p of points)
        for (const q of points) if (p !== q && (p.x - q.x) ** 2 + (p.y - q.y) ** 2 <= 2500) pairs++
      const k = (a.length * pairs) / (n * (n - 1))
      measures['K(50 px)'] = k.toFixed(1)
      measures['L · px'] = Math.sqrt(k / Math.PI).toFixed(1)
    }
  } else if (assay && s.spheroid) {
    const area = points.reduce((largest, p) => Math.max(largest, p.area), 0)
    measures['Largest · px²'] = String(area)
    const effPx = effectivePixelSize(d, s)
    const scale = effPx ?? 1
    measures['Diameter · ' + (effPx ? 'µm' : 'px')] = area
      ? (2 * Math.sqrt(area / Math.PI) * scale).toFixed(2)
      : 'N/A'
  } else if (assay) {
    measures['Colonies'] = String(points.length)
    if (d.well && s.layout === '6-Well 2×3') {
      const counts = Array.from(
        { length: 6 },
        (_, i) =>
          points.filter((p) => Math.floor((p.x * 3) / w) + Math.floor((p.y * 2) / d.height) * 3 === i).length,
      )
      measures['A1 PE¹'] = pct(counts[0] / d.well.seeded)
      measures['A2 SF¹'] = counts[0] ? (counts[1] / counts[0]).toFixed(2) : 'N/A'
    }
  }
  return { summary, measures, rows, regions, points, r }
}

export function audit(d: Dataset, s: Stage) {
  const visible = s.channels.filter((c) => c.visible).map((c) => c.lut.toLowerCase())
  const rules: [string, string, string][] = []
  const issue = (title: string, status: string, detail: string) => rules.push([title, status, detail])
  const summary = d.planes[s.z].map((a) => stats(a, d.ceiling)).sort((a, b) => b.frac - a.frac)[0]
  const clippedRegions = s.rois.filter((r) =>
    d.planes[s.z].some((a) => measure(a, d.width, r).peak >= d.ceiling),
  )
  const fraction = summary.frac
  issue(
    'Detector saturation',
    d.mode === modes[3] || !Number.isFinite(d.ceiling)
      ? 'warn'
      : clippedRegions.length || (!s.rois.length && fraction)
        ? 'error'
        : fraction
          ? 'warn'
          : 'pass',
    d.mode === modes[3]
      ? 'Check tissue separately from white glass.'
      : Number.isFinite(d.ceiling)
        ? summary.clipped +
          ' / ' +
          summary.count +
          ' pixels at ≥' +
          d.ceiling +
          ' in the most clipped channel · ' +
          clippedRegions.length +
          ' affected regions'
        : 'Float calibration required',
  )
  issue(
    'Linear display',
    s.channels.some((c) => Math.abs(c.gamma - 1) > 0.0001) ? 'warn' : 'pass',
    'Display gamma only',
  )
  issue('Matched windows', 'warn', 'Comparison group required')
  issue('Lane continuity', 'pass', 'No splices in this view')
  issue('Crop margins', 'pass', 'Full frame')
  const effPx = effectivePixelSize(d, s)
  issue(
    'Physical scale',
    effPx ? 'pass' : 'warn',
    effPx ? effPx + ' µm/px' : 'No physical calibration',
  )
  issue(
    'Palette',
    d.mode !== modes[3] && visible.includes('red') && visible.includes('green') ? 'warn' : 'pass',
    'Red/green pair screening only',
  )
  issue('Background', s.channels.some((c) => c.min > 0) ? 'warn' : 'pass', 'Display floor above zero')
  issue('Duplicate panels', 'warn', 'Requires multi-panel comparison')
  issue(
    'Normalization',
    s.norm === 'HKP' ? 'warn' : 'pass',
    s.norm === 'HKP' ? 'Validate housekeeping control' : 'No HKP selected',
  )
  issue(
    'Source & preflight',
    'warn',
    d.sha256 ? 'Digest recorded · verify final export' : 'No verified source digest',
  )
  return rules
}

// Compact texture preview. Count low-variance horizontal windows on each row.
export function closure(wound: NonNullable<Dataset['wound']>, ceiling: number) {
  const areas = wound.frames.map((frame) => {
    let area = 0
    for (let y = 0; y < frame.length; y += wound.width) {
      let sum = 0,
        squares = 0
      for (let x = 0; x < wound.width; x++) {
        const v = frame[y + x] / ceiling
        sum += v
        squares += v * v
        if (x < 8) continue
        if (squares / 9 - (sum / 9) ** 2 < 0.025 ** 2) area++
        const old = frame[y + x - 8] / ceiling
        sum -= old
        squares -= old * old
      }
    }
    return area
  })
  return areas[0] ? areas.map((area) => 100 * (1 - area / areas[0])) : []
}
