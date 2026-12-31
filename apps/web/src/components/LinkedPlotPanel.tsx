import { useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react'
import { Crosshair, Download, Lasso, MousePointer2, RotateCcw, Upload } from 'lucide-react'
import type { CellRecord } from '@pixelogy/data'
import { writeFcsBinary } from '@pixelogy/core'
import type { Session } from '../studio'
import { clamp, download, effectivePixelSize } from '../lib/model'
import { csvEscape, handoffCsvToSigCurve } from '../lib/osi-handoff'

export type ScaleTransform = 'Linear' | 'Log10' | 'Asinh'
export type PlotKind = 'Scatter' | 'Hexbin Density' | 'Violin + Box' | '2D PCA'
export type LassoMode = 'select' | 'polygon' | 'freehand'

export interface Point2D {
  x: number
  y: number
}

export interface FeatureOption {
  id: string
  label: string
  group: 'channel' | 'morphology'
  extract: (cell: CellRecord, ratios: Map<number, number>) => number
}

export interface SubpopulationSummary {
  n: number
  pctOfTotal: number
  xMedian: number
  xIqr: number
  yMedian: number
  yIqr: number
}

export interface Pca2DResult {
  pc1: number[]
  pc2: number[]
  varianceExplained: [number, number]
  loadings1: number[]
  loadings2: number[]
  featureLabels: string[]
}

const ROYAL_BLUE = '#0057E7'
const GATED_AMBER = '#E69F00'
const UNGATED_SLATE = '#7A8699'

const PLOT_W = 296
const PLOT_H = 192
const PAD_L = 36
const PAD_R = 12
const PAD_T = 14
const PAD_B = 28
const INNER_W = PLOT_W - PAD_L - PAD_R
const INNER_H = PLOT_H - PAD_T - PAD_B

export function applyScaleTransform(value: number, scale: ScaleTransform, cofactor = 5): number {
  if (!Number.isFinite(value)) return NaN
  if (scale === 'Linear') return value
  if (scale === 'Log10') return Math.log10(Math.max(1e-6, value))
  return Math.asinh(value / Math.max(1e-6, cofactor))
}

/**
 * Exact ray-casting point-in-polygon test with explicit edge inclusion.
 */
export function pointInPolygon(px: number, py: number, polygon: readonly Point2D[]): boolean {
  const n = polygon.length
  if (n < 3 || !Number.isFinite(px) || !Number.isFinite(py)) return false
  let inside = false
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const xi = polygon[i]!.x
    const yi = polygon[i]!.y
    const xj = polygon[j]!.x
    const yj = polygon[j]!.y
    // Check collinear point on segment [j, i]
    const dx = xi - xj
    const dy = yi - yj
    const cross = (px - xj) * dy - (py - yj) * dx
    if (Math.abs(cross) <= 1e-9) {
      const dot = (px - xj) * (px - xi) + (py - yj) * (py - yi)
      if (dot <= 1e-9) return true
    }
    const intersects = yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi
    if (intersects) inside = !inside
  }
  return inside
}

export function selectCellsInPolygon<T extends { cell_id: number }>(
  points: readonly { cell: T; sx: number; sy: number }[],
  polygon: readonly Point2D[],
): Set<number> {
  const out = new Set<number>()
  if (polygon.length < 3) return out
  for (const pt of points) {
    if (pointInPolygon(pt.sx, pt.sy, polygon)) {
      out.add(pt.cell.cell_id)
    }
  }
  return out
}

function quantileSorted(sorted: readonly number[], q: number): number {
  if (!sorted.length) return NaN
  const pos = clamp(q, 0, 1) * (sorted.length - 1)
  const lo = Math.floor(pos)
  const hi = Math.ceil(pos)
  const frac = pos - lo
  return sorted[lo]! * (1 - frac) + sorted[hi]! * frac
}

export function computeSubpopulationSummary(
  xs: readonly number[],
  ys: readonly number[],
  totalCount: number,
): SubpopulationSummary {
  const validX = xs.filter(Number.isFinite).sort((a, b) => a - b)
  const validY = ys.filter(Number.isFinite).sort((a, b) => a - b)
  const n = Math.min(validX.length, validY.length)
  const xMedian = quantileSorted(validX, 0.5)
  const xIqr = quantileSorted(validX, 0.75) - quantileSorted(validX, 0.25)
  const yMedian = quantileSorted(validY, 0.5)
  const yIqr = quantileSorted(validY, 0.75) - quantileSorted(validY, 0.25)
  return {
    n,
    pctOfTotal: totalCount > 0 ? (100 * n) / totalCount : 0,
    xMedian,
    xIqr,
    yMedian,
    yIqr,
  }
}

/**
 * Deterministic pure-TypeScript 2D PCA via standardized covariance matrix
 * and orthogonalized power iteration with canonical eigenvector sign orientation.
 */
export function computeDeterministicPca2D(
  matrix: readonly (readonly number[])[],
  featureLabels: string[] = [],
): Pca2DResult {
  const n = matrix.length
  const p = n > 0 ? matrix[0]!.length : 0
  if (n === 0 || p === 0) {
    return {
      pc1: [],
      pc2: [],
      varianceExplained: [0, 0],
      loadings1: [],
      loadings2: [],
      featureLabels,
    }
  }
  if (n === 1) {
    return {
      pc1: [0],
      pc2: [0],
      varianceExplained: [0, 0],
      loadings1: Array(p).fill(0),
      loadings2: Array(p).fill(0),
      featureLabels,
    }
  }

  // Standardize columns (z-score with sample SD)
  const means = new Float64Array(p)
  const sds = new Float64Array(p)
  for (let j = 0; j < p; j++) {
    let sum = 0
    let cnt = 0
    for (let i = 0; i < n; i++) {
      const val = matrix[i]![j]!
      if (Number.isFinite(val)) {
        sum += val
        cnt++
      }
    }
    means[j] = cnt > 0 ? sum / cnt : 0
    let sq = 0
    for (let i = 0; i < n; i++) {
      const val = matrix[i]![j]!
      if (Number.isFinite(val)) {
        const d = val - means[j]!
        sq += d * d
      }
    }
    sds[j] = cnt > 1 ? Math.sqrt(sq / (cnt - 1)) : 0
  }

  const Z: Float64Array[] = Array.from({ length: n }, (_, i) => {
    const row = new Float64Array(p)
    for (let j = 0; j < p; j++) {
      const val = matrix[i]![j]!
      const sd = sds[j]!
      row[j] = Number.isFinite(val) && sd > 1e-12 ? (val - means[j]!) / sd : 0
    }
    return row
  })

  // Symmetric p x p covariance matrix
  const cov = new Float64Array(p * p)
  const invDenom = 1 / Math.max(1, n - 1)
  for (let a = 0; a < p; a++) {
    for (let b = a; b < p; b++) {
      let s = 0
      for (let i = 0; i < n; i++) s += Z[i]![a]! * Z[i]![b]!
      const v = s * invDenom
      cov[a * p + b] = v
      cov[b * p + a] = v
    }
  }

  let trace = 0
  for (let j = 0; j < p; j++) trace += cov[j * p + j]!

  const normalize = (vec: Float64Array): number => {
    let norm2 = 0
    for (let j = 0; j < p; j++) norm2 += vec[j]! * vec[j]!
    const norm = Math.sqrt(norm2)
    if (norm > 1e-15) {
      for (let j = 0; j < p; j++) vec[j] = vec[j]! / norm
    }
    return norm
  }

  const canonicalizeSign = (vec: Float64Array) => {
    let bestIdx = 0
    let bestAbs = -1
    for (let j = 0; j < p; j++) {
      const a = Math.abs(vec[j]!)
      if (a > bestAbs + 1e-12) {
        bestAbs = a
        bestIdx = j
      }
    }
    if (vec[bestIdx]! < 0) {
      for (let j = 0; j < p; j++) vec[j] = -vec[j]!
    }
  }

  const powerIter = (
    mat: Float64Array,
    orthTo: Float64Array | null,
    seedOffset: number,
  ): { vec: Float64Array; val: number } => {
    const v = new Float64Array(p)
    for (let j = 0; j < p; j++) v[j] = 1 / (j + 1 + seedOffset)
    if (orthTo) {
      let dot = 0
      for (let j = 0; j < p; j++) dot += v[j]! * orthTo[j]!
      for (let j = 0; j < p; j++) v[j] = v[j]! - dot * orthTo[j]!
    }
    if (normalize(v) <= 1e-15) {
      // Fallback basis vector orthogonal to orthTo
      for (let k = 0; k < p; k++) {
        v.fill(0)
        v[k] = 1
        if (orthTo) {
          let dot = 0
          for (let j = 0; j < p; j++) dot += v[j]! * orthTo[j]!
          for (let j = 0; j < p; j++) v[j] = v[j]! - dot * orthTo[j]!
        }
        if (normalize(v) > 1e-12) break
      }
    }
    const next = new Float64Array(p)
    for (let iter = 0; iter < 200; iter++) {
      for (let r = 0; r < p; r++) {
        let acc = 0
        const rowOff = r * p
        for (let c = 0; c < p; c++) acc += mat[rowOff + c]! * v[c]!
        next[r] = acc
      }
      if (orthTo) {
        let dot = 0
        for (let j = 0; j < p; j++) dot += next[j]! * orthTo[j]!
        for (let j = 0; j < p; j++) next[j] = next[j]! - dot * orthTo[j]!
      }
      const norm = normalize(next)
      if (norm <= 1e-15) {
        v.fill(0)
        return { vec: v, val: 0 }
      }
      let diff = 0
      for (let j = 0; j < p; j++) {
        const d = next[j]! - v[j]!
        diff += d * d
        v[j] = next[j]!
      }
      if (diff < 1e-22) break
    }
    canonicalizeSign(v)
    // Rayleigh quotient v^T M v
    let rq = 0
    for (let r = 0; r < p; r++) {
      let rowSum = 0
      const rowOff = r * p
      for (let c = 0; c < p; c++) rowSum += mat[rowOff + c]! * v[c]!
      rq += v[r]! * rowSum
    }
    return { vec: v, val: Math.max(0, rq) }
  }

  const first = powerIter(cov, null, 0)
  // Hotelling deflation for PC2
  const cov2 = new Float64Array(cov)
  for (let r = 0; r < p; r++) {
    for (let c = 0; c < p; c++) {
      cov2[r * p + c] = cov[r * p + c]! - first.val * first.vec[r]! * first.vec[c]!
    }
  }
  const second = p >= 2 ? powerIter(cov2, first.vec, 3) : { vec: new Float64Array(p), val: 0 }

  const pc1: number[] = new Array(n)
  const pc2: number[] = new Array(n)
  for (let i = 0; i < n; i++) {
    let s1 = 0
    let s2 = 0
    const row = Z[i]!
    for (let j = 0; j < p; j++) {
      s1 += row[j]! * first.vec[j]!
      s2 += row[j]! * second.vec[j]!
    }
    pc1[i] = s1
    pc2[i] = s2
  }

  const v1 = trace > 1e-12 ? clamp(first.val / trace, 0, 1) : 0
  const v2 = trace > 1e-12 ? clamp(second.val / trace, 0, 1) : 0

  return {
    pc1,
    pc2,
    varianceExplained: [v1, v2],
    loadings1: Array.from(first.vec),
    loadings2: Array.from(second.vec),
    featureLabels,
  }
}

export function buildFeatureCatalog(channelNames: readonly string[]): FeatureOption[] {
  const opts: FeatureOption[] = []
  for (const chName of channelNames) {
    opts.push(
      {
        id: `ch:${chName}:mean`,
        label: `${chName} · Mean`,
        group: 'channel',
        extract: (c) => c.intensities[chName]?.whole_cell.mean ?? NaN,
      },
      {
        id: `ch:${chName}:integrated`,
        label: `${chName} · Integrated`,
        group: 'channel',
        extract: (c) => c.intensities[chName]?.whole_cell.integrated ?? NaN,
      },
      {
        id: `ch:${chName}:max`,
        label: `${chName} · Max (P90 peak)`,
        group: 'channel',
        extract: (c) => {
          const entry = c.intensities[chName]
          if (!entry) return NaN
          const maybeMax = (entry.whole_cell as unknown as { max?: number }).max
          if (typeof maybeMax === 'number' && Number.isFinite(maybeMax)) return maybeMax
          return Math.max(entry.whole_cell.p90, entry.nucleus.p90, entry.cytoplasm.p90)
        },
      },
      {
        id: `ch:${chName}:nc`,
        label: `${chName} · N/C Ratio`,
        group: 'channel',
        extract: (c, ratios) => {
          const entry = c.intensities[chName]
          if (entry && entry.cytoplasm.median > 1e-9 && Number.isFinite(entry.nucleus.median)) {
            return entry.nucleus.median / entry.cytoplasm.median
          }
          if (entry && entry.cytoplasm.mean > 1e-9 && Number.isFinite(entry.nucleus.mean)) {
            return entry.nucleus.mean / entry.cytoplasm.mean
          }
          return ratios.get(c.cell_id) ?? NaN
        },
      },
    )
  }

  opts.push(
    { id: 'morph:area', label: 'Area', group: 'morphology', extract: (c) => c.area_um2 },
    { id: 'morph:perimeter', label: 'Perimeter', group: 'morphology', extract: (c) => c.perimeter_um },
    { id: 'morph:circularity', label: 'Circularity', group: 'morphology', extract: (c) => c.circularity },
    { id: 'morph:solidity', label: 'Solidity', group: 'morphology', extract: (c) => c.solidity },
    {
      id: 'morph:aspect',
      label: 'Aspect Ratio',
      group: 'morphology',
      extract: (c) => (c.minor_axis_um > 1e-9 ? c.major_axis_um / c.minor_axis_um : 1),
    },
    { id: 'morph:eccentricity', label: 'Eccentricity', group: 'morphology', extract: (c) => c.eccentricity },
  )
  return opts
}

const fmtNum = (val: number) => (Number.isFinite(val) ? Number(val.toPrecision(4)).toString() : 'N/A')

function viridisColor(t: number): string {
  const stops: [number, number, number][] = [
    [68, 1, 84],
    [59, 82, 139],
    [33, 145, 140],
    [94, 201, 98],
    [253, 231, 37],
  ]
  const x = clamp(t, 0, 1) * (stops.length - 1)
  const i = Math.min(stops.length - 2, Math.floor(x))
  const f = x - i
  const a = stops[i]!
  const b = stops[i + 1]!
  const r = Math.round(a[0] + (b[0] - a[0]) * f)
  const g = Math.round(a[1] + (b[1] - a[1]) * f)
  const bl = Math.round(a[2] + (b[2] - a[2]) * f)
  return `rgb(${r},${g},${bl})`
}

function buildViolinPath(
  values: readonly number[],
  centerX: number,
  halfWidth: number,
  sy: (v: number) => number,
  yMin: number,
  yMax: number,
): string {
  if (values.length < 2 || yMax <= yMin) return ''
  const steps = 24
  const span = yMax - yMin
  const bw = Math.max(span / 12, 1e-6)
  const densities: number[] = []
  let maxD = 1e-12
  for (let s = 0; s <= steps; s++) {
    const yVal = yMin + (s / steps) * span
    let acc = 0
    for (let i = 0; i < values.length; i++) {
      const z = (yVal - values[i]!) / bw
      acc += Math.exp(-0.5 * z * z)
    }
    densities.push(acc)
    if (acc > maxD) maxD = acc
  }
  const rightPts: string[] = []
  const leftPts: string[] = []
  for (let s = 0; s <= steps; s++) {
    const yVal = yMin + (s / steps) * span
    const py = sy(yVal)
    const w = (densities[s]! / maxD) * halfWidth
    rightPts.push(`${(centerX + w).toFixed(1)},${py.toFixed(1)}`)
    leftPts.unshift(`${(centerX - w).toFixed(1)},${py.toFixed(1)}`)
  }
  return `M ${rightPts.join(' L ')} L ${leftPts.join(' L ')} Z`
}

export function LinkedPlotPanel({
  v,
  onSelectCell,
  onLassoSelect,
}: {
  v: Session
  onSelectCell?: (cellId: number, cx: number, cy: number) => void
  onLassoSelect?: (cellIds: ReadonlySet<number>) => void
}) {
  const cells = v.wasmSnap?.cellTable ?? []
  const featureCatalog = useMemo(() => buildFeatureCatalog(v.d.names), [v.d.names])

  const defaultXId = featureCatalog[0]?.id ?? 'morph:area'
  const defaultYId =
    featureCatalog.find((f) => f.id === 'morph:area')?.id ?? featureCatalog[1]?.id ?? defaultXId

  const [xFeatureId, setXFeatureId] = useState(defaultXId)
  const [yFeatureId, setYFeatureId] = useState(defaultYId)
  const [xScale, setXScale] = useState<ScaleTransform>('Linear')
  const [yScale, setYScale] = useState<ScaleTransform>('Linear')
  const [plotKind, setPlotKind] = useState<PlotKind>('Scatter')
  const [lassoMode, setLassoMode] = useState<LassoMode>('select')
  const [draftPoly, setDraftPoly] = useState<Point2D[]>([])
  const [closedPoly, setClosedPoly] = useState<Point2D[]>([])
  const [hoveredCellId, setHoveredCellId] = useState<number | null>(null)
  const freehandActiveRef = useRef(false)
  const svgRef = useRef<SVGSVGElement>(null)

  const xFeature = useMemo(
    () => featureCatalog.find((f) => f.id === xFeatureId) ?? featureCatalog[0],
    [featureCatalog, xFeatureId],
  )
  const yFeature = useMemo(
    () => featureCatalog.find((f) => f.id === yFeatureId) ?? featureCatalog[1] ?? featureCatalog[0],
    [featureCatalog, yFeatureId],
  )

  const pcaResult = useMemo(() => {
    if (plotKind !== '2D PCA' || cells.length < 2) return null
    const matrix = cells.map((cell) =>
      featureCatalog.map((f) => {
        const val = f.extract(cell, v.ratios)
        return Number.isFinite(val) ? val : 0
      }),
    )
    return computeDeterministicPca2D(
      matrix,
      featureCatalog.map((f) => f.label),
    )
  }, [plotKind, cells, featureCatalog, v.ratios])

  const rawPoints = useMemo(() => {
    if (!cells.length || !xFeature || !yFeature) return []
    return cells
      .map((cell, idx) => {
        const rawX = plotKind === '2D PCA' ? (pcaResult?.pc1[idx] ?? 0) : xFeature.extract(cell, v.ratios)
        const rawY = plotKind === '2D PCA' ? (pcaResult?.pc2[idx] ?? 0) : yFeature.extract(cell, v.ratios)
        const tx = plotKind === '2D PCA' ? rawX : applyScaleTransform(rawX, xScale)
        const ty = plotKind === '2D PCA' ? rawY : applyScaleTransform(rawY, yScale)
        return { cell, rawX, rawY, tx, ty }
      })
      .filter((p) => Number.isFinite(p.tx) && Number.isFinite(p.ty))
  }, [cells, xFeature, yFeature, v.ratios, xScale, yScale, plotKind, pcaResult])

  const domain = useMemo(() => {
    if (!rawPoints.length) return { xMin: 0, xMax: 1, yMin: 0, yMax: 1 }
    let xMin = Infinity
    let xMax = -Infinity
    let yMin = Infinity
    let yMax = -Infinity
    for (const p of rawPoints) {
      if (p.tx < xMin) xMin = p.tx
      if (p.tx > xMax) xMax = p.tx
      if (p.ty < yMin) yMin = p.ty
      if (p.ty > yMax) yMax = p.ty
    }
    const xPad = (xMax - xMin || 1) * 0.05
    const yPad = (yMax - yMin || 1) * 0.05
    return { xMin: xMin - xPad, xMax: xMax + xPad, yMin: yMin - yPad, yMax: yMax + yPad }
  }, [rawPoints])

  const sx = (val: number) =>
    PAD_L + ((val - domain.xMin) / Math.max(1e-12, domain.xMax - domain.xMin)) * INNER_W
  const sy = (val: number) =>
    PAD_T + INNER_H - ((val - domain.yMin) / Math.max(1e-12, domain.yMax - domain.yMin)) * INNER_H

  const screenPoints = useMemo(
    () => rawPoints.map((p) => ({ ...p, sx: sx(p.tx), sy: sy(p.ty) })),
    [rawPoints, domain],
  )

  const lassoSelectedIds = useMemo(
    () => (closedPoly.length >= 3 ? selectCellsInPolygon(screenPoints, closedPoly) : new Set<number>()),
    [screenPoints, closedPoly],
  )

  const activeGatedIds = useMemo(() => {
    if (closedPoly.length >= 3) return lassoSelectedIds
    return v.effectivePositive ?? v.gate?.positive ?? new Set<number>()
  }, [closedPoly.length, lassoSelectedIds, v.effectivePositive, v.gate?.positive])

  const subpopStats = useMemo(() => {
    const subset =
      closedPoly.length >= 3
        ? screenPoints.filter((p) => lassoSelectedIds.has(p.cell.cell_id))
        : activeGatedIds.size > 0
          ? screenPoints.filter((p) => activeGatedIds.has(p.cell.cell_id))
          : screenPoints
    return computeSubpopulationSummary(
      subset.map((p) => p.rawX),
      subset.map((p) => p.rawY),
      screenPoints.length,
    )
  }, [screenPoints, closedPoly.length, lassoSelectedIds, activeGatedIds])

  const hexbins = useMemo(() => {
    if (plotKind !== 'Hexbin Density' || !screenPoints.length) return []
    const r = 9
    const dx = Math.sqrt(3) * r
    const dy = 1.5 * r
    const bins = new Map<string, { cx: number; cy: number; count: number; cellIds: number[] }>()
    for (const p of screenPoints) {
      const row = Math.round((p.sy - PAD_T) / dy)
      const col = Math.round((p.sx - PAD_L - (row % 2 === 0 ? 0 : dx / 2)) / dx)
      const cx = PAD_L + col * dx + (row % 2 === 0 ? 0 : dx / 2)
      const cy = PAD_T + row * dy
      const key = `${row}:${col}`
      const cur = bins.get(key)
      if (cur) {
        cur.count++
        cur.cellIds.push(p.cell.cell_id)
      } else {
        bins.set(key, { cx, cy, count: 1, cellIds: [p.cell.cell_id] })
      }
    }
    let maxCount = 1
    for (const b of bins.values()) if (b.count > maxCount) maxCount = b.count
    return Array.from(bins.values()).map((b) => ({ ...b, norm: b.count / maxCount, r }))
  }, [plotKind, screenPoints])

  const selectedPoint = useMemo(
    () => screenPoints.find((p) => p.cell.cell_id === v.selectedId) ?? null,
    [screenPoints, v.selectedId],
  )
  const hoveredPoint = useMemo(
    () => (hoveredCellId != null ? screenPoints.find((p) => p.cell.cell_id === hoveredCellId) ?? null : null),
    [screenPoints, hoveredCellId],
  )

  function selectCell(cell: CellRecord) {
    const maybeSetter = (v as Session & { setSelectedId?: (id: number) => void }).setSelectedId
    if (typeof maybeSetter === 'function') maybeSetter(cell.cell_id)
    else v.inspect(cell.cell_id)
    onSelectCell?.(cell.cell_id, cell.centroid_x_px, cell.centroid_y_px)
  }

  function svgPointFromEvent(e: ReactPointerEvent<SVGSVGElement>): Point2D | null {
    const svg = svgRef.current
    if (!svg) return null
    const rect = svg.getBoundingClientRect()
    if (rect.width <= 0 || rect.height <= 0) return null
    return {
      x: clamp(((e.clientX - rect.left) / rect.width) * PLOT_W, PAD_L, PAD_L + INNER_W),
      y: clamp(((e.clientY - rect.top) / rect.height) * PLOT_H, PAD_T, PAD_T + INNER_H),
    }
  }

  function finalizePolygon(pts: Point2D[]) {
    if (pts.length < 3) {
      setDraftPoly([])
      return
    }
    setClosedPoly(pts)
    setDraftPoly([])
    const ids = selectCellsInPolygon(screenPoints, pts)
    onLassoSelect?.(ids)
    v.u.notify(`Lasso gate selected ${ids.size} / ${screenPoints.length} cells`)
  }

  function handlePointerDown(e: ReactPointerEvent<SVGSVGElement>) {
    if (lassoMode === 'select') return
    const pt = svgPointFromEvent(e)
    if (!pt) return
    if (lassoMode === 'polygon') {
      if (e.detail >= 2 && draftPoly.length >= 3) {
        finalizePolygon(draftPoly)
      } else {
        setDraftPoly((prev) => [...prev, pt])
      }
    } else if (lassoMode === 'freehand') {
      e.currentTarget.setPointerCapture(e.pointerId)
      freehandActiveRef.current = true
      setClosedPoly([])
      setDraftPoly([pt])
    }
  }

  function handlePointerMove(e: ReactPointerEvent<SVGSVGElement>) {
    if (lassoMode !== 'freehand' || !freehandActiveRef.current) return
    const pt = svgPointFromEvent(e)
    if (!pt) return
    setDraftPoly((prev) => {
      const last = prev[prev.length - 1]
      if (last && Math.hypot(pt.x - last.x, pt.y - last.y) < 3) return prev
      return [...prev, pt]
    })
  }

  function handlePointerUp() {
    if (lassoMode !== 'freehand' || !freehandActiveRef.current) return
    freehandActiveRef.current = false
    finalizePolygon(draftPoly)
  }

  function clearLasso() {
    setDraftPoly([])
    setClosedPoly([])
    onLassoSelect?.(new Set<number>())
  }

  function exportGatedCsv() {
    const gated =
      closedPoly.length >= 3
        ? screenPoints.filter((p) => lassoSelectedIds.has(p.cell.cell_id))
        : activeGatedIds.size > 0
          ? screenPoints.filter((p) => activeGatedIds.has(p.cell.cell_id))
          : screenPoints
    if (!gated.length) {
      v.u.notify('No gated cells to export.')
      return
    }
    const headers = [
      'Cell_ID',
      'Centroid_X_px',
      'Centroid_Y_px',
      xAxisLabel,
      yAxisLabel,
      'Area_um2',
      'Perimeter_um',
      'Circularity',
      'Solidity',
      'Eccentricity',
      'Gate_Source',
    ]
    const gateTag = closedPoly.length >= 3 ? 'lasso_polygon' : 'active_gate'
    const lines = [
      headers.map(csvEscape).join(','),
      ...gated.map((p) =>
        [
          p.cell.cell_id,
          p.cell.centroid_x_px.toFixed(2),
          p.cell.centroid_y_px.toFixed(2),
          p.rawX,
          p.rawY,
          p.cell.area_um2,
          p.cell.perimeter_um,
          p.cell.circularity,
          p.cell.solidity,
          p.cell.eccentricity,
          gateTag,
        ]
          .map(csvEscape)
          .join(','),
      ),
    ]
    const stem = v.d.name.replace(/\.[^.]+$/, '') || 'pixelogy'
    download(`${stem}-gated-cells.csv`, lines.join('\n') + '\n')
    v.u.notify(`Exported ${gated.length} gated cell(s) to CSV`)
  }

  function handoffFlowCyto() {
    const gated =
      closedPoly.length >= 3
        ? screenPoints.filter((p) => lassoSelectedIds.has(p.cell.cell_id))
        : activeGatedIds.size > 0
          ? screenPoints.filter((p) => activeGatedIds.has(p.cell.cell_id))
          : screenPoints
    if (!gated.length) {
      v.u.notify('No gated cells to send to FlowCyto.')
      return
    }
    const effPx = effectivePixelSize(v.d, v.s)
    const cols = ['CellID', 'X_Axis', 'Y_Axis', 'Area', 'Circularity', 'Solidity']
    const flat = gated.flatMap((p) => [
      p.cell.cell_id,
      p.rawX,
      p.rawY,
      p.cell.area_um2,
      p.cell.circularity,
      p.cell.solidity,
    ])
    const { bytes } = writeFcsBinary({
      fcsVersion: '3.1',
      delimiter: '|',
      parameters: cols.map((shortName) => ({ shortName, displayName: shortName })),
      events: Float32Array.from(flat),
      provenance:
        effPx && v.d.sha256
          ? {
              imageId: 'source-' + v.d.sha256.slice(0, 12),
              imageSha256: v.d.sha256,
              pixelSizeUm: effPx,
              widthUm: v.d.width * effPx,
              heightUm: v.d.height * effPx,
            }
          : undefined,
    })
    const stem = v.d.name.replace(/\.[^.]+$/, '') || 'pixelogy'
    download(`${stem}-lasso-flowcyto.fcs`, new Blob([bytes.slice().buffer]))
    v.u.handoff(1)
  }

  function handoffSigCurve() {
    void handoffCsvToSigCurve(v)
      .then((res) => v.u.notify(`Sent ${res.fileName} to SigCurve`))
      .catch(() => v.u.handoff(0))
  }

  const xAxisLabel =
    plotKind === '2D PCA' && pcaResult
      ? `PC1 (${(pcaResult.varianceExplained[0] * 100).toFixed(1)}%)`
      : `${xFeature?.label ?? 'X'}${xScale !== 'Linear' ? ` (${xScale})` : ''}`
  const yAxisLabel =
    plotKind === '2D PCA' && pcaResult
      ? `PC2 (${(pcaResult.varianceExplained[1] * 100).toFixed(1)}%)`
      : `${yFeature?.label ?? 'Y'}${yScale !== 'Linear' ? ` (${yScale})` : ''}`

  const hexPath = (cx: number, cy: number, r: number) => {
    const pts: string[] = []
    for (let k = 0; k < 6; k++) {
      const a = (Math.PI / 3) * k - Math.PI / 6
      pts.push(`${(cx + r * Math.cos(a)).toFixed(1)},${(cy + r * Math.sin(a)).toFixed(1)}`)
    }
    return `M ${pts.join(' L ')} Z`
  }

  const violinGroups = useMemo(() => {
    if (plotKind !== 'Violin + Box') return null
    const posVals = screenPoints.filter((p) => activeGatedIds.has(p.cell.cell_id)).map((p) => p.ty).sort((a, b) => a - b)
    const negVals = screenPoints.filter((p) => !activeGatedIds.has(p.cell.cell_id)).map((p) => p.ty).sort((a, b) => a - b)
    return [
      { label: 'Gated (+)', vals: posVals, cx: PAD_L + INNER_W * 0.3, color: GATED_AMBER },
      { label: 'Other (−)', vals: negVals, cx: PAD_L + INNER_W * 0.7, color: UNGATED_SLATE },
    ]
  }, [plotKind, screenPoints, activeGatedIds])

  return (
    <div className="card stack" data-testid="linked-plot-panel" aria-label="Bidirectional biaxial cell explorer">
      <div className="row">
        <strong>Biaxial Explorer</strong>
        <span className="tag">{cells.length} cells</span>
        {v.selectedId > 0 && (
          <span className="tag" style={{ borderColor: ROYAL_BLUE, color: ROYAL_BLUE }}>
            Cell #{v.selectedId}
          </span>
        )}
      </div>

      {!cells.length ? (
        <small>Segment cells (Spatial IF or Fluorescence auto-gate) to enable interactive biaxial exploration.</small>
      ) : (
        <>
          <div className="segment" role="group" aria-label="Plot type">
            {(['Scatter', 'Hexbin Density', 'Violin + Box', '2D PCA'] as PlotKind[]).map((kind) => (
              <button
                key={kind}
                type="button"
                className={plotKind === kind ? 'active' : ''}
                onClick={() => setPlotKind(kind)}
              >
                {kind === 'Hexbin Density' ? 'Hexbin' : kind === 'Violin + Box' ? 'Violin' : kind}
              </button>
            ))}
          </div>

          {plotKind !== '2D PCA' && (
            <div className="stack" style={{ gap: 4 }}>
              <div className="row" style={{ gap: 4 }}>
                <small style={{ width: 14 }}>X</small>
                <select
                  aria-label="X axis feature"
                  className="grow"
                  value={xFeature?.id ?? ''}
                  onChange={(e) => {
                    setXFeatureId(e.target.value)
                    clearLasso()
                  }}
                >
                  {featureCatalog.map((f) => (
                    <option key={f.id} value={f.id}>
                      {f.label}
                    </option>
                  ))}
                </select>
                <select
                  aria-label="X axis scale"
                  value={xScale}
                  onChange={(e) => {
                    setXScale(e.target.value as ScaleTransform)
                    clearLasso()
                  }}
                >
                  {(['Linear', 'Log10', 'Asinh'] as ScaleTransform[]).map((sc) => (
                    <option key={sc}>{sc}</option>
                  ))}
                </select>
              </div>
              <div className="row" style={{ gap: 4 }}>
                <small style={{ width: 14 }}>Y</small>
                <select
                  aria-label="Y axis feature"
                  className="grow"
                  value={yFeature?.id ?? ''}
                  onChange={(e) => {
                    setYFeatureId(e.target.value)
                    clearLasso()
                  }}
                >
                  {featureCatalog.map((f) => (
                    <option key={f.id} value={f.id}>
                      {f.label}
                    </option>
                  ))}
                </select>
                <select
                  aria-label="Y axis scale"
                  value={yScale}
                  onChange={(e) => {
                    setYScale(e.target.value as ScaleTransform)
                    clearLasso()
                  }}
                >
                  {(['Linear', 'Log10', 'Asinh'] as ScaleTransform[]).map((sc) => (
                    <option key={sc}>{sc}</option>
                  ))}
                </select>
              </div>
            </div>
          )}

          {plotKind !== 'Violin + Box' && (
            <div className="row" style={{ gap: 4, flexWrap: 'wrap' }}>
              <button
                type="button"
                className={lassoMode === 'select' ? 'active' : 'secondary'}
                onClick={() => {
                  setLassoMode('select')
                  setDraftPoly([])
                }}
              >
                <MousePointer2 size={12} /> Pick Cell
              </button>
              <button
                type="button"
                className={lassoMode === 'polygon' ? 'active' : 'secondary'}
                onClick={() => {
                  setLassoMode('polygon')
                  setClosedPoly([])
                  setDraftPoly([])
                }}
              >
                <Lasso size={12} /> Polygon
              </button>
              <button
                type="button"
                className={lassoMode === 'freehand' ? 'active' : 'secondary'}
                onClick={() => {
                  setLassoMode('freehand')
                  setClosedPoly([])
                  setDraftPoly([])
                }}
              >
                <Crosshair size={12} /> Freehand
              </button>
              {lassoMode === 'polygon' && draftPoly.length >= 3 && (
                <button type="button" className="primary" onClick={() => finalizePolygon(draftPoly)}>
                  Close Gate
                </button>
              )}
              {(closedPoly.length >= 3 || draftPoly.length > 0) && (
                <button type="button" className="secondary" title="Clear lasso gate" onClick={clearLasso}>
                  <RotateCcw size={12} />
                </button>
              )}
            </div>
          )}

          <svg
            ref={svgRef}
            viewBox={`0 0 ${PLOT_W} ${PLOT_H}`}
            style={{
              width: '100%',
              height: 'auto',
              background: 'var(--well)',
              border: '1px solid var(--line)',
              borderRadius: 5,
              cursor: lassoMode === 'select' ? 'default' : 'crosshair',
              userSelect: 'none',
            }}
            aria-label="Interactive biaxial single-cell plot"
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
          >
            {/* Gridlines */}
            {[0, 0.25, 0.5, 0.75, 1].map((frac) => (
              <g key={frac}>
                <line
                  x1={PAD_L}
                  x2={PAD_L + INNER_W}
                  y1={PAD_T + frac * INNER_H}
                  y2={PAD_T + frac * INNER_H}
                  stroke="var(--line)"
                  strokeWidth="0.75"
                />
                {plotKind !== 'Violin + Box' && (
                  <line
                    x1={PAD_L + frac * INNER_W}
                    x2={PAD_L + frac * INNER_W}
                    y1={PAD_T}
                    y2={PAD_T + INNER_H}
                    stroke="var(--line)"
                    strokeWidth="0.75"
                  />
                )}
              </g>
            ))}

            {/* Plot body */}
            {plotKind === 'Hexbin Density' &&
              hexbins.map((bin, idx) => (
                <path
                  key={idx}
                  d={hexPath(bin.cx, bin.cy, bin.r - 0.6)}
                  fill={viridisColor(bin.norm)}
                  fillOpacity={0.86}
                  stroke="var(--well)"
                  strokeWidth="0.5"
                  onClick={() => {
                    if (lassoMode !== 'select') return
                    const first = cells.find((c) => c.cell_id === bin.cellIds[0])
                    if (first) selectCell(first)
                  }}
                >
                  <title>{`${bin.count} cell(s)`}</title>
                </path>
              ))}

            {plotKind === 'Violin + Box' &&
              violinGroups?.map((grp) => {
                const q1 = quantileSorted(grp.vals, 0.25)
                const med = quantileSorted(grp.vals, 0.5)
                const q3 = quantileSorted(grp.vals, 0.75)
                const lo = grp.vals[0] ?? 0
                const hi = grp.vals[grp.vals.length - 1] ?? 0
                const pathD = buildViolinPath(grp.vals, grp.cx, 32, sy, domain.yMin, domain.yMax)
                return (
                  <g key={grp.label}>
                    {pathD && <path d={pathD} fill={grp.color} fillOpacity={0.28} stroke={grp.color} strokeWidth="1" />}
                    {grp.vals.length >= 2 && (
                      <>
                        <line x1={grp.cx} x2={grp.cx} y1={sy(lo)} y2={sy(hi)} stroke="var(--text)" strokeWidth="1" />
                        <rect
                          x={grp.cx - 7}
                          y={sy(q3)}
                          width={14}
                          height={Math.max(2, sy(q1) - sy(q3))}
                          fill={grp.color}
                          fillOpacity={0.75}
                          stroke="var(--text)"
                          strokeWidth="0.8"
                        />
                        <line
                          x1={grp.cx - 7}
                          x2={grp.cx + 7}
                          y1={sy(med)}
                          y2={sy(med)}
                          stroke="#ffffff"
                          strokeWidth="1.5"
                        />
                      </>
                    )}
                    <text x={grp.cx} y={PLOT_H - 12} textAnchor="middle" fontSize="8" fill="var(--muted)">
                      {grp.label} ({grp.vals.length})
                    </text>
                  </g>
                )
              })}

            {(plotKind === 'Scatter' || plotKind === '2D PCA') &&
              screenPoints.map((pt) => {
                const isSelected = pt.cell.cell_id === v.selectedId
                const isGated = activeGatedIds.has(pt.cell.cell_id)
                return (
                  <circle
                    key={pt.cell.cell_id}
                    cx={pt.sx}
                    cy={pt.sy}
                    r={isSelected ? 4.4 : 2.4}
                    fill={isSelected ? ROYAL_BLUE : isGated ? GATED_AMBER : UNGATED_SLATE}
                    fillOpacity={isSelected ? 1 : isGated ? 0.92 : 0.6}
                    stroke={isSelected ? '#ffffff' : 'none'}
                    strokeWidth={isSelected ? 1.2 : 0}
                    style={{ cursor: lassoMode === 'select' ? 'pointer' : 'crosshair' }}
                    data-cell-id={pt.cell.cell_id}
                    onMouseEnter={() => setHoveredCellId(pt.cell.cell_id)}
                    onMouseLeave={() => setHoveredCellId((cur) => (cur === pt.cell.cell_id ? null : cur))}
                    onClick={(ev) => {
                      if (lassoMode !== 'select') return
                      ev.stopPropagation()
                      selectCell(pt.cell)
                    }}
                  />
                )
              })}

            {/* Image -> Plot royal-blue #0057E7 halo + crosshair readout */}
            {selectedPoint && (
              <g pointerEvents="none" data-testid="selected-cell-crosshair">
                {plotKind !== 'Violin + Box' && (
                  <line
                    x1={selectedPoint.sx}
                    x2={selectedPoint.sx}
                    y1={PAD_T}
                    y2={PAD_T + INNER_H}
                    stroke={ROYAL_BLUE}
                    strokeWidth="0.9"
                    strokeDasharray="3 2"
                  />
                )}
                <line
                  x1={PAD_L}
                  x2={PAD_L + INNER_W}
                  y1={selectedPoint.sy}
                  y2={selectedPoint.sy}
                  stroke={ROYAL_BLUE}
                  strokeWidth="0.9"
                  strokeDasharray="3 2"
                />
                {plotKind !== 'Violin + Box' && (
                  <>
                    <circle
                      cx={selectedPoint.sx}
                      cy={selectedPoint.sy}
                      r="8"
                      fill="none"
                      stroke={ROYAL_BLUE}
                      strokeWidth="1.8"
                    />
                    <circle
                      cx={selectedPoint.sx}
                      cy={selectedPoint.sy}
                      r="3.2"
                      fill={ROYAL_BLUE}
                      stroke="#ffffff"
                      strokeWidth="1.1"
                    />
                  </>
                )}
              </g>
            )}

            {/* Active / Draft Lasso Polygon */}
            {closedPoly.length >= 3 && (
              <polygon
                points={closedPoly.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ')}
                fill={GATED_AMBER}
                fillOpacity={0.14}
                stroke={GATED_AMBER}
                strokeWidth="1.4"
              />
            )}
            {draftPoly.length >= 2 && (
              <polyline
                points={draftPoly.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ')}
                fill="none"
                stroke={GATED_AMBER}
                strokeWidth="1.3"
                strokeDasharray="3 2"
              />
            )}
            {draftPoly.map((p, idx) => (
              <circle key={idx} cx={p.x} cy={p.y} r="2.2" fill={GATED_AMBER} />
            ))}

            {/* Axes labels & min/max ticks */}
            <g fill="var(--muted)" fontSize="7.5">
              <text x={PAD_L - 3} y={PAD_T + 5} textAnchor="end">
                {fmtNum(domain.yMax)}
              </text>
              <text x={PAD_L - 3} y={PAD_T + INNER_H} textAnchor="end">
                {fmtNum(domain.yMin)}
              </text>
              {plotKind !== 'Violin + Box' && (
                <>
                  <text x={PAD_L} y={PLOT_H - 12} textAnchor="start">
                    {fmtNum(domain.xMin)}
                  </text>
                  <text x={PAD_L + INNER_W} y={PLOT_H - 12} textAnchor="end">
                    {fmtNum(domain.xMax)}
                  </text>
                  <text x={PAD_L + INNER_W / 2} y={PLOT_H - 3} textAnchor="middle" fill="var(--sub)">
                    {xAxisLabel.slice(0, 34)}
                  </text>
                </>
              )}
              <text
                x="10"
                y={PAD_T + INNER_H / 2}
                textAnchor="middle"
                fill="var(--sub)"
                transform={`rotate(-90 10 ${PAD_T + INNER_H / 2})`}
              >
                {yAxisLabel.slice(0, 26)}
              </text>
            </g>
          </svg>

          {(selectedPoint || hoveredPoint) && (
            <small className="mono" style={{ color: selectedPoint ? ROYAL_BLUE : 'var(--sub)' }}>
              {selectedPoint
                ? `Selected #${selectedPoint.cell.cell_id} · X ${fmtNum(selectedPoint.rawX)} · Y ${fmtNum(selectedPoint.rawY)} · (${selectedPoint.cell.centroid_x_px.toFixed(0)}, ${selectedPoint.cell.centroid_y_px.toFixed(0)}) px`
                : hoveredPoint
                  ? `Hover #${hoveredPoint.cell.cell_id} · X ${fmtNum(hoveredPoint.rawX)} · Y ${fmtNum(hoveredPoint.rawY)}`
                  : ''}
            </small>
          )}

          <div className="metrics" data-testid="lasso-subpop-stats">
            <div>
              <small>{closedPoly.length >= 3 ? 'Lasso Gate' : 'Active Gate'}</small>
              <strong>
                n={subpopStats.n} ({subpopStats.pctOfTotal.toFixed(1)}%)
              </strong>
            </div>
            <div>
              <small>X Med (IQR)</small>
              <strong>
                {fmtNum(subpopStats.xMedian)} ({fmtNum(subpopStats.xIqr)})
              </strong>
            </div>
            <div>
              <small>Y Med (IQR)</small>
              <strong>
                {fmtNum(subpopStats.yMedian)} ({fmtNum(subpopStats.yIqr)})
              </strong>
            </div>
          </div>

          <div className="row" style={{ gap: 4, flexWrap: 'wrap' }}>
            <button type="button" className="secondary" onClick={exportGatedCsv}>
              <Download size={12} /> Export Gated CSV
            </button>
            <button type="button" className="secondary" onClick={handoffFlowCyto}>
              <Upload size={12} /> FlowCyto
            </button>
            <button type="button" className="secondary" onClick={handoffSigCurve}>
              <Upload size={12} /> SigCurve
            </button>
          </div>
        </>
      )}
    </div>
  )
}
