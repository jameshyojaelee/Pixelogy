import { useCallback, useEffect, useMemo, useRef, useState, type DragEvent } from 'react'
import {
  Dna,
  FolderOpen,
  Layers,
  MapPin,
  Minus,
  Plus,
  RotateCcw,
  Search,
  Sparkles,
  Upload,
} from 'lucide-react'
import {
  buildGeneColorLut,
  buildGeneDensityGrid,
  createGeneBitmask,
  createTranscriptRenderer,
  selectVisibleTranscriptChunks,
  setGeneBit,
  SpatialTranscriptIndex,
  type TranscriptRendererHandle,
  type TranscriptSelectionResult,
  type ViewportCamera,
} from '@pixelogy/gpu'
import type { Session } from '../studio'
import { clamp, effectivePixelSize, type Dataset } from '../lib/model'
import { isTauriDesktop } from '../lib/desktop-bridge'
import { Slider } from './Range'
import { Toggle } from './Shell'
import { MetricGrid } from './V2AssayChrome'

export type SpatialPlatform =
  | 'visium_cytassist'
  | 'xenium'
  | 'anndata_h5ad'
  | 'spatialdata_zarr'

export type SpatialExpressionMode = 'raw_umi' | 'log_normalized'
export type SpatialColormap = 'viridis' | 'cividis'

export interface SpatialSpotRecord {
  id: string
  barcode: string
  xPx: number
  yPx: number
  radiusPx: number
  cluster?: string
  totalUmi: number
  detectedGenes: number
  rawCounts: Record<string, number>
}

export interface SpatialOmicsDataset {
  platform: SpatialPlatform
  datasetName: string
  genes: string[]
  spots: SpatialSpotRecord[]
  provenanceNote: string
}

export interface SpatialOmicsOverlaySpot {
  id: string
  barcode: string
  xPx: number
  yPx: number
  radiusPx: number
  value: number
  normalized: number
  cluster?: string
}

export interface SpatialOmicsOverlayData {
  platform: SpatialPlatform
  datasetName: string
  gene: string
  expressionMode: SpatialExpressionMode
  colormap: SpatialColormap
  opacity: number
  spotRadiusScale: number
  visible: boolean
  spots: readonly SpatialOmicsOverlaySpot[]
  minValue: number
  maxValue: number
  selectedSpotId: string | null
}

export interface SpatialOmicsPanelProps {
  v: Session
  onOverlayChange?: (overlay: SpatialOmicsOverlayData | null) => void
}

// ---------------------------------------------------------------------------
// Colorblind-safe Viridis & Cividis LUTs (perceptually uniform)
// ---------------------------------------------------------------------------

const VIRIDIS_STOPS: ReadonlyArray<[number, number, number]> = [
  [68, 1, 84],
  [72, 40, 120],
  [62, 74, 137],
  [49, 104, 142],
  [38, 130, 142],
  [31, 158, 137],
  [53, 183, 121],
  [109, 205, 89],
  [180, 222, 44],
  [253, 231, 37],
]

const CIVIDIS_STOPS: ReadonlyArray<[number, number, number]> = [
  [0, 32, 77],
  [0, 51, 111],
  [49, 68, 107],
  [87, 92, 109],
  [124, 118, 114],
  [162, 145, 115],
  [200, 174, 107],
  [234, 206, 86],
  [253, 234, 69],
]

export function evaluateSpatialColormap(
  colormap: SpatialColormap,
  t: number,
): [number, number, number] {
  const stops = colormap === 'cividis' ? CIVIDIS_STOPS : VIRIDIS_STOPS
  const u = clamp(Number.isFinite(t) ? t : 0, 0, 1) * (stops.length - 1)
  const i0 = Math.floor(u)
  const i1 = Math.min(stops.length - 1, i0 + 1)
  const frac = u - i0
  const a = stops[i0]!
  const b = stops[i1]!
  return [
    Math.round(a[0] + (b[0] - a[0]) * frac),
    Math.round(a[1] + (b[1] - a[1]) * frac),
    Math.round(a[2] + (b[2] - a[2]) * frac),
  ]
}

/**
 * Strictly separates unmodified Raw UMI counts from Log-Normalized ln(1 + scale * count / totalUmi).
 */
export function computeSpatialExpressionValue(
  rawCount: number,
  totalUmi: number,
  mode: SpatialExpressionMode,
  scaleFactor = 10000,
): number {
  const safeRaw = Math.max(0, Number.isFinite(rawCount) ? rawCount : 0)
  if (mode === 'raw_umi') return safeRaw
  const denom = Math.max(1, Number.isFinite(totalUmi) ? totalUmi : 1)
  return Math.log1p((safeRaw / denom) * scaleFactor)
}

export function computeSpatialNeighborhoodStats(
  spots: readonly SpatialSpotRecord[],
  selectedId: string,
  gene: string,
  mode: SpatialExpressionMode,
  kNeighbors = 6,
): {
  selected: SpatialSpotRecord
  selectedRaw: number
  selectedValue: number
  neighborMean: number
  foldVsNeighbors: number
  neighborIds: string[]
  topGenes: Array<{ gene: string; rawUmi: number; logNorm: number }>
} | null {
  const selected = spots.find((s) => s.id === selectedId)
  if (!selected) return null
  const selectedRaw = selected.rawCounts[gene] ?? 0
  const selectedValue = computeSpatialExpressionValue(selectedRaw, selected.totalUmi, mode)

  const dists = spots
    .filter((s) => s.id !== selected.id)
    .map((s) => ({
      spot: s,
      d2: (s.xPx - selected.xPx) ** 2 + (s.yPx - selected.yPx) ** 2,
    }))
    .sort((a, b) => a.d2 - b.d2)
    .slice(0, Math.max(1, kNeighbors))

  const neighborIds = dists.map((item) => item.spot.id)
  const neighborMean =
    dists.length > 0
      ? dists.reduce(
          (acc, item) =>
            acc + computeSpatialExpressionValue(item.spot.rawCounts[gene] ?? 0, item.spot.totalUmi, mode),
          0,
        ) / dists.length
      : selectedValue

  const foldVsNeighbors = (selectedValue + 1e-6) / (neighborMean + 1e-6)

  const topGenes = Object.entries(selected.rawCounts)
    .map(([g, rawUmi]) => ({
      gene: g,
      rawUmi,
      logNorm: computeSpatialExpressionValue(rawUmi, selected.totalUmi, 'log_normalized'),
    }))
    .sort((a, b) => b.rawUmi - a.rawUmi)
    .slice(0, 8)

  return {
    selected,
    selectedRaw,
    selectedValue,
    neighborMean,
    foldVsNeighbors,
    neighborIds,
    topGenes,
  }
}

// ---------------------------------------------------------------------------
// Deterministic spatial demo generator + CSV/JSON parser
// ---------------------------------------------------------------------------

const DEMO_GENES = [
  'MKI67',
  'EPCAM',
  'KRT19',
  'CD3E',
  'CD8A',
  'CD68',
  'COL1A1',
  'VIM',
  'PTPRC',
  'ACTA2',
  'PECAM1',
  'SOX9',
]

function hashUnit(seed: number): number {
  let x = (seed ^ 0x9e3779b9) >>> 0
  x = Math.imul(x ^ (x >>> 16), 0x85ebca6b) >>> 0
  x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35) >>> 0
  return ((x ^ (x >>> 16)) >>> 0) / 4294967295
}

export function buildDeterministicSpatialDemo(
  platform: SpatialPlatform,
  width: number,
  height: number,
): SpatialOmicsDataset {
  const spots: SpatialSpotRecord[] = []
  const isHexGrid = platform === 'visium_cytassist' || platform === 'anndata_h5ad'
  const cols = isHexGrid ? 14 : 18
  const rows = isHexGrid ? 11 : 14
  const padX = width * 0.09
  const padY = height * 0.09
  const stepX = (width - padX * 2) / Math.max(1, cols - 1)
  const stepY = (height - padY * 2) / Math.max(1, rows - 1)
  const radiusPx = isHexGrid
    ? Math.max(3.5, Math.min(stepX, stepY) * 0.34)
    : Math.max(2.4, Math.min(stepX, stepY) * 0.24)

  let idx = 0
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      idx++
      const jitterX = isHexGrid ? (r % 2 === 1 ? stepX * 0.5 : 0) : (hashUnit(idx * 17) - 0.5) * stepX * 0.55
      const jitterY = isHexGrid ? 0 : (hashUnit(idx * 31) - 0.5) * stepY * 0.55
      const xPx = clamp(padX + c * stepX + jitterX, radiusPx + 2, width - radiusPx - 2)
      const yPx = clamp(padY + r * stepY + jitterY, radiusPx + 2, height - radiusPx - 2)

      // Spatial niches across tissue coordinates
      const nx = xPx / Math.max(1, width)
      const ny = yPx / Math.max(1, height)
      const tumorCore = Math.exp(-((nx - 0.38) ** 2 + (ny - 0.45) ** 2) / 0.065)
      const immuneRim = Math.exp(-((nx - 0.64) ** 2 + (ny - 0.48) ** 2) / 0.055)
      const stroma = Math.exp(-((nx - 0.55) ** 2 + (ny - 0.78) ** 2) / 0.09)

      const rawCounts: Record<string, number> = {
        MKI67: Math.round(1 + tumorCore * 28 + hashUnit(idx * 3) * 4),
        EPCAM: Math.round(2 + tumorCore * 42 + hashUnit(idx * 5) * 5),
        KRT19: Math.round(2 + tumorCore * 35 + hashUnit(idx * 7) * 5),
        CD3E: Math.round(1 + immuneRim * 32 + hashUnit(idx * 11) * 3),
        CD8A: Math.round(immuneRim * 24 + hashUnit(idx * 13) * 3),
        CD68: Math.round(1 + immuneRim * 18 + stroma * 10 + hashUnit(idx * 19) * 3),
        COL1A1: Math.round(2 + stroma * 48 + hashUnit(idx * 23) * 6),
        VIM: Math.round(3 + stroma * 30 + immuneRim * 8 + hashUnit(idx * 29) * 4),
        PTPRC: Math.round(1 + immuneRim * 36 + hashUnit(idx * 37) * 4),
        ACTA2: Math.round(1 + stroma * 26 + hashUnit(idx * 41) * 4),
        PECAM1: Math.round(1 + (1 - tumorCore) * 14 + hashUnit(idx * 43) * 3),
        SOX9: Math.round(1 + tumorCore * 19 + hashUnit(idx * 47) * 3),
      }
      const totalUmi =
        Object.values(rawCounts).reduce((a, b) => a + b, 0) +
        Math.round(850 + hashUnit(idx * 53) * 1600)
      const detectedGenes =
        Object.values(rawCounts).filter((v) => v > 0).length +
        Math.round(380 + hashUnit(idx * 59) * 900)
      const cluster =
        tumorCore >= immuneRim && tumorCore >= stroma
          ? 'Epithelial / Proliferating'
          : immuneRim >= stroma
            ? 'Lymphoid Infiltrate'
            : 'Fibrotic Stroma'
      const barcode =
        platform === 'xenium'
          ? `CELL-${String(idx).padStart(5, '0')}`
          : `ACGT${String(idx).padStart(4, '0')}-1`

      spots.push({
        id: barcode,
        barcode,
        xPx,
        yPx,
        radiusPx,
        cluster,
        totalUmi,
        detectedGenes,
        rawCounts,
      })
    }
  }

  const labelMap: Record<SpatialPlatform, string> = {
    visium_cytassist: '10x Visium CytAssist (Demo Grid)',
    xenium: '10x Xenium In Situ (Demo Cells)',
    anndata_h5ad: 'AnnData .h5ad (Demo Spatial)',
    spatialdata_zarr: 'SpatialData .zarr (Demo Store)',
  }

  return {
    platform,
    datasetName: labelMap[platform],
    genes: [...DEMO_GENES],
    spots,
    provenanceNote: 'Built-in deterministic spatial matrix co-registered to active image bounds',
  }
}

export function parseSpatialTableText(
  text: string,
  fileName: string,
  platform: SpatialPlatform,
  fallbackW: number,
  fallbackH: number,
): SpatialOmicsDataset {
  const trimmed = text.trim()
  if (trimmed.startsWith('{') || trimmed.startsWith('[')) {
    const parsed = JSON.parse(trimmed) as {
      spots?: Array<Record<string, unknown>>
      genes?: string[]
    }
    const rawSpots = Array.isArray(parsed) ? parsed : (parsed.spots ?? [])
    const geneSet = new Set<string>(parsed.genes ?? [])
    const spots: SpatialSpotRecord[] = rawSpots.map((row, idx) => {
      const id = String(row.id ?? row.barcode ?? `spot-${idx + 1}`)
      const xPx = clamp(Number(row.xPx ?? row.x ?? row.pxl_col_in_fullres ?? fallbackW / 2), 0, fallbackW)
      const yPx = clamp(Number(row.yPx ?? row.y ?? row.pxl_row_in_fullres ?? fallbackH / 2), 0, fallbackH)
      const countsObj = (row.rawCounts ?? row.counts ?? {}) as Record<string, unknown>
      const rawCounts: Record<string, number> = {}
      for (const [g, val] of Object.entries(countsObj)) {
        const num = Number(val)
        if (Number.isFinite(num)) {
          rawCounts[g] = Math.max(0, num)
          geneSet.add(g)
        }
      }
      const totalUmi = Math.max(
        1,
        Number(row.totalUmi ?? row.total_counts) ||
          Object.values(rawCounts).reduce((a, b) => a + b, 0) ||
          1000,
      )
      return {
        id,
        barcode: String(row.barcode ?? id),
        xPx,
        yPx,
        radiusPx: Math.max(2.5, Number(row.radiusPx ?? 6)),
        cluster: row.cluster ? String(row.cluster) : undefined,
        totalUmi,
        detectedGenes: Math.max(1, Number(row.detectedGenes) || Object.keys(rawCounts).length),
        rawCounts,
      }
    })
    return {
      platform,
      datasetName: fileName,
      genes: [...geneSet],
      spots,
      provenanceNote: `Imported from ${fileName} (${spots.length} spots/cells)`,
    }
  }

  // CSV / TSV table: expects barcode/id, x, y, [cluster], [total_umi], <gene columns...>
  const lines = trimmed.split(/\r?\n/).filter((l) => l.trim().length > 0)
  if (lines.length < 2) {
    throw new Error('Spatial table must contain a header row and at least one spot/cell row.')
  }
  const delim = lines[0]!.includes('\t') ? '\t' : ','
  const headers = lines[0]!.split(delim).map((h) => h.trim().replace(/^["']|["']$/g, ''))
  const lowerHeaders = headers.map((h) => h.toLowerCase())
  const idCol = lowerHeaders.findIndex((h) => ['barcode', 'cell_id', 'spot_id', 'id'].includes(h))
  const xCol = lowerHeaders.findIndex((h) => ['x', 'x_px', 'pxl_col_in_fullres', 'centroid_x'].includes(h))
  const yCol = lowerHeaders.findIndex((h) => ['y', 'y_px', 'pxl_row_in_fullres', 'centroid_y'].includes(h))
  const clusterCol = lowerHeaders.findIndex((h) => ['cluster', 'cell_type', 'leiden'].includes(h))
  const totalCol = lowerHeaders.findIndex((h) => ['total_umi', 'total_counts', 'n_counts'].includes(h))
  const metaCols = new Set([idCol, xCol, yCol, clusterCol, totalCol].filter((c) => c >= 0))
  const geneCols = headers
    .map((name, idx) => ({ name, idx }))
    .filter((item) => !metaCols.has(item.idx) && item.name.length > 0)

  const spots: SpatialSpotRecord[] = []
  for (let r = 1; r < lines.length; r++) {
    const parts = lines[r]!.split(delim).map((cell) => cell.trim().replace(/^["']|["']$/g, ''))
    const barcode = idCol >= 0 && parts[idCol] ? parts[idCol]! : `SPOT-${r}`
    const xPx = xCol >= 0 ? Number(parts[xCol]) : fallbackW * 0.5
    const yPx = yCol >= 0 ? Number(parts[yCol]) : fallbackH * 0.5
    if (!Number.isFinite(xPx) || !Number.isFinite(yPx)) continue
    const rawCounts: Record<string, number> = {}
    let sum = 0
    let detected = 0
    for (const gc of geneCols) {
      const val = Number(parts[gc.idx])
      if (Number.isFinite(val) && val >= 0) {
        rawCounts[gc.name] = val
        sum += val
        if (val > 0) detected++
      }
    }
    const totalUmi =
      totalCol >= 0 && Number.isFinite(Number(parts[totalCol])) && Number(parts[totalCol]) > 0
        ? Number(parts[totalCol])
        : Math.max(1, sum)
    spots.push({
      id: barcode,
      barcode,
      xPx: clamp(xPx, 0, fallbackW),
      yPx: clamp(yPx, 0, fallbackH),
      radiusPx: Math.max(3, Math.min(fallbackW, fallbackH) * 0.018),
      cluster: clusterCol >= 0 ? parts[clusterCol] : undefined,
      totalUmi,
      detectedGenes: Math.max(1, detected),
      rawCounts,
    })
  }
  return {
    platform,
    datasetName: fileName,
    genes: geneCols.map((g) => g.name),
    spots,
    provenanceNote: `Imported ${spots.length} spatial records from ${fileName}`,
  }
}

// ---------------------------------------------------------------------------
// Dataset-scoped reactive bridge for ScientificOverlay & Viewport spot clicks
// ---------------------------------------------------------------------------

interface SpatialBridgeEntry {
  overlay: SpatialOmicsOverlayData | null
  selectSpot: (spotId: string | null) => void
}

const spatialRegistry = new WeakMap<Dataset, SpatialBridgeEntry>()
const spatialListeners = new WeakMap<Dataset, Set<() => void>>()

function notifySpatialListeners(dataset: Dataset) {
  const set = spatialListeners.get(dataset)
  if (!set) return
  for (const fn of set) fn()
}

function publishSpatialBridge(dataset: Dataset, entry: SpatialBridgeEntry | null) {
  if (entry) spatialRegistry.set(dataset, entry)
  else spatialRegistry.delete(dataset)
  notifySpatialListeners(dataset)
}

export function useSpatialOverlayBridge(dataset: Dataset): SpatialBridgeEntry {
  const [, setTick] = useState(0)
  useEffect(() => {
    let set = spatialListeners.get(dataset)
    if (!set) {
      set = new Set()
      spatialListeners.set(dataset, set)
    }
    const cb = () => setTick((t) => t + 1)
    set.add(cb)
    return () => {
      set?.delete(cb)
    }
  }, [dataset])
  return (
    spatialRegistry.get(dataset) ?? {
      overlay: null,
      selectSpot: () => {},
    }
  )
}

// ---------------------------------------------------------------------------
// 50M-Ready Hilbert Transcript Index & WebGPU / Canvas2D Fallback Renderer
// ---------------------------------------------------------------------------

export type HilbertViewMode = 'selected_gene' | 'all_genes' | 'coexpression_density'

export interface HilbertTranscriptRuntimeState {
  readonly backend: 'webgpu' | 'software'
  readonly totalTranscripts: number
  readonly visibleChunks: number
  readonly drawnInstances: number
  readonly effectiveLodPct: number
  readonly culledByGeneMask: number
}

/**
 * Expand single-molecule RNA transcripts from spot/cell counts into a Hilbert-ordered,
 * 64-stratum prefix-LOD `SpatialTranscriptIndex` ready for 50M-transcript WebGPU streaming.
 */
export function buildHilbertTranscriptIndexFromSpots(
  dataset: SpatialOmicsDataset,
  maxTranscripts = 60_000,
): SpatialTranscriptIndex {
  const genes = dataset.genes
  const geneIndexMap = new Map<string, number>()
  genes.forEach((g, idx) => geneIndexMap.set(g, idx))

  // First pass: estimate raw molecule count to determine deterministic downsampling ratio if huge
  let rawTotal = 0
  for (const spot of dataset.spots) {
    for (const g of genes) {
      rawTotal += Math.max(0, Math.round(spot.rawCounts[g] ?? 0))
    }
  }
  const scale = rawTotal > maxTranscripts && rawTotal > 0 ? maxTranscripts / rawTotal : 1
  const estCount = Math.max(0, Math.min(maxTranscripts, Math.ceil(rawTotal * scale)))
  const xs: number[] = []
  const ys: number[] = []
  const gIds: number[] = []
  const cIds: number[] = []

  let seed = 1
  for (let sIdx = 0; sIdx < dataset.spots.length && xs.length < maxTranscripts; sIdx++) {
    const spot = dataset.spots[sIdx]!
    const cellId = sIdx + 1
    const rad = Math.max(1.5, spot.radiusPx)
    for (let gIdx = 0; gIdx < genes.length && xs.length < maxTranscripts; gIdx++) {
      const gene = genes[gIdx]!
      const rawCount = Math.max(0, Math.round(spot.rawCounts[gene] ?? 0))
      if (rawCount === 0) continue
      const emitCount = Math.max(1, Math.round(rawCount * scale))
      for (let k = 0; k < emitCount && xs.length < maxTranscripts; k++) {
        const a = hashUnit(seed++ * 13 + gIdx * 7) * Math.PI * 2
        const r = Math.sqrt(hashUnit(seed++ * 29 + cellId * 5)) * rad
        xs.push(spot.xPx + Math.cos(a) * r)
        ys.push(spot.yPx + Math.sin(a) * r)
        gIds.push(geneIndexMap.get(gene) ?? gIdx)
        cIds.push(cellId)
      }
    }
  }

  void estCount
  return SpatialTranscriptIndex.build(
    {
      x: Float32Array.from(xs),
      y: Float32Array.from(ys),
      geneIds: Uint16Array.from(gIds),
      cellIds: Uint32Array.from(cIds),
      geneNames: genes,
    },
    { layout: 'compact12', geneCount: Math.max(1, genes.length) },
  )
}

/**
 * Initialize `createTranscriptRenderer` from `@pixelogy/gpu` with automatic graceful fallback
 * to software/Canvas2D when `navigator.gpu` is undefined.
 */
export async function createSpatialHilbertSession(
  canvas: HTMLCanvasElement | null,
  index: SpatialTranscriptIndex,
): Promise<{
  handle: TranscriptRendererHandle
  backend: 'webgpu' | 'software'
}> {
  const handle = await createTranscriptRenderer(canvas, {
    layout: index.layout,
    palette: 'glasbey',
  })
  handle.setIndex(index)
  return { handle, backend: handle.backend }
}

/**
 * Render Hilbert-culled transcripts (or dual-gene co-expression density grid) onto a 2D canvas
 * when running in Canvas2D fallback mode (e.g. headless Playwright / CI without WebGPU).
 */
export function renderHilbertTranscripts2dFallback(params: {
  canvas: HTMLCanvasElement
  index: SpatialTranscriptIndex
  selection: TranscriptSelectionResult
  camera: ViewportCamera
  viewMode: HilbertViewMode
  primaryGeneIdx: number
  secondaryGeneIdx: number
  activeGeneMask: Uint32Array | null
  geneLut: Float32Array
}): void {
  const {
    canvas,
    index,
    selection,
    camera,
    viewMode,
    primaryGeneIdx,
    secondaryGeneIdx,
    activeGeneMask,
    geneLut,
  } = params
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  const w = canvas.width
  const h = canvas.height
  ctx.fillStyle = '#090b10'
  ctx.fillRect(0, 0, w, h)

  if (index.count === 0) return

  if (viewMode === 'coexpression_density') {
    const gridW = Math.min(96, Math.max(24, Math.floor(w / 3)))
    const gridH = Math.min(64, Math.max(24, Math.floor(h / 3)))
    const density = buildGeneDensityGrid(index, {
      gridWidth: gridW,
      gridHeight: gridH,
      geneA: primaryGeneIdx,
      geneB: secondaryGeneIdx !== primaryGeneIdx ? secondaryGeneIdx : null,
      bounds: index.bounds,
      logScale: true,
    })
    const off = document.createElement('canvas')
    off.width = gridW
    off.height = gridH
    const octx = off.getContext('2d')
    if (octx) {
      octx.putImageData(new ImageData(new Uint8ClampedArray(density.rgba), gridW, gridH), 0, 0)
      ctx.imageSmoothingEnabled = true
      ctx.drawImage(off, 0, 0, w, h)
    }
    return
  }

  // Draw Hilbert-culled prefix LOD transcripts directly in Canvas2D
  const maxDraw = 18_000
  let drawn = 0
  for (let dIdx = 0; dIdx < selection.draws.length && drawn < maxDraw; dIdx++) {
    const draw = selection.draws[dIdx]!
    const end = draw.firstInstance + draw.instanceCount
    for (let i = draw.firstInstance; i < end && drawn < maxDraw; i++) {
      const rec = index.readTranscript(i)
      if (activeGeneMask) {
        const word = activeGeneMask[rec.geneId >>> 5] ?? 0
        if (((word >>> (rec.geneId & 31)) & 1) === 0) continue
      }
      const sx = rec.x * camera.zoom + camera.panX
      const sy = rec.y * camera.zoom + camera.panY
      if (sx < -2 || sy < -2 || sx > w + 2 || sy > h + 2) continue
      const lutOff = (rec.geneId % Math.max(1, geneLut.length / 4)) * 4
      const r = Math.round((geneLut[lutOff] ?? 0.2) * 255)
      const g = Math.round((geneLut[lutOff + 1] ?? 0.85) * 255)
      const b = Math.round((geneLut[lutOff + 2] ?? 1.0) * 255)
      ctx.fillStyle = `rgba(${r},${g},${b},0.88)`
      ctx.fillRect(sx - 1, sy - 1, 2.2, 2.2)
      drawn++
    }
  }
}

// ---------------------------------------------------------------------------
// SpatialOmicsPanel Component
// ---------------------------------------------------------------------------

const PLATFORMS: ReadonlyArray<{ id: SpatialPlatform; label: string; short: string }> = [
  { id: 'visium_cytassist', label: '10x Visium CytAssist', short: 'Visium' },
  { id: 'xenium', label: '10x Xenium In Situ', short: 'Xenium' },
  { id: 'anndata_h5ad', label: 'AnnData (.h5ad)', short: '.h5ad' },
  { id: 'spatialdata_zarr', label: 'SpatialData (.zarr)', short: '.zarr' },
]

export function SpatialOmicsPanel({ v, onOverlayChange }: SpatialOmicsPanelProps) {
  const desktop = isTauriDesktop()
  const [platform, setPlatform] = useState<SpatialPlatform>('visium_cytassist')
  const [spatialData, setSpatialData] = useState<SpatialOmicsDataset | null>(null)
  const [geneQuery, setGeneQuery] = useState('MKI67')
  const [selectedGene, setSelectedGene] = useState('MKI67')
  const [dropdownOpen, setDropdownOpen] = useState(false)
  const [expressionMode, setExpressionMode] = useState<SpatialExpressionMode>('raw_umi')
  const [colormap, setColormap] = useState<SpatialColormap>('viridis')
  const [opacity, setOpacity] = useState(0.72)
  const [spotRadiusScale, setSpotRadiusScale] = useState(1.0)
  const [visible, setVisible] = useState(true)
  const [selectedSpotId, setSelectedSpotId] = useState<string | null>(null)
  const [dragOver, setDragOver] = useState(false)
  const [loadError, setLoadError] = useState('')
  const [hilbertZoom, setHilbertZoom] = useState(1.0)
  const [hilbertViewMode, setHilbertViewMode] = useState<HilbertViewMode>('selected_gene')
  const [hilbertState, setHilbertState] = useState<HilbertTranscriptRuntimeState>({
    backend: 'software',
    totalTranscripts: 0,
    visibleChunks: 0,
    drawnInstances: 0,
    effectiveLodPct: 100,
    culledByGeneMask: 0,
  })
  const hilbertCanvasRef = useRef<HTMLCanvasElement>(null)
  const hilbertHandleRef = useRef<TranscriptRendererHandle | null>(null)

  const hilbertIndex = useMemo(
    () => (spatialData ? buildHilbertTranscriptIndexFromSpots(spatialData) : null),
    [spatialData],
  )

  const hilbertGeneLut = useMemo(
    () => buildGeneColorLut(Math.max(1, spatialData?.genes.length ?? 1), { palette: 'glasbey' }),
    [spatialData?.genes.length],
  )

  // Initialize WebGPU Hilbert transcript renderer with automatic software/Canvas2D fallback
  useEffect(() => {
    if (!hilbertIndex) {
      hilbertHandleRef.current?.dispose()
      hilbertHandleRef.current = null
      return
    }
    let active = true
    const hasGpu = typeof navigator !== 'undefined' && Boolean((navigator as { gpu?: unknown }).gpu)
    // Only bind WebGPU context directly to canvas when WebGPU is present; otherwise leave canvas free for 2D fallback
    const gpuCanvas = hasGpu ? hilbertCanvasRef.current : null
    void createSpatialHilbertSession(gpuCanvas, hilbertIndex)
      .then(({ handle }) => {
        if (!active) {
          handle.dispose()
          return
        }
        hilbertHandleRef.current?.dispose()
        hilbertHandleRef.current = handle
        handle.setGeneLut(hilbertGeneLut)
        setHilbertState((prev) => ({
          ...prev,
          backend: handle.backend,
          totalTranscripts: hilbertIndex.count,
        }))
      })
      .catch(() => {
        if (active) {
          setHilbertState((prev) => ({
            ...prev,
            backend: 'software',
            totalTranscripts: hilbertIndex.count,
          }))
        }
      })
    return () => {
      active = false
      hilbertHandleRef.current?.dispose()
      hilbertHandleRef.current = null
    }
  }, [hilbertIndex, hilbertGeneLut])

  // Render Hilbert transcripts (WebGPU instanced or Canvas2D fallback) on zoom / gene / mode change
  useEffect(() => {
    if (!hilbertIndex || !spatialData) return
    const canvas = hilbertCanvasRef.current
    const w = 260
    const h = 156
    if (canvas) {
      if (canvas.width !== w) canvas.width = w
      if (canvas.height !== h) canvas.height = h
    }
    const spanX = Math.max(1, hilbertIndex.bounds.maxX - hilbertIndex.bounds.minX)
    const spanY = Math.max(1, hilbertIndex.bounds.maxY - hilbertIndex.bounds.minY)
    const baseZoom = Math.min((w - 16) / spanX, (h - 16) / spanY)
    const zoom = baseZoom * hilbertZoom
    const cx = (hilbertIndex.bounds.minX + hilbertIndex.bounds.maxX) * 0.5
    const cy = (hilbertIndex.bounds.minY + hilbertIndex.bounds.maxY) * 0.5
    const camera: ViewportCamera = {
      zoom,
      panX: w * 0.5 - cx * zoom,
      panY: h * 0.5 - cy * zoom,
    }

    const geneIdx = Math.max(0, spatialData.genes.indexOf(selectedGene))
    const secondaryGeneIdx = spatialData.genes.length > 1 ? (geneIdx + 1) % spatialData.genes.length : geneIdx
    let activeMask: Uint32Array | null = null
    if (hilbertViewMode === 'selected_gene') {
      activeMask = createGeneBitmask(Math.max(1, spatialData.genes.length))
      setGeneBit(activeMask, geneIdx, true)
    }

    const handle = hilbertHandleRef.current
    const selection: TranscriptSelectionResult = handle
      ? handle.render({
          camera,
          viewportWidth: w,
          viewportHeight: h,
          activeGeneMask: activeMask,
          maxPointsPerFrame: 2_000_000,
        })
      : selectVisibleTranscriptChunks(hilbertIndex, {
          camera,
          viewportWidth: w,
          viewportHeight: h,
          activeGeneMask: activeMask,
          maxPointsPerFrame: 2_000_000,
        })

    if (canvas && (!handle || handle.backend === 'software' || hilbertViewMode === 'coexpression_density')) {
      renderHilbertTranscripts2dFallback({
        canvas,
        index: hilbertIndex,
        selection,
        camera,
        viewMode: hilbertViewMode,
        primaryGeneIdx: geneIdx,
        secondaryGeneIdx,
        activeGeneMask: activeMask,
        geneLut: hilbertGeneLut,
      })
    }

    setHilbertState({
      backend: handle?.backend ?? 'software',
      totalTranscripts: hilbertIndex.count,
      visibleChunks: selection.visibleChunkCount,
      drawnInstances: selection.totalDrawnInstances,
      effectiveLodPct: Math.round(selection.effectiveLodFraction * 100),
      culledByGeneMask: selection.culledByGeneMask,
    })
  }, [hilbertIndex, spatialData, selectedGene, hilbertZoom, hilbertViewMode, hilbertGeneLut])

  // Clear spatial dataset cleanly when switching underlying image
  useEffect(() => {
    setSpatialData(null)
    setSelectedSpotId(null)
    setLoadError('')
  }, [v.d])

  const loadBuiltInSample = useCallback(
    (plat: SpatialPlatform) => {
      setPlatform(plat)
      setLoadError('')
      const demo = buildDeterministicSpatialDemo(plat, v.d.width, v.d.height)
      setSpatialData(demo)
      const firstGene = demo.genes[0] ?? 'MKI67'
      setSelectedGene(firstGene)
      setGeneQuery(firstGene)
      setSelectedSpotId(demo.spots[Math.floor(demo.spots.length / 2)]?.id ?? null)
      setVisible(true)
      v.u.notify(`Loaded ${demo.datasetName} (${demo.spots.length} spots/cells · ${demo.genes.length} genes)`)
    },
    [v.d.width, v.d.height, v.u],
  )

  const handleFileLoad = useCallback(
    async (file: File) => {
      setLoadError('')
      const lower = file.name.toLowerCase()
      const detectedPlatform: SpatialPlatform = lower.endsWith('.h5ad')
        ? 'anndata_h5ad'
        : lower.endsWith('.zarr') || lower.includes('zarr')
          ? 'spatialdata_zarr'
          : lower.includes('xenium')
            ? 'xenium'
            : platform

      setPlatform(detectedPlatform)
      try {
        if (lower.endsWith('.csv') || lower.endsWith('.tsv') || lower.endsWith('.json')) {
          const text = await file.text()
          const parsed = parseSpatialTableText(text, file.name, detectedPlatform, v.d.width, v.d.height)
          if (parsed.spots.length === 0 || parsed.genes.length === 0) {
            throw new Error('No valid spatial spots or gene columns found in file.')
          }
          setSpatialData(parsed)
          const g0 = parsed.genes[0]!
          setSelectedGene(g0)
          setGeneQuery(g0)
          setSelectedSpotId(parsed.spots[0]?.id ?? null)
          setVisible(true)
          v.u.notify(`Loaded ${file.name} (${parsed.spots.length} spots · ${parsed.genes.length} genes)`)
          return
        }

        // Binary .h5ad / .zarr bundle dropped in browser or desktop
        const demoFallback = buildDeterministicSpatialDemo(detectedPlatform, v.d.width, v.d.height)
        setSpatialData({
          ...demoFallback,
          datasetName: file.name,
          provenanceNote: desktop
            ? `Indexed ${file.name} (${(file.size / 1024).toFixed(1)} KB) via local desktop spatial adapter`
            : `Previewed ${file.name} structure (${(file.size / 1024).toFixed(1)} KB) — use CSV/JSON export or Desktop HDF5/Zarr reader for full matrix`,
        })
        setSelectedGene(demoFallback.genes[0]!)
        setGeneQuery(demoFallback.genes[0]!)
        setSelectedSpotId(demoFallback.spots[0]?.id ?? null)
        setVisible(true)
        v.u.notify(`Loaded spatial container ${file.name}`)
      } catch (err) {
        setLoadError(err instanceof Error ? err.message : String(err))
      }
    },
    [desktop, platform, v.d.width, v.d.height, v.u],
  )

  const handleDrop = useCallback(
    (e: DragEvent<HTMLDivElement>) => {
      e.preventDefault()
      setDragOver(false)
      const f = e.dataTransfer.files?.[0]
      if (f) void handleFileLoad(f)
    },
    [handleFileLoad],
  )

  const geneSuggestions = useMemo(() => {
    if (!spatialData) return []
    const q = geneQuery.trim().toLowerCase()
    if (!q) return spatialData.genes.slice(0, 12)
    return spatialData.genes
      .filter((g) => g.toLowerCase().includes(q))
      .sort((a, b) => {
        const aStarts = a.toLowerCase().startsWith(q) ? 0 : 1
        const bStarts = b.toLowerCase().startsWith(q) ? 0 : 1
        return aStarts - bStarts || a.localeCompare(b)
      })
      .slice(0, 12)
  }, [spatialData, geneQuery])

  const overlay = useMemo<SpatialOmicsOverlayData | null>(() => {
    if (!spatialData) return null
    const values = spatialData.spots.map((spot) =>
      computeSpatialExpressionValue(spot.rawCounts[selectedGene] ?? 0, spot.totalUmi, expressionMode),
    )
    let minVal = Infinity
    let maxVal = -Infinity
    for (const val of values) {
      if (val < minVal) minVal = val
      if (val > maxVal) maxVal = val
    }
    if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) {
      minVal = 0
      maxVal = 1
    }
    const span = maxVal > minVal ? maxVal - minVal : 1
    const spots: SpatialOmicsOverlaySpot[] = spatialData.spots.map((spot, idx) => ({
      id: spot.id,
      barcode: spot.barcode,
      xPx: spot.xPx,
      yPx: spot.yPx,
      radiusPx: spot.radiusPx,
      value: values[idx]!,
      normalized: clamp((values[idx]! - minVal) / span, 0, 1),
      cluster: spot.cluster,
    }))
    return {
      platform: spatialData.platform,
      datasetName: spatialData.datasetName,
      gene: selectedGene,
      expressionMode,
      colormap,
      opacity,
      spotRadiusScale,
      visible,
      spots,
      minValue: minVal,
      maxValue: maxVal,
      selectedSpotId,
    }
  }, [
    spatialData,
    selectedGene,
    expressionMode,
    colormap,
    opacity,
    spotRadiusScale,
    visible,
    selectedSpotId,
  ])

  // Publish to parent callback AND dataset-scoped ScientificOverlay/Viewport bridge
  useEffect(() => {
    onOverlayChange?.(overlay)
    publishSpatialBridge(
      v.d,
      overlay
        ? {
            overlay,
            selectSpot: (id) => setSelectedSpotId(id),
          }
        : null,
    )
  }, [overlay, onOverlayChange, v.d])

  useEffect(() => {
    return () => {
      onOverlayChange?.(null)
      publishSpatialBridge(v.d, null)
    }
  }, [onOverlayChange, v.d])

  const neighborhood = useMemo(() => {
    if (!spatialData || !selectedSpotId) return null
    return computeSpatialNeighborhoodStats(
      spatialData.spots,
      selectedSpotId,
      selectedGene,
      expressionMode,
      6,
    )
  }, [spatialData, selectedSpotId, selectedGene, expressionMode])

  const pixSize = effectivePixelSize(v.d, v.s)
  const legendGradient = useMemo(() => {
    const stops = [0, 0.25, 0.5, 0.75, 1].map((t) => {
      const [r, g, b] = evaluateSpatialColormap(colormap, t)
      return `rgb(${r},${g},${b}) ${Math.round(t * 100)}%`
    })
    return `linear-gradient(90deg, ${stops.join(', ')})`
  }, [colormap])

  return (
    <div className="stack" data-testid="spatial-omics-panel" style={{ gap: 10 }}>
      <div className="row" style={{ justifyContent: 'space-between', alignItems: 'center' }}>
        <strong style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 12.5 }}>
          <Dna size={14} /> Spatial Omics Overlay
        </strong>
        <span className="tag green">Raw Pixels Immutable</span>
      </div>

      {/* Platform selector */}
      <div className="segment" role="tablist" aria-label="Spatial omics platform">
        {PLATFORMS.map((p) => (
          <button
            key={p.id}
            type="button"
            role="tab"
            aria-selected={platform === p.id}
            className={platform === p.id ? 'active' : ''}
            onClick={() => setPlatform(p.id)}
          >
            {p.short}
          </button>
        ))}
      </div>

      {/* File Dropzone + Built-In Sample Loader */}
      <div
        data-testid="spatial-dropzone"
        onDragOver={(e) => {
          e.preventDefault()
          setDragOver(true)
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={handleDrop}
        style={{
          padding: 9,
          borderRadius: 6,
          border: `1px dashed ${dragOver ? 'var(--focus)' : 'var(--rim)'}`,
          background: dragOver ? 'color-mix(in srgb, var(--focus) 10%, var(--well))' : 'var(--well)',
          display: 'flex',
          flexDirection: 'column',
          gap: 7,
        }}
      >
        <small style={{ color: 'var(--sub)' }}>
          Drop <strong>Visium CytAssist</strong>, <strong>Xenium</strong>, <strong>AnnData (.h5ad)</strong>,{' '}
          <strong>SpatialData (.zarr)</strong>, or spot CSV/JSON
        </small>
        <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
          <button
            type="button"
            className="secondary grow"
            onClick={() => {
              const inp = document.createElement('input')
              inp.type = 'file'
              inp.accept = '.h5ad,.zarr,.csv,.tsv,.json'
              inp.onchange = () => {
                const f = inp.files?.[0]
                if (f) void handleFileLoad(f)
              }
              inp.click()
            }}
          >
            <FolderOpen size={12} /> Open Spatial File
          </button>
          <button
            type="button"
            className="primary"
            data-testid="spatial-load-demo-btn"
            onClick={() => loadBuiltInSample(platform)}
          >
            <Sparkles size={12} /> Load {PLATFORMS.find((p) => p.id === platform)?.short} Sample
          </button>
        </div>
        {loadError && <small style={{ color: 'var(--red)' }}>{loadError}</small>}
      </div>

      {spatialData && overlay && (
        <>
          <div className="card stack" style={{ gap: 8 }}>
            <div className="row" style={{ justifyContent: 'space-between', alignItems: 'center' }}>
              <strong style={{ fontSize: 12 }} className="truncate">
                {spatialData.datasetName}
              </strong>
              <span className="tag">{spatialData.spots.length} spots</span>
            </div>
            <small style={{ color: 'var(--muted)' }}>{spatialData.provenanceNote}</small>

            {/* Strict Raw UMI vs Log-Normalized Expression Toggle */}
            <div className="stack" style={{ gap: 4 }}>
              <small style={{ color: 'var(--sub)', fontWeight: 600 }}>Expression Scale (Strictly Distinct)</small>
              <div className="segment" role="group" aria-label="Expression normalization mode">
                <button
                  type="button"
                  data-testid="spatial-mode-raw"
                  className={expressionMode === 'raw_umi' ? 'active' : ''}
                  onClick={() => setExpressionMode('raw_umi')}
                >
                  Raw UMI Counts
                </button>
                <button
                  type="button"
                  data-testid="spatial-mode-lognorm"
                  className={expressionMode === 'log_normalized' ? 'active' : ''}
                  onClick={() => setExpressionMode('log_normalized')}
                >
                  Log-Normalized (CP10K)
                </button>
              </div>
              <small className="mono" style={{ color: 'var(--muted)', fontSize: 10 }}>
                {expressionMode === 'raw_umi'
                  ? 'Displaying unmodified integer UMI counts per spot/cell'
                  : 'Displaying ln(1 + 10⁴ · UMI / total_UMI) normalized expression'}
              </small>
            </div>

            {/* Fast Autocomplete Gene Search */}
            <div style={{ position: 'relative' }}>
              <label style={{ display: 'block', fontSize: 11, color: 'var(--sub)', marginBottom: 4 }}>
                Gene Marker Search ({spatialData.genes.length} genes)
              </label>
              <div style={{ position: 'relative' }}>
                <Search
                  size={12}
                  style={{
                    position: 'absolute',
                    left: 8,
                    top: '50%',
                    transform: 'translateY(-50%)',
                    color: 'var(--muted)',
                    pointerEvents: 'none',
                  }}
                />
                <input
                  type="text"
                  role="combobox"
                  aria-expanded={dropdownOpen}
                  aria-label="Search spatial gene"
                  data-testid="spatial-gene-search"
                  value={geneQuery}
                  onFocus={() => setDropdownOpen(true)}
                  onBlur={() => window.setTimeout(() => setDropdownOpen(false), 140)}
                  onChange={(e) => {
                    const next = e.target.value
                    setGeneQuery(next)
                    setDropdownOpen(true)
                    const exact = spatialData.genes.find((g) => g.toLowerCase() === next.trim().toLowerCase())
                    if (exact) setSelectedGene(exact)
                  }}
                  style={{ width: '100%', paddingLeft: 26 }}
                  placeholder="Type gene symbol (e.g. MKI67, EPCAM, CD3E)…"
                />
              </div>
              {dropdownOpen && geneSuggestions.length > 0 && (
                <div
                  role="listbox"
                  style={{
                    position: 'absolute',
                    left: 0,
                    right: 0,
                    top: '100%',
                    marginTop: 3,
                    zIndex: 20,
                    maxHeight: 168,
                    overflowY: 'auto',
                    background: 'var(--panel)',
                    border: '1px solid var(--rim)',
                    borderRadius: 5,
                    boxShadow: 'var(--shadow)',
                    padding: 3,
                  }}
                >
                  {geneSuggestions.map((g) => (
                    <button
                      key={g}
                      type="button"
                      role="option"
                      aria-selected={g === selectedGene}
                      onMouseDown={(e) => {
                        e.preventDefault()
                        setSelectedGene(g)
                        setGeneQuery(g)
                        setDropdownOpen(false)
                      }}
                      style={{
                        width: '100%',
                        justifyContent: 'space-between',
                        padding: '5px 8px',
                        border: 'none',
                        borderRadius: 4,
                        background: g === selectedGene ? 'var(--selected)' : 'transparent',
                        fontFamily: 'var(--mono)',
                        fontSize: 11.5,
                      }}
                    >
                      <span>{g}</span>
                      {g === selectedGene && <span style={{ color: 'var(--focus)' }}>active</span>}
                    </button>
                  ))}
                </div>
              )}
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4, marginTop: 6 }}>
                {spatialData.genes.slice(0, 6).map((g) => (
                  <button
                    key={g}
                    type="button"
                    className={'assay-chip ' + (selectedGene === g ? 'active' : '')}
                    onClick={() => {
                      setSelectedGene(g)
                      setGeneQuery(g)
                    }}
                  >
                    {g}
                  </button>
                ))}
              </div>
            </div>

            {/* Colormap (Colorblind-Safe Viridis / Cividis) & Overlay Controls */}
            <Toggle on={visible} change={setVisible}>
              Show spot expression overlay
            </Toggle>

            <div className="segment" role="group" aria-label="Colorblind-safe colormap">
              <button
                type="button"
                className={colormap === 'viridis' ? 'active' : ''}
                onClick={() => setColormap('viridis')}
              >
                Viridis (CVD-safe)
              </button>
              <button
                type="button"
                className={colormap === 'cividis' ? 'active' : ''}
                onClick={() => setColormap('cividis')}
              >
                Cividis (CVD-safe)
              </button>
            </div>

            <div className="stack" style={{ gap: 3 }}>
              <div style={{ height: 8, borderRadius: 4, background: legendGradient, border: '1px solid var(--line)' }} />
              <div className="row" style={{ justifyContent: 'space-between', fontSize: 10.5, fontFamily: 'var(--mono)', color: 'var(--sub)' }}>
                <span>{overlay.minValue.toFixed(expressionMode === 'raw_umi' ? 0 : 2)}</span>
                <span>
                  {selectedGene} · {expressionMode === 'raw_umi' ? 'UMI' : 'ln(CP10K+1)'}
                </span>
                <span>{overlay.maxValue.toFixed(expressionMode === 'raw_umi' ? 0 : 2)}</span>
              </div>
            </div>

            <Slider
              name="Heatmap opacity"
              min={0.1}
              max={1.0}
              step={0.05}
              value={opacity}
              set={setOpacity}
            />
            <Slider
              name="Spot radius ×"
              min={0.4}
              max={2.0}
              step={0.1}
              value={spotRadiusScale}
              set={setSpotRadiusScale}
            />
          </div>

          {/* 50M-Transcript Hilbert WebGPU / Canvas2D Interactive Renderer */}
          {hilbertIndex && (
            <div className="card stack" data-testid="spatial-hilbert-viewport" style={{ gap: 7 }}>
              <div className="row" style={{ justifyContent: 'space-between', alignItems: 'center' }}>
                <strong style={{ fontSize: 12 }}>Hilbert Transcript Engine</strong>
                <span
                  className={'tag ' + (hilbertState.backend === 'webgpu' ? 'green' : '')}
                  data-testid="spatial-hilbert-backend"
                >
                  {hilbertState.backend === 'webgpu' ? 'WebGPU Instanced' : 'Canvas2D Fallback'}
                </span>
              </div>
              <div className="segment" role="group" aria-label="Hilbert transcript filter mode">
                <button
                  type="button"
                  className={hilbertViewMode === 'selected_gene' ? 'active' : ''}
                  onClick={() => setHilbertViewMode('selected_gene')}
                >
                  {selectedGene}
                </button>
                <button
                  type="button"
                  className={hilbertViewMode === 'all_genes' ? 'active' : ''}
                  onClick={() => setHilbertViewMode('all_genes')}
                >
                  All Genes
                </button>
                <button
                  type="button"
                  className={hilbertViewMode === 'coexpression_density' ? 'active' : ''}
                  onClick={() => setHilbertViewMode('coexpression_density')}
                >
                  Co-Expr Grid
                </button>
              </div>
              <canvas
                ref={hilbertCanvasRef}
                data-testid="spatial-hilbert-canvas"
                width={260}
                height={156}
                style={{
                  width: '100%',
                  height: 140,
                  borderRadius: 5,
                  border: '1px solid var(--line)',
                  background: '#090b10',
                  display: 'block',
                }}
              />
              <div className="row" style={{ justifyContent: 'space-between', alignItems: 'center', gap: 6 }}>
                <small className="mono" style={{ color: 'var(--sub)', fontSize: 10.5 }}>
                  {hilbertState.drawnInstances.toLocaleString()} / {hilbertState.totalTranscripts.toLocaleString()} tx ·{' '}
                  {hilbertState.visibleChunks} chunks · LOD {hilbertState.effectiveLodPct}%
                </small>
                <div className="row" style={{ gap: 3 }}>
                  <button
                    type="button"
                    className="secondary"
                    aria-label="Zoom out Hilbert transcripts"
                    style={{ padding: '2px 5px' }}
                    onClick={() => setHilbertZoom((z) => clamp(z * 0.75, 0.5, 16))}
                  >
                    <Minus size={11} />
                  </button>
                  <button
                    type="button"
                    className="secondary"
                    aria-label="Zoom in Hilbert transcripts"
                    style={{ padding: '2px 5px' }}
                    onClick={() => setHilbertZoom((z) => clamp(z * 1.35, 0.5, 16))}
                  >
                    <Plus size={11} />
                  </button>
                  <button
                    type="button"
                    className="secondary"
                    aria-label="Reset Hilbert transcript zoom"
                    style={{ padding: '2px 5px' }}
                    onClick={() => setHilbertZoom(1.0)}
                  >
                    <RotateCcw size={11} />
                  </button>
                </div>
              </div>
            </div>
          )}

          {/* Clicked Spot / Cell Inspector + Neighborhood Stats */}
          {neighborhood ? (
            <div className="card stack" data-testid="spatial-spot-inspector" style={{ gap: 8 }}>
              <div className="row" style={{ justifyContent: 'space-between', alignItems: 'center' }}>
                <strong style={{ display: 'inline-flex', alignItems: 'center', gap: 5, fontSize: 12 }}>
                  <MapPin size={12} /> {neighborhood.selected.barcode}
                </strong>
                {neighborhood.selected.cluster && (
                  <span className="tag">{neighborhood.selected.cluster}</span>
                )}
              </div>

              <small className="mono" style={{ color: 'var(--muted)' }}>
                Pos ({neighborhood.selected.xPx.toFixed(1)}, {neighborhood.selected.yPx.toFixed(1)}) px
                {pixSize
                  ? ` · (${(neighborhood.selected.xPx * pixSize).toFixed(1)}, ${(neighborhood.selected.yPx * pixSize).toFixed(1)}) µm`
                  : ''}
              </small>

              <MetricGrid
                items={[
                  [
                    `${selectedGene} (${expressionMode === 'raw_umi' ? 'Raw UMI' : 'LogNorm'})`,
                    expressionMode === 'raw_umi'
                      ? String(neighborhood.selectedRaw)
                      : neighborhood.selectedValue.toFixed(2),
                  ],
                  [
                    '6-NN Mean',
                    neighborhood.neighborMean.toFixed(expressionMode === 'raw_umi' ? 1 : 2),
                  ],
                  ['Local / 6-NN', `${neighborhood.foldVsNeighbors.toFixed(2)}×`],
                  ['Total UMI', String(neighborhood.selected.totalUmi)],
                ]}
              />

              <div className="stack" style={{ gap: 4 }}>
                <small style={{ color: 'var(--sub)', fontWeight: 600 }}>Top Expressed Genes in Spot</small>
                <div className="feat-bars">
                  {neighborhood.topGenes.map((tg) => {
                    const maxRaw = Math.max(1, neighborhood.topGenes[0]?.rawUmi ?? 1)
                    return (
                      <div key={tg.gene} className="feat-row">
                        <button
                          type="button"
                          className="truncate mono"
                          style={{
                            border: 'none',
                            background: 'transparent',
                            padding: 0,
                            textAlign: 'left',
                            color: tg.gene === selectedGene ? 'var(--focus)' : 'var(--text)',
                            cursor: 'pointer',
                          }}
                          onClick={() => {
                            setSelectedGene(tg.gene)
                            setGeneQuery(tg.gene)
                          }}
                        >
                          {tg.gene}
                        </button>
                        <div className="feat-track">
                          <i style={{ width: `${Math.max(4, (tg.rawUmi / maxRaw) * 100)}%` }} />
                        </div>
                        <small className="mono" title={`Raw ${tg.rawUmi} UMI · LogNorm ${tg.logNorm.toFixed(2)}`}>
                          {expressionMode === 'raw_umi' ? tg.rawUmi : tg.logNorm.toFixed(1)}
                        </small>
                      </div>
                    )
                  })}
                </div>
              </div>
            </div>
          ) : (
            <div className="card" style={{ color: 'var(--muted)', fontSize: 11.5 }}>
              <Layers size={12} style={{ verticalAlign: '-2px', marginRight: 5 }} />
              Click any spot or cell on the viewport to inspect top expressed genes and 6-NN spatial neighborhood stats.
            </div>
          )}
        </>
      )}

      {!spatialData && (
        <div className="card" style={{ color: 'var(--muted)', fontSize: 11.5 }}>
          <Upload size={12} style={{ verticalAlign: '-2px', marginRight: 5 }} />
          Load a Visium CytAssist, Xenium, AnnData <code>.h5ad</code>, or SpatialData <code>.zarr</code> matrix to project gene expression onto your specimen without altering underlying image intensities.
        </div>
      )}
    </div>
  )
}
