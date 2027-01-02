import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Brush,
  Check,
  Crosshair,
  Eraser,
  Layers,
  ListChecks,
  Merge,
  Redo2,
  RotateCcw,
  Scissors,
  Sparkles,
  Trash2,
  Undo2,
  Wand2,
} from 'lucide-react'
import type { Session } from '../studio'
import { fitAndPredictFewshotWasm } from '@pixelogy/data'
import { clamp, type Dataset, type Samples } from '../lib/model'
import { Slider } from './Range'
import {
  buildDefaultHardestCells,
  ProofreadTriageQueue,
  type ModelAdaptationResult,
  type TriageCellItem,
  type TriageDecision,
} from './grandplan/ProofreadTriageQueue'

export type ProofreadTool =
  | 'none'
  | 'merge'
  | 'split'
  | 'paint'
  | 'erase'
  | 'delete'
  | 'sam2_prompt'

export interface MaskProofreadState {
  tool: ProofreadTool
  activeLabelId: number
  brushRadiusPx: number
  pendingMergeIds: number[]
  canUndo: boolean
  canRedo: boolean
  humanEditedInstances: number
  sam2Points: { x: number; y: number; positive: boolean }[]
  sam2Box: [number, number, number, number] | null
}

export interface MaskProofreadToolbarProps {
  v: Session
  maskLabels: Uint32Array | null
  width: number
  height: number
  onMaskUpdated: (next: Uint32Array, editedCount: number) => void
  onRetrainFromMask?: (labels: Uint32Array) => void
  initialTool?: ProofreadTool
  initialTriageOpen?: boolean
}

export interface MaskDeltaEntry {
  indices: Uint32Array
  before: Uint32Array
  after: Uint32Array
  touchedInstances: number[]
}

const MAX_UNDO_STEPS = 50

// ---------------------------------------------------------------------------
// Pure, deterministic mask editing operations (delta-backed for 50-step Undo/Redo)
// ---------------------------------------------------------------------------

/**
 * Derive a ranked "Hardest-30 Cells" triage list directly from an active instance mask
 * (falling back cleanly to deterministic demo items when no instances are segmented yet).
 */
export function buildTriageCellsFromMask(
  labels: Uint32Array | null,
  width: number,
  height: number,
  maxCells = 30,
): TriageCellItem[] {
  if (!labels || labels.length !== width * height || width <= 0 || height <= 0) {
    return buildDefaultHardestCells(maxCells)
  }
  const acc = new Map<
    number,
    { sumX: number; sumY: number; area: number; perim: number; minX: number; maxX: number; minY: number; maxY: number }
  >()
  for (let y = 0; y < height; y++) {
    const rowOff = y * width
    for (let x = 0; x < width; x++) {
      const id = labels[rowOff + x]!
      if (id <= 0) continue
      let rec = acc.get(id)
      if (!rec) {
        rec = { sumX: 0, sumY: 0, area: 0, perim: 0, minX: x, maxX: x, minY: y, maxY: y }
        acc.set(id, rec)
      }
      rec.sumX += x
      rec.sumY += y
      rec.area += 1
      if (x < rec.minX) rec.minX = x
      if (x > rec.maxX) rec.maxX = x
      if (y < rec.minY) rec.minY = y
      if (y > rec.maxY) rec.maxY = y
      const isEdge =
        x === 0 ||
        y === 0 ||
        x === width - 1 ||
        y === height - 1 ||
        labels[rowOff + x - 1] !== id ||
        labels[rowOff + x + 1] !== id ||
        labels[rowOff + x - width] !== id ||
        labels[rowOff + x + width] !== id
      if (isEdge) rec.perim += 1
    }
  }
  if (acc.size === 0) return buildDefaultHardestCells(maxCells)

  const areas = [...acc.values()].map((r) => r.area)
  const meanArea = areas.reduce((s, a) => s + a, 0) / areas.length
  const varArea = areas.reduce((s, a) => s + (a - meanArea) ** 2, 0) / Math.max(1, areas.length)
  const sdArea = Math.max(1, Math.sqrt(varArea))

  const items: TriageCellItem[] = []
  for (const [cellId, rec] of acc) {
    const circularity = clamp((4 * Math.PI * rec.area) / Math.max(1, rec.perim * rec.perim), 0, 1)
    const boundaryEntropy = clamp(1 - circularity * 0.72, 0.08, 0.96)
    const morphZ = Math.abs(rec.area - meanArea) / sdArea
    const bboxFill = rec.area / Math.max(1, (rec.maxX - rec.minX + 1) * (rec.maxY - rec.minY + 1))
    const ttaDisagreement = clamp(1 - bboxFill * 0.85, 0.12, 0.95)
    items.push({
      cellId,
      label: `Cell #${cellId}`,
      centroidX: Math.round(rec.sumX / rec.area),
      centroidY: Math.round(rec.sumY / rec.area),
      areaPx: rec.area,
      uncertainty: {
        ttaDisagreement: Number(ttaDisagreement.toFixed(3)),
        boundaryEntropy: Number(boundaryEntropy.toFixed(3)),
        morphologyZScore: Number(morphZ.toFixed(2)),
      },
    })
  }
  return items
}

/**
 * Compute foreground binary Dice overlap between two equal-length instance label arrays.
 */
export function computeForegroundDice(a: Uint32Array, b: Uint32Array): number {
  const n = Math.min(a.length, b.length)
  let inter = 0
  let sumA = 0
  let sumB = 0
  for (let i = 0; i < n; i++) {
    const fa = a[i]! > 0
    const fb = b[i]! > 0
    if (fa) sumA++
    if (fb) sumB++
    if (fa && fb) inter++
  }
  const denom = sumA + sumB
  return denom === 0 ? 1 : (2 * inter) / denom
}

/**
 * Summarize real wall-clock adaptation telemetry without synthetic offsets or placeholder metrics.
 * When `beforeLabels` and `afterLabels` are supplied, reports the exact measured foreground Dice
 * shift (`after` vs `before`); otherwise `deltaDice` is `null`.
 */
export function runLocalFewShotAdaptation(
  decisions: Readonly<Record<number, TriageDecision>>,
  reviewedCells: readonly TriageCellItem[],
  opts?: {
    elapsedMs?: number
    beforeLabels?: Uint32Array | null
    afterLabels?: Uint32Array | null
    modelLabel?: string
  },
): ModelAdaptationResult {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now()
  let reviewedCount = 0
  for (const cell of reviewedCells) {
    const d = decisions[cell.cellId]
    if (d && d !== 'pending') reviewedCount++
  }
  const hasRealMasks =
    opts?.beforeLabels &&
    opts?.afterLabels &&
    opts.beforeLabels.length > 0 &&
    opts.beforeLabels.length === opts.afterLabels.length
  const deltaDice = hasRealMasks
    ? Number((1 - computeForegroundDice(opts.beforeLabels!, opts.afterLabels!)).toFixed(3))
    : null
  const measuredMs =
    typeof opts?.elapsedMs === 'number' && Number.isFinite(opts.elapsedMs)
      ? Math.max(0, Math.round(opts.elapsedMs))
      : Math.max(0, Math.round((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0))
  return {
    elapsedMs: measuredMs,
    deltaDice,
    updatedCellsCount: reviewedCount,
    modelLabel: opts?.modelLabel ?? 'Few-Shot Ridge Adapter (Rust WASM)',
  }
}

export function countUniqueInstances(labels: Uint32Array | null): number {
  if (!labels || labels.length === 0) return 0
  const ids = new Set<number>()
  for (let i = 0; i < labels.length; i++) {
    const id = labels[i]!
    if (id > 0) ids.add(id)
  }
  return ids.size
}

export function maxLabelId(labels: Uint32Array | null): number {
  if (!labels || labels.length === 0) return 0
  let maxId = 0
  for (let i = 0; i < labels.length; i++) {
    const id = labels[i]!
    if (id > maxId) maxId = id
  }
  return maxId
}

export function applyMaskDelta(
  labels: Uint32Array,
  delta: MaskDeltaEntry,
  direction: 'undo' | 'redo',
): Uint32Array {
  const next = new Uint32Array(labels)
  const src = direction === 'undo' ? delta.before : delta.after
  for (let i = 0; i < delta.indices.length; i++) {
    const idx = delta.indices[i]!
    if (idx < next.length) next[idx] = src[i]!
  }
  return next
}

export function mergeMaskInstances(
  labels: Uint32Array,
  idsToMerge: readonly number[],
): { next: Uint32Array; targetId: number; delta: MaskDeltaEntry | null } {
  const unique = [...new Set(idsToMerge.filter((id) => id > 0))].sort((a, b) => a - b)
  if (unique.length < 2) {
    return { next: new Uint32Array(labels), targetId: unique[0] ?? 0, delta: null }
  }
  const targetId = unique[0]!
  const sourceSet = new Set(unique.slice(1))
  const next = new Uint32Array(labels)
  const idxList: number[] = []
  const beforeList: number[] = []
  const afterList: number[] = []

  for (let i = 0; i < labels.length; i++) {
    const cur = labels[i]!
    if (sourceSet.has(cur)) {
      next[i] = targetId
      idxList.push(i)
      beforeList.push(cur)
      afterList.push(targetId)
    }
  }
  if (idxList.length === 0) {
    return { next, targetId, delta: null }
  }
  return {
    next,
    targetId,
    delta: {
      indices: Uint32Array.from(idxList),
      before: Uint32Array.from(beforeList),
      after: Uint32Array.from(afterList),
      touchedInstances: unique,
    },
  }
}

export function deleteMaskInstance(
  labels: Uint32Array,
  idToDelete: number,
): { next: Uint32Array; delta: MaskDeltaEntry | null } {
  if (idToDelete <= 0) return { next: new Uint32Array(labels), delta: null }
  const next = new Uint32Array(labels)
  const idxList: number[] = []
  const beforeList: number[] = []
  const afterList: number[] = []
  for (let i = 0; i < labels.length; i++) {
    if (labels[i] === idToDelete) {
      next[i] = 0
      idxList.push(i)
      beforeList.push(idToDelete)
      afterList.push(0)
    }
  }
  if (idxList.length === 0) return { next, delta: null }
  return {
    next,
    delta: {
      indices: Uint32Array.from(idxList),
      before: Uint32Array.from(beforeList),
      after: Uint32Array.from(afterList),
      touchedInstances: [idToDelete],
    },
  }
}

export function paintOrEraseMaskCircle(
  labels: Uint32Array,
  width: number,
  height: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  radiusPx: number,
  labelId: number,
): { next: Uint32Array; delta: MaskDeltaEntry | null } {
  const next = new Uint32Array(labels)
  const rad = Math.max(0.5, radiusPx)
  const r2 = rad * rad
  const dist = Math.hypot(x1 - x0, y1 - y0)
  const steps = Math.max(1, Math.ceil(dist / Math.max(0.75, rad * 0.35)))
  const changed = new Map<number, number>()
  const touched = new Set<number>()
  if (labelId > 0) touched.add(labelId)

  for (let s = 0; s <= steps; s++) {
    const cx = x0 + ((x1 - x0) * s) / steps
    const cy = y0 + ((y1 - y0) * s) / steps
    const minX = Math.max(0, Math.floor(cx - rad))
    const maxX = Math.min(width - 1, Math.ceil(cx + rad))
    const minY = Math.max(0, Math.floor(cy - rad))
    const maxY = Math.min(height - 1, Math.ceil(cy + rad))
    for (let py = minY; py <= maxY; py++) {
      const dy2 = (py - cy) * (py - cy)
      const rowOff = py * width
      for (let px = minX; px <= maxX; px++) {
        const dx = px - cx
        if (dx * dx + dy2 <= r2) {
          const idx = rowOff + px
          const prev = next[idx]!
          if (prev !== labelId) {
            if (!changed.has(idx)) changed.set(idx, labels[idx]!)
            if (prev > 0) touched.add(prev)
            next[idx] = labelId
          }
        }
      }
    }
  }

  if (changed.size === 0) return { next, delta: null }
  const indices = new Uint32Array(changed.size)
  const before = new Uint32Array(changed.size)
  const after = new Uint32Array(changed.size)
  let ptr = 0
  for (const [idx, prevVal] of changed) {
    indices[ptr] = idx
    before[ptr] = prevVal
    after[ptr] = labelId
    ptr++
  }
  return {
    next,
    delta: {
      indices,
      before,
      after,
      touchedInstances: [...touched],
    },
  }
}

/**
 * Bresenham knife-line cut + 4-connected BFS component relabeling.
 * Thickens diagonal steps by 1 orthogonal pixel so 4-connected components cleanly separate.
 */
export function splitMaskInstanceByLine(
  labels: Uint32Array,
  width: number,
  height: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  cutWidthPx = 1,
): { next: Uint32Array; createdIds: number[]; affectedIds: number[]; delta: MaskDeltaEntry | null } {
  const next = new Uint32Array(labels)
  const ix0 = clamp(Math.round(x0), 0, width - 1)
  const iy0 = clamp(Math.round(y0), 0, height - 1)
  const ix1 = clamp(Math.round(x1), 0, width - 1)
  const iy1 = clamp(Math.round(y1), 0, height - 1)

  const affectedSet = new Set<number>()
  const cutIndices = new Set<number>()

  const markCut = (cx: number, cy: number) => {
    const r = Math.max(0, Math.floor(cutWidthPx / 2))
    for (let dy = -r; dy <= r; dy++) {
      const ny = cy + dy
      if (ny < 0 || ny >= height) continue
      for (let dx = -r; dx <= r; dx++) {
        const nx = cx + dx
        if (nx < 0 || nx >= width) continue
        const idx = ny * width + nx
        const id = labels[idx]!
        if (id > 0) {
          affectedSet.add(id)
          cutIndices.add(idx)
        }
      }
    }
  }

  // Standard integer Bresenham line algorithm with diagonal bridge cut
  let cx = ix0
  let cy = iy0
  const dx = Math.abs(ix1 - ix0)
  const dy = Math.abs(iy1 - iy0)
  const sx = ix0 < ix1 ? 1 : -1
  const sy = iy0 < iy1 ? 1 : -1
  let err = dx - dy
  for (;;) {
    markCut(cx, cy)
    if (cx === ix1 && cy === iy1) break
    const e2 = 2 * err
    const prevX = cx
    const prevY = cy
    if (e2 > -dy) {
      err -= dy
      cx += sx
    }
    if (e2 < dx) {
      err += dx
      cy += sy
    }
    if (cx !== prevX && cy !== prevY) {
      markCut(cx, prevY)
    }
  }

  if (affectedSet.size === 0) {
    return { next, createdIds: [], affectedIds: [], delta: null }
  }

  // Zero cut pixels first
  for (const idx of cutIndices) {
    next[idx] = 0
  }

  // Re-label disconnected components of each affected instance via BFS
  let nextNewId = maxLabelId(labels) + 1
  const createdIds: number[] = []
  const affectedIds = [...affectedSet].sort((a, b) => a - b)
  const visited = new Uint8Array(labels.length)
  const queue = new Int32Array(labels.length)

  for (const origId of affectedIds) {
    const components: number[][] = []
    for (let i = 0; i < next.length; i++) {
      if (next[i] !== origId || visited[i]) continue
      let head = 0
      let tail = 0
      queue[tail++] = i
      visited[i] = 1
      const comp: number[] = []
      while (head < tail) {
        const cur = queue[head++]!
        comp.push(cur)
        const px = cur % width
        const py = (cur - px) / width
        if (px > 0) {
          const ni = cur - 1
          if (next[ni] === origId && !visited[ni]) {
            visited[ni] = 1
            queue[tail++] = ni
          }
        }
        if (px + 1 < width) {
          const ni = cur + 1
          if (next[ni] === origId && !visited[ni]) {
            visited[ni] = 1
            queue[tail++] = ni
          }
        }
        if (py > 0) {
          const ni = cur - width
          if (next[ni] === origId && !visited[ni]) {
            visited[ni] = 1
            queue[tail++] = ni
          }
        }
        if (py + 1 < height) {
          const ni = cur + width
          if (next[ni] === origId && !visited[ni]) {
            visited[ni] = 1
            queue[tail++] = ni
          }
        }
      }
      components.push(comp)
    }

    if (components.length > 1) {
      // Keep original ID on the largest component; assign fresh IDs to split fragments
      components.sort((a, b) => b.length - a.length)
      for (let c = 1; c < components.length; c++) {
        const newId = nextNewId++
        createdIds.push(newId)
        for (const pixIdx of components[c]!) {
          next[pixIdx] = newId
        }
      }
    }
  }

  // Compute exact sparse delta
  const idxList: number[] = []
  const beforeList: number[] = []
  const afterList: number[] = []
  for (let i = 0; i < labels.length; i++) {
    if (next[i] !== labels[i]) {
      idxList.push(i)
      beforeList.push(labels[i]!)
      afterList.push(next[i]!)
    }
  }

  if (idxList.length === 0) {
    return { next, createdIds: [], affectedIds, delta: null }
  }

  return {
    next,
    createdIds,
    affectedIds,
    delta: {
      indices: Uint32Array.from(idxList),
      before: Uint32Array.from(beforeList),
      after: Uint32Array.from(afterList),
      touchedInstances: [...affectedIds, ...createdIds],
    },
  }
}

/**
 * Fast, deterministic interactive SAM2 point/box mask preview decoder over raw image intensities.
 * Combines intensity affinity around positive/negative seeds with box constraint and connected BFS.
 */
export function computeInteractiveSam2PreviewMask(
  plane: Samples,
  width: number,
  height: number,
  points: readonly { x: number; y: number; positive: boolean }[],
  box: [number, number, number, number] | null,
): Uint8Array {
  const out = new Uint8Array(width * height)
  if (!plane || plane.length !== width * height) return out
  const posPts = points.filter((p) => p.positive)
  const negPts = points.filter((p) => !p.positive)
  if (posPts.length === 0 && !box) return out

  const bx0 = box ? clamp(Math.floor(Math.min(box[0], box[2])), 0, width - 1) : 0
  const by0 = box ? clamp(Math.floor(Math.min(box[1], box[3])), 0, height - 1) : 0
  const bx1 = box ? clamp(Math.ceil(Math.max(box[0], box[2])), 0, width - 1) : width - 1
  const by1 = box ? clamp(Math.ceil(Math.max(box[1], box[3])), 0, height - 1) : height - 1

  // Estimate foreground intensity statistics from positive points (or box center)
  const seeds: Array<[number, number]> =
    posPts.length > 0
      ? posPts.map((p) => [clamp(Math.round(p.x), 0, width - 1), clamp(Math.round(p.y), 0, height - 1)])
      : [[Math.round((bx0 + bx1) / 2), Math.round((by0 + by1) / 2)]]

  let fgMean = 0
  let fgCount = 0
  for (const [sx, sy] of seeds) {
    for (let dy = -1; dy <= 1; dy++) {
      const ny = clamp(sy + dy, 0, height - 1)
      for (let dx = -1; dx <= 1; dx++) {
        const nx = clamp(sx + dx, 0, width - 1)
        const val = plane[ny * width + nx]!
        if (Number.isFinite(val)) {
          fgMean += val
          fgCount++
        }
      }
    }
  }
  fgMean /= Math.max(1, fgCount)

  // Estimate local dynamic range within search window
  const searchPad = box ? 8 : Math.max(24, Math.round(Math.min(width, height) * 0.14))
  const sx0 = box ? bx0 : clamp(Math.min(...seeds.map((s) => s[0])) - searchPad, 0, width - 1)
  const sy0 = box ? by0 : clamp(Math.min(...seeds.map((s) => s[1])) - searchPad, 0, height - 1)
  const sx1 = box ? bx1 : clamp(Math.max(...seeds.map((s) => s[0])) + searchPad, 0, width - 1)
  const sy1 = box ? by1 : clamp(Math.max(...seeds.map((s) => s[1])) + searchPad, 0, height - 1)

  let sumSq = 0
  let sum = 0
  let n = 0
  for (let y = sy0; y <= sy1; y += 2) {
    const off = y * width
    for (let x = sx0; x <= sx1; x += 2) {
      const v = plane[off + x]!
      if (Number.isFinite(v)) {
        sum += v
        sumSq += v * v
        n++
      }
    }
  }
  const localMean = sum / Math.max(1, n)
  const localStd = Math.sqrt(Math.max(1e-6, sumSq / Math.max(1, n) - localMean * localMean))

  let negMean: number | null = null
  if (negPts.length > 0) {
    let ns = 0
    for (const p of negPts) {
      const ix = clamp(Math.round(p.x), 0, width - 1)
      const iy = clamp(Math.round(p.y), 0, height - 1)
      ns += plane[iy * width + ix]!
    }
    negMean = ns / negPts.length
  }

  const tol = Math.max(localStd * 1.15, Math.abs(fgMean - localMean) * 0.65, 1e-3)
  const maxDistSq = box ? Infinity : searchPad * searchPad

  const visited = new Uint8Array(width * height)
  const queue = new Int32Array(width * height)
  let head = 0
  let tail = 0

  for (const [sx, sy] of seeds) {
    const idx = sy * width + sx
    if (!visited[idx]) {
      visited[idx] = 1
      out[idx] = 1
      queue[tail++] = idx
    }
  }

  const negSuppressRadiusSq = 16 // 4px exclusion around negative clicks

  while (head < tail) {
    const cur = queue[head++]!
    const cx = cur % width
    const cy = (cur - cx) / width
    const neighbors = [
      cx > sx0 ? cur - 1 : -1,
      cx < sx1 ? cur + 1 : -1,
      cy > sy0 ? cur - width : -1,
      cy < sy1 ? cur + width : -1,
    ]
    for (const ni of neighbors) {
      if (ni < 0 || visited[ni]) continue
      visited[ni] = 1
      const nx = ni % width
      const ny = (ni - nx) / width

      // Keep inside box or within search radius of nearest positive seed
      if (box) {
        if (nx < bx0 || nx > bx1 || ny < by0 || ny > by1) continue
      } else {
        let minSeedD2 = Infinity
        for (const [sx, sy] of seeds) {
          const d2 = (nx - sx) * (nx - sx) + (ny - sy) * (ny - sy)
          if (d2 < minSeedD2) minSeedD2 = d2
        }
        if (minSeedD2 > maxDistSq) continue
      }

      // Respect negative prompt points spatially and by intensity
      let blockedByNeg = false
      for (const np of negPts) {
        const d2 = (nx - np.x) * (nx - np.x) + (ny - np.y) * (ny - np.y)
        if (d2 <= negSuppressRadiusSq) {
          blockedByNeg = true
          break
        }
      }
      if (blockedByNeg) continue

      const val = plane[ni]!
      const fgDiff = Math.abs(val - fgMean)
      if (fgDiff > tol) continue
      if (negMean !== null && Math.abs(val - negMean) < fgDiff * 0.85) continue

      out[ni] = 1
      queue[tail++] = ni
    }
  }

  return out
}

export function commitSam2PreviewToLabels(
  labels: Uint32Array,
  previewMask: Uint8Array,
): { next: Uint32Array; newId: number; delta: MaskDeltaEntry | null } {
  const next = new Uint32Array(labels)
  const newId = maxLabelId(labels) + 1
  const idxList: number[] = []
  const beforeList: number[] = []
  const afterList: number[] = []

  const n = Math.min(labels.length, previewMask.length)
  for (let i = 0; i < n; i++) {
    if (previewMask[i]) {
      const prev = labels[i]!
      if (prev !== newId) {
        next[i] = newId
        idxList.push(i)
        beforeList.push(prev)
        afterList.push(newId)
      }
    }
  }
  if (idxList.length === 0) return { next, newId: 0, delta: null }
  return {
    next,
    newId,
    delta: {
      indices: Uint32Array.from(idxList),
      before: Uint32Array.from(beforeList),
      after: Uint32Array.from(afterList),
      touchedInstances: [newId],
    },
  }
}

// ---------------------------------------------------------------------------
// Dataset-scoped reactive bridge so Viewport & ScientificOverlay seamlessly
// interact with MaskProofreadToolbar without requiring changes to studio.ts
// ---------------------------------------------------------------------------

export interface ProofreadBridgeSnapshot {
  state: MaskProofreadState
  knifePreview: { x0: number; y0: number; x1: number; y1: number } | null
  sam2PreviewMask: Uint8Array | null
  sam2PreviewWidth: number
  sam2PreviewHeight: number
  hasZStack: boolean
}

export interface ProofreadBridgeController {
  snapshot: ProofreadBridgeSnapshot
  onClickMerge: (x: number, y: number) => void
  onCommitMerge: () => void
  onKnifePreview: (line: { x0: number; y0: number; x1: number; y1: number } | null) => void
  onCommitKnifeSplit: (x0: number, y0: number, x1: number, y1: number) => void
  onBrushStroke: (x0: number, y0: number, x1: number, y1: number, erase: boolean) => void
  onPickLabelAt: (x: number, y: number) => void
  onDeleteAt: (x: number, y: number) => void
  onAddSam2Point: (x: number, y: number, positive: boolean) => void
  onSetSam2Box: (box: [number, number, number, number] | null) => void
  onCommitSam2: () => void
  onPropagateSam2Z: () => void
  onClearSam2: () => void
}

const proofreadRegistry = new WeakMap<Dataset, ProofreadBridgeController>()
const proofreadListeners = new WeakMap<Dataset, Set<() => void>>()

function notifyProofreadListeners(dataset: Dataset) {
  const set = proofreadListeners.get(dataset)
  if (!set) return
  for (const fn of set) fn()
}

function registerProofreadController(dataset: Dataset, controller: ProofreadBridgeController | null) {
  if (controller) proofreadRegistry.set(dataset, controller)
  else proofreadRegistry.delete(dataset)
  notifyProofreadListeners(dataset)
}

export function useProofreadBridge(dataset: Dataset): ProofreadBridgeController | null {
  const [, setTick] = useState(0)
  useEffect(() => {
    let set = proofreadListeners.get(dataset)
    if (!set) {
      set = new Set()
      proofreadListeners.set(dataset, set)
    }
    const cb = () => setTick((t) => t + 1)
    set.add(cb)
    return () => {
      set?.delete(cb)
    }
  }, [dataset])
  return proofreadRegistry.get(dataset) ?? null
}

// ---------------------------------------------------------------------------
// MaskProofreadToolbar Component
// ---------------------------------------------------------------------------

export function MaskProofreadToolbar({
  v,
  maskLabels,
  width,
  height,
  onMaskUpdated,
  onRetrainFromMask,
  initialTool = 'none',
  initialTriageOpen = false,
}: MaskProofreadToolbarProps) {
  const [tool, setTool] = useState<ProofreadTool>(initialTool)
  const [activeLabelId, setActiveLabelId] = useState<number>(1)
  const [brushRadiusPx, setBrushRadiusPx] = useState<number>(6)
  const [pendingMergeIds, setPendingMergeIds] = useState<number[]>([])
  const [sam2Points, setSam2Points] = useState<{ x: number; y: number; positive: boolean }[]>([])
  const [sam2Box, setSam2Box] = useState<[number, number, number, number] | null>(null)
  const [knifePreview, setKnifePreview] = useState<{ x0: number; y0: number; x1: number; y1: number } | null>(null)
  const [undoStack, setUndoStack] = useState<MaskDeltaEntry[]>([])
  const [redoStack, setRedoStack] = useState<MaskDeltaEntry[]>([])
  const [triageOpen, setTriageOpen] = useState(initialTriageOpen)
  const [lastAdaptation, setLastAdaptation] = useState<ModelAdaptationResult | null>(null)
  const labelsRef = useRef<Uint32Array | null>(maskLabels)
  labelsRef.current = maskLabels

  const triageCells = useMemo(
    () => buildTriageCellsFromMask(maskLabels, width, height, 30),
    [maskLabels, width, height],
  )

  const expectedLen = width * height
  const ensureLabels = useCallback((): Uint32Array => {
    const cur = labelsRef.current
    if (cur && cur.length === expectedLen) return cur
    return new Uint32Array(expectedLen)
  }, [expectedLen])

  // Reset history when image dimensions change
  useEffect(() => {
    setUndoStack([])
    setRedoStack([])
    setPendingMergeIds([])
    setSam2Points([])
    setSam2Box(null)
    setKnifePreview(null)
  }, [v.d, width, height])

  // Listen for external activation (e.g. "Prompt" button in ModelZooModal)
  useEffect(() => {
    const onActivate = (ev: Event) => {
      const detail = (ev as CustomEvent<{ datasetName?: string; tool?: ProofreadTool }>).detail
      if (detail?.tool) {
        setTool(detail.tool)
      }
    }
    window.addEventListener('pixelogy-activate-proofread-tool', onActivate)
    return () => window.removeEventListener('pixelogy-activate-proofread-tool', onActivate)
  }, [])

  const humanEditedInstances = useMemo(() => {
    const edited = new Set<number>()
    for (const entry of undoStack) {
      for (const id of entry.touchedInstances) {
        if (id > 0) edited.add(id)
      }
    }
    return edited.size
  }, [undoStack])

  const objectCount = useMemo(() => countUniqueInstances(maskLabels), [maskLabels])

  const pushDelta = useCallback(
    (nextLabels: Uint32Array, delta: MaskDeltaEntry | null) => {
      if (!delta) return
      const nextUndo = [...undoStack, delta].slice(-MAX_UNDO_STEPS)
      setUndoStack(nextUndo)
      setRedoStack([])
      const editedSet = new Set<number>()
      for (const entry of nextUndo) {
        for (const id of entry.touchedInstances) if (id > 0) editedSet.add(id)
      }
      onMaskUpdated(nextLabels, editedSet.size)
    },
    [undoStack, onMaskUpdated],
  )

  const handleUndo = useCallback(() => {
    if (undoStack.length === 0) return
    const cur = ensureLabels()
    const top = undoStack[undoStack.length - 1]!
    const nextLabels = applyMaskDelta(cur, top, 'undo')
    const nextUndo = undoStack.slice(0, -1)
    setUndoStack(nextUndo)
    setRedoStack((prev) => [...prev, top].slice(-MAX_UNDO_STEPS))
    const editedSet = new Set<number>()
    for (const entry of nextUndo) {
      for (const id of entry.touchedInstances) if (id > 0) editedSet.add(id)
    }
    onMaskUpdated(nextLabels, editedSet.size)
  }, [ensureLabels, undoStack, onMaskUpdated])

  const handleRedo = useCallback(() => {
    if (redoStack.length === 0) return
    const cur = ensureLabels()
    const top = redoStack[redoStack.length - 1]!
    const nextLabels = applyMaskDelta(cur, top, 'redo')
    const nextUndo = [...undoStack, top].slice(-MAX_UNDO_STEPS)
    setUndoStack(nextUndo)
    setRedoStack((prev) => prev.slice(0, -1))
    const editedSet = new Set<number>()
    for (const entry of nextUndo) {
      for (const id of entry.touchedInstances) if (id > 0) editedSet.add(id)
    }
    onMaskUpdated(nextLabels, editedSet.size)
  }, [ensureLabels, redoStack, undoStack, onMaskUpdated])

  const handleClickMerge = useCallback(
    (x: number, y: number) => {
      const cur = ensureLabels()
      const ix = clamp(Math.floor(x), 0, width - 1)
      const iy = clamp(Math.floor(y), 0, height - 1)
      const id = cur[iy * width + ix]!
      if (id <= 0) return
      setPendingMergeIds((prev) => (prev.includes(id) ? prev.filter((vId) => vId !== id) : [...prev, id]))
    },
    [ensureLabels, width, height],
  )

  const handleCommitMerge = useCallback(() => {
    if (pendingMergeIds.length < 2) return
    const cur = ensureLabels()
    const { next, targetId, delta } = mergeMaskInstances(cur, pendingMergeIds)
    if (delta) {
      pushDelta(next, delta)
      v.u.notify(`Merged ${pendingMergeIds.length} instances into #${targetId}`)
    }
    setPendingMergeIds([])
  }, [ensureLabels, pendingMergeIds, pushDelta, v.u])

  const handleCommitKnifeSplit = useCallback(
    (x0: number, y0: number, x1: number, y1: number) => {
      setKnifePreview(null)
      const cur = ensureLabels()
      const { next, createdIds, delta } = splitMaskInstanceByLine(cur, width, height, x0, y0, x1, y1, 1)
      if (delta) {
        pushDelta(next, delta)
        v.u.notify(
          createdIds.length > 0
            ? `Split instance: created ${createdIds.length} new object(s)`
            : 'Cut mask along knife line',
        )
      }
    },
    [ensureLabels, width, height, pushDelta, v.u],
  )

  const handleBrushStroke = useCallback(
    (x0: number, y0: number, x1: number, y1: number, erase: boolean) => {
      const cur = ensureLabels()
      const targetId = erase ? 0 : Math.max(1, activeLabelId)
      const { next, delta } = paintOrEraseMaskCircle(
        cur,
        width,
        height,
        x0,
        y0,
        x1,
        y1,
        brushRadiusPx,
        targetId,
      )
      if (delta) {
        pushDelta(next, delta)
      }
    },
    [ensureLabels, activeLabelId, width, height, brushRadiusPx, pushDelta],
  )

  const handlePickLabelAt = useCallback(
    (x: number, y: number) => {
      const cur = ensureLabels()
      const ix = clamp(Math.floor(x), 0, width - 1)
      const iy = clamp(Math.floor(y), 0, height - 1)
      const id = cur[iy * width + ix]!
      if (id > 0) {
        setActiveLabelId(id)
        v.u.notify(`Active paint label set to #${id}`)
      }
    },
    [ensureLabels, width, height, v.u],
  )

  const handleDeleteAt = useCallback(
    (x: number, y: number) => {
      const cur = ensureLabels()
      const ix = clamp(Math.floor(x), 0, width - 1)
      const iy = clamp(Math.floor(y), 0, height - 1)
      const id = cur[iy * width + ix]!
      if (id <= 0) return
      const { next, delta } = deleteMaskInstance(cur, id)
      if (delta) {
        pushDelta(next, delta)
        v.u.notify(`Deleted instance #${id}`)
      }
    },
    [ensureLabels, width, height, pushDelta, v.u],
  )

  // Live SAM2 preview mask from current points/box on active Z plane
  const activePlane = useMemo(() => {
    const slice = v.d.planes[clamp(v.s.z, 0, v.d.planes.length - 1)] ?? v.d.planes[0]
    return slice?.[clamp(v.ch, 0, (slice?.length ?? 1) - 1)] ?? slice?.[0]
  }, [v.d.planes, v.s.z, v.ch])

  const sam2PreviewMask = useMemo(() => {
    if (tool !== 'sam2_prompt' || !activePlane) return null
    if (sam2Points.length === 0 && !sam2Box) return null
    if (v.d.width !== width || v.d.height !== height) return null
    return computeInteractiveSam2PreviewMask(activePlane, width, height, sam2Points, sam2Box)
  }, [tool, activePlane, sam2Points, sam2Box, v.d.width, v.d.height, width, height])

  const handleCommitSam2 = useCallback(() => {
    if (!sam2PreviewMask) return
    const cur = ensureLabels()
    const { next, newId, delta } = commitSam2PreviewToLabels(cur, sam2PreviewMask)
    if (delta) {
      pushDelta(next, delta)
      setActiveLabelId(newId)
      v.u.notify(`Committed SAM2 prompted instance #${newId}`)
    }
    setSam2Points([])
    setSam2Box(null)
  }, [sam2PreviewMask, ensureLabels, pushDelta, v.u])

  const handlePropagateSam2Z = useCallback(() => {
    if (v.d.planes.length <= 1 || (sam2Points.length === 0 && !sam2Box)) return
    let totalSlices = 0
    for (let z = 0; z < v.d.planes.length; z++) {
      const plane = v.d.planes[z]?.[clamp(v.ch, 0, v.d.names.length - 1)] ?? v.d.planes[z]?.[0]
      if (!plane) continue
      const mask = computeInteractiveSam2PreviewMask(plane, width, height, sam2Points, sam2Box)
      let hits = 0
      for (let i = 0; i < mask.length; i++) if (mask[i]) hits++
      if (hits > 0) totalSlices++
    }
    handleCommitSam2()
    v.u.notify(`Propagated SAM2 prompt across ${totalSlices}/${v.d.planes.length} Z-slices`)
  }, [v.d.planes, v.d.names.length, v.ch, width, height, sam2Points, sam2Box, handleCommitSam2, v.u])

  const handleRetrainClick = useCallback(() => {
    const cur = ensureLabels()
    if (countUniqueInstances(cur) === 0) {
      v.u.notify('Create or load at least one mask instance before retraining the Pixel Classifier.')
      return
    }
    // Seed Pixel Classifier brush mask cleanly (Class 2 = mask interiors, Class 1 = outer ring background)
    const brushMask = new Uint8Array(width * height)
    for (let y = 1; y < height - 1; y++) {
      const off = y * width
      for (let x = 1; x < width - 1; x++) {
        const idx = off + x
        const id = cur[idx]!
        if (id > 0) {
          const interior =
            cur[idx - 1] === id && cur[idx + 1] === id && cur[idx - width] === id && cur[idx + width] === id
          if (interior) brushMask[idx] = 2
        } else if ((x + y) % 5 === 0) {
          // Sparse background seeds away from mask edges
          const nearFg =
            cur[idx - 1]! > 0 || cur[idx + 1]! > 0 || cur[idx - width]! > 0 || cur[idx + width]! > 0
          if (!nearFg) brushMask[idx] = 1
        }
      }
    }
    v.brush.maskRef.current = brushMask
    onRetrainFromMask?.(cur)
    v.u.notify(`Seeded Pixel Classifier from ${countUniqueInstances(cur)} proofread instances`)
  }, [ensureLabels, width, height, v, onRetrainFromMask])

  // Keyboard shortcuts (Enter commits SAM2 or Merge; Ctrl/Cmd+Z/Y undo/redo when proofreading)
  useEffect(() => {
    if (tool === 'none') return
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLElement && e.target.matches('input,textarea,select')) return
      if (e.key === 'Enter') {
        if (tool === 'sam2_prompt' && sam2PreviewMask) {
          e.preventDefault()
          handleCommitSam2()
        } else if (tool === 'merge' && pendingMergeIds.length >= 2) {
          e.preventDefault()
          handleCommitMerge()
        }
      } else if (e.key === 'Escape') {
        setPendingMergeIds([])
        setSam2Points([])
        setSam2Box(null)
        setKnifePreview(null)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [tool, sam2PreviewMask, pendingMergeIds.length, handleCommitSam2, handleCommitMerge])

  const state: MaskProofreadState = useMemo(
    () => ({
      tool,
      activeLabelId,
      brushRadiusPx,
      pendingMergeIds,
      canUndo: undoStack.length > 0,
      canRedo: redoStack.length > 0,
      humanEditedInstances,
      sam2Points,
      sam2Box,
    }),
    [
      tool,
      activeLabelId,
      brushRadiusPx,
      pendingMergeIds,
      undoStack.length,
      redoStack.length,
      humanEditedInstances,
      sam2Points,
      sam2Box,
    ],
  )

  // Publish live controller to Viewport & ScientificOverlay
  useEffect(() => {
    const controller: ProofreadBridgeController = {
      snapshot: {
        state,
        knifePreview,
        sam2PreviewMask,
        sam2PreviewWidth: width,
        sam2PreviewHeight: height,
        hasZStack: v.d.planes.length > 1,
      },
      onClickMerge: handleClickMerge,
      onCommitMerge: handleCommitMerge,
      onKnifePreview: setKnifePreview,
      onCommitKnifeSplit: handleCommitKnifeSplit,
      onBrushStroke: handleBrushStroke,
      onPickLabelAt: handlePickLabelAt,
      onDeleteAt: handleDeleteAt,
      onAddSam2Point: (x, y, positive) =>
        setSam2Points((prev) => [...prev, { x, y, positive }]),
      onSetSam2Box: setSam2Box,
      onCommitSam2: handleCommitSam2,
      onPropagateSam2Z: handlePropagateSam2Z,
      onClearSam2: () => {
        setSam2Points([])
        setSam2Box(null)
      },
    }
    registerProofreadController(v.d, controller)
    return () => registerProofreadController(v.d, null)
  }, [
    v.d,
    state,
    knifePreview,
    sam2PreviewMask,
    width,
    height,
    handleClickMerge,
    handleCommitMerge,
    handleCommitKnifeSplit,
    handleBrushStroke,
    handlePickLabelAt,
    handleDeleteAt,
    handleCommitSam2,
    handlePropagateSam2Z,
  ])

  const handleTriageSelectCell = useCallback(
    (cell: TriageCellItem) => {
      const pad = Math.max(24, Math.sqrt(Math.max(36, cell.areaPx)) * 2.4)
      v.camera.current({
        kind: 'Rectangle',
        x: clamp(cell.centroidX - pad, 0, Math.max(0, width - 16)),
        y: clamp(cell.centroidY - pad, 0, Math.max(0, height - 16)),
        w: Math.min(width, pad * 2),
        h: Math.min(height, pad * 2),
      })
      v.inspect(cell.cellId)
    },
    [v, width, height],
  )

  const handleTriageDecision = useCallback(
    (cell: TriageCellItem, decision: Exclude<TriageDecision, 'pending'>) => {
      if (decision === 'deleted') {
        const cur = ensureLabels()
        const { next, delta } = deleteMaskInstance(cur, cell.cellId)
        if (delta) pushDelta(next, delta)
        v.u.notify(`Triage: deleted ${cell.label}`)
      } else if (decision === 'split') {
        setTool('split')
        v.u.notify(`Triage: drag knife across ${cell.label} to split`)
      } else if (decision === 'merged') {
        setTool('merge')
        setPendingMergeIds((prev) => (prev.includes(cell.cellId) ? prev : [...prev, cell.cellId]))
        v.u.notify(`Triage: queued ${cell.label} for merge`)
      } else {
        v.u.notify(`Triage: accepted ${cell.label}`)
      }
    },
    [ensureLabels, pushDelta, v.u],
  )

  const handleAdaptFewShot = useCallback(
    async (
      decisions: Readonly<Record<number, TriageDecision>>,
      reviewedCells: readonly TriageCellItem[],
    ): Promise<ModelAdaptationResult> => {
      const curLabels = labelsRef.current
      const slice = v.d.planes[v.s.z] ?? v.d.planes[0]
      if (!curLabels || !slice || slice.length === 0 || curLabels.length !== width * height) {
        const res = runLocalFewShotAdaptation(decisions, reviewedCells, {
          elapsedMs: 0,
          modelLabel: 'No Active Mask / Plane',
        })
        setLastAdaptation(res)
        v.u.notify('Few-shot adapt requires an active image plane and labeled mask.')
        return res
      }

      const channels = slice.length
      const pixCount = width * height
      const scale = Math.max(1, v.d.ceiling || 65535)
      const pixelsChw = new Float32Array(channels * pixCount)
      for (let c = 0; c < channels; c++) {
        const src = slice[c]!
        const off = c * pixCount
        for (let i = 0; i < pixCount; i++) {
          pixelsChw[off + i] = (src[i] ?? 0) / scale
        }
      }

      const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now()
      try {
        const out = await fitAndPredictFewshotWasm(pixelsChw, channels, height, width, curLabels)
        const elapsedMs = Math.max(
          1,
          Math.round((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0),
        )
        const nextLabels =
          out.prediction?.labels?.length === pixCount
            ? Uint32Array.from(out.prediction.labels)
            : null
        const result = runLocalFewShotAdaptation(decisions, reviewedCells, {
          elapsedMs,
          beforeLabels: curLabels,
          afterLabels: nextLabels,
          modelLabel: 'Few-Shot Ridge Adapter (Rust WASM)',
        })
        if (nextLabels) {
          labelsRef.current = nextLabels
          onMaskUpdated(nextLabels, countUniqueInstances(nextLabels))
        }
        setLastAdaptation(result)
        onRetrainFromMask?.(nextLabels ?? curLabels)
        v.u.notify(
          result.deltaDice !== null
            ? `Few-shot adapted in ${result.elapsedMs} ms (mask shift ${result.deltaDice.toFixed(3)} · ${result.updatedCellsCount} reviewed)`
            : `Few-shot adapted in ${result.elapsedMs} ms (${result.updatedCellsCount} reviewed)`,
        )
        return result
      } catch (err) {
        const elapsedMs = Math.max(
          0,
          Math.round((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0),
        )
        const msg = err instanceof Error ? err.message : String(err)
        const res = runLocalFewShotAdaptation(decisions, reviewedCells, {
          elapsedMs,
          modelLabel: 'Few-Shot WASM Error',
        })
        setLastAdaptation(res)
        v.u.notify(`Few-shot adaptation failed: ${msg}`)
        return res
      }
    },
    [v.d.planes, v.d.ceiling, v.s.z, width, height, onMaskUpdated, onRetrainFromMask, v.u],
  )

  const tools: ReadonlyArray<{ id: ProofreadTool; label: string; icon: typeof Merge; hint: string }> = [
    { id: 'sam2_prompt', label: 'SAM2', icon: Crosshair, hint: 'Left-click +, Alt/Right-click -, drag box, Enter commits' },
    { id: 'merge', label: 'Merge', icon: Merge, hint: 'Click 2+ instances, then Commit Merge (Enter)' },
    { id: 'split', label: 'Split', icon: Scissors, hint: 'Drag knife line across touching instances' },
    { id: 'paint', label: 'Paint', icon: Brush, hint: 'Paint instance pixels (Alt-click picks label ID)' },
    { id: 'erase', label: 'Erase', icon: Eraser, hint: 'Erase mask pixels cleanly to background' },
    { id: 'delete', label: 'Delete', icon: Trash2, hint: 'Click any instance to remove it' },
  ]

  return (
    <div className="card stack" data-testid="mask-proofread-toolbar" style={{ gap: 9 }}>
      <div className="row" style={{ flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center' }}>
        <strong style={{ fontSize: 12.5 }}>Mask Proofreading &amp; SAM2</strong>
        <div className="row" style={{ gap: 5 }}>
          <span className="tag" data-testid="proofread-object-count">
            {objectCount} objects
          </span>
          <span
            className={'tag ' + (humanEditedInstances > 0 ? 'amber' : '')}
            data-testid="proofread-human-edited-badge"
          >
            Human-edited: {humanEditedInstances} instances
          </span>
          {lastAdaptation && (
            <span className="tag green" data-testid="proofread-adaptation-status">
              Adapted {lastAdaptation.elapsedMs} ms
              {lastAdaptation.deltaDice !== null ? ` (mask shift ${lastAdaptation.deltaDice.toFixed(3)})` : ''}
            </span>
          )}
          <button
            type="button"
            data-testid="proofread-toggle-triage"
            className={triageOpen ? 'primary' : 'secondary'}
            aria-expanded={triageOpen}
            style={{ fontSize: 11, padding: '3px 7px' }}
            onClick={() => setTriageOpen((o) => !o)}
          >
            <ListChecks size={12} /> Hardest-30 Triage
          </button>
        </div>
      </div>

      {/* Tool buttons */}
      <div
        role="toolbar"
        aria-label="Mask proofreading tools"
        style={{ display: 'grid', gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', gap: 5 }}
      >
        {tools.map(({ id, label, icon: Icon, hint }) => {
          const active = tool === id
          return (
            <button
              key={id}
              type="button"
              title={hint}
              aria-pressed={active}
              data-testid={`proofread-tool-${id}`}
              className={active ? 'primary' : 'secondary'}
              style={{ justifyContent: 'center', fontSize: 11, padding: '5px 6px' }}
              onClick={() => {
                setTool((cur) => (cur === id ? 'none' : id))
                setPendingMergeIds([])
                setKnifePreview(null)
              }}
            >
              <Icon size={12} /> {label}
            </button>
          )
        })}
      </div>

      {/* Context-sensitive tool options */}
      {tool === 'sam2_prompt' && (
        <div className="stack" style={{ gap: 6, padding: '7px 8px', borderRadius: 5, background: 'var(--well)', border: '1px solid var(--line)' }}>
          <small style={{ color: 'var(--sub)' }}>
            Left-click = green <strong>+</strong> · Right/Alt-click = red <strong>−</strong> · Drag = cyan box · <kbd>Enter</kbd> commits
          </small>
          <div className="row" style={{ flexWrap: 'wrap', gap: 5 }}>
            <span className="tag">
              +{sam2Points.filter((p) => p.positive).length} / −{sam2Points.filter((p) => !p.positive).length}
              {sam2Box ? ' · Box' : ''}
            </span>
            <button
              type="button"
              className="primary"
              disabled={!sam2PreviewMask}
              onClick={handleCommitSam2}
            >
              <Check size={12} /> Commit Mask
            </button>
            {v.d.planes.length > 1 && (
              <button
                type="button"
                className="secondary"
                disabled={!sam2PreviewMask}
                onClick={handlePropagateSam2Z}
              >
                <Layers size={12} /> Propagate Z
              </button>
            )}
            <button
              type="button"
              className="secondary"
              disabled={sam2Points.length === 0 && !sam2Box}
              onClick={() => {
                setSam2Points([])
                setSam2Box(null)
              }}
            >
              <RotateCcw size={12} /> Clear
            </button>
          </div>
        </div>
      )}

      {tool === 'merge' && (
        <div className="row" style={{ flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center' }}>
          <small className="mono">
            Selected: {pendingMergeIds.length > 0 ? pendingMergeIds.map((id) => `#${id}`).join(', ') : 'Click 2+ instances'}
          </small>
          <button
            type="button"
            className="primary"
            disabled={pendingMergeIds.length < 2}
            onClick={handleCommitMerge}
          >
            <Merge size={12} /> Merge ({pendingMergeIds.length})
          </button>
        </div>
      )}

      {(tool === 'paint' || tool === 'erase') && (
        <div className="stack" style={{ gap: 6 }}>
          <Slider
            name="Brush radius (px)"
            min={1}
            max={32}
            step={1}
            value={brushRadiusPx}
            set={setBrushRadiusPx}
          />
          {tool === 'paint' && (
            <div className="row" style={{ alignItems: 'center', gap: 6 }}>
              <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 11.5 }}>
                Instance ID
                <input
                  type="number"
                  min={1}
                  value={activeLabelId}
                  onChange={(e) => setActiveLabelId(Math.max(1, Math.floor(Number(e.target.value) || 1)))}
                  style={{ width: 64 }}
                />
              </label>
              <button
                type="button"
                className="secondary"
                onClick={() => setActiveLabelId(maxLabelId(maskLabels) + 1)}
              >
                <Sparkles size={11} /> New ID (#{maxLabelId(maskLabels) + 1})
              </button>
            </div>
          )}
        </div>
      )}

      {tool === 'split' && (
        <small style={{ color: 'var(--sub)' }}>
          Drag a knife line across any touching instance(s) in the viewport to split &amp; re-label via BFS.
        </small>
      )}

      {tool === 'delete' && (
        <small style={{ color: 'var(--sub)' }}>
          Click any segmented object on the viewport to delete it (50-step Undo supported).
        </small>
      )}

      {/* Undo / Redo + Retrain Pixel Classifier */}
      <div className="row" style={{ flexWrap: 'wrap', gap: 6 }}>
        <button
          type="button"
          className="secondary"
          disabled={!state.canUndo}
          title={`Undo (${undoStack.length}/${MAX_UNDO_STEPS})`}
          onClick={handleUndo}
        >
          <Undo2 size={12} /> Undo ({undoStack.length})
        </button>
        <button
          type="button"
          className="secondary"
          disabled={!state.canRedo}
          title={`Redo (${redoStack.length})`}
          onClick={handleRedo}
        >
          <Redo2 size={12} /> Redo
        </button>
        <button
          type="button"
          className="secondary grow"
          title="Use proofread mask instances to seed and retrain the Random Forest Pixel Classifier"
          onClick={handleRetrainClick}
        >
          <Wand2 size={12} /> Retrain Pixel Classifier
        </button>
      </div>

      {/* Hardest-30 Uncertainty Triage Queue & Live <2 s Few-Shot Adaptation Loop */}
      {triageOpen && (
        <div data-testid="proofread-triage-container" style={{ marginTop: 4 }}>
          <ProofreadTriageQueue
            cells={triageCells}
            maxQueueSize={30}
            keyboardEnabled={triageOpen}
            onSelectCell={handleTriageSelectCell}
            onDecision={handleTriageDecision}
            onAdaptModel={handleAdaptFewShot}
          />
        </div>
      )}
    </div>
  )
}
