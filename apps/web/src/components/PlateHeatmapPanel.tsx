import { useEffect, useMemo, useState } from 'react'
import { Download, Grid3X3, Upload } from 'lucide-react'
import {
  runHcsPlateQcWasm,
  type HcsPlateReport,
  type HcsQcVerdict,
  type HcsWellInput,
  type HcsWellScored,
  type WellRole,
} from '@pixelogy/data'
import type { Session } from '../studio'
import { clamp, download, type Dataset } from '../lib/model'
import { csvEscape } from '../lib/osi-handoff'

export type PlateFormat = '96' | '384'
export type HeatmapPalette = 'Viridis' | 'Cividis' | 'RdBu'
export type WellQcFlag = 'saturated' | 'low-focus' | 'empty' | 'hit'

export interface PlateWellData extends HcsWellInput {
  cellCount: number
  meanIntensity: number
  focusScore: number
  saturatedFraction: number
  qcFlags: WellQcFlag[]
}

export interface PlateQcSummary {
  report: HcsPlateReport
  posCvPct: number
  negCvPct: number
  hitCount: number
  flaggedCount: number
  source: 'wasm' | 'pure-ts'
}

export function formatWellId(row: number, col: number): string {
  const rowLetter = String.fromCharCode(65 + clamp(row, 0, 25))
  const colNum = String(col + 1).padStart(2, '0')
  return `${rowLetter}${colNum}`
}

function neumaierMeanStd(values: readonly number[]): { mean: number; sd: number } | null {
  let sum = 0
  let comp = 0
  let n = 0
  for (let i = 0; i < values.length; i++) {
    const x = values[i]!
    if (!Number.isFinite(x)) continue
    const t = sum + x
    if (Math.abs(sum) >= Math.abs(x)) {
      comp += sum - t + x
    } else {
      comp += x - t + sum
    }
    sum = t
    n++
  }
  if (n === 0) return null
  const mean = (sum + comp) / n
  if (n === 1) return { mean, sd: 0 }

  let sq = 0
  let sqComp = 0
  for (let i = 0; i < values.length; i++) {
    const x = values[i]!
    if (!Number.isFinite(x)) continue
    const d = x - mean
    const d2 = d * d
    const t = sq + d2
    if (Math.abs(sq) >= Math.abs(d2)) {
      sqComp += sq - t + d2
    } else {
      sqComp += d2 - t + sq
    }
    sq = t
  }
  const variance = Math.max(0, (sq + sqComp) / (n - 1))
  return { mean, sd: Math.sqrt(variance) }
}

/**
 * Pure-TypeScript exact formula parity with `pixelogy_engine::hcs::compute_hcs_plate_qc`.
 * Uses Neumaier compensated summation and unbiased sample standard deviation (`n - 1`).
 */
export function computeHcsPlateQcPure(wells: readonly HcsWellInput[]): HcsPlateReport {
  if (!wells.length) {
    throw new Error('wells must not be empty')
  }
  const pos: number[] = []
  const neg: number[] = []
  let sampleCount = 0
  for (const w of wells) {
    if (!Number.isFinite(w.value)) {
      throw new Error(`well '${w.well_id}' has non-finite value`)
    }
    if (w.role === 'positive_control') pos.push(w.value)
    else if (w.role === 'negative_control') neg.push(w.value)
    else sampleCount++
  }
  if (pos.length < 2 || neg.length < 2) {
    throw new Error('HCS plate QC requires >= 2 positive_control and >= 2 negative_control wells')
  }
  const posStats = neumaierMeanStd(pos)
  const negStats = neumaierMeanStd(neg)
  if (!posStats || !negStats) {
    throw new Error('failed to compute control statistics')
  }
  const sep = Math.abs(posStats.mean - negStats.mean)
  if (sep <= 1e-12) {
    throw new Error('positive and negative control means are indistinguishable')
  }
  const z_prime = 1.0 - (3.0 * (posStats.sd + negStats.sd)) / sep
  const ssmdDenom = Math.max(Math.sqrt(posStats.sd * posStats.sd + negStats.sd * negStats.sd), 1e-12)
  const ssmd = (posStats.mean - negStats.mean) / ssmdDenom
  const signal_to_background = Math.abs(negStats.mean) > 1e-12 ? posStats.mean / negStats.mean : 0.0
  const verdict: HcsQcVerdict = z_prime >= 0.5 ? 'excellent' : z_prime >= 0.0 ? 'marginal' : 'poor'
  const delta = posStats.mean - negStats.mean

  const scored: HcsWellScored[] = wells.map((w) => ({
    well_id: w.well_id,
    row: w.row,
    col: w.col,
    role: w.role,
    value: w.value,
    pct_activity: (100.0 * (w.value - negStats.mean)) / delta,
    z_score_vs_neg: negStats.sd > 1e-12 ? (w.value - negStats.mean) / negStats.sd : 0.0,
  }))

  return {
    well_count: wells.length,
    positive_count: pos.length,
    negative_count: neg.length,
    sample_count: sampleCount,
    mean_pos: posStats.mean,
    sd_pos: posStats.sd,
    mean_neg: negStats.mean,
    sd_neg: negStats.sd,
    z_prime,
    ssmd,
    signal_to_background,
    verdict,
    wells: scored,
  }
}

export function summarizePlateQc(
  wells: readonly PlateWellData[],
  report: HcsPlateReport,
  source: 'wasm' | 'pure-ts' = 'pure-ts',
  hitZThreshold = 3.0,
): PlateQcSummary {
  const posCvPct = Math.abs(report.mean_pos) > 1e-12 ? (100 * report.sd_pos) / Math.abs(report.mean_pos) : 0
  const negCvPct = Math.abs(report.mean_neg) > 1e-12 ? (100 * report.sd_neg) / Math.abs(report.mean_neg) : 0
  const scoredById = new Map<string, HcsWellScored>()
  for (const sw of report.wells) scoredById.set(sw.well_id, sw)

  let hitCount = 0
  let flaggedCount = 0
  for (const w of wells) {
    const sw = scoredById.get(w.well_id)
    const isHit =
      w.role === 'sample' &&
      sw != null &&
      (Math.abs(sw.z_score_vs_neg) >= hitZThreshold || sw.pct_activity >= 70)
    if (isHit) hitCount++
    if (w.qcFlags.length > 0 || isHit) flaggedCount++
  }

  return { report, posCvPct, negCvPct, hitCount, flaggedCount, source }
}

const PALETTE_STOPS: Record<HeatmapPalette, [number, number, number][]> = {
  Viridis: [
    [68, 1, 84],
    [59, 82, 139],
    [33, 145, 140],
    [94, 201, 98],
    [253, 231, 37],
  ],
  Cividis: [
    [0, 32, 77],
    [65, 77, 107],
    [124, 123, 120],
    [188, 175, 111],
    [253, 234, 69],
  ],
  RdBu: [
    [33, 102, 172],
    [103, 169, 207],
    [247, 247, 247],
    [239, 138, 98],
    [178, 24, 43],
  ],
}

export function samplePaletteColor(t: number, palette: HeatmapPalette): string {
  const stops = PALETTE_STOPS[palette]
  const u = clamp(Number.isFinite(t) ? t : 0.5, 0, 1) * (stops.length - 1)
  const i = Math.min(stops.length - 2, Math.floor(u))
  const f = u - i
  const a = stops[i]!
  const b = stops[i + 1]!
  const r = Math.round(a[0] + (b[0] - a[0]) * f)
  const g = Math.round(a[1] + (b[1] - a[1]) * f)
  const bl = Math.round(a[2] + (b[2] - a[2]) * f)
  return `rgb(${r},${g},${bl})`
}

export function derivePlateFromDataset(
  d: Dataset,
  z: number,
  ch: number,
  format: PlateFormat,
  cellCentroids?: readonly { x: number; y: number }[],
): PlateWellData[] {
  const rows = format === '384' ? 16 : 8
  const cols = format === '384' ? 24 : 12
  const plane = d.planes[clamp(z, 0, Math.max(0, d.planes.length - 1))]?.[
    clamp(ch, 0, Math.max(0, d.names.length - 1))
  ] ?? d.planes[0]![0]!
  const w = Math.max(1, d.width)
  const h = Math.max(1, d.height)
  const ceiling = Number.isFinite(d.ceiling) && d.ceiling > 0 ? d.ceiling : Infinity

  // Global low/high for foreground proxy
  let gMin = Infinity
  let gMax = -Infinity
  const stride = Math.max(1, Math.floor(plane.length / 4096))
  for (let i = 0; i < plane.length; i += stride) {
    const val = plane[i]!
    if (!Number.isFinite(val)) continue
    if (val < gMin) gMin = val
    if (val > gMax) gMax = val
  }
  const gSpan = Math.max(1e-6, gMax - gMin)
  const fgThresh = gMin + gSpan * 0.25

  const centroidCounts = new Int32Array(rows * cols)
  if (cellCentroids?.length) {
    for (const pt of cellCentroids) {
      const r = clamp(Math.floor((pt.y / h) * rows), 0, rows - 1)
      const c = clamp(Math.floor((pt.x / w) * cols), 0, cols - 1)
      centroidCounts[r * cols + c] = centroidCounts[r * cols + c]! + 1
    }
  }

  const rawWells: PlateWellData[] = []
  const focusScores: number[] = []

  for (let r = 0; r < rows; r++) {
    const y0 = Math.floor((r * h) / rows)
    const y1 = Math.max(y0 + 1, Math.floor(((r + 1) * h) / rows))
    for (let c = 0; c < cols; c++) {
      const x0 = Math.floor((c * w) / cols)
      const x1 = Math.max(x0 + 1, Math.floor(((c + 1) * w) / cols))
      let sum = 0
      let cnt = 0
      let satCnt = 0
      let fgCnt = 0
      let gradSum = 0
      const stepY = Math.max(1, Math.floor((y1 - y0) / 16))
      const stepX = Math.max(1, Math.floor((x1 - x0) / 16))
      for (let y = y0; y < y1; y += stepY) {
        const rowOff = y * w
        for (let x = x0; x < x1; x += stepX) {
          const val = plane[rowOff + x]!
          if (!Number.isFinite(val)) continue
          sum += val
          cnt++
          if (val >= ceiling * 0.995) satCnt++
          if (val >= fgThresh) fgCnt++
          if (x + 1 < x1 && y + 1 < y1) {
            const gx = Math.abs(plane[rowOff + x + 1]! - val)
            const gy = Math.abs(plane[(y + 1) * w + x]! - val)
            gradSum += gx + gy
          }
        }
      }
      const mean = cnt > 0 ? sum / cnt : 0
      const satFrac = cnt > 0 ? satCnt / cnt : 0
      const focus = cnt > 0 ? gradSum / (cnt * gSpan) : 0
      focusScores.push(focus)
      const estCells = cellCentroids?.length
        ? centroidCounts[r * cols + c]!
        : Math.max(0, Math.round((fgCnt / Math.max(1, cnt)) * 120))
      const role: WellRole =
        c === 0 ? 'negative_control' : c === cols - 1 ? 'positive_control' : 'sample'
      rawWells.push({
        well_id: formatWellId(r, c),
        row: r,
        col: c,
        role,
        value: mean,
        cellCount: estCells,
        meanIntensity: mean,
        focusScore: focus,
        saturatedFraction: satFrac,
        qcFlags: [],
      })
    }
  }

  const sortedFocus = [...focusScores].sort((a, b) => a - b)
  const medFocus = sortedFocus[Math.floor(sortedFocus.length / 2)] ?? 0
  const lowFocusCut = medFocus * 0.35

  // Attach initial physical QC flags (`saturated`, `low-focus`, `empty`)
  for (const well of rawWells) {
    const flags: WellQcFlag[] = []
    if (well.saturatedFraction >= 0.02) flags.push('saturated')
    if (medFocus > 1e-6 && well.focusScore < lowFocusCut) flags.push('low-focus')
    if (well.cellCount === 0 && well.meanIntensity <= gMin + gSpan * 0.04) flags.push('empty')
    well.qcFlags = flags
  }

  return rawWells
}

export function buildPlateMatrixCsv(
  wells: readonly PlateWellData[],
  format: PlateFormat,
  scoredById: ReadonlyMap<string, HcsWellScored>,
): string {
  const rows = format === '384' ? 16 : 8
  const cols = format === '384' ? 24 : 12
  const byPos = new Map<string, PlateWellData>()
  for (const w of wells) byPos.set(`${w.row}:${w.col}`, w)

  const lines: string[] = []
  lines.push(['Row', ...Array.from({ length: cols }, (_, c) => String(c + 1).padStart(2, '0'))].join(','))
  for (let r = 0; r < rows; r++) {
    const rowLabel = String.fromCharCode(65 + r)
    const vals: string[] = [rowLabel]
    for (let c = 0; c < cols; c++) {
      const well = byPos.get(`${r}:${c}`)
      vals.push(well ? well.value.toFixed(4) : '')
    }
    lines.push(vals.join(','))
  }
  lines.push('')
  lines.push(
    ['Well_ID', 'Role', 'Mean_Intensity', 'Cell_Count', 'Pct_Activity', 'Z_Score_vs_Neg', 'QC_Flags']
      .map(csvEscape)
      .join(','),
  )
  for (const w of wells) {
    const sc = scoredById.get(w.well_id)
    lines.push(
      [
        w.well_id,
        w.role,
        w.meanIntensity.toFixed(4),
        w.cellCount,
        sc ? sc.pct_activity.toFixed(2) : '',
        sc ? sc.z_score_vs_neg.toFixed(3) : '',
        w.qcFlags.join(';'),
      ]
        .map(csvEscape)
        .join(','),
    )
  }
  return lines.join('\n') + '\n'
}

function parseImportedPlateCsv(text: string, format: PlateFormat): PlateWellData[] {
  const rows = format === '384' ? 16 : 8
  const cols = format === '384' ? 24 : 12
  const lines = text
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean)
  const parsed: PlateWellData[] = []
  for (let i = 0; i < lines.length; i++) {
    const parts = lines[i]!.split(/[,\t]/).map((s) => s.trim())
    if (i === 0 && /well/i.test(parts[0] ?? '')) continue
    const idRaw = (parts[0] ?? '').toUpperCase()
    const match = /^([A-P])(\d{1,2})$/.exec(idRaw)
    if (!match) continue
    const r = match[1]!.charCodeAt(0) - 65
    const c = parseInt(match[2]!, 10) - 1
    if (r < 0 || r >= rows || c < 0 || c >= cols) continue
    const roleRaw = (parts[1] ?? 'sample').toLowerCase()
    const role: WellRole =
      roleRaw.includes('pos')
        ? 'positive_control'
        : roleRaw.includes('neg')
          ? 'negative_control'
          : 'sample'
    const value = parseFloat(parts[2] ?? '')
    if (!Number.isFinite(value)) continue
    const cellCount = Number.isFinite(parseInt(parts[3] ?? '', 10)) ? parseInt(parts[3]!, 10) : 0
    const qcFlags: WellQcFlag[] = cellCount === 0 && value <= 0 ? ['empty'] : []
    parsed.push({
      well_id: formatWellId(r, c),
      row: r,
      col: c,
      role,
      value,
      cellCount,
      meanIntensity: value,
      focusScore: 1,
      saturatedFraction: 0,
      qcFlags,
    })
  }
  return parsed
}

export function PlateHeatmapPanel({
  v,
  onSelectWell,
}: {
  v: Session
  onSelectWell?: (wellId: string) => void
}) {
  const [format, setFormat] = useState<PlateFormat>('96')
  const [palette, setPalette] = useState<HeatmapPalette>('Viridis')
  const [importedWells, setImportedWells] = useState<PlateWellData[] | null>(null)
  const [hoveredId, setHoveredId] = useState<string | null>(null)
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [wasmReport, setWasmReport] = useState<HcsPlateReport | null>(null)

  const centroids = useMemo(
    () =>
      v.wasmSnap?.cellTable?.map((c) => ({ x: c.centroid_x_px, y: c.centroid_y_px })) ?? undefined,
    [v.wasmSnap?.cellTable],
  )

  const derivedWells = useMemo(
    () => derivePlateFromDataset(v.d, v.s.z, v.ch, format, centroids),
    [v.d, v.s.z, v.ch, format, centroids],
  )

  const baseWells = importedWells ?? derivedWells

  const pureReport = useMemo<HcsPlateReport | null>(() => {
    try {
      return computeHcsPlateQcPure(baseWells)
    } catch {
      return null
    }
  }, [baseWells])

  useEffect(() => {
    let active = true
    setWasmReport(null)
    const inputs: HcsWellInput[] = baseWells.map(({ well_id, row, col, role, value }) => ({
      well_id,
      row,
      col,
      role,
      value,
    }))
    void runHcsPlateQcWasm(inputs)
      .then((rep) => {
        if (active) setWasmReport(rep)
      })
      .catch(() => {
        if (active) setWasmReport(null)
      })
    return () => {
      active = false
    }
  }, [baseWells])

  const activeReport = wasmReport ?? pureReport
  const scoredById = useMemo(() => {
    const map = new Map<string, HcsWellScored>()
    for (const sw of activeReport?.wells ?? []) map.set(sw.well_id, sw)
    return map
  }, [activeReport])

  const wellsWithHits = useMemo(() => {
    return baseWells.map((w) => {
      const sw = scoredById.get(w.well_id)
      const isHit =
        w.role === 'sample' && sw != null && (Math.abs(sw.z_score_vs_neg) >= 3.0 || sw.pct_activity >= 70)
      const flags: WellQcFlag[] = isHit && !w.qcFlags.includes('hit') ? [...w.qcFlags, 'hit'] : w.qcFlags
      return { ...w, qcFlags: flags }
    })
  }, [baseWells, scoredById])

  const summary = useMemo<PlateQcSummary | null>(() => {
    if (!activeReport) return null
    return summarizePlateQc(wellsWithHits, activeReport, wasmReport ? 'wasm' : 'pure-ts')
  }, [wellsWithHits, activeReport, wasmReport])

  const { vMin, vMax } = useMemo(() => {
    let lo = Infinity
    let hi = -Infinity
    for (const w of wellsWithHits) {
      if (w.value < lo) lo = w.value
      if (w.value > hi) hi = w.value
    }
    return { vMin: Number.isFinite(lo) ? lo : 0, vMax: Number.isFinite(hi) ? hi : 1 }
  }, [wellsWithHits])

  const rows = format === '384' ? 16 : 8
  const cols = format === '384' ? 24 : 12
  const byPos = useMemo(() => {
    const m = new Map<string, PlateWellData>()
    for (const w of wellsWithHits) m.set(`${w.row}:${w.col}`, w)
    return m
  }, [wellsWithHits])

  const hoveredWell = useMemo(
    () => (hoveredId ? wellsWithHits.find((w) => w.well_id === hoveredId) ?? null : null),
    [wellsWithHits, hoveredId],
  )
  const selectedWell = useMemo(
    () => (selectedId ? wellsWithHits.find((w) => w.well_id === selectedId) ?? null : null),
    [wellsWithHits, selectedId],
  )

  function importPlateCsv() {
    const input = document.createElement('input')
    input.type = 'file'
    input.accept = '.csv,.tsv,.txt'
    input.onchange = () => {
      const file = input.files?.[0]
      if (!file) return
      void file.text().then((txt) => {
        const parsed = parseImportedPlateCsv(txt, format)
        if (!parsed.length) {
          v.u.notify('No valid wells parsed (expected well_id,role,value[,cell_count]).')
          return
        }
        setImportedWells(parsed)
        v.u.notify(`Imported ${parsed.length} wells from ${file.name}`)
      })
    }
    input.click()
  }

  function exportCsv() {
    const csv = buildPlateMatrixCsv(wellsWithHits, format, scoredById)
    const stem = v.d.name.replace(/\.[^.]+$/, '') || 'pixelogy'
    download(`${stem}-hcs-${format}well-matrix.csv`, csv)
    v.u.notify(`Exported ${format}-well HCS plate matrix CSV`)
  }

  const cellSize = format === '384' ? 11 : 20
  const gridW = 20 + cols * (cellSize + 1) + 4
  const gridH = 16 + rows * (cellSize + 1) + 4

  return (
    <div className="card stack" data-testid="plate-heatmap-panel" aria-label="HCS Plate Heatmap">
      <div className="row">
        <strong>
          <Grid3X3 size={13} style={{ display: 'inline', verticalAlign: '-2px', marginRight: 4 }} />
          HCS Plate Heatmap
        </strong>
        {summary && (
          <span
            className={
              'tag ' +
              (summary.report.verdict === 'excellent'
                ? 'green'
                : summary.report.verdict === 'marginal'
                  ? 'amber'
                  : 'danger')
            }
          >
            Z&apos; {summary.report.z_prime.toFixed(3)} · {summary.report.verdict}
          </span>
        )}
      </div>

      <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
        <div className="segment" role="group" aria-label="Plate format">
          {(['96', '384'] as PlateFormat[]).map((fmtOpt) => (
            <button
              key={fmtOpt}
              type="button"
              className={format === fmtOpt ? 'active' : ''}
              onClick={() => {
                setFormat(fmtOpt)
                setImportedWells(null)
                setSelectedId(null)
              }}
            >
              {fmtOpt}-Well
            </button>
          ))}
        </div>
        <select
          aria-label="Heatmap color palette"
          value={palette}
          onChange={(e) => setPalette(e.target.value as HeatmapPalette)}
        >
          {(['Viridis', 'Cividis', 'RdBu'] as HeatmapPalette[]).map((p) => (
            <option key={p}>{p}</option>
          ))}
        </select>
        <button type="button" className="secondary" onClick={importPlateCsv}>
          <Upload size={12} /> CSV
        </button>
        {importedWells && (
          <button type="button" className="secondary" onClick={() => setImportedWells(null)}>
            Reset
          </button>
        )}
      </div>

      <div style={{ position: 'relative', overflowX: 'auto' }}>
        <svg
          viewBox={`0 0 ${gridW} ${gridH}`}
          style={{
            width: '100%',
            height: 'auto',
            background: 'var(--well)',
            border: '1px solid var(--line)',
            borderRadius: 5,
          }}
          aria-label={`${format}-well HCS heatmap grid`}
        >
          {/* Column headers */}
          {Array.from({ length: cols }, (_, c) => (
            <text
              key={c}
              x={20 + c * (cellSize + 1) + cellSize / 2}
              y={11}
              textAnchor="middle"
              fontSize={format === '384' ? '5.5' : '7.5'}
              fill="var(--muted)"
            >
              {String(c + 1).padStart(2, '0')}
            </text>
          ))}
          {/* Row headers + wells */}
          {Array.from({ length: rows }, (_, r) => (
            <g key={r}>
              <text
                x={14}
                y={16 + r * (cellSize + 1) + cellSize * 0.72}
                textAnchor="end"
                fontSize={format === '384' ? '6' : '8'}
                fill="var(--muted)"
              >
                {String.fromCharCode(65 + r)}
              </text>
              {Array.from({ length: cols }, (_, c) => {
                const well = byPos.get(`${r}:${c}`)
                const x = 20 + c * (cellSize + 1)
                const y = 16 + r * (cellSize + 1)
                const norm = well ? (well.value - vMin) / Math.max(1e-9, vMax - vMin) : 0
                const fill = well ? samplePaletteColor(norm, palette) : 'transparent'
                const isSel = well?.well_id === selectedId
                const isHit = well?.qcFlags.includes('hit')
                const isEmpty = well?.qcFlags.includes('empty')
                const hasWarn = well?.qcFlags.some((f) => f === 'saturated' || f === 'low-focus')
                return (
                  <g
                    key={c}
                    style={{ cursor: well ? 'pointer' : 'default' }}
                    onMouseEnter={() => well && setHoveredId(well.well_id)}
                    onMouseLeave={() => setHoveredId((cur) => (cur === well?.well_id ? null : cur))}
                    onClick={() => {
                      if (!well) return
                      setSelectedId(well.well_id)
                      onSelectWell?.(well.well_id)
                    }}
                  >
                    <rect
                      x={x}
                      y={y}
                      width={cellSize}
                      height={cellSize}
                      rx={format === '384' ? 1.5 : 3}
                      fill={fill}
                      stroke={isSel ? '#0057E7' : isHit ? '#E69F00' : 'var(--line)'}
                      strokeWidth={isSel ? 1.8 : isHit ? 1.2 : 0.5}
                      strokeDasharray={isEmpty ? '2 1.5' : undefined}
                      data-well-id={well?.well_id}
                    />
                    {hasWarn && (
                      <circle
                        cx={x + cellSize - 2.5}
                        cy={y + 2.5}
                        r={format === '384' ? 1.4 : 2.1}
                        fill="#D55E00"
                        stroke="#ffffff"
                        strokeWidth="0.4"
                      />
                    )}
                  </g>
                )
              })}
            </g>
          ))}
        </svg>

        {/* Continuous color legend bar */}
        <div className="row" style={{ marginTop: 4, gap: 6 }}>
          <small className="mono">{vMin.toFixed(1)}</small>
          <div
            className="grow"
            style={{
              height: 6,
              borderRadius: 3,
              background: `linear-gradient(90deg, ${[0, 0.25, 0.5, 0.75, 1]
                .map((t) => samplePaletteColor(t, palette))
                .join(', ')})`,
            }}
          />
          <small className="mono">{vMax.toFixed(1)}</small>
        </div>
      </div>

      {/* Hover Tooltip Banner */}
      {hoveredWell && (
        <div
          className="card"
          data-testid="plate-hover-tooltip"
          style={{ padding: '6px 8px', fontSize: 11 }}
        >
          <strong>{hoveredWell.well_id}</strong> · {hoveredWell.role.replace('_', ' ')} ·{' '}
          {hoveredWell.cellCount} cells · mean {hoveredWell.meanIntensity.toFixed(2)}
          {scoredById.get(hoveredWell.well_id)
            ? ` · ${scoredById.get(hoveredWell.well_id)!.pct_activity.toFixed(1)}% act`
            : ''}
          {hoveredWell.qcFlags.length > 0 && (
            <span style={{ color: '#D55E00', marginLeft: 6 }}>
              [{hoveredWell.qcFlags.join(', ')}]
            </span>
          )}
        </div>
      )}

      {/* Plate QC Metrics */}
      {summary ? (
        <div className="metrics" data-testid="plate-qc-metrics">
          <div>
            <small>Z&apos;-Factor</small>
            <strong>{summary.report.z_prime.toFixed(3)}</strong>
          </div>
          <div>
            <small>SSMD</small>
            <strong>{summary.report.ssmd.toFixed(2)}</strong>
          </div>
          <div>
            <small>Pos / Neg CV%</small>
            <strong>
              {summary.posCvPct.toFixed(1)}% / {summary.negCvPct.toFixed(1)}%
            </strong>
          </div>
          <div>
            <small>Hits (|Z|≥3)</small>
            <strong>{summary.hitCount}</strong>
          </div>
        </div>
      ) : (
        <small className="amber">
          Need ≥2 distinct positive and negative control wells to compute Z&apos;-factor and SSMD.
        </small>
      )}

      {/* Clicked Well Detail Card */}
      {selectedWell && (
        <div className="card stack" data-testid="plate-well-detail" style={{ gap: 4 }}>
          <div className="row">
            <strong>Well {selectedWell.well_id}</strong>
            <span className="tag">{selectedWell.role.replace('_', ' ')}</span>
            {selectedWell.qcFlags.map((flag) => (
              <span key={flag} className={'tag ' + (flag === 'hit' ? 'green' : 'amber')}>
                {flag}
              </span>
            ))}
          </div>
          <small className="mono">
            Cells: {selectedWell.cellCount} · Mean: {selectedWell.meanIntensity.toFixed(2)} · S/B:{' '}
            {summary ? summary.report.signal_to_background.toFixed(2) : 'N/A'} · Z-score:{' '}
            {scoredById.get(selectedWell.well_id)?.z_score_vs_neg.toFixed(2) ?? 'N/A'}
          </small>
        </div>
      )}

      <div className="row">
        <small className="mono grow">
          Engine: {summary?.source === 'wasm' ? 'Rust WASM' : 'Pure-TS Parity'} · Col 01 Neg / Col{' '}
          {String(cols).padStart(2, '0')} Pos
        </small>
        <button type="button" className="secondary" onClick={exportCsv}>
          <Download size={12} /> Export Matrix CSV
        </button>
      </div>
    </div>
  )
}
