import { useMemo, useState } from 'react'
import {
  AlertTriangle,
  ChevronRight,
  Eye,
  FlaskConical,
  Grid3X3,
  Microscope,
  TrendingUp,
} from 'lucide-react'
import type { HcsWellInput, WellRole } from '@pixelogy/data'
import { clamp } from '../../lib/model'
import { computeHcsPlateQcPure, samplePaletteColor, type HeatmapPalette } from '../PlateHeatmapPanel'

export type ExtendedPlateFormat = '96' | '384' | '1536'
export type DrilldownLevel = 'plate' | 'well' | 'fov' | 'cell'
export type FovQcStatus = 'pass' | 'out-of-focus' | 'debris' | 'saturated'
export type MapHitTier = 'control' | 'strong-hit' | 'hit' | 'inactive'

export interface DrilldownCellRecord {
  cellId: number
  areaPx: number
  dnaIntensity: number
  erIntensity: number
  mitoIntensity: number
  morphDistance: number
}

export interface WellFovRecord {
  fovId: string
  siteIndex: number
  focusScore: number
  debrisFraction: number
  saturatedFraction: number
  cellCount: number
  qcStatus: FovQcStatus
  cells: DrilldownCellRecord[]
}

export interface DrilldownWellRecord extends HcsWellInput {
  compound: string
  concentrationUm: number | null
  cellPaintingMap: number
  morphDistance: number
  fovs: WellFovRecord[]
}

export interface PlateDrilldownState {
  format: ExtendedPlateFormat
  level: DrilldownLevel
  selectedWellId: string | null
  selectedFovId: string | null
  selectedCellId: number | null
}

export type PlateDrilldownAction =
  | { type: 'set_format'; format: ExtendedPlateFormat }
  | { type: 'select_well'; wellId: string }
  | { type: 'select_fov'; fovId: string }
  | { type: 'select_cell'; cellId: number }
  | { type: 'jump_level'; level: DrilldownLevel }

export interface SigCurveMorphologyPayload {
  protocol: 'osi-handoff-v2'
  targetApp: 'SigCurve'
  assayType: 'cell_painting_morphological_ec50'
  compound: string
  estimatedEc50Um: number | null
  points: Array<{
    wellId: string
    concentrationUm: number
    morphDistance: number
    cellPaintingMap: number
  }>
}

export interface PlateDrilldownPanelProps {
  initialFormat?: ExtendedPlateFormat
  wellsByFormat?: Partial<Record<ExtendedPlateFormat, readonly DrilldownWellRecord[]>>
  palette?: HeatmapPalette
  onSelectCell?: (wellId: string, fovId: string, cell: DrilldownCellRecord) => void
  onHandoffSigCurve?: (payload: SigCurveMorphologyPayload) => void
}

export function getPlateDimensions(format: ExtendedPlateFormat): {
  rows: number
  cols: number
  totalWells: number
} {
  if (format === '1536') return { rows: 32, cols: 48, totalWells: 1536 }
  if (format === '384') return { rows: 16, cols: 24, totalWells: 384 }
  return { rows: 8, cols: 12, totalWells: 96 }
}

/** Supports 96 (A01-H12), 384 (A01-P24), and 1536 (A01-AF48) well labeling. */
export function formatExtendedWellId(row: number, col: number): string {
  const safeRow = Math.max(0, Math.floor(row))
  const rowLabel =
    safeRow < 26
      ? String.fromCharCode(65 + safeRow)
      : `A${String.fromCharCode(65 + (safeRow - 26))}`
  const colStr = String(Math.max(0, Math.floor(col)) + 1).padStart(2, '0')
  return `${rowLabel}${colStr}`
}

export function classifyFovQc(input: {
  focusScore: number
  debrisFraction: number
  saturatedFraction: number
}): FovQcStatus {
  if (input.saturatedFraction >= 0.03) return 'saturated'
  if (input.focusScore < 0.45) return 'out-of-focus'
  if (input.debrisFraction >= 0.15) return 'debris'
  return 'pass'
}

export function classifyMapHit(cellPaintingMap: number, role: WellRole): MapHitTier {
  if (role !== 'sample') return 'control'
  if (cellPaintingMap >= 0.75) return 'strong-hit'
  if (cellPaintingMap >= 0.5) return 'hit'
  return 'inactive'
}

export function drilldownReducer(
  state: PlateDrilldownState,
  action: PlateDrilldownAction,
): PlateDrilldownState {
  switch (action.type) {
    case 'set_format':
      return {
        format: action.format,
        level: 'plate',
        selectedWellId: null,
        selectedFovId: null,
        selectedCellId: null,
      }
    case 'select_well':
      return {
        ...state,
        level: 'well',
        selectedWellId: action.wellId,
        selectedFovId: null,
        selectedCellId: null,
      }
    case 'select_fov':
      return {
        ...state,
        level: 'fov',
        selectedFovId: action.fovId,
        selectedCellId: null,
      }
    case 'select_cell':
      return {
        ...state,
        level: 'cell',
        selectedCellId: action.cellId,
      }
    case 'jump_level':
      if (action.level === 'plate') {
        return { ...state, level: 'plate', selectedWellId: null, selectedFovId: null, selectedCellId: null }
      }
      if (action.level === 'well') {
        return { ...state, level: state.selectedWellId ? 'well' : 'plate', selectedFovId: null, selectedCellId: null }
      }
      if (action.level === 'fov') {
        return { ...state, level: state.selectedFovId ? 'fov' : state.selectedWellId ? 'well' : 'plate', selectedCellId: null }
      }
      return state
  }
}

export function buildSigCurveMorphologyPayload(
  wells: readonly DrilldownWellRecord[],
  compound: string,
): SigCurveMorphologyPayload {
  const points = wells
    .filter((w) => w.compound === compound && w.concentrationUm != null && w.concentrationUm > 0)
    .map((w) => ({
      wellId: w.well_id,
      concentrationUm: w.concentrationUm!,
      morphDistance: Number(w.morphDistance.toFixed(4)),
      cellPaintingMap: Number(w.cellPaintingMap.toFixed(4)),
    }))
    .sort((a, b) => a.concentrationUm - b.concentrationUm)

  let estimatedEc50Um: number | null = null
  if (points.length >= 2) {
    const minD = Math.min(...points.map((p) => p.morphDistance))
    const maxD = Math.max(...points.map((p) => p.morphDistance))
    const half = minD + (maxD - minD) * 0.5
    for (let i = 0; i < points.length - 1; i++) {
      const a = points[i]!
      const b = points[i + 1]!
      if ((a.morphDistance <= half && b.morphDistance >= half) || (a.morphDistance >= half && b.morphDistance <= half)) {
        const denom = b.morphDistance - a.morphDistance
        const frac = Math.abs(denom) > 1e-9 ? (half - a.morphDistance) / denom : 0.5
        const logA = Math.log10(a.concentrationUm)
        const logB = Math.log10(b.concentrationUm)
        estimatedEc50Um = Number(Math.pow(10, logA + frac * (logB - logA)).toFixed(4))
        break
      }
    }
  }

  return {
    protocol: 'osi-handoff-v2',
    targetApp: 'SigCurve',
    assayType: 'cell_painting_morphological_ec50',
    compound,
    estimatedEc50Um,
    points,
  }
}

export function generateDemoPlateWells(format: ExtendedPlateFormat): DrilldownWellRecord[] {
  const { rows, cols } = getPlateDimensions(format)
  const doseSeries = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
  const wells: DrilldownWellRecord[] = []

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const wellId = formatExtendedWellId(r, c)
      const role: WellRole =
        c === 0 ? 'negative_control' : c === cols - 1 ? 'positive_control' : 'sample'
      const seed = (r * 37 + c * 17) % 100
      let value = 18 + (seed % 9) * 0.6
      let mapScore = 0.14 + (seed % 20) * 0.01
      let compound = role === 'negative_control' ? 'DMSO' : role === 'positive_control' ? 'Staurosporine' : `CMPD-${String((r % 8) + 1).padStart(2, '0')}`
      let concentrationUm: number | null = null

      if (role === 'positive_control') {
        value = 96 + (seed % 7) * 0.5
        mapScore = 0.94
        concentrationUm = 10
      } else if (role === 'sample') {
        const doseIdx = (c - 1) % doseSeries.length
        concentrationUm = doseSeries[doseIdx]!
        const hill = Math.pow(concentrationUm, 1.3) / (Math.pow(concentrationUm, 1.3) + Math.pow(0.45, 1.3))
        const isActiveRow = r % 3 === 1
        value = isActiveRow ? 20 + 72 * hill + (seed % 5) * 0.4 : 20 + 14 * hill + (seed % 6) * 0.5
        mapScore = clamp(isActiveRow ? 0.25 + 0.68 * hill : 0.15 + 0.22 * hill, 0, 0.99)
      }

      const morphDistance = Number(((value - 18) / 14).toFixed(3))
      // Lazily compact FOVs (4 FOVs per well; only populate cells lightly for fast 1536 render)
      const fovs: WellFovRecord[] = [0, 1, 2, 3].map((siteIdx) => {
        const focusScore = siteIdx === 2 && (r + c) % 11 === 0 ? 0.31 : Number((0.78 + ((seed + siteIdx * 7) % 20) * 0.01).toFixed(2))
        const debrisFraction = siteIdx === 3 && (r * 3 + c) % 13 === 0 ? 0.22 : Number((((seed + siteIdx) % 8) * 0.01).toFixed(2))
        const saturatedFraction = 0.005
        const qcStatus = classifyFovQc({ focusScore, debrisFraction, saturatedFraction })
        const cells: DrilldownCellRecord[] = [0, 1, 2, 3, 4].map((ci) => ({
          cellId: r * 10000 + c * 100 + siteIdx * 10 + ci + 1,
          areaPx: 310 + ((seed + ci * 29) % 180),
          dnaIntensity: Number((145 + ((seed + ci * 13) % 60)).toFixed(1)),
          erIntensity: Number((88 + morphDistance * 18 + ci * 4).toFixed(1)),
          mitoIntensity: Number((102 + morphDistance * 14 - ci * 3).toFixed(1)),
          morphDistance: Number((morphDistance + (ci - 2) * 0.12).toFixed(3)),
        }))
        return {
          fovId: `${wellId}_FOV${siteIdx + 1}`,
          siteIndex: siteIdx + 1,
          focusScore,
          debrisFraction,
          saturatedFraction,
          cellCount: 45 + ((seed + siteIdx * 11) % 35),
          qcStatus,
          cells,
        }
      })

      wells.push({
        well_id: wellId,
        row: r,
        col: c,
        role,
        value: Number(value.toFixed(3)),
        compound,
        concentrationUm,
        cellPaintingMap: Number(mapScore.toFixed(3)),
        morphDistance,
        fovs,
      })
    }
  }
  return wells
}

export function PlateDrilldownPanel({
  initialFormat = '96',
  wellsByFormat,
  palette = 'Viridis',
  onSelectCell,
  onHandoffSigCurve,
}: PlateDrilldownPanelProps) {
  const [state, setState] = useState<PlateDrilldownState>({
    format: initialFormat,
    level: 'plate',
    selectedWellId: null,
    selectedFovId: null,
    selectedCellId: null,
  })
  const [lastHandoff, setLastHandoff] = useState<SigCurveMorphologyPayload | null>(null)

  const wells = useMemo(
    () => wellsByFormat?.[state.format] ?? generateDemoPlateWells(state.format),
    [wellsByFormat, state.format],
  )
  const dims = useMemo(() => getPlateDimensions(state.format), [state.format])

  const qcReport = useMemo(() => {
    try {
      return computeHcsPlateQcPure(wells)
    } catch {
      return null
    }
  }, [wells])

  const { vMin, vMax } = useMemo(() => {
    let lo = Infinity
    let hi = -Infinity
    for (const w of wells) {
      if (w.value < lo) lo = w.value
      if (w.value > hi) hi = w.value
    }
    return { vMin: Number.isFinite(lo) ? lo : 0, vMax: Number.isFinite(hi) ? hi : 1 }
  }, [wells])

  const mapHitCount = useMemo(
    () => wells.filter((w) => classifyMapHit(w.cellPaintingMap, w.role) === 'strong-hit' || classifyMapHit(w.cellPaintingMap, w.role) === 'hit').length,
    [wells],
  )
  const flaggedFovCount = useMemo(
    () => wells.reduce((acc, w) => acc + w.fovs.filter((f) => f.qcStatus !== 'pass').length, 0),
    [wells],
  )

  const selectedWell = useMemo(
    () => (state.selectedWellId ? wells.find((w) => w.well_id === state.selectedWellId) ?? null : null),
    [wells, state.selectedWellId],
  )
  const selectedFov = useMemo(
    () => (selectedWell && state.selectedFovId ? selectedWell.fovs.find((f) => f.fovId === state.selectedFovId) ?? null : null),
    [selectedWell, state.selectedFovId],
  )
  const selectedCell = useMemo(
    () => (selectedFov && state.selectedCellId != null ? selectedFov.cells.find((c) => c.cellId === state.selectedCellId) ?? null : null),
    [selectedFov, state.selectedCellId],
  )

  const activeCompound = selectedWell?.role === 'sample' ? selectedWell.compound : 'CMPD-02'

  function handleSigCurveHandoff() {
    const payload = buildSigCurveMorphologyPayload(wells, activeCompound)
    setLastHandoff(payload)
    onHandoffSigCurve?.(payload)
  }

  const cellPx = state.format === '1536' ? 6 : state.format === '384' ? 11 : 20
  const gapPx = state.format === '1536' ? 0.6 : 1
  const svgW = 18 + dims.cols * (cellPx + gapPx) + 4
  const svgH = 14 + dims.rows * (cellPx + gapPx) + 4

  return (
    <section
      className="card stack"
      data-testid="grandplan-plate-drilldown"
      aria-label="HCS Plate to Single-Cell Drill-Down Viewer"
      style={{ gap: 10 }}
    >
      {/* Header with Z'-factor / SSMD */}
      <div className="row" style={{ flexWrap: 'wrap', gap: 6 }}>
        <div className="row" style={{ gap: 6 }}>
          <Grid3X3 size={14} />
          <strong style={{ fontSize: 13 }}>Plate → Well → FOV → Cell Drill-Down</strong>
        </div>
        {qcReport && (
          <div className="row" style={{ gap: 5 }}>
            <span
              className={
                'tag ' +
                (qcReport.verdict === 'excellent'
                  ? 'green'
                  : qcReport.verdict === 'marginal'
                    ? 'amber'
                    : 'danger')
              }
              data-testid="drilldown-zprime-badge"
            >
              Z&apos; {qcReport.z_prime.toFixed(3)} · SSMD {qcReport.ssmd.toFixed(1)}
            </span>
            <span className="tag green">{mapHitCount} mAP hits</span>
            {flaggedFovCount > 0 && <span className="tag amber">{flaggedFovCount} FOV QC flags</span>}
          </div>
        )}
      </div>

      {/* Format Switcher + Breadcrumb Trail */}
      <div className="row" style={{ flexWrap: 'wrap', gap: 8 }}>
        <div className="segment" role="group" aria-label="Plate density format">
          {(['96', '384', '1536'] as const).map((fmt) => (
            <button
              key={fmt}
              type="button"
              data-testid={`plate-format-${fmt}`}
              className={state.format === fmt ? 'active' : ''}
              onClick={() => setState((prev) => drilldownReducer(prev, { type: 'set_format', format: fmt }))}
            >
              {fmt}-Well
            </button>
          ))}
        </div>

        <nav
          aria-label="Drill-down breadcrumb"
          data-testid="drilldown-breadcrumb"
          style={{
            display: 'flex',
            flexDirection: 'row',
            alignItems: 'center',
            gap: 4,
            padding: 0,
            background: 'transparent',
            border: 0,
            fontSize: 11.5,
          }}
        >
          <button
            type="button"
            className={state.level === 'plate' ? 'active' : ''}
            style={{ minHeight: 24, padding: '2px 6px', fontSize: 11 }}
            onClick={() => setState((prev) => drilldownReducer(prev, { type: 'jump_level', level: 'plate' }))}
          >
            Plate ({state.format})
          </button>
          {state.selectedWellId && (
            <>
              <ChevronRight size={11} />
              <button
                type="button"
                className={state.level === 'well' ? 'active' : ''}
                style={{ minHeight: 24, padding: '2px 6px', fontSize: 11 }}
                onClick={() => setState((prev) => drilldownReducer(prev, { type: 'jump_level', level: 'well' }))}
              >
                Well {state.selectedWellId}
              </button>
            </>
          )}
          {state.selectedFovId && (
            <>
              <ChevronRight size={11} />
              <button
                type="button"
                className={state.level === 'fov' ? 'active' : ''}
                style={{ minHeight: 24, padding: '2px 6px', fontSize: 11 }}
                onClick={() => setState((prev) => drilldownReducer(prev, { type: 'jump_level', level: 'fov' }))}
              >
                FOV #{selectedFov?.siteIndex}
              </button>
            </>
          )}
          {state.selectedCellId != null && (
            <>
              <ChevronRight size={11} />
              <span className="tag green" style={{ fontSize: 10.5 }}>
                Cell #{state.selectedCellId}
              </span>
            </>
          )}
        </nav>
      </div>

      {/* Level 1: Interactive Plate Map */}
      <div style={{ overflowX: 'auto' }}>
        <svg
          viewBox={`0 0 ${svgW} ${svgH}`}
          data-testid="drilldown-plate-svg"
          aria-label={`${state.format}-well interactive plate map`}
          style={{
            width: '100%',
            height: 'auto',
            maxHeight: 220,
            background: 'var(--well)',
            border: '1px solid var(--line)',
            borderRadius: 5,
          }}
        >
          {wells.map((w) => {
            const x = 18 + w.col * (cellPx + gapPx)
            const y = 14 + w.row * (cellPx + gapPx)
            const norm = (w.value - vMin) / Math.max(1e-9, vMax - vMin)
            const fill = samplePaletteColor(norm, palette)
            const isSel = w.well_id === state.selectedWellId
            const tier = classifyMapHit(w.cellPaintingMap, w.role)
            const hasFovWarn = w.fovs.some((f) => f.qcStatus !== 'pass')
            return (
              <g
                key={w.well_id}
                style={{ cursor: 'pointer' }}
                onClick={() =>
                  setState((prev) => drilldownReducer(prev, { type: 'select_well', wellId: w.well_id }))
                }
              >
                <rect
                  x={x}
                  y={y}
                  width={cellPx}
                  height={cellPx}
                  rx={state.format === '1536' ? 0.6 : state.format === '384' ? 1.5 : 3}
                  fill={fill}
                  stroke={isSel ? '#38bdf8' : tier === 'strong-hit' ? '#E69F00' : 'var(--line)'}
                  strokeWidth={isSel ? 1.8 : tier === 'strong-hit' ? 1.0 : 0.35}
                />
                {hasFovWarn && state.format !== '1536' && (
                  <circle
                    cx={x + cellPx - 2}
                    cy={y + 2}
                    r={state.format === '384' ? 1.3 : 2}
                    fill="#D55E00"
                  />
                )}
              </g>
            )
          })}
        </svg>
      </div>

      {/* Level 2: Well -> FOV Inspector */}
      {selectedWell && (
        <div
          className="card stack"
          data-testid="drilldown-well-card"
          style={{ gap: 8, padding: 10, background: 'var(--panel)' }}
        >
          <div className="row" style={{ flexWrap: 'wrap', gap: 5 }}>
            <strong>
              <FlaskConical size={12} style={{ display: 'inline', verticalAlign: '-2px', marginRight: 4 }} />
              Well {selectedWell.well_id} · {selectedWell.compound}
              {selectedWell.concentrationUm != null ? ` (${selectedWell.concentrationUm} µM)` : ''}
            </strong>
            <div className="row" style={{ gap: 5 }}>
              {(() => {
                const tier = classifyMapHit(selectedWell.cellPaintingMap, selectedWell.role)
                return (
                  <span
                    className={
                      'tag ' + (tier === 'strong-hit' ? 'green' : tier === 'hit' ? 'amber' : '')
                    }
                    data-testid="well-map-badge"
                  >
                    mAP {selectedWell.cellPaintingMap.toFixed(2)} · {tier}
                  </span>
                )
              })()}
              <span className="mono" style={{ fontSize: 11, color: 'var(--sub)' }}>
                Morph d={selectedWell.morphDistance.toFixed(2)}
              </span>
            </div>
          </div>

          <div
            role="list"
            aria-label="Well fields of view"
            style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(115px, 1fr))', gap: 6 }}
          >
            {selectedWell.fovs.map((fov) => {
              const active = fov.fovId === state.selectedFovId
              const qcColor =
                fov.qcStatus === 'pass' ? 'green' : fov.qcStatus === 'debris' ? 'amber' : 'danger'
              return (
                <button
                  key={fov.fovId}
                  type="button"
                  role="listitem"
                  data-testid={`fov-card-${fov.fovId}`}
                  className={active ? 'active' : 'secondary'}
                  onClick={() =>
                    setState((prev) => drilldownReducer(prev, { type: 'select_fov', fovId: fov.fovId }))
                  }
                  style={{
                    flexDirection: 'column',
                    alignItems: 'flex-start',
                    gap: 3,
                    padding: '6px 8px',
                    borderColor: active ? 'var(--focus)' : 'var(--line)',
                  }}
                >
                  <div className="row" style={{ width: '100%' }}>
                    <strong style={{ fontSize: 11 }}>FOV #{fov.siteIndex}</strong>
                    <span className={'tag ' + qcColor} style={{ fontSize: 9.5 }}>
                      {fov.qcStatus}
                    </span>
                  </div>
                  <small className="mono" style={{ fontSize: 10, color: 'var(--muted)' }}>
                    {fov.cellCount} cells · focus {fov.focusScore.toFixed(2)}
                  </small>
                  {fov.qcStatus !== 'pass' && (
                    <small className="amber" style={{ fontSize: 9.5 }}>
                      <AlertTriangle size={9} style={{ display: 'inline', marginRight: 2 }} />
                      debris {(fov.debrisFraction * 100).toFixed(0)}%
                    </small>
                  )}
                </button>
              )
            })}
          </div>
        </div>
      )}

      {/* Level 3 & 4: FOV -> Single-Cell Table */}
      {selectedFov && selectedWell && (
        <div
          className="card stack"
          data-testid="drilldown-fov-cells"
          style={{ gap: 6, padding: 10, background: 'var(--well)' }}
        >
          <div className="row">
            <strong style={{ fontSize: 12 }}>
              <Microscope size={12} style={{ display: 'inline', verticalAlign: '-2px', marginRight: 5 }} />
              {selectedFov.fovId} Single-Cell Features
            </strong>
            <span className="mono" style={{ fontSize: 10.5, color: 'var(--muted)' }}>
              Click row to inspect cell
            </span>
          </div>
          <div style={{ overflowX: 'auto' }}>
            <table>
              <thead>
                <tr>
                  <th>Cell ID</th>
                  <th>Area (px²)</th>
                  <th>DNA</th>
                  <th>ER</th>
                  <th>Mito</th>
                  <th>Morph d</th>
                </tr>
              </thead>
              <tbody>
                {selectedFov.cells.map((cell) => {
                  const isSel = cell.cellId === state.selectedCellId
                  return (
                    <tr
                      key={cell.cellId}
                      data-testid={`cell-row-${cell.cellId}`}
                      style={{ background: isSel ? 'var(--selected)' : undefined }}
                      onClick={() => {
                        setState((prev) =>
                          drilldownReducer(prev, { type: 'select_cell', cellId: cell.cellId }),
                        )
                        onSelectCell?.(selectedWell.well_id, selectedFov.fovId, cell)
                      }}
                    >
                      <td className="mono">#{cell.cellId}</td>
                      <td>{cell.areaPx}</td>
                      <td>{cell.dnaIntensity}</td>
                      <td>{cell.erIntensity}</td>
                      <td>{cell.mitoIntensity}</td>
                      <td className="mono">{cell.morphDistance.toFixed(2)}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
          {selectedCell && (
            <div className="row" data-testid="drilldown-cell-detail" style={{ fontSize: 11 }}>
              <Eye size={12} />
              <span className="mono">
                Focused Cell #{selectedCell.cellId} · Area {selectedCell.areaPx} px² · Morph distance{' '}
                {selectedCell.morphDistance.toFixed(3)}
              </span>
            </div>
          )}
        </div>
      )}

      {/* SigCurve Morphological EC50 Handoff */}
      <div className="row" style={{ flexWrap: 'wrap', gap: 6 }}>
        <small className="mono grow" style={{ color: 'var(--muted)' }}>
          {lastHandoff
            ? `Sent ${lastHandoff.compound} (${lastHandoff.points.length} pts${
                lastHandoff.estimatedEc50Um != null ? `, est. EC50 ${lastHandoff.estimatedEc50Um} µM` : ''
              }) → SigCurve`
            : `Morphological dose-response ready for ${activeCompound}`}
        </small>
        <button
          type="button"
          className="primary"
          data-testid="sigcurve-ec50-handoff-btn"
          onClick={handleSigCurveHandoff}
        >
          <TrendingUp size={12} /> SigCurve Morphological EC50
        </button>
      </div>
    </section>
  )
}
