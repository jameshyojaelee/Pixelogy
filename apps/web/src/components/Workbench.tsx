import { Range, Slider } from './Range'
import {
  ColonyControls,
  FluorescenceControls,
  HistologyControls,
  interpretation,
  LaneControls,
  SpatialControls,
} from './AnalysisControls'
import { contrastWindow } from '../lib/scientific'
import { automaticColony, mergedMeasures, pairLabel } from '../lib/results'
import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type PointerEvent as ReactPointer,
  type ReactNode,
} from 'react'
import { motion } from 'framer-motion'
import {
  Activity,
  ChartNoAxesCombined,
  ChevronDown,
  Circle,
  CodeXml,
  Cpu,
  Crosshair,
  Download,
  Eye,
  EyeOff,
  Film,
  FolderOpen,
  GitBranch,
  Grid3X3,
  Hand,
  Image as ImageIcon,
  Layers3,
  ListChecks,
  Minus,
  MousePointer2,
  PanelRight,
  Pencil,
  Pentagon,
  Redo2,
  Save,
  ScanLine,
  ShieldCheck,
  Sparkles,
  MessageSquare,
  Square,
  Table,
  Trash2,
  Undo2,
  Upload,
  Wand2,
  Workflow,
  X,
} from 'lucide-react'
import { PIXELOGY_VERSION } from '@pixelogy/core'
import {
  invokeOpenPixelogyStudy,
  invokeSavePixelogyStudy,
  isOsiMobileHost,
  isTauriDesktop,
} from '../lib/desktop-bridge'
import {
  buildQuantificationCsv,
  handoffCalibratedImageToFigSmith,
  handoffCsvToSigCurve,
} from '../lib/osi-handoff'
import { LinkedPlotPanel } from './LinkedPlotPanel'
import { PlateHeatmapPanel } from './PlateHeatmapPanel'
import { FigureStripComposer } from './FigureStripComposer'
import { ModelZooModal } from './ModelZooModal'
import {
  buildTriageCellsFromMask,
  MaskProofreadToolbar,
  runLocalFewShotAdaptation,
  type ProofreadTool,
} from './MaskProofreadToolbar'
import { SpatialOmicsPanel } from './SpatialOmicsPanel'
import {
  CalibrationAndRigorPanel,
  LineageWorkbench,
  MovieComposer,
  PipelineBuilder,
  PlateDrilldownPanel,
  ProofreadTriageQueue,
  TaskLauncher,
  type GrandPlanTaskCard,
} from './grandplan'
import { LUT_NAMES as LUT_PRESETS } from '@pixelogy/gpu'
import {
  runEstimateStainVectorsWasm,
  type Cytofluorogram2D,
  type ScratchWoundSeriesReport,
  type SpatialRipleyResult,
} from '@pixelogy/data'
import {
  effectivePixelSize,
  extraModes,
  modes,
  stats,
  visibleSamples,
  clamp,
  download,
  lightBackground,
  pct,
  type Mode,
  type Settings,
  type Projection,
  type Stage,
} from '../lib/model'
import {
  closure,
  combineRoisBoolean,
  fluorescenceBackground,
  laneSelection,
  measure,
  profile,
  quantify,
} from '../lib/measure'
import type { Session, Tool } from '../studio'
import { extraIcons, IconButton, icons, spring, Toggle } from './Shell'
import { Viewport } from './Viewport'
import { AdvancedModes } from './AdvancedModes'
import {
  assaysForMode,
  defaultAssayForMode,
  resolveAssayForMode,
} from '../lib/v2-assays'
import { AssaySubPicker, RuoBanner } from './V2AssayChrome'
import { LocalOnnxModelsPanel, PixelClassifierPanel } from './PixelClassifierPanel'
import {
  CellPhenotyperPanel,
  SerialAlignmentPanel,
  SimilarTissuePanel,
  TumorMarginBandsPanel,
} from './PathologyAiSuite'
import {
  CytokineArrayPanel,
  DeconvPanel,
  DigePanel,
  EmsaPanel,
  FishPanel,
  FlimPanel,
  FrapPanel,
  Objects3dPanel,
  SmlmPanel,
  TlcPanel,
} from './V2MolbioFluoroPanels'
import {
  BlueWhiteGfpPanel,
  BrightfieldStainsPanel,
  EliSpotPanel,
  HemocytometerPanel,
  IhcScoringPanel,
  KirbyBauerPanel,
  OrganoidPanel,
  StereologyPanel,
  TranswellPanel,
  ViralPlaquePanel,
} from './V2PathoMicroPanels'

const ROI_SWATCHES = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#56B4E9', '#D55E00']

export function Spark({ values, fill = false }: { values: number[]; fill?: boolean }) {
  const finite = values.filter(Number.isFinite)
  const low = finite.reduce((v, n) => Math.min(v, n), Infinity),
    high = finite.reduce((v, n) => Math.max(v, n), -Infinity)
  const line = values
    .map((y, i) =>
      !Number.isFinite(y)
        ? ''
        : [(i * 300) / Math.max(1, values.length - 1), 59 - (56 * (y - low)) / (high - low || 1)].join(','),
    )
    .join(' ')
  return (
    <svg className="spark" viewBox="0 0 300 62" preserveAspectRatio="none">
      <path d="M0 15H300M0 31H300M0 46H300" stroke="currentColor" opacity=".11" strokeDasharray="2 3" />
      <polygon points={'0,62 ' + line + ' 300,62'} fill="currentColor" opacity={fill ? 0.37 : 0.09} />
      <polyline
        points={line}
        stroke="currentColor"
        strokeWidth="1.25"
        vectorEffect="non-scaling-stroke"
        fill="none"
      />
    </svg>
  )
}

function InteractiveHistogram({
  bins,
  min,
  max,
  step,
  valueMin,
  valueMax,
  onAdjust,
}: {
  bins: number[]
  min: number
  max: number
  step: number
  valueMin: number
  valueMax: number
  onAdjust: (patch: Partial<Settings>, gesture?: symbol) => void
}) {
  const dragRef = useRef<{
    kind: 'min' | 'max' | 'window'
    gesture: symbol
    startVal: number
    origMin: number
    origMax: number
  } | null>(null)
  const span = Math.max(max - min, 1e-6)
  const xMin = clamp(((valueMin - min) / span) * 300, 0, 300)
  const xMax = clamp(((valueMax - min) / span) * 300, 0, 300)
  const high = bins.reduce((m, n) => (Number.isFinite(n) ? Math.max(m, n) : m), 1)
  const line = bins
    .map((y, i) =>
      [(i * 300) / Math.max(1, bins.length - 1), 60 - (56 * (Number.isFinite(y) ? y : 0)) / (high || 1)].join(
        ',',
      ),
    )
    .join(' ')

  function toDomain(e: ReactPointer<SVGSVGElement>) {
    const b = e.currentTarget.getBoundingClientRect()
    const frac = clamp((e.clientX - b.left) / Math.max(1, b.width), 0, 1)
    const raw = min + frac * span
    return step >= 1 ? Math.round(raw) : Number(raw.toPrecision(5))
  }

  function onPointerDown(e: ReactPointer<SVGSVGElement>) {
    const kind = ((e.target as Element).getAttribute('data-bc') as 'min' | 'max' | 'window' | null) ?? null
    const val = toDomain(e)
    const picked: 'min' | 'max' | 'window' =
      kind ?? (Math.abs(val - valueMin) <= Math.abs(val - valueMax) ? 'min' : 'max')
    e.currentTarget.setPointerCapture(e.pointerId)
    dragRef.current = {
      kind: picked,
      gesture: Symbol(),
      startVal: val,
      origMin: valueMin,
      origMax: valueMax,
    }
    if (!kind) {
      if (picked === 'min') onAdjust({ min: clamp(val, min, valueMax - step) }, dragRef.current.gesture)
      else onAdjust({ max: clamp(val, valueMin + step, max) }, dragRef.current.gesture)
    }
  }

  function onPointerMove(e: ReactPointer<SVGSVGElement>) {
    const st = dragRef.current
    if (!st) return
    const val = toDomain(e)
    if (st.kind === 'min') {
      onAdjust({ min: clamp(val, min, valueMax - step) }, st.gesture)
    } else if (st.kind === 'max') {
      onAdjust({ max: clamp(val, valueMin + step, max) }, st.gesture)
    } else {
      const width = st.origMax - st.origMin
      const delta = val - st.startVal
      const nextMin = clamp(st.origMin + delta, min, max - width)
      const nextMax = nextMin + width
      onAdjust(
        {
          min: step >= 1 ? Math.round(nextMin) : Number(nextMin.toPrecision(5)),
          max: step >= 1 ? Math.round(nextMax) : Number(nextMax.toPrecision(5)),
        },
        st.gesture,
      )
    }
  }

  function onPointerUp() {
    dragRef.current = null
  }

  return (
    <svg
      className="spark hist-bc"
      viewBox="0 0 300 62"
      preserveAspectRatio="none"
      aria-label="Interactive brightness and contrast histogram"
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onPointerCancel={onPointerUp}
    >
      <path d="M0 15H300M0 31H300M0 46H300" stroke="currentColor" opacity=".1" strokeDasharray="2 3" />
      <polygon points={'0,62 ' + line + ' 300,62'} fill="currentColor" opacity={0.28} />
      <polyline
        points={line}
        stroke="currentColor"
        strokeWidth="1.25"
        vectorEffect="non-scaling-stroke"
        fill="none"
      />
      <rect
        data-bc="window"
        x={Math.min(xMin, xMax)}
        y={0}
        width={Math.max(2, Math.abs(xMax - xMin))}
        height={62}
        fill="var(--focus)"
        opacity={0.14}
        style={{ cursor: 'grab' }}
      />
      <line
        x1={xMin}
        x2={xMin}
        y1={0}
        y2={62}
        stroke="var(--focus)"
        strokeWidth="1.5"
        vectorEffect="non-scaling-stroke"
      />
      <line
        x1={xMax}
        x2={xMax}
        y1={0}
        y2={62}
        stroke="var(--focus)"
        strokeWidth="1.5"
        vectorEffect="non-scaling-stroke"
      />
      <rect
        data-bc="min"
        x={xMin - 6}
        y={0}
        width={12}
        height={62}
        fill="transparent"
        style={{ cursor: 'ew-resize' }}
      />
      <rect
        data-bc="max"
        x={xMax - 6}
        y={0}
        width={12}
        height={62}
        fill="transparent"
        style={{ cursor: 'ew-resize' }}
      />
    </svg>
  )
}

function CytofluorogramChart({
  data,
  nameA,
  nameB,
}: {
  data: Cytofluorogram2D
  nameA: string
  nameB: string
}) {
  const bins = data.bins || 1
  const maxLog = data.log_density.reduce((m, v) => (v > m ? v : m), 1e-6)
  const tx =
    data.costes_threshold_a != null && data.max_a > data.min_a
      ? clamp(((data.costes_threshold_a - data.min_a) / (data.max_a - data.min_a)) * 120, 0, 120)
      : null
  const ty =
    data.costes_threshold_b != null && data.max_b > data.min_b
      ? clamp(120 - ((data.costes_threshold_b - data.min_b) / (data.max_b - data.min_b)) * 120, 0, 120)
      : null
  const cell = 120 / bins
  return (
    <div className="sci-chart">
      <div className="row">
        <small>2D Cytofluorogram</small>
        <small className="mono">
          {Number(data.max_a.toPrecision(4))} × {Number(data.max_b.toPrecision(4))} max
        </small>
      </div>
      <svg viewBox="0 0 132 132" className="cyto-svg" aria-label="2D Cytofluorogram">
        <rect x="10" y="2" width="120" height="120" fill="var(--well)" stroke="var(--line)" />
        {data.log_density.map((v, idx) => {
          if (v <= 0) return null
          const bx = idx % bins
          const by = Math.floor(idx / bins)
          const alpha = clamp(v / maxLog, 0.12, 0.95)
          return (
            <circle
              key={idx}
              cx={10 + (bx + 0.5) * cell}
              cy={2 + (bins - 0.5 - by) * cell}
              r={cell * 0.54}
              fill="var(--focus)"
              opacity={alpha}
            />
          )
        })}
        {tx != null && (
          <line
            x1={10 + tx}
            x2={10 + tx}
            y1={2}
            y2={122}
            stroke="var(--amber)"
            strokeDasharray="3 2"
            strokeWidth="1"
          />
        )}
        {ty != null && (
          <line
            x1={10}
            x2={130}
            y1={2 + ty}
            y2={2 + ty}
            stroke="var(--amber)"
            strokeDasharray="3 2"
            strokeWidth="1"
          />
        )}
        <text x="70" y="131" textAnchor="middle" fontSize="7" fill="var(--muted)">
          {nameA.slice(0, 20)}
        </text>
        <text x="6" y="64" textAnchor="middle" fontSize="7" fill="var(--muted)" transform="rotate(-90 6 64)">
          {nameB.slice(0, 20)}
        </text>
      </svg>
    </div>
  )
}

function RipleyChart({ data, unit }: { data: SpatialRipleyResult; unit: string }) {
  const pts = data.curve
  if (!pts.length) return null
  const maxR = Math.max(...pts.map((p) => p.radius_um), 1)
  const allY = pts.flatMap((p) =>
    [0, p.l_centered, p.envelope_low_l ?? 0, p.envelope_high_l ?? 0].filter(Number.isFinite),
  )
  const minY = Math.min(...allY, -2)
  const maxY = Math.max(...allY, 2)
  const sx = (r: number) => 26 + (r / maxR) * 264
  const sy = (v: number) => 76 - ((v - minY) / (maxY - minY || 1)) * 66
  const hasEnv = pts.some((p) => p.envelope_low_l != null && p.envelope_high_l != null)
  const envPoly = hasEnv
    ? [
        ...pts.map((p) => `${sx(p.radius_um)},${sy(p.envelope_high_l ?? 0)}`),
        ...[...pts].reverse().map((p) => `${sx(p.radius_um)},${sy(p.envelope_low_l ?? 0)}`),
      ].join(' ')
    : ''
  const curveLine = pts.map((p) => `${sx(p.radius_um)},${sy(p.l_centered)}`).join(' ')
  return (
    <div className="sci-chart">
      <div className="row">
        <small>Ripley&apos;s L(r) − r</small>
        <small className="mono">{hasEnv ? '95% CSR band' : 'CSR baseline only'}</small>
      </div>
      <svg viewBox="0 0 300 94" className="chart-svg" aria-label="Ripley L(r) minus r chart">
        <line
          x1="26"
          x2="290"
          y1={sy(0)}
          y2={sy(0)}
          stroke="var(--muted)"
          strokeDasharray="3 3"
          strokeWidth="1"
        />
        {hasEnv && <polygon points={envPoly} fill="var(--focus)" opacity="0.16" />}
        <polyline points={curveLine} fill="none" stroke="var(--focus)" strokeWidth="1.75" />
        {pts.map((p) => (
          <circle key={p.radius_um} cx={sx(p.radius_um)} cy={sy(p.l_centered)} r="2.5" fill="var(--focus)" />
        ))}
        <text x="24" y="14" textAnchor="end" fontSize="8" fill="var(--muted)">
          {maxY.toFixed(0)}
        </text>
        <text x="24" y={sy(0) + 3} textAnchor="end" fontSize="8" fill="var(--muted)">
          0
        </text>
        <text x="24" y="78" textAnchor="end" fontSize="8" fill="var(--muted)">
          {minY.toFixed(0)}
        </text>
        <text x="158" y="90" textAnchor="middle" fontSize="8" fill="var(--muted)">
          Radius r (0–{Number(maxR.toPrecision(3))} {unit})
        </text>
      </svg>
    </div>
  )
}

function WoundChart({
  trajectory,
  wound,
  timeKnown,
  scaleKnown,
  dt,
  activeT,
  onSelectT,
}: {
  timeKnown: boolean
  scaleKnown: boolean
  wound?: ScratchWoundSeriesReport
  trajectory: number[]
  dt: number
  activeT: number
  onSelectT?: (t: number) => void
}) {
  const maxT = (trajectory.length - 1) * dt || 1
  const floor = Math.min(0, ...trajectory)
  const sx = (idx: number) => 28 + ((idx * dt) / maxT) * 262
  const sy = (pctVal: number) => 76 - ((pctVal - floor) / (100 - floor)) * 66
  const line = trajectory.map((v, i) => `${sx(i)},${sy(v)}`).join(' ')
  return (
    <div className="sci-chart">
      <div className="row">
        <small>Closure % vs {timeKnown ? 'time (h)' : 'frame'}</small>
        {wound && <small className="mono">R² {wound.linear_fit_r_squared.toFixed(3)}</small>}
      </div>
      <svg viewBox="0 0 300 94" className="chart-svg" aria-label="Wound closure vs time chart">
        {[floor, 50, 100].map((tick) => (
          <g key={tick}>
            <line
              x1="28"
              x2="290"
              y1={sy(tick)}
              y2={sy(tick)}
              stroke="currentColor"
              opacity="0.1"
              strokeDasharray="2 3"
            />
            <text x="24" y={sy(tick) + 3} textAnchor="end" fontSize="8" fill="var(--muted)">
              {Math.round(tick)}%
            </text>
          </g>
        ))}
        <polyline points={line} fill="none" stroke="var(--text)" strokeWidth="1.6" />
        {trajectory.map((v, idx) => (
          <circle
            key={idx}
            cx={sx(idx)}
            cy={sy(v)}
            r={idx === activeT ? 4 : 2.5}
            fill={idx === activeT ? 'var(--focus)' : 'var(--text)'}
            style={{ cursor: onSelectT ? 'pointer' : 'default' }}
            onClick={() => onSelectT?.(idx)}
          />
        ))}
        <text x="158" y="90" textAnchor="middle" fontSize="8" fill="var(--muted)">
          {timeKnown ? 'Time' : 'Frame'} (0–{Number(maxT.toPrecision(4))}
          {timeKnown ? ' h' : ''})
          {wound
            ? ' · OLS v = ' +
              (scaleKnown ? wound.front_velocity_um_per_h : wound.front_velocity_px_per_h).toFixed(2) +
              (scaleKnown ? ' µm/' : ' px/') +
              (timeKnown ? 'h' : 'frame')
            : ''}
        </text>
      </svg>
    </div>
  )
}

function Display({ v }: { v: Session }) {
  const { s, d, ch, change } = v
  const a = d.planes[s.z][ch],
    c = s.channels[ch],
    f32 = a instanceof Float32Array
  const { low, high } = useMemo(() => stats(a, d.ceiling), [a, d])
  const min = f32 ? Math.min(low, 0) : 0,
    max = f32 ? Math.max(high, min + 1) : d.ceiling,
    step = f32 ? (max - min) / 1000 : 1
  const bins = useMemo(() => {
    // Use the same domain as the drag handles, independent of the source container dtype.
    const b = Array(128).fill(0)
    for (const n of a) if (Number.isFinite(n)) b[clamp(Math.floor(((n - min) * 128) / (max - min)), 0, 127)]++
    return b.map(Math.log1p)
  }, [a, min, max])

  function adjust(patch: Partial<Settings>, gesture?: symbol) {
    change({ channels: s.channels.map((item, i) => (i === ch ? { ...item, ...patch } : item)) }, gesture)
  }

  function autoContrast(fullRange: boolean) {
    if (fullRange) {
      adjust({ min: low, max: Math.max(high, low + step) })
      return
    }
    adjust(contrastWindow(visibleSamples(a, d.pngDisplayAlpha), d.ceiling))
  }

  return (
    <>
      <section id="channels">
        <div className="row">
          <h3>
            Channels <span className="tag">{d.names.length}</span>
          </h3>
          <small>⌥ Click to solo</small>
        </div>
        {d.mode === modes[2] && (
          <div className="segment">
            {['All', 'Immune', 'Stroma'].map((g, j) => (
              <button
                key={g}
                onClick={() =>
                  change({
                    channels: s.channels.map((item, i) => ({
                      ...item,
                      visible:
                        j === 0 ||
                        i === 0 ||
                        (j === 1 ? /CD[0-9]|FOXP3/i : /SMA|PanCK|Collagen|Vimentin|CD31/i).test(d.names[i]),
                    })),
                  })
                }
              >
                {g}
              </button>
            ))}
          </div>
        )}
        <div className="channels">
          {d.names.map((name, i) => {
            const item = s.channels[i],
              color =
                (
                  {
                    cyan: '#43e3fc',
                    magenta: '#ff65cb',
                    yellow: '#ffda40',
                    green: '#56de80',
                    red: '#ff6878',
                    blue: '#6388ff',
                  } as Record<string, string>
                )[item.lut.toLowerCase()] ?? 'var(--sub)'
            return (
              <div key={i} className={ch === i ? 'active' : ''}>
                <button aria-label={'Toggle ' + name} onClick={(e) => v.channel(i, e.altKey)}>
                  {item.visible ? <Eye /> : <EyeOff />}
                </button>
                <button className="channel" onClick={() => v.setCh(i)}>
                  <i style={{ background: color }} />
                  <span className="truncate">{name}</span>
                  <small>{item.lut}</small>
                </button>
              </div>
            )
          })}
        </div>
      </section>
      <section id="contrast">
        <div className="row">
          <h3>Brightness & contrast</h3>
          <button
            title="0.1%–99.9% Auto (Shift+Click for full range)"
            onClick={(e) => autoContrast(e.shiftKey)}
          >
            Auto
          </button>
          <button onClick={() => adjust({ min, max, gamma: 1 })}>Reset</button>
        </div>
        <InteractiveHistogram
          bins={bins}
          min={min}
          max={max}
          step={step}
          valueMin={c.min}
          valueMax={c.max}
          onAdjust={adjust}
        />
        <div className="bc-inline">
          <label>
            <small>Min</small>
            <input
              aria-label="Min value"
              type="number"
              min={min}
              max={c.max - step}
              step={step}
              value={Number(c.min.toFixed(f32 ? 3 : 0))}
              onChange={(e) => {
                const n = Number(e.target.value)
                if (Number.isFinite(n)) adjust({ min: clamp(n, min, c.max - step) })
              }}
            />
          </label>
          <label>
            <small>Max</small>
            <input
              aria-label="Max value"
              type="number"
              min={c.min + step}
              max={max}
              step={step}
              value={Number(c.max.toFixed(f32 ? 3 : 0))}
              onChange={(e) => {
                const n = Number(e.target.value)
                if (Number.isFinite(n)) adjust({ max: clamp(n, c.min + step, max) })
              }}
            />
          </label>
          <label>
            <small>γ</small>
            <input
              aria-label="Gamma value"
              type="number"
              min={0.2}
              max={3}
              step={0.05}
              value={Number(c.gamma.toFixed(2))}
              onChange={(e) => {
                const n = Number(e.target.value)
                if (Number.isFinite(n)) adjust({ gamma: clamp(n, 0.2, 3) })
              }}
            />
          </label>
        </div>
        <Slider
          name="Gamma"
          min={0.2}
          max={3}
          step={0.01}
          value={c.gamma}
          set={(gamma, g) => adjust({ gamma }, g)}
        />
        <label className="row">
          LUT
          <select value={c.lut.toLowerCase()} onChange={(e) => adjust({ lut: e.target.value })}>
            {LUT_PRESETS.filter((x) => x !== 'hi-lo').map((x) => (
              <option key={x} value={x}>
                {x}
              </option>
            ))}
          </select>
        </label>
      </section>
      <section>
        <details open className="qc-details">
          <summary>Calibration & QC</summary>
          {!f32 && (
            <>
              <label className="row">
                Detector limit
                <select
                  value={s.detector}
                  onChange={(e) => {
                    const detector = +e.target.value
                    change({
                      detector,
                      channels: s.channels.map((item) => ({
                        ...item,
                        min: Math.min(item.min, detector - 1),
                        max: detector,
                      })),
                    })
                  }}
                >
                  {[...new Set([255, 4095, 16383, 65535, s.detector])].map((n) => (
                    <option key={n} value={n}>
                      {Math.log2(n + 1)} bit · {n}
                    </option>
                  ))}
                </select>
              </label>
              {[4095, 16383].includes(high) && high < s.detector && (
                <p className="amber">Peak at {high}. Verify acquisition depth.</p>
              )}
            </>
          )}
          <Toggle
            on={s.hilo && s.projection === 'Slice'}
            disabled={f32 || s.projection !== 'Slice'}
            change={(hilo) => change({ hilo })}
          >
            HiLo saturation
          </Toggle>
          <Toggle on={s.cvd} change={(cvd) => change({ cvd })}>
            Simulate deuteranopia
          </Toggle>
          <small>Display only · raw measurements unchanged</small>
        </details>
      </section>
    </>
  )
}

type Results = ReturnType<typeof quantify>

function Analysis({
  v,
  q,
  renderSpatialOmicsPanel,
}: {
  v: Session
  q: Results
  renderSpatialOmicsPanel?: (v: Session) => ReactNode
}) {
  const { d, s, change, u } = v,
    i = modes.indexOf(d.mode as Mode)
  const trajectory = useMemo(() => {
    if (v.wasmSnap?.wound?.timepoints.length) {
      return v.wasmSnap.wound.timepoints.map((tp) => tp.pct_closure)
    }
    return d.wound ? closure(d.wound, d.ceiling) : []
  }, [d, v.wasmSnap?.wound])
  const { lanes, laneIdx, bands, targetIdx } = laneSelection(s)
  const autoPlate = automaticColony(v)
  const snap = v.wasmSnap,
    stain = snap?.histology?.report
  const effPx = effectivePixelSize(d, s)
  const timeKnown = !!s.dtHours || !!d.fixtureId
  const scaleKnown = !!(s.pixelSizeOverride ?? d.wound?.pixelSize ?? d.pixelSize)
  const measures = useMemo(() => mergedMeasures(v, q), [v, q])

  if (i === -1) {
    return <AdvancedModes v={v} />
  }

  const modeAssays = assaysForMode(d.mode)
  const activeAssay = resolveAssayForMode(d.mode, s.subMode)
  const isDefaultAssay = activeAssay.id === defaultAssayForMode(d.mode)

  function setPolarity(polarity: Stage['polarity']) {
    if (i === 0) {
      const isLight = lightBackground(d, s.z, polarity, v.ch)
      change({
        polarity,
        channels: s.channels.map((item, idx) =>
          idx === v.ch ? { ...item, lut: isLight ? 'Grays' : 'Grays-Inverted' } : item,
        ),
      })
    } else {
      change({ polarity })
    }
  }

  function renderV2SubAssay() {
    switch (activeAssay.id) {
      case 'emsa':
        return <EmsaPanel v={v} />
      case 'dige':
        return <DigePanel v={v} />
      case 'cytokine':
        return <CytokineArrayPanel v={v} />
      case 'tlc':
        return <TlcPanel v={v} />
      case 'deconv':
        return <DeconvPanel v={v} />
      case 'objects3d':
        return <Objects3dPanel v={v} />
      case 'frap':
        return <FrapPanel v={v} />
      case 'fish':
        return <FishPanel v={v} />
      case 'flim':
        return <FlimPanel />
      case 'smlm':
        return <SmlmPanel v={v} />
      case 'classifier':
        return <PixelClassifierPanel v={v} />
      case 'similar_tissue':
      case 'patho_similar':
        return <SimilarTissuePanel v={v} />
      case 'phenotyper':
      case 'patho_phenotype':
        return <CellPhenotyperPanel v={v} />
      case 'margin_bands':
      case 'patho_margins':
        return <TumorMarginBandsPanel v={v} />
      case 'serial_align':
      case 'patho_align':
        return <SerialAlignmentPanel v={v} />
      case 'onnx':
        return <LocalOnnxModelsPanel v={v} />
      case 'ihc':
        return <IhcScoringPanel v={v} />
      case 'stains':
        return <BrightfieldStainsPanel v={v} />
      case 'stereology':
        return <StereologyPanel v={v} />
      case 'kirby':
        return <KirbyBauerPanel v={v} />
      case 'plaque':
        return <ViralPlaquePanel v={v} />
      case 'bluewhite':
        return <BlueWhiteGfpPanel v={v} />
      case 'elispot':
        return <EliSpotPanel v={v} />
      case 'hemocytometer':
        return <HemocytometerPanel v={v} />
      case 'transwell':
        return <TranswellPanel v={v} />
      case 'organoid':
        return <OrganoidPanel v={v} />
      default:
        return null
    }
  }

  return (
    <section className="stack">
      <div className="row">
        <h3>
          {isDefaultAssay
            ? [
                'Densitometry',
                'Colocalization',
                'Spatial distribution',
                'Stain analysis',
                'Colony detection',
              ][i]
            : activeAssay.label}
        </h3>
        {(!isDefaultAssay ||
          (snap &&
            [
              snap.blot,
              snap.colocalization || snap.punctaCount !== undefined,
              snap.segmentation,
              stain,
              autoPlate || snap.spheroid,
            ][i])) && (
          <span className="tag">
            <Cpu size={11} />
            Rust WASM
          </span>
        )}
      </div>
      {i === 3 && activeAssay.id !== 'ihc' && <RuoBanner />}
      <AssaySubPicker
        assays={modeAssays}
        activeId={activeAssay.id}
        onSelect={(id) => change({ subMode: id })}
      />
      {!isDefaultAssay ? (
        <motion.div
          key={activeAssay.id}
          className="stack"
          initial={{ opacity: 0, y: 4 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.16 }}
        >
          {renderV2SubAssay()}
        </motion.div>
      ) : (
        <>
          {i === 0 && (
        <>
          <button className="primary" onClick={v.auto}>
            <ScanLine />
            Auto-detect lanes & bands
          </button>
          <label className="row">
            Polarity
            <select
              aria-label="Blot polarity"
              value={s.polarity}
              onChange={(e) => setPolarity(e.target.value as Stage['polarity'])}
            >
              {(['Auto', 'Dark on light', 'Light on dark'] as const).map((p) => (
                <option key={p}>{p}</option>
              ))}
            </select>
          </label>
          <label className="row">
            Background
            <select
              aria-label="Background method"
              value={s.background}
              onChange={(e) => change({ background: e.target.value as Stage['background'] })}
            >
              {(
                ['Sliding paraboloid', 'Rolling ball', 'Lane border median', 'Valley-to-valley'] as const
              ).map((b) => (
                <option key={b}>{b}</option>
              ))}
            </select>
          </label>
          {snap?.blot && !!snap.blot.lanes.length && (
            <details>
              <summary>Peak summary · {snap.blot.lane_count} lanes</summary>
              <table>
                <thead>
                  <tr>
                    <th>Lane</th>
                    <th>Peaks</th>
                    <th>Area · counts</th>
                  </tr>
                </thead>
                <tbody>
                  {snap.blot.lanes.map((l, j) => (
                    <tr key={j}>
                      <td>{j + 1}</td>
                      <td>{l.peaks.length}</td>
                      <td>{snap.integratedAreas?.[j].toFixed(1)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <small>
                {s.background === 'Sliding paraboloid'
                  ? 'Fitted Gaussian areas.'
                  : 'Signed integral of detected clusters on the mean lane profile. Peak locations use the sliding paraboloid fit.'}{' '}
                {s.background === 'Rolling ball' ? '1D radius 50 px.' : ''}
              </small>
            </details>
          )}
          {d.groundTruth?.lane_centers_x != null && (
            <small>Viterbi tracking starts at the fixture’s known lane centers.</small>
          )}
          <div className="row">
            MW ladder{' '}
            <strong>
              {d.dna ? 'bp' : 'kDa'} · {d.ladder ? 'calibrated' : 'uncalibrated'}
            </strong>
          </div>
          {s.pstash && (
            <div className="card stack">
              <h3>{s.pstash.ladder.name}</h3>
              <small>
                Expected · lane {s.pstash.ladder.laneIndex} · {s.pstash.ladder.bandsBp.join(', ')} bp
              </small>
              {s.pstash.lanes.map((lane) => (
                <div key={lane.laneIndex}>
                  {lane.laneIndex} · {lane.label}
                  <small>
                    {lane.expectedFragmentsBp?.join(', ')} {lane.expectedFragmentsBp?.length ? 'bp' : ''}
                  </small>
                </div>
              ))}
            </div>
          )}
          {d.ladder && (
            <details>
              <summary>Marker positions</summary>
              <table>
                <thead>
                  <tr>
                    <th>{d.dna ? 'bp' : 'kDa'}</th>
                    <th>Y · px</th>
                  </tr>
                </thead>
                <tbody>
                  {d.ladder.map(([value, y]) => (
                    <tr key={y}>
                      <td>{value}</td>
                      <td>{y.toFixed(1)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </details>
          )}
          {!d.dna && d.fixture === 0 && (
            <>
              {!!lanes.length && (
                <div className="row">
                  <label>
                    Lane{' '}
                    <select value={laneIdx} onChange={(e) => change({ lane: +e.target.value, target: 0 })}>
                      {lanes.map((_, idx) => (
                        <option value={idx} key={idx}>
                          {idx + 1}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label>
                    Target band{' '}
                    <select
                      disabled={!bands.length}
                      value={targetIdx}
                      onChange={(e) => change({ target: +e.target.value })}
                    >
                      {bands.map((_, idx) => (
                        <option value={idx} key={idx}>
                          {idx + 1}
                        </option>
                      ))}
                    </select>
                  </label>
                </div>
              )}
              <label className="row">
                Normalizer
                <select value={s.norm} onChange={(e) => change({ norm: e.target.value as 'TPN' | 'HKP' })}>
                  <option>TPN</option>
                  <option>HKP</option>
                </select>
              </label>
              <small>
                Viterbi curved-lane densitometry on raw counts ·{' '}
                {s.norm === 'TPN' ? 'Total protein' : 'HKP control'}.
              </small>
            </>
          )}
          <LaneControls v={v} />
          <button className="secondary" onClick={() => u.setPanel('Figure composer')}>
            Journal Pack preview
          </button>
        </>
      )}
      {i === 1 && (
        <>
          <FluorescenceControls v={v} />
          <div className="rule" />
          {d.names.length >= 2 && (
            <div className="row channel-pair">
              <label className="grow">
                Ch A
                <select
                  aria-label="Channel A"
                  value={clamp(s.channelA, 0, d.names.length - 1)}
                  onChange={(e) =>
                    change({
                      channelA: +e.target.value,
                      channelB: +e.target.value === s.channelB ? s.channelA : s.channelB,
                    })
                  }
                >
                  {d.names.map((n, idx) => (
                    <option key={idx} value={idx}>
                      {n}
                    </option>
                  ))}
                </select>
              </label>
              <label className="grow">
                Ch B
                <select
                  aria-label="Channel B"
                  value={clamp(s.channelB, 0, d.names.length - 1)}
                  onChange={(e) =>
                    change({
                      channelB: +e.target.value,
                      channelA: +e.target.value === s.channelA ? s.channelB : s.channelA,
                    })
                  }
                >
                  {d.names.map((n, idx) => (
                    <option key={idx} value={idx}>
                      {n}
                    </option>
                  ))}
                </select>
              </label>
            </div>
          )}
          <Toggle
            on={s.scope && !!s.rois[v.selected]}
            disabled={!s.rois[v.selected]}
            change={(scope) => change({ scope })}
          >
            Scope analysis to selected ROI
          </Toggle>
          <Toggle on={v.ortho} change={v.setOrtho} disabled={d.planes.length < 2}>
            Orthogonal XY / XZ / YZ
          </Toggle>
          <button
            className="secondary"
            onClick={() => {
              v.setTool('Line')
              u.setQuant(true)
            }}
          >
            <Activity />
            Draw line profile
          </button>
          {snap?.punctaCount !== undefined && (
            <small>
              LoG · channel A · σ 1–4 px · minimum SNR {s.snr.toFixed(1)}
              {v.fluorescence?.perCell !== undefined && Number.isFinite(v.fluorescence.perCell)
                ? ` · ${v.fluorescence.perCell.toFixed(2)} / cell`
                : ''}
            </small>
          )}
          {v.scope && (
            <div className="card" data-testid="scope-stats">
              {q.summary.count} px · mean {(q.summary.sum / q.summary.count).toFixed(2)} · peak{' '}
              {q.summary.high}
            </div>
          )}
          {snap?.colocalization && snap.colocalization.costes_status !== 'ok' && (
            <small className="amber">
              {snap.colocalization.costes_status === 'no_positive_correlation'
                ? 'No positive correlation'
                : 'Too few PSF blocks'}
              . Costes thresholds unavailable.
            </small>
          )}
          {v.wasmSnap?.cytofluorogram && (
            <CytofluorogramChart
              data={v.wasmSnap.cytofluorogram}
              nameA={d.names[clamp(s.channelA, 0, d.names.length - 1)] ?? 'Ch A'}
              nameB={d.names[clamp(s.channelB, 0, d.names.length - 1)] ?? 'Ch B'}
            />
          )}
          {v.wasmSnap?.colocalization && (
            <small className="interp-line" data-testid="coloc-interpretation">
              {interpretation(v.wasmSnap.colocalization)}
            </small>
          )}
          <small>
            {v.wasmSnap?.colocalization
              ? pairLabel(d, s) +
                (v.scope ? ' · selected ROI' : ' · raw slice') +
                ' · ' +
                v.wasmSnap.colocalization.roi_pixel_count +
                ' px · 40 Costes permutations.'
              : d.names.length < 2
                ? 'Colocalization requires two channels.'
                : 'Coloc2 unavailable for this selection.'}
          </small>
        </>
      )}
      {i === 2 && (
        <>
          <SpatialControls v={v} />
          {renderSpatialOmicsPanel?.(v)}
          {v.wasmSnap?.ripley && <RipleyChart data={v.wasmSnap.ripley} unit={effPx ? 'µm' : 'px'} />}
        </>
      )}
      {i === 4 && v.wasmSnap?.colony && !s.spheroid && (
        <div className="segment">
          <button
            className={autoPlate ? 'active' : ''}
            onClick={() => change({ manualColony: false, mask: false })}
          >
            Automatic
          </button>
          <button
            className={!autoPlate ? 'active' : ''}
            onClick={() => change({ manualColony: true, mask: true })}
          >
            Manual mask
          </button>
        </div>
      )}
      {((i === 2 && (!v.wasmSnap?.segmentation || s.segmentation === 'manual')) ||
        (i === 4 && !autoPlate && !v.wasmSnap?.spheroid)) && (
        <Slider
          name="Cut %"
          value={s.threshold}
          min={1}
          max={99}
          set={(threshold, g) => change({ threshold }, g)}
        />
      )}
      {(i === 2 || (i === 4 && !autoPlate)) && (
        <Toggle on={s.mask} change={(mask) => change({ mask })}>
          Sobel mask contours
        </Toggle>
      )}
      {i === 4 && autoPlate && v.wasmSnap?.colonyMask && (
        <>
          <Toggle on={s.mask} change={(mask) => change({ mask })}>
            Colony contours (WASM)
          </Toggle>
          <ColonyControls v={v} />
        </>
      )}
      {i === 2 && (
        <small>
          {v.wasmSnap?.segmentation
            ? `${d.names[clamp(s.nuclear, 0, d.names.length - 1)]} · ${s.segmentation} threshold + watershed.`
            : 'Ripley K and Besag L · 50 px radius. Objects ≥8 px.'}
          {snap?.ripley &&
            ' Segmented centroids · full rectangular field. ' +
              (snap.ripley.curve[0].envelope_low_l != null
                ? 'Pointwise 95% CSR band from 79 uniform simulations.'
                : 'Band unavailable above 1,500 cells.')}
          {snap?.cellTable && snap.cellTable.length > 5000 && ' Ripley curve unavailable above 5,000 cells.'}
        </small>
      )}
      {i === 3 && (
        <>
          <label className="row">
            Stain preset
            <select
              aria-label="Stain"
              value={s.stain}
              onChange={(e) => change({ stain: e.target.value as Stage['stain'] })}
            >
              {(['H&E', 'H-DAB', 'H-AEC', 'FastRed/Blue/DAB'] as const).map((st) => (
                <option key={st}>{st}</option>
              ))}
            </select>
          </label>
          <div className="segment" aria-label="Stain view">
            {(
              [
                ['RGB', 'RGB'],
                ['primary', s.stain === 'FastRed/Blue/DAB' ? 'FastRed OD' : 'Hematoxylin OD'],
                [
                  'target',
                  (stain?.stain_names[1] ??
                    { 'H&E': 'Eosin', 'H-DAB': 'DAB', 'H-AEC': 'AEC', 'FastRed/Blue/DAB': 'FastBlue' }[
                      s.stain
                    ]) + ' OD',
                ],
              ] as const
            ).map(([val, lbl]) => (
              <button
                key={val}
                className={s.stainView === val ? 'active' : ''}
                disabled={val !== 'RGB' && !stain && !snap?.pixelFallback}
                onClick={() => {
                  v.setSplit(false)
                  change({ stainView: val, projection: 'Slice' })
                }}
              >
                {lbl}
              </button>
            ))}
          </div>
          <div className="segment" aria-label="Histology scoring">
            {(['Pixel', 'Nuclear'] as const).map((sc) => (
              <button
                key={sc}
                className={s.scoring === sc ? 'active' : ''}
                disabled={sc === 'Nuclear' && !stain}
                onClick={() => change({ scoring: sc })}
              >
                {sc} score
              </button>
            ))}
          </div>
          {s.scoring === 'Nuclear' && stain && (
            <Toggle on={s.mask} change={(mask) => change({ mask })}>
              Nuclear contours
            </Toggle>
          )}
          <HistologyControls v={v} />
          <small>
            {stain
              ? 'Ruifrok–Johnston OD deconvolution · ' +
                stain.stain_names[1] +
                ' · ' +
                stain.positive_area_px +
                ' / ' +
                stain.tissue_area_px +
                ' tissue px positive.'
              : snap?.pixelFallback
                ? 'TypeScript deconvolution · pixel scores only.'
                : d.names.length < 3
                  ? 'Requires RGB channels.'
                  : 'Computing optical density…'}
          </small>
          {(stain || snap?.pixelFallback) && (
            <small>
              White point P99 · tissue OD norm ≥0.08 · tiers {s.tiers.map((t) => t.toFixed(2)).join(' / ')}.
              Exploratory scores, H-score 0–300.
            </small>
          )}
        </>
      )}
      {i === 4 && (
        <>
          <Toggle on={s.spheroid} change={(spheroid) => change({ spheroid })}>
            Spheroid · largest object
          </Toggle>
          {s.spheroid ? (
            <small>
              {v.wasmSnap?.spheroid
                ? 'Prolate volume estimate. Dark core area is a brightfield proxy for necrosis.'
                : 'Equivalent circular diameter from thresholded area.'}
            </small>
          ) : (
            <>
              <label className="row">
                Plate layout
                <select
                  aria-label="Plate layout"
                  value={s.layout}
                  onChange={(e) => change({ layout: e.target.value as Stage['layout'] })}
                >
                  {(['Single Dish', '6-Well 2×3', '12-Well 3×4', 'Oval ROIs'] as const).map((lay) => (
                    <option key={lay}>{lay}</option>
                  ))}
                </select>
              </label>
              <label className="row">
                Polarity
                <select
                  aria-label="Colony polarity"
                  value={s.polarity}
                  onChange={(e) => change({ polarity: e.target.value as Stage['polarity'] })}
                >
                  {(['Auto', 'Dark on light', 'Light on dark'] as const).map((p) => (
                    <option key={p}>{p}</option>
                  ))}
                </select>
              </label>
              {s.layout !== 'Single Dish' && (
                <Slider name="Rim %" min={0} max={35} value={s.rim} set={(rim, g) => change({ rim }, g)} />
              )}
              <small>
                {autoPlate
                  ? `${s.layout} · Rust Otsu + watershed. Select Manual mask for threshold slider.`
                  : s.layout === 'Oval ROIs' && !s.rois.some((r) => r.kind === 'Oval')
                    ? 'Draw oval regions to define wells.'
                    : `Manual · ${s.layout}, components ≥8 px.`}
              </small>
            </>
          )}
          {d.wound && trajectory.length > 0 && (
            <>
              <h3>Wound closure · {trajectory.at(-1)?.toFixed(1)}%</h3>
              {d.timepoints && d.timepoints.length > 1 && v.wasmSnap?.woundMasks && (
                <Toggle on={s.woundMask} change={(woundMask) => change({ woundMask })}>
                  Wound gap mask overlay
                </Toggle>
              )}
              {!d.fixtureId && (
                <label className="row">
                  Frame interval (h)
                  <input
                    type="number"
                    min="0"
                    step="any"
                    value={s.dtHours ?? ''}
                    placeholder="Unknown"
                    onChange={(e) => change({ dtHours: +e.target.value > 0 ? +e.target.value : undefined })}
                  />
                </label>
              )}
              {v.wasmSnap?.wound &&
                (() => {
                  const w = v.wasmSnap.wound
                  const vel = scaleKnown ? w.front_velocity_um_per_h : w.front_velocity_px_per_h
                  const idx = w.timepoints.findIndex((tp) => tp.pct_closure >= 50)
                  const t50 =
                    idx > 0
                      ? (() => {
                          const a = w.timepoints[idx - 1],
                            b = w.timepoints[idx]
                          const frac = (50 - a.pct_closure) / Math.max(1e-6, b.pct_closure - a.pct_closure)
                          return a.time_hours + frac * (b.time_hours - a.time_hours)
                        })()
                      : null
                  return (
                    <small className="mono" data-testid="wound-kinetics">
                      v_front{' '}
                      {Number.isFinite(vel)
                        ? `${vel.toFixed(2)} ${scaleKnown ? 'µm' : 'px'}/${timeKnown ? 'h' : 'frame'}`
                        : 'N/A'}
                      {t50 !== null && Number.isFinite(t50)
                        ? ` · t50 ${t50.toFixed(1)} ${timeKnown ? 'h' : 'frames'}`
                        : ''}
                      {Number.isFinite(w.linear_fit_r_squared)
                        ? ` · R² ${w.linear_fit_r_squared.toFixed(3)}`
                        : ''}
                    </small>
                  )
                })()}
              <WoundChart
                timeKnown={timeKnown}
                scaleKnown={scaleKnown}
                wound={v.wasmSnap?.wound}
                trajectory={trajectory}
                dt={d.wound.dt}
                activeT={s.t}
                onSelectT={d.timepoints && d.timepoints.length > 1 ? (t) => change({ t }) : undefined}
              />
            </>
          )}
        </>
      )}
      <Metrics measures={measures} />
      <button className="secondary" onClick={() => u.handoff(i === 2 ? 1 : 0)}>
        <Upload />
        {i === 2 ? 'FlowCyto :47831' : 'SigCurve SuperPlot :47841'}
      </button>
        </>
      )}
    </section>
  )
}

function Metrics({ measures }: { measures: Record<string, string> }) {
  return (
    <div className="metrics">
      {Object.entries(measures).map(([k, value]) => (
        <div key={k}>
          <small>{k}</small>
          <strong>{value}</strong>
        </div>
      ))}
    </div>
  )
}

function RoiManager({ v, q }: { v: Session; q: Results }) {
  const { s, d, ch, selected, select, rois, change, camera, u } = v
  const sel = s.rois[selected]
  const effPx = effectivePixelSize(d, s)
  const [boolTarget, setBoolTarget] = useState(-1)
  const [knownDist, setKnownDist] = useState('100')
  const [knownUnit, setKnownUnit] = useState<'um' | 'mm'>('um')
  const selStats = useMemo(() => {
    if (!sel) return null
    const st = measure(d.planes[s.z][ch], d.width, sel)
    const row = q.rows[selected]
    const areaUm2 = effPx ? st.n * effPx * effPx : null
    return { ...st, areaUm2, corrected: row?.corrected ?? NaN }
  }, [sel, d, s.z, ch, q.rows, selected, effPx])

  const otherAreaRois = useMemo(
    () =>
      s.rois
        .map((r, idx) => ({ r, idx }))
        .filter(({ r, idx }) => idx !== selected && r.kind !== 'Line'),
    [s.rois, selected],
  )
  const resolvedBoolTarget = otherAreaRois.some((o) => o.idx === boolTarget)
    ? boolTarget
    : (otherAreaRois[0]?.idx ?? -1)

  function updateSelected(patch: Partial<Stage['rois'][0]>) {
    if (!sel) return
    change({ rois: s.rois.with(selected, { ...sel, ...patch }) })
  }

  function runBooleanOp(op: 'union' | 'subtract') {
    if (!sel || sel.kind === 'Line' || resolvedBoolTarget < 0) return
    const other = s.rois[resolvedBoolTarget]
    if (!other) return
    const combined = combineRoisBoolean(sel, other, op, d.width, d.height)
    const next = [...s.rois, combined]
    rois(next)
    select(next.length - 1)
    u.notify(`Created ${op === 'union' ? 'Union' : 'Subtract'} ROI`)
  }

  const lineLenPx = sel?.kind === 'Line' ? Math.hypot(sel.w, sel.h) : 0

  return (
    <section className="stack">
      <div className="row">
        <h3>Regions of interest</h3>
        <div className="flex gap-1">
          {(
            [
              ['Rectangle', Square],
              ['Oval', Circle],
              ['Line', Minus],
              ['Polygon', Pentagon],
              ['Freehand', Pencil],
              ['Wand', Wand2],
            ] as const
          ).map(([toolName, Icon]) => (
            <IconButton
              key={toolName}
              icon={Icon}
              label={'Draw ' + toolName}
              active={v.tool === toolName}
              click={() => v.setTool(toolName)}
            />
          ))}
        </div>
      </div>
      <div className="row" style={{ flexWrap: 'wrap' }} aria-label="ROI import and export">
        <button type="button" className="secondary" onClick={u.open}>
          <Upload size={13} />
          Import .roi/.zip/.geojson
        </button>
        <button
          type="button"
          className="secondary"
          disabled={!s.rois.length}
          onClick={() => void v.exportFijiRois()}
        >
          <Download size={13} />
          Export Fiji (.roi/.zip)
        </button>
        <button
          type="button"
          className="secondary"
          disabled={!s.rois.length}
          onClick={v.exportQuPathGeoJson}
        >
          <Download size={13} />
          Export QuPath (.geojson)
        </button>
      </div>
      {v.tool === 'Wand' && (
        <Slider
          name="Magic Wand tolerance %"
          min={1}
          max={60}
          value={s.wandTolerance}
          set={(wandTolerance, g) => change({ wandTolerance }, g)}
        />
      )}
      {!s.rois.length && (
        <p>Drag on the image to draw, click vertices for Polygon, or click once with Magic Wand.</p>
      )}
      <div className="roi-list stack">
        {s.rois.map((r, i) => {
          const title = r.name || `${r.kind} ${i + 1}`
          return (
            <div key={i} className={'roi-row row ' + (selected === i ? 'active' : '')}>
              <IconButton
                icon={r.hidden ? EyeOff : Eye}
                label={(r.hidden ? 'Show ' : 'Hide ') + title}
                click={() => change({ rois: s.rois.with(i, { ...r, hidden: !r.hidden }) })}
              />
              <button
                className={'grow text-left truncate ' + (selected === i ? 'active' : '')}
                onClick={() => select(i)}
                title="Double-click to focus"
                onDoubleClick={() => camera.current(r)}
              >
                {r.color && <i className="roi-dot" style={{ background: r.color }} />}
                {title} · {r.w} × {r.h} px
                {r.background ? ' [BG]' : ''}
              </button>
              <IconButton icon={Crosshair} label={'Focus ' + title} click={() => camera.current(r)} />
              <IconButton
                label={'Remove ' + (i + 1)}
                icon={Trash2}
                click={() => rois(s.rois.filter((_, j) => i !== j))}
              />
            </div>
          )
        })}
      </div>
      {sel && selStats && (
        <div className="card stack">
          <div className="row">
            <input
              aria-label="ROI name"
              className="grow"
              placeholder={`${sel.kind} ${selected + 1}`}
              value={sel.name ?? ''}
              onChange={(e) => updateSelected({ name: e.target.value })}
            />
            <button
              className={sel.background ? 'active' : 'secondary'}
              title="Mark as background region for IntDen subtraction"
              onClick={() => updateSelected({ background: !sel.background })}
            >
              BG
            </button>
          </div>
          <div className="swatch-row">
            {ROI_SWATCHES.map((hex) => (
              <button
                key={hex}
                aria-label={'Color ' + hex}
                className={'swatch ' + (sel.color === hex ? 'active' : '')}
                style={{ background: hex }}
                onClick={() => updateSelected({ color: sel.color === hex ? undefined : hex })}
              />
            ))}
          </div>
          {sel.kind !== 'Line' && otherAreaRois.length > 0 && (
            <div className="stack">
              <div className="row">
                <small>Boolean with</small>
                <select
                  aria-label="Boolean target ROI"
                  className="grow"
                  value={resolvedBoolTarget}
                  onChange={(e) => setBoolTarget(+e.target.value)}
                >
                  {otherAreaRois.map(({ r, idx }) => (
                    <option key={idx} value={idx}>
                      {r.name || `${r.kind} ${idx + 1}`}
                    </option>
                  ))}
                </select>
              </div>
              <div className="row">
                <button className="secondary grow" onClick={() => runBooleanOp('union')}>
                  Union (A ∪ B)
                </button>
                <button className="secondary grow" onClick={() => runBooleanOp('subtract')}>
                  Subtract (A − B)
                </button>
              </div>
            </div>
          )}
          {sel.kind === 'Line' && lineLenPx > 0 && (
            <div className="scale-wizard" aria-label="Set physical scale wizard">
              <div className="row">
                <small>Set Scale ({lineLenPx.toFixed(1)} px)</small>
                {s.pixelSizeOverride != null && (
                  <button
                    className="secondary"
                    onClick={() => {
                      change({ pixelSizeOverride: undefined })
                      u.notify('Reset pixel scale to source metadata')
                    }}
                  >
                    Reset
                  </button>
                )}
              </div>
              <div className="row">
                <input
                  aria-label="Known physical distance"
                  type="number"
                  min="0.0001"
                  step="any"
                  className="grow"
                  value={knownDist}
                  onChange={(e) => setKnownDist(e.target.value)}
                />
                <select
                  aria-label="Scale unit"
                  value={knownUnit}
                  onChange={(e) => setKnownUnit(e.target.value as 'um' | 'mm')}
                >
                  <option value="um">µm</option>
                  <option value="mm">mm</option>
                </select>
                <button
                  className="primary"
                  onClick={() => {
                    const val = parseFloat(knownDist)
                    if (!Number.isFinite(val) || val <= 0) return
                    const um = knownUnit === 'mm' ? val * 1000 : val
                    const pxSize = um / lineLenPx
                    change({ pixelSizeOverride: pxSize })
                    u.notify(`Calibrated scale: ${pxSize.toFixed(4)} µm/px`)
                  }}
                >
                  Apply
                </button>
              </div>
              {effPx != null && (
                <small className="mono">Active scale: {effPx.toFixed(4)} µm/px</small>
              )}
            </div>
          )}
          <div className="metrics">
            <div>
              <small>{sel.kind === 'Line' ? 'Samples' : 'Area'}</small>
              <strong>
                {selStats.n} {sel.kind === 'Line' ? 'px' : 'px²'}
                {sel.kind !== 'Line' && selStats.areaUm2 != null
                  ? ` (${selStats.areaUm2.toFixed(1)} µm²)`
                  : ''}
              </strong>
            </div>
            <div>
              <small>Mean ± SD</small>
              <strong>
                {Number.isFinite(selStats.mean) ? selStats.mean.toFixed(1) : 'N/A'}
                {Number.isFinite(selStats.sd) ? ` ± ${selStats.sd.toFixed(1)}` : ''}
              </strong>
            </div>
            <div>
              <small>Min / Max</small>
              <strong>
                {Number.isFinite(selStats.low)
                  ? `${selStats.low.toFixed(0)} / ${selStats.peak.toFixed(0)}`
                  : 'N/A'}
              </strong>
            </div>
            <div>
              <small>IntDen</small>
              <strong>{Number(selStats.sum.toPrecision(7))}</strong>
            </div>
            <div>
              <small>BG-Sub IntDen</small>
              <strong>
                {Number.isFinite(selStats.corrected) ? Number(selStats.corrected.toPrecision(7)) : 'Set BG'}
              </strong>
            </div>
          </div>
          <button className="secondary" onClick={() => u.ask({ kind: 'roi', index: selected })}>
            <MessageSquare size={13} />
            Ask AI about this ROI
          </button>
        </div>
      )}
    </section>
  )
}

export type QuantTabId =
  | 'rois'
  | 'cells'
  | 'biaxial'
  | 'plate'
  | 'figure'
  | 'triage'
  | 'pipeline'
  | 'lineage'
  | 'movie'
  | 'drilldown'
  | 'rigor'

export const GRANDPLAN_WORKBENCH_TABS = [
  'triage',
  'pipeline',
  'lineage',
  'movie',
  'drilldown',
  'rigor',
] as const

function Quant({
  v,
  q,
  height,
  onResize,
  activeLabels,
  requestedTab,
  onTabChange,
}: {
  v: Session
  q: Results
  height: number
  onResize: (h: number) => void
  activeLabels?: Uint32Array
  requestedTab?: QuantTabId
  onTabChange?: (tab: QuantTabId) => void
}) {
  const { s, d, ch, selected, u } = v
  const [tableTab, setTableTabState] = useState<QuantTabId>(requestedTab ?? 'rois')
  const setTableTab = (next: QuantTabId) => {
    setTableTabState(next)
    onTabChange?.(next)
  }
  useEffect(() => {
    if (requestedTab) setTableTabState(requestedTab)
  }, [requestedTab])
  const triageCells = useMemo(
    () => buildTriageCellsFromMask(activeLabels ?? null, d.width, d.height, 30),
    [activeLabels, d.width, d.height],
  )
  const line = s.rois[selected]?.kind === 'Line' ? s.rois[selected] : s.rois.find((r) => r.kind === 'Line')
  const values = profile(d.planes[s.z][ch], d.width, line)
  const measures = useMemo(() => mergedMeasures(v, q), [v, q])
  const cells = v.wasmSnap?.cellTable
  const showCells = tableTab === 'cells' && !!cells?.length
  const bgLevel = useMemo(
    () => (d.mode === modes[1] ? fluorescenceBackground(d.planes[s.z][ch], d.width, s.rois) : null),
    [d, s.z, ch, s.rois],
  )
  const blotLanes = d.mode === modes[0] ? v.wasmSnap?.blot?.lanes : undefined
  const activeLane = blotLanes?.length ? blotLanes[clamp(s.traceLane, 0, blotLanes.length - 1)] : undefined
  const foldBars = useMemo(() => {
    if (!blotLanes?.length) return []
    const totals = v.wasmSnap?.integratedAreas ?? blotLanes.map((l) => l.total_integrated_area)
    const refVal = totals[clamp(s.reference, 0, totals.length - 1)] || 0
    return totals.map((area, idx) => ({
      idx,
      excluded: s.excluded.includes(idx),
      area,
      fold: refVal > 0 ? area / refVal : 0,
    }))
  }, [blotLanes, v.wasmSnap?.integratedAreas, s.reference, s.excluded])
  const colonyHist = useMemo(() => {
    if (!v.colonies) return []
    const areas = v.colonies.shapes
      .filter((sh) => v.colonies!.accepted.has(sh.id))
      .map((sh) => sh.area)
    if (!areas.length) return []
    const lo = Math.min(...areas),
      hi = Math.max(...areas)
    const bins = Array(16).fill(0)
    const span = Math.max(1, hi - lo)
    for (const a of areas) bins[Math.min(15, Math.floor(((a - lo) / span) * 16))]++
    return bins
  }, [v.colonies])
  const kymoRef = useRef<HTMLCanvasElement>(null)
  const multiTime = (d.timepoints?.length ?? 0) > 1
  useEffect(() => {
    if (!u.quant || !multiTime || !line || !kymoRef.current || !d.timepoints) return
    const traces = d.timepoints.map((tp) => profile(tp[s.z]?.[ch] ?? tp[0][ch], d.width, line))
    const cols = traces[0]?.length ?? 0
    if (!cols) return
    const canvas = kymoRef.current
    canvas.width = cols
    canvas.height = traces.length
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    const img = ctx.createImageData(cols, traces.length)
    let lo = Infinity,
      hi = -Infinity
    for (const tr of traces)
      for (const val of tr) {
        if (val < lo) lo = val
        if (val > hi) hi = val
      }
    const span = Math.max(1e-6, hi - lo)
    for (let t = 0; t < traces.length; t++) {
      for (let x = 0; x < cols; x++) {
        const g = Math.round(((traces[t][x] - lo) / span) * 255)
        const off = (t * cols + x) * 4
        img.data[off] = g
        img.data[off + 1] = g
        img.data[off + 2] = g
        img.data[off + 3] = 255
      }
    }
    ctx.putImageData(img, 0, 0)
  }, [u.quant, multiTime, line, d, s.z, ch])
  const rows = q.rows.length
    ? q.rows
    : [
        {
          label: 'Full slice',
          mean: v.wasmSnap?.histogram?.mean ?? q.summary.sum / q.summary.count,
          n: v.wasmSnap?.histogram?.count ?? q.summary.count,
          peak: v.wasmSnap?.histogram?.max ?? q.summary.high,
        },
      ]

  const quantEffPx = effectivePixelSize(d, s)

  function save() {
    if (showCells && cells) {
      download(
        'pixelogy-cells.tsv',
        [
          [
            quantEffPx
              ? 'CellID\tX_um\tY_um\tArea_um2\tCircularity\tSolidity'
              : 'CellID\tX_px\tY_px\tArea_px\tCircularity\tSolidity',
            ...d.names.map((_, i) => 'C' + (i + 1) + '_nuclear_mean'),
          ].join('\t'),
          ...cells.map((c) =>
            [
              c.cell_id,
              c.centroid_x_um.toFixed(2),
              c.centroid_y_um.toFixed(2),
              c.area_um2.toFixed(2),
              c.circularity.toFixed(3),
              c.solidity.toFixed(3),
              ...d.names.map((name) => c.intensities[name]?.nucleus.mean ?? ''),
            ].join('\t'),
          ),
        ].join('\n'),
      )
      return
    }
    download(
      'pixelogy.tsv',
      [
        'Region\tPixels\tMean\tPeak',
        ...rows.map((r) =>
          [r.label.replace(/[\t\r\n]/g, ' ').replace(/^[=+@-]/, "'$&"), r.n, r.mean, r.peak].join('\t'),
        ),
      ].join('\n'),
    )
  }

  function startSash(e: ReactPointer<HTMLDivElement>) {
    e.currentTarget.setPointerCapture(e.pointerId)
    const startY = e.clientY
    const startH = height
    const onMove = (ev: PointerEvent) => {
      onResize(clamp(startH + (startY - ev.clientY), 140, 420))
    }
    const onUp = () => {
      window.removeEventListener('pointermove', onMove)
      window.removeEventListener('pointerup', onUp)
    }
    window.addEventListener('pointermove', onMove)
    window.addEventListener('pointerup', onUp)
  }

  return (
    <motion.section
      className="quant"
      initial={false}
      animate={{ height: u.quant ? height : 34 }}
      transition={spring}
    >
      {u.quant && (
        <div className="sash-h" aria-label="Resize quantification drawer" onPointerDown={startSash} />
      )}
      <div className="bar">
        <button onClick={() => u.setQuant(!u.quant)}>
          <ChartNoAxesCombined />
          Quantification <ChevronDown style={{ transform: u.quant ? '' : 'rotate(180deg)' }} />
        </button>
        <small className="truncate">
          Raw · {d.names[ch]} · Z {s.z + 1}
          {(d.timepoints?.length ?? 1) > 1 ? ` · T ${s.t + 1}` : ''}
        </small>
        <div className="quant-tab-strip">
          <button className={tableTab === 'rois' ? 'active' : ''} onClick={() => setTableTab('rois')}>
            ROIs
          </button>
          {!!cells?.length && (
            <button className={showCells ? 'active' : ''} onClick={() => setTableTab('cells')}>
              Cells ({cells.length})
            </button>
          )}
          <button
            className={tableTab === 'biaxial' ? 'active' : ''}
            onClick={() => {
              setTableTab('biaxial')
              if (!u.quant) u.setQuant(true)
            }}
          >
            Biaxial Plot
          </button>
          <button
            className={tableTab === 'plate' ? 'active' : ''}
            onClick={() => {
              setTableTab('plate')
              if (!u.quant) u.setQuant(true)
            }}
          >
            <Grid3X3 size={12} /> Plate QC
          </button>
          <button
            className={tableTab === 'figure' ? 'active' : ''}
            onClick={() => {
              setTableTab('figure')
              if (!u.quant) u.setQuant(true)
            }}
          >
            <Layers3 size={12} /> Strip
          </button>
          <button
            type="button"
            data-testid="quant-tab-triage"
            className={tableTab === 'triage' ? 'active' : ''}
            onClick={() => {
              setTableTab('triage')
              if (!u.quant) u.setQuant(true)
            }}
          >
            <ListChecks size={12} /> Triage
          </button>
          <button
            type="button"
            data-testid="quant-tab-pipeline"
            className={tableTab === 'pipeline' ? 'active' : ''}
            onClick={() => {
              setTableTab('pipeline')
              if (!u.quant) u.setQuant(true)
            }}
          >
            <Workflow size={12} /> Pipeline
          </button>
          <button
            type="button"
            data-testid="quant-tab-lineage"
            className={tableTab === 'lineage' ? 'active' : ''}
            onClick={() => {
              setTableTab('lineage')
              if (!u.quant) u.setQuant(true)
            }}
          >
            <GitBranch size={12} /> Lineage 4D
          </button>
          <button
            type="button"
            data-testid="quant-tab-movie"
            className={tableTab === 'movie' ? 'active' : ''}
            onClick={() => {
              setTableTab('movie')
              if (!u.quant) u.setQuant(true)
            }}
          >
            <Film size={12} /> 4D Movie
          </button>
          <button
            type="button"
            data-testid="quant-tab-drilldown"
            className={tableTab === 'drilldown' ? 'active' : ''}
            onClick={() => {
              setTableTab('drilldown')
              if (!u.quant) u.setQuant(true)
            }}
          >
            <Grid3X3 size={12} /> Drilldown
          </button>
          <button
            type="button"
            data-testid="quant-tab-rigor"
            className={tableTab === 'rigor' ? 'active' : ''}
            onClick={() => {
              setTableTab('rigor')
              if (!u.quant) u.setQuant(true)
            }}
          >
            <ShieldCheck size={12} /> Rigor &amp; PSF
          </button>
        </div>
        <button
          className="ml-auto"
          aria-label="Recipe"
          onClick={() => u.setPanel('Recipe inspector')}
        >
          <CodeXml />
          <span className="quant-action-label">Recipe</span>
        </button>
        <button aria-label="TSV" onClick={save}>
          <Download />
          <span className="quant-action-label">TSV</span>
        </button>
      </div>
      {u.quant && (
        tableTab === 'biaxial' ? (
          <div className="scroll" style={{ padding: '8px 12px', flex: 1 }}>
            <LinkedPlotPanel
              v={v}
              onSelectCell={(_cellId, cx, cy) =>
                v.camera.current({
                  kind: 'Rectangle',
                  x: Math.max(0, cx - 32),
                  y: Math.max(0, cy - 32),
                  w: 64,
                  h: 64,
                })
              }
            />
          </div>
        ) : tableTab === 'plate' ? (
          <div className="scroll" style={{ padding: '8px 12px', flex: 1 }}>
            <PlateHeatmapPanel
              v={v}
              onSelectWell={(wellId) => u.notify(`Selected HCS plate well ${wellId}`)}
            />
          </div>
        ) : tableTab === 'figure' ? (
          <div className="scroll" style={{ padding: '8px 12px', height: 'calc(100% - 34px)', overflow: 'auto' }}>
            <FigureStripComposer v={v} />
          </div>
        ) : tableTab === 'triage' ? (
          <div className="scroll" style={{ padding: '8px 12px', height: 'calc(100% - 34px)', overflow: 'auto' }}>
            <ProofreadTriageQueue
              cells={triageCells}
              maxQueueSize={30}
              keyboardEnabled={u.quant && tableTab === 'triage'}
              onSelectCell={(cell) => {
                const pad = Math.max(24, Math.sqrt(Math.max(36, cell.areaPx)) * 2.4)
                v.camera.current({
                  kind: 'Rectangle',
                  x: clamp(cell.centroidX - pad, 0, Math.max(0, d.width - 16)),
                  y: clamp(cell.centroidY - pad, 0, Math.max(0, d.height - 16)),
                  w: Math.min(d.width, pad * 2),
                  h: Math.min(d.height, pad * 2),
                })
                v.inspect(cell.cellId)
              }}
              onDecision={(cell, decision) => u.notify(`Triage ${cell.label}: ${decision}`)}
              onAdaptModel={(decisions, reviewedCells) => {
                const res = runLocalFewShotAdaptation(decisions, reviewedCells)
                u.notify(
                  res.deltaDice !== null
                    ? `Few-shot adapted in ${res.elapsedMs} ms (mask shift ${res.deltaDice.toFixed(3)})`
                    : `Recorded ${res.updatedCellsCount} triage review(s) in ${res.elapsedMs} ms (open Proofread toolbar to run WASM adaptation)`,
                )
                return res
              }}
            />
          </div>
        ) : tableTab === 'pipeline' ? (
          <div className="scroll" style={{ padding: '8px 12px', height: 'calc(100% - 34px)', overflow: 'auto' }}>
            <PipelineBuilder
              pipelineName={d.name.replace(/\.[^.]+$/, '') || 'pixelogy_pipeline'}
              onExport={(_format, filename, content) => {
                download(filename, new Blob([content], { type: 'text/plain;charset=utf-8' }))
                u.notify(`Exported ${filename}`)
              }}
              onNotify={u.notify}
            />
          </div>
        ) : tableTab === 'lineage' ? (
          <div className="scroll" style={{ padding: '8px 12px', height: 'calc(100% - 34px)', overflow: 'auto' }}>
            <LineageWorkbench
              channelNames={d.names}
              activeFrame={s.t}
              onFrameChange={(frame) => {
                const maxT = Math.max(0, (d.timepoints?.length ?? 1) - 1)
                v.change({ t: clamp(frame, 0, maxT) })
              }}
              onSelectTrack={(trackId, frame) => {
                u.notify(`Lineage track ${trackId} · frame ${frame}`)
              }}
            />
          </div>
        ) : tableTab === 'movie' ? (
          <div className="scroll" style={{ padding: '8px 12px', height: 'calc(100% - 34px)', overflow: 'auto' }}>
            <MovieComposer
              channelNames={d.names}
              maxTimepoint={Math.max(1, (d.timepoints?.length ?? 1) - 1)}
              onExportSpec={(spec) => {
                download(
                  `${spec.filename}.spec.json`,
                  new Blob([JSON.stringify(spec, null, 2)], { type: 'application/json' }),
                )
                u.notify(`Exported 4D movie spec ${spec.filename}`)
              }}
            />
          </div>
        ) : tableTab === 'drilldown' ? (
          <div className="scroll" style={{ padding: '8px 12px', height: 'calc(100% - 34px)', overflow: 'auto' }}>
            <PlateDrilldownPanel
              onSelectCell={(wellId, fovId, cell) =>
                u.notify(`Plate drilldown: ${wellId} · ${fovId} · Cell #${cell.cellId}`)
              }
              onHandoffSigCurve={(payload) => {
                download(
                  `sigcurve_${payload.compound.toLowerCase().replace(/[^a-z0-9]+/g, '_')}.json`,
                  new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' }),
                )
                u.notify(`Prepared SigCurve EC50 payload for ${payload.compound}`)
              }}
            />
          </div>
        ) : tableTab === 'rigor' ? (
          <div className="scroll" style={{ padding: '8px 12px', height: 'calc(100% - 34px)', overflow: 'auto' }}>
            <CalibrationAndRigorPanel
              onBlindingChange={(st) => u.notify(`Study blinding status: ${st.status}`)}
              onSelectRepresentativeFov={(fovId, risk) =>
                u.notify(
                  risk
                    ? `Cherry-pick warning on ${fovId} — compare against median FOV`
                    : `Selected representative FOV ${fovId}`,
                )
              }
              onExportReviewerSandbox={(payload) => {
                download(
                  'pixelogy_reviewer_sandbox.json',
                  new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' }),
                )
                u.notify('Exported Reviewer Sandbox bundle')
              }}
            />
          </div>
        ) : (
        <div className="quant-body">
          <div>
            {activeLane ? (
              <>
                <h4>
                  Lane L{clamp(s.traceLane, 0, (blotLanes?.length ?? 1) - 1) + 1} profile ·{' '}
                  {activeLane.peaks.length} peaks
                </h4>
                <Spark values={activeLane.lane.profile} fill />
                {foldBars.length > 0 && (
                  <div className="fold-bars" aria-label="Relative fold-change bar chart">
                    {foldBars.map((b) => {
                      const maxFold = Math.max(1, ...foldBars.filter((x) => !x.excluded).map((x) => x.fold))
                      return (
                        <button
                          key={b.idx}
                          className={
                            (b.idx === s.traceLane ? 'active ' : '') + (b.excluded ? 'excluded' : '')
                          }
                          title={
                            b.excluded
                              ? `L${b.idx + 1} excluded (×)`
                              : `L${b.idx + 1} · ${b.fold.toFixed(2)}× vs L${s.reference + 1}`
                          }
                          onClick={() => v.change({ traceLane: b.idx })}
                        >
                          <span
                            className="fold-bar"
                            style={{ height: b.excluded ? '2px' : `${Math.max(6, (b.fold / maxFold) * 34)}px` }}
                          />
                          <small className="mono">L{b.idx + 1}</small>
                          <small className="mono">{b.excluded ? '×' : b.fold.toFixed(2) + '×'}</small>
                        </button>
                      )
                    })}
                  </div>
                )}
              </>
            ) : colonyHist.length > 0 ? (
              <>
                <h4>Colony size distribution · {v.colonies?.accepted.size ?? 0} accepted</h4>
                <Spark values={colonyHist} fill />
              </>
            ) : multiTime && line ? (
              <>
                <h4>Kymograph · {d.timepoints?.length} frames</h4>
                <canvas ref={kymoRef} className="kymo-canvas" aria-label="Line kymograph" />
              </>
            ) : (
              <>
                <h4>{line ? 'Line' : 'Center row'} profile</h4>
                <Spark values={values} />
              </>
            )}
            <Metrics measures={measures} />
          </div>
          <div className="scroll">
            {showCells && cells ? (
              <table>
                <thead>
                  <tr>
                    <th>Cell</th>
                    <th>Area {quantEffPx ? 'µm²' : 'px²'}</th>
                    <th>Circ.</th>
                    <th>Solidity</th>
                  </tr>
                </thead>
                <tbody>
                  {cells.slice(0, 200).map((cell) => (
                    <tr
                      key={cell.cell_id}
                      className={v.selectedId === cell.cell_id ? 'active' : ''}
                      onClick={() => v.inspect(cell.cell_id)}
                    >
                      <td>#{cell.cell_id}</td>
                      <td>{cell.area_um2.toFixed(1)}</td>
                      <td>{cell.circularity.toFixed(2)}</td>
                      <td>{cell.solidity.toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <table>
                <thead>
                  <tr>
                    <th>Region</th>
                    <th>Pixels</th>
                    <th>Mean</th>
                    <th>{bgLevel !== null ? 'CTCF' : 'Peak'}</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((row, i) => {
                    const ctcf = bgLevel !== null ? row.n * (row.mean - bgLevel) : null
                    return (
                      <tr key={i} onClick={() => v.select(i)} className={i === selected ? 'active' : ''}>
                        <td>{row.label}</td>
                        <td>{row.n}</td>
                        <td>{row.mean.toFixed(2)}</td>
                        <td>{ctcf !== null ? Number(ctcf.toPrecision(5)) : row.peak}</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            )}
          </div>
        </div>
        )
      )}
    </motion.section>
  )
}

export interface PixelogyStudyBundleV1 {
  schema_version: 'pixelogy-study-v1'
  study_id: string
  title: string
  description: string
  created_utc: string
  updated_utc: string
  software_version: string
  sources: Array<{
    source_id: string
    path: string
    format: string
    sha256: string
    blake3: string
    byte_len: number
    dimensions_xyztc: [number, number, number, number, number]
    calibration: {
      um_per_px: number | null
      voxel_size_um: [number, number, number] | null
      calibrated: boolean
    }
    read_only: true
  }>
  display_states: Array<{
    source_id: string
    channel_index: number
    channel_name: string
    lut_name: string
    min_val: number
    max_val: number
    gamma: number
    invert: boolean
    visible: boolean
    color_hex: string
  }>
  roi_sets: Array<{
    set_id: string
    name: string
    source_id: string
    rois: Array<{
      roi_id: string
      label: string
      kind: 'rect' | 'polygon' | 'ellipse' | 'point' | 'mask_instance'
      z_slice: number
      t_frame: number
      coordinates: [number, number][]
      metadata: Record<string, string>
    }>
  }>
  active_gates: Array<{
    gate_id: string
    name: string
    table_id: string
    column: string
    op: 'gte'
    min_value: number | null
    enabled: boolean
  }>
  plot_layouts: Array<{
    plot_id: string
    title: string
    kind: 'scatter'
    table_id: string
    x_column: string
    y_column: string
    gate_ids: string[]
  }>
  ruo_flags: {
    research_use_only: true
    not_for_clinical_diagnosis: true
    disclaimer: string
    display_quant_firewall_verified: true
  }
  tables: Array<{
    table_id: string
    name: string
    relative_path: string
    columns: string[]
    row_count: number
    inline_csv?: string
  }>
  session_snapshot?: {
    z: number
    t: number
    pixelSizeOverride?: number
    rois: Stage['rois']
    gateFeature: Stage['gateFeature']
    gatePreset: Stage['gatePreset']
    gateCut: number
    gateTree?: Stage['gateTree']
    activeGateNodeId?: string | null
  }
}

export function serializePixelogyStudyV1(
  v: Session,
  meta?: { title?: string; description?: string },
): PixelogyStudyBundleV1 {
  const { d, s } = v
  const now = new Date().toISOString()
  const effPx = effectivePixelSize(d, s) ?? null
  const stem = d.name.replace(/\.[^.]+$/, '').replace(/[^a-zA-Z0-9_-]+/g, '_') || 'study'
  const sourceId = `src_${stem.slice(0, 24)}`
  const quantPkg = buildQuantificationCsv(v)

  return {
    schema_version: 'pixelogy-study-v1',
    study_id: `${stem}_${now.replace(/[^0-9]/g, '').slice(0, 12)}`,
    title: meta?.title?.trim() || d.name,
    description: meta?.description?.trim() || `Pixelogy workspace (${d.mode})`,
    created_utc: now,
    updated_utc: now,
    software_version: PIXELOGY_VERSION,
    sources: [
      {
        source_id: sourceId,
        path: d.fixtureId ? `fixture:${d.fixtureId}` : d.name,
        format: d.sourceDtype,
        sha256: d.sha256 ?? '',
        blake3: d.blake3 ?? '',
        byte_len: d.width * d.height * d.names.length * d.planes.length * 2,
        dimensions_xyztc: [d.width, d.height, d.planes.length, d.timepoints?.length ?? 1, d.names.length],
        calibration: {
          um_per_px: effPx,
          voxel_size_um: effPx ? [effPx, effPx, d.pixelSizeZ ?? effPx] : null,
          calibrated: effPx !== null,
        },
        read_only: true,
      },
    ],
    display_states: s.channels.map((c, idx) => ({
      source_id: sourceId,
      channel_index: idx,
      channel_name: d.names[idx] ?? `Ch${idx + 1}`,
      lut_name: c.lut,
      min_val: c.min,
      max_val: c.max,
      gamma: c.gamma,
      invert: c.lut.toLowerCase().includes('invert'),
      visible: c.visible,
      color_hex: d.channelColors?.[idx] ?? '#FFFFFF',
    })),
    roi_sets: [
      {
        set_id: 'rois_primary',
        name: 'Workspace ROIs',
        source_id: sourceId,
        rois: s.rois.map((r, idx) => ({
          roi_id: `roi_${idx + 1}`,
          label: r.name || `${r.kind} ${idx + 1}`,
          kind:
            r.kind === 'Oval'
              ? 'ellipse'
              : r.kind === 'Polygon' || r.kind === 'Freehand' || r.kind === 'Wand'
                ? 'polygon'
                : 'rect',
          z_slice: s.z,
          t_frame: s.t,
          coordinates:
            r.points && r.points.length > 0
              ? r.points
              : [
                  [r.x, r.y],
                  [r.x + r.w, r.y + r.h],
                ],
          metadata: {
            pixelogy_kind: r.kind,
            ...(r.color ? { color: r.color } : {}),
            ...(r.background ? { background: 'true' } : {}),
          },
        })),
      },
    ],
    active_gates: [
      {
        gate_id: 'gate_primary',
        name: `${s.gateFeature} (${s.gatePreset})`,
        table_id: 'measurements',
        column: s.gateFeature,
        op: 'gte',
        min_value: v.gate?.cut ?? s.gateCut,
        enabled: true,
      },
      ...(s.gateTree ?? []).map((node) => ({
        gate_id: node.id,
        name: node.label,
        table_id: 'measurements',
        column: node.feature,
        op: 'gte' as const,
        min_value: node.cut,
        enabled: true,
      })),
    ],
    plot_layouts: [
      {
        plot_id: 'biaxial_primary',
        title: 'Biaxial Cell Explorer',
        kind: 'scatter',
        table_id: 'measurements',
        x_column: s.gateFeature,
        y_column: 'Area',
        gate_ids: ['gate_primary'],
      },
    ],
    ruo_flags: {
      research_use_only: true,
      not_for_clinical_diagnosis: true,
      disclaimer:
        'Research Use Only (RUO). Raw quantification is strictly isolated from non-destructive display LUTs.',
      display_quant_firewall_verified: true,
    },
    tables: [
      {
        table_id: 'measurements',
        name: quantPkg.fileName,
        relative_path: 'tables/measurements.csv',
        columns: quantPkg.tableJson.columns,
        row_count: quantPkg.rowCount,
        inline_csv: quantPkg.csv,
      },
    ],
    session_snapshot: {
      z: s.z,
      t: s.t,
      pixelSizeOverride: s.pixelSizeOverride,
      rois: s.rois,
      gateFeature: s.gateFeature,
      gatePreset: s.gatePreset,
      gateCut: v.gate?.cut ?? s.gateCut,
      gateTree: s.gateTree,
      activeGateNodeId: s.activeGateNodeId,
    },
  }
}

export function parsePixelogyStudyV1(rawJson: string): PixelogyStudyBundleV1 {
  const parsed = JSON.parse(rawJson) as Partial<PixelogyStudyBundleV1>
  if (!parsed || parsed.schema_version !== 'pixelogy-study-v1') {
    throw new Error('Invalid study file: expected schema_version "pixelogy-study-v1".')
  }
  if (!Array.isArray(parsed.display_states) || !Array.isArray(parsed.sources)) {
    throw new Error('Invalid study file: missing required sources or display_states arrays.')
  }
  return parsed as PixelogyStudyBundleV1
}

function StudyWorkspaceDialog({
  v,
  open,
  onClose,
}: {
  v: Session
  open: boolean
  onClose: () => void
}) {
  const [title, setTitle] = useState(v.d.name)
  const [description, setDescription] = useState(`Pixelogy workspace · ${v.d.mode}`)
  const [desktopDirPath, setDesktopDirPath] = useState('')
  const [statusMsg, setStatusMsg] = useState('')
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    if (open) {
      const stem =
        v.d.name.replace(/\.[^.]+$/, '').replace(/[^a-zA-Z0-9._-]+/g, '-') || 'workspace'
      setTitle(v.d.name)
      setDescription(`Pixelogy workspace · ${v.d.mode}`)
      setDesktopDirPath((prev) => prev || `${stem}.pixelogy-study`)
      setStatusMsg('')
    }
  }, [open, v.d.name, v.d.mode])

  if (!open) return null

  async function saveStudy() {
    setBusy(true)
    setStatusMsg('')
    try {
      const bundle = serializePixelogyStudyV1(v, { title, description })
      const json = JSON.stringify(bundle, null, 2)
      const stem =
        (title || v.d.name).replace(/\.[^.]+$/, '').replace(/[^a-zA-Z0-9._-]+/g, '-') || 'workspace'
      const fileName = `${stem}.pixelogy-study.json`

      if (isTauriDesktop()) {
        const targetDir = (desktopDirPath.trim() || `${stem}.pixelogy-study`).replace(/\/+$/, '')
        const quantPkg = buildQuantificationCsv(v)
        const desktopPayload = {
          manifest: {
            ...bundle,
            tables: [],
          },
          masks: [],
          tables: [
            {
              table_id: 'measurements',
              name: quantPkg.fileName,
              columns: quantPkg.tableJson.columns,
              rows: quantPkg.tableJson.rows.map((row) =>
                quantPkg.tableJson.columns.map((col) => {
                  const val = row[col]
                  return val === null || val === undefined ? '' : String(val)
                }),
              ),
            },
          ],
          exports: [],
        }
        try {
          const saved = await invokeSavePixelogyStudy(targetDir, JSON.stringify(desktopPayload))
          if (saved) {
            setStatusMsg(`Saved ${targetDir} via desktop study store.`)
            v.u.notify(`Saved .pixelogy-study workspace: ${targetDir}`)
            return
          }
        } catch {
          // Fall through to standard browser JSON export
        }
      }

      download(fileName, new Blob([json], { type: 'application/json' }))
      setStatusMsg(
        `Exported ${fileName} (${bundle.display_states.length} LUTs, ${bundle.roi_sets[0]?.rois.length ?? 0} ROIs, ${bundle.tables[0]?.row_count ?? 0} table rows).`,
      )
      v.u.notify(`Saved .pixelogy-study workspace: ${fileName}`)
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : 'Failed to serialize study bundle.')
    } finally {
      setBusy(false)
    }
  }

  function applyLoadedStudy(bundle: PixelogyStudyBundleV1) {
    const nextChannels = v.s.channels.map((chItem, idx) => {
      const st = bundle.display_states.find((ds) => ds.channel_index === idx)
      if (!st) return chItem
      return {
        ...chItem,
        lut: st.lut_name || chItem.lut,
        min: Number.isFinite(st.min_val) ? st.min_val : chItem.min,
        max: Number.isFinite(st.max_val) ? st.max_val : chItem.max,
        gamma: Number.isFinite(st.gamma) ? st.gamma : chItem.gamma,
        visible: typeof st.visible === 'boolean' ? st.visible : chItem.visible,
      }
    })
    const snap = bundle.session_snapshot
    const restoredRois = snap?.rois ?? v.s.rois
    v.change({
      channels: nextChannels,
      rois: restoredRois,
      ...(snap?.z !== undefined ? { z: clamp(snap.z, 0, Math.max(0, v.d.planes.length - 1)) } : {}),
      ...(snap?.t !== undefined
        ? { t: clamp(snap.t, 0, Math.max(0, (v.d.timepoints?.length ?? 1) - 1)) }
        : {}),
      ...(snap?.pixelSizeOverride !== undefined ? { pixelSizeOverride: snap.pixelSizeOverride } : {}),
      ...(snap?.gateFeature ? { gateFeature: snap.gateFeature } : {}),
      ...(snap?.gatePreset ? { gatePreset: snap.gatePreset } : {}),
      ...(snap?.gateCut !== undefined ? { gateCut: snap.gateCut } : {}),
      ...(snap?.gateTree ? { gateTree: snap.gateTree } : {}),
      ...(snap?.activeGateNodeId !== undefined ? { activeGateNodeId: snap.activeGateNodeId } : {}),
    })
    setStatusMsg(
      `Restored "${bundle.title}" (${bundle.display_states.length} channel LUTs, ${restoredRois.length} ROIs, ${bundle.active_gates.length} gate(s)).`,
    )
    v.u.notify(`Loaded .pixelogy-study workspace: ${bundle.title}`)
  }

  async function openDesktopStudy() {
    const targetDir = desktopDirPath.trim()
    if (!targetDir) {
      setStatusMsg('Enter a .pixelogy-study bundle directory path to open.')
      return
    }
    setBusy(true)
    setStatusMsg('')
    try {
      const res = await invokeOpenPixelogyStudy(targetDir)
      if (!res || typeof res !== 'object' || !('manifest' in res)) {
        throw new Error('Desktop study store did not return a valid study manifest.')
      }
      const bundle = parsePixelogyStudyV1(JSON.stringify((res as { manifest: unknown }).manifest))
      applyLoadedStudy(bundle)
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : 'Failed to open desktop study bundle.')
    } finally {
      setBusy(false)
    }
  }

  function openStudyFile() {
    const input = document.createElement('input')
    input.type = 'file'
    input.accept = '.pixelogy-study,.json'
    input.onchange = () => {
      const file = input.files?.[0]
      if (!file) return
      setBusy(true)
      void file
        .text()
        .then((txt) => {
          const bundle = parsePixelogyStudyV1(txt)
          applyLoadedStudy(bundle)
        })
        .catch((err) => {
          setStatusMsg(err instanceof Error ? err.message : 'Failed to open study bundle.')
        })
        .finally(() => setBusy(false))
    }
    input.click()
  }

  return (
    <div
      className="curtain"
      role="dialog"
      aria-modal="true"
      aria-label="Save or open Pixelogy study workspace"
      data-testid="pixelogy-study-dialog"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose()
      }}
    >
      <div className="sheet">
        <div className="sheet-title">
          <Save size={16} />
          <h2>.pixelogy-study Workspace</h2>
          <IconButton label="Close study dialog" icon={X} click={onClose} />
        </div>
        <div className="sheet-body stack" style={{ padding: 16, gap: 10 }}>
          <small>
            Portable <code>pixelogy-study-v1</code> bundle storing immutable dataset provenance (SHA-256),
            non-destructive channel LUTs, ROIs, active gates, and measurement tables.
          </small>
          <label className="stack" style={{ gap: 4 }}>
            <small>Study title</small>
            <input
              aria-label="Study title"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
            />
          </label>
          <label className="stack" style={{ gap: 4 }}>
            <small>Notes / provenance description</small>
            <input
              aria-label="Study description"
              value={description}
              onChange={(e) => setDescription(e.target.value)}
            />
          </label>
          {isTauriDesktop() && (
            <label className="stack" style={{ gap: 4 }}>
              <small>Desktop .pixelogy-study directory path</small>
              <input
                aria-label="Desktop study directory path"
                value={desktopDirPath}
                onChange={(e) => setDesktopDirPath(e.target.value)}
                placeholder="workspace.pixelogy-study"
              />
            </label>
          )}
          <div className="metrics">
            <div>
              <small>Channels / LUTs</small>
              <strong>{v.s.channels.length}</strong>
            </div>
            <div>
              <small>ROIs</small>
              <strong>{v.s.rois.length}</strong>
            </div>
            <div>
              <small>Gates</small>
              <strong>{1 + (v.s.gateTree?.length ?? 0)}</strong>
            </div>
            <div>
              <small>Source Digest</small>
              <strong>{v.d.sha256 ? `${v.d.sha256.slice(0, 10)}…` : 'Fixture'}</strong>
            </div>
          </div>
          {statusMsg && <small className="mono">{statusMsg}</small>}
          <div className="row" style={{ gap: 8 }}>
            <button type="button" className="primary grow" disabled={busy} onClick={() => void saveStudy()}>
              <Save size={13} /> Save .pixelogy-study
            </button>
            {isTauriDesktop() && (
              <button
                type="button"
                className="secondary grow"
                disabled={busy}
                onClick={() => void openDesktopStudy()}
              >
                <FolderOpen size={13} /> Open Desktop Store
              </button>
            )}
            <button type="button" className="secondary grow" disabled={busy} onClick={openStudyFile}>
              <FolderOpen size={13} /> Open .pixelogy-study…
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}

/**
 * Typed mounting hooks for optional Workbench extensions (model catalog modal,
 * interactive mask proofreading toolbar, and spatial omics inspector panel).
 */
export interface WorkbenchExtensions {
  /** Mounted directly above the interactive Viewport canvas for mask proofreading tools. */
  renderMaskProofreadToolbar?: (v: Session) => ReactNode
  /** Mounted inside the Spatial IF Analysis inspector section. */
  renderSpatialOmicsPanel?: (v: Session) => ReactNode
  /** Mounted as a root-level modal triggered by the optional Models ribbon button. */
  renderModelCatalogModal?: (ctx: {
    open: boolean
    onClose: () => void
    v: Session
  }) => ReactNode
}

export function Workbench({
  v,
  mobileInspectorOpen,
  onCloseMobileInspector,
  extensions,
  initialQuantTab,
  initialTaskLauncherOpen = false,
}: {
  v: Session
  mobileInspectorOpen?: boolean
  onCloseMobileInspector?: () => void
  extensions?: WorkbenchExtensions
  initialQuantTab?: QuantTabId
  initialTaskLauncherOpen?: boolean
}) {
  const { d, u, s, change, ch } = v
  const mobileHost = isOsiMobileHost()
  const [quantHeight, setQuantHeight] = useState(() =>
    typeof window !== 'undefined' && window.innerHeight < 790 ? 180 : 220,
  )
  const [inspectorWidth, setInspectorWidth] = useState<number | null>(null)
  const [inspectorCollapsed, setInspectorCollapsed] = useState(false)
  const [handoffBusy, setHandoffBusy] = useState<'sigcurve' | 'figsmith' | null>(null)
  const [studyDialogOpen, setStudyDialogOpen] = useState(false)
  const [modelCatalogOpen, setModelCatalogOpen] = useState(false)
  const [taskLauncherOpen, setTaskLauncherOpen] = useState(initialTaskLauncherOpen)
  const [quantTab, setQuantTab] = useState<QuantTabId | undefined>(initialQuantTab)
  const [proofreadVisible, setProofreadVisible] = useState<boolean | null>(null)
  const [proofreadInitialTool, setProofreadInitialTool] = useState<ProofreadTool>('none')

  function handleSelectGrandPlanTask(task: GrandPlanTaskCard) {
    setTaskLauncherOpen(false)
    u.mode(task.studioMode)
    if (task.id === 'live_cell_4d') {
      setQuantTab('lineage')
      u.setQuant(true)
    } else if (task.id === 'plates_screens') {
      setQuantTab('drilldown')
      u.setQuant(true)
    } else if (task.id === 'forensics_verify') {
      setQuantTab('rigor')
      u.setQuant(true)
    } else if (task.id === 'cells_3d') {
      setQuantTab('triage')
      u.setQuant(true)
    }
    u.notify(`Switched workflow: ${task.title}`)
  }

  useEffect(() => {
    const onOpenZoo = (ev: Event) => {
      ev.preventDefault()
      setModelCatalogOpen(true)
    }
    const onActivateProofread = (ev: Event) => {
      const detail = (ev as CustomEvent<{ tool?: ProofreadTool }>).detail
      if (detail?.tool) setProofreadInitialTool(detail.tool)
      setProofreadVisible(true)
    }
    window.addEventListener('pixelogy-open-model-zoo', onOpenZoo)
    window.addEventListener('pixelogy-activate-proofread-tool', onActivateProofread)
    return () => {
      window.removeEventListener('pixelogy-open-model-zoo', onOpenZoo)
      window.removeEventListener('pixelogy-activate-proofread-tool', onActivateProofread)
    }
  }, [])

  // Reset explicit proofread panel visibility when switching documents
  useEffect(() => {
    setProofreadVisible(null)
    setProofreadInitialTool('none')
  }, [d])

  async function quickHandoff(target: 'sigcurve' | 'figsmith') {
    setHandoffBusy(target)
    try {
      if (target === 'sigcurve') {
        const res = await handoffCsvToSigCurve(v)
        u.notify(`Sent ${res.fileName} to SigCurve`)
      } else {
        const res = await handoffCalibratedImageToFigSmith(v)
        u.notify(`Sent ${res.fileName} to FigSmith`)
      }
    } catch (e) {
      u.notify(e instanceof Error ? e.message : 'Handoff failed.')
    } finally {
      setHandoffBusy(null)
    }
  }

  const q = useMemo(
    () => quantify(d, s, ch, v.scope),
    [
      d,
      s.z,
      ch,
      s.norm,
      s.stain,
      s.scoring,
      s.rim,
      s.threshold,
      s.rois,
      s.lane,
      s.target,
      s.spheroid,
      s.polarity,
      s.layout,
      s.channelA,
      s.channelB,
      s.nuclear,
      v.scope,
    ],
  )
  const satCount = v.scope
    ? q.summary.clipped
    : (v.wasmSnap?.saturation?.saturated_pixel_count ?? q.summary.clipped)
  const satFrac = v.scope ? q.summary.frac : (v.wasmSnap?.saturation?.saturated_fraction ?? q.summary.frac)
  const activeLabels = useMemo(() => {
    if (v.advancedOverlay.onnxMask?.labels) {
      return v.advancedOverlay.onnxMask.labels
    }
    if (d.mode === modes[4] && s.spheroid) {
      return v.wasmSnap?.spheroidMask ?? q.regions?.labels
    }
    if (automaticColony(v)) {
      return v.wasmSnap?.colonyMask
    }
    if (d.mode === modes[3] && s.scoring === 'Nuclear') {
      return v.wasmSnap?.histology?.nucleiLabels
    }
    return v.wasmSnap?.segmentation?.nucleiLabels ?? q.regions?.labels
  }, [d.mode, s.spheroid, s.scoring, v, q.regions?.labels])

  const showMaskProofread = proofreadVisible ?? Boolean(activeLabels)

  const resolvedRenderModelCatalogModal =
    extensions?.renderModelCatalogModal ??
    (({ open, onClose, v: session }) => <ModelZooModal v={session} open={open} onClose={onClose} />)

  const resolvedRenderSpatialOmicsPanel =
    extensions?.renderSpatialOmicsPanel ??
    ((session: Session) => <SpatialOmicsPanel v={session} />)

  const resolvedRenderMaskProofreadToolbar =
    extensions?.renderMaskProofreadToolbar ??
    ((session: Session) =>
      showMaskProofread ? (
        <div style={{ padding: '6px 10px', borderBottom: '1px solid var(--line)' }}>
          <MaskProofreadToolbar
            v={session}
            maskLabels={activeLabels ?? null}
            width={d.width}
            height={d.height}
            initialTool={proofreadInitialTool}
            onMaskUpdated={(next, editedCount) => {
              session.applyProofreadLabels(next, editedCount)
            }}
            onRetrainFromMask={() => {
              session.setTab('Analysis')
              if (d.mode === modes[2] && s.subMode !== 'classifier') {
                change({ subMode: 'classifier' })
              }
            }}
          />
        </div>
      ) : null)

  const tools: [Tool, typeof Square][] = [
    ['Select', MousePointer2],
    ['Pan', Hand],
    ['Rectangle', Square],
    ['Oval', Circle],
    ['Line', Minus],
    ['Polygon', Pentagon],
    ['Freehand', Pencil],
    ['Wand', Wand2],
  ]
  if (d.mode === modes[0]) tools.push(['Lane', ScanLine], ['Band', Activity])

  const stainPickReqRef = useRef(0)
  const workbenchMountedRef = useRef(true)
  useEffect(() => {
    workbenchMountedRef.current = true
    return () => {
      workbenchMountedRef.current = false
      stainPickReqRef.current++
    }
  }, [])

  function handlePickStainRgb(slot: 0 | 1, rgb: [number, number, number]) {
    const ticket = ++stainPickReqRef.current
    const prev: [[number, number, number] | null, [number, number, number] | null] = [
      s.stainSwatches?.[0] ?? null,
      s.stainSwatches?.[1] ?? null,
    ]
    prev[slot] = rgb
    const rgb1 = prev[0] ?? ([90, 95, 160] as [number, number, number])
    const rgb2 = prev[1] ?? ([140, 80, 50] as [number, number, number])
    change({ stainSwatches: prev, stainPickSlot: null })
    void runEstimateStainVectorsWasm(rgb1, rgb2)
      .then((matrix) => {
        if (!workbenchMountedRef.current || stainPickReqRef.current !== ticket) return
        change({ stainSwatches: prev, customStainMatrix: matrix, stainPickSlot: null })
      })
      .catch(() => {})
  }

  const laneNudgeGesture = useRef(Symbol('lane-nudge'))

  function handleNudgeLane(laneIdx: number, dx: number) {
    const cur = s.laneAdjustments?.[laneIdx] ?? { dx: 0, addedPeaks: [], removedPeaks: [] }
    change(
      {
        laneAdjustments: {
          ...(s.laneAdjustments ?? {}),
          [laneIdx]: { ...cur, dx },
        },
      },
      laneNudgeGesture.current,
    )
  }

  function handleAddBandPeak(laneIdx: number, y: number) {
    const cur = s.laneAdjustments?.[laneIdx] ?? { dx: 0, addedPeaks: [], removedPeaks: [] }
    change({
      laneAdjustments: {
        ...(s.laneAdjustments ?? {}),
        [laneIdx]: { ...cur, addedPeaks: [...cur.addedPeaks, y] },
      },
    })
  }

  function handleRemoveBandPeak(laneIdx: number, y: number) {
    const cur = s.laneAdjustments?.[laneIdx] ?? { dx: 0, addedPeaks: [], removedPeaks: [] }
    change({
      laneAdjustments: {
        ...(s.laneAdjustments ?? {}),
        [laneIdx]: {
          ...cur,
          addedPeaks: cur.addedPeaks.filter((py) => Math.abs(py - y) > 10),
          removedPeaks: [...cur.removedPeaks, y],
        },
      },
    })
  }

  function startAsideSash(e: ReactPointer<HTMLDivElement>) {
    e.currentTarget.setPointerCapture(e.pointerId)
    const startX = e.clientX
    const startW = inspectorWidth ?? 300
    const onMove = (ev: PointerEvent) => {
      setInspectorWidth(clamp(startW + (startX - ev.clientX), 260, 460))
    }
    const onUp = () => {
      window.removeEventListener('pointermove', onMove)
      window.removeEventListener('pointerup', onUp)
    }
    window.addEventListener('pointermove', onMove)
    window.addEventListener('pointerup', onUp)
  }

  const benchStyle = inspectorCollapsed
    ? { gridTemplateColumns: 'minmax(0, 1fr) 0px' }
    : inspectorWidth
      ? { gridTemplateColumns: `minmax(0, 1fr) ${inspectorWidth}px` }
      : undefined
  const timeCount = d.timepoints?.length ?? 1
  const activeSlicePlanes = d.planes[s.z] ?? d.planes[0] ?? []
  const isFloatPlane = activeSlicePlanes.some((p) => p instanceof Float32Array)
  const detectorLimit = Number.isFinite(s.detector) && s.detector > 0 ? s.detector : d.ceiling
  const validDetector = !isFloatPlane && Number.isFinite(detectorLimit) && s.projection === 'Slice'
  const hiloDisplaySat = useMemo(() => {
    if (!validDetector || detectorLimit === d.ceiling) {
      return { count: satCount, frac: satFrac }
    }
    const plane = activeSlicePlanes[ch] ?? activeSlicePlanes[0]
    if (!plane) return { count: 0, frac: 0 }
    let clipped = 0
    let total = 0
    for (let i = 0; i < plane.length; i++) {
      const val = plane[i]!
      if (Number.isFinite(val)) {
        total++
        if (val >= detectorLimit) clipped++
      }
    }
    return { count: clipped, frac: total > 0 ? clipped / total : 0 }
  }, [validDetector, detectorLimit, d.ceiling, satCount, satFrac, activeSlicePlanes, ch])

  return (
    <main
      className={'bench' + (mobileHost && mobileInspectorOpen ? ' osi-inspector-open' : '')}
      style={u.panel === 'Copilot' ? undefined : benchStyle}
    >
      <div className="ribbon">
        <div className="mode-switch">
          {modes.map((m, i) => {
            const I = icons[i]
            return (
              <button key={m} title={m} onClick={() => u.mode(m)}>
                {m === d.mode && <motion.i layoutId="mode" className="highlight" transition={spring} />}
                <I />
                {m === d.mode && m}
              </button>
            )
          })}
          {extraModes.map((m, i) => {
            const I = extraIcons[i]
            return (
              <button key={m} title={m} onClick={() => u.mode(m)}>
                {m === d.mode && <motion.i layoutId="mode" className="highlight" transition={spring} />}
                <I />
                {m === d.mode && m}
              </button>
            )
          })}
        </div>
        <i className="divider" />
        {tools.map(([t, I]) => (
          <IconButton key={t} label={t} icon={I} active={t === v.tool} click={() => v.setTool(t)} />
        ))}
        <i className="divider" />
        <IconButton icon={Undo2} label="Undo" disabled={v.index === 0} click={() => v.restore(v.index - 1)} />
        <IconButton
          icon={Redo2}
          label="Redo"
          disabled={v.index === v.history.length - 1}
          click={() => v.restore(v.index + 1)}
        />
        <button
          title={hiloDisplaySat.count + ' / ' + q.summary.count + ' raw pixels at or above ' + detectorLimit}
          className={'ml-auto ' + (validDetector && hiloDisplaySat.count && d.mode !== modes[3] ? 'amber' : '')}
          disabled={!validDetector}
          onClick={() => change({ hilo: !s.hilo })}
          aria-pressed={validDetector && s.hilo}
        >
          <Activity />
          HiLo {validDetector ? pct(hiloDisplaySat.frac) : 'N/A'}
        </button>
        {mobileHost && (
          <>
            <button
              type="button"
              className="secondary osi-ribbon-handoff"
              data-testid="ribbon-handoff-sigcurve"
              disabled={handoffBusy !== null}
              title="Send quantification CSV to SigCurve"
              onClick={() => void quickHandoff('sigcurve')}
            >
              <Table size={14} />
              SigCurve
            </button>
            <button
              type="button"
              className="secondary osi-ribbon-handoff"
              data-testid="ribbon-handoff-figsmith"
              disabled={handoffBusy !== null}
              title="Send calibrated scale-bar PNG to FigSmith"
              onClick={() => void quickHandoff('figsmith')}
            >
              <ImageIcon size={14} />
              FigSmith
            </button>
          </>
        )}
        <button
          type="button"
          data-testid="ribbon-task-launcher"
          className={taskLauncherOpen ? 'active' : ''}
          aria-expanded={taskLauncherOpen}
          title="Open Workflow Task Launcher (progressive disclosure)"
          onClick={() => setTaskLauncherOpen((open) => !open)}
        >
          <Sparkles size={14} />
          Workflows
        </button>
        <button
          type="button"
          data-testid="ribbon-study-workspace"
          title="Save or open .pixelogy-study workspace"
          onClick={() => setStudyDialogOpen(true)}
        >
          <Save size={14} />
          Study
        </button>
        <button
          type="button"
          data-testid="ribbon-mask-proofread"
          className={showMaskProofread ? 'active' : ''}
          aria-pressed={showMaskProofread}
          title="Toggle interactive mask proofreading & SAM2 toolbar"
          onClick={() => setProofreadVisible(!showMaskProofread)}
        >
          <Pencil size={14} />
          Proofread
        </button>
        <button
          type="button"
          data-testid="ribbon-model-catalog"
          title="Open local model catalog"
          onClick={() => setModelCatalogOpen(true)}
        >
          <Cpu size={14} />
          Models
        </button>
        <button onClick={() => u.setPanel('Reviewer #2')}>
          <ShieldCheck />
          Reviewer #2
        </button>
        <button className="primary" onClick={() => u.setPanel('Figure composer')}>
          <Upload />
          Export
        </button>
        <IconButton
          icon={PanelRight}
          label="Toggle inspector"
          active={!inspectorCollapsed}
          click={() => setInspectorCollapsed(!inspectorCollapsed)}
        />
      </div>
      <div className="center">
        {/* Extension slot: interactive mask proofreading toolbar */}
        {resolvedRenderMaskProofreadToolbar(v)}
        <Viewport
          v={v}
          labels={activeLabels}
          onPickStainRgb={handlePickStainRgb}
          onUpdateStage={(patch) => change(patch)}
          onNudgeLane={handleNudgeLane}
          onAddBandPeak={handleAddBandPeak}
          onRemoveBandPeak={handleRemoveBandPeak}
        />
        {(d.planes.length > 1 || timeCount > 1) && (
          <div className="scrub">
            {d.planes.length > 1 && (
              <>
                <span>
                  Z {s.z + 1} / {d.planes.length}
                </span>
                <Range
                  name="Z slice"
                  min={1}
                  max={d.planes.length}
                  value={s.z + 1}
                  set={(z, g) => change({ z: z - 1, projection: 'Slice' }, g)}
                />
                <select
                  aria-label="Projection"
                  value={s.projection}
                  onChange={(e) => change({ projection: e.target.value as Projection, stainView: 'RGB' })}
                >
                  {['Slice', 'MIP', 'Sum', 'Mean', 'StdDev'].map((p) => (
                    <option key={p}>{p}</option>
                  ))}
                </select>
              </>
            )}
            {timeCount > 1 && (
              <>
                <span>
                  T {s.t + 1} / {timeCount}
                </span>
                <Range
                  name="Timepoint"
                  min={1}
                  max={timeCount}
                  value={s.t + 1}
                  set={(t, g) => change({ t: t - 1 }, g)}
                />
              </>
            )}
          </div>
        )}
        <Quant
          v={v}
          q={q}
          height={quantHeight}
          onResize={setQuantHeight}
          activeLabels={activeLabels}
          requestedTab={quantTab}
          onTabChange={setQuantTab}
        />
      </div>
      {mobileHost && mobileInspectorOpen && onCloseMobileInspector && (
        <div
          className="osi-drawer-backdrop osi-inspector-backdrop"
          aria-hidden="true"
          onClick={onCloseMobileInspector}
        />
      )}
      {!inspectorCollapsed && (
        <aside>
          <div className="sash-v" aria-label="Resize inspector" onPointerDown={startAsideSash} />
          <div className="tabs">
            {(['Display', 'Analysis', 'ROIs'] as const).map((t) => (
              <button key={t} onClick={() => v.setTab(t)} className={v.tab === t ? 'active' : ''}>
                {t}
                {t === 'ROIs' ? ' · ' + s.rois.length : ''}
              </button>
            ))}
            {mobileHost && onCloseMobileInspector && (
              <button
                type="button"
                className="icon osi-close-inspector"
                aria-label="Close inspector"
                onClick={onCloseMobileInspector}
              >
                <X size={15} />
              </button>
            )}
          </div>
          <motion.div
            className="scroll grow"
            key={v.tab}
            initial={{ opacity: 0, x: 12 }}
            animate={{ opacity: 1, x: 0 }}
            transition={spring}
          >
            {v.tab === 'Display' ? (
              <Display v={v} />
            ) : v.tab === 'Analysis' ? (
              <Analysis v={v} q={q} renderSpatialOmicsPanel={resolvedRenderSpatialOmicsPanel} />
            ) : (
              <RoiManager v={v} q={q} />
            )}
          </motion.div>
          <div className="engine">
            {d.engine} · {v.backend}
          </div>
        </aside>
      )}
      <StudyWorkspaceDialog
        v={v}
        open={studyDialogOpen}
        onClose={() => setStudyDialogOpen(false)}
      />
      {taskLauncherOpen && (
        <div
          className="curtain"
          data-testid="workbench-task-launcher-dialog"
          role="dialog"
          aria-modal="true"
          aria-label="Workflow Task Launcher"
          onMouseDown={(e) => {
            if (e.target === e.currentTarget) setTaskLauncherOpen(false)
          }}
        >
          <div className="sheet wide" style={{ maxWidth: 860 }}>
            <div className="sheet-title">
              <Sparkles size={15} />
              <h2>Workflow Task Launcher</h2>
              <IconButton
                label="Close task launcher"
                icon={X}
                click={() => setTaskLauncherOpen(false)}
              />
            </div>
            <div className="sheet-body scroll">
              <TaskLauncher
                onSelectTask={handleSelectGrandPlanTask}
                onOpenStudy={(study) => {
                  setTaskLauncherOpen(false)
                  setStudyDialogOpen(true)
                  u.notify(`Ready to open ${study.fileName}`)
                }}
                onBrowseStudyFile={() => {
                  setTaskLauncherOpen(false)
                  setStudyDialogOpen(true)
                }}
                onSelectStudioMode={(mode) => {
                  setTaskLauncherOpen(false)
                  u.mode(mode)
                }}
              />
            </div>
          </div>
        </div>
      )}
      {/* Extension slot: optional model catalog modal */}
      {resolvedRenderModelCatalogModal({
        open: modelCatalogOpen,
        onClose: () => setModelCatalogOpen(false),
        v,
      })}
    </main>
  )
}
