import { useEffect, useMemo, useRef, useState } from 'react'
import {
  runCellCycleDnaWasm,
  runDetectPunctaWasm,
  runExtractCellTableWasm,
  runHcsPlateQcWasm,
  runKineticsDfF0Wasm,
  runRatiometricPlaneWasm,
  runSegmentationWasm,
  runSkeletonShollWasm,
  runTrackObjectsWasm,
  type CellCycleReport,
  type HcsPlateReport,
  type HcsWellInput,
  type KineticsReport,
  type SkeletonAnalysisResult,
  type TrackedDetection,
  type TrackReport,
} from '@pixelogy/data'
import { writeFcsBinary } from '@pixelogy/core'
import { Cpu, Download, Play, RotateCcw, Upload } from 'lucide-react'
import { motion } from 'framer-motion'
import type { Session } from '../studio'
import { clamp, download, effectivePixelSize, extraModes, stats, type Roi } from '../lib/model'
import { assaysForMode, resolveAssayForMode } from '../lib/v2-assays'
import { measure } from '../lib/measure'
import { Slider } from './Range'
import { PreprocessingControls } from './AnalysisControls'
import { AssaySubPicker, DemoInputBadge } from './V2AssayChrome'
import { ManuscriptScannerPanel } from './ManuscriptScannerPanel'
import {
  ArenaBehaviorPanel,
  BeatKineticsPanel,
  CasaMotilityPanel,
  CometAssayPanel,
  DendriticSpinesPanel,
  EmSuitePanel,
  FrangiVesselnessPanel,
  IvisFluxPanel,
  MicroCtTumorPanel,
  MicrofluidicsPanel,
  MiniscopeCnmfPanel,
  PlantMorphologyPanel,
} from './V2PhysioEmPreclinPanels'

const fmt = (v: number, digits = 2) => (Number.isFinite(v) ? v.toFixed(digits) : 'N/A')

function KineticsTab({ v }: { v: Session }) {
  const { d, s, ch } = v
  const [baselineFrames, setBaselineFrames] = useState(3)
  const [prominenceSd, setProminenceSd] = useState(2.5)
  const [dtSec, setDtSec] = useState(1.0)
  const [numCh, setNumCh] = useState(0)
  const [denCh, setDenCh] = useState(() => (d.names.length > 1 ? 1 : 0))
  const [report, setReport] = useState<KineticsReport | null>(null)
  const [busy, setBusy] = useState(false)

  const frames = d.timepoints ?? [d.planes]
  const usableRois = useMemo<Roi[]>(() => {
    const areaRois = s.rois.filter((r) => r.kind !== 'Line')
    if (areaRois.length > 0) return areaRois
    // Deterministic 3-region grid over the real specimen when no user ROIs are drawn yet
    const rw = Math.max(8, Math.floor(d.width / 8))
    const rh = Math.max(8, Math.floor(d.height / 8))
    return [
      { kind: 'Rectangle', name: 'Region 1', x: Math.floor(d.width * 0.2), y: Math.floor(d.height * 0.3), w: rw, h: rh },
      { kind: 'Rectangle', name: 'Region 2', x: Math.floor(d.width * 0.48), y: Math.floor(d.height * 0.45), w: rw, h: rh },
      { kind: 'Rectangle', name: 'Region 3', x: Math.floor(d.width * 0.72), y: Math.floor(d.height * 0.62), w: rw, h: rh },
    ]
  }, [s.rois, d.width, d.height])

  useEffect(() => {
    let active = true
    setBusy(true)
    const traces = usableRois.map((roi, idx) => ({
      roi_id: roi.name || `ROI ${idx + 1}`,
      values: frames.map((stack) => {
        const slice = stack[clamp(s.z, 0, stack.length - 1)] ?? stack[0]!
        const plane = slice[clamp(ch, 0, slice.length - 1)] ?? slice[0]!
        const m = measure(plane, d.width, roi)
        return Number.isFinite(m.mean) ? m.mean : 0
      }),
    }))
    void runKineticsDfF0Wasm(traces, {
      baseline_frames: Math.min(baselineFrames, Math.max(1, frames.length - 1)),
      min_prominence_sd: prominenceSd,
      dt_seconds: dtSec > 0 ? dtSec : null,
    })
      .then((res) => {
        if (active) setReport(res)
      })
      .catch(() => {
        if (active) setReport(null)
      })
      .finally(() => {
        if (active) setBusy(false)
      })
    return () => {
      active = false
    }
  }, [frames, usableRois, s.z, ch, d.width, baselineFrames, prominenceSd, dtSec])

  async function applyRatiometric() {
    if (d.names.length < 2) return
    try {
      const srcFrames = v.source.timepoints ?? [v.source.planes]
      const nextTimepoints = await Promise.all(
        srcFrames.map(async (stack) =>
          Promise.all(
            stack.map(async (slice) => {
              const ratio = await runRatiometricPlaneWasm(
                slice[clamp(numCh, 0, slice.length - 1)]!,
                slice[clamp(denCh, 0, slice.length - 1)]!,
                1e-3,
              )
              return slice.map((p, idx) => (idx === ch ? ratio : p))
            }),
          ),
        ),
      )
      const activeStack = nextTimepoints[clamp(s.t, 0, nextTimepoints.length - 1)] ?? nextTimepoints[0]!
      const activeRatioPlane = activeStack[clamp(s.z, 0, activeStack.length - 1)]?.[ch] ?? nextTimepoints[0]![0]![ch]!
      const st = stats(activeRatioPlane, Infinity)
      const min = Math.min(st.low, 0)
      const max = st.high > min ? st.high : min + 1
      v.applyPreprocess(
        `Ratiometric ${d.names[numCh]}/${d.names[denCh]}`,
        nextTimepoints[0]!,
        v.source.timepoints ? nextTimepoints : undefined,
      )
      v.change({
        hilo: false,
        channels: v.s.channels.map((item, idx) => (idx === ch ? { ...item, min, max } : item)),
      })
      v.u.notify(`Computed ratiometric plane ${d.names[numCh]} / ${d.names[denCh]} (Rust WASM)`)
    } catch (err) {
      v.u.notify('Ratiometric failed: ' + (err instanceof Error ? err.message : String(err)))
    }
  }

  const traceColors = ['#0d9488', '#d97706', '#38bdf8', '#94a3b8']
  const chartRange = useMemo(() => {
    if (!report?.rois.length) return { min: 0, max: 1 }
    let min = Infinity
    let max = -Infinity
    for (const r of report.rois) {
      for (const val of r.df_f0) {
        if (Number.isFinite(val)) {
          if (val < min) min = val
          if (val > max) max = val
        }
      }
    }
    if (!Number.isFinite(min) || !Number.isFinite(max) || max <= min) return { min: 0, max: 1 }
    return { min, max }
  }, [report])

  return (
    <div className="stack">
      <div className="row">
        <small className="mono">
          {frames.length} frames · {usableRois.length} {s.rois.some((r) => r.kind !== 'Line') ? 'user ROIs' : 'auto ROIs'}
        </small>
        {busy && <small className="mono">Computing…</small>}
      </div>
      <Slider
        name="Baseline frames"
        min={1}
        max={Math.max(2, frames.length - 1)}
        value={Math.min(baselineFrames, Math.max(1, frames.length - 1))}
        set={(val) => setBaselineFrames(val)}
      />
      <Slider
        name="Spike prominence (SD)"
        min={1}
        max={6}
        step={0.1}
        value={prominenceSd}
        set={(val) => setProminenceSd(val)}
      />
      <label className="row">
        Frame interval (s)
        <input
          type="number"
          min="0.01"
          step="0.1"
          value={dtSec}
          onChange={(e) => setDtSec(Math.max(0.01, +e.target.value || 1))}
        />
      </label>

      {report && report.rois.length > 0 && (
        <>
          <div className="sci-chart">
            <div className="row">
              <small>ΔF/F0 Traces</small>
              <small className="mono">
                Peak {fmt(report.mean_peak_df_f0, 3)}
                {report.mean_frequency_hz != null ? ` · ${fmt(report.mean_frequency_hz, 3)} Hz` : ''}
              </small>
            </div>
            <svg viewBox="0 0 280 96" aria-label="Calcium FRET dF/F0 traces" className="spark" style={{ height: 96 }}>
              <path d="M12 16H272M12 48H272M12 80H272" stroke="var(--rim)" strokeDasharray="2 3" />
              {report.rois.slice(0, 4).map((roi, idx) => {
                const n = Math.max(1, roi.df_f0.length - 1)
                const span = chartRange.max - chartRange.min || 1
                const pts = roi.df_f0
                  .map((val, t) => {
                    const x = 12 + (t / n) * 260
                    const y = 84 - ((val - chartRange.min) / span) * 72
                    return `${x.toFixed(1)},${y.toFixed(1)}`
                  })
                  .join(' ')
                const col = traceColors[idx % traceColors.length]!
                return (
                  <g key={roi.roi_id}>
                    <polyline points={pts} fill="none" stroke={col} strokeWidth="1.4" />
                    {roi.peak_frames.map((pf, pi) => {
                      const px = 12 + (pf / n) * 260
                      const py = 84 - (((roi.df_f0[pf] ?? 0) - chartRange.min) / span) * 72
                      return <circle key={pi} cx={px} cy={py} r={2.5} fill={col} />
                    })}
                  </g>
                )
              })}
            </svg>
          </div>
          <table>
            <thead>
              <tr>
                <th>ROI</th>
                <th>F0</th>
                <th>Spikes</th>
                <th>FWHM</th>
                <th>AUC</th>
              </tr>
            </thead>
            <tbody>
              {report.rois.map((r) => (
                <tr key={r.roi_id}>
                  <td>{r.roi_id}</td>
                  <td className="mono">{fmt(r.f0, 1)}</td>
                  <td className="mono">{r.spike_count}</td>
                  <td className="mono">{fmt(r.mean_fwhm_frames, 1)}</td>
                  <td className="mono">{fmt(r.auc, 2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <button
            className="secondary"
            onClick={() => {
              download(
                'pixelogy-kinetics-dff0.tsv',
                [
                  'ROI\tF0\tBaselineSD\tSpikes\tMeanFWHM_frames\tFreq_Hz\tAUC',
                  ...report.rois.map((r) =>
                    [r.roi_id, r.f0, r.baseline_sd, r.spike_count, r.mean_fwhm_frames, r.frequency_hz ?? '', r.auc].join('\t'),
                  ),
                ].join('\n'),
              )
            }}
          >
            <Download size={13} /> Export ΔF/F0 TSV
          </button>
        </>
      )}

      {d.names.length >= 2 && (
        <div className="card stack">
          <small>Ratiometric Imaging (FRET / Fura-2)</small>
          <div className="row channel-pair">
            <label className="grow">
              Numerator
              <select value={numCh} onChange={(e) => setNumCh(+e.target.value)}>
                {d.names.map((n, idx) => (
                  <option key={idx} value={idx}>
                    {n}
                  </option>
                ))}
              </select>
            </label>
            <label className="grow">
              Denominator
              <select value={denCh} onChange={(e) => setDenCh(+e.target.value)}>
                {d.names.map((n, idx) => (
                  <option key={idx} value={idx}>
                    {n}
                  </option>
                ))}
              </select>
            </label>
          </div>
          <div className="row">
            <button className="secondary grow" onClick={() => void applyRatiometric()}>
              Compute Ch1/Ch2 Ratio
            </button>
            {v.preprocessLabel && (
              <button className="secondary" onClick={v.resetPreprocess}>
                <RotateCcw size={12} /> Raw
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  )
}

function TrackingTab({ v }: { v: Session }) {
  const { d, s, ch, setAdvancedOverlay } = v
  const [maxLinkPx, setMaxLinkPx] = useState(25)
  const [maxGap, setMaxGap] = useState(2)
  const [minLen, setMinLen] = useState(3)
  const [report, setReport] = useState<TrackReport | null>(null)
  const [busy, setBusy] = useState(false)
  const mountedRef = useRef(true)
  const reqRef = useRef(0)

  const frames = d.timepoints ?? [d.planes]
  const effPx = effectivePixelSize(d, s)
  const pxScale = effPx ?? 1.0
  const distUnit = effPx != null ? 'µm' : 'px'
  const speedUnit = effPx != null ? 'µm/h' : 'px/h'
  const areaUnit = effPx != null ? 'µm²' : 'px²'
  const colUnit = effPx != null ? 'um' : 'px'

  async function runTracking() {
    const ticket = ++reqRef.current
    setBusy(true)
    try {
      const detections: TrackedDetection[][] = []
      const maxFrames = Math.min(frames.length, 32)
      for (let t = 0; t < maxFrames; t++) {
        if (!mountedRef.current || reqRef.current !== ticket) return
        const stack = frames[t]!
        const slice = stack[clamp(s.z, 0, stack.length - 1)] ?? stack[0]!
        const plane = slice[clamp(ch, 0, slice.length - 1)] ?? slice[0]!
        let frameDets: TrackedDetection[] = []
        try {
          const seg = await runSegmentationWasm(plane, d.width, d.height, {
            pixel_size_um: pxScale,
            watershed: { min_area_px: 8, threshold_method: 'otsu' },
          })
          if (!mountedRef.current || reqRef.current !== ticket) return
          if (seg.objectCount > 0) {
            const cells = await runExtractCellTableWasm({
              nucLabels: seg.nucleiLabels,
              width: d.width,
              height: d.height,
              pixelSizeUm: pxScale,
              channels: [{ name: d.names[ch] ?? 'Ch1', data: plane }],
            })
            if (!mountedRef.current || reqRef.current !== ticket) return
            frameDets = cells.map((c) => ({
              x_px: c.centroid_x_px,
              y_px: c.centroid_y_px,
              area_px: c.nucleus_area_um2 / Math.max(1e-6, pxScale * pxScale),
            }))
          }
        } catch {
          // fallback to puncta detector below
        }
        if (frameDets.length === 0) {
          const pts = await runDetectPunctaWasm(plane, d.width, d.height, { min_snr: 3.0 })
          if (!mountedRef.current || reqRef.current !== ticket) return
          frameDets = pts.map((p) => ({ x_px: p.x, y_px: p.y }))
        }
        detections.push(frameDets)
      }
      const res = await runTrackObjectsWasm(detections, {
        max_link_dist_px: maxLinkPx,
        max_gap_frames: maxGap,
        dt_hours: s.dtHours ?? d.dtHours ?? 0.05,
        pixel_size_um: pxScale,
        min_track_length: minLen,
      })
      if (!mountedRef.current || reqRef.current !== ticket) return
      setReport(res)
      setAdvancedOverlay((prev) => ({ ...prev, tracks: res }))
    } catch (err) {
      if (mountedRef.current && reqRef.current === ticket) {
        v.u.notify('Tracking failed: ' + (err instanceof Error ? err.message : String(err)))
      }
    } finally {
      if (mountedRef.current && reqRef.current === ticket) {
        setBusy(false)
      }
    }
  }

  useEffect(() => {
    mountedRef.current = true
    setReport(null)
    void runTracking()
    return () => {
      mountedRef.current = false
      reqRef.current++
      setAdvancedOverlay((prev) => ({ ...prev, tracks: undefined }))
    }
  }, [d, s.z, s.t, ch, effPx])

  const maxMsd = report?.msd_curve.reduce((m, p) => Math.max(m, p.mean_msd_um2), 1e-6) ?? 1
  const maxRose = useMemo(() => {
    if (!report?.tracks.length) return 1
    let m = 1e-6
    for (const tr of report.tracks) {
      for (const [rx, ry] of tr.rose_points) {
        m = Math.max(m, Math.abs(rx), Math.abs(ry))
      }
    }
    return m
  }, [report])

  return (
    <div className="stack">
      <Slider name="Max link (px)" min={5} max={80} value={maxLinkPx} set={setMaxLinkPx} />
      <Slider name="Gap frames" min={0} max={5} value={maxGap} set={setMaxGap} />
      <Slider name="Min track len" min={2} max={Math.max(3, frames.length)} value={minLen} set={setMinLen} />
      {effPx == null && (
        <small className="amber">Uncalibrated image: distances and speeds are reported in pixels (set scale via Line ROI for µm).</small>
      )}
      <button className="primary" disabled={busy} onClick={() => void runTracking()}>
        <Play size={13} /> {busy ? 'Tracking…' : 'Run LAP Tracking (WASM)'}
      </button>

      {report && (
        <>
          <div className="metrics">
            <div>
              <small>Tracks</small>
              <strong>{report.track_count}</strong>
            </div>
            <div>
              <small>Median speed</small>
              <strong>
                {fmt(report.median_speed_um_per_h, 2)} {speedUnit}
              </strong>
            </div>
            <div>
              <small>Net disp.</small>
              <strong>
                {fmt(report.median_net_displacement_um, 2)} {distUnit}
              </strong>
            </div>
            <div>
              <small>Straightness</small>
              <strong>{fmt(report.median_straightness, 3)}</strong>
            </div>
          </div>

          {report.msd_curve.length > 1 && (
            <div className="sci-chart">
              <div className="row">
                <small>Mean Squared Displacement (MSD)</small>
                <small className="mono">
                  {fmt(maxMsd, 1)} {areaUnit}
                </small>
              </div>
              <svg viewBox="0 0 260 72" aria-label="MSD curve" className="spark" style={{ height: 72 }}>
                <polyline
                  fill="none"
                  stroke="var(--focus)"
                  strokeWidth="1.5"
                  points={report.msd_curve
                    .map((pt, idx) => {
                      const x = 10 + (idx / Math.max(1, report.msd_curve.length - 1)) * 240
                      const y = 64 - (pt.mean_msd_um2 / maxMsd) * 54
                      return `${x.toFixed(1)},${y.toFixed(1)}`
                    })
                    .join(' ')}
                />
              </svg>
            </div>
          )}

          {report.tracks.length > 0 && (
            <div className="sci-chart">
              <div className="row">
                <small>Chemotaxis Rose Plot (origin-aligned)</small>
                <small className="mono">
                  ±{fmt(maxRose, 1)} {distUnit}
                </small>
              </div>
              <svg viewBox="0 0 120 120" aria-label="Chemotaxis rose plot" style={{ width: '100%', height: 112 }}>
                <circle cx="60" cy="60" r="50" fill="none" stroke="var(--rim)" strokeDasharray="2 2" />
                <circle cx="60" cy="60" r="25" fill="none" stroke="var(--rim)" strokeDasharray="2 2" />
                <line x1="10" y1="60" x2="110" y2="60" stroke="var(--rim)" />
                <line x1="60" y1="10" x2="60" y2="110" stroke="var(--rim)" />
                {report.tracks.slice(0, 40).map((tr, i) => (
                  <polyline
                    key={tr.track_id}
                    fill="none"
                    stroke={i % 2 === 0 ? '#0d9488' : '#d97706'}
                    strokeOpacity="0.8"
                    strokeWidth="1.2"
                    points={tr.rose_points
                      .map(([rx, ry]) => `${(60 + (rx / maxRose) * 48).toFixed(1)},${(60 + (ry / maxRose) * 48).toFixed(1)}`)
                      .join(' ')}
                  />
                ))}
              </svg>
            </div>
          )}

          <button
            className="secondary"
            disabled={!report.tracks.length}
            onClick={() => {
              download(
                'pixelogy-tracks.tsv',
                [
                  `TrackID\tFrames\tTotalDist_${colUnit}\tNetDisp_${colUnit}\tMeanSpeed_${colUnit}_h\tStraightness`,
                  ...report.tracks.map((tr) =>
                    [tr.track_id, tr.points.length, tr.total_distance_um, tr.net_displacement_um, tr.mean_speed_um_per_h, tr.straightness].join('\t'),
                  ),
                ].join('\n'),
              )
            }}
          >
            <Download size={13} /> Export Tracks TSV
          </button>
        </>
      )}
    </div>
  )
}

function SkeletonShollTab({ v }: { v: Session }) {
  const { d, s, ch, setAdvancedOverlay } = v
  const [stepPx, setStepPx] = useState(12)
  const [lightBg, setLightBg] = useState(false)
  const [report, setReport] = useState<SkeletonAnalysisResult | null>(null)
  const [busy, setBusy] = useState(false)

  const effPx = effectivePixelSize(d, s)
  const pxScale = effPx ?? 1.0
  const unit = effPx != null ? 'µm' : 'px'
  const colUnit = effPx != null ? 'um' : 'px'

  useEffect(() => {
    let active = true
    setReport(null)
    setBusy(true)
    const plane = d.planes[s.z]?.[ch] ?? d.planes[0]![0]!
    void runSkeletonShollWasm(plane, d.width, d.height, {
      light_background: lightBg,
      pixel_size_um: pxScale,
      sholl_step_px: stepPx,
    })
      .then((res) => {
        if (active) {
          setReport(res)
          setAdvancedOverlay((prev) => ({ ...prev, skeleton: res }))
        }
      })
      .catch(() => {
        if (active) setReport(null)
      })
      .finally(() => {
        if (active) setBusy(false)
      })
    return () => {
      active = false
      setAdvancedOverlay((prev) => ({ ...prev, skeleton: undefined }))
    }
  }, [d, s.z, s.t, ch, stepPx, lightBg, pxScale, setAdvancedOverlay])

  const maxInter = report?.sholl_profile.reduce((m, b) => Math.max(m, b.intersections), 1) ?? 1

  return (
    <div className="stack">
      <div className="row">
        <small>Zhang–Suen Skeleton &amp; Sholl (WASM)</small>
        {busy && <small className="mono">Computing…</small>}
      </div>
      <Slider name="Sholl ring step (px)" min={4} max={40} value={stepPx} set={setStepPx} />
      <label className="row">
        Background
        <select value={lightBg ? 'light' : 'dark'} onChange={(e) => setLightBg(e.target.value === 'light')}>
          <option value="dark">Dark background (fluorescence)</option>
          <option value="light">Light background (brightfield)</option>
        </select>
      </label>

      {report && (
        <>
          <div className="metrics">
            <div>
              <small>Total length</small>
              <strong>
                {fmt(unit === 'µm' ? report.total_length_um : report.total_length_px, 1)} {unit}
              </strong>
            </div>
            <div>
              <small>Branches / Ends</small>
              <strong>
                {report.branch_points.length} / {report.endpoints.length}
              </strong>
            </div>
            <div>
              <small>Enclosed loops</small>
              <strong>{report.enclosed_loops_count}</strong>
            </div>
            <div>
              <small>Critical radius</small>
              <strong>
                {fmt(report.critical_radius_um, 1)} {unit} ({report.max_intersections}×)
              </strong>
            </div>
          </div>

          {report.sholl_profile.length > 1 && (
            <div className="sholl-chart">
              <div className="row">
                <small>Sholl Intersections vs Radius</small>
                <small className="mono">max {report.max_intersections}</small>
              </div>
              <svg viewBox="0 0 260 76" aria-label="Sholl profile chart" style={{ width: '100%', height: 76 }}>
                <path d="M10 14H250M10 40H250M10 66H250" stroke="var(--rim)" strokeDasharray="2 2" />
                <polyline
                  fill="none"
                  stroke="#0d9488"
                  strokeWidth="1.6"
                  points={report.sholl_profile
                    .map((b, idx) => {
                      const x = 10 + (idx / Math.max(1, report.sholl_profile.length - 1)) * 240
                      const y = 66 - (b.intersections / maxInter) * 52
                      return `${x.toFixed(1)},${y.toFixed(1)}`
                    })
                    .join(' ')}
                />
              </svg>
            </div>
          )}

          <button
            className="secondary"
            onClick={() => {
              download(
                'pixelogy-sholl-profile.tsv',
                [
                  `Radius_px\tRadius_${colUnit}\tIntersections`,
                  ...report.sholl_profile.map((b) => [b.radius_px, b.radius_um, b.intersections].join('\t')),
                ].join('\n'),
              )
            }}
          >
            <Download size={13} /> Export Sholl TSV
          </button>
        </>
      )}
    </div>
  )
}

function CellCycleTab({ v }: { v: Session }) {
  const { d, s, ch } = v
  const [report, setReport] = useState<CellCycleReport | null>(null)
  const [rawData, setRawData] = useState<{ integrated: number[]; areas: number[] } | null>(null)
  const [busy, setBusy] = useState(false)
  const effPx = effectivePixelSize(d, s)
  const pxScale = effPx ?? 1.0

  useEffect(() => {
    let active = true
    setReport(null)
    setRawData(null)
    setBusy(true)
    const plane = d.planes[s.z]?.[ch] ?? d.planes[0]![0]!
    void (async () => {
      try {
        const seg = await runSegmentationWasm(plane, d.width, d.height, {
          pixel_size_um: pxScale,
          watershed: { min_area_px: 10, threshold_method: 'otsu' },
        })
        const cells = await runExtractCellTableWasm({
          nucLabels: seg.nucleiLabels,
          width: d.width,
          height: d.height,
          pixelSizeUm: pxScale,
          channels: [{ name: d.names[ch] ?? 'DAPI', data: plane }],
        })
        const chName = d.names[ch] ?? 'DAPI'
        const integrated = cells.map((c) => c.intensities[chName]?.nucleus.integrated ?? 0)
        const areas = cells.map((c) => c.intensities[chName]?.nucleus.pixel_count ?? 1)
        const cc = await runCellCycleDnaWasm(integrated, areas)
        if (active) {
          setRawData({ integrated, areas })
          setReport(cc)
        }
      } catch {
        if (active) setReport(null)
      } finally {
        if (active) setBusy(false)
      }
    })()
    return () => {
      active = false
    }
  }, [d, s.z, s.t, ch, pxScale])

  const maxBin = report?.hist_counts.reduce((m, c) => Math.max(m, c), 1) ?? 1
  const minEdge = report?.hist_edges[0] ?? 0
  const maxEdge = report?.hist_edges[report.hist_edges.length - 1] ?? 1
  const edgeSpan = Math.max(1e-6, maxEdge - minEdge)

  function exportFcs() {
    if (!report || !rawData) return
    const events: number[] = []
    const phaseIdx: Record<string, number> = { sub_g1: 0, g1: 1, s: 2, g2_m: 3, polyploid: 4 }
    for (let i = 0; i < rawData.integrated.length; i++) {
      events.push(i + 1, rawData.integrated[i]!, rawData.areas[i]!, phaseIdx[report.phases[i] ?? 'g1'] ?? 1)
    }
    const { bytes } = writeFcsBinary({
      fcsVersion: '3.1',
      delimiter: '|',
      parameters: [
        { shortName: 'CellID', displayName: 'CellID' },
        { shortName: 'DNA_Integrated', displayName: 'Integrated DNA Intensity' },
        { shortName: 'NucleusArea_px', displayName: 'Nuclear Area (px)' },
        { shortName: 'PhaseCode', displayName: 'Cell Cycle Phase (0=SubG1,1=G1,2=S,3=G2M,4=Poly)' },
      ],
      events: Float32Array.from(events),
    })
    download('pixelogy-cell-cycle.fcs', new Blob([bytes.slice().buffer]))
    v.u.notify('Exported DNA cell-cycle FlowCyto FCS')
  }

  return (
    <div className="stack">
      <div className="row">
        <small>DNA Content Cell-Cycle (WASM)</small>
        {busy && <small className="mono">Computing…</small>}
      </div>
      {report ? (
        <>
          <div className="sci-chart">
            <div className="row">
              <small>64-Bin Integrated DNA Histogram</small>
              <small className="mono">G2/G1 {fmt(report.g2_g1_ratio, 2)}×</small>
            </div>
            <svg viewBox="0 0 260 80" aria-label="DNA cell cycle histogram" style={{ width: '100%', height: 80 }}>
              {report.hist_counts.map((cnt, bi) => {
                const bw = 240 / Math.max(1, report.hist_counts.length)
                const h = (cnt / maxBin) * 62
                return (
                  <rect
                    key={bi}
                    x={10 + bi * bw}
                    y={68 - h}
                    width={Math.max(1, bw - 0.5)}
                    height={h}
                    fill="var(--text)"
                    opacity="0.72"
                  />
                )
              })}
              {[
                { val: report.g1_peak_intensity, lbl: 'G1', col: '#0d9488' },
                { val: report.g2m_peak_intensity, lbl: 'G2/M', col: '#d97706' },
              ].map(({ val, lbl, col }) => {
                const x = 10 + clamp((val - minEdge) / edgeSpan, 0, 1) * 240
                return (
                  <g key={lbl}>
                    <line x1={x} x2={x} y1={4} y2={68} stroke={col} strokeDasharray="3 2" strokeWidth="1.2" />
                    <text x={x} y={11} fontSize="8" fill={col} textAnchor="middle">
                      {lbl}
                    </text>
                  </g>
                )
              })}
            </svg>
          </div>
          <div className="metrics">
            <div>
              <small>Sub-G1</small>
              <strong>{fmt(report.sub_g1_pct, 1)}%</strong>
            </div>
            <div>
              <small>G1</small>
              <strong>{fmt(report.g1_pct, 1)}%</strong>
            </div>
            <div>
              <small>S phase</small>
              <strong>{fmt(report.s_pct, 1)}%</strong>
            </div>
            <div>
              <small>G2/M</small>
              <strong>{fmt(report.g2_m_pct, 1)}%</strong>
            </div>
            <div>
              <small>Polyploid</small>
              <strong>{fmt(report.polyploid_pct, 1)}%</strong>
            </div>
            <div>
              <small>Micronuclei</small>
              <strong>
                {report.micronucleus_count} / {report.total_nuclei}
              </strong>
            </div>
          </div>
          <button className="secondary" onClick={exportFcs}>
            <Upload size={13} /> Export to FlowCyto (.fcs)
          </button>
        </>
      ) : (
        <small>No nuclei segmented on active channel.</small>
      )}
    </div>
  )
}

function HcsPlateTab({ v }: { v: Session }) {
  const { d, s, ch } = v
  const [importedWells, setImportedWells] = useState<HcsWellInput[] | null>(null)
  const [report, setReport] = useState<HcsPlateReport | null>(null)

  // Derive 8x12 plate measurements from real active image grid when no external CSV is loaded
  const defaultWells = useMemo<HcsWellInput[]>(() => {
    const plane = d.planes[s.z]?.[ch] ?? d.planes[0]![0]!
    const rows = 8
    const cols = 12
    const cw = Math.max(1, Math.floor(d.width / cols))
    const chH = Math.max(1, Math.floor(d.height / rows))
    const out: HcsWellInput[] = []
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        let sum = 0
        let count = 0
        const y0 = r * chH
        const x0 = c * cw
        for (let y = y0; y < Math.min(d.height, y0 + chH); y += 2) {
          for (let x = x0; x < Math.min(d.width, x0 + cw); x += 2) {
            const val = plane[y * d.width + x]!
            if (Number.isFinite(val)) {
              sum += val
              count++
            }
          }
        }
        const mean = count > 0 ? sum / count : 0
        const role = c === 0 ? 'negative_control' : c === 11 ? 'positive_control' : 'sample'
        const well_id = String.fromCharCode(65 + r) + String(c + 1)
        out.push({ well_id, row: r, col: c, role, value: mean })
      }
    }
    return out
  }, [d, s.z, ch])

  const wells = importedWells ?? defaultWells

  useEffect(() => {
    let active = true
    void runHcsPlateQcWasm(wells)
      .then((res) => {
        if (active) setReport(res)
      })
      .catch(() => {
        if (active) setReport(null)
      })
    return () => {
      active = false
    }
  }, [wells])

  function handleCsvUpload(file: File) {
    void file.text().then((text) => {
      const lines = text.trim().split(/\r?\n/)
      const parsed: HcsWellInput[] = []
      for (const line of lines.slice(1)) {
        const parts = line.split(/[,\t]/).map((x) => x.trim())
        if (parts.length < 2) continue
        const wid = parts[0]!.toUpperCase()
        const m = wid.match(/^([A-P])(\d{1,2})$/)
        if (!m) continue
        const row = m[1]!.charCodeAt(0) - 65
        const col = Math.max(0, parseInt(m[2]!, 10) - 1)
        const val = parseFloat(parts[1]!)
        const roleStr = (parts[2] ?? '').toLowerCase()
        const role = roleStr.includes('pos')
          ? 'positive_control'
          : roleStr.includes('neg')
            ? 'negative_control'
            : col === 0
              ? 'negative_control'
              : col === 11
                ? 'positive_control'
                : 'sample'
        if (Number.isFinite(val)) parsed.push({ well_id: wid, row, col, role, value: val })
      }
      if (parsed.length >= 4) {
        setImportedWells(parsed)
        v.u.notify(`Loaded ${parsed.length} HCS wells from ${file.name}`)
      } else {
        v.u.notify('CSV/TSV requires columns: WellID (e.g. A1), Value[, Role]')
      }
    }).catch((err) => {
      v.u.notify('CSV read failed: ' + (err instanceof Error ? err.message : String(err)))
    })
  }

  const minVal = wells.reduce((m, w) => Math.min(m, w.value), Infinity)
  const maxVal = wells.reduce((m, w) => Math.max(m, w.value), -Infinity)
  const span = Math.max(1e-6, maxVal - minVal)

  return (
    <div className="stack">
      <div className="row">
        <small>96-Well HCS Plate QC (WASM)</small>
        <button
          className="secondary"
          onClick={() => {
            const inp = document.createElement('input')
            inp.type = 'file'
            inp.accept = '.csv,.tsv,.txt'
            inp.onchange = () => {
              const f = inp.files?.[0]
              if (f) handleCsvUpload(f)
            }
            inp.click()
          }}
        >
          Import CSV/TSV
        </button>
      </div>

      {!importedWells && (
        <DemoInputBadge label="Single FOV image tiled into an 8x12 grid (import a 96-well CSV/TSV plate table for real assay QC)" />
      )}

      {report && (
        <>
          <div className="hcs-plate">
            <div className="row">
              <small className="mono">A1–H12 · {importedWells ? 'Imported table' : 'Image 8×12 grid'}</small>
              <span
                className={
                  'batch-badge ' +
                  (report.verdict === 'excellent'
                    ? 'batch-badge-pass'
                    : report.verdict === 'marginal'
                      ? 'batch-badge-warn'
                      : 'batch-badge-error')
                }
              >
                {report.verdict.toUpperCase()}
              </span>
            </div>
            <div className="hcs-plate-grid" aria-label="96-well HCS plate heatmap">
              {report.wells.slice(0, 96).map((w) => {
                const norm = clamp((w.value - minVal) / span, 0, 1)
                const bg =
                  w.role === 'positive_control'
                    ? `rgba(13, 148, 136, ${(0.25 + 0.75 * norm).toFixed(2)})`
                    : w.role === 'negative_control'
                      ? `rgba(100, 116, 139, ${(0.25 + 0.75 * norm).toFixed(2)})`
                      : `rgba(217, 119, 6, ${(0.15 + 0.85 * norm).toFixed(2)})`
                return (
                  <div
                    key={w.well_id}
                    className="hcs-well"
                    style={{ background: bg }}
                    title={`${w.well_id} (${w.role}) · val=${fmt(w.value, 2)} · ${fmt(w.pct_activity, 1)}% act · Z=${fmt(w.z_score_vs_neg, 2)}`}
                  />
                )
              })}
            </div>
          </div>

          <div className="metrics">
            <div>
              <small>Z′-factor</small>
              <strong>{fmt(report.z_prime, 3)}</strong>
            </div>
            <div>
              <small>SSMD</small>
              <strong>{fmt(report.ssmd, 2)}</strong>
            </div>
            <div>
              <small>S/B ratio</small>
              <strong>{fmt(report.signal_to_background, 2)}</strong>
            </div>
            <div>
              <small>Controls (+/−)</small>
              <strong>
                {report.positive_count} / {report.negative_count}
              </strong>
            </div>
          </div>
        </>
      )}
    </div>
  )
}

export function AdvancedModes({ v }: { v: Session }) {
  const { d, s, change } = v
  const isLive = d.mode === extraModes[0]
  const isMorph = d.mode === extraModes[1]
  const modeAssays = assaysForMode(d.mode)
  const activeAssay = resolveAssayForMode(d.mode, s.subMode)

  function renderPanel() {
    if (isLive) {
      switch (activeAssay.id) {
        case 'tracking':
          return (
            <>
              <PreprocessingControls v={v} />
              <TrackingTab v={v} />
            </>
          )
        case 'miniscope':
          return <MiniscopeCnmfPanel v={v} />
        case 'beat':
          return <BeatKineticsPanel v={v} />
        case 'arena':
          return <ArenaBehaviorPanel v={v} />
        case 'casa':
          return <CasaMotilityPanel v={v} />
        default:
          return (
            <>
              <PreprocessingControls v={v} />
              <KineticsTab v={v} />
            </>
          )
      }
    }
    if (isMorph) {
      switch (activeAssay.id) {
        case 'cell-cycle':
          return <CellCycleTab v={v} />
        case 'hcs':
          return <HcsPlateTab v={v} />
        case 'vesselness':
          return <FrangiVesselnessPanel v={v} />
        case 'spines':
          return <DendriticSpinesPanel v={v} />
        case 'comet':
          return <CometAssayPanel v={v} />
        case 'em':
          return <EmSuitePanel v={v} />
        case 'plant':
          return <PlantMorphologyPanel v={v} />
        case 'microfluidics':
          return <MicrofluidicsPanel v={v} />
        default:
          return <SkeletonShollTab v={v} />
      }
    }
    // Mode 8: Preclinical 3D & Integrity
    switch (activeAssay.id) {
      case 'ivis':
        return <IvisFluxPanel v={v} />
      case 'microct':
        return <MicroCtTumorPanel v={v} />
      default:
        return <ManuscriptScannerPanel v={v} />
    }
  }

  return (
    <section className="stack">
      <div className="row">
        <h3>{activeAssay.label}</h3>
        <span className="tag">
          <Cpu size={11} />
          Rust WASM
        </span>
      </div>

      <AssaySubPicker
        assays={modeAssays}
        activeId={activeAssay.id}
        onSelect={(id) => change({ subMode: id })}
      />

      <motion.div
        key={activeAssay.id}
        className="stack"
        initial={{ opacity: 0, y: 4 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.16 }}
      >
        {renderPanel()}
      </motion.div>
    </section>
  )
}
