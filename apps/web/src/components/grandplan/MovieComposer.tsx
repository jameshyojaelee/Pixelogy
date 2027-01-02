import { useMemo, useState } from 'react'
import {
  Activity,
  Camera,
  Clock,
  Download,
  Film,
  Layers,
  Pause,
  Play,
  Plus,
  Ruler,
  Trash2,
} from 'lucide-react'
import { clamp, download } from '../../lib/model'
import { Slider } from '../Range'

export type KeyframeEasing = 'linear' | 'ease-in-out' | 'ease-in' | 'ease-out'
export type MovieContainer = 'mp4' | 'webm'
export type MovieCodec = 'h264' | 'av1' | 'vp9'
export type MovieResolutionPreset = '1080p' | '4K' | 'square-1080'

export interface MovieKeyframe {
  id: string
  timeSec: number
  yawDeg: number
  pitchDeg: number
  zoom: number
  zClipMin: number
  zClipMax: number
  channelOpacities: Record<string, number>
  timepoint: number
  easing: KeyframeEasing
}

export interface InterpolatedMoviePose {
  timeSec: number
  yawDeg: number
  pitchDeg: number
  zoom: number
  zClipMin: number
  zClipMax: number
  channelOpacities: Record<string, number>
  timepoint: number
  timepointExact: number
}

export interface MovieOverlayConfig {
  burnInTimestamp: boolean
  timestampFormat: 'HH:MM:SS' | 'min' | 'frame'
  burnInScaleBar: boolean
  scaleBarUm: number
  syncTraceStrip: boolean
}

export interface MovieExportSettings {
  title: string
  durationSec: number
  fps: 24 | 30 | 60
  container: MovieContainer
  codec: MovieCodec
  resolution: MovieResolutionPreset
  bitrateMbps: number
  overlays: MovieOverlayConfig
}

export interface MovieExportSpecV1 {
  schemaVersion: 'pixelogy-movie-spec-v1'
  renderer: 'webgpu-4d-volume'
  title: string
  filename: string
  container: MovieContainer
  codec: MovieCodec
  widthPx: number
  heightPx: number
  fps: number
  durationSec: number
  totalFrames: number
  bitrateMbps: number
  overlays: MovieOverlayConfig
  keyframes: MovieKeyframe[]
}

export interface MovieComposerProps {
  channelNames?: readonly string[]
  maxTimepoint?: number
  initialKeyframes?: readonly MovieKeyframe[]
  initialDurationSec?: number
  onPoseChange?: (pose: InterpolatedMoviePose) => void
  onExportSpec?: (spec: MovieExportSpecV1) => void
}

const RESOLUTION_DIMENSIONS: Record<MovieResolutionPreset, { widthPx: number; heightPx: number }> = {
  '1080p': { widthPx: 1920, heightPx: 1080 },
  '4K': { widthPx: 3840, heightPx: 2160 },
  'square-1080': { widthPx: 1080, heightPx: 1080 },
}

export function applyEasing(t: number, easing: KeyframeEasing): number {
  const u = clamp(Number.isFinite(t) ? t : 0, 0, 1)
  if (easing === 'linear') return u
  if (easing === 'ease-in') return u * u * u
  if (easing === 'ease-out') return 1 - Math.pow(1 - u, 3)
  // Smooth cubic ease-in-out
  return u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2
}

/** Shortest-arc angular interpolation in degrees, normalized to [0, 360). */
export function interpolateAngleDeg(aDeg: number, bDeg: number, t: number): number {
  const delta = ((((bDeg - aDeg) % 360) + 540) % 360) - 180
  const raw = aDeg + delta * t
  return ((raw % 360) + 360) % 360
}

export function interpolateKeyframes(
  keyframes: readonly MovieKeyframe[],
  timeSec: number,
): InterpolatedMoviePose {
  if (keyframes.length === 0) {
    return {
      timeSec: Math.max(0, timeSec),
      yawDeg: 0,
      pitchDeg: 0,
      zoom: 1,
      zClipMin: 0,
      zClipMax: 1,
      channelOpacities: {},
      timepoint: 0,
      timepointExact: 0,
    }
  }

  const sorted = [...keyframes].sort((a, b) => a.timeSec - b.timeSec)
  const first = sorted[0]!
  const last = sorted[sorted.length - 1]!

  if (sorted.length === 1 || timeSec <= first.timeSec) {
    return {
      timeSec,
      yawDeg: ((first.yawDeg % 360) + 360) % 360,
      pitchDeg: first.pitchDeg,
      zoom: first.zoom,
      zClipMin: clamp(first.zClipMin, 0, 1),
      zClipMax: clamp(Math.max(first.zClipMin, first.zClipMax), 0, 1),
      channelOpacities: { ...first.channelOpacities },
      timepoint: Math.round(first.timepoint),
      timepointExact: first.timepoint,
    }
  }

  if (timeSec >= last.timeSec) {
    return {
      timeSec,
      yawDeg: ((last.yawDeg % 360) + 360) % 360,
      pitchDeg: last.pitchDeg,
      zoom: last.zoom,
      zClipMin: clamp(last.zClipMin, 0, 1),
      zClipMax: clamp(Math.max(last.zClipMin, last.zClipMax), 0, 1),
      channelOpacities: { ...last.channelOpacities },
      timepoint: Math.round(last.timepoint),
      timepointExact: last.timepoint,
    }
  }

  let k0 = first
  let k1 = last
  for (let i = 0; i < sorted.length - 1; i++) {
    const a = sorted[i]!
    const b = sorted[i + 1]!
    if (timeSec >= a.timeSec && timeSec <= b.timeSec) {
      k0 = a
      k1 = b
      break
    }
  }

  const span = Math.max(1e-9, k1.timeSec - k0.timeSec)
  const rawT = clamp((timeSec - k0.timeSec) / span, 0, 1)
  const u = applyEasing(rawT, k0.easing)

  const lerp = (a: number, b: number) => a + (b - a) * u
  const chKeys = new Set([...Object.keys(k0.channelOpacities), ...Object.keys(k1.channelOpacities)])
  const channelOpacities: Record<string, number> = {}
  for (const ch of chKeys) {
    const v0 = k0.channelOpacities[ch] ?? 1
    const v1 = k1.channelOpacities[ch] ?? 1
    channelOpacities[ch] = Number(clamp(lerp(v0, v1), 0, 1).toFixed(4))
  }

  const zMin = clamp(lerp(k0.zClipMin, k1.zClipMin), 0, 1)
  const zMax = clamp(Math.max(zMin, lerp(k0.zClipMax, k1.zClipMax)), 0, 1)
  const tpExact = lerp(k0.timepoint, k1.timepoint)

  return {
    timeSec,
    yawDeg: Number(interpolateAngleDeg(k0.yawDeg, k1.yawDeg, u).toFixed(3)),
    pitchDeg: Number(lerp(k0.pitchDeg, k1.pitchDeg).toFixed(3)),
    zoom: Number(lerp(k0.zoom, k1.zoom).toFixed(4)),
    zClipMin: Number(zMin.toFixed(4)),
    zClipMax: Number(zMax.toFixed(4)),
    channelOpacities,
    timepoint: Math.round(tpExact),
    timepointExact: Number(tpExact.toFixed(3)),
  }
}

export function buildMovieExportSpec(
  settings: MovieExportSettings,
  keyframes: readonly MovieKeyframe[],
): MovieExportSpecV1 {
  const dims = RESOLUTION_DIMENSIONS[settings.resolution]
  const sortedKeyframes = [...keyframes].sort((a, b) => a.timeSec - b.timeSec)
  const durationSec = Math.max(0.5, settings.durationSec)
  const slug =
    settings.title
      .toLowerCase()
      .replace(/[^a-z0-9_-]+/g, '_')
      .replace(/^_+|_+$/g, '') || 'pixelogy_4d_movie'
  return {
    schemaVersion: 'pixelogy-movie-spec-v1',
    renderer: 'webgpu-4d-volume',
    title: settings.title,
    filename: `${slug}.${settings.container}`,
    container: settings.container,
    codec: settings.codec,
    widthPx: dims.widthPx,
    heightPx: dims.heightPx,
    fps: settings.fps,
    durationSec,
    totalFrames: Math.max(1, Math.round(durationSec * settings.fps)),
    bitrateMbps: clamp(settings.bitrateMbps, 2, 120),
    overlays: { ...settings.overlays },
    keyframes: sortedKeyframes,
  }
}

const DEFAULT_CHANNELS = ['DAPI', 'GFP', 'mCherry'] as const

export const DEFAULT_MOVIE_KEYFRAMES: readonly MovieKeyframe[] = [
  {
    id: 'kf_0',
    timeSec: 0,
    yawDeg: 0,
    pitchDeg: 18,
    zoom: 1.0,
    zClipMin: 0.0,
    zClipMax: 1.0,
    channelOpacities: { DAPI: 1.0, GFP: 0.85, mCherry: 0.2 },
    timepoint: 0,
    easing: 'ease-in-out',
  },
  {
    id: 'kf_1',
    timeSec: 4,
    yawDeg: 90,
    pitchDeg: 32,
    zoom: 1.65,
    zClipMin: 0.15,
    zClipMax: 0.85,
    channelOpacities: { DAPI: 0.6, GFP: 1.0, mCherry: 1.0 },
    timepoint: 18,
    easing: 'ease-in-out',
  },
  {
    id: 'kf_2',
    timeSec: 8,
    yawDeg: 180,
    pitchDeg: 12,
    zoom: 1.15,
    zClipMin: 0.0,
    zClipMax: 1.0,
    channelOpacities: { DAPI: 1.0, GFP: 1.0, mCherry: 0.9 },
    timepoint: 40,
    easing: 'linear',
  },
] as const

export function MovieComposer({
  channelNames = DEFAULT_CHANNELS,
  maxTimepoint = 40,
  initialKeyframes = DEFAULT_MOVIE_KEYFRAMES,
  initialDurationSec = 8,
  onPoseChange,
  onExportSpec,
}: MovieComposerProps) {
  const [keyframes, setKeyframes] = useState<MovieKeyframe[]>(() =>
    initialKeyframes.map((k) => ({ ...k, channelOpacities: { ...k.channelOpacities } })),
  )
  const [selectedKfId, setSelectedKfId] = useState<string>(initialKeyframes[0]?.id ?? '')
  const [playheadSec, setPlayheadSec] = useState<number>(0)
  const [isPlaying, setIsPlaying] = useState<boolean>(false)
  const [settings, setSettings] = useState<MovieExportSettings>({
    title: 'Mitosis_4D_Flythrough',
    durationSec: initialDurationSec,
    fps: 30,
    container: 'mp4',
    codec: 'h264',
    resolution: '1080p',
    bitrateMbps: 24,
    overlays: {
      burnInTimestamp: true,
      timestampFormat: 'HH:MM:SS',
      burnInScaleBar: true,
      scaleBarUm: 20,
      syncTraceStrip: true,
    },
  })

  const sortedKeyframes = useMemo(
    () => [...keyframes].sort((a, b) => a.timeSec - b.timeSec),
    [keyframes],
  )
  const activePose = useMemo(
    () => interpolateKeyframes(sortedKeyframes, playheadSec),
    [sortedKeyframes, playheadSec],
  )
  const selectedKf = useMemo(
    () => keyframes.find((k) => k.id === selectedKfId) ?? sortedKeyframes[0] ?? null,
    [keyframes, sortedKeyframes, selectedKfId],
  )
  const exportSpec = useMemo(
    () => buildMovieExportSpec(settings, sortedKeyframes),
    [settings, sortedKeyframes],
  )

  function handleScrub(sec: number) {
    const clamped = clamp(Number(sec.toFixed(2)), 0, settings.durationSec)
    setPlayheadSec(clamped)
    onPoseChange?.(interpolateKeyframes(sortedKeyframes, clamped))
  }

  function updateSelectedKf(patch: Partial<MovieKeyframe>) {
    if (!selectedKf) return
    setKeyframes((prev) =>
      prev.map((k) => (k.id === selectedKf.id ? { ...k, ...patch } : k)),
    )
  }

  function updateChannelOpacity(ch: string, opacity: number) {
    if (!selectedKf) return
    updateSelectedKf({
      channelOpacities: {
        ...selectedKf.channelOpacities,
        [ch]: clamp(opacity, 0, 1),
      },
    })
  }

  function addKeyframeAtPlayhead() {
    const id = `kf_${Date.now().toString(36)}_${keyframes.length}`
    const kf: MovieKeyframe = {
      id,
      timeSec: Number(playheadSec.toFixed(2)),
      yawDeg: activePose.yawDeg,
      pitchDeg: activePose.pitchDeg,
      zoom: activePose.zoom,
      zClipMin: activePose.zClipMin,
      zClipMax: activePose.zClipMax,
      channelOpacities: { ...activePose.channelOpacities },
      timepoint: activePose.timepoint,
      easing: 'ease-in-out',
    }
    setKeyframes((prev) => [...prev, kf])
    setSelectedKfId(id)
  }

  function deleteSelectedKeyframe() {
    if (!selectedKf || keyframes.length <= 1) return
    const next = keyframes.filter((k) => k.id !== selectedKf.id)
    setKeyframes(next)
    setSelectedKfId(next[0]?.id ?? '')
  }

  function handleExport() {
    onExportSpec?.(exportSpec)
    download(`${exportSpec.filename}.spec.json`, JSON.stringify(exportSpec, null, 2))
  }

  return (
    <section
      className="card stack"
      data-testid="grandplan-movie-composer"
      aria-label="4D and 3D WebGPU Movie Composer"
      style={{ gap: 10 }}
    >
      {/* Header */}
      <div className="row" style={{ flexWrap: 'wrap', gap: 6 }}>
        <div className="row" style={{ gap: 6 }}>
          <Film size={14} />
          <strong style={{ fontSize: 13 }}>4D / 3D WebGPU Movie Composer</strong>
        </div>
        <div className="row" style={{ gap: 5 }}>
          <span className="tag">{keyframes.length} keyframes</span>
          <span className="mono" style={{ fontSize: 11, color: 'var(--sub)' }}>
            {exportSpec.widthPx}×{exportSpec.heightPx} · {exportSpec.fps}fps · {exportSpec.totalFrames}f
          </span>
        </div>
      </div>

      {/* Keyframe Timeline Strip */}
      <div
        className="stack"
        data-testid="movie-timeline"
        style={{
          gap: 6,
          padding: 9,
          borderRadius: 5,
          background: 'var(--well)',
          border: '1px solid var(--line)',
        }}
      >
        <div className="row" style={{ gap: 6 }}>
          <button
            type="button"
            className={isPlaying ? 'primary' : 'secondary'}
            aria-label={isPlaying ? 'Pause movie preview' : 'Play movie preview'}
            onClick={() => setIsPlaying((p) => !p)}
          >
            {isPlaying ? <Pause size={12} /> : <Play size={12} />}
            {isPlaying ? 'Pause' : 'Preview'}
          </button>
          <span className="mono" style={{ fontSize: 11 }}>
            {playheadSec.toFixed(2)}s / {settings.durationSec.toFixed(1)}s
          </span>
          <div className="grow" />
          <button
            type="button"
            className="secondary"
            data-testid="add-keyframe-btn"
            onClick={addKeyframeAtPlayhead}
          >
            <Plus size={12} /> Keyframe
          </button>
          <button
            type="button"
            className="secondary"
            disabled={keyframes.length <= 1}
            onClick={deleteSelectedKeyframe}
          >
            <Trash2 size={12} />
          </button>
        </div>

        {/* Visual Timeline Track */}
        <div
          style={{
            position: 'relative',
            height: 28,
            borderRadius: 4,
            background: 'var(--panel)',
            border: '1px solid var(--line)',
          }}
        >
          {/* Playhead line */}
          <div
            style={{
              position: 'absolute',
              left: `${(clamp(playheadSec, 0, settings.durationSec) / Math.max(0.1, settings.durationSec)) * 100}%`,
              top: 0,
              bottom: 0,
              width: 2,
              background: 'var(--amber)',
              pointerEvents: 'none',
            }}
          />
          {sortedKeyframes.map((kf) => {
            const leftPct = (clamp(kf.timeSec, 0, settings.durationSec) / Math.max(0.1, settings.durationSec)) * 100
            const isSel = kf.id === selectedKf?.id
            return (
              <button
                key={kf.id}
                type="button"
                title={`Keyframe at ${kf.timeSec}s (yaw ${kf.yawDeg}°, t=${kf.timepoint})`}
                aria-label={`Select keyframe at ${kf.timeSec} seconds`}
                onClick={() => {
                  setSelectedKfId(kf.id)
                  handleScrub(kf.timeSec)
                }}
                style={{
                  position: 'absolute',
                  left: `calc(${leftPct}% - 7px)`,
                  top: 6,
                  width: 14,
                  height: 14,
                  padding: 0,
                  borderRadius: 2,
                  transform: 'rotate(45deg)',
                  background: isSel ? 'var(--focus)' : 'var(--primary)',
                  border: '1px solid var(--ink)',
                }}
              />
            )
          })}
        </div>

        <Slider
          name="Playhead (s)"
          min={0}
          max={settings.durationSec}
          step={0.1}
          value={playheadSec}
          set={handleScrub}
        />

        {/* Live Interpolated Readout */}
        <div className="metrics" data-testid="movie-pose-readout" style={{ marginTop: 2 }}>
          <div>
            <small>Camera (Yaw / Pitch)</small>
            <strong>
              {activePose.yawDeg.toFixed(1)}° / {activePose.pitchDeg.toFixed(1)}°
            </strong>
          </div>
          <div>
            <small>Zoom / 4D Frame</small>
            <strong>
              {activePose.zoom.toFixed(2)}× · t={activePose.timepoint}
            </strong>
          </div>
          <div>
            <small>Z-Clip Planes</small>
            <strong>
              {Math.round(activePose.zClipMin * 100)}%–{Math.round(activePose.zClipMax * 100)}%
            </strong>
          </div>
          <div>
            <small>Active Channels</small>
            <strong>
              {Object.values(activePose.channelOpacities).filter((v) => v > 0.05).length}/{channelNames.length}
            </strong>
          </div>
        </div>
      </div>

      {/* Selected Keyframe Inspector */}
      {selectedKf && (
        <div
          className="card stack"
          data-testid="movie-keyframe-inspector"
          style={{ gap: 7, padding: 10, background: 'var(--panel)' }}
        >
          <div className="row">
            <strong style={{ fontSize: 12 }}>
              <Camera size={12} style={{ display: 'inline', verticalAlign: '-2px', marginRight: 5 }} />
              Keyframe @ {selectedKf.timeSec.toFixed(1)}s
            </strong>
            <select
              aria-label="Keyframe easing curve"
              value={selectedKf.easing}
              onChange={(e) => updateSelectedKf({ easing: e.target.value as KeyframeEasing })}
            >
              <option value="linear">Linear</option>
              <option value="ease-in-out">Ease In-Out</option>
              <option value="ease-in">Ease In</option>
              <option value="ease-out">Ease Out</option>
            </select>
          </div>

          <Slider
            name="Yaw (°)"
            min={0}
            max={360}
            step={1}
            value={selectedKf.yawDeg}
            set={(v) => updateSelectedKf({ yawDeg: v })}
          />
          <Slider
            name="Pitch (°)"
            min={-85}
            max={85}
            step={1}
            value={selectedKf.pitchDeg}
            set={(v) => updateSelectedKf({ pitchDeg: v })}
          />
          <Slider
            name="Zoom (×)"
            min={0.5}
            max={4.0}
            step={0.05}
            value={selectedKf.zoom}
            set={(v) => updateSelectedKf({ zoom: v })}
          />
          <Slider
            name="4D Timepoint"
            min={0}
            max={maxTimepoint}
            step={1}
            value={selectedKf.timepoint}
            set={(v) => updateSelectedKf({ timepoint: Math.round(v) })}
          />

          <div className="row" style={{ gap: 8 }}>
            <div className="grow">
              <Slider
                name="Z-Clip Min"
                min={0}
                max={0.95}
                step={0.01}
                value={selectedKf.zClipMin}
                set={(v) =>
                  updateSelectedKf({
                    zClipMin: Math.min(v, selectedKf.zClipMax - 0.02),
                  })
                }
              />
            </div>
            <div className="grow">
              <Slider
                name="Z-Clip Max"
                min={0.05}
                max={1.0}
                step={0.01}
                value={selectedKf.zClipMax}
                set={(v) =>
                  updateSelectedKf({
                    zClipMax: Math.max(v, selectedKf.zClipMin + 0.02),
                  })
                }
              />
            </div>
          </div>

          {/* Channel Fade Sliders */}
          <div className="stack" style={{ gap: 4 }}>
            <small style={{ color: 'var(--sub)' }}>
              <Layers size={11} style={{ display: 'inline', verticalAlign: '-2px', marginRight: 4 }} />
              Channel Fade Opacity
            </small>
            {channelNames.map((ch) => (
              <Slider
                key={ch}
                name={ch}
                min={0}
                max={1}
                step={0.05}
                value={selectedKf.channelOpacities[ch] ?? 1}
                set={(v) => updateChannelOpacity(ch, v)}
              />
            ))}
          </div>
        </div>
      )}

      {/* Burn-In & Synchronized Trace Toggles */}
      <div
        className="card stack"
        data-testid="movie-overlay-toggles"
        style={{ gap: 6, padding: 9, background: 'var(--well)' }}
      >
        <strong style={{ fontSize: 11.5 }}>Burn-In Overlays &amp; Synchronized Trace Strip</strong>
        <label className="row" style={{ fontSize: 11.5, cursor: 'pointer' }}>
          <span className="row" style={{ gap: 5 }}>
            <Clock size={12} /> Dynamic Timestamp Burn-In ({settings.overlays.timestampFormat})
          </span>
          <input
            type="checkbox"
            checked={settings.overlays.burnInTimestamp}
            onChange={(e) =>
              setSettings((s) => ({
                ...s,
                overlays: { ...s.overlays, burnInTimestamp: e.target.checked },
              }))
            }
          />
        </label>
        <label className="row" style={{ fontSize: 11.5, cursor: 'pointer' }}>
          <span className="row" style={{ gap: 5 }}>
            <Ruler size={12} /> Dynamic Scale-Bar Burn-In ({settings.overlays.scaleBarUm} µm)
          </span>
          <input
            type="checkbox"
            checked={settings.overlays.burnInScaleBar}
            onChange={(e) =>
              setSettings((s) => ({
                ...s,
                overlays: { ...s.overlays, burnInScaleBar: e.target.checked },
              }))
            }
          />
        </label>
        <label className="row" style={{ fontSize: 11.5, cursor: 'pointer' }}>
          <span className="row" style={{ gap: 5 }}>
            <Activity size={12} /> Synchronized Single-Cell Trace Strip
          </span>
          <input
            type="checkbox"
            checked={settings.overlays.syncTraceStrip}
            onChange={(e) =>
              setSettings((s) => ({
                ...s,
                overlays: { ...s.overlays, syncTraceStrip: e.target.checked },
              }))
            }
          />
        </label>
      </div>

      {/* MP4 / WebM Export Spec Builder */}
      <div className="stack" style={{ gap: 7 }} data-testid="movie-export-builder">
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', gap: 6 }}>
          <select
            aria-label="Export container"
            value={settings.container}
            onChange={(e) => {
              const container = e.target.value as MovieContainer
              setSettings((s) => ({
                ...s,
                container,
                codec: container === 'webm' && s.codec === 'h264' ? 'vp9' : s.codec,
              }))
            }}
          >
            <option value="mp4">MP4</option>
            <option value="webm">WebM</option>
          </select>
          <select
            aria-label="Export codec"
            value={settings.codec}
            onChange={(e) => setSettings((s) => ({ ...s, codec: e.target.value as MovieCodec }))}
          >
            <option value="h264">H.264</option>
            <option value="av1">AV1</option>
            <option value="vp9">VP9</option>
          </select>
          <select
            aria-label="Export resolution"
            value={settings.resolution}
            onChange={(e) =>
              setSettings((s) => ({ ...s, resolution: e.target.value as MovieResolutionPreset }))
            }
          >
            <option value="1080p">1080p</option>
            <option value="4K">4K UHD</option>
            <option value="square-1080">1080×1080</option>
          </select>
        </div>
        <div className="row" style={{ gap: 6 }}>
          <small className="mono grow" style={{ color: 'var(--muted)' }}>
            {exportSpec.filename} · {exportSpec.bitrateMbps} Mbps · {exportSpec.codec.toUpperCase()}
          </small>
          <button
            type="button"
            className="primary"
            data-testid="export-movie-spec-btn"
            onClick={handleExport}
          >
            <Download size={12} /> Export {settings.container.toUpperCase()} Spec
          </button>
        </div>
      </div>
    </section>
  )
}
