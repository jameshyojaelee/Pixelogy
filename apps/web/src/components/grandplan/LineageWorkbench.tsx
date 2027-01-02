import { useMemo, useState } from 'react'
import {
  Activity,
  AlertTriangle,
  GitBranch,
  Link2,
  Scissors,
  Undo2,
  Unlink,
} from 'lucide-react'
import { clamp } from '../../lib/model'
import { Slider } from '../Range'

export interface TrackTimepointSample {
  frame: number
  channels: Record<string, number>
}

export interface LineageTrack {
  trackId: string
  parentId: string | null
  startFrame: number
  endFrame: number
  label?: string
  samples: TrackTimepointSample[]
}

export interface LineageLayoutNode {
  trackId: string
  parentId: string | null
  generation: number
  color: string
  xStart: number
  xEnd: number
  y: number
  startFrame: number
  endFrame: number
}

export interface LineageLayoutEdge {
  fromTrackId: string
  toTrackId: string
  xParentEnd: number
  yParent: number
  xChildStart: number
  yChild: number
  color: string
}

export interface MitosisMarker {
  parentTrackId: string
  daughterIds: string[]
  frame: number
  x: number
  y: number
}

export interface LineageTreeLayout {
  nodes: LineageLayoutNode[]
  edges: LineageLayoutEdge[]
  mitosisMarkers: MitosisMarker[]
  maxFrame: number
  maxGeneration: number
}

export interface LineageWorkbenchProps {
  initialTracks?: readonly LineageTrack[]
  channelNames?: readonly string[]
  frameIntervalMin?: number
  activeFrame?: number
  onSelectTrack?: (trackId: string, frame: number) => void
  onTracksChange?: (tracks: LineageTrack[]) => void
  onFrameChange?: (frame: number) => void
}

/** Okabe-Ito colorblind-safe generation palette */
export const GENERATION_COLORS = ['#0072B2', '#009E73', '#E69F00', '#CC79A7', '#56B4E9', '#D55E00'] as const

const CHANNEL_TRACE_COLORS = ['#38bdf8', '#53c69d', '#edb664', '#f472b6'] as const

export function computeTrackGeneration(
  trackId: string,
  byId: ReadonlyMap<string, LineageTrack>,
  visited = new Set<string>(),
): number {
  const track = byId.get(trackId)
  if (!track || !track.parentId || !byId.has(track.parentId)) return 0
  if (visited.has(trackId)) return 0
  visited.add(trackId)
  return 1 + computeTrackGeneration(track.parentId, byId, visited)
}

export function layoutLineageTree(
  tracks: readonly LineageTrack[],
  width = 460,
  height = 200,
  padding = { left: 26, right: 20, top: 18, bottom: 22 },
): LineageTreeLayout {
  if (tracks.length === 0) {
    return { nodes: [], edges: [], mitosisMarkers: [], maxFrame: 1, maxGeneration: 0 }
  }

  const byId = new Map<string, LineageTrack>()
  const childrenMap = new Map<string, LineageTrack[]>()
  for (const t of tracks) {
    byId.set(t.trackId, t)
    childrenMap.set(t.trackId, [])
  }
  const roots: LineageTrack[] = []
  for (const t of tracks) {
    if (t.parentId && byId.has(t.parentId) && t.parentId !== t.trackId) {
      childrenMap.get(t.parentId)!.push(t)
    } else {
      roots.push(t)
    }
  }
  const sortTracks = (arr: LineageTrack[]) =>
    arr.sort((a, b) => a.startFrame - b.startFrame || a.trackId.localeCompare(b.trackId))
  sortTracks(roots)
  for (const kids of childrenMap.values()) sortTracks(kids)

  let maxFrame = 1
  for (const t of tracks) {
    if (t.endFrame > maxFrame) maxFrame = t.endFrame
  }

  const usableW = Math.max(40, width - padding.left - padding.right)
  const usableH = Math.max(40, height - padding.top - padding.bottom)
  const frameToX = (f: number) => padding.left + (clamp(f, 0, maxFrame) / Math.max(1, maxFrame)) * usableW

  // Assign deterministic Y coordinates by DFS leaf indexing (internal nodes placed at midpoint of children)
  const ySlot = new Map<string, number>()
  const seen = new Set<string>()
  let nextLeafSlot = 0

  function assignSlots(track: LineageTrack): number {
    if (seen.has(track.trackId)) return ySlot.get(track.trackId) ?? 0
    seen.add(track.trackId)
    const kids = (childrenMap.get(track.trackId) ?? []).filter((k) => !seen.has(k.trackId))
    if (kids.length === 0) {
      const slot = nextLeafSlot++
      ySlot.set(track.trackId, slot)
      return slot
    }
    const childSlots = kids.map((k) => assignSlots(k))
    const mid = (Math.min(...childSlots) + Math.max(...childSlots)) / 2
    ySlot.set(track.trackId, mid)
    return mid
  }

  for (const r of roots) assignSlots(r)
  for (const t of tracks) {
    if (!ySlot.has(t.trackId)) assignSlots(t)
  }

  const denom = Math.max(1, nextLeafSlot - 1)
  const slotToY = (slot: number) =>
    nextLeafSlot <= 1 ? padding.top + usableH / 2 : padding.top + (slot / denom) * usableH

  const nodes: LineageLayoutNode[] = []
  const nodeById = new Map<string, LineageLayoutNode>()
  let maxGeneration = 0

  for (const t of tracks) {
    const generation = computeTrackGeneration(t.trackId, byId)
    if (generation > maxGeneration) maxGeneration = generation
    const color = GENERATION_COLORS[generation % GENERATION_COLORS.length]!
    const node: LineageLayoutNode = {
      trackId: t.trackId,
      parentId: t.parentId,
      generation,
      color,
      xStart: frameToX(t.startFrame),
      xEnd: frameToX(t.endFrame),
      y: slotToY(ySlot.get(t.trackId) ?? 0),
      startFrame: t.startFrame,
      endFrame: t.endFrame,
    }
    nodes.push(node)
    nodeById.set(t.trackId, node)
  }

  const edges: LineageLayoutEdge[] = []
  const mitosisMarkers: MitosisMarker[] = []

  for (const t of tracks) {
    const kids = childrenMap.get(t.trackId) ?? []
    const parentNode = nodeById.get(t.trackId)
    if (!parentNode || kids.length === 0) continue

    for (const kid of kids) {
      const childNode = nodeById.get(kid.trackId)
      if (!childNode) continue
      edges.push({
        fromTrackId: t.trackId,
        toTrackId: kid.trackId,
        xParentEnd: parentNode.xEnd,
        yParent: parentNode.y,
        xChildStart: childNode.xStart,
        yChild: childNode.y,
        color: childNode.color,
      })
    }

    if (kids.length >= 2) {
      mitosisMarkers.push({
        parentTrackId: t.trackId,
        daughterIds: kids.map((k) => k.trackId),
        frame: t.endFrame,
        x: parentNode.xEnd,
        y: parentNode.y,
      })
    }
  }

  return { nodes, edges, mitosisMarkers, maxFrame, maxGeneration }
}

export function cutTrackAtFrame(
  tracks: readonly LineageTrack[],
  trackId: string,
  cutFrame: number,
): { tracks: LineageTrack[]; newTrackId: string | null; error?: string } {
  const target = tracks.find((t) => t.trackId === trackId)
  if (!target) return { tracks: [...tracks], newTrackId: null, error: `Track '${trackId}' not found.` }
  if (cutFrame <= target.startFrame || cutFrame > target.endFrame) {
    return {
      tracks: [...tracks],
      newTrackId: null,
      error: `Cut frame ${cutFrame} must lie strictly inside (${target.startFrame}, ${target.endFrame}].`,
    }
  }

  let suffix = 1
  const existingIds = new Set(tracks.map((t) => t.trackId))
  let newTrackId = `${trackId}_cut${suffix}`
  while (existingIds.has(newTrackId)) {
    suffix++
    newTrackId = `${trackId}_cut${suffix}`
  }

  const headSamples = target.samples.filter((s) => s.frame < cutFrame)
  const tailSamples = target.samples.filter((s) => s.frame >= cutFrame)

  const headTrack: LineageTrack = {
    ...target,
    endFrame: cutFrame - 1,
    samples: headSamples,
  }
  const tailTrack: LineageTrack = {
    trackId: newTrackId,
    parentId: null,
    startFrame: cutFrame,
    endFrame: target.endFrame,
    label: `${target.label ?? target.trackId} (post-cut)`,
    samples: tailSamples,
  }

  const next = tracks.flatMap((t) => {
    if (t.trackId === trackId) return [headTrack, tailTrack]
    if (t.parentId === trackId) return [{ ...t, parentId: newTrackId }]
    return [t]
  })
  return { tracks: next, newTrackId }
}

export function joinTracks(
  tracks: readonly LineageTrack[],
  firstTrackId: string,
  secondTrackId: string,
): { tracks: LineageTrack[]; mergedId: string | null; error?: string } {
  if (firstTrackId === secondTrackId) {
    return { tracks: [...tracks], mergedId: null, error: 'Cannot join a track with itself.' }
  }
  const a = tracks.find((t) => t.trackId === firstTrackId)
  const b = tracks.find((t) => t.trackId === secondTrackId)
  if (!a || !b) {
    return { tracks: [...tracks], mergedId: null, error: 'Both tracks must exist to join.' }
  }
  const [earlier, later] = a.startFrame <= b.startFrame ? [a, b] : [b, a]
  if (later.startFrame <= earlier.endFrame) {
    return {
      tracks: [...tracks],
      mergedId: null,
      error: `Tracks '${earlier.trackId}' and '${later.trackId}' overlap temporally.`,
    }
  }

  const mergedSamples = [...earlier.samples, ...later.samples].sort((x, y) => x.frame - y.frame)
  const merged: LineageTrack = {
    ...earlier,
    endFrame: later.endFrame,
    samples: mergedSamples,
  }

  const next = tracks
    .filter((t) => t.trackId !== later.trackId)
    .map((t) => {
      if (t.trackId === earlier.trackId) return merged
      if (t.parentId === later.trackId) return { ...t, parentId: earlier.trackId }
      return t
    })
  return { tracks: next, mergedId: earlier.trackId }
}

export function reparentTrack(
  tracks: readonly LineageTrack[],
  childTrackId: string,
  newParentId: string | null,
): { tracks: LineageTrack[]; error?: string } {
  const byId = new Map(tracks.map((t) => [t.trackId, t]))
  const child = byId.get(childTrackId)
  if (!child) return { tracks: [...tracks], error: `Track '${childTrackId}' not found.` }

  if (newParentId === null) {
    return {
      tracks: tracks.map((t) => (t.trackId === childTrackId ? { ...t, parentId: null } : t)),
    }
  }

  if (newParentId === childTrackId) {
    return { tracks: [...tracks], error: 'A track cannot be its own parent.' }
  }
  const parent = byId.get(newParentId)
  if (!parent) return { tracks: [...tracks], error: `Parent track '${newParentId}' not found.` }

  if (parent.endFrame > child.startFrame) {
    return {
      tracks: [...tracks],
      error: `Parent '${newParentId}' ends at frame ${parent.endFrame} after child starts at ${child.startFrame}.`,
    }
  }

  // Cycle check: walk ancestors of newParentId
  let cursor: string | null = newParentId
  const seen = new Set<string>()
  while (cursor) {
    if (cursor === childTrackId) {
      return { tracks: [...tracks], error: 'Reparenting would introduce a lineage cycle.' }
    }
    if (seen.has(cursor)) break
    seen.add(cursor)
    cursor = byId.get(cursor)?.parentId ?? null
  }

  return {
    tracks: tracks.map((t) => (t.trackId === childTrackId ? { ...t, parentId: newParentId } : t)),
  }
}

export function buildDefaultLineageTracks(): LineageTrack[] {
  const mkSamples = (
    start: number,
    end: number,
    phase: number,
    erkBias: number,
  ): TrackTimepointSample[] => {
    const out: TrackTimepointSample[] = []
    for (let f = start; f <= end; f++) {
      out.push({
        frame: f,
        channels: {
          'H2B-mCherry': Number((120 + 18 * Math.sin(f * 0.25 + phase)).toFixed(2)),
          'ERK-KTR': Number((0.95 + erkBias + 0.32 * Math.cos(f * 0.22 + phase)).toFixed(3)),
          'FUCCI-Geminin': Number((Math.max(0.05, ((f - start) / Math.max(1, end - start)) * 1.4)).toFixed(3)),
        },
      })
    }
    return out
  }

  return [
    { trackId: 'T1', parentId: null, startFrame: 0, endFrame: 12, label: 'Founder #1', samples: mkSamples(0, 12, 0.0, 0.1) },
    { trackId: 'T1a', parentId: 'T1', startFrame: 13, endFrame: 26, label: 'Daughter 1a', samples: mkSamples(13, 26, 0.8, 0.25) },
    { trackId: 'T1b', parentId: 'T1', startFrame: 13, endFrame: 36, label: 'Daughter 1b', samples: mkSamples(13, 36, 1.5, -0.05) },
    { trackId: 'T1a1', parentId: 'T1a', startFrame: 27, endFrame: 40, label: 'Granddaughter 1a1', samples: mkSamples(27, 40, 2.2, 0.35) },
    { trackId: 'T1a2', parentId: 'T1a', startFrame: 27, endFrame: 40, label: 'Granddaughter 1a2', samples: mkSamples(27, 40, 2.9, 0.15) },
    { trackId: 'T2', parentId: null, startFrame: 4, endFrame: 34, label: 'Founder #2', samples: mkSamples(4, 34, 3.6, -0.1) },
  ]
}

const DEFAULT_LINEAGE_TRACKS = buildDefaultLineageTracks()
const DEFAULT_CHANNELS = ['H2B-mCherry', 'ERK-KTR', 'FUCCI-Geminin'] as const

export function LineageWorkbench({
  initialTracks = DEFAULT_LINEAGE_TRACKS,
  channelNames = DEFAULT_CHANNELS,
  frameIntervalMin = 10,
  activeFrame: controlledFrame,
  onSelectTrack,
  onTracksChange,
  onFrameChange,
}: LineageWorkbenchProps) {
  const [tracks, setTracks] = useState<LineageTrack[]>(() => [...initialTracks])
  const [history, setHistory] = useState<LineageTrack[][]>([])
  const [selectedTrackId, setSelectedTrackId] = useState<string>(initialTracks[0]?.trackId ?? '')
  const [targetTrackId, setTargetTrackId] = useState<string>(initialTracks[1]?.trackId ?? '')
  const [localFrame, setLocalFrame] = useState<number>(13)
  const [visibleChannels, setVisibleChannels] = useState<Record<string, boolean>>(() =>
    Object.fromEntries(channelNames.map((c) => [c, true])),
  )
  const [editError, setEditError] = useState<string | null>(null)

  const currentFrame = controlledFrame ?? localFrame
  const layout = useMemo(() => layoutLineageTree(tracks, 460, 196), [tracks])
  const selectedTrack = useMemo(
    () => tracks.find((t) => t.trackId === selectedTrackId) ?? tracks[0] ?? null,
    [tracks, selectedTrackId],
  )

  function setFrame(f: number) {
    const clamped = clamp(Math.round(f), 0, layout.maxFrame)
    setLocalFrame(clamped)
    onFrameChange?.(clamped)
  }

  function commitTracks(next: LineageTrack[]) {
    setHistory((prev) => [...prev.slice(-19), tracks])
    setTracks(next)
    setEditError(null)
    onTracksChange?.(next)
  }

  function handleSelectNode(node: LineageLayoutNode) {
    setSelectedTrackId(node.trackId)
    const snappedFrame = clamp(currentFrame, node.startFrame, node.endFrame)
    setFrame(snappedFrame)
    onSelectTrack?.(node.trackId, snappedFrame)
  }

  function handleCut() {
    if (!selectedTrack) return
    const res = cutTrackAtFrame(tracks, selectedTrack.trackId, currentFrame)
    if (res.error) {
      setEditError(res.error)
      return
    }
    commitTracks(res.tracks)
    if (res.newTrackId) setSelectedTrackId(res.newTrackId)
  }

  function handleJoin() {
    if (!selectedTrack || !targetTrackId) return
    const res = joinTracks(tracks, selectedTrack.trackId, targetTrackId)
    if (res.error) {
      setEditError(res.error)
      return
    }
    commitTracks(res.tracks)
    if (res.mergedId) setSelectedTrackId(res.mergedId)
  }

  function handleReparent(newParentId: string | null) {
    if (!selectedTrack) return
    const res = reparentTrack(tracks, selectedTrack.trackId, newParentId)
    if (res.error) {
      setEditError(res.error)
      return
    }
    commitTracks(res.tracks)
  }

  function handleUndo() {
    if (history.length === 0) return
    const prev = history[history.length - 1]!
    setHistory((h) => h.slice(0, -1))
    setTracks(prev)
    setEditError(null)
    onTracksChange?.(prev)
  }

  // Normalized multi-channel trace plotting for selected track
  const traceW = 460
  const traceH = 124
  const padL = 26
  const padR = 16
  const padT = 12
  const padB = 20
  const plotW = traceW - padL - padR
  const plotH = traceH - padT - padB
  const frameX = (f: number) => padL + (clamp(f, 0, layout.maxFrame) / Math.max(1, layout.maxFrame)) * plotW

  const channelPolylines = useMemo(() => {
    if (!selectedTrack || selectedTrack.samples.length === 0) return []
    return channelNames
      .filter((ch) => visibleChannels[ch] !== false)
      .map((ch, idx) => {
        const vals = selectedTrack.samples
          .map((s) => s.channels[ch])
          .filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
        const lo = vals.length ? Math.min(...vals) : 0
        const hi = vals.length ? Math.max(...vals) : 1
        const span = Math.max(1e-6, hi - lo)
        const points = selectedTrack.samples
          .filter((s) => typeof s.channels[ch] === 'number' && Number.isFinite(s.channels[ch]))
          .map((s) => {
            const x = frameX(s.frame)
            const norm = (s.channels[ch]! - lo) / span
            const y = padT + (1 - norm) * plotH
            return `${x.toFixed(1)},${y.toFixed(1)}`
          })
          .join(' ')
        return {
          channel: ch,
          color: CHANNEL_TRACE_COLORS[idx % CHANNEL_TRACE_COLORS.length]!,
          points,
          min: lo,
          max: hi,
        }
      })
  }, [selectedTrack, channelNames, visibleChannels, layout.maxFrame])

  const treeCursorX = 26 + (clamp(currentFrame, 0, layout.maxFrame) / Math.max(1, layout.maxFrame)) * (460 - 46)

  return (
    <section
      className="card stack"
      data-testid="grandplan-lineage-workbench"
      aria-label="4D Lineage Tree and Single-Cell Fluorescence Trace Workbench"
      style={{ gap: 10 }}
    >
      {/* Header */}
      <div className="row" style={{ flexWrap: 'wrap', gap: 6 }}>
        <div className="row" style={{ gap: 6 }}>
          <GitBranch size={14} />
          <strong style={{ fontSize: 13 }}>4D Lineage Workbench</strong>
        </div>
        <div className="row" style={{ gap: 5 }}>
          <span className="tag">{tracks.length} tracks</span>
          <span className="tag green">{layout.mitosisMarkers.length} mitoses</span>
          <span className="mono" style={{ fontSize: 11, color: 'var(--sub)' }}>
            t={currentFrame} ({currentFrame * frameIntervalMin} min)
          </span>
        </div>
      </div>

      {/* Phylogenetic Lineage Tree SVG */}
      <div className="stack" style={{ gap: 4 }}>
        <div className="row">
          <small style={{ color: 'var(--sub)' }}>Phylogenetic Lineage Tree (click track to sync viewport)</small>
          <div className="row" style={{ gap: 6 }}>
            {Array.from({ length: Math.min(4, layout.maxGeneration + 1) }, (_, g) => (
              <span key={g} className="mono" style={{ fontSize: 10, color: GENERATION_COLORS[g % GENERATION_COLORS.length] }}>
                ● G{g}
              </span>
            ))}
          </div>
        </div>
        <svg
          viewBox="0 0 460 196"
          data-testid="lineage-tree-svg"
          aria-label="Interactive 4D phylogenetic lineage tree"
          style={{
            width: '100%',
            height: 'auto',
            background: 'var(--well)',
            border: '1px solid var(--line)',
            borderRadius: 5,
          }}
        >
          {/* Timepoint vertical scrub line */}
          <line
            x1={treeCursorX}
            x2={treeCursorX}
            y1={8}
            y2={182}
            stroke="var(--amber)"
            strokeWidth={1}
            strokeDasharray="3 2"
          />

          {/* Elbow mitosis edges */}
          {layout.edges.map((e) => (
            <path
              key={`${e.fromTrackId}-${e.toTrackId}`}
              d={`M ${e.xParentEnd} ${e.yParent} L ${e.xParentEnd} ${e.yChild} L ${e.xChildStart} ${e.yChild}`}
              fill="none"
              stroke={e.color}
              strokeWidth={1.6}
              opacity={0.85}
            />
          ))}

          {/* Mitosis bifurcation nodes */}
          {layout.mitosisMarkers.map((m) => (
            <circle
              key={`mitosis-${m.parentTrackId}`}
              cx={m.x}
              cy={m.y}
              r={4}
              fill="var(--panel)"
              stroke="var(--amber)"
              strokeWidth={1.8}
            />
          ))}

          {/* Clickable tracks */}
          {layout.nodes.map((node) => {
            const isSel = node.trackId === selectedTrack?.trackId
            return (
              <g
                key={node.trackId}
                style={{ cursor: 'pointer' }}
                data-track-id={node.trackId}
                onClick={() => handleSelectNode(node)}
              >
                <line
                  x1={node.xStart}
                  x2={Math.max(node.xStart + 4, node.xEnd)}
                  y1={node.y}
                  y2={node.y}
                  stroke={isSel ? 'var(--text)' : node.color}
                  strokeWidth={isSel ? 5 : 3}
                  strokeLinecap="round"
                />
                <text
                  x={node.xStart + 3}
                  y={node.y - 5}
                  fontSize="8.5"
                  fill={isSel ? 'var(--text)' : 'var(--sub)'}
                  fontFamily="var(--mono)"
                >
                  {node.trackId}
                </text>
              </g>
            )
          })}

          {/* Frame axis */}
          <text x={26} y={191} fontSize="8" fill="var(--muted)" fontFamily="var(--mono)">
            t=0
          </text>
          <text x={440} y={191} textAnchor="end" fontSize="8" fill="var(--muted)" fontFamily="var(--mono)">
            t={layout.maxFrame}
          </text>
        </svg>
      </div>

      {/* Timepoint Scrubber */}
      <Slider
        name="Timepoint (frame)"
        min={0}
        max={layout.maxFrame}
        step={1}
        value={currentFrame}
        set={setFrame}
      />

      {/* Synchronized Multi-Channel Fluorescence Time-Series Trace Plotter */}
      <div className="stack" style={{ gap: 5 }}>
        <div className="row" style={{ flexWrap: 'wrap', gap: 5 }}>
          <strong style={{ fontSize: 12 }}>
            <Activity size={12} style={{ display: 'inline', verticalAlign: '-2px', marginRight: 5 }} />
            Single-Cell Fluorescence Traces: {selectedTrack?.trackId ?? '—'}
          </strong>
          <div className="row" style={{ gap: 4, flexWrap: 'wrap' }}>
            {channelNames.map((ch, idx) => {
              const on = visibleChannels[ch] !== false
              const col = CHANNEL_TRACE_COLORS[idx % CHANNEL_TRACE_COLORS.length]!
              return (
                <button
                  key={ch}
                  type="button"
                  aria-pressed={on}
                  className={on ? 'active' : 'secondary'}
                  onClick={() => setVisibleChannels((prev) => ({ ...prev, [ch]: !on }))}
                  style={{ fontSize: 10, padding: '2px 6px', borderColor: on ? col : 'var(--line)' }}
                >
                  <span style={{ color: col }}>●</span> {ch}
                </button>
              )
            })}
          </div>
        </div>

        <svg
          viewBox={`0 0 ${traceW} ${traceH}`}
          data-testid="lineage-trace-svg"
          aria-label="Synchronized single-cell fluorescence trace plot"
          style={{
            width: '100%',
            height: 'auto',
            background: 'var(--well)',
            border: '1px solid var(--line)',
            borderRadius: 5,
          }}
        >
          <path d={`M${padL} ${padT}H${traceW - padR}M${padL} ${padT + plotH / 2}H${traceW - padR}M${padL} ${padT + plotH}H${traceW - padR}`} stroke="var(--line)" strokeDasharray="2 3" />
          <line
            x1={frameX(currentFrame)}
            x2={frameX(currentFrame)}
            y1={padT}
            y2={padT + plotH}
            stroke="var(--amber)"
            strokeWidth={1}
            strokeDasharray="3 2"
          />
          {channelPolylines.map((series) => (
            <polyline
              key={series.channel}
              fill="none"
              stroke={series.color}
              strokeWidth={1.8}
              points={series.points}
            />
          ))}
          <text x={padL} y={traceH - 5} fontSize="8" fill="var(--muted)" fontFamily="var(--mono)">
            Normalized intensity (min–max per channel) · frames {selectedTrack?.startFrame ?? 0}–{selectedTrack?.endFrame ?? 0}
          </text>
        </svg>
      </div>

      {/* Cut / Join / Reparent Controls */}
      <div
        className="card stack"
        data-testid="lineage-edit-controls"
        style={{ gap: 7, padding: 9, background: 'var(--panel)' }}
      >
        <div className="row" style={{ flexWrap: 'wrap', gap: 6 }}>
          <strong style={{ fontSize: 11.5 }}>Track Topology Editor</strong>
          <label className="row" style={{ gap: 5, fontSize: 11 }}>
            Partner / Parent
            <select
              aria-label="Target partner or parent track"
              value={targetTrackId}
              onChange={(e) => setTargetTrackId(e.target.value)}
            >
              {tracks
                .filter((t) => t.trackId !== selectedTrack?.trackId)
                .map((t) => (
                  <option key={t.trackId} value={t.trackId}>
                    {t.trackId} (t={t.startFrame}–{t.endFrame})
                  </option>
                ))}
            </select>
          </label>
        </div>

        <div className="row" style={{ flexWrap: 'wrap', gap: 5 }}>
          <button
            type="button"
            className="secondary"
            data-testid="lineage-cut-btn"
            onClick={handleCut}
          >
            <Scissors size={12} /> Cut at t={currentFrame}
          </button>
          <button
            type="button"
            className="secondary"
            data-testid="lineage-join-btn"
            onClick={handleJoin}
          >
            <Link2 size={12} /> Join w/ {targetTrackId || '—'}
          </button>
          <button
            type="button"
            className="secondary"
            data-testid="lineage-reparent-btn"
            onClick={() => handleReparent(targetTrackId || null)}
          >
            <GitBranch size={12} /> Reparent → {targetTrackId || '—'}
          </button>
          <button
            type="button"
            className="secondary"
            onClick={() => handleReparent(null)}
          >
            <Unlink size={12} /> Detach Root
          </button>
          <button
            type="button"
            className="secondary"
            disabled={history.length === 0}
            onClick={handleUndo}
          >
            <Undo2 size={12} /> Undo ({history.length})
          </button>
        </div>

        {editError && (
          <small className="danger" role="alert" data-testid="lineage-edit-error">
            <AlertTriangle size={11} style={{ display: 'inline', marginRight: 4 }} />
            {editError}
          </small>
        )}
      </div>
    </section>
  )
}
