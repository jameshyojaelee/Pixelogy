import { automaticColony, mergedMeasures, maskObjects, pairLabel } from '../lib/results'
import { useMemo, useState } from 'react'
import { Download, FileCode2, Image as ImageIcon, Send, Table } from 'lucide-react'
import { BIOSUITE_PORTS, FlowCytoHandoffV1Schema, encodeZ1Handoff, type CellRecord } from '@pixelogy/data'
import {
  PIXELOGY_VERSION,
  buildSigCurveHandoff,
  fitPchipLadderCalibration,
  matchPStashGelLanes,
  parsePStashGelLadder,
  writeFcsBinary,
} from '@pixelogy/core'
import { bridges, ports } from './Shell'
import type { Session, Studio } from '../studio'
import { download, effectivePixelSize, modes } from '../lib/model'
import { quantify } from '../lib/measure'
import { isOsiMobileHost } from '../lib/desktop-bridge'
import { handoffCalibratedImageToFigSmith, handoffCsvToSigCurve } from '../lib/osi-handoff'

const STRICT_SCALAR_RE =
  /^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(%|µm²|um2|µm|um|mm²|mm2|mm|nm|px²|px2|px|s|ms|Hz|BPM|deg|°|×|x)?\s*$/

/**
 * Strictly parse a single scalar metric string (rejecting compound values such as "4 L · 12 B",
 * "10 / 20", or "512 × 512 px").
 */
export function parseStrictScalarMetric(raw: string): { value: number; unit?: string } | null {
  const m = raw.match(STRICT_SCALAR_RE)
  if (!m) return null
  const value = Number(m[1])
  if (!Number.isFinite(value)) return null
  return { value, unit: m[2] || undefined }
}

function transfer(index: number, token: string, payload: unknown) {
  const port = ports[index]
  if (port == null) {
    return Promise.reject(Error('This bridge uses JSON file import rather than a live WebSocket port.'))
  }
  return new Promise<void>((resolve, reject) => {
    const socket = new WebSocket('ws://127.0.0.1:' + port)
    const timeout = setTimeout(() => socket.close(), 2500)
    socket.onopen = () => socket.send(JSON.stringify({ type: 'suite_handoff', token, payload }))
    socket.onmessage = (e) => {
      try {
        const reply = JSON.parse(e.data)
        if (reply.type !== 'suite_handoff_ack') return
        if (reply.ok === true) resolve()
        socket.close()
      } catch {
        socket.close()
      }
    }
    socket.onclose = () => {
      clearTimeout(timeout)
      reject(Error('No positive acknowledgement. Check the destination before retrying.'))
    }
  })
}

/**
 * Lossless ISAC FCS 3.1 float32 binary writer powered by `@pixelogy/core`'s `writeFcsBinary`.
 * Emits `$DATATYPE|F|`, `$PnB|32|`, `$PnE|0,0|`, and Open BioSuite spatial provenance keywords.
 */
export function fcs(
  points: { id?: number; x: number; y: number; area: number }[],
  size: number,
  provenance?: { imageId: string; imageSha256: string; widthUm: number; heightUm: number },
  cellTable?: readonly CellRecord[],
  channelNames?: readonly string[],
) {
  const useCellTable = Boolean(cellTable && cellTable.length > 0)
  const count = useCellTable ? cellTable!.length : points.length
  if (!count) throw Error('Choose a nonempty subset of objects.')

  const markerNames = useCellTable
    ? (channelNames && channelNames.length > 0
        ? Array.from(channelNames)
        : Object.keys(cellTable![0]!.intensities ?? {}))
    : []

  const parameters: { shortName: string; displayName: string; range?: number }[] = [
    { shortName: 'CellID', displayName: 'Cell ID', range: Math.max(count + 1, 1024) },
    { shortName: 'X_um', displayName: 'Centroid X (um)' },
    { shortName: 'Y_um', displayName: 'Centroid Y (um)' },
    { shortName: useCellTable ? 'Area_um2' : 'Area_px', displayName: useCellTable ? 'Area (um2)' : 'Area (px)' },
  ]
  if (useCellTable) {
    parameters.push(
      { shortName: 'NuclearArea_um2', displayName: 'Nuclear Area (um2)' },
      { shortName: 'Circularity', displayName: 'Circularity' },
    )
    markerNames.forEach((chName, idx) => {
      const safe = chName.replace(/[^A-Za-z0-9_]+/g, '_').replace(/^_+|_+$/g, '') || `Ch${idx + 1}`
      parameters.push({
        shortName: `Mean_${safe}`,
        displayName: `${chName} Whole-Cell Mean`,
      })
    })
  }

  const stride = parameters.length
  const events = new Float32Array(count * stride)
  if (useCellTable) {
    for (let i = 0; i < count; i++) {
      const c = cellTable![i]!
      const base = i * stride
      events[base + 0] = c.cell_id
      events[base + 1] = c.centroid_x_px * size
      events[base + 2] = c.centroid_y_px * size
      events[base + 3] = c.area_um2
      events[base + 4] = c.nucleus_area_um2
      events[base + 5] = c.circularity
      for (let m = 0; m < markerNames.length; m++) {
        const val = c.intensities[markerNames[m]!]?.whole_cell.mean ?? 0
        events[base + 6 + m] = Number.isFinite(val) ? val : 0
      }
    }
  } else {
    for (let i = 0; i < count; i++) {
      const p = points[i]!
      events[i * stride + 0] = p.id ?? i + 1
      events[i * stride + 1] = p.x * size
      events[i * stride + 2] = p.y * size
      events[i * stride + 3] = p.area
    }
  }

  const result = writeFcsBinary({
    fcsVersion: '3.1',
    delimiter: '|',
    parameters,
    events,
    provenance: provenance
      ? {
          imageId: provenance.imageId,
          imageSha256: provenance.imageSha256,
          pixelSizeUm: size,
          widthUm: provenance.widthUm,
          heightUm: provenance.heightUm,
        }
      : undefined,
  })
  return new Blob([result.bytes.slice().buffer])
}

export function Bridges({ u, v, status }: { u: Studio; v?: Session; status: string[] }) {
  const i = u.bridge
  const [rep, setRep] = useState(''),
    [path, setPath] = useState(''),
    [token, setToken] = useState(''),
    [metric, choose] = useState('')
  const q = useMemo(() => v && quantify(v.d, v.s, v.ch, v.scope), [v?.d, v?.s, v?.ch, v?.scope])
  const d = v?.d
  const effPx = d && v ? effectivePixelSize(d, v.s) : undefined
  const seg = v?.wasmSnap?.segmentation
  const automatic = v && automaticColony(v)
  const points = useMemo(
    () => (automatic ? [] : seg ? maskObjects(seg.nucleiLabels, seg.width) : (q?.points ?? [])),
    [automatic, q, seg],
  )
  const entries = Object.entries(v && q ? mergedMeasures(v, q, true) : {}).filter(
    ([, value]) => parseStrictScalarMetric(value) !== null,
  )
  const chosen = entries.find(([name]) => name === metric) ?? entries[0]

  function buildCurrentSigCurvePayload() {
    if (!d || !chosen || !rep.trim()) return null
    const [name, rawValue] = chosen
    const parsed = parseStrictScalarMetric(rawValue)
    if (!parsed) return null
    const { payload } = buildSigCurveHandoff({
      studyTitle: d.fixture != null ? `${d.name} (SuperPlot)` : `${d.name}`,
      tableTitle: name,
      yTitle: name,
      yUnits: parsed.unit,
      metricChannel: v?.wasmSnap?.colocalization ? pairLabel(d, v.s) : d.names[v!.ch],
      handoffId: crypto.randomUUID(),
      observations: [
        {
          condition: 'Image',
          donor: rep.trim(),
          biologicalReplicateId: rep.trim(),
          sampleName: rep.trim(),
          value: parsed.value,
        },
      ],
    })
    return payload
  }

  async function handoff(mode: 'json' | 'pzfx' | 'ws' | 'url') {
    if (!d || !q || !v) return
    try {
      if (i === 0) {
        const payload = buildCurrentSigCurvePayload()
        if (!payload) return
        if (mode === 'pzfx') {
          download('pixelogy-superplot.pzfx', payload.pzfxXml ?? '')
          u.notify('Saved GraphPad Prism .pzfx XML')
          return
        }
        if (mode === 'url') {
          if (u.privacy === 'Air-gapped') {
            u.notify('External SigCurve URL hash blocked under Air-Gapped privacy shield.')
            return
          }
          const compact = { ...payload }
          delete compact.pzfxXml
          const z1 = encodeZ1Handoff(compact)
          window.open('https://jameshyojaelee.github.io/SigCurve/#handoff=' + z1, '_blank', 'noopener')
          u.notify('Opened SigCurve z1. URL handoff')
          return
        }
        if (mode === 'json') {
          download(payload.protocol + '.json', JSON.stringify(payload, null, 2))
          return
        }
        await transfer(0, token, payload)
        u.notify('SigCurve acknowledged the SuperPlot handoff')
      } else {
        const bytes = d.planes[v.s.z][v.ch].slice().buffer
        const hash =
          d.sha256 ??
          Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)), (x) =>
            x.toString(16).padStart(2, '0'),
          ).join('')
        const cellTable = v.wasmSnap?.cellTable
        const markerNames = cellTable?.length
          ? d.names.map((chName, idx) => {
              const safe = chName.replace(/[^A-Za-z0-9_]+/g, '_').replace(/^_+|_+$/g, '') || `Ch${idx + 1}`
              return `Mean_${safe}`
            })
          : []
        const payload = FlowCytoHandoffV1Schema.parse({
          protocol: 'flowcyto-handoff-v1',
          sourceApp: 'Pixelogy',
          sourceVersion: PIXELOGY_VERSION,
          sentAt: new Date().toISOString(),
          handoffId: crypto.randomUUID(),
          studyTitle: d.fixture != null ? `${d.name} Spatial Cytometry` : d.name,
          imageId: 'source-' + hash.slice(0, 12),
          imageSha256: hash,
          cellCount: cellTable?.length ? cellTable.length : points.length,
          fcsPath: path,
          spatialMeta: { widthUm: d.width * effPx!, heightUm: d.height * effPx! },
          recommendedPreset: {
            transform: 'arcsinh',
            cofactor: 150,
            initialAxes:
              markerNames.length >= 2 ? [markerNames[0]!, markerNames[1]!] : undefined,
            enableSpatialPlot: true,
          },
          backsync: {
            enabled: true,
            targetWsUrl: `ws://127.0.0.1:${BIOSUITE_PORTS.pixelogy}`,
            targetRuntimePath: '~/.pixelogy/desktop-runtime.json',
            sessionChannel: 'biosuite-handoff-v1',
          },
        })
        if (mode === 'json') {
          download(payload.protocol + '.json', JSON.stringify(payload, null, 2))
          return
        }
        await transfer(1, token, payload)
        u.notify('FlowCyto acknowledged the spatial FCS handoff')
      }
    } catch (e) {
      u.notify(e instanceof Error ? e.message : 'Handoff failed.')
    }
  }

  const ready = i === 0 ? !!chosen && !!rep.trim() : !!path.trim() && !!effPx && !!points.length

  // If pStash gel ladder is loaded on a gel with ladder calibration, compute live PCHIP diagnostics
  const pstashSummary = useMemo(() => {
    if (!v?.s.pstash || !d?.dna || !d.ladder || d.ladder.length < 2 || !v.wasmSnap?.blot) return null
    try {
      const cal = fitPchipLadderCalibration(
        d.ladder.map(([bp, y]) => ({ migrationDist: y, sizeBp: Math.max(1, bp) })),
      )
      const observed = v.wasmSnap.blot.lanes.map(({ peaks }, idx) => ({
        laneIndex: idx + 1,
        peaks: peaks.map((pk) => ({ migrationDist: pk.center_y, snr: pk.snr })),
      }))
      return matchPStashGelLanes(v.s.pstash, cal, observed)
    } catch {
      return null
    }
  }, [v?.s.pstash, v?.wasmSnap?.blot, d])

  const mobileHost = isOsiMobileHost()
  const [handoffBusy, setHandoffBusy] = useState<'sigcurve' | 'figsmith' | null>(null)

  async function runOsiHandoff(target: 'sigcurve' | 'figsmith') {
    if (!v) return
    setHandoffBusy(target)
    try {
      if (target === 'sigcurve') {
        const res = await handoffCsvToSigCurve(v)
        u.notify(`Sent ${res.fileName} to SigCurve`)
      } else {
        const res = await handoffCalibratedImageToFigSmith(v)
        u.notify(`Sent ${res.fileName} to FigSmith`)
      }
      u.setPanel(undefined)
    } catch (e) {
      u.notify(e instanceof Error ? e.message : 'Handoff failed.')
    } finally {
      setHandoffBusy(null)
    }
  }

  return (
    <div className="stack">
      {mobileHost && (
        <div className="card stack" data-testid="osi-ios-handoff-card">
          <strong>1-Tap Open Science Infra Handoff</strong>
          <small>
            Transfer raw-plane quantification tables or calibrated scale-bar figures directly inside the
            unified iOS app (offline, zero localhost ports).
          </small>
          {v ? (
            <div className="stack">
              <button
                type="button"
                className="primary"
                data-testid="osi-handoff-sigcurve-btn"
                disabled={handoffBusy !== null}
                onClick={() => void runOsiHandoff('sigcurve')}
              >
                <Table size={14} />
                {handoffBusy === 'sigcurve'
                  ? 'Sending CSV to SigCurve…'
                  : 'Send Quantification CSV to SigCurve'}
              </button>
              <button
                type="button"
                className="secondary"
                data-testid="osi-handoff-figsmith-btn"
                disabled={handoffBusy !== null}
                onClick={() => void runOsiHandoff('figsmith')}
              >
                <ImageIcon size={14} />
                {handoffBusy === 'figsmith'
                  ? 'Rendering Scale-Bar PNG…'
                  : 'Send Calibrated Scale-Bar PNG to FigSmith'}
              </button>
            </div>
          ) : (
            <button type="button" className="primary" onClick={() => u.load(0)}>
              Open Western blot sample first
            </button>
          )}
        </div>
      )}
      {!mobileHost && (
        <>
          <div className="segment">
            {bridges.map((name, j) => (
              <button
                className={i === j ? 'active' : ''}
                key={j}
                onClick={() => {
                  setToken('')
                  u.handoff(j)
                }}
              >
                {name}
              </button>
            ))}
          </div>
          <div className="row">
            {ports[i] != null ? (
              <>
                <code>127.0.0.1:{ports[i]}</code>
                <span className="tag">
                  <i className={'led ' + status[i]} />
                  {status[i] === 'on' ? 'Port reachable' : status[i]}
                </span>
              </>
            ) : (
              <>
                <code>pstash-gel-ladder-v1</code>
                <span className="tag">JSON import</span>
              </>
            )}
          </div>
        </>
      )}
      {i === 2 ? (
        <div className="stack">
          <p>
            Import a <code>pstash-gel-ladder-v1</code> handoff JSON to fit a monotonic PCHIP migration curve
            and automatically flag <strong>MATCH_OK</strong>, <strong>MISSING_BAND</strong>,{' '}
            <strong>Likely Partial Digest</strong>, and <strong>NTC_CONTAMINATION</strong>.
          </p>
          {v?.d.mode === modes[0] ? (
            <input
              type="file"
              aria-label="pStash JSON"
              accept=".json"
              onChange={async (e) => {
                const file = e.target.files?.[0]
                if (!file) return
                try {
                  const rawText = await file.text()
                  const parsedRaw = JSON.parse(rawText) as { payload?: unknown }
                  const pstash = parsePStashGelLadder(parsedRaw.payload ?? parsedRaw)
                  v.change({ pstash })
                  v.setTab('Analysis')
                  u.setPanel(undefined)
                  u.notify('Imported pStash ladder & expected digest bands')
                } catch {
                  u.notify('Invalid pstash-gel-ladder-v1 handoff.')
                }
              }}
            />
          ) : (
            <button className="primary" onClick={() => u.load(1)}>
              Open DNA gel example
            </button>
          )}
          {pstashSummary && (
            <div className="card stack">
              <strong>PCHIP Digest Match · {pstashSummary.studyTitle}</strong>
              {pstashSummary.laneResults.map((lr) => (
                <div className="row" key={lr.laneIndex}>
                  <span>
                    L{lr.laneIndex} · {lr.label}
                  </span>
                  <span
                    className={
                      'tag ' +
                      (lr.primaryStatus === 'MATCH_OK'
                        ? 'green'
                        : lr.primaryStatus === 'NTC_CONTAMINATION' || lr.primaryStatus === 'MISSING_BAND'
                          ? 'danger'
                          : 'amber')
                    }
                  >
                    {lr.primaryStatus}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      ) : !d ? (
        <button className="primary" onClick={() => u.load(i === 1 ? 3 : 4)}>
          Open synthetic example
        </button>
      ) : (
        <>
          {i === 0 ? (
            <>
              <h3>SuperPlot handoff</h3>
              <small>
                One image summary per biological replicate. Confirm the independent replicate before sending.
                {v?.wasmSnap?.colocalization && ' ' + pairLabel(d, v.s)}
              </small>
              <input
                placeholder="Biological replicate ID"
                value={rep}
                onChange={(e) => setRep(e.target.value)}
              />
              <select value={chosen?.[0] ?? ''} onChange={(e) => choose(e.target.value)}>
                {entries.map(([name, value]) => (
                  <option key={name} value={name}>
                    {name} · {value}
                  </option>
                ))}
              </select>
            </>
          ) : d.mode === modes[2] && effPx && points.length ? (
            <>
              <h3>FlowCyto · {points.length} candidate objects</h3>
              <small>
                Lossless ISAC FCS 3.1 <code>float32</code> via @pixelogy/core (<code>$DATATYPE/F/</code>,{' '}
                <code>$PnB/32/</code>, <code>BIOIMG_BACKSYNC_PORT=47851</code>).
              </small>
              <button
                className="secondary"
                onClick={() =>
                  download(
                    'pixelogy.fcs',
                    fcs(
                      points,
                      effPx!,
                      d.sha256
                        ? {
                            imageId: 'source-' + d.sha256.slice(0, 12),
                            imageSha256: d.sha256,
                            widthUm: d.width * effPx!,
                            heightUm: d.height * effPx!,
                          }
                        : undefined,
                      v.wasmSnap?.cellTable,
                      d.names,
                    ),
                  )
                }
              >
                <Download />
                Save FCS 3.1
              </button>
              <input
                value={path}
                onChange={(e) => setPath(e.target.value)}
                placeholder="Absolute path to saved FCS"
              />
            </>
          ) : (
            <p>Requires calibrated spatial data and a nonempty object mask.</p>
          )}
          <input
            type="password"
            autoComplete="off"
            value={token}
            onChange={(e) => setToken(e.target.value)}
            placeholder={bridges[i] + ' token, if required'}
          />
          <div className="row">
            <button className="secondary" disabled={!ready} onClick={() => handoff('json')}>
              <Download />
              JSON
            </button>
            {i === 0 && (
              <button className="secondary" disabled={!ready} onClick={() => handoff('pzfx')}>
                <FileCode2 />
                .pzfx
              </button>
            )}
            <button className="primary" disabled={!ready || status[i] !== 'on'} onClick={() => handoff('ws')}>
              <Send />
              Send to {bridges[i]}
            </button>
          </div>
        </>
      )}
    </div>
  )
}
