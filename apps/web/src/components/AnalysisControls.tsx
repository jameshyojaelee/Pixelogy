import { useEffect, useRef, useState, type PointerEvent } from 'react'
import {
  runBlotDensitometryWasm,
  runDriftCorrect2dWasm,
  runFlatFieldCorrectWasm,
  runSpectralUnmixWasm,
  runStandardCurveWasm,
  type ColocalizationResult,
  type LinearStandardCurve,
} from '@pixelogy/data'
import type { Session } from '../studio'
import { clamp, effectivePixelSize, modes, type GateTreeNode, type Samples, type Stage } from '../lib/model'
import { exportGated, features, gateColors, presets, tierColors, type Gate } from '../lib/gates'
import { openSource } from '../lib/data'
import { Toggle } from './Shell'
import { Slider, Range } from './Range'
import { LinkedPlotPanel } from './LinkedPlotPanel'

type Props = {v:Session}
const fmt=(value:number)=>Number.isFinite(value)?String(Number(value.toPrecision(4))):'N/A'
export function interpretation(c:ColocalizationResult) {
  if(!Number.isFinite(c.pearson_r))return 'Correlation is undefined for this selection.'
  const magnitude=Math.abs(c.pearson_r)
  const strength=magnitude<.1?'Negligible':magnitude<.4?'Weak':magnitude<.7?'Moderate':'Strong'
  const direction=magnitude<.1?'':c.pearson_r>0?' positive':' negative'
  const chance=c.costes_status!=='ok' || !Number.isFinite(c.costes_p_value)?'PSF-block test unavailable':c.costes_p_value<.05?'above PSF-block chance (p < 0.05)':'no clear excess over PSF-block chance'
  return strength+direction+' correlation · '+chance+'.'
}

function Channel({v,nuclear=false}:Props & {nuclear?:boolean}){
  const name=nuclear?'Nuclear channel':v.d.mode===modes[1]?'Signal channel':'Marker channel'
  return <label>{name}
    <select aria-label={name} value={nuclear?v.s.nuclear:v.s.signal} onChange={e=>v.change(nuclear?{nuclear:+e.target.value}:{signal:+e.target.value})}>
      {v.d.names.map((n,i)=><option key={i} value={i}>{n}</option>)}
    </select>
  </label>
}

function Segmentation({v}:Props){
  const {d,s,change}=v, spatial=d.mode===modes[2]
  return <>
    <div className="row channel-pair"><Channel v={v} nuclear/><Channel v={v}/></div>
    <label className="row">Segmentation threshold
      <select aria-label="Segmentation threshold" value={s.segmentation} onChange={e=>change({segmentation:e.target.value as Stage['segmentation']})}>
        {['otsu','triangle','li','yen',...(spatial?['manual']:[])].map(m=><option key={m}>{m}</option>)}
      </select>
    </label>
    <Slider name="Ring width (px)" min={4} max={16} value={s.ringWidth} set={(ringWidth,g)=>change({ringWidth},g)}/>
    <div className="switch-grid">
      <Toggle on={s.nuclei} change={nuclei=>change({nuclei})}>{spatial?'Nuclei':'Nuclear'} contours</Toggle>
      <Toggle on={s.rings} change={rings=>change({rings})}>Voronoi rings</Toggle>
      {spatial&&<>
        <Toggle on={s.graph} change={graph=>change({graph})}>k-NN graph</Toggle>
        <Toggle on={s.colorGate} change={colorGate=>change({colorGate})}>Gate coloring</Toggle>
      </>}
    </div>
  </>
}

export function shiftPlane2d(plane: Samples, w: number, h: number, dx: number, dy: number): Float32Array {
  const out = new Float32Array(w * h)
  for (let y = 0; y < h; y++) {
    const sy = clamp(y - dy, 0, h - 1)
    const y0 = Math.floor(sy)
    const y1 = Math.min(h - 1, y0 + 1)
    const fy = sy - y0
    const wy0 = 1 - fy
    const row0 = y0 * w
    const row1 = y1 * w
    const dstRow = y * w
    for (let x = 0; x < w; x++) {
      const sx = clamp(x - dx, 0, w - 1)
      const x0 = Math.floor(sx)
      const x1 = Math.min(w - 1, x0 + 1)
      const fx = sx - x0
      const wx0 = 1 - fx
      const v00 = plane[row0 + x0]!
      const v10 = plane[row0 + x1]!
      const v01 = plane[row1 + x0]!
      const v11 = plane[row1 + x1]!
      out[dstRow + x] = (v00 * wx0 + v10 * fx) * wy0 + (v01 * wx0 + v11 * fx) * fy
    }
  }
  return out
}

function pickLocalFile(accept: string, onPick: (file: File) => void) {
  const input = document.createElement('input')
  input.type = 'file'
  input.accept = accept
  input.onchange = () => {
    const file = input.files?.[0]
    if (file) onPick(file)
  }
  input.click()
}

export function PreprocessingControls({ v }: Props) {
  const { d, s, ch } = v
  const [busy, setBusy] = useState(false)
  const [driftInfo, setDriftInfo] = useState('')
  const [bleed, setBleed] = useState(0.12)
  const reqRef = useRef(0)

  useEffect(() => {
    reqRef.current++
    setDriftInfo('')
    setBusy(false)
  }, [d, s.z, s.t, ch])

  async function runDrift() {
    const ticket = ++reqRef.current
    setBusy(true)
    try {
      const frames = v.source.timepoints
      if (frames && frames.length > 1) {
        const refPlane = frames[0]![clamp(s.z, 0, frames[0]!.length - 1)]![ch]!
        const shifts: string[] = []
        const shiftedTimepoints: Samples[][][] = [frames[0]!]
        for (let t = 1; t < frames.length; t++) {
          const slice = frames[t]![clamp(s.z, 0, frames[t]!.length - 1)]!
          const res = await runDriftCorrect2dWasm(refPlane, slice[ch]!, d.width, d.height)
          if (reqRef.current !== ticket) return
          if (t === 1) shifts.push(`T2 (${res.dx.toFixed(2)}, ${res.dy.toFixed(2)}) px`)
          shiftedTimepoints.push(
            frames[t]!.map((zSlice) =>
              zSlice.map((p) => shiftPlane2d(p, d.width, d.height, -res.dx, -res.dy)),
            ),
          )
        }
        if (reqRef.current !== ticket) return
        v.applyPreprocess('2D Drift Corrected', shiftedTimepoints[0]!, shiftedTimepoints)
        setDriftInfo(shifts.join(', ') || 'Registered across timepoints')
        v.u.notify('Applied 2D bilinear subpixel drift correction (Rust WASM)')
      } else if (v.source.planes.length > 1) {
        const refPlane = v.source.planes[0]![ch]!
        const shiftedPlanes: Samples[][] = [v.source.planes[0]!]
        let firstMsg = ''
        for (let z = 1; z < v.source.planes.length; z++) {
          const res = await runDriftCorrect2dWasm(refPlane, v.source.planes[z]![ch]!, d.width, d.height)
          if (reqRef.current !== ticket) return
          if (z === 1) firstMsg = `Z2 (${res.dx.toFixed(2)}, ${res.dy.toFixed(2)}) px`
          shiftedPlanes.push(
            v.source.planes[z]!.map((p) => shiftPlane2d(p, d.width, d.height, -res.dx, -res.dy)),
          )
        }
        if (reqRef.current !== ticket) return
        v.applyPreprocess('2D Drift Corrected', shiftedPlanes)
        setDriftInfo(firstMsg)
        v.u.notify('Applied 2D bilinear Z-stack drift correction (Rust WASM)')
      } else if (v.source.planes[0]!.length >= 2) {
        const res = await runDriftCorrect2dWasm(v.source.planes[0]![0]!, v.source.planes[0]![1]!, d.width, d.height)
        if (reqRef.current !== ticket) return
        const nextSlice = v.source.planes[0]!.map((p, idx) =>
          idx === 1 ? shiftPlane2d(p, d.width, d.height, -res.dx, -res.dy) : p,
        )
        v.applyPreprocess('2D Channel Aligned', [nextSlice])
        setDriftInfo(`Ch2 vs Ch1 (${res.dx.toFixed(2)}, ${res.dy.toFixed(2)}) px`)
        v.u.notify(`Registered Ch2 to Ch1 (bilinear): dx=${res.dx.toFixed(2)}, dy=${res.dy.toFixed(2)} px`)
      }
    } catch (err) {
      if (reqRef.current === ticket) {
        v.u.notify('Drift correction failed: ' + (err instanceof Error ? err.message : String(err)))
      }
    } finally {
      if (reqRef.current === ticket) {
        setBusy(false)
      }
    }
  }

  async function runFlatField(file?: File) {
    const ticket = ++reqRef.current
    setBusy(true)
    try {
      let flatPlane: Samples
      if (file) {
        const flatDs = await openSource(file)
        if (reqRef.current !== ticket) return
        if (flatDs.width !== d.width || flatDs.height !== d.height) {
          throw Error(`Flat-field dimensions (${flatDs.width}×${flatDs.height}) must match image (${d.width}×${d.height})`)
        }
        flatPlane = flatDs.planes[0]![0]!
      } else {
        // Estimate smooth low-frequency illumination field via 16-block spatial average
        const src = v.source.planes[s.z]![ch]!
        const out = new Float32Array(d.width * d.height)
        const bw = Math.max(1, Math.ceil(d.width / 8))
        const bh = Math.max(1, Math.ceil(d.height / 8))
        const grid = new Float64Array(64)
        for (let gy = 0; gy < 8; gy++) {
          for (let gx = 0; gx < 8; gx++) {
            let sum = 0
            let cnt = 0
            for (let y = gy * bh; y < Math.min(d.height, (gy + 1) * bh); y += 2) {
              for (let x = gx * bw; x < Math.min(d.width, (gx + 1) * bw); x += 2) {
                sum += src[y * d.width + x]!
                cnt++
              }
            }
            grid[gy * 8 + gx] = Math.max(1, cnt ? sum / cnt : 1)
          }
        }
        for (let y = 0; y < d.height; y++) {
          const fy = clamp((y / Math.max(1, d.height - 1)) * 7, 0, 7)
          const y0 = Math.floor(fy), y1 = Math.min(7, y0 + 1), ty = fy - y0
          for (let x = 0; x < d.width; x++) {
            const fx = clamp((x / Math.max(1, d.width - 1)) * 7, 0, 7)
            const x0 = Math.floor(fx), x1 = Math.min(7, x0 + 1), tx = fx - x0
            const top = grid[y0 * 8 + x0]! * (1 - tx) + grid[y0 * 8 + x1]! * tx
            const bot = grid[y1 * 8 + x0]! * (1 - tx) + grid[y1 * 8 + x1]! * tx
            out[y * d.width + x] = top * (1 - ty) + bot * ty
          }
        }
        flatPlane = out
      }
      const srcFrames = v.source.timepoints
      if (srcFrames && srcFrames.length > 1) {
        const nextTimepoints = await Promise.all(
          srcFrames.map((stack) =>
            Promise.all(
              stack.map((slice) =>
                Promise.all(slice.map((p) => runFlatFieldCorrectWasm(p, null, flatPlane, d.width, d.height))),
              ),
            ),
          ),
        )
        if (reqRef.current !== ticket) return
        v.applyPreprocess(
          file ? `Flat-Field (${file.name})` : 'Flat-Field (Auto)',
          nextTimepoints[0]!,
          nextTimepoints,
        )
      } else {
        const nextPlanes = await Promise.all(
          v.source.planes.map((slice) =>
            Promise.all(slice.map((p) => runFlatFieldCorrectWasm(p, null, flatPlane, d.width, d.height))),
          ),
        )
        if (reqRef.current !== ticket) return
        v.applyPreprocess(file ? `Flat-Field (${file.name})` : 'Flat-Field (Auto)', nextPlanes)
      }
      v.u.notify('Applied flat-field illumination correction (Rust WASM)')
    } catch (err) {
      if (reqRef.current === ticket) {
        v.u.notify('Flat-field failed: ' + (err instanceof Error ? err.message : String(err)))
      }
    } finally {
      if (reqRef.current === ticket) {
        setBusy(false)
      }
    }
  }

  async function runSpectralUnmix() {
    if (d.names.length < 2) return
    const ticket = ++reqRef.current
    setBusy(true)
    try {
      const m = d.names.length
      const mat: number[][] = Array.from({ length: m }, (_, r) =>
        Array.from({ length: m }, (_, c) => (r === c ? 1.0 : c === r - 1 || (r === 0 && c === 1) ? bleed : 0.0)),
      )
      const srcFrames = v.source.timepoints
      if (srcFrames && srcFrames.length > 1) {
        const nextTimepoints = await Promise.all(
          srcFrames.map((stack) =>
            Promise.all(stack.map((slice) => runSpectralUnmixWasm(slice, mat, d.width, d.height, m))),
          ),
        )
        if (reqRef.current !== ticket) return
        v.applyPreprocess(
          `NNLS Unmixed (${(bleed * 100).toFixed(0)}%)`,
          nextTimepoints[0]!,
          nextTimepoints,
        )
      } else {
        const nextPlanes = await Promise.all(
          v.source.planes.map((slice) => runSpectralUnmixWasm(slice, mat, d.width, d.height, m)),
        )
        if (reqRef.current !== ticket) return
        v.applyPreprocess(`NNLS Unmixed (${(bleed * 100).toFixed(0)}%)`, nextPlanes)
      }
      v.u.notify('Applied NNLS spectral unmixing (Rust WASM)')
    } catch (err) {
      if (reqRef.current === ticket) {
        v.u.notify('Spectral unmixing failed: ' + (err instanceof Error ? err.message : String(err)))
      }
    } finally {
      if (reqRef.current === ticket) {
        setBusy(false)
      }
    }
  }

  return (
    <details className="card">
      <summary>
        Preprocessing (WASM){v.preprocessLabel ? ` · ${v.preprocessLabel}` : ''}
      </summary>
      <div className="stack" style={{ marginTop: 6 }}>
        <div className="row">
          <button
            className="secondary grow"
            disabled={busy || (d.planes.length < 2 && (d.timepoints?.length ?? 1) < 2 && d.names.length < 2)}
            onClick={() => void runDrift()}
          >
            2D Drift Correct
          </button>
          <button className="secondary grow" disabled={busy} onClick={() => void runFlatField()}>
            Auto Flat-Field
          </button>
        </div>
        <button
          className="secondary"
          disabled={busy}
          onClick={() => pickLocalFile('.tif,.tiff,.png,.jpg,.jpeg', (f) => void runFlatField(f))}
        >
          Load Flat-Field Reference…
        </button>
        {d.names.length >= 2 && (
          <>
            <Slider
              name="Cross-channel bleed-through"
              min={0}
              max={0.45}
              step={0.01}
              value={bleed}
              set={setBleed}
            />
            <button className="secondary" disabled={busy} onClick={() => void runSpectralUnmix()}>
              NNLS Spectral Unmix ({d.names.length} ch)
            </button>
          </>
        )}
        {driftInfo && <small className="mono">{driftInfo}</small>}
        {v.preprocessLabel && (
          <button className="secondary" onClick={v.resetPreprocess}>
            Reset to Raw Pixels
          </button>
        )}
      </div>
    </details>
  )
}

export function FluorescenceControls({v}:Props){
  const {s,d,change,fluorescence:f}=v
  const available=v.wasmSnap?.colocalization?.costes_status==='ok'
  return <div className="instrument">
    {d.planes.length > 1 && (
      <Toggle on={!!s.volume3d} change={(volume3d) => change({ volume3d })}>
        3D Volume MIP View
      </Toggle>
    )}
    <PreprocessingControls v={v} />
    <Toggle on={s.autoGate} change={autoGate=>change({autoGate})}>Auto-gate cells &amp; nuclei</Toggle>
    {s.autoGate&&<>
      <Segmentation v={v}/>
      {f?<small>Amber · N/C &gt; 1.5 in {f.enriched.size} of {f.valid} valid cells. Raw medians, nucleus / ring. CTCF uses {v.d.names[s.signal]} · {s.rois.some(r=>r.background)?'BG ROI mean':'image p10'} {fmt(f.bg)}.{v.scope?' Cells by centroid in ROI.':''}</small>:<small>Cell measurements unavailable.</small>}
      {v.wasmSnap?.cellTable?.length ? (
        <LinkedPlotPanel
          v={v}
          onSelectCell={(_id, cx, cy) =>
            v.camera.current({
              kind: 'Rectangle',
              x: Math.max(0, cx - 32),
              y: Math.max(0, cy - 32),
              w: 64,
              h: 64,
            })
          }
        />
      ) : null}
    </>}
    <div className="rule"/>
    <Toggle on={s.puncta} change={puncta=>change({puncta})}>Puncta overlay</Toggle>
    <Slider name="SNR threshold" min={2} max={8} step={.1} value={s.snr} set={(snr,g)=>change({snr},g)}/>
    <Toggle on={available&&s.overlap} disabled={!available} change={overlap=>change({overlap})}>Costes overlap mask</Toggle>
  </div>
}

function Scatter({v,gate}:{v:Session;gate:Gate}){
  const {s,change,d}=v
  const gesture=useRef<symbol|undefined>(undefined)
  const {min,max,cut,rows}=gate
  const width=256,height=101,left=16,top=10
  const range=max-min||1
  const sx=(value:number)=>left+width*(value-min)/range
  const area=rows.reduce((n,row)=>Math.max(n,row.cell.area_um2),1)
  const update=(gateCut:number,g?:symbol)=>change({gateCut,gatePreset:'Manual'},g)
  function drag(e:PointerEvent<SVGSVGElement>){
    if(e.type==='pointerdown'){
      gesture.current=Symbol()
      e.currentTarget.setPointerCapture(e.pointerId)
    }
    if(!gesture.current)return
    const p=new DOMPoint(e.clientX,e.clientY).matrixTransform(e.currentTarget.getScreenCTM()!.inverse())
    update(clamp(min+(p.x-left)*range/width,min,max),gesture.current)
  }
  return <div className="gate-plot">
    <div className="row"><small>Area ({effectivePixelSize(d, s) ? 'µm²' : 'px²'}) ↑</small><small className="mono">≥ {fmt(cut)}</small></div>
    <svg viewBox="0 0 288 132" aria-label="Single-cell scatter plot" onPointerDown={drag} onPointerMove={drag}
      onLostPointerCapture={()=>{gesture.current=undefined}}>
      <rect x={sx(cut)} y={top} width={Math.max(0,left+width-sx(cut))} height={height} fill={gateColors.positive} opacity=".08"/>
      {[0,.5,1].map(n=><path key={n} stroke="var(--rim)" d={'M16 '+(top+n*height)+'h256'}/>)}
      {rows.map(({cell,value})=>value!=null&&Number.isFinite(value)&&<circle key={cell.cell_id} cx={sx(value)} cy={top+height*(1-cell.area_um2/area)} r={v.selectedId===cell.cell_id?4:2.2} fill={gate.positive.has(cell.cell_id)?gateColors.positive:gateColors.negative} stroke={v.selectedId===cell.cell_id?'var(--text)':'none'} data-id={cell.cell_id} data-x={cell.centroid_x_px} data-y={cell.centroid_y_px}/>)}
      <line x1={sx(cut)} x2={sx(cut)} y1={top-3} y2={top+height} stroke="var(--text)" strokeDasharray="3 2"/>
      <path fill="var(--text)" d={'M'+(sx(cut)-4)+' 3h8l-4 6Z'}/>
      <g fill="var(--muted)" fontSize="10"><text x="5" y="126">{fmt(min)}</text><text x="144" y="126" textAnchor="middle">{s.gateFeature===features[0]?'Marker mean':s.gateFeature} →</text><text x="283" y="126" textAnchor="end">{fmt(max)}</text></g>
    </svg>
    <Range name="Gate threshold" min={min} max={max} value={cut} step={range/500} set={update}/>
  </div>
}

export function SpatialControls({v}:Props){
  const {s,change,gate,gateTreeResults,activeGateNode,effectivePositive,d}=v
  const effPx = effectivePixelSize(d, s)
  const chosen=gate?.rows.find(r=>r.cell.cell_id===v.selectedId)
  const [newNodeCh, setNewNodeCh] = useState(s.signal)
  const [newNodeFeat, setNewNodeFeat] = useState<Stage['gateFeature']>(features[0])

  function addGateNode(parentId: string | null) {
    const cur = s.gateTree ?? []
    const chIdx = clamp(newNodeCh, 0, d.names.length - 1)
    const chLabel = d.names[chIdx] ?? `Ch${chIdx + 1}`
    const id = 'g-' + (cur.length + 1) + '-' + Date.now().toString(36).slice(-3)
    const nextNode: GateTreeNode = {
      id,
      parentId,
      label: `${chLabel}+ (${newNodeFeat === features[0] ? 'Mean' : newNodeFeat})`,
      feature: newNodeFeat,
      channel: chIdx,
      preset: 'Otsu Auto',
      cut: 0,
    }
    change({ gateTree: [...cur, nextNode], activeGateNodeId: id })
  }

  function removeGateNode(id: string) {
    const cur = s.gateTree ?? []
    const drop = new Set<string>([id])
    let added = true
    while (added) {
      added = false
      for (const n of cur) {
        if (n.parentId && drop.has(n.parentId) && !drop.has(n.id)) {
          drop.add(n.id)
          added = true
        }
      }
    }
    change({
      gateTree: cur.filter((n) => !drop.has(n.id)),
      activeGateNodeId: s.activeGateNodeId && drop.has(s.activeGateNodeId) ? null : s.activeGateNodeId,
    })
  }

  return <div className="instrument">
    <PreprocessingControls v={v} />
    <Segmentation v={v}/>
    <div className="rule"/>
    <label className="row">Gate feature<select aria-label="Gate feature" value={s.gateFeature} onChange={e=>change({gateFeature:e.target.value as Stage['gateFeature'],gatePreset:'Otsu Auto'})}>
      {features.map(name=><option key={name}>{name}</option>)}
    </select></label>
    <div className="segment gate-presets">
      {presets.map((gatePreset) => {
        const short =
          gatePreset === 'Otsu Auto'
            ? 'Otsu'
            : gatePreset === 'Bimodal / Valley'
              ? 'Valley'
              : gatePreset
        return (
          <button
            key={gatePreset}
            title={gatePreset}
            aria-label={gatePreset}
            aria-pressed={s.gatePreset === gatePreset}
            className={s.gatePreset === gatePreset ? 'active' : ''}
            onClick={() => change({ gatePreset, gateCut: gate?.cut ?? 0 })}
          >
            {short}
          </button>
        )
      })}
    </div>
    {gate&&gate.valid>0?<Scatter v={v} gate={gate}/>:<small>No valid measurements for this gate.</small>}
    {gate?.fallback&&<small>No distinct valley. Using Otsu.</small>}
    {gate&&<div className="gate-summary">
      <div><i style={{background:gateColors.positive}}/>+ {(effectivePositive ?? gate.positive).size} <i style={{background:gateColors.negative}}/>− {gate.rows.length - (effectivePositive ?? gate.positive).size} · {gate.valid} valid</div>
      <div>Cross-NND + → − · median {v.wasmSnap?.crossNnd!=null?fmt(v.wasmSnap.crossNnd)+(effPx?' µm':' px'):'N/A'}</div>
    </div>}

    {gate && (
      <div className="gate-tree" aria-label="Hierarchical multi-marker gate tree">
        <div className="row">
          <small>Hierarchical Gate Tree</small>
          <button
            className={!s.activeGateNodeId ? 'active' : 'secondary'}
            onClick={() => change({ activeGateNodeId: null })}
          >
            All ({gate.rows.length})
          </button>
        </div>
        {gateTreeResults.map((item) => (
          <div
            key={item.node.id}
            className="row"
            style={{ paddingLeft: item.depth * 10 }}
          >
            <button
              className={'grow text-left truncate ' + (s.activeGateNodeId === item.node.id ? 'active' : 'secondary')}
              onClick={() =>
                change({
                  activeGateNodeId: s.activeGateNodeId === item.node.id ? null : item.node.id,
                })
              }
              title={`${item.count} cells · ${item.pctOfParent.toFixed(1)}% of parent · ${item.pctOfTotal.toFixed(1)}% of total`}
            >
              {item.node.label} · {item.count} ({item.pctOfParent.toFixed(0)}%p / {item.pctOfTotal.toFixed(0)}%t)
            </button>
            <button
              className="secondary"
              title="Add child gate under this node"
              onClick={() => addGateNode(item.node.id)}
            >
              +
            </button>
            <button
              className="secondary"
              title="Delete gate node"
              onClick={() => removeGateNode(item.node.id)}
            >
              ×
            </button>
          </div>
        ))}
        <div className="row">
          <select
            aria-label="New gate channel"
            className="grow"
            value={clamp(newNodeCh, 0, Math.max(0, d.names.length - 1))}
            onChange={(e) => setNewNodeCh(+e.target.value)}
          >
            {d.names.map((n, idx) => (
              <option key={idx} value={idx}>
                {n}
              </option>
            ))}
          </select>
          <select
            aria-label="New gate feature"
            value={newNodeFeat}
            onChange={(e) => setNewNodeFeat(e.target.value as Stage['gateFeature'])}
          >
            {features.map((f) => (
              <option key={f} value={f}>
                {f === features[0] ? 'Mean' : f}
              </option>
            ))}
          </select>
          <button
            className="secondary"
            onClick={() => addGateNode(s.activeGateNodeId ?? null)}
          >
            + Gate
          </button>
        </div>
      </div>
    )}

    {chosen&&gate?<div className="inspection" data-testid="cell-inspection">
      <strong>Cell #{chosen.cell.cell_id} · Gate {(effectivePositive ?? gate.positive).has(v.selectedId)?'+':gate.negative.has(v.selectedId)?'−':'N/A'}</strong>
      <div>Area {fmt(chosen.cell.area_um2)} {effPx?'µm²':'px²'} · Circularity {fmt(chosen.cell.circularity)}</div>
      Marker Mean {fmt(chosen.marker)} · {d.names[s.signal]}
    </div>:<small>Select a cell to inspect it. Graph links six nearest centroids.</small>}
    {gate&&<div className="row export-gate">Export {activeGateNode ? activeGateNode.node.label : 'Gated Cells'}
      <button className="secondary" aria-label="Export Gated Cells TSV" disabled={!(effectivePositive ?? gate.positive).size} onClick={()=>exportGated(d,s,gate,false,effectivePositive,activeGateNode?'gated-tree':'gated-cells',activeGateNode,v.ratios)}>TSV</button>
      <button className="secondary" aria-label="Export Gated Cells FlowCyto FCS" disabled={!(effectivePositive ?? gate.positive).size} onClick={()=>exportGated(d,s,gate,true,effectivePositive,activeGateNode?'gated-tree':'gated-cells',activeGateNode,v.ratios)}>FlowCyto FCS</button>
    </div>}
    <div className="row">Ripley scope<div className="segment">{['All cells','Gated (+)'].map((name,i)=><button key={name} aria-pressed={s.gatedRipley===!!i} className={s.gatedRipley===!!i?'active':''} onClick={()=>change({gatedRipley:!!i})}>{name}</button>)}</div></div>
    {s.gatedRipley&&gate&&(effectivePositive ?? gate.positive).size<2&&<small>Ripley requires at least two positive cells.</small>}
    <LinkedPlotPanel
      v={v}
      onSelectCell={(_id, cx, cy) =>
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
}

export function HistologyControls({v}:Props){
  const {s,change}=v,h=v.wasmSnap?.histology?.report
  const sw0 = s.stainSwatches?.[0]
  const sw1 = s.stainSwatches?.[1]
  return <div className="instrument">
    <div className="card stack">
      <div className="row">
        <small>Custom Stain Eyedropper (WASM)</small>
        {s.customStainMatrix && (
          <button
            className="secondary"
            onClick={() => change({ customStainMatrix: undefined, stainSwatches: undefined, stainPickSlot: null })}
          >
            Reset Vectors
          </button>
        )}
      </div>
      <div className="row">
        <button
          className={s.stainPickSlot === 0 ? 'active grow' : 'secondary grow'}
          onClick={() => change({ stainPickSlot: s.stainPickSlot === 0 ? null : 0 })}
        >
          {sw0 && <i className="roi-dot" style={{ background: `rgb(${sw0.join(',')})` }} />}
          Pick Stain 1
        </button>
        <button
          className={s.stainPickSlot === 1 ? 'active grow' : 'secondary grow'}
          onClick={() => change({ stainPickSlot: s.stainPickSlot === 1 ? null : 1 })}
        >
          {sw1 && <i className="roi-dot" style={{ background: `rgb(${sw1.join(',')})` }} />}
          Pick Stain 2
        </button>
      </div>
      {s.customStainMatrix && (
        <small className="mono">
          Custom Macenko-OD matrix active
          {sw0 ? ` · S1(${sw0.join(',')})` : ''}
          {sw1 ? ` · S2(${sw1.join(',')})` : ''}
        </small>
      )}
    </div>
    <Toggle on={s.showTiers} change={showTiers=>change({showTiers})}>4-tier positivity overlay</Toggle>
    <Toggle on={s.tissueOutline} change={tissueOutline=>change({tissueOutline})}>Tissue mask outline</Toggle>
    {s.tiers.map((value,i)=><Slider key={i} name={(h?.stain_names[1]??'Target')+' OD '+(i+1)+'+'} min={i?s.tiers[i-1]:0} max={i===2?2:s.tiers[i+1]} step={.01} value={value}
      set={(x,g)=>{const tiers:[number,number,number]=[...s.tiers];tiers[i]=x;change({tiers},g)}}/>)}
    {h&&h.tissue_area_px>0&&<>
      <div className="tier-bar" aria-label="4-tier stacked breakdown">{h.pixel_tier_counts.map((n,i)=><div key={i} style={{width:100*n/h.tissue_area_px+'%',background:tierColors[i]}} data-pixels={n}/>)}</div>
      <div className="tier-legend">{h.pixel_tier_counts.map((n,i)=><div key={i}><i style={{background:tierColors[i]}}/>{i?i+'+':'0'}<strong>{(100*n/h.tissue_area_px).toFixed(1)}%</strong></div>)}</div>
    </>}
  </div>
}

export function ColonyControls({v}:Props){
  const {colonies:c,s,change}=v
  if(!c)return null
  return <div className="instrument">
    <Slider name="Min area (px²)" min={0} max={c.max} value={c.min} set={(minArea,g)=>change({minArea,mask:true},g)}/>
    <Slider name="Max area (px²)" min={c.min} max={c.limit} value={c.max} set={(maxArea,g)=>change({maxArea,mask:true},g)}/>
    <Slider name="Min circularity" min={0} max={1} step={.01} value={s.minCirc} set={(minCirc,g)=>change({minCirc,mask:true},g)}/>
    <small>Solid · accepted. Dashed · rejected. Circularity uses 4πA/P² with pixel-edge perimeter. Plate statistics use all detections.</small>
  </div>
}

export function LaneControls({v}:Props){
  const {s,change}=v,lanes=v.wasmSnap?.blot?.lanes
  const [curveLane, setCurveLane] = useState(0)
  const [curveConc, setCurveConc] = useState('10')
  const [curveFit, setCurveFit] = useState<LinearStandardCurve | null>(null)

  const points = s.standardCurve ?? []
  const areas = v.wasmSnap?.integratedAreas ?? lanes?.map((l) => l.total_integrated_area) ?? []

  useEffect(() => {
    if (points.length < 2 || !areas.length) {
      setCurveFit(null)
      return
    }
    const xs = points.map((p) => p.concentration)
    const ys = points.map((p) => areas[clamp(p.lane, 0, areas.length - 1)] ?? 0)
    let active = true
    void runStandardCurveWasm(xs, ys)
      .then((res) => {
        if (active) setCurveFit(res)
      })
      .catch(() => {
        if (active) setCurveFit(null)
      })
    return () => {
      active = false
    }
  }, [points, areas])

  if(!lanes?.length)return null
  const current=clamp(s.traceLane,0,lanes.length-1)
  const excluded=s.excluded.includes(current)
  const hasLaneEdits = s.laneAdjustments && Object.keys(s.laneAdjustments).length > 0

  async function loadPairedTpn(file: File) {
    try {
      const tpnDs = await openSource(file)
      const tpnPlane = tpnDs.planes[0]![0]!
      const rep = await runBlotDensitometryWasm(tpnPlane, tpnDs.width, tpnDs.height)
      const tpnAreas = rep.lanes.map((l) => l.total_integrated_area)
      if (!tpnAreas.length) throw Error('No total-protein lanes detected in paired blot')
      change({ tpnAreas, tpnName: file.name })
      v.u.notify(`Computed ${tpnAreas.length} TPN lanes from ${file.name} (Rust WASM)`)
    } catch (err) {
      v.u.notify('Paired TPN failed: ' + (err instanceof Error ? err.message : String(err)))
    }
  }

  return <div className="instrument">
    <Toggle on={s.laneOverlay} change={laneOverlay=>change({laneOverlay})}>Show lanes &amp; bands</Toggle>
    <div className="segment lane-pills">{lanes.map((_,i)=><button key={i} aria-pressed={i===current} className={i===current?'active':''} onClick={()=>change({traceLane:i})}>L{i+1}{s.excluded.includes(i)?' ×':''}</button>)}</div>
    <label className="row">Control / Reference Lane<select aria-label="Control / Reference Lane" value={s.reference} onChange={e=>change({reference:+e.target.value})}>
      {lanes.map((_,i)=><option key={i} disabled={s.excluded.includes(i)} value={i}>L{i+1}</option>)}
    </select></label>
    <div className="row">
      <button aria-pressed={excluded} className={excluded?'active grow':'secondary grow'} disabled={!excluded&&s.excluded.length>=lanes.length-1}
        onClick={()=>v.exclude(excluded?s.excluded.filter(i=>i!==current):[...s.excluded,current])}>Exclude lane (×)</button>
      {hasLaneEdits && (
        <button className="secondary" onClick={() => change({ laneAdjustments: undefined })}>
          Reset edits
        </button>
      )}
    </div>
    <small>Drag lane top dot to nudge · Alt+Click add band · Alt+Shift+Click remove. Fold change uses integrated peak area vs L{s.reference+1}.</small>

    <details className="card">
      <summary>Standard Curve (ng/µg · WASM)</summary>
      <div className="stack" style={{ marginTop: 6 }}>
        <div className="row">
          <select aria-label="Standard lane" value={clamp(curveLane, 0, lanes.length - 1)} onChange={(e) => setCurveLane(+e.target.value)}>
            {lanes.map((_, i) => (
              <option key={i} value={i}>
                L{i + 1}
              </option>
            ))}
          </select>
          <input
            aria-label="Known concentration"
            type="number"
            min="0"
            step="any"
            className="grow"
            placeholder="ng"
            value={curveConc}
            onChange={(e) => setCurveConc(e.target.value)}
          />
          <button
            className="secondary"
            onClick={() => {
              const conc = parseFloat(curveConc)
              if (!Number.isFinite(conc) || conc < 0) return
              const next = [...points.filter((p) => p.lane !== curveLane), { lane: curveLane, concentration: conc }]
              change({ standardCurve: next })
            }}
          >
            + Add
          </button>
        </div>
        {points.map((pt) => (
          <div key={pt.lane} className="row">
            <small className="mono grow">
              L{pt.lane + 1} · {pt.concentration} ng · area {fmt(areas[pt.lane] ?? 0)}
            </small>
            <button
              className="secondary"
              onClick={() => change({ standardCurve: points.filter((p) => p.lane !== pt.lane) })}
            >
              ×
            </button>
          </div>
        ))}
        {curveFit && (
          <div className="stack">
            <small className="mono">
              y = {fmt(curveFit.slope)}x + {fmt(curveFit.intercept)} · R² {curveFit.r_squared.toFixed(4)}
            </small>
            {Math.abs(curveFit.slope) > 1e-9 && (
              <small className="mono">
                L{current + 1} est: {fmt(((areas[current] ?? 0) - curveFit.intercept) / curveFit.slope)} ng
              </small>
            )}
          </div>
        )}
      </div>
    </details>

    <details className="card">
      <summary>Paired TPN Blot Normalization</summary>
      <div className="stack" style={{ marginTop: 6 }}>
        <div className="row">
          <button
            className="secondary grow"
            onClick={() => pickLocalFile('.tif,.tiff,.png,.jpg,.jpeg,.gel', (f) => void loadPairedTpn(f))}
          >
            Load Stain-Free / Ponceau…
          </button>
          {s.tpnAreas && (
            <button className="secondary" onClick={() => change({ tpnAreas: undefined, tpnName: undefined })}>
              Clear
            </button>
          )}
        </div>
        {s.tpnAreas && (
          <>
            <small className="mono">{s.tpnName}</small>
            <table>
              <thead>
                <tr>
                  <th>Lane</th>
                  <th>Target</th>
                  <th>TPN</th>
                  <th>Ratio</th>
                </tr>
              </thead>
              <tbody>
                {lanes.map((_, idx) => {
                  const tVal = areas[idx] ?? 0
                  const pVal = s.tpnAreas?.[idx] ?? 0
                  return (
                    <tr key={idx}>
                      <td>L{idx + 1}</td>
                      <td className="mono">{fmt(tVal)}</td>
                      <td className="mono">{fmt(pVal)}</td>
                      <td className="mono">{pVal > 0 ? (tVal / pVal).toFixed(3) : 'N/A'}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </>
        )}
      </div>
    </details>
  </div>
}
