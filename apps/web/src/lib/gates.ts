import { useEffect, useMemo, useState } from 'react'
import {
  runCrossNndWasm, runDetectPunctaWasm, runSpatialMetricsWasm,
  type CellRecord, type SpatialPoint,
} from '@pixelogy/data'
import { writeFcsBinary } from '@pixelogy/core'
import type { WasmAnalysisSnapshot } from './data'
import { clamp, download, effectivePixelSize, modes, type Dataset, type GateTreeNode, type Stage } from './model'
import { csrEnvelope, percentile } from './scientific'
import { fluorescenceBackground } from './measure'

export const features = ['Marker channel intensity', 'Nuclear Area', 'Circularity', 'N/C Ratio'] as const
export const presets = ['Otsu Auto', 'Bimodal / Valley', 'Top 25%', 'Manual'] as const
export const tierColors = ['#637d98', '#f7db83', '#e7921c', '#b71d42']
export const gateColors = { positive: '#D97706', negative: '#8392a6', ring: '#0D9488' }

// Exact 1-D Otsu over sorted cell measurements. Only split distinct values.
function otsu(values: number[]) {
  const n = values.length, total = values.reduce((a,b)=>a+b,0)
  let threshold = values[0], best = -1, sum = 0
  for(let k=1;k<n;k++){
    sum += values[k-1]
    if(values[k-1] === values[k]) continue
    const between = k*(n-k)*(sum/k - (total-sum)/(n-k))**2
    if(between>best){
      best = between
      threshold = (values[k-1]+values[k])/2
    }
  }
  return threshold
}

// Use the deepest trough between peaks on opposite sides of Otsu.
// A unimodal distribution has no defensible valley. Surface the fallback.
function valley(values:number[], split:number){
  const lo=values[0], hi=values.at(-1)!
  if(hi<=lo) return
  const n=clamp(Math.ceil(Math.sqrt(values.length)*2),8,64), width=(hi-lo)/n
  const counts=new Float64Array(n)
  for(const v of values) counts[Math.min(n-1,Math.floor((v-lo)/width))]++
  const smooth=counts.map((v,i)=>2*v+(counts[i-1]??0)+(counts[i+1]??0))
  const peaks=Array.from(smooth.keys()).filter(i=>smooth[i]>(smooth[i-1]??0)&&smooth[i]>=(smooth[i+1]??0))
  const byHeight=peaks.sort((a,b)=>smooth[b]-smooth[a])
  const left=byHeight.find(i=>lo+(i+.5)*width<split), right=byHeight.find(i=>lo+(i+.5)*width>=split)
  if(left===undefined||right===undefined||right<=left+1) return
  let trough=left+1
  for(let i=left+2;i<right;i++) if(smooth[i]<smooth[trough]) trough=i
  if(smooth[trough]<Math.min(smooth[left],smooth[right])) return lo+(trough+.5)*width
}

function classify(cells: CellRecord[], ratios: Map<number, number>, channel:string, feature:Stage['gateFeature'], preset:Stage['gatePreset'], manual:number){
  const rows=cells.map(cell=>{
    const marker=cell.intensities[channel]?.whole_cell.mean
    const value=feature===features[0]?marker:feature===features[1]?cell.nucleus_area_um2:feature===features[2]?cell.circularity:ratios.get(cell.cell_id)
    return {cell,marker,value}
  })
  const sorted=rows.flatMap(r=>r.value!=null && Number.isFinite(r.value)?[r.value]:[]).sort((a,b)=>a-b)
  const min=sorted[0]??0, max=sorted.at(-1)??0
  const split=otsu(sorted)??0
  const trough=preset===presets[1]?valley(sorted,split):undefined
  const cut=preset==='Manual'?clamp(manual,min,max):preset==='Top 25%'&&sorted.length?percentile(sorted,.75):trough??split
  const positive=new Set<number>(), negative=new Set<number>()
  for(const {cell,value} of rows){
    if(value==null||!Number.isFinite(value)) continue
    ;(value>=cut?positive:negative).add(cell.cell_id)
  }
  return {rows,min,max,cut,positive,negative,valid:sorted.length,fallback:preset===presets[1]&&trough===undefined}
}
export type Gate = ReturnType<typeof classify>

export interface GateTreeNodeResult {
  node: GateTreeNode
  depth: number
  parentCount: number
  count: number
  pctOfParent: number
  pctOfTotal: number
  positive: Set<number>
  cut: number
  min: number
  max: number
}

export function evaluateGateTree(
  cells: CellRecord[],
  ratios: Map<number, number>,
  names: string[],
  tree: GateTreeNode[],
): GateTreeNodeResult[] {
  const total = cells.length
  if (!total || !tree.length) return []
  const byId = new Map<string, GateTreeNodeResult>()
  const out: GateTreeNodeResult[] = []

  function visit(parentId: string | null, depth: number) {
    for (const node of tree) {
      if (node.parentId !== parentId) continue
      const parentSet = parentId ? byId.get(parentId)?.positive : undefined
      const subset = parentSet ? cells.filter((c) => parentSet.has(c.cell_id)) : cells
      const parentCount = subset.length
      const chName = names[clamp(node.channel, 0, Math.max(0, names.length - 1))] ?? names[0] ?? ''
      const res = classify(subset, ratios, chName, node.feature, node.preset, node.cut)
      const count = res.positive.size
      const entry: GateTreeNodeResult = {
        node,
        depth,
        parentCount,
        count,
        pctOfParent: parentCount > 0 ? (100 * count) / parentCount : 0,
        pctOfTotal: total > 0 ? (100 * count) / total : 0,
        positive: res.positive,
        cut: res.cut,
        min: res.min,
        max: res.max,
      }
      byId.set(node.id, entry)
      out.push(entry)
      visit(node.id, depth + 1)
    }
  }
  visit(null, 0)
  return out
}

// Group by Rust watershed ID, including when adjacent colonies touch.
// Perimeter is the exposed four-neighbour pixel-edge length.
export function colonyShapes(mask:Uint32Array, width:number) {
  const objects=new Map<number,{area:number; perimeter:number}>()
  for(let i=0;i<mask.length;i++){
    const id=mask[i]
    if(!id) continue
    let shape=objects.get(id)
    if(!shape) objects.set(id,shape={area:0,perimeter:0})
    shape.area++
    if(! (i%width)||mask[i-1]!==id) shape.perimeter++
    if((i+1)%width===0||mask[i+1]!==id) shape.perimeter++
    if(mask[i-width]!==id) shape.perimeter++
    if(mask[i+width]!==id) shape.perimeter++
  }
  return Array.from(objects,([id,{area,perimeter}])=>({id,area,circularity:4*Math.PI*area/perimeter**2}))
}

function useResult<T>(compute:(()=>Promise<T>)|undefined, delay=0){
  const [result,set]=useState<{compute:typeof compute;data:T}>()
  useEffect(()=>{
    if(!compute) return
    let current=true
    const id=window.setTimeout(()=>{
      void compute().then(data=>{if(current)set({compute,data})}).catch(()=>{if(current)set(undefined)})
    },delay)
    return ()=>{current=false;clearTimeout(id)}
  },[compute,delay])
  return result?.compute===compute?result?.data:undefined
}

function point(c:CellRecord):SpatialPoint {
  return {id:c.cell_id,x_um:c.centroid_x_um,y_um:c.centroid_y_um}
}

export function useGates(d:Dataset,s:Stage,snap?:WasmAnalysisSnapshot){
  const {width,height,mode}=d
  const [selectedId,inspect]=useState(0)
  useEffect(()=>inspect(0),[snap?.segmentation?.labelsSha256])
  const signal=d.planes[s.z][s.signal], name=d.names[s.signal]
  const ratios=useMemo(()=>{
    const out=new Map<number,number>()
    for(const c of snap?.ratios??[]){
      if(c.cyto_area_px>0 && c.cyto_median>0 && c.nc_ratio!==null && Number.isFinite(c.nc_ratio)){
        out.set(c.cell_id,c.nc_ratio)
      }
    }
    return out
  },[snap?.ratios])
  const gate=useMemo(()=>mode===modes[2] && snap?.cellTable?classify(snap.cellTable,ratios,name,s.gateFeature,s.gatePreset,s.gateCut):undefined,[mode,snap?.cellTable,ratios,name,s.gateFeature,s.gatePreset,s.gateCut])
  const gateTreeResults=useMemo(()=>mode===modes[2] && snap?.cellTable && s.gateTree?.length?evaluateGateTree(snap.cellTable,ratios,d.names,s.gateTree):[],[mode,snap?.cellTable,ratios,d.names,s.gateTree])
  const activeGateNode=useMemo(()=>s.activeGateNodeId?gateTreeResults.find(n=>n.node.id===s.activeGateNodeId):undefined,[gateTreeResults,s.activeGateNodeId])
  const effectivePositive=activeGateNode?.positive ?? gate?.positive
  const crossNnd=useResult(useMemo(()=>{
    if(!gate||!effectivePositive?.size) return
    const neg=new Set<number>()
    for(const r of gate.rows)if(!effectivePositive.has(r.cell.cell_id))neg.add(r.cell.cell_id)
    if(!neg.size) return
    const get=(ids:Set<number>)=>gate.rows.filter(r=>ids.has(r.cell.cell_id)).map(r=>point(r.cell))
    return async()=>(await runCrossNndWasm(get(effectivePositive),get(neg))).median_nnd_um
  },[gate,effectivePositive]))
  const subset=s.gatedRipley?effectivePositive:undefined
  const effPx=effectivePixelSize(d,s)
  const ripley=useResult(useMemo(()=>{
    if(mode!==modes[2]||!snap?.cellTable) return
    const pointsA=snap.cellTable.filter(c=>!subset||subset.has(c.cell_id)).map((c):[number,number]=>[c.centroid_x_um,c.centroid_y_um])
    if(pointsA.length<2 || pointsA.length>5000) return
    const pixelSizeUm=effPx??1, seed=d.seed??42,step=Math.min(width,height)*pixelSizeUm/60
    return async()=>{
      const result=await runSpatialMetricsWasm({pointsA,tissueMask:new Uint8Array(width*height).fill(1),maskWidth:width,maskHeight:height,pixelSizeUm,radiiUm:Array.from({length:12},(_,i)=>(i+1)*step),seed})
      csrEnvelope(result,width*pixelSizeUm,height*pixelSizeUm,seed)
      return result
    }
  },[subset,snap?.cellTable,mode,width,height,effPx,d.seed]),subset?80:0)
  const chA=d.planes[s.z][s.channelA]
  const detections=useResult(useMemo(()=>mode===modes[1]?()=>runDetectPunctaWasm(chA,width,height,{min_snr:s.snr}):undefined,[mode,chA,width,height,s.snr]))
  const mask=snap?.scopeMask
  const puncta=useMemo(()=>mask?detections?.filter(p=>mask[Math.round(p.y)*width+Math.round(p.x)]):detections,[detections,mask,width])
  const bg=useMemo(()=>mode===modes[1]&&s.autoGate?fluorescenceBackground(signal,width,s.rois):undefined,[signal,width,mode,s.autoGate,s.rois])
  const fluorescence=useMemo(()=>{
    if(bg===undefined||!snap?.cellTable||!snap.segmentation)return
    const labels=snap.segmentation.wholeCellLabels
    const cells=snap.cellTable.filter(c=>!mask||mask[Math.round(c.centroid_y_px)*width+Math.round(c.centroid_x_px)])
    const ids=new Set(cells.map(c=>c.cell_id))
    const ctcf=cells.map(c=>c.intensities[name].whole_cell).map(a=>a.integrated-a.pixel_count*bg).filter(Number.isFinite)
    const valid=[...ratios].filter(([id])=>ids.has(id))
    const enriched=new Set(valid.filter(([,r])=>r>1.5).map(([id])=>id))
    const assigned=labels&&puncta?.filter(p=>ids.has(labels[Math.round(p.y)*width+Math.round(p.x)])).length
    return {ids,bg,enriched,valid:valid.length,median:valid.length?percentile(valid.map(([,r])=>r).sort((a,b)=>a-b),.5):NaN,
      mean:ctcf.reduce((a,b)=>a+b,0)/ctcf.length,perCell:assigned===undefined?undefined:assigned/cells.length}
  },[bg,snap?.cellTable,snap?.segmentation,mask,width,name,ratios,puncta])
  const shapes=useMemo(()=>snap?.colonyMask?colonyShapes(snap.colonyMask,width):undefined,[snap?.colonyMask,width])
  const colonies=useMemo(()=>{
    if(!shapes||s.spheroid||s.manualColony) return
    const limit=shapes.reduce((m,c)=>Math.max(m,c.area),1)
    const min=Math.min(limit,s.minArea),max=clamp(s.maxArea??limit,min,limit)
    const accepted=new Set(shapes.filter(c=>c.area>=min&&c.area<=max&&c.circularity>=s.minCirc).map(c=>c.id))
    return {shapes,limit,min,max,accepted}
  },[shapes,s.spheroid,s.manualColony,s.minArea,s.maxArea,s.minCirc])
  const wasmSnap=useMemo(()=>snap&&({...snap,ripley,crossNnd,puncta,punctaCount:puncta?.length}),[snap,ripley,crossNnd,puncta])
  return {gate,gateTreeResults,activeGateNode,effectivePositive,ratios,selectedId,inspect,fluorescence,colonies,wasmSnap}
}

export function buildGatedExportTable(
  d: Dataset,
  s: Stage,
  gate: Gate,
  overrideIds?: Set<number>,
  activeNode?: GateTreeNodeResult,
  ratios?: Map<number, number>,
): { columns: string[]; rows: number[][] } {
  const effPx = effectivePixelSize(d, s)
  const unit = effPx ? 'um' : 'px'
  const ids = activeNode?.positive ?? overrideIds ?? gate.positive
  const chIdx = activeNode
    ? clamp(activeNode.node.channel, 0, Math.max(0, d.names.length - 1))
    : clamp(s.signal, 0, Math.max(0, d.names.length - 1))
  const chName = d.names[chIdx] ?? d.names[0] ?? ''
  const feature = activeNode ? activeNode.node.feature : s.gateFeature
  const cut = activeNode ? activeNode.cut : gate.cut
  const featShort = ['Mean', 'Nucleus', 'Circularity', 'NC'][features.indexOf(feature)] ?? 'Gate'
  const columns = [
    'CellID',
    'X_' + unit,
    'Y_' + unit,
    'Area_' + unit + '2',
    'NuclearArea_' + unit + '2',
    'Circularity',
    'Mean_C' + (chIdx + 1),
    featShort + '_GateValue',
    'Threshold',
  ]
  const rows = gate.rows
    .filter((r) => ids.has(r.cell.cell_id))
    .map(({ cell: c, marker, value }) => {
      const chMarker = activeNode ? c.intensities[chName]?.whole_cell.mean : marker
      const gateValue = activeNode
        ? feature === features[0]
          ? chMarker
          : feature === features[1]
            ? c.nucleus_area_um2
            : feature === features[2]
              ? c.circularity
              : ratios?.get(c.cell_id)
        : value
      return [
        c.cell_id,
        c.centroid_x_um,
        c.centroid_y_um,
        c.area_um2,
        c.nucleus_area_um2,
        c.circularity,
        chMarker ?? 0,
        gateValue ?? 0,
        cut,
      ]
    })
  return { columns, rows }
}

export function exportGated(
  d: Dataset,
  s: Stage,
  gate: Gate,
  fcs: boolean,
  overrideIds?: Set<number>,
  prefix = 'gated-cells',
  activeNode?: GateTreeNodeResult,
  ratios?: Map<number, number>,
) {
  const effPx = effectivePixelSize(d, s)
  const { columns, rows } = buildGatedExportTable(d, s, gate, overrideIds, activeNode, ratios)
  if (!rows.length) return
  if (!fcs) return download(prefix + '.tsv', [columns, ...rows].map((row) => row.join('\t')).join('\n'))
  const { bytes } = writeFcsBinary({
    fcsVersion: '3.1',
    delimiter: '|',
    parameters: columns.map((shortName) => ({ shortName, displayName: shortName })),
    events: Float32Array.from(rows.flat()),
    provenance:
      effPx && d.sha256
        ? {
            imageId: 'source-' + d.sha256.slice(0, 12),
            imageSha256: d.sha256,
            pixelSizeUm: effPx,
            widthUm: d.width * effPx,
            heightUm: d.height * effPx,
          }
        : undefined,
  })
  download(prefix + '.fcs', new Blob([bytes.slice().buffer]))
}
