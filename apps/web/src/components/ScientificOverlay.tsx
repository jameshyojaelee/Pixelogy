import { useLayoutEffect, useMemo, useRef } from 'react'
import type { CellRecord } from '@pixelogy/data'
import type { ViewportCamera } from '@pixelogy/gpu'
import type { Session } from '../studio'
import { modes, clamp } from '../lib/model'
import { gateColors, tierColors } from '../lib/gates'
import { BRUSH_CLASS_PALETTE } from './PixelClassifierPanel'
import { useProofreadBridge } from './MaskProofreadToolbar'
import {
  evaluateSpatialColormap,
  useSpatialOverlayBridge,
  type SpatialOmicsOverlayData,
} from './SpatialOmicsPanel'

// Image coordinates everywhere below. Trace the outer edges of labeled pixels
// once per segmentation, never an interpolated or contrast-adjusted bitmap.
function outlines(labels:Uint32Array|Uint8Array|undefined,w:number) {
  const paths=new Map<number,Path2D>()
  if(!labels)return paths
  for(let i=0;i<labels.length;i++){
    const id=labels[i]
    if(!id)continue
    const x=i%w,y=Math.floor(i/w)
    let path=paths.get(id)
    if(!path)paths.set(id,path=new Path2D())
    if(!x||labels[i-1]!==id){path.moveTo(x,y);path.lineTo(x,y+1)}
    if(x===w-1||labels[i+1]!==id){path.moveTo(x+1,y);path.lineTo(x+1,y+1)}
    if(labels[i-w]!==id){path.moveTo(x,y);path.lineTo(x+1,y)}
    if(labels[i+w]!==id){path.moveTo(x,y+1);path.lineTo(x+1,y+1)}
  }
  return paths
}

function neighbors(cells:CellRecord[]){
  const path=new Path2D()
  // Keep only the six closest candidates for each cell, deduplicate reciprocal edges.
  const edges=new Set<number>()
  for(let i=0;i<cells.length;i++){
    const a=cells[i],nearest:{j:number;dist:number}[]=[]
    for(let j=0;j<cells.length;j++){
      if(i===j)continue
      const b=cells[j],dist=(a.centroid_x_px-b.centroid_x_px)**2+(a.centroid_y_px-b.centroid_y_px)**2
      if(nearest.length===6&&dist>=nearest[5].dist)continue
      const index=nearest.findIndex(p=>dist<p.dist)
      nearest.splice(index<0?nearest.length:index,0,{j,dist})
      if(nearest.length>6)nearest.pop()
    }
    for(const {j} of nearest){
      const key=Math.min(i,j)*cells.length+Math.max(i,j)
      if(edges.has(key))continue
      edges.add(key)
      path.moveTo(a.centroid_x_px+.5,a.centroid_y_px+.5)
      path.lineTo(cells[j].centroid_x_px+.5,cells[j].centroid_y_px+.5)
    }
  }
  return {path,count:edges.size}
}

function raster(w:number,h:number,color:(i:number)=>number){
  const layer=document.createElement('canvas')
  layer.width=w;layer.height=h
  const ctx=layer.getContext('2d')!,pixels=ctx.createImageData(w,h)
  let count=0
  for(let i=0;i<w*h;i++){
    const c=color(i)
    if(!c)continue
    count++
    pixels.data[i*4]=c>>16
    pixels.data[i*4+1]=(c>>8)&255
    pixels.data[i*4+2]=c&255
    pixels.data[i*4+3]=255
  }
  ctx.putImageData(pixels,0,0)
  return {layer,count}
}

function drawLanes(ctx:CanvasRenderingContext2D,v:Session,zoom:number){
  const {s,d,wasmSnap}=v,lanes=wasmSnap?.blot?.lanes
  if(!lanes)return
  const unit=1/zoom
  ctx.font='600 '+11*unit+'px -apple-system, sans-serif'
  ctx.textAlign='center'
  const label=(text:string,x:number,y:number)=>{
    ctx.lineWidth=3*unit
    ctx.strokeStyle='#101216'
    ctx.strokeText(text,x,y)
    ctx.fillStyle='#fff'
    ctx.fillText(text,x,y)
  }
  lanes.forEach(({lane,peaks},index)=>{
    const adj = s.laneAdjustments?.[index]
    const dx = adj?.dx ?? 0
    const half=lane.lane_width_px/2, spine=lane.spine_x, selected=index===s.traceLane
    const excluded=s.excluded.includes(index)
    if(s.laneOverlay){
      const corridor=new Path2D()
      spine.forEach((x,y)=>corridor.lineTo(x+dx-half+.5,y+.5))
      for(let y=spine.length-1;y>=0;y--) corridor.lineTo(spine[y]+dx+half+.5,y+.5)
      corridor.closePath()
      ctx.fillStyle=selected?'#0d94882b':'#64748b0d'
      ctx.fill(corridor)
      ctx.strokeStyle=selected?'#0d9488':'#637588b0'
      ctx.lineWidth=(selected?1.5:.8)*unit
      ctx.stroke(corridor)
      const removed = adj?.removedPeaks ?? []
      const added = adj?.addedPeaks ?? []
      const visiblePeaks = peaks.filter(
        (pk) =>
          !removed.some((ry) => Math.abs(ry - pk.center_y) <= 10) &&
          !added.some((ay) => Math.abs(ay - pk.center_y) < 1e-3),
      )
      for(const peak of visiblePeaks){
        const y=peak.center_y,x=spine[clamp(Math.round(y),0,spine.length-1)]+dx+.5
        ctx.strokeStyle=selected?'#eaa43b':'#10998f'
        ctx.lineWidth=1.5*unit
        ctx.beginPath()
        ctx.moveTo(x-half,y+.5)
        ctx.lineTo(x+half,y+.5)
        ctx.stroke()
      }
      for(const ay of adj?.addedPeaks ?? []){
        const x=spine[clamp(Math.round(ay),0,spine.length-1)]+dx+.5
        ctx.strokeStyle='#f59e0b'
        ctx.lineWidth=1.8*unit
        ctx.setLineDash([2*unit,2*unit])
        ctx.beginPath()
        ctx.moveTo(x-half,ay+.5)
        ctx.lineTo(x+half,ay+.5)
        ctx.stroke()
        ctx.setLineDash([])
      }
      label('L'+(index+1),spine[0]+dx+.5,-5*unit)
    }
    // Exclusion is independent of visibility of the analytical marks.
    if(excluded){
      const x=spine[Math.floor(d.height/2)]+dx,dy=Math.min(d.height/2,half*1.6)
      ctx.beginPath()
      for(const sign of [-1,1]){
        ctx.moveTo(x-sign*half,d.height/2-dy)
        ctx.lineTo(x+sign*half,d.height/2+dy)
      }
      ctx.strokeStyle='white';ctx.lineWidth=5*unit;ctx.stroke()
      ctx.strokeStyle='#101214';ctx.lineWidth=3*unit;ctx.stroke()
    }
  })
  if(s.laneOverlay&&d.ladder){
    ctx.textAlign='right'
    let last=-Infinity
    for(const [value,y] of [...d.ladder].sort((a,b)=>a[1]-b[1])){
      if(y-last<13*unit)continue
      label(value+(d.dna?' bp':' kDa'),-5*unit,y+3*unit)
      last=y
    }
  }
}

export function ScientificOverlay({
  v,
  view,
  spatialOverlay: spatialOverlayProp,
}: {
  v: Session
  view: ViewportCamera
  spatialOverlay?: SpatialOmicsOverlayData | null
}) {
  const ref=useRef<HTMLCanvasElement>(null)
  const {s,d,wasmSnap:snap,gate,effectivePositive,fluorescence,colonies,selectedId,advancedOverlay}=v
  const {width:w,height:h}=d
  const proofread = useProofreadBridge(d)
  const spatialBridge = useSpatialOverlayBridge(d)
  const spatialOverlay = spatialOverlayProp !== undefined ? spatialOverlayProp : spatialBridge.overlay
  const sam2PreviewMask = proofread?.snapshot.sam2PreviewMask ?? null
  const pendingMergeIds = proofread?.snapshot.state.pendingMergeIds ?? []
  const seg=snap?.segmentation,hist=snap?.histology,coloc=snap?.colocalization
  const activePos = effectivePositive ?? gate?.positive
  const nuclei=useMemo(()=>outlines(seg?.nucleiLabels,w),[seg,w])
  const rings=useMemo(()=>outlines(s.rings?seg?.wholeCellLabels:undefined,w),[seg,s.rings,w])
  const colony=useMemo(()=>outlines(snap?.colonyMask,w),[snap?.colonyMask,w])
  const outline=useMemo(()=>outlines(s.tissueOutline?hist?.tissueMask:undefined,w),[s.tissueOutline,hist,w])
  const graph=useMemo(()=>gate&&s.graph&&snap?.cellTable?neighbors(snap.cellTable):undefined,[s.graph,snap?.cellTable,!!gate])
  const slice=d.planes[s.z],scope=snap?.scopeMask
  const gap=snap?.woundMasks?.[s.t]
  const skel=advancedOverlay.skeleton
  const skelRaster=useMemo(()=>{
    if(!skel||skel.width!==w||skel.height!==h)return undefined
    return raster(w,h,i=>skel.skeletonMask[i]?0x14b8a6:0)
  },[skel,w,h])
  const showBrush = d.mode === modes[2] && s.subMode === 'classifier'
  const onnxMask = advancedOverlay.onnxMask
  const onnxRaster = useMemo(() => {
    if (!onnxMask || onnxMask.width !== w || onnxMask.height !== h || onnxMask.labels.length !== w * h)
      return undefined
    const palette = [0x0ea5e9, 0xf59e0b, 0x10b981, 0xec4899, 0x8b5cf6, 0x06b6d4]
    const r = raster(w, h, (i) => {
      const id = onnxMask.labels[i]!
      return id > 0 ? palette[(id - 1) % palette.length]! : 0
    })
    return r.count > 0 ? r : undefined
  }, [onnxMask, w, h])
  const onnxOutlines = useMemo(
    () => (onnxMask && onnxMask.width === w && onnxMask.height === h ? outlines(onnxMask.labels, w) : undefined),
    [onnxMask, w, h],
  )
  const sam2PreviewRaster = useMemo(() => {
    if (!sam2PreviewMask || sam2PreviewMask.length !== w * h) return undefined
    const r = raster(w, h, (i) => (sam2PreviewMask[i] ? 0x22d3ee : 0))
    return r.count > 0 ? r : undefined
  }, [sam2PreviewMask, w, h])
  const sam2PreviewOutline = useMemo(
    () => (sam2PreviewMask && sam2PreviewMask.length === w * h ? outlines(sam2PreviewMask, w) : undefined),
    [sam2PreviewMask, w, h],
  )
  const pendingMergeSet = useMemo(() => new Set(pendingMergeIds), [pendingMergeIds])
  const onnxSpots = advancedOverlay.onnxSpots
  const onnxRestored = advancedOverlay.onnxRestored
  const onnxRestoredRaster = useMemo(() => {
    if (
      !onnxRestored ||
      onnxRestored.width !== w ||
      onnxRestored.height !== h ||
      onnxRestored.plane.length !== w * h
    )
      return undefined
    const plane = onnxRestored.plane
    let minVal = Infinity
    let maxVal = -Infinity
    for (let i = 0; i < plane.length; i++) {
      const val = plane[i]!
      if (!Number.isFinite(val)) continue
      if (val < minVal) minVal = val
      if (val > maxVal) maxVal = val
    }
    if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) return undefined
    const span = maxVal > minVal ? maxVal - minVal : 1
    const layer = document.createElement('canvas')
    layer.width = w
    layer.height = h
    const ctx = layer.getContext('2d')!
    const pixels = ctx.createImageData(w, h)
    for (let i = 0; i < w * h; i++) {
      const raw = plane[i]!
      const g = Number.isFinite(raw) ? clamp(Math.round(((raw - minVal) / span) * 255), 0, 255) : 0
      pixels.data[i * 4] = g
      pixels.data[i * 4 + 1] = g
      pixels.data[i * 4 + 2] = g
      pixels.data[i * 4 + 3] = 255
    }
    ctx.putImageData(pixels, 0, 0)
    return { layer }
  }, [onnxRestored, w, h])
  const brushMask=v.brush.maskRef.current
  const brushRaster=useMemo(()=>{
    if(!showBrush||brushMask.length!==w*h)return undefined
    const hexMap:Record<number,number>={1:0x0ea5e9,2:0xf59e0b,3:0x10b981,4:0xec4899}
    const r=raster(w,h,i=>hexMap[brushMask[i]!]??0)
    return r.count>0?r:undefined
  },[showBrush,brushMask,v.brush.version,w,h])
  const classifier=advancedOverlay.pixelClassifier
  const classifierRaster=useMemo(()=>{
    const pred=classifier?.prediction
    if(!classifier?.showOverlay||!pred||pred.width!==w||pred.height!==h)return undefined
    if(classifier.viewMode==='prob'){
      const pMap=pred.classProbabilityMaps[clamp(classifier.probClassIdx,0,Math.max(0,pred.classProbabilityMaps.length-1))]
      if(!pMap)return undefined
      const layer=document.createElement('canvas')
      layer.width=w;layer.height=h
      const ctx=layer.getContext('2d')!,pixels=ctx.createImageData(w,h)
      for(let i=0;i<w*h;i++){
        const p=clamp(pMap[i]??0,0,1)
        if(p<0.05)continue
        // Monochrome-to-amber thermal ramp for probability P(c)
        pixels.data[i*4]=Math.round(56+199*p)
        pixels.data[i*4+1]=Math.round(189*(1-p*0.45))
        pixels.data[i*4+2]=Math.round(248*(1-p*0.85))
        pixels.data[i*4+3]=Math.round(40+215*p)
      }
      ctx.putImageData(pixels,0,0)
      return {layer,count:w*h}
    }
    const hexMap:Record<number,number>={1:0x0ea5e9,2:0xf59e0b,3:0x10b981,4:0xec4899}
    return raster(w,h,i=>hexMap[pred.classMap[i]!]??0)
  },[classifier,w,h])
  const arenaHeatmapRaster=useMemo(()=>{
    const ar=advancedOverlay.arena
    if(!ar?.showHeatmap||!ar.heatmap||!ar.width||!ar.height)return undefined
    const hm=ar.heatmap
    let mx=0
    for(let i=0;i<hm.length;i++)if(hm[i]!>mx)mx=hm[i]!
    if(mx<=0)return undefined
    const layer=document.createElement('canvas')
    layer.width=ar.width;layer.height=ar.height
    const ctx=layer.getContext('2d')!,pixels=ctx.createImageData(ar.width,ar.height)
    for(let i=0;i<ar.width*ar.height;i++){
      const n=clamp(hm[i]!/mx,0,1)
      if(n<0.05)continue
      pixels.data[i*4]=Math.round(245*n+14*(1-n))
      pixels.data[i*4+1]=Math.round(158*(1-0.5*n))
      pixels.data[i*4+2]=Math.round(40*(1-n))
      pixels.data[i*4+3]=Math.round(210*n)
    }
    ctx.putImageData(pixels,0,0)
    return {layer,w:ar.width,h:ar.height}
  },[advancedOverlay.arena])
  const mask=useMemo(()=>{
    if(hist&&s.showTiers){
      const colors=tierColors.map(c=>parseInt(c.slice(1),16))
      return raster(w,h,i=>hist.tissueMask[i]?colors[hist.tierMask[i]]:0)
    }
    if(s.overlap&&coloc?.costes_status==='ok'){
      const a=slice[s.channelA],b=slice[s.channelB]
      return raster(w,h,i=>(!scope||scope[i])&&a[i]>=coloc.costes_threshold_a&&b[i]>=coloc.costes_threshold_b?0xffcc66:0)
    }
    if(s.woundMask&&d.timepoints&&gap?.length===w*h)return raster(w,h,i=>gap[i]?0x159e98:0)
  },[hist,s.showTiers,w,h,s.overlap,coloc,slice,s.channelA,s.channelB,scope,s.woundMask,d.timepoints,gap])
  const suppressSpatialForBrush = d.mode === modes[2] && s.subMode === 'classifier'
  const tint=useMemo(()=>!suppressSpatialForBrush&&gate&&s.colorGate&&seg&&activePos?raster(w,h,i=>{
    const id=seg.nucleiLabels[i]
    return id&&activePos.has(id)?0xd97706:id&&gate.negative.has(id)?0x8392a6:id?0x8392a6:0
  }):undefined,[suppressSpatialForBrush,gate,activePos,s.colorGate,seg,w,h])
  const puncta=s.puncta?snap?.puncta:undefined
  useLayoutEffect(()=>{
    const canvas=ref.current!
    const {zoom:z,panX,panY}=view
    const scale=window.devicePixelRatio||1
    canvas.width=Math.round(canvas.clientWidth*scale)
    canvas.height=Math.round(canvas.clientHeight*scale)
    const ctx=canvas.getContext('2d')!
    ctx.setTransform(scale*z,0,0,scale*z,panX*scale,panY*scale)
    ctx.imageSmoothingEnabled=false
    if(mask||tint){
      ctx.globalAlpha=hist?0.57:tint?.count?0.38:0.42
      ctx.drawImage((mask??tint)!.layer,0,0)
      ctx.globalAlpha=1
    }
    ctx.lineJoin='round'
    ctx.lineCap='round'
    const stroke=(path:Path2D,color:string,width:number)=>{
      ctx.lineWidth=width/z;ctx.strokeStyle=color;ctx.stroke(path)
    }
    if(graph)stroke(graph.path,'#b1c6d577',.75)
    for(const path of outline.values())stroke(path,'#173745',.9)
    if(colonies&&s.mask)for(const [id,path] of colony){
      if(colonies.accepted.has(id))stroke(path,'#008574',1.3)
      else {
        ctx.setLineDash([.5,.5])
        ctx.lineCap='butt'
        stroke(path,'#878f9aac',1)
        ctx.lineCap='round'
        ctx.setLineDash([])
      }
    }
    const included=(id:number)=>!fluorescence||fluorescence.ids.has(id)
    if(!suppressSpatialForBrush&&(gate||fluorescence)){
      for(const [id,path] of rings)if(included(id))stroke(path,gate?'#0d9488ae':'#67d7c5cc',.95)
      for(const [id,path] of nuclei){
        if(!included(id))continue
        const selected=gate&&selectedId===id
        const positive=gate?Boolean(activePos?.has(id)):fluorescence?.enriched.has(id)
        if(selected)stroke(path,'#fff',2.5)
        else if(s.nuclei)stroke(path,positive&&(!gate||s.colorGate)?gateColors.positive:gate&&s.colorGate?gateColors.negative:'#abe8e2',positive?1.65:1.1)
      }
    }
    if(puncta){
      const circles=new Path2D()
      for(const p of puncta){
        const r=Math.max(2.5,Number.isFinite(p.radius_px)?p.radius_px:2*p.sigma)
        circles.moveTo(p.x+.5+r,p.y+.5)
        circles.arc(p.x+.5,p.y+.5,r,0,Math.PI*2)
      }
      stroke(circles,'#f9e3a1',1)
    }
    if(skelRaster&&skel){
      ctx.globalAlpha=0.85
      ctx.drawImage(skelRaster.layer,0,0)
      ctx.globalAlpha=1
      // Concentric Sholl rings
      const shollPath=new Path2D()
      const stepSkip=Math.max(1,Math.ceil(skel.sholl_profile.length/6))
      for(let bi=0;bi<skel.sholl_profile.length;bi+=stepSkip){
        const r=skel.sholl_profile[bi]!.radius_px
        shollPath.moveTo(skel.seed_x_px+r,skel.seed_y_px)
        shollPath.arc(skel.seed_x_px,skel.seed_y_px,r,0,Math.PI*2)
      }
      ctx.setLineDash([3/z,3/z])
      stroke(shollPath,'#94a3b888',0.9)
      ctx.setLineDash([])
      // Branch points (amber) and endpoints (sky)
      ctx.fillStyle='#f59e0b'
      for(const [bx,by] of skel.branch_points){
        ctx.beginPath();ctx.arc(bx+.5,by+.5,2.2/z,0,Math.PI*2);ctx.fill()
      }
      ctx.fillStyle='#38bdf8'
      for(const [ex,ey] of skel.endpoints){
        ctx.beginPath();ctx.arc(ex+.5,ey+.5,1.8/z,0,Math.PI*2);ctx.fill()
      }
    }
    if(advancedOverlay.tracks?.tracks.length){
      const palette=['#0d9488','#d97706','#38bdf8','#f43f5e','#a3e635','#e2e8f0']
      advancedOverlay.tracks.tracks.forEach((tr,ti)=>{
        if(tr.points.length<2)return
        const p=new Path2D()
        tr.points.forEach((pt,pi)=>{
          if(pi===0)p.moveTo(pt.x_px+.5,pt.y_px+.5)
          else p.lineTo(pt.x_px+.5,pt.y_px+.5)
        })
        const col=palette[ti%palette.length]!
        stroke(p,col,1.4)
        const cur=tr.points.find(pt=>pt.t===s.t)??tr.points[tr.points.length-1]!
        ctx.fillStyle=col
        ctx.beginPath()
        ctx.arc(cur.x_px+.5,cur.y_px+.5,3/z,0,Math.PI*2)
        ctx.fill()
      })
    }
    if(classifierRaster&&classifier){
      ctx.globalAlpha=classifier.opacity
      ctx.drawImage(classifierRaster.layer,0,0)
      ctx.globalAlpha=1
    }
    if(showBrush&&brushRaster){
      ctx.globalAlpha=0.72
      ctx.drawImage(brushRaster.layer,0,0)
      ctx.globalAlpha=1
    }
    if(onnxRestoredRaster&&onnxRestored){
      ctx.globalAlpha=onnxRestored.opacity
      ctx.drawImage(onnxRestoredRaster.layer,0,0)
      ctx.globalAlpha=1
    }
    if(onnxRaster&&onnxMask){
      ctx.globalAlpha=onnxMask.opacity
      ctx.drawImage(onnxRaster.layer,0,0)
      ctx.globalAlpha=1
      if(onnxOutlines){
        for(const [id,path] of onnxOutlines){
          if(pendingMergeSet.has(id)){
            stroke(path,'#fbbf24',3.0)
          } else {
            stroke(path,'#38bdf8',1.2)
          }
        }
      }
    }
    if(pendingMergeSet.size>0&&!onnxOutlines){
      for(const id of pendingMergeSet){
        const path=nuclei.get(id)
        if(path) stroke(path,'#fbbf24',3.0)
      }
    }
    if(sam2PreviewRaster){
      ctx.globalAlpha=0.38
      ctx.drawImage(sam2PreviewRaster.layer,0,0)
      ctx.globalAlpha=1
      if(sam2PreviewOutline){
        for(const path of sam2PreviewOutline.values()) stroke(path,'#22d3ee',2.0)
      }
    }
    if(spatialOverlay&&spatialOverlay.visible&&spatialOverlay.spots.length>0){
      const radiusScale=spatialOverlay.spotRadiusScale
      for(const sp of spatialOverlay.spots){
        const [r,g,b]=evaluateSpatialColormap(spatialOverlay.colormap,sp.normalized)
        const rad=Math.max(1.5,sp.radiusPx*radiusScale)
        ctx.beginPath()
        ctx.arc(sp.xPx,sp.yPx,rad,0,Math.PI*2)
        ctx.fillStyle=`rgba(${r},${g},${b},${clamp(spatialOverlay.opacity,0.05,1).toFixed(3)})`
        ctx.fill()
        const isSel=spatialOverlay.selectedSpotId===sp.id
        ctx.lineWidth=(isSel?2.4:0.8)/z
        ctx.strokeStyle=isSel?'#ffffff':'rgba(15,23,42,0.55)'
        ctx.stroke()
        if(isSel){
          ctx.beginPath()
          ctx.arc(sp.xPx,sp.yPx,rad+2.5/z,0,Math.PI*2)
          ctx.lineWidth=1.6/z
          ctx.strokeStyle='#22d3ee'
          ctx.stroke()
        }
      }
    }
    if(onnxSpots&&onnxSpots.spots.length>0&&onnxSpots.width===w&&onnxSpots.height===h){
      const r=3.4/z
      const dotR=1.4/z
      const ringsPath=new Path2D()
      for(const sp of onnxSpots.spots){
        const cx=sp.x+0.5
        const cy=sp.y+0.5
        ringsPath.moveTo(cx+r,cy)
        ringsPath.arc(cx,cy,r,0,Math.PI*2)
      }
      stroke(ringsPath,'#38bdf8',1.2)
      ctx.fillStyle='#f59e0b'
      for(const sp of onnxSpots.spots){
        const cx=sp.x+0.5
        const cy=sp.y+0.5
        ctx.beginPath()
        ctx.arc(cx,cy,dotR,0,Math.PI*2)
        ctx.fill()
      }
    }
    if(arenaHeatmapRaster){
      ctx.globalAlpha=0.52
      ctx.imageSmoothingEnabled=true
      ctx.drawImage(arenaHeatmapRaster.layer,0,0,w,h)
      ctx.imageSmoothingEnabled=false
      ctx.globalAlpha=1
    }
    if(advancedOverlay.arena){
      const ar=advancedOverlay.arena
      const zoneColors=['#0ea5e9','#f59e0b','#10b981','#ec4899']
      ctx.font='600 '+11/z+'px -apple-system, sans-serif'
      ctx.textAlign='left'
      ar.zones.forEach((zone,zi)=>{
        if(zone.polygon_px.length<3)return
        const col=zoneColors[zi%zoneColors.length]!
        const p=new Path2D()
        zone.polygon_px.forEach(([px,py],pi)=>{
          if(pi===0)p.moveTo(px,py)
          else p.lineTo(px,py)
        })
        p.closePath()
        ctx.fillStyle=col+'24'
        ctx.fill(p)
        ctx.setLineDash([4/z,3/z])
        stroke(p,col,1.6)
        ctx.setLineDash([])
        const [lx,ly]=zone.polygon_px[0]!
        ctx.lineWidth=3/z
        ctx.strokeStyle='#101216'
        ctx.strokeText(zone.name,lx+4/z,ly+13/z)
        ctx.fillStyle='#fff'
        ctx.fillText(zone.name,lx+4/z,ly+13/z)
      })
      if(ar.trajectory&&ar.trajectory.length>1&&ar.width&&ar.height){
        const sx=w/ar.width,sy=h/ar.height
        const trPath=new Path2D()
        let started=false
        for(const pt of ar.trajectory){
          if(!pt.detected)continue
          if(!started){trPath.moveTo(pt.x_px*sx,pt.y_px*sy);started=true}
          else trPath.lineTo(pt.x_px*sx,pt.y_px*sy)
        }
        stroke(trPath,'#38bdf8',1.5)
      }
    }
    if(advancedOverlay.stereology){
      const st=advancedOverlay.stereology
      if(st.mode==='cavalieri'){
        const sp=Math.max(6,st.gridSpacingPx)
        const crossR=Math.max(1.8,3.2/z)
        for(let py=st.offsetY;py<h;py+=sp){
          for(let px=st.offsetX;px<w;px+=sp){
            const ix=clamp(Math.floor(px),0,w-1)
            const iy=clamp(Math.floor(py),0,h-1)
            const hit=st.tissueMask&&st.tissueMask.length===w*h?st.tissueMask[iy*w+ix]!>0:true
            ctx.strokeStyle=hit?'#10b981':'#94a3b888'
            ctx.lineWidth=(hit?1.5:0.9)/z
            ctx.beginPath()
            ctx.moveTo(px-crossR,py);ctx.lineTo(px+crossR,py)
            ctx.moveTo(px,py-crossR);ctx.lineTo(px,py+crossR)
            ctx.stroke()
          }
        }
      }else if(st.frames?.length){
        for(const f of st.frames){
          // Gundersen counting frame: green inclusion (top & right), red forbidden (left & bottom + extensions)
          const ext=(f.y1-f.y0)*0.22
          ctx.lineWidth=1.8/z
          ctx.strokeStyle='#10b981'
          ctx.beginPath()
          ctx.moveTo(f.x0,f.y0);ctx.lineTo(f.x1,f.y0);ctx.lineTo(f.x1,f.y1)
          ctx.stroke()
          ctx.strokeStyle='#ef4444'
          ctx.beginPath()
          ctx.moveTo(f.x0,f.y0-ext);ctx.lineTo(f.x0,f.y1);ctx.lineTo(f.x1,f.y1);ctx.lineTo(f.x1,f.y1+ext)
          ctx.stroke()
        }
        if(st.objects?.length){
          ctx.fillStyle='#f59e0b'
          for(const o of st.objects){
            ctx.beginPath()
            ctx.arc(o.x,o.y,Math.max(2,2.5/z),0,Math.PI*2)
            ctx.fill()
          }
        }
      }
    }
    if(advancedOverlay.miniscope?.components.length){
      const ms=advancedOverlay.miniscope
      const sx=w/Math.max(1,ms.width),sy=h/Math.max(1,ms.height)
      ctx.strokeStyle='#14b8a6'
      ctx.lineWidth=1.5/z
      for(const c of ms.components){
        ctx.beginPath()
        ctx.arc(c.centroid_xy[0]*sx,c.centroid_xy[1]*sy,Math.max(4,6/z),0,Math.PI*2)
        ctx.stroke()
      }
    }
    if(d.mode===modes[0]) drawLanes(ctx,v,z)
  },[view,nuclei,rings,colony,outline,graph,mask,tint,skelRaster,skel,showBrush,brushRaster,onnxRaster,onnxOutlines,onnxMask,onnxSpots,onnxRestoredRaster,onnxRestored,sam2PreviewRaster,sam2PreviewOutline,pendingMergeSet,spatialOverlay,classifierRaster,classifier,arenaHeatmapRaster,advancedOverlay.tracks,advancedOverlay.arena,advancedOverlay.stereology,advancedOverlay.miniscope,gate,activePos,fluorescence,selectedId,colonies,puncta,s,snap?.blot,d,w,h])
  void BRUSH_CLASS_PALETTE
  return <canvas className="science-layer" aria-label="Quantitative overlays" ref={ref}
    data-nuclei={s.nuclei?nuclei.size:0} data-rings={rings.size} data-edges={graph?.count??0}
    data-mask-pixels={mask?.count??0} data-puncta={puncta?.length??0} data-positive={activePos?.size}
    data-lanes={s.laneOverlay?snap?.blot?.lane_count:0} data-peaks={s.laneOverlay?snap?.blot?.lanes.reduce((n,l)=>n+l.peaks.length,0):0}
    data-exclusions={s.excluded.join(',')} data-accepted={colonies?.accepted.size}
    data-brush-pixels={brushRaster?.count??0}
    data-onnx-objects={onnxMask?.objectCount??0}
    data-onnx-spots={onnxSpots?.spots.length??0}
    data-onnx-restored={onnxRestored?1:0}
    data-sam2-preview={sam2PreviewRaster?.count??0}
    data-spatial-spots={spatialOverlay?.visible?spatialOverlay.spots.length:0}
    data-classifier-classes={classifier?.prediction?.classIds.length??0}
    data-stereology-mode={advancedOverlay.stereology?.mode??''}
    data-arena-zones={advancedOverlay.arena?.zones.length??0} />
}
