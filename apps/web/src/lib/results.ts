import type { Session } from '../studio'
import type { quantify } from './measure'
import { clamp, effectivePixelSize, modes, type Dataset, type Mode, type Stage } from './model'

type Results = ReturnType<typeof quantify>

export function pairLabel(d: Dataset, s?: Pick<Stage, 'channelA' | 'channelB'>) {
  const a = s
    ? clamp(s.channelA, 0, Math.max(0, d.names.length - 1))
    : d.fixtureId === 'confocal_4ch_3d_v1'
      ? 1
      : 0
  const b = s ? clamp(s.channelB, 0, Math.max(0, d.names.length - 1)) : a + 1
  return [d.names[a], d.names[b]].filter(Boolean).join(' × ')
}

export function automaticColony(v: Session) {
  return !v.s.spheroid && !v.s.manualColony && !!v.wasmSnap?.colony
}

export function mergedMeasures(v: Session, q: Results, precise = false): Record<string, string> {
  const base: Record<string, string> = { ...q.measures }
  const snap = v.wasmSnap
  if (!snap) return base

  const format = (value: number, digits: number) =>
    Number.isFinite(value) ? (precise ? String(value) : value.toFixed(digits)) : 'N/A'
  const i = modes.indexOf(v.d.mode as Mode)
  const effPx = effectivePixelSize(v.d, v.s)
  if (i === 0 && snap.blot) {
    if (!v.s.rois.length) {
      delete base['Lanes']
      delete base['Bands']
      base['Viterbi lanes'] = String(snap.blot.lane_count)
      base['Peaks'] = String(snap.blot.lanes.reduce((acc, l) => acc + l.peaks.length, 0))
    }
    if (snap.saturation) {
      base['Sat. px'] = String(snap.saturation.saturated_pixel_count)
    }
  } else if (i === 1 && !snap.colocalization && snap.punctaCount !== undefined) {
    base['LoG puncta'] = String(snap.punctaCount)
  } else if (i === 1 && snap.colocalization) {
    delete base['Pearson r']
    delete base['Peak']
    base['Pearson r'] = format(snap.colocalization.pearson_r, 4)
    base['Manders tM1'] =
      snap.colocalization.costes_status !== 'ok' ? 'N/A' : format(snap.colocalization.manders_tm1, 3)
    base['Costes p'] =
      snap.colocalization.costes_status !== 'ok' ? 'N/A' : format(snap.colocalization.costes_p_value, 3)
    base['Li ICQ'] = format(snap.colocalization.li_icq, 3)
    if (snap.punctaCount !== undefined) {
      base['LoG puncta'] = String(snap.punctaCount)
    }
  } else if (i === 2) {
    if (snap.segmentation) {
      delete base['Objects']
      delete base['K(50 px)']
      delete base['L · px']
      base['Nuclei (WASM)'] = String(snap.segmentation.objectCount)
    }
    if (snap.ripley) {
      base['Besag L AUC'] = format(snap.ripley.auc_l_centered, 1)
    }
  } else if (i === 3 && snap.pixelFallback) {
    const f = snap.pixelFallback
    if (f.tissue) {
      base['Positive area'] = format(f.percent, 1) + '%'
      base['Pixel H-score'] = format(f.score, 1)
      base['Allred'] = f.allred + ' / 8'
      base['Tissue px'] = String(f.tissue)
    }
  } else if (i === 3 && snap.histology) {
    const h = snap.histology.report
    if (!h.tissue_area_px) return { 'Tissue px': '0' }
    base['Positive area'] = format(h.positive_area_pct, 2) + '%'
    if (v.s.scoring === 'Nuclear') {
      if (!h.nuclei_count) return { ...base, Nuclei: '0' }
      base['Nuclear Pos %'] = format(h.nuclear_positive_pct, 1) + '%'
      base['Nuclear H-score'] = format(h.nuclear_h_score, 1)
      base['Allred'] = `${h.allred_score} / 8`
      base['Nuclei'] = String(h.nuclei_count)
    } else {
      base['Pixel H-score'] = format(h.pixel_h_score, 1)
      base['Allred'] = `${h.allred_score} / 8`
      base['Tissue'] = format(h.tissue_fraction * 100, 1) + '%'
    }
  } else if (i === 4 && v.s.spheroid && snap.spheroid) {
    delete base['Largest · px²']
    delete base['Diameter · µm']
    delete base['Diameter · px']
    const sp = snap.spheroid
    base[effPx ? 'Diameter · µm' : 'Diameter · px'] = format(sp.equiv_diameter_um, 1)
    base[effPx ? 'Volume · µm³' : 'Volume · px³'] = format(sp.prolate_volume_um3, 0)
    base['Circularity'] = format(sp.circularity, 3)
    base['Core proxy'] = format(sp.necrotic_core_area_ratio * 100, 1) + '%'
  } else if (i === 4 && automaticColony(v) && snap.colony) {
    delete base['A1 PE¹']
    delete base['A2 SF¹']
    const totalColonies = snap.colony.wells.reduce((acc, w) => acc + w.colony_count, 0)
    base['Colonies'] = String(totalColonies)
    const hasSeeded = snap.colony.wells.some((w) => w.seeded_cells > 0)
    if (hasSeeded && snap.colony.wells.length >= 2) {
      base['A1 PE'] = format(snap.colony.control_plating_efficiency * 100, 2) + '%'
      const a2Sf = snap.colony.wells[1]?.surviving_fraction
      if (a2Sf != null) base['A2 SF'] = format(a2Sf, 2)
    } else if (snap.colony.wells[0]) {
      base[snap.colony.wells.length === 1 ? 'Area covered' : 'A1 area covered'] =
        format(snap.colony.wells[0].pct_area_covered, 1) + '%'
    }
  }
  if(i===1 && v.fluorescence){
    const f=v.fluorescence
    base['Auto-gated cells']=String(f.ids.size)
    base['Median N/C ratio']=format(f.median,2)
    base['Nuclear-enriched %']=f.valid?format(100*f.enriched.size/f.valid,1)+'%':'N/A'
    base['Mean CTCF']=format(f.mean,1)
    if(f.perCell!==undefined)base['Puncta / cell']=format(f.perCell,2)
  }
  if(i===2 && v.gate){
    const g=v.gate
    const posCount = v.effectivePositive?.size ?? g.positive.size
    base['Gated (+) cells']=String(posCount)
    base['% Positive']=g.valid?format(100*posCount/g.valid,1)+'%':'N/A'
    base['Cross-NND + → −']=snap.crossNnd==null?'N/A':format(snap.crossNnd,2)+(effPx?' µm':' px')
  }
  if(i===4&&v.colonies){
    const {accepted,shapes}=v.colonies
    base['Accepted / Rejected']=accepted.size+' / '+(shapes.length-accepted.size)
  }
  return base
}

/** Summarize exactly the label IDs drawn on the canvas for the FCS handoff. */
export function maskObjects(labels: Uint32Array, width: number) {
  const objects = new Map<number, { x: number; y: number; area: number }>()
  for (let i = 0; i < labels.length; i++) {
    const id = labels[i]
    if (!id) continue
    let obj = objects.get(id)
    if (!obj) {
      obj = { x: 0, y: 0, area: 0 }
      objects.set(id, obj)
    }
    obj.x += i % width
    obj.y += Math.floor(i / width)
    obj.area++
  }
  return [...objects]
    .sort(([a], [b]) => a - b)
    .map(([id, o]) => ({ id, x: o.x / o.area, y: o.y / o.area, area: o.area }))
}
