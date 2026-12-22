import type { Session } from '../studio'
import { effectivePixelSize, modes } from './model'
import { quantify } from './measure'
import { mergedMeasures } from './results'
import {
  base64ToBytes,
  bytesToBase64,
  getOsiHost,
  osiCreateHandoff,
  osiSaveOrShareFile,
  osiTriggerHaptic,
} from './desktop-bridge'
import { preview, stainPlane } from '../components/Viewport'

function csvEscape(val: unknown): string {
  const s = String(val ?? '')
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s
}

function safeBaseName(name: string): string {
  const stripped = name.replace(/\.[^/.]+$/, '').replace(/[^a-zA-Z0-9._-]+/g, '-')
  return stripped.replace(/^-+|-+$/g, '') || 'pixelogy-image'
}

export interface QuantificationCsvPackage {
  fileName: string
  csv: string
  rowCount: number
}

/**
 * Build a deterministic, provenance-tagged quantification CSV from the active session's
 * raw-plane measurements (strictly respecting Display != Quantification).
 */
export function buildQuantificationCsv(v: Session): QuantificationCsvPackage {
  const { d, s, ch } = v
  const q = quantify(d, s, ch, v.scope)
  const base = safeBaseName(d.name)
  const effPx = effectivePixelSize(d, s)
  const lines: string[] = []

  // Blot & Gel lane/band table when available
  if (d.mode === modes[0] && v.wasmSnap?.blot?.lanes?.length) {
    lines.push(
      [
        'Lane',
        'Band',
        'Center_Y_px',
        'Integrated_Signal_Raw',
        'Peak_Height_Raw',
        'FWHM_px',
        'SNR',
        'Source_Image',
        'Source_SHA256',
      ].join(','),
    )
    let rowCount = 0
    v.wasmSnap.blot.lanes.forEach((ln, li) => {
      if (ln.peaks.length === 0) {
        lines.push(
          [
            li + 1,
            0,
            '',
            (v.wasmSnap?.integratedAreas?.[li] ?? 0).toFixed(4),
            '',
            '',
            '',
            csvEscape(d.name),
            csvEscape(d.sha256 ?? ''),
          ].join(','),
        )
        rowCount++
      } else {
        ln.peaks.forEach((pk, bi) => {
          lines.push(
            [
              li + 1,
              bi + 1,
              pk.center_y.toFixed(2),
              pk.area.toFixed(4),
              pk.amplitude.toFixed(4),
              pk.fwhm.toFixed(2),
              pk.snr.toFixed(3),
              csvEscape(d.name),
              csvEscape(d.sha256 ?? ''),
            ].join(','),
          )
          rowCount++
        })
      }
    })
    return { fileName: `${base}-blot-quant.csv`, csv: lines.join('\n') + '\n', rowCount }
  }

  // Per-cell spatial table when available
  if (v.wasmSnap?.cellTable?.length) {
    lines.push(
      ['Cell_ID', 'Centroid_X_px', 'Centroid_Y_px', 'Area_px', 'Area_um2', 'Circularity', 'Source_Image', 'Source_SHA256'].join(','),
    )
    const cells = v.wasmSnap.cellTable
    for (const cell of cells) {
      lines.push(
        [
          cell.cell_id,
          cell.centroid_x_px.toFixed(2),
          cell.centroid_y_px.toFixed(2),
          cell.area_px,
          cell.area_um2.toFixed(4),
          cell.circularity.toFixed(4),
          csvEscape(d.name),
          csvEscape(d.sha256 ?? ''),
        ].join(','),
      )
    }
    return { fileName: `${base}-cells-quant.csv`, csv: lines.join('\n') + '\n', rowCount: cells.length }
  }

  // Fallback: summary quantification metrics + ROI measurements
  const summary = mergedMeasures(v, q, true)
  lines.push(['Metric', 'Value', 'Channel', 'Slice_Z', 'Pixel_Size_um', 'Source_Image', 'Source_SHA256'].join(','))
  const entries = Object.entries(summary)
  for (const [metric, value] of entries) {
    lines.push(
      [
        csvEscape(metric),
        csvEscape(value),
        csvEscape(d.names[ch] ?? `Ch${ch + 1}`),
        s.z + 1,
        effPx != null ? effPx.toFixed(4) : '',
        csvEscape(d.name),
        csvEscape(d.sha256 ?? ''),
      ].join(','),
    )
  }
  return { fileName: `${base}-quant.csv`, csv: lines.join('\n') + '\n', rowCount: entries.length }
}

/**
 * 1-tap OpenScienceInfra-iOS Handoff: Send quantification CSV to SigCurve and open it.
 */
export async function handoffCsvToSigCurve(v: Session): Promise<{ handoffId: string; fileName: string }> {
  const pkg = buildQuantificationCsv(v)
  const bytes = new TextEncoder().encode(pkg.csv)
  const payload = await osiCreateHandoff({
    fromStudio: 'pixelogy',
    toStudio: 'sigcurve',
    mimeType: 'text/csv',
    label: `${v.d.name} · Quantification (${pkg.rowCount} rows)`,
    fileName: pkg.fileName,
    bytesBase64: bytesToBase64(bytes),
    metadata: {
      sourceImage: v.d.name,
      mode: v.d.mode,
      sha256: v.d.sha256 ?? null,
      rowCount: pkg.rowCount,
      ruo: true,
    },
  })
  if (!payload) {
    throw new Error('SigCurve handoff requires the Open Science Infra iOS host.')
  }
  void osiTriggerHaptic('success')
  const host = getOsiHost()
  if (host) {
    await host.openStudio('sigcurve', { handoffId: payload.handoffId })
  }
  return { handoffId: payload.handoffId, fileName: pkg.fileName }
}

/**
 * Render a calibrated scale-bar PNG directly from native planes (Display != Quantification safe).
 */
export async function renderCalibratedScaleBarPng(v: Session): Promise<{ fileName: string; bytes: Uint8Array }> {
  const maxDim = Math.min(2048, Math.max(v.d.width, v.d.height))
  const dataUrl = await preview(
    v.d,
    { ...v.s, projection: 'Slice' },
    maxDim,
    true,
    [],
    stainPlane(v),
  )
  const bytes = base64ToBytes(dataUrl)
  const base = safeBaseName(v.d.name)
  return { fileName: `${base}-calibrated-scalebar.png`, bytes }
}

/**
 * 1-tap OpenScienceInfra-iOS Handoff: Send calibrated scale-bar PNG to FigSmith and open it.
 */
export async function handoffCalibratedImageToFigSmith(
  v: Session,
): Promise<{ handoffId: string; fileName: string }> {
  const { fileName, bytes } = await renderCalibratedScaleBarPng(v)
  const effPx = effectivePixelSize(v.d, v.s)
  const payload = await osiCreateHandoff({
    fromStudio: 'pixelogy',
    toStudio: 'figsmith',
    mimeType: 'image/png',
    label: `${v.d.name} · Calibrated Scale Bar`,
    fileName,
    bytesBase64: bytesToBase64(bytes),
    metadata: {
      sourceImage: v.d.name,
      widthPx: v.d.width,
      heightPx: v.d.height,
      pixelSizeUm: effPx ?? null,
      sha256: v.d.sha256 ?? null,
      ruo: true,
    },
  })
  if (!payload) {
    throw new Error('FigSmith handoff requires the Open Science Infra iOS host.')
  }
  void osiTriggerHaptic('success')
  const host = getOsiHost()
  if (host) {
    await host.openStudio('figsmith', { handoffId: payload.handoffId })
  }
  return { handoffId: payload.handoffId, fileName }
}

/**
 * Share the active calibrated scale-bar PNG via iOS UIActivityViewController (`save_or_share_file`).
 */
export async function shareCalibratedSnapshot(v: Session): Promise<boolean> {
  const { fileName, bytes } = await renderCalibratedScaleBarPng(v)
  const res = await osiSaveOrShareFile(fileName, bytes, 'image/png')
  if (res) {
    void osiTriggerHaptic('light')
    return true
  }
  return false
}
