import type { Session } from '../studio'
import { effectivePixelSize, modes } from './model'
import { quantify } from './measure'
import {
  base64ToBytes,
  bytesToBase64,
  getOsiHost,
  osiCreateHandoff,
  osiSaveOrShareFile,
  osiTriggerHaptic,
} from './desktop-bridge'
import {
  previewWithMetadata,
  stainPlane,
  type PreviewRenderMetadata,
} from '../components/Viewport'

const SIGNED_NUMBER_LITERAL_RE = /^[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$/

/**
 * Neutralize spreadsheet CSV formula injection (`=`, `+`, `-`, `@`, `\t`, `\r`)
 * while leaving valid signed numeric literals untouched.
 */
export function csvEscape(val: unknown): string {
  if (val === null || val === undefined) return ''
  let s = String(val)
  if (/^[=+\-@\t\r]/.test(s) && !SIGNED_NUMBER_LITERAL_RE.test(s)) {
    s = `'${s}`
  }
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s
}

function safeBaseName(name: string): string {
  const stripped = name.replace(/\.[^/.]+$/, '').replace(/[^a-zA-Z0-9._-]+/g, '-')
  return stripped.replace(/^-+|-+$/g, '') || 'pixelogy-image'
}

export interface NumericMeasurementRow {
  metric: string
  numeric_value: number | null
  units: string
  status: 'measured' | 'refused'
}

export interface QuantificationTableJson {
  protocol: 'osi-handoff-v2'
  payloadContract: 'osi.table/1'
  fileName: string
  sourceImage: string
  sourceSha256: string | null
  mode: string
  um_per_px: number | null
  calibrationSource: 'embedded_metadata' | 'user_calibrated' | 'uncalibrated'
  styleContract: { paletteId: 'okabe-ito'; fontFloorPt: 7 }
  design: {
    sample_id: string
    biological_replicate_id: string | null
    technical_replicate_id: string | null
    condition: string | null
  }
  columns: string[]
  rows: Array<Record<string, string | number | null>>
}

export interface QuantificationCsvPackage {
  fileName: string
  tableJsonFileName: string
  csv: string
  tableJson: QuantificationTableJson
  rowCount: number
}

function resolveCalibration(v: Session): {
  um_per_px: number | null
  calibrationSource: 'embedded_metadata' | 'user_calibrated' | 'uncalibrated'
} {
  const eff = effectivePixelSize(v.d, v.s)
  if (typeof eff !== 'number' || !Number.isFinite(eff) || eff <= 0) {
    return { um_per_px: null, calibrationSource: 'uncalibrated' }
  }
  return {
    um_per_px: eff,
    calibrationSource:
      v.s.pixelSizeOverride != null && v.s.pixelSizeOverride > 0
        ? 'user_calibrated'
        : 'embedded_metadata',
  }
}

function buildNumericSummaryRows(
  v: Session,
  q: ReturnType<typeof quantify>,
  umPerPx: number | null,
): NumericMeasurementRow[] {
  const rows: NumericMeasurementRow[] = []
  const snap = v.wasmSnap
  const pushNum = (metric: string, val: number | null | undefined, units: string) => {
    if (typeof val === 'number' && Number.isFinite(val)) {
      rows.push({ metric, numeric_value: val, units, status: 'measured' })
    } else {
      rows.push({ metric, numeric_value: null, units, status: 'refused' })
    }
  }

  if (snap?.histology) {
    const h = snap.histology.report
    pushNum('tissue_area_px', h.tissue_area_px, 'px^2')
    pushNum('tissue_fraction', h.tissue_fraction, 'fraction')
    pushNum('positive_area_px', h.positive_area_px, 'px^2')
    pushNum('positive_area_pct', h.positive_area_pct, 'percent')
    pushNum('pixel_h_score', h.pixel_h_score, 'h_score_0_300')
    pushNum('nuclei_count', h.nuclei_count, 'count')
    pushNum('nuclear_positive_pct', h.nuclear_positive_pct, 'percent')
    pushNum('nuclear_h_score', h.nuclear_h_score, 'h_score_0_300')
    pushNum('allred_score', h.allred_score, 'score_0_8')
    pushNum('tissue_area_mm2', umPerPx !== null ? h.tissue_area_mm2 : null, 'mm^2')
    pushNum('positive_area_mm2', umPerPx !== null ? h.positive_area_mm2 : null, 'mm^2')
    pushNum('nuclei_per_mm2', umPerPx !== null ? h.nuclei_per_mm2 : null, 'count/mm^2')
    return rows
  }

  if (snap?.colocalization) {
    const c = snap.colocalization
    pushNum('pearson_r', c.pearson_r, 'dimensionless')
    pushNum('manders_tm1', c.costes_status === 'ok' ? c.manders_tm1 : null, 'fraction')
    pushNum('manders_tm2', c.costes_status === 'ok' ? c.manders_tm2 : null, 'fraction')
    pushNum('costes_p_value', c.costes_status === 'ok' ? c.costes_p_value : null, 'p_value')
    pushNum('li_icq', c.li_icq, 'dimensionless')
    if (snap.punctaCount !== undefined) {
      pushNum('puncta_count', snap.punctaCount, 'count')
    }
    return rows
  }

  if (snap?.segmentation) {
    pushNum('nuclei_count', snap.segmentation.objectCount, 'count')
    if (snap.ripley) {
      pushNum('besag_l_auc', umPerPx !== null ? snap.ripley.auc_l_centered : null, 'um')
    }
    return rows
  }

  if (snap?.spheroid) {
    const sp = snap.spheroid
    pushNum('area_px', sp.area_px, 'px^2')
    pushNum('equiv_diameter_um', umPerPx !== null ? sp.equiv_diameter_um : null, 'um')
    pushNum('prolate_volume_um3', umPerPx !== null ? sp.prolate_volume_um3 : null, 'um^3')
    pushNum('circularity', sp.circularity, 'dimensionless')
    pushNum('necrotic_core_area_ratio', sp.necrotic_core_area_ratio, 'fraction')
    return rows
  }

  if (snap?.colony) {
    const totalColonies = snap.colony.wells.reduce((acc, w) => acc + w.colony_count, 0)
    pushNum('colony_count', totalColonies, 'count')
    if (snap.colony.wells[0]) {
      pushNum('area_covered_pct', snap.colony.wells[0].pct_area_covered, 'percent')
    }
    return rows
  }

  // Fallback: parse purely numeric scalars from `q.measures` (never emit formatted `%` or `6 / 8` strings as numeric!)
  for (const [metric, raw] of Object.entries(q.measures)) {
    const cleaned = String(raw).trim()
    const num = SIGNED_NUMBER_LITERAL_RE.test(cleaned) ? Number(cleaned) : null
    rows.push({
      metric,
      numeric_value: num,
      units: 'raw',
      status: num !== null ? 'measured' : 'refused',
    })
  }
  return rows
}

/**
 * Build a machine-readable, formula-safe quantification CSV and companion `.table.json`
 * (`osi.table/1`) strictly separated from formatted UI display text (P0-PX-6 / P0-PX-11-3).
 */
export function buildQuantificationCsv(v: Session): QuantificationCsvPackage {
  const { d, s, ch } = v
  const q = quantify(d, s, ch, v.scope)
  const base = safeBaseName(d.name)
  const { um_per_px, calibrationSource } = resolveCalibration(v)
  const sampleId = base
  const design = {
    sample_id: sampleId,
    biological_replicate_id: null as string | null,
    technical_replicate_id: null as string | null,
    condition: null as string | null,
  }
  const lines: string[] = []
  const jsonRows: Array<Record<string, string | number | null>> = []

  // Blot & Gel lane/band table when available
  if (d.mode === modes[0] && v.wasmSnap?.blot?.lanes?.length) {
    const columns = [
      'Lane',
      'Band',
      'Center_Y_px',
      'Integrated_Signal_Raw',
      'Peak_Height_Raw',
      'FWHM_px',
      'SNR',
      'um_per_px',
      'calibration_source',
      'sample_id',
      'biological_replicate_id',
      'technical_replicate_id',
      'condition',
      'Source_Image',
      'Source_SHA256',
    ]
    lines.push(columns.join(','))
    v.wasmSnap.blot.lanes.forEach((ln, li) => {
      if (ln.peaks.length === 0) {
        const area = v.wasmSnap?.integratedAreas?.[li] ?? 0
        jsonRows.push({
          Lane: li + 1,
          Band: 0,
          Center_Y_px: null,
          Integrated_Signal_Raw: area,
          Peak_Height_Raw: null,
          FWHM_px: null,
          SNR: null,
          um_per_px,
          calibration_source: calibrationSource,
          ...design,
          Source_Image: d.name,
          Source_SHA256: d.sha256 ?? null,
        })
        lines.push(
          [
            li + 1,
            0,
            '',
            area,
            '',
            '',
            '',
            um_per_px ?? '',
            csvEscape(calibrationSource),
            csvEscape(sampleId),
            '',
            '',
            '',
            csvEscape(d.name),
            csvEscape(d.sha256 ?? ''),
          ].join(','),
        )
      } else {
        ln.peaks.forEach((pk, bi) => {
          jsonRows.push({
            Lane: li + 1,
            Band: bi + 1,
            Center_Y_px: pk.center_y,
            Integrated_Signal_Raw: pk.area,
            Peak_Height_Raw: pk.amplitude,
            FWHM_px: pk.fwhm,
            SNR: pk.snr,
            um_per_px,
            calibration_source: calibrationSource,
            ...design,
            Source_Image: d.name,
            Source_SHA256: d.sha256 ?? null,
          })
          lines.push(
            [
              li + 1,
              bi + 1,
              pk.center_y,
              pk.area,
              pk.amplitude,
              pk.fwhm,
              pk.snr,
              um_per_px ?? '',
              csvEscape(calibrationSource),
              csvEscape(sampleId),
              '',
              '',
              '',
              csvEscape(d.name),
              csvEscape(d.sha256 ?? ''),
            ].join(','),
          )
        })
      }
    })
    const fileName = `${base}-blot-quant.csv`
    const tableJsonFileName = `${base}-blot-quant.table.json`
    return {
      fileName,
      tableJsonFileName,
      csv: lines.join('\n') + '\n',
      rowCount: jsonRows.length,
      tableJson: {
        protocol: 'osi-handoff-v2',
        payloadContract: 'osi.table/1',
        fileName,
        sourceImage: d.name,
        sourceSha256: d.sha256 ?? null,
        mode: d.mode,
        um_per_px,
        calibrationSource,
        styleContract: { paletteId: 'okabe-ito', fontFloorPt: 7 },
        design,
        columns,
        rows: jsonRows,
      },
    }
  }

  // Per-cell spatial table when available
  if (v.wasmSnap?.cellTable?.length) {
    const columns = [
      'Cell_ID',
      'Centroid_X_px',
      'Centroid_Y_px',
      'Area_px',
      'Area_um2',
      'Circularity',
      'um_per_px',
      'calibration_source',
      'sample_id',
      'biological_replicate_id',
      'technical_replicate_id',
      'condition',
      'Source_Image',
      'Source_SHA256',
    ]
    lines.push(columns.join(','))
    const cells = v.wasmSnap.cellTable
    for (const cell of cells) {
      const areaUm2 = um_per_px !== null ? cell.area_px * um_per_px * um_per_px : null
      jsonRows.push({
        Cell_ID: cell.cell_id,
        Centroid_X_px: cell.centroid_x_px,
        Centroid_Y_px: cell.centroid_y_px,
        Area_px: cell.area_px,
        Area_um2: areaUm2,
        Circularity: cell.circularity,
        um_per_px,
        calibration_source: calibrationSource,
        ...design,
        Source_Image: d.name,
        Source_SHA256: d.sha256 ?? null,
      })
      lines.push(
        [
          cell.cell_id,
          cell.centroid_x_px,
          cell.centroid_y_px,
          cell.area_px,
          areaUm2 ?? '',
          cell.circularity,
          um_per_px ?? '',
          csvEscape(calibrationSource),
          csvEscape(sampleId),
          '',
          '',
          '',
          csvEscape(d.name),
          csvEscape(d.sha256 ?? ''),
        ].join(','),
      )
    }
    const fileName = `${base}-cells-quant.csv`
    const tableJsonFileName = `${base}-cells-quant.table.json`
    return {
      fileName,
      tableJsonFileName,
      csv: lines.join('\n') + '\n',
      rowCount: cells.length,
      tableJson: {
        protocol: 'osi-handoff-v2',
        payloadContract: 'osi.table/1',
        fileName,
        sourceImage: d.name,
        sourceSha256: d.sha256 ?? null,
        mode: d.mode,
        um_per_px,
        calibrationSource,
        styleContract: { paletteId: 'okabe-ito', fontFloorPt: 7 },
        design,
        columns,
        rows: jsonRows,
      },
    }
  }

  // Machine-readable numeric summary table (strictly decoupled from formatted UI display text!)
  const columns = [
    'Metric',
    'Numeric_Value',
    'Units',
    'Status',
    'Channel',
    'Slice_Z',
    'um_per_px',
    'calibration_source',
    'sample_id',
    'biological_replicate_id',
    'technical_replicate_id',
    'condition',
    'Source_Image',
    'Source_SHA256',
  ]
  lines.push(columns.join(','))
  const numericRows = buildNumericSummaryRows(v, q, um_per_px)
  const channelLabel = d.names[ch] ?? `Ch${ch + 1}`
  for (const row of numericRows) {
    jsonRows.push({
      Metric: row.metric,
      Numeric_Value: row.numeric_value,
      Units: row.units,
      Status: row.status,
      Channel: channelLabel,
      Slice_Z: s.z + 1,
      um_per_px,
      calibration_source: calibrationSource,
      ...design,
      Source_Image: d.name,
      Source_SHA256: d.sha256 ?? null,
    })
    lines.push(
      [
        csvEscape(row.metric),
        row.numeric_value ?? '',
        csvEscape(row.units),
        csvEscape(row.status),
        csvEscape(channelLabel),
        s.z + 1,
        um_per_px ?? '',
        csvEscape(calibrationSource),
        csvEscape(sampleId),
        '',
        '',
        '',
        csvEscape(d.name),
        csvEscape(d.sha256 ?? ''),
      ].join(','),
    )
  }
  const fileName = `${base}-quant.csv`
  const tableJsonFileName = `${base}-quant.table.json`
  return {
    fileName,
    tableJsonFileName,
    csv: lines.join('\n') + '\n',
    rowCount: numericRows.length,
    tableJson: {
      protocol: 'osi-handoff-v2',
      payloadContract: 'osi.table/1',
      fileName,
      sourceImage: d.name,
      sourceSha256: d.sha256 ?? null,
      mode: d.mode,
      um_per_px,
      calibrationSource,
      styleContract: { paletteId: 'okabe-ito', fontFloorPt: 7 },
      design,
      columns,
      rows: jsonRows,
    },
  }
}

/**
 * 1-tap OpenScienceInfra Handoff (`osi-handoff-v2`): Send numeric quantification CSV + table metadata to SigCurve.
 */
export async function handoffCsvToSigCurve(v: Session): Promise<{ handoffId: string; fileName: string }> {
  const pkg = buildQuantificationCsv(v)
  const bytes = new TextEncoder().encode(pkg.csv)
  const calibration =
    pkg.tableJson.um_per_px !== null
      ? {
          status:
            pkg.tableJson.calibrationSource === 'user_calibrated'
              ? ('bound' as const)
              : ('measured' as const),
          umPerPx: pkg.tableJson.um_per_px,
        }
      : {
          status: 'refused' as const,
          umPerPx: null,
        }
  const provenance = {
    sourceSha256: v.d.sha256 ?? null,
    rawInputSha256s: v.d.sha256 ? [v.d.sha256] : [],
  }
  const payload = await osiCreateHandoff({
    protocol: 'osi-handoff-v2',
    schemaVersion: 'osi-handoff-v2',
    payloadContract: 'osi.table/1',
    fromStudio: 'pixelogy',
    toStudio: 'sigcurve',
    mimeType: 'text/csv',
    label: `${v.d.name} · Quantification (${pkg.rowCount} rows)`,
    fileName: pkg.fileName,
    bytesBase64: bytesToBase64(bytes),
    calibration,
    styleContract: pkg.tableJson.styleContract,
    provenance,
    metadata: {
      protocol: 'osi-handoff-v2',
      payloadContract: 'osi.table/1',
      sourceImage: v.d.name,
      mode: v.d.mode,
      sha256: v.d.sha256 ?? null,
      um_per_px: pkg.tableJson.um_per_px,
      calibrationSource: pkg.tableJson.calibrationSource,
      styleContract: pkg.tableJson.styleContract,
      tableJsonFileName: pkg.tableJsonFileName,
      tableJson: pkg.tableJson,
      rowCount: pkg.rowCount,
      ruo: true,
    },
  })
  if (!payload) {
    throw new Error('SigCurve handoff requires the Open Science Infra host.')
  }
  void osiTriggerHaptic('success')
  const host = getOsiHost()
  if (host) {
    await host.openStudio('sigcurve', { handoffId: payload.handoffId })
  }
  return { handoffId: payload.handoffId, fileName: pkg.fileName }
}

/**
 * Render an unannotated, native-aspect panel PNG directly from native planes with exact rendered
 * pixel dimensions (`contentRect === { x: 0, y: 0, width: w, height: h }`, zero 36 px dark footer
 * and zero burned-in raster scale bar) for FigSmith `osi.panel.png/1` handoff.
 */
export async function renderCleanCalibratedPanelPng(v: Session): Promise<{
  fileName: string
  bytes: Uint8Array
  meta: PreviewRenderMetadata
}> {
  const maxDim = Math.min(2048, Math.max(v.d.width, v.d.height))
  const meta = await previewWithMetadata(
    v.d,
    { ...v.s, projection: 'Slice' },
    maxDim,
    false,
    [],
    stainPlane(v),
  )
  const bytes = base64ToBytes(meta.dataUrl)
  const base = safeBaseName(v.d.name)
  const suffix = meta.umPerPx !== null ? 'calibrated-panel' : 'uncalibrated-panel'
  return { fileName: `${base}-${suffix}.png`, bytes, meta }
}

/**
 * Render an annotated snapshot PNG (for standalone OS Share Sheet export) directly from native planes.
 */
export async function renderCalibratedScaleBarPng(v: Session): Promise<{
  fileName: string
  bytes: Uint8Array
  meta: PreviewRenderMetadata
}> {
  const maxDim = Math.min(2048, Math.max(v.d.width, v.d.height))
  const meta = await previewWithMetadata(
    v.d,
    { ...v.s, projection: 'Slice' },
    maxDim,
    true,
    [],
    stainPlane(v),
  )
  const bytes = base64ToBytes(meta.dataUrl)
  const base = safeBaseName(v.d.name)
  const suffix = meta.umPerPx !== null ? 'calibrated-scalebar' : 'uncalibrated-snapshot'
  return { fileName: `${base}-${suffix}.png`, bytes, meta }
}

/**
 * 1-tap OpenScienceInfra Handoff (`osi-handoff-v2`): Send clean, unannotated native-aspect PNG
 * (zero 36 px footer, zero duplicate baked scale bar) to FigSmith with top-level `osi-handoff-v2`
 * `payloadContract`, `calibration`, `styleContract`, and `provenance`.
 */
export async function handoffCalibratedImageToFigSmith(
  v: Session,
): Promise<{ handoffId: string; fileName: string }> {
  const { fileName, bytes, meta } = await renderCleanCalibratedPanelPng(v)
  const isCalibrated = meta.umPerPx !== null && meta.umPerExportedPx !== null
  const calibration = isCalibrated
    ? {
        status:
          meta.calibrationSource === 'user_calibrated'
            ? ('bound' as const)
            : ('measured' as const),
        umPerPx: meta.umPerPx!,
        renderedWidthPx: meta.renderedWidthPx,
        renderedHeightPx: meta.renderedHeightPx,
        umPerExportedPx: meta.umPerExportedPx!,
      }
    : {
        status: 'refused' as const,
        umPerPx: null,
        renderedWidthPx: meta.renderedWidthPx,
        renderedHeightPx: meta.renderedHeightPx,
      }
  const styleContract = { paletteId: 'okabe-ito' as const, fontFloorPt: 7 as const }
  const provenance = {
    sourceSha256: v.d.sha256 ?? null,
    rawInputSha256s: v.d.sha256 ? [v.d.sha256] : [],
  }
  const label = isCalibrated
    ? `${v.d.name} · Calibrated Panel`
    : `${v.d.name} · Uncalibrated Panel (px only)`

  const payload = await osiCreateHandoff({
    protocol: 'osi-handoff-v2',
    schemaVersion: 'osi-handoff-v2',
    payloadContract: 'osi.panel.png/1',
    fromStudio: 'pixelogy',
    toStudio: 'figsmith',
    mimeType: 'image/png',
    label,
    fileName,
    bytesBase64: bytesToBase64(bytes),
    calibration,
    styleContract,
    provenance,
    metadata: {
      protocol: 'osi-handoff-v2',
      payloadContract: 'osi.panel.png/1',
      sourceImage: v.d.name,
      // Clean native-aspect exported PNG pixel dimensions (no 36px footer, no baked scale bar)
      widthPx: meta.renderedWidthPx,
      heightPx: meta.renderedHeightPx,
      renderedWidthPx: meta.renderedWidthPx,
      renderedHeightPx: meta.renderedHeightPx,
      sourceWidthPx: meta.sourceWidthPx,
      sourceHeightPx: meta.sourceHeightPx,
      contentRect: meta.contentRect,
      scale: meta.scale,
      um_per_px: meta.umPerPx,
      umPerPx: meta.umPerPx,
      umPerExportedPx: meta.umPerExportedPx,
      calibrationSource: meta.calibrationSource,
      styleContract,
      sha256: v.d.sha256 ?? null,
      ruo: true,
    },
  })
  if (!payload) {
    throw new Error('FigSmith handoff requires the Open Science Infra host.')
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
