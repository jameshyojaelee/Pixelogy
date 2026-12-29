import {
  buildSigCurveHandoff,
  scrubPhiMetadata,
  sendToSigCurve,
  type QuantitativeObservation,
  type SendToSigCurveOptions,
} from '@pixelogy/core'
import type { PrivacyTier } from '@pixelogy/data'
import { analyzeDocumentWasm, openSource, runAuditWithWasm } from './data'
import { audit, quantify } from './measure'
import { initial, effectivePixelSize, modes, type AnyMode, type Dataset, type Mode } from './model'

export interface BatchFileRow {
  id: string
  name: string
  path: string
  status: 'pending' | 'running' | 'done' | 'error'
  mode: AnyMode
  width: number
  height: number
  dtype: string
  primaryMetricLabel: string
  primaryMetricValue: string
  primaryNumeric: number | null
  reviewer2Status: 'pass' | 'warn' | 'error' | 'pending'
  reviewer2Issues: number
  durationMs: number
  error?: string
  summaryMetrics: Record<string, string>
}

export interface BatchRunCallbacks {
  onRow?: (row: BatchFileRow, index: number) => void
  onProgress?: (completed: number, total: number, currentFile: string) => void
  signal?: AbortSignal
}

function extractPrimaryMetric(
  ds: Dataset,
  measures: Record<string, string>,
  wasmSnap: Awaited<ReturnType<typeof analyzeDocumentWasm>>,
): { label: string; value: string; numeric: number | null } {
  if (ds.mode === modes[0]) {
    if (wasmSnap.blot) {
      const nLanes = wasmSnap.blot.lanes.length
      const nBands = wasmSnap.blot.lanes.reduce((acc, l) => acc + l.peaks.length, 0)
      return { label: 'Lanes / Bands', value: `${nLanes} L · ${nBands} B`, numeric: nBands }
    }
    const bands = Number(measures['Bands'] ?? '0')
    return { label: 'Bands', value: `${measures['Lanes'] ?? 0} L · ${bands} B`, numeric: bands }
  }
  if (ds.mode === modes[1]) {
    if (wasmSnap.colocalization && Number.isFinite(wasmSnap.colocalization.pearson_r)) {
      const r = wasmSnap.colocalization.pearson_r
      return { label: 'Pearson r', value: r.toFixed(4), numeric: r }
    }
    const peak = Number(measures['Peak'] ?? 'NaN')
    return {
      label: 'Peak',
      value: Number.isFinite(peak) ? String(peak) : 'N/A',
      numeric: Number.isFinite(peak) ? peak : null,
    }
  }
  if (ds.mode === modes[2]) {
    const count = wasmSnap.segmentation?.objectCount ?? Number(measures['Objects'] ?? '0')
    return { label: 'Cells', value: String(count), numeric: Number.isFinite(count) ? count : null }
  }
  if (ds.mode === modes[3]) {
    const h = wasmSnap.histology?.report
    if (h) {
      return {
        label: 'Positive % / H-Score',
        value: `${h.positive_area_pct.toFixed(1)}% · H ${h.pixel_h_score.toFixed(1)}`,
        numeric: h.positive_area_pct,
      }
    }
    return { label: 'Histology', value: 'Deconvolved', numeric: null }
  }
  // Colony & Wound
  if (wasmSnap.colony) {
    const total = wasmSnap.colony.wells.reduce((acc, w) => acc + w.colony_count, 0)
    return { label: 'Colonies', value: String(total), numeric: total }
  }
  if (wasmSnap.spheroid) {
    const effPx = effectivePixelSize(ds)
    const d = wasmSnap.spheroid.equiv_diameter_um
    const unit = effPx != null ? 'µm' : 'px'
    return { label: `Spheroid Ø (${unit})`, value: `${d.toFixed(1)} ${unit}`, numeric: d }
  }
  const cols = Number(measures['Colonies'] ?? 'NaN')
  return {
    label: 'Colonies',
    value: Number.isFinite(cols) ? String(cols) : 'N/A',
    numeric: Number.isFinite(cols) ? cols : null,
  }
}

export async function runBatchFiles(
  files: File[],
  targetMode: Mode | 'Auto',
  callbacks: BatchRunCallbacks = {},
): Promise<BatchFileRow[]> {
  const rows: BatchFileRow[] = files.map((f, i) => ({
    id: `${i}-${f.name}`,
    name: f.name,
    path: (f as File & { webkitRelativePath?: string }).webkitRelativePath || f.name,
    status: 'pending',
    mode: targetMode === 'Auto' ? modes[1] : targetMode,
    width: 0,
    height: 0,
    dtype: '-',
    primaryMetricLabel: '-',
    primaryMetricValue: '-',
    primaryNumeric: null,
    reviewer2Status: 'pending',
    reviewer2Issues: 0,
    durationMs: 0,
    summaryMetrics: {},
  }))

  for (let i = 0; i < files.length; i++) {
    if (callbacks.signal?.aborted) break
    const file = files[i]!
    const row = { ...rows[i]!, status: 'running' as const }
    rows[i] = row
    callbacks.onRow?.(row, i)
    callbacks.onProgress?.(i, files.length, file.name)

    const t0 = performance.now()
    try {
      const decoded = await openSource(file)
      const ds: Dataset = targetMode === 'Auto' ? decoded : { ...decoded, mode: targetMode }
      const st = initial(ds)
      const wasmSnap = await analyzeDocumentWasm(ds, st, 0)
      const localQ = quantify(ds, st, 0)
      const primary = extractPrimaryMetric(ds, localQ.measures, wasmSnap)

      let revStatus: BatchFileRow['reviewer2Status'] = 'pass'
      let revIssues = 0
      try {
        const wasmAudit = await runAuditWithWasm(ds, st, 'nature', 0)
        if (wasmAudit) {
          const errs = wasmAudit.findings.filter((f) => f.severity === 'error').length
          const warns = wasmAudit.findings.filter((f) => f.severity === 'warning').length
          revIssues = errs + warns
          revStatus = errs > 0 ? 'error' : warns > 0 ? 'warn' : 'pass'
        } else {
          const rules = audit(ds, st)
          const errs = rules.filter(([, s]) => s === 'error').length
          const warns = rules.filter(([, s]) => s === 'warn').length
          revIssues = errs + warns
          revStatus = errs > 0 ? 'error' : warns > 0 ? 'warn' : 'pass'
        }
      } catch {
        revStatus = 'warn'
      }

      const doneRow: BatchFileRow = {
        ...row,
        status: 'done',
        mode: ds.mode,
        width: ds.width,
        height: ds.height,
        dtype: ds.sourceDtype,
        primaryMetricLabel: primary.label,
        primaryMetricValue: primary.value,
        primaryNumeric: primary.numeric,
        reviewer2Status: revStatus,
        reviewer2Issues: revIssues,
        durationMs: Math.round(performance.now() - t0),
        summaryMetrics: localQ.measures,
      }
      rows[i] = doneRow
      callbacks.onRow?.(doneRow, i)
    } catch (err) {
      const errRow: BatchFileRow = {
        ...row,
        status: 'error',
        error: err instanceof Error ? err.message : String(err),
        reviewer2Status: 'error',
        durationMs: Math.round(performance.now() - t0),
      }
      rows[i] = errRow
      callbacks.onRow?.(errRow, i)
    }

    // Yield one macrotask so UI repaints and decoded pixel arrays are GC-eligible
    await new Promise((resolve) => setTimeout(resolve, 0))
  }

  callbacks.onProgress?.(
    rows.filter((r) => r.status === 'done' || r.status === 'error').length,
    files.length,
    '',
  )
  return rows
}

export function exportBatchTsv(rows: readonly BatchFileRow[]): string {
  const header = [
    'File',
    'Path',
    'Status',
    'Mode',
    'Width',
    'Height',
    'Dtype',
    'Primary_Metric',
    'Primary_Value',
    'Primary_Numeric',
    'Reviewer2_Status',
    'Reviewer2_Issues',
    'Duration_ms',
    'Error',
  ]
  const esc = (v: unknown) => String(v ?? '').replace(/[\t\r\n]+/g, ' ')
  const lines = [header.join('\t')]
  for (const r of rows) {
    lines.push(
      [
        r.name,
        r.path,
        r.status,
        r.mode,
        r.width,
        r.height,
        r.dtype,
        r.primaryMetricLabel,
        r.primaryMetricValue,
        r.primaryNumeric ?? '',
        r.reviewer2Status,
        r.reviewer2Issues,
        r.durationMs,
        r.error ?? '',
      ]
        .map(esc)
        .join('\t'),
    )
  }
  return lines.join('\n') + '\n'
}

export async function sendBatchToSigCurve(
  rows: readonly BatchFileRow[],
  privacyTier: PrivacyTier = 'open_local_default',
  options: Omit<SendToSigCurveOptions, 'privacyTier'> = {},
) {
  const valid = rows.filter((r) => r.status === 'done' && r.primaryNumeric !== null)
  if (valid.length === 0) {
    throw new Error('No numeric batch measurements ready for SigCurve handoff.')
  }
  const redact = privacyTier !== 'open_local_default'
  const rawYTitle = valid[0]!.primaryMetricLabel || 'Measurement'
  const yTitle = redact ? scrubPhiMetadata(rawYTitle) : rawYTitle
  const conditionMap = new Map<string, string>()
  const observations: QuantitativeObservation[] = valid.map((r, idx) => {
    // Derive biological replicate/condition cleanly from folder path or filename prefix
    const segments = r.path.split(/[\\/]/).filter(Boolean)
    const rawCondition = segments.length >= 2 ? segments[segments.length - 2]! : r.mode
    if (redact) {
      let anonCond = conditionMap.get(rawCondition)
      if (!anonCond) {
        anonCond = `Condition_${conditionMap.size + 1}`
        conditionMap.set(rawCondition, anonCond)
      }
      return {
        condition: anonCond,
        biologicalReplicateId: `Replicate_${idx + 1}`,
        sampleName: `Sample_${idx + 1}`,
        value: r.primaryNumeric!,
      }
    }
    return {
      condition: rawCondition,
      biologicalReplicateId: r.name.replace(/\.[^.]+$/, '') || `Replicate_${idx + 1}`,
      sampleName: r.name,
      value: r.primaryNumeric!,
    }
  })
  const studyTitle = redact
    ? scrubPhiMetadata(`Pixelogy Batch (${valid.length} files)`)
    : `Pixelogy Batch (${valid.length} files)`
  const agg = buildSigCurveHandoff({
    studyTitle,
    yTitle,
    observations,
    allowPseudoreplicationOverride: valid.length === 1,
  })
  // Default metrics_only_redaction and airgapped_local_only to local download rather than external URL hash
  const transportPrivacyTier: PrivacyTier = redact ? 'airgapped_local_only' : 'open_local_default'
  return sendToSigCurve(agg.payload, { ...options, privacyTier: transportPrivacyTier })
}
