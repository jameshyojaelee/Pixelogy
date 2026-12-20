import { useEffect, useMemo, useRef, useState } from 'react'
import { Download, FolderOpen, Play, Square, Upload, X, FileImage } from 'lucide-react'
import type { PrivacyTier } from '@pixelogy/data'
import {
  exportBatchTsv,
  runBatchFiles,
  sendBatchToSigCurve,
  type BatchFileRow,
} from '../lib/batch'
import { download, modes, type Mode } from '../lib/model'

type SortKey = 'name' | 'mode' | 'width' | 'primaryNumeric' | 'reviewer2Status'

export function BatchPanel({
  onClose,
  onNotify,
  privacyTier = 'open_local_default',
}: {
  onClose: () => void
  onNotify?: (msg: string) => void
  privacyTier?: PrivacyTier
}) {
  const fileRef = useRef<HTMLInputElement>(null)
  const dirRef = useRef<HTMLInputElement>(null)
  const abortRef = useRef<AbortController | null>(null)

  useEffect(() => {
    return () => {
      abortRef.current?.abort()
    }
  }, [])

  const [files, setFiles] = useState<File[]>([])
  const [targetMode, setTargetMode] = useState<Mode | 'Auto'>('Auto')
  const [rows, setRows] = useState<BatchFileRow[]>([])
  const [running, setRunning] = useState(false)
  const [progress, setProgress] = useState({ done: 0, total: 0, current: '' })
  const [sortKey, setSortKey] = useState<SortKey>('name')
  const [sortAsc, setSortAsc] = useState(true)

  const imageExt = /\.(tif|tiff|ome\.tif|ome\.tiff|png|jpe?g|gif|bmp|webp|svs|czi|nd2|qptiff|gel)$/i

  function acceptFiles(list: FileList | null) {
    if (!list || list.length === 0) return
    const filtered = Array.from(list).filter((f) => imageExt.test(f.name) || f.type.startsWith('image/'))
    if (filtered.length === 0) {
      onNotify?.('No supported bio-imaging files found in selection.')
      return
    }
    setFiles(filtered)
    setRows(
      filtered.map((f, i) => ({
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
      })),
    )
    setProgress({ done: 0, total: filtered.length, current: '' })
  }

  async function startRun() {
    if (files.length === 0 || running) return
    const controller = new AbortController()
    abortRef.current = controller
    setRunning(true)
    try {
      const finalRows = await runBatchFiles(files, targetMode, {
        signal: controller.signal,
        onRow: (row, idx) => {
          setRows((prev) => {
            const next = [...prev]
            next[idx] = row
            return next
          })
        },
        onProgress: (done, total, current) => {
          setProgress({ done, total, current })
        },
      })
      const okCount = finalRows.filter((r) => r.status === 'done').length
      const errCount = finalRows.filter((r) => r.status === 'error').length
      onNotify?.(
        controller.signal.aborted
          ? `Batch cancelled (${okCount}/${files.length} finished)`
          : `Batch complete: ${okCount}/${files.length} passed${errCount ? `, ${errCount} failed` : ''}`,
      )
    } finally {
      setRunning(false)
      abortRef.current = null
    }
  }

  function cancelRun() {
    abortRef.current?.abort()
  }

  const sortedRows = useMemo(() => {
    const copy = [...rows]
    copy.sort((a, b) => {
      const dir = sortAsc ? 1 : -1
      if (sortKey === 'width') return (a.width * a.height - b.width * b.height) * dir
      if (sortKey === 'primaryNumeric') {
        const av = a.primaryNumeric ?? -Infinity
        const bv = b.primaryNumeric ?? -Infinity
        return (av - bv) * dir
      }
      return String(a[sortKey]).localeCompare(String(b[sortKey])) * dir
    })
    return copy
  }, [rows, sortKey, sortAsc])

  function toggleSort(key: SortKey) {
    if (sortKey === key) setSortAsc((v) => !v)
    else {
      setSortKey(key)
      setSortAsc(true)
    }
  }

  const completedCount = rows.filter((r) => r.status === 'done').length
  const pctDone = progress.total > 0 ? Math.round((progress.done / progress.total) * 100) : 0

  return (
    <div className="batch-panel" role="region" aria-label="Batch Folder Runner">
      <div className="batch-head">
        <div>
          <h3>Batch Folder Runner</h3>
          <small>Sequential pure-Rust WASM decoding &amp; quantification (memory-bounded)</small>
        </div>
        <button type="button" className="batch-icon-btn" aria-label="Close batch runner" onClick={onClose}>
          <X size={15} />
        </button>
      </div>

      <div className="batch-toolbar">
        <input
          ref={fileRef}
          type="file"
          multiple
          hidden
          onChange={(e) => {
            acceptFiles(e.target.files)
            e.target.value = ''
          }}
        />
        <input
          ref={dirRef}
          type="file"
          multiple
          hidden
          {...({ webkitdirectory: '', directory: '' } as Record<string, string>)}
          onChange={(e) => {
            acceptFiles(e.target.files)
            e.target.value = ''
          }}
        />
        <button type="button" className="secondary" disabled={running} onClick={() => fileRef.current?.click()}>
          <FileImage size={14} /> Select files
        </button>
        <button type="button" className="secondary" disabled={running} onClick={() => dirRef.current?.click()}>
          <FolderOpen size={14} /> Select folder
        </button>
        <label className="batch-mode">
          <span>Mode</span>
          <select
            aria-label="Batch analysis mode"
            value={targetMode}
            disabled={running}
            onChange={(e) => setTargetMode(e.target.value as Mode | 'Auto')}
          >
            <option value="Auto">Auto-detect</option>
            {modes.map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>
        </label>
        {!running ? (
          <button type="button" className="primary" disabled={files.length === 0} onClick={() => void startRun()}>
            <Play size={13} /> Run batch ({files.length})
          </button>
        ) : (
          <button type="button" className="secondary" onClick={cancelRun}>
            <Square size={13} /> Cancel
          </button>
        )}
      </div>

      {progress.total > 0 && (
        <div className="batch-progress">
          <div className="batch-progress-bar">
            <div style={{ width: `${pctDone}%` }} />
          </div>
          <small className="mono">
            {progress.done}/{progress.total} ({pctDone}%)
            {progress.current ? ` · ${progress.current}` : ''}
          </small>
        </div>
      )}

      <div className="batch-table-wrap">
        {rows.length === 0 ? (
          <div className="batch-empty">
            Select a folder or multiple bio-imaging files (TIFF, OME-TIFF, PNG, JPEG, SVS, CZI, GEL) to quantify
            reproducibly in batch.
          </div>
        ) : (
          <table className="batch-table">
            <thead>
              <tr>
                <th>
                  <button type="button" onClick={() => toggleSort('name')}>
                    File
                  </button>
                </th>
                <th>
                  <button type="button" onClick={() => toggleSort('mode')}>
                    Mode
                  </button>
                </th>
                <th>
                  <button type="button" onClick={() => toggleSort('width')}>
                    Dims
                  </button>
                </th>
                <th>
                  <button type="button" onClick={() => toggleSort('primaryNumeric')}>
                    Primary Metric
                  </button>
                </th>
                <th>
                  <button type="button" onClick={() => toggleSort('reviewer2Status')}>
                    Reviewer #2
                  </button>
                </th>
              </tr>
            </thead>
            <tbody>
              {sortedRows.map((r) => (
                <tr key={r.id} className={r.status === 'error' ? 'batch-row-err' : ''}>
                  <td title={r.path}>{r.name}</td>
                  <td>{r.mode}</td>
                  <td className="mono">
                    {r.width > 0 ? `${r.width}×${r.height} · ${r.dtype}` : r.status}
                  </td>
                  <td className="mono" title={r.error || r.primaryMetricLabel}>
                    {r.status === 'error' ? r.error : `${r.primaryMetricValue}`}
                  </td>
                  <td>
                    <span className={`batch-badge batch-badge-${r.reviewer2Status}`}>
                      {r.reviewer2Status === 'pending'
                        ? '-'
                        : r.reviewer2Status === 'pass'
                          ? 'PASS'
                          : `${r.reviewer2Status.toUpperCase()} (${r.reviewer2Issues})`}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      <div className="batch-foot">
        <small className="mono">{completedCount} quantified</small>
        <div className="batch-foot-actions">
          <button
            type="button"
            className="secondary"
            disabled={completedCount === 0}
            onClick={() => {
              download('pixelogy-batch-results.tsv', exportBatchTsv(rows))
              onNotify?.('Exported batch TSV')
            }}
          >
            <Download size={13} /> Export Batch TSV
          </button>
          <button
            type="button"
            className="secondary"
            disabled={completedCount === 0}
            onClick={() => {
              void sendBatchToSigCurve(rows, privacyTier)
                .then((res) => {
                  if (res.tier === 'url_hash' && res.handoffUrl && privacyTier === 'open_local_default') {
                    window.open(res.handoffUrl, '_blank', 'noopener')
                    onNotify?.('Opened batch in SigCurve (URL hash handoff)')
                  } else if (res.tier === 'local_download' && res.downloadArtifacts) {
                    download(res.downloadArtifacts.jsonFilename, res.downloadArtifacts.jsonContent)
                    if (res.downloadArtifacts.pzfxFilename && res.downloadArtifacts.pzfxContent) {
                      download(res.downloadArtifacts.pzfxFilename, res.downloadArtifacts.pzfxContent)
                    }
                    onNotify?.('Saved SigCurve batch handoff (.json + .pzfx)')
                  } else {
                    onNotify?.(`Sent batch to SigCurve (${res.tier})`)
                  }
                })
                .catch((err) => onNotify?.(err instanceof Error ? err.message : 'SigCurve handoff failed'))
            }}
          >
            <Upload size={13} /> Send Batch to SigCurve
          </button>
        </div>
      </div>
    </div>
  )
}
