import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  Check,
  ChevronLeft,
  ChevronRight,
  Merge,
  Scissors,
  Sparkles,
  Trash2,
  Undo2,
  Zap,
} from 'lucide-react'
import { clamp } from '../../lib/model'

export type TriageDecision = 'pending' | 'accepted' | 'split' | 'merged' | 'deleted'
export type TriageActionType = 'accept' | 'split' | 'merge' | 'delete' | 'next' | 'prev' | 'undo'

export interface UncertaintyBreakdown {
  /** Test-Time Augmentation mask disagreement in [0, 1] */
  ttaDisagreement: number
  /** Mean normalized boundary pixel entropy in [0, 1] */
  boundaryEntropy: number
  /** Absolute morphology outlier z-score (e.g. area / solidity Mahalanobis z) */
  morphologyZScore: number
}

export interface TriageCellItem {
  cellId: number
  label: string
  centroidX: number
  centroidY: number
  areaPx: number
  zSlice?: number
  tFrame?: number
  uncertainty: UncertaintyBreakdown
  decision?: TriageDecision
}

export interface TriageHistoryEntry {
  cellId: number
  previousDecision: TriageDecision
  nextDecision: TriageDecision
  previousIndex: number
}

export interface TriageQueueState {
  items: TriageCellItem[]
  activeIndex: number
  decisions: Record<number, TriageDecision>
  history: TriageHistoryEntry[]
}

export interface ModelAdaptationResult {
  elapsedMs: number
  deltaDice: number | null
  updatedCellsCount: number
  modelLabel: string
}

export interface ProofreadTriageQueueProps {
  cells?: readonly TriageCellItem[]
  maxQueueSize?: number
  keyboardEnabled?: boolean
  onSelectCell?: (cell: TriageCellItem) => void
  onDecision?: (cell: TriageCellItem, decision: Exclude<TriageDecision, 'pending'>) => void
  onAdaptModel?: (
    decisions: Readonly<Record<number, TriageDecision>>,
    reviewedCells: readonly TriageCellItem[],
  ) => Promise<ModelAdaptationResult> | ModelAdaptationResult | void
}

export const HARDEST_QUEUE_DEFAULT_LIMIT = 30

export function computeCompositeUncertainty(u: UncertaintyBreakdown): number {
  const tta = clamp(Number.isFinite(u.ttaDisagreement) ? u.ttaDisagreement : 0, 0, 1)
  const ent = clamp(Number.isFinite(u.boundaryEntropy) ? u.boundaryEntropy : 0, 0, 1)
  const morphNorm = clamp(Math.abs(Number.isFinite(u.morphologyZScore) ? u.morphologyZScore : 0) / 5.0, 0, 1)
  return 0.45 * tta + 0.35 * ent + 0.2 * morphNorm
}

export function selectHardestCells(
  cells: readonly TriageCellItem[],
  limit = HARDEST_QUEUE_DEFAULT_LIMIT,
): TriageCellItem[] {
  const safeLimit = Math.max(1, Math.floor(limit))
  return [...cells]
    .sort((a, b) => {
      const diff = computeCompositeUncertainty(b.uncertainty) - computeCompositeUncertainty(a.uncertainty)
      if (Math.abs(diff) > 1e-12) return diff
      return a.cellId - b.cellId
    })
    .slice(0, safeLimit)
}

export function createInitialTriageState(
  cells: readonly TriageCellItem[],
  limit = HARDEST_QUEUE_DEFAULT_LIMIT,
): TriageQueueState {
  const items = selectHardestCells(cells, limit)
  const decisions: Record<number, TriageDecision> = {}
  for (const c of items) {
    decisions[c.cellId] = c.decision ?? 'pending'
  }
  return {
    items,
    activeIndex: 0,
    decisions,
    history: [],
  }
}

export function mapTriageShortcutKey(
  key: string,
  opts?: {
    ctrlKey?: boolean
    metaKey?: boolean
    altKey?: boolean
    isEditableTarget?: boolean
  },
): TriageActionType | null {
  if (opts?.isEditableTarget) return null
  const lower = key.toLowerCase()
  if ((opts?.ctrlKey || opts?.metaKey) && !opts?.altKey && lower === 'z') {
    return 'undo'
  }
  if (opts?.ctrlKey || opts?.metaKey || opts?.altKey) return null
  if (lower === 'a') return 'accept'
  if (lower === 's') return 'split'
  if (lower === 'm') return 'merge'
  if (lower === 'd') return 'delete'
  if (key === ' ' || key === 'Spacebar' || lower === 'arrowright') return 'next'
  if (lower === 'arrowleft') return 'prev'
  if (lower === 'u') return 'undo'
  return null
}

function findNextIndex(
  items: readonly TriageCellItem[],
  decisions: Readonly<Record<number, TriageDecision>>,
  fromIndex: number,
): number {
  if (items.length === 0) return 0
  // Prefer next pending cell after fromIndex (wrapping around), else advance by 1
  for (let step = 1; step <= items.length; step++) {
    const idx = (fromIndex + step) % items.length
    const item = items[idx]!
    if ((decisions[item.cellId] ?? 'pending') === 'pending') {
      return idx
    }
  }
  return (fromIndex + 1) % items.length
}

export function applyTriageAction(state: TriageQueueState, action: TriageActionType): TriageQueueState {
  if (state.items.length === 0) return state

  if (action === 'undo') {
    if (state.history.length === 0) return state
    const last = state.history[state.history.length - 1]!
    return {
      ...state,
      activeIndex: clamp(last.previousIndex, 0, state.items.length - 1),
      decisions: {
        ...state.decisions,
        [last.cellId]: last.previousDecision,
      },
      history: state.history.slice(0, -1),
    }
  }

  if (action === 'next') {
    return {
      ...state,
      activeIndex: findNextIndex(state.items, state.decisions, state.activeIndex),
    }
  }

  if (action === 'prev') {
    return {
      ...state,
      activeIndex: (state.activeIndex - 1 + state.items.length) % state.items.length,
    }
  }

  const current = state.items[clamp(state.activeIndex, 0, state.items.length - 1)]!
  const decisionMap: Record<'accept' | 'split' | 'merge' | 'delete', Exclude<TriageDecision, 'pending'>> = {
    accept: 'accepted',
    split: 'split',
    merge: 'merged',
    delete: 'deleted',
  }
  const nextDecision = decisionMap[action]
  const previousDecision = state.decisions[current.cellId] ?? 'pending'
  const nextDecisions: Record<number, TriageDecision> = {
    ...state.decisions,
    [current.cellId]: nextDecision,
  }

  return {
    items: state.items,
    activeIndex: findNextIndex(state.items, nextDecisions, state.activeIndex),
    decisions: nextDecisions,
    history: [
      ...state.history,
      {
        cellId: current.cellId,
        previousDecision,
        nextDecision,
        previousIndex: state.activeIndex,
      },
    ],
  }
}

export function summarizeTriageProgress(state: TriageQueueState) {
  const counts = {
    total: state.items.length,
    reviewed: 0,
    pending: 0,
    accepted: 0,
    split: 0,
    merged: 0,
    deleted: 0,
    corrected: 0,
    pctComplete: 0,
  }
  for (const item of state.items) {
    const d = state.decisions[item.cellId] ?? 'pending'
    if (d === 'pending') {
      counts.pending++
    } else {
      counts.reviewed++
      counts[d]++
      if (d !== 'accepted') counts.corrected++
    }
  }
  counts.pctComplete = counts.total > 0 ? Math.round((counts.reviewed / counts.total) * 100) : 0
  return counts
}

export function buildDefaultHardestCells(count = 30): TriageCellItem[] {
  const out: TriageCellItem[] = []
  for (let i = 0; i < count; i++) {
    const rank = i / Math.max(1, count - 1)
    out.push({
      cellId: 1001 + i,
      label: `Cell #${1001 + i}`,
      centroidX: Math.round(90 + ((i * 73) % 840)),
      centroidY: Math.round(70 + ((i * 119) % 620)),
      areaPx: Math.round(240 + ((i * 57) % 680)),
      zSlice: i % 5,
      uncertainty: {
        ttaDisagreement: Number((0.92 - rank * 0.52).toFixed(3)),
        boundaryEntropy: Number((0.88 - rank * 0.48 + ((i % 3) - 1) * 0.03).toFixed(3)),
        morphologyZScore: Number((3.8 - rank * 2.2 + ((i % 4) - 1.5) * 0.15).toFixed(2)),
      },
    })
  }
  return out
}

const DEFAULT_TRIAGE_CELLS = buildDefaultHardestCells(30)

export function ProofreadTriageQueue({
  cells = DEFAULT_TRIAGE_CELLS,
  maxQueueSize = HARDEST_QUEUE_DEFAULT_LIMIT,
  keyboardEnabled = true,
  onSelectCell,
  onDecision,
  onAdaptModel,
}: ProofreadTriageQueueProps) {
  const [queueState, setQueueState] = useState<TriageQueueState>(() =>
    createInitialTriageState(cells, maxQueueSize),
  )
  const [adapting, setAdapting] = useState(false)
  const [lastAdapt, setLastAdapt] = useState<ModelAdaptationResult | null>(null)

  // Re-initialize when input cells reference or queue limit changes
  useEffect(() => {
    setQueueState(createInitialTriageState(cells, maxQueueSize))
    setLastAdapt(null)
  }, [cells, maxQueueSize])

  const activeCell = queueState.items[clamp(queueState.activeIndex, 0, Math.max(0, queueState.items.length - 1))]
  const progress = useMemo(() => summarizeTriageProgress(queueState), [queueState])

  useEffect(() => {
    if (activeCell) onSelectCell?.(activeCell)
  }, [activeCell, onSelectCell])

  const dispatchAction = useCallback(
    (action: TriageActionType) => {
      setQueueState((prev) => {
        const cur = prev.items[clamp(prev.activeIndex, 0, Math.max(0, prev.items.length - 1))]
        const next = applyTriageAction(prev, action)
        if (cur && (action === 'accept' || action === 'split' || action === 'merge' || action === 'delete')) {
          const decided = next.decisions[cur.cellId]
          if (decided && decided !== 'pending') {
            onDecision?.(cur, decided)
          }
        }
        return next
      })
    },
    [onDecision],
  )

  useEffect(() => {
    if (!keyboardEnabled) return
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null
      const isEditable = Boolean(
        target && (target.matches('input,textarea,select') || target.isContentEditable),
      )
      const mapped = mapTriageShortcutKey(e.key, {
        ctrlKey: e.ctrlKey,
        metaKey: e.metaKey,
        altKey: e.altKey,
        isEditableTarget: isEditable,
      })
      if (!mapped) return
      e.preventDefault()
      dispatchAction(mapped)
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [keyboardEnabled, dispatchAction])

  async function handleAdaptModel() {
    if (adapting || progress.reviewed === 0) return
    setAdapting(true)
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now()
    try {
      const reviewedCells = queueState.items.filter((c) => queueState.decisions[c.cellId] !== 'pending')
      const res = await onAdaptModel?.(queueState.decisions, reviewedCells)
      if (res) {
        setLastAdapt(res)
      } else {
        const elapsed = Math.max(0, Math.round((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0))
        setLastAdapt({
          elapsedMs: elapsed,
          deltaDice: null,
          updatedCellsCount: progress.reviewed,
          modelLabel: 'Review Queue Recorded (No Model Connected)',
        })
      }
    } finally {
      setAdapting(false)
    }
  }

  const breakdownRows = activeCell
    ? [
        {
          label: 'TTA Disagreement',
          value: clamp(activeCell.uncertainty.ttaDisagreement, 0, 1),
          display: `${(clamp(activeCell.uncertainty.ttaDisagreement, 0, 1) * 100).toFixed(1)}%`,
          color: 'var(--red)',
        },
        {
          label: 'Boundary Entropy',
          value: clamp(activeCell.uncertainty.boundaryEntropy, 0, 1),
          display: `${(clamp(activeCell.uncertainty.boundaryEntropy, 0, 1) * 100).toFixed(1)}%`,
          color: 'var(--amber)',
        },
        {
          label: 'Morphology z-score',
          value: clamp(Math.abs(activeCell.uncertainty.morphologyZScore) / 5.0, 0, 1),
          display: `${activeCell.uncertainty.morphologyZScore.toFixed(2)}σ`,
          color: 'var(--focus)',
        },
      ]
    : []

  const activeDecision = activeCell ? queueState.decisions[activeCell.cellId] ?? 'pending' : 'pending'

  return (
    <section
      className="card stack"
      data-testid="proofread-triage-queue"
      aria-label="Hardest-30 Active Proofreading Triage Queue"
      style={{ gap: 10 }}
    >
      {/* Header */}
      <div className="row" style={{ flexWrap: 'wrap', gap: 6 }}>
        <div className="row" style={{ gap: 6 }}>
          <Sparkles size={14} />
          <strong style={{ fontSize: 13 }}>Hardest-{queueState.items.length} Cells Triage</strong>
        </div>
        <div className="row" style={{ gap: 5 }}>
          <span className="tag" data-testid="triage-progress-badge">
            {progress.reviewed}/{progress.total} ({progress.pctComplete}%)
          </span>
          <span className={'tag ' + (progress.corrected > 0 ? 'amber' : '')}>
            {progress.corrected} edits
          </span>
        </div>
      </div>

      {/* Progress Bar */}
      <div className="stack" style={{ gap: 4 }}>
        <div
          role="progressbar"
          aria-label="Hardest cells proofreading progress"
          aria-valuenow={progress.reviewed}
          aria-valuemin={0}
          aria-valuemax={progress.total}
          style={{
            height: 7,
            borderRadius: 999,
            background: 'var(--well)',
            border: '1px solid var(--line)',
            overflow: 'hidden',
          }}
        >
          <div
            style={{
              width: `${progress.pctComplete}%`,
              height: '100%',
              background: progress.pctComplete === 100 ? 'var(--green)' : 'var(--focus)',
              transition: 'width 160ms ease',
            }}
          />
        </div>
        <div className="row mono" style={{ fontSize: 10.5, color: 'var(--muted)' }}>
          <span>Accepted: {progress.accepted}</span>
          <span>Split: {progress.split}</span>
          <span>Merge: {progress.merged}</span>
          <span>Delete: {progress.deleted}</span>
        </div>
      </div>

      {/* Active Cell Uncertainty Inspector */}
      {activeCell ? (
        <div
          className="stack"
          data-testid="triage-active-cell"
          style={{
            gap: 8,
            padding: 10,
            borderRadius: 5,
            background: 'var(--panel)',
            border: '1px solid var(--rim)',
          }}
        >
          <div className="row" style={{ flexWrap: 'wrap' }}>
            <div className="row" style={{ gap: 6 }}>
              <strong>{activeCell.label}</strong>
              <span className="mono" style={{ fontSize: 11, color: 'var(--sub)' }}>
                #{queueState.activeIndex + 1}/{queueState.items.length}
              </span>
              <span
                className={
                  'tag ' +
                  (activeDecision === 'accepted'
                    ? 'green'
                    : activeDecision === 'deleted'
                      ? 'danger'
                      : activeDecision === 'pending'
                        ? ''
                        : 'amber')
                }
              >
                {activeDecision}
              </span>
            </div>
            <span className="mono" style={{ fontSize: 11, color: 'var(--amber)' }}>
              Score {(computeCompositeUncertainty(activeCell.uncertainty) * 100).toFixed(1)}%
            </span>
          </div>

          <small className="mono" style={{ color: 'var(--muted)' }}>
            Centroid ({activeCell.centroidX}, {activeCell.centroidY}) px · Area {activeCell.areaPx} px²
            {activeCell.zSlice != null ? ` · Z=${activeCell.zSlice}` : ''}
          </small>

          {/* Uncertainty Breakdown Bars */}
          <div className="stack" style={{ gap: 5 }} aria-label="Uncertainty breakdown">
            {breakdownRows.map((bar) => (
              <div
                key={bar.label}
                style={{
                  display: 'grid',
                  gridTemplateColumns: '125px minmax(0, 1fr) 48px',
                  alignItems: 'center',
                  gap: 8,
                  fontSize: 11,
                }}
              >
                <span style={{ color: 'var(--sub)' }}>{bar.label}</span>
                <div
                  style={{
                    height: 6,
                    borderRadius: 999,
                    background: 'var(--well)',
                    overflow: 'hidden',
                  }}
                >
                  <div
                    style={{
                      width: `${Math.round(bar.value * 100)}%`,
                      height: '100%',
                      background: bar.color,
                    }}
                  />
                </div>
                <span className="mono" style={{ textAlign: 'right', color: 'var(--text)' }}>
                  {bar.display}
                </span>
              </div>
            ))}
          </div>
        </div>
      ) : (
        <small>No uncertain cells in queue.</small>
      )}

      {/* Keyboard-Driven Action Bar */}
      <div
        role="toolbar"
        aria-label="Cell triage actions"
        style={{ display: 'grid', gridTemplateColumns: 'repeat(5, minmax(0, 1fr))', gap: 5 }}
      >
        <button
          type="button"
          className="secondary"
          data-testid="triage-btn-accept"
          onClick={() => dispatchAction('accept')}
        >
          <Check size={12} /> Accept <kbd>A</kbd>
        </button>
        <button
          type="button"
          className="secondary"
          data-testid="triage-btn-split"
          onClick={() => dispatchAction('split')}
        >
          <Scissors size={12} /> Split <kbd>S</kbd>
        </button>
        <button
          type="button"
          className="secondary"
          data-testid="triage-btn-merge"
          onClick={() => dispatchAction('merge')}
        >
          <Merge size={12} /> Merge <kbd>M</kbd>
        </button>
        <button
          type="button"
          className="secondary"
          data-testid="triage-btn-delete"
          onClick={() => dispatchAction('delete')}
        >
          <Trash2 size={12} /> Delete <kbd>D</kbd>
        </button>
        <button
          type="button"
          className="secondary"
          data-testid="triage-btn-next"
          onClick={() => dispatchAction('next')}
        >
          Next <kbd>Space</kbd>
        </button>
      </div>

      {/* Navigation, Undo & Live Model Adaptation */}
      <div className="row" style={{ flexWrap: 'wrap', gap: 6 }}>
        <button
          type="button"
          className="secondary"
          aria-label="Previous cell"
          onClick={() => dispatchAction('prev')}
        >
          <ChevronLeft size={12} /> Prev
        </button>
        <button
          type="button"
          className="secondary"
          aria-label="Next cell"
          onClick={() => dispatchAction('next')}
        >
          Next <ChevronRight size={12} />
        </button>
        <button
          type="button"
          className="secondary"
          disabled={queueState.history.length === 0}
          onClick={() => dispatchAction('undo')}
        >
          <Undo2 size={12} /> Undo ({queueState.history.length})
        </button>
        <button
          type="button"
          className="primary grow"
          data-testid="adapt-model-btn"
          disabled={adapting || progress.reviewed === 0}
          onClick={() => void handleAdaptModel()}
        >
          <Zap size={13} />
          {adapting ? 'Adapting weights…' : 'Adapt Model'}
        </button>
      </div>

      {/* Adaptation Feedback */}
      {lastAdapt && (
        <div
          className="row"
          role="status"
          aria-live="polite"
          data-testid="adapt-model-status"
          style={{
            padding: '6px 9px',
            borderRadius: 5,
            background: 'var(--well)',
            border: '1px solid var(--rim)',
            fontSize: 11,
          }}
        >
          <span className="green mono">
            {lastAdapt.modelLabel} · {lastAdapt.elapsedMs} ms
          </span>
          <span className="mono">
            {lastAdapt.deltaDice !== null
              ? `shift ${lastAdapt.deltaDice.toFixed(3)} (${lastAdapt.updatedCellsCount} labels)`
              : `${lastAdapt.updatedCellsCount} labels reviewed`}
          </span>
        </div>
      )}

      {/* Compact Queue Strip */}
      <div
        role="listbox"
        aria-label="Uncertain cell queue"
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          gap: 4,
          maxHeight: 92,
          overflowY: 'auto',
          paddingTop: 2,
        }}
      >
        {queueState.items.map((item, idx) => {
          const dec = queueState.decisions[item.cellId] ?? 'pending'
          const isCurrent = idx === queueState.activeIndex
          return (
            <button
              key={item.cellId}
              type="button"
              role="option"
              aria-selected={isCurrent}
              onClick={() => setQueueState((prev) => ({ ...prev, activeIndex: idx }))}
              className={isCurrent ? 'active' : ''}
              style={{
                padding: '2px 6px',
                fontSize: 10.5,
                fontFamily: 'var(--mono)',
                border: '1px solid ' + (isCurrent ? 'var(--focus)' : 'var(--line)'),
                color:
                  dec === 'accepted'
                    ? 'var(--green)'
                    : dec === 'deleted'
                      ? 'var(--red)'
                      : dec === 'pending'
                        ? 'var(--sub)'
                        : 'var(--amber)',
              }}
            >
              #{item.cellId}
            </button>
          )
        })}
      </div>
    </section>
  )
}
