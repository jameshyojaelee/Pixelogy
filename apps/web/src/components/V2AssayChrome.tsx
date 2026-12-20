import { AlertTriangle, Info } from 'lucide-react'
import { RUO_NOTICE_TEXT, type AssaySpec } from '../lib/v2-assays'

export function RuoBanner({ notice }: { notice?: string }) {
  return (
    <div className="ruo-banner" role="note" data-testid="ruo-banner">
      <AlertTriangle size={13} />
      <span>{notice || RUO_NOTICE_TEXT}</span>
    </div>
  )
}

export function AssaySubPicker({
  assays,
  activeId,
  onSelect,
}: {
  assays: readonly AssaySpec[]
  activeId: string
  onSelect: (id: string) => void
}) {
  const active = assays.find((a) => a.id === activeId) ?? assays[0]
  return (
    <div className="assay-picker" data-testid="assay-sub-picker">
      <div className="assay-chips" role="tablist" aria-label="Assay sub-picker">
        {assays.map((assay) => {
          const isCurrent = assay.id === active?.id
          return (
            <button
              key={assay.id}
              type="button"
              role="tab"
              aria-selected={isCurrent}
              title={assay.label}
              className={'assay-chip ' + (isCurrent ? 'active' : '')}
              onClick={() => onSelect(assay.id)}
            >
              <span>{assay.shortLabel}</span>
              {assay.ruo && <em className="ruo-pill">RUO</em>}
            </button>
          )
        })}
      </div>
      {active && (
        <p className="quick-guide" data-testid="assay-quick-guide">
          <Info size={12} />
          <span>{active.quickGuide}</span>
        </p>
      )}
    </div>
  )
}

export function DemoInputBadge({ label }: { label: string }) {
  return (
    <div className="demo-badge" data-testid="demo-input-badge">
      <span>Demo input · {label}</span>
    </div>
  )
}

export function MetricGrid({ items }: { items: Array<[string, string]> }) {
  return (
    <div className="metrics">
      {items.map(([label, value]) => (
        <div key={label}>
          <small>{label}</small>
          <strong>{value}</strong>
        </div>
      ))}
    </div>
  )
}

export function MiniSvgCurve({
  title,
  meta,
  xValues,
  yValues,
  fitYValues,
  thresholdY,
  ariaLabel,
}: {
  title: string
  meta?: string
  xValues: number[]
  yValues: number[]
  fitYValues?: (number | null)[]
  thresholdY?: number
  ariaLabel: string
}) {
  const finiteY = [
    ...yValues.filter(Number.isFinite),
    ...(fitYValues?.filter((v): v is number => v != null && Number.isFinite(v)) ?? []),
    ...(thresholdY != null && Number.isFinite(thresholdY) ? [thresholdY] : []),
  ]
  if (!xValues.length || !finiteY.length) return null
  const minX = Math.min(...xValues)
  const maxX = Math.max(...xValues)
  const minY = Math.min(...finiteY)
  const maxY = Math.max(...finiteY)
  const sx = (x: number) => 12 + ((x - minX) / Math.max(1e-9, maxX - minX)) * 256
  const sy = (y: number) => 70 - ((y - minY) / Math.max(1e-9, maxY - minY)) * 58

  const rawLine = xValues
    .map((x, i) => (Number.isFinite(yValues[i]) ? `${sx(x).toFixed(1)},${sy(yValues[i]!).toFixed(1)}` : ''))
    .filter(Boolean)
    .join(' ')

  const fitLine = fitYValues
    ? xValues
        .map((x, i) => {
          const fy = fitYValues[i]
          return fy != null && Number.isFinite(fy) ? `${sx(x).toFixed(1)},${sy(fy).toFixed(1)}` : ''
        })
        .filter(Boolean)
        .join(' ')
    : ''

  return (
    <div className="sci-chart">
      <div className="row">
        <small>{title}</small>
        {meta && <small className="mono">{meta}</small>}
      </div>
      <svg viewBox="0 0 280 80" className="chart-svg" style={{ height: 80 }} aria-label={ariaLabel}>
        <path d="M12 12H268M12 41H268M12 70H268" stroke="var(--rim)" strokeDasharray="2 3" />
        {thresholdY != null && Number.isFinite(thresholdY) && (
          <line
            x1="12"
            x2="268"
            y1={sy(thresholdY)}
            y2={sy(thresholdY)}
            stroke="var(--amber)"
            strokeDasharray="4 2"
            strokeWidth="1"
          />
        )}
        {!fitLine && rawLine && (
          <polyline fill="none" stroke="var(--focus)" strokeWidth="1.5" points={rawLine} />
        )}
        {fitLine && (
          <>
            {xValues.map((x, i) =>
              Number.isFinite(yValues[i]) ? (
                <circle key={i} cx={sx(x)} cy={sy(yValues[i]!)} r={2} fill="var(--sub)" opacity="0.7" />
              ) : null,
            )}
            <polyline fill="none" stroke="var(--focus)" strokeWidth="1.7" points={fitLine} />
          </>
        )}
      </svg>
    </div>
  )
}
