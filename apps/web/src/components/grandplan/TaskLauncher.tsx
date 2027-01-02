import { useMemo, useState } from 'react'
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Boxes,
  Clock,
  FolderOpen,
  Grid3X3,
  Layers3,
  Microscope,
  ScanLine,
  ShieldCheck,
  Sliders,
  Sparkles,
  type LucideIcon,
} from 'lucide-react'
import { RUO_NOTICE_TEXT } from '../../lib/v2-assays'
import { allStudioModes, type AnyMode } from '../../lib/model'

export type GrandPlanTaskId =
  | 'blots_gels'
  | 'cells_3d'
  | 'wsi_spatial'
  | 'live_cell_4d'
  | 'plates_screens'
  | 'forensics_verify'

export interface GrandPlanTaskCard {
  id: GrandPlanTaskId
  title: string
  subtitle: string
  description: string
  studioMode: AnyMode
  highlights: readonly string[]
  ruo?: boolean
  badge?: string
}

export interface RecentPixelogyStudy {
  studyId: string
  fileName: string
  title: string
  updatedUtc: string
  taskId: GrandPlanTaskId
  sourceCount: number
  firewallVerified: boolean
}

export interface TaskLauncherProps {
  recentStudies?: readonly RecentPixelogyStudy[]
  initialExpertMode?: boolean
  ruoNotice?: string
  onSelectTask?: (task: GrandPlanTaskCard) => void
  onOpenStudy?: (study: RecentPixelogyStudy) => void
  onBrowseStudyFile?: () => void
  onToggleExpertMode?: (enabled: boolean) => void
  onSelectStudioMode?: (mode: AnyMode) => void
}

export const GRANDPLAN_TASK_CARDS: readonly GrandPlanTaskCard[] = [
  {
    id: 'blots_gels',
    title: 'Blots & Gels',
    subtitle: 'Densitometry · DNA Ladders · EMSA',
    description:
      'Auto-detect curved lanes, background-corrected bands, Total Protein Normalization, and Nature/PLOS uncropped checks.',
    studioMode: 'Blot & Gel',
    highlights: ['Curved Viterbi lanes', '12-bit clip guard', 'pStash & SigCurve'],
    badge: '0-bit drift',
  },
  {
    id: 'cells_3d',
    title: 'Cells & 3D',
    subtitle: 'Fluorescence · Deconvolution · Proofreading',
    description:
      'Quantify multi-channel Z-stacks, run 3D Richardson–Lucy deconvolution, and triage the Hardest-30 cells in <2 s.',
    studioMode: 'Fluorescence & 3D',
    highlights: ['3D watershed', 'Active SAM2 triage', 'Costes coloc'],
  },
  {
    id: 'wsi_spatial',
    title: 'Whole Slides & Spatial',
    subtitle: 'Multiplex IF · IHC · Spatial Omics',
    description:
      'Explore pyramid whole-slide images, H-DAB nuclear H-score, and Ripley / neighborhood spatial statistics.',
    studioMode: 'Spatial IF & AI',
    highlights: ['OME-Zarr tiles', 'Spatial neighborhoods', 'H-score / Allred'],
    ruo: true,
    badge: 'RUO',
  },
  {
    id: 'live_cell_4d',
    title: 'Live-Cell 4D',
    subtitle: 'Tracking · Mitosis Lineages · 4D Movies',
    description:
      'Track dividing single cells across time-lapse stacks, edit phylogenetic trees, and compose WebGPU 4D movies.',
    studioMode: 'Live, Kinetics & Behavior',
    highlights: ['Lineage tree SVG', 'Multi-channel traces', '4D Movie Composer'],
  },
  {
    id: 'plates_screens',
    title: 'Plates & Screens',
    subtitle: '96/384/1536-Well · Cell Painting · EC50',
    description:
      'Drill seamlessly from Plate to Well to FOV to Single Cell with Z\'-factor, SSMD, Cell Painting mAP, and SigCurve EC50.',
    studioMode: 'Microbiology & Plates',
    highlights: ['Z\' & SSMD QC', 'Cell Painting mAP', 'SigCurve EC50'],
  },
  {
    id: 'forensics_verify',
    title: 'Forensics & Verify',
    subtitle: 'C2PA Receipts · Blinding · Bead PSF',
    description:
      'Run 100% local manuscript screening, TetraSpeck 3D PSF passports, cryptographic blinding, and C2PA figure receipts.',
    studioMode: 'Preclinical 3D & Integrity',
    highlights: ['C2PA receipt', 'SHA-256 blinding', 'Median FOV picker'],
    badge: 'Air-gapped',
  },
] as const

export const DEFAULT_RECENT_STUDIES: readonly RecentPixelogyStudy[] = [
  {
    studyId: 'study_erk_4d_01',
    fileName: 'erk_ktr_live_division.pixelogy-study',
    title: 'ERK-KTR Live Mitosis Cohort (48 h)',
    updatedUtc: '2026-04-12T16:40:00Z',
    taskId: 'live_cell_4d',
    sourceCount: 4,
    firewallVerified: true,
  },
  {
    studyId: 'study_hcs_384_02',
    fileName: 'kinase_screen_384_cp.pixelogy-study',
    title: 'Kinase Library Cell Painting (384-Well)',
    updatedUtc: '2026-04-11T09:15:00Z',
    taskId: 'plates_screens',
    sourceCount: 12,
    firewallVerified: true,
  },
  {
    studyId: 'study_wb_tpn_03',
    fileName: 'akt_phospho_dilution.pixelogy-study',
    title: 'pAkt / Total Akt Dilution Series',
    updatedUtc: '2026-04-09T21:05:00Z',
    taskId: 'blots_gels',
    sourceCount: 2,
    firewallVerified: true,
  },
] as const

const TASK_ICON_MAP: Record<GrandPlanTaskId, LucideIcon> = {
  blots_gels: ScanLine,
  cells_3d: Layers3,
  wsi_spatial: Microscope,
  live_cell_4d: Activity,
  plates_screens: Grid3X3,
  forensics_verify: ShieldCheck,
}

export function resolveStudioModeForTask(taskId: GrandPlanTaskId): AnyMode {
  const found = GRANDPLAN_TASK_CARDS.find((c) => c.id === taskId)
  return found ? found.studioMode : 'Blot & Gel'
}

export function filterTaskCards(
  query: string,
  cards: readonly GrandPlanTaskCard[] = GRANDPLAN_TASK_CARDS,
): GrandPlanTaskCard[] {
  const q = query.trim().toLowerCase()
  if (!q) return [...cards]
  return cards.filter((c) => {
    const haystack = [c.title, c.subtitle, c.description, c.studioMode, ...c.highlights]
      .join(' ')
      .toLowerCase()
    return haystack.includes(q)
  })
}

export function validateStudyFileName(fileName: string): boolean {
  const trimmed = fileName.trim()
  return trimmed.length > '.pixelogy-study'.length && trimmed.endsWith('.pixelogy-study')
}

export function TaskLauncher({
  recentStudies = DEFAULT_RECENT_STUDIES,
  initialExpertMode = false,
  ruoNotice = RUO_NOTICE_TEXT,
  onSelectTask,
  onOpenStudy,
  onBrowseStudyFile,
  onToggleExpertMode,
  onSelectStudioMode,
}: TaskLauncherProps) {
  const [expertMode, setExpertMode] = useState(initialExpertMode)
  const [selectedTaskId, setSelectedTaskId] = useState<GrandPlanTaskId | null>(null)
  const [filterQuery, setFilterQuery] = useState('')

  const visibleCards = useMemo(() => filterTaskCards(filterQuery), [filterQuery])
  const validRecentStudies = useMemo(
    () => recentStudies.filter((s) => validateStudyFileName(s.fileName)),
    [recentStudies],
  )

  function handleToggleExpert() {
    const next = !expertMode
    setExpertMode(next)
    onToggleExpertMode?.(next)
  }

  function handleTaskPick(card: GrandPlanTaskCard) {
    setSelectedTaskId(card.id)
    onSelectTask?.(card)
  }

  return (
    <section
      className="card stack"
      data-testid="grandplan-task-launcher"
      aria-label="Pixelogy Task Launcher"
      style={{ gap: 12 }}
    >
      {/* Header & Expert Studio Toggle */}
      <div className="row" style={{ flexWrap: 'wrap', gap: 8 }}>
        <div className="stack" style={{ gap: 2, flex: '1 1 220px' }}>
          <div className="row" style={{ justifyContent: 'flex-start', gap: 6 }}>
            <Sparkles size={14} />
            <h3 style={{ margin: 0 }}>Workflow Task Launcher</h3>
            <span className="tag">Grand Plan Studio</span>
          </div>
          <small>
            Progressive disclosure entry: pick an assay workflow or toggle Expert Studio for full 8-mode &amp; DAG controls.
          </small>
        </div>

        <button
          type="button"
          role="switch"
          aria-checked={expertMode}
          aria-label="Toggle Expert Studio mode"
          data-testid="expert-studio-toggle"
          className={expertMode ? 'primary' : 'secondary'}
          onClick={handleToggleExpert}
          style={{ gap: 6, fontSize: 11.5 }}
        >
          <Sliders size={13} />
          Expert Studio: {expertMode ? 'ON' : 'OFF'}
        </button>
      </div>

      {/* Prominent RUO Notice */}
      <div className="ruo-banner" role="note" data-testid="task-launcher-ruo-banner">
        <AlertTriangle size={14} />
        <span>
          <strong>{ruoNotice}</strong> Quantification operates strictly on immutable raw float32/16-bit buffers
          (Display &ne; Quantification firewall active).
        </span>
      </div>

      {/* Search filter in Expert mode or when many tasks */}
      <div className="row" style={{ gap: 8, flexWrap: 'wrap' }}>
        <input
          type="search"
          aria-label="Filter workflow cards"
          placeholder="Filter workflows (e.g. blot, 3D, spatial, 4D, plate, C2PA)…"
          value={filterQuery}
          onChange={(e) => setFilterQuery(e.target.value)}
          style={{ flex: '1 1 220px', fontSize: 12 }}
        />
        <button
          type="button"
          className="secondary"
          data-testid="open-study-file-btn"
          onClick={() => onBrowseStudyFile?.()}
        >
          <FolderOpen size={13} /> Open .pixelogy-study
        </button>
      </div>

      {/* 6-Card Task Grid */}
      <div
        role="list"
        aria-label="Primary bio-imaging workflows"
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
          gap: 10,
        }}
      >
        {visibleCards.map((card) => {
          const Icon = TASK_ICON_MAP[card.id]
          const isSelected = selectedTaskId === card.id
          return (
            <button
              key={card.id}
              type="button"
              role="listitem"
              data-testid={`task-card-${card.id}`}
              aria-pressed={isSelected}
              className={'card stack ' + (isSelected ? 'selected' : '')}
              onClick={() => handleTaskPick(card)}
              style={{
                textAlign: 'left',
                alignItems: 'stretch',
                justifyContent: 'space-between',
                gap: 8,
                padding: 12,
                whiteSpace: 'normal',
                background: isSelected ? 'var(--selected)' : 'var(--panel)',
                borderColor: isSelected ? 'var(--focus)' : 'var(--rim)',
              }}
            >
              <div className="stack" style={{ gap: 6 }}>
                <div className="row" style={{ justifyContent: 'space-between', alignItems: 'center' }}>
                  <span className="row" style={{ gap: 6 }}>
                    <Icon size={15} />
                    <strong>{card.title}</strong>
                  </span>
                  <span className="row" style={{ gap: 4 }}>
                    {card.ruo && <em className="ruo-pill">RUO</em>}
                    {card.badge && !card.ruo && (
                      <span className="tag green" style={{ fontSize: 10 }}>
                        {card.badge}
                      </span>
                    )}
                  </span>
                </div>
                <small className="mono" style={{ color: 'var(--sub)' }}>
                  {card.subtitle}
                </small>
                <small style={{ color: 'var(--muted)', lineHeight: 1.4 }}>{card.description}</small>
              </div>

              <div className="row" style={{ flexWrap: 'wrap', gap: 4, justifyContent: 'space-between' }}>
                <div className="row" style={{ flexWrap: 'wrap', gap: 4 }}>
                  {card.highlights.map((chip) => (
                    <span
                      key={chip}
                      className="mono"
                      style={{
                        fontSize: 10,
                        padding: '1px 5px',
                        borderRadius: 3,
                        background: 'var(--lift)',
                        border: '1px solid var(--line)',
                        color: 'var(--sub)',
                      }}
                    >
                      {chip}
                    </span>
                  ))}
                </div>
                <ArrowRight size={13} style={{ color: 'var(--muted)' }} />
              </div>
            </button>
          )
        })}
      </div>

      {/* Expert Studio Progressive Disclosure Drawer */}
      {expertMode && (
        <div
          className="card stack"
          data-testid="expert-studio-drawer"
          style={{ gap: 8, background: 'var(--well)', borderStyle: 'dashed' }}
        >
          <div className="row">
            <strong>
              <Boxes size={13} style={{ display: 'inline', verticalAlign: '-2px', marginRight: 5 }} />
              Expert Studio Modes &amp; Direct Engine Access
            </strong>
            <span className="tag">8 Modes · QuantDag · CLI/MCP</span>
          </div>
          <div className="row" style={{ flexWrap: 'wrap', gap: 5, justifyContent: 'flex-start' }}>
            {allStudioModes.map((mode) => (
              <button
                key={mode}
                type="button"
                className="secondary"
                style={{ fontSize: 11, padding: '4px 8px' }}
                onClick={() => onSelectStudioMode?.(mode)}
              >
                {mode}
              </button>
            ))}
          </div>
          <small className="mono" style={{ color: 'var(--muted)' }}>
            Expert flags unlocked: QuantDag Firewall Inspector · Headless Slurm/Nextflow Export · 58 MCP Tools · Raw Float32 Buffers
          </small>
        </div>
      )}

      {/* Recent .pixelogy-study Quick-Open */}
      <div className="stack" style={{ gap: 6 }}>
        <div className="row">
          <strong style={{ fontSize: 12 }}>
            <Clock size={12} style={{ display: 'inline', verticalAlign: '-2px', marginRight: 5 }} />
            Recent <code>.pixelogy-study</code> Bundles
          </strong>
          <small className="mono">{validRecentStudies.length} available</small>
        </div>

        {validRecentStudies.length === 0 ? (
          <small style={{ color: 'var(--muted)' }}>
            No recent `.pixelogy-study` bundles found. Open a study file or pick a workflow card above.
          </small>
        ) : (
          <div className="stack" style={{ gap: 5 }} role="list" aria-label="Recent pixelogy study files">
            {validRecentStudies.map((study) => (
              <button
                key={study.studyId}
                type="button"
                role="listitem"
                data-testid={`recent-study-${study.studyId}`}
                className="option"
                onClick={() => onOpenStudy?.(study)}
                style={{ width: '100%', padding: '8px 10px' }}
              >
                <div className="stack" style={{ gap: 2 }}>
                  <div className="row" style={{ justifyContent: 'flex-start', gap: 6 }}>
                    <strong style={{ fontSize: 12 }}>{study.title}</strong>
                    {study.firewallVerified && (
                      <span className="tag green" style={{ fontSize: 10 }}>
                        Firewall OK
                      </span>
                    )}
                  </div>
                  <small className="mono" style={{ color: 'var(--muted)' }}>
                    {study.fileName} · {study.sourceCount} source{study.sourceCount === 1 ? '' : 's'} ·{' '}
                    {study.updatedUtc.slice(0, 10)}
                  </small>
                </div>
                <ArrowRight size={13} />
              </button>
            ))}
          </div>
        )}
      </div>
    </section>
  )
}
