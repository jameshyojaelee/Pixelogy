import { useEffect, useRef, useState, type ReactNode } from 'react'
import { motion } from 'framer-motion'
import {
  Activity,
  ArrowRight,
  ArrowUpCircle,
  Atom,
  BookOpen,
  Boxes,
  Camera,
  ChevronDown,
  ChevronRight,
  CircleHelp,
  Clock3,
  Command,
  Cpu,
  Download,
  ExternalLink,
  FileImage,
  FolderOpen,
  FolderSync,
  Grid3X3,
  House,
  Layers3,
  LockKeyhole,
  Menu,
  Moon,
  Network,
  PanelLeft,
  ScanLine,
  ScanSearch,
  Search,
  Settings2,
  ShieldCheck,
  ShieldHalf,
  Plug,
  Sparkles,
  Sun,
  Terminal,
  TrendingUp,
  Waypoints,
  Workflow,
  X,
  type LucideIcon,
} from 'lucide-react'
import { extraModes, fixtures, modes, privacyOptions, realSamples } from '../lib/model'
import { openRealSample } from '../lib/data'
import { isOsiMobileHost } from '../lib/desktop-bridge'
import {
  PIXELOGY_DOWNLOAD_PAGE_URL,
  PIXELOGY_RELEASES_PAGE_URL,
  installSignedDesktopUpdate,
  isPixelogyTauriDesktop,
  isUpdateDismissed,
  sanitizeReleaseUrl,
} from '../lib/updateChecker'
import type { Studio } from '../studio'
import { Optics } from './Optics'
import {
  TaskLauncher,
  type GrandPlanTaskCard,
  type RecentPixelogyStudy,
} from './grandplan/TaskLauncher'
import lightLogo from '../../../../assets/logo-wordmark-light.svg'
import darkLogo from '../../../../assets/logo-wordmark-dark.svg'

export function Wordmark({ light }: { light: boolean }) {
  return <img className="wordmark-badge" src={light ? lightLogo : darkLogo} alt="Pixelogy" />
}

export const spring = { type: 'spring' as const, stiffness: 540, damping: 46 }
export const icons = [ScanLine, Atom, Waypoints, Layers3, Boxes]
export const extraIcons = [TrendingUp, Grid3X3, ScanSearch]
export const guides = [
  ['Blot densitometry', 'Detect lanes and measure bands', 'Blot densitometry'],
  ['Hidden saturation', 'Find clipped 12-bit signal', 'Catching 12-bit Hidden Saturation'],
  ['Uncropped blots', 'Review Nature and PLOS checks', 'Nature/PLOS Uncropped Blot Checklist'],
  ['Colocalization', 'Check signal overlap', 'Costes Colocalization Best Practices'],
]
export const guideIcons = [ScanLine, Activity, ShieldCheck, Atom]

export function IconButton({
  icon: I,
  label,
  click,
  active = false,
  disabled = false,
}: {
  icon: LucideIcon
  label: string
  click: () => void
  active?: boolean
  disabled?: boolean
}) {
  return (
    <button
      className={'icon ' + (active ? 'active' : '')}
      title={label}
      aria-label={label}
      onClick={click}
      disabled={disabled}
    >
      <I />
    </button>
  )
}

export function Toggle({
  on,
  change,
  children,
  disabled = false,
}: {
  on: boolean
  change: (v: boolean) => void
  children: ReactNode
  disabled?: boolean
}) {
  return (
    <button
      role="switch"
      aria-checked={on}
      disabled={disabled}
      className="toggle"
      onClick={() => change(!on)}
    >
      {children}
      <span>
        <motion.i animate={{ x: on ? 13 : 0 }} transition={spring} />
      </span>
    </button>
  )
}

export function Header({
  u,
  initialTaskLauncherOpen = false,
}: {
  u: Studio
  initialTaskLauncherOpen?: boolean
}) {
  const Shield = [ShieldCheck, ShieldHalf, LockKeyhole][privacyOptions.indexOf(u.privacy)]
  const [updateMenuOpen, setUpdateMenuOpen] = useState(false)
  const [taskLauncherOpen, setTaskLauncherOpen] = useState(initialTaskLauncherOpen)
  const updateWrapRef = useRef<HTMLDivElement>(null)
  const showUpdatePill = Boolean(
    u.privacy !== 'Air-gapped' &&
      u.updateStatus === 'update-available' &&
      u.updateRelease &&
      !isUpdateDismissed(u.updateRelease.version, u.dismissedUpdateVersion),
  )

  useEffect(() => {
    if (!taskLauncherOpen) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setTaskLauncherOpen(false)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [taskLauncherOpen])

  function handleLauncherSelectTask(task: GrandPlanTaskCard) {
    setTaskLauncherOpen(false)
    if (u.data) {
      u.mode(task.studioMode)
    } else {
      const sampleIdx = realSamples.findIndex((s) => s.mode === task.studioMode)
      if (sampleIdx >= 0) {
        u.loadSample(sampleIdx)
      } else {
        u.mode(task.studioMode)
      }
    }
    u.notify(`Workflow: ${task.title} (${task.studioMode})`)
  }

  function handleLauncherOpenStudy(study: RecentPixelogyStudy) {
    setTaskLauncherOpen(false)
    u.notify(`Selected study ${study.fileName} — drop or browse file to load locally`)
  }

  useEffect(() => {
    if (!updateMenuOpen) return
    const onDown = (e: MouseEvent) => {
      if (updateWrapRef.current && !updateWrapRef.current.contains(e.target as Node)) {
        setUpdateMenuOpen(false)
      }
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setUpdateMenuOpen(false)
    }
    window.addEventListener('mousedown', onDown)
    window.addEventListener('keydown', onKey)
    return () => {
      window.removeEventListener('mousedown', onDown)
      window.removeEventListener('keydown', onKey)
    }
  }, [updateMenuOpen])

  const release = showUpdatePill ? u.updateRelease : null
  const downloadHref = release
    ? sanitizeReleaseUrl(release.downloadUrl, PIXELOGY_DOWNLOAD_PAGE_URL)
    : PIXELOGY_DOWNLOAD_PAGE_URL
  const notesHref = release
    ? sanitizeReleaseUrl(release.htmlUrl, PIXELOGY_RELEASES_PAGE_URL)
    : PIXELOGY_RELEASES_PAGE_URL

  return (
    <header data-tauri-drag-region="">
      <div className="header-left" data-tauri-drag-region="">
        <div className="brand" data-tauri-drag-region="">
          <Wordmark light={u.light} />
          <IconButton
            icon={u.compact ? Menu : PanelLeft}
            label="Toggle project rail"
            click={() => u.setCompact(!u.compact)}
          />
        </div>
        {u.data && (
          <>
            <IconButton icon={FolderOpen} label="Open image" click={u.open} />
            <div data-tauri-drag-region="" className="filename truncate" title={u.data.name}>
              {u.data.name}
            </div>
          </>
        )}
      </div>
      <button className="search" onClick={() => u.setPanel('Commands')}>
        <Search />
        Search commands<kbd>{u.fiji ? '⌘ ⇧ P' : '⌘ K'}</kbd>
      </button>
      <div className="header-right flex items-center gap-1" data-tauri-drag-region="">
        {release && (
          <div className="update-pill-wrap" ref={updateWrapRef}>
            <button
              type="button"
              className="update-pill"
              data-testid="update-available-pill"
              aria-expanded={updateMenuOpen}
              onClick={() => setUpdateMenuOpen((v) => !v)}
            >
              <ArrowUpCircle size={13} />
              <span>v{release.version} available</span>
            </button>
            <button
              type="button"
              className="update-pill-dismiss"
              aria-label={`Dismiss v${release.version} update notice`}
              title="Dismiss update notice"
              onClick={() => {
                setUpdateMenuOpen(false)
                u.dismissUpdate(release.version)
              }}
            >
              <X size={12} />
            </button>
            {updateMenuOpen && (
              <div className="update-popover" role="dialog" aria-label="Update available">
                <strong>Pixelogy v{release.version} available</strong>
                {release.notes && <small>{release.notes.slice(0, 180)}</small>}
                <div className="update-popover-actions">
                  {isPixelogyTauriDesktop() ? (
                    <button
                      type="button"
                      className="update-action-primary"
                      onClick={() => {
                        void installSignedDesktopUpdate()
                          .then((outcome) => {
                            if (outcome === 'fallback') {
                              window.open(downloadHref, '_blank', 'noopener,noreferrer')
                            }
                            setUpdateMenuOpen(false)
                          })
                          .catch(() => {
                            window.open(downloadHref, '_blank', 'noopener,noreferrer')
                            setUpdateMenuOpen(false)
                          })
                      }}
                    >
                      <Download size={12} /> Install &amp; Restart (Signed)
                    </button>
                  ) : (
                    <a
                      className="update-action-primary"
                      href={downloadHref}
                      target="_blank"
                      rel="noopener noreferrer"
                      onClick={() => setUpdateMenuOpen(false)}
                    >
                      <Download size={12} /> Download update
                    </a>
                  )}
                  <a
                    className="update-action-secondary"
                    href={notesHref}
                    target="_blank"
                    rel="noopener noreferrer"
                    onClick={() => setUpdateMenuOpen(false)}
                  >
                    <ExternalLink size={12} /> Release notes
                  </a>
                  <button
                    type="button"
                    className="secondary"
                    onClick={() => {
                      setUpdateMenuOpen(false)
                      u.dismissUpdate(release.version)
                    }}
                  >
                    Dismiss
                  </button>
                </div>
              </div>
            )}
          </div>
        )}
        <button className="shield" onClick={() => u.setPanel('Privacy')}>
          <Shield />
          <span>{u.privacy}</span>
          <ChevronDown size={12} />
        </button>
        <i className="divider" data-tauri-drag-region="" />
        <button
          type="button"
          className={'secondary ' + (taskLauncherOpen ? 'active' : '')}
          data-testid="header-task-launcher-btn"
          aria-expanded={taskLauncherOpen}
          title="Open progressive-disclosure Workflow Task Launcher"
          onClick={() => setTaskLauncherOpen((open) => !open)}
          style={{ gap: 5, fontSize: 12, paddingInline: 8 }}
        >
          <Sparkles size={13} />
          <span>Workflows</span>
        </button>
        <IconButton
          label="Batch folder runner"
          icon={FolderSync}
          active={u.panel === 'Batch'}
          click={() => u.setPanel('Batch')}
        />
        <IconButton
          label={u.light ? 'Dark Studio' : 'Light Print'}
          icon={u.light ? Moon : Sun}
          click={u.theme}
        />
        <IconButton
          label="Workflow guides (?)"
          icon={CircleHelp}
          click={() => u.setPanel('Workflow guides')}
        />
        <button className="ai" onClick={() => u.setPanel('Copilot')}>
          <Terminal />
          Copilot<kbd>⌘ J</kbd>
        </button>
      </div>
      {taskLauncherOpen && (
        <div
          className="curtain"
          data-testid="shell-task-launcher-dialog"
          role="dialog"
          aria-modal="true"
          aria-label="Workflow Task Launcher"
          onMouseDown={(e) => {
            if (e.target === e.currentTarget) setTaskLauncherOpen(false)
          }}
        >
          <div className="sheet wide" style={{ maxWidth: 860 }}>
            <div className="sheet-title">
              <Sparkles size={15} />
              <h2>Workflow Task Launcher</h2>
              <IconButton
                label="Close task launcher"
                icon={X}
                click={() => setTaskLauncherOpen(false)}
              />
            </div>
            <div className="sheet-body scroll">
              <TaskLauncher
                onSelectTask={handleLauncherSelectTask}
                onOpenStudy={handleLauncherOpenStudy}
                onBrowseStudyFile={() => {
                  setTaskLauncherOpen(false)
                  u.open()
                }}
                onSelectStudioMode={(mode) => {
                  setTaskLauncherOpen(false)
                  u.mode(mode)
                }}
              />
            </div>
          </div>
        </div>
      )}
    </header>
  )
}

export function Navigation({ u }: { u: Studio }) {
  function link(I: LucideIcon, name: string, click: () => void, active = false, after?: ReactNode) {
    return (
      <button key={name} title={name} aria-label={name} onClick={click} className={active ? 'current' : ''}>
        {active && <motion.i className="highlight" layoutId="rail" transition={spring} />}
        <I />
        <span className="truncate">{name}</span>
        {after}
      </button>
    )
  }
  return (
    <nav>
      {link(House, 'Home', () => u.show(), !u.data)}
      {link(Clock3, 'Recent files', () => u.setPanel('Recent files'))}
      {link(Plug, 'AI Studio', () => u.setPanel('AI Studio'))}
      <h4>Analysis modes</h4>
      {modes.map((m, i) => link(icons[i], m, () => u.mode(m), m === u.data?.mode))}
      {extraModes.map((m, i) => link(extraIcons[i], m, () => u.mode(m), m === u.data?.mode))}
      {!!u.recent.length && (
        <>
          <h4>Session</h4>
          {u.recent.slice(0, 3).map((d) => link(FileImage, d.name, () => u.show(d)))}
        </>
      )}
      <div className="grow" />
      {link(BookOpen, 'Workflow guides', () => u.setPanel('Workflow guides'), false, <kbd>?</kbd>)}
      {link(Settings2, 'Preferences', () => u.setPanel('Preferences'))}
    </nav>
  )
}

const covers = new Map<number, { image: ImageData; detail: string }>()
function Cover({ id }: { id: number }) {
  const ref = useRef<HTMLCanvasElement>(null)
  const spec = realSamples[id]
  const [detail, setDetail] = useState(covers.get(id)?.detail)
  useEffect(() => {
    let active = true
    const paint = () => {
      if (!active || !ref.current) return
      const cover = covers.get(id)!
      ref.current.getContext('2d')?.putImageData(cover.image, 0, 0)
      setDetail(cover.detail)
    }
    if (covers.has(id)) {
      paint()
      return
    }
    void openRealSample(id)
      .then((d) => {
        if (!active) return
        const w = 480,
          h = 300
        const img = new ImageData(w, h)
        const slice = d.planes[Math.floor(d.planes.length / 2)]
        const scale = Math.min(d.width / w, d.height / h)
        const isRgb = d.rgb || slice.length >= 3
        const normChan = (ch: number, offset: number) => {
          const min = d.displayMins?.[ch] ?? 0
          const max = Math.max(d.windows?.[ch] ?? d.ceiling, min + 1)
          return Math.max(0, Math.min(1, (slice[ch][offset] - min) / (max - min)))
        }
        for (let i = 0; i < w * h; i++) {
          const x = Math.max(0, Math.min(d.width - 1, Math.floor(d.width / 2 + ((i % w) - w / 2) * scale)))
          const y = Math.max(
            0,
            Math.min(d.height - 1, Math.floor(d.height / 2 + (Math.floor(i / w) - h / 2) * scale)),
          )
          const offset = y * d.width + x
          let r = 0,
            g = 0,
            b = 0
          if (isRgb) {
            r = normChan(0, offset)
            g = normChan(1, offset)
            b = normChan(2, offset)
          } else if (spec.id === 'bbbc039_u2os_nuclei') {
            const v = normChan(0, offset)
            r = v * 0.1
            g = v * 0.85
            b = v
          } else {
            const v = normChan(0, offset)
            r = g = b = v
          }
          img.data.set([Math.round(r * 255), Math.round(g * 255), Math.round(b * 255), 255], 4 * i)
        }
        covers.set(id, { image: img, detail: spec.detail })
        paint()
      })
      .catch(() => {})
    return () => {
      active = false
    }
  }, [id, spec])
  return (
    <>
      <div className="cover">
        <canvas width={480} height={300} ref={ref} />
      </div>
      <strong>{spec.short}</strong>
      <small className="mono truncate" title={spec.citation}>
        {detail ?? spec.detail}
      </small>
    </>
  )
}

export function Samples({ u }: { u: Studio }) {
  return (
    <>
      <div className="samples">
        {realSamples.map((s, i) => (
          <button
            key={s.id}
            title={`${s.name}: ${s.citation}`}
            aria-label={s.name}
            onClick={() => u.loadSample(i)}
          >
            <Cover id={i} />
          </button>
        ))}
      </div>
      <div className="phantoms" aria-label="Synthetic calibration phantoms">
        <span className="mono">Calibration phantoms (synthetic):</span>
        {fixtures.slice(0, 5).map((f, i) => (
          <button key={f.name} title={`${f.name} · ${f.detail}`} aria-label={f.name} onClick={() => u.load(i)}>
            {f.short}
          </button>
        ))}
      </div>
    </>
  )
}

export function Home({
  u,
  initialLauncherExpanded = false,
}: {
  u: Studio
  initialLauncherExpanded?: boolean
}) {
  const mobileHost = isOsiMobileHost()
  const [launcherExpanded, setLauncherExpanded] = useState(initialLauncherExpanded)
  return (
    <main className="welcome">
      <div className="start">
        <div className="heading workspace-title">
          <h1>Workspace</h1>
          <span className="mono">
            {mobileHost
              ? '16-bit · Float32 · Pure Rust · RUO (Research Use Only)'
              : '16-bit · Float32 · WebGPU · Zero-GPL'}
          </span>
        </div>
        <section className="plate">
          <span className="ruler" aria-hidden="true" />
          <div>
            <h2>{mobileHost ? 'Open or capture a raw specimen' : 'Drop an image here'}</h2>
            <p>
              {mobileHost
                ? 'TIFF · OME-TIFF · OME-Zarr · CZI · ND2 · LIF · SVS · DICOM · NIfTI · 16-bit Camera'
                : 'TIFF · OME-TIFF · ND2 · LIF · CZI · DICOM · NIfTI · MP4/WebM'}
            </p>
            <div className="launch">
              <button className="primary" onClick={u.open}>
                <FolderOpen />
                Open file {!mobileHost && <kbd>⌘ O</kbd>}
              </button>
              {mobileHost ? (
                <>
                  <button
                    className="secondary osi-camera-cta"
                    data-testid="capture-gel-blot-btn"
                    onClick={() => void u.captureGelBlotCamera()}
                  >
                    <Camera />
                    Capture Gel / Blot (Camera)
                  </button>
                  <button
                    className="secondary"
                    data-testid="open-zarr-folder-btn"
                    onClick={() => void u.openZarrFolder()}
                  >
                    <FolderSync />
                    Open OME-Zarr
                  </button>
                </>
              ) : (
                <>
                  <button className="secondary" onClick={() => u.setPanel('AI Studio')}>
                    <Plug />
                    Connect AI
                  </button>
                  <button
                    type="button"
                    className={'secondary ' + (launcherExpanded ? 'active' : '')}
                    data-testid="home-task-launcher-toggle"
                    aria-expanded={launcherExpanded}
                    onClick={() => setLauncherExpanded((prev) => !prev)}
                  >
                    <Sparkles />
                    {launcherExpanded ? 'Hide Workflows' : 'Workflow Launcher'}
                  </button>
                </>
              )}
            </div>
          </div>
          <Optics />
        </section>
        {launcherExpanded && (
          <div data-testid="home-task-launcher-panel" style={{ marginTop: 12 }}>
            <TaskLauncher
              onSelectTask={(task) => {
                const sampleIdx = realSamples.findIndex((s) => s.mode === task.studioMode)
                if (sampleIdx >= 0) u.loadSample(sampleIdx)
                else u.mode(task.studioMode)
                u.notify(`Launched ${task.title} (${task.studioMode})`)
              }}
              onOpenStudy={(study) => {
                u.notify(`Select ${study.fileName} to open study locally`)
                u.open()
              }}
              onBrowseStudyFile={u.open}
              onSelectStudioMode={(mode) => u.mode(mode)}
            />
          </div>
        )}
        <div className="heading">
          <h2>Explore sample data</h2>
          <small className="engine-status">
            <Cpu />
            {u.wasmReady === undefined ? 'Loading engine…' : u.wasmReady ? 'Rust WASM' : 'Local JS fallback'}
          </small>
        </div>
        <Samples u={u} />
        <div className="heading guides-title">
          <h2>Workflow guides</h2>
          <button onClick={() => u.guides(0)}>
            View all <ArrowRight />
          </button>
        </div>
        <div className="guide-cards">
          {guides.slice(0, 3).map(([title, desc], i) => {
            const I = guideIcons[i]
            return (
              <button key={title} onClick={() => u.guides(i)}>
                <I />
                <div>
                  <strong>{title}</strong>
                  <small>{desc}</small>
                </div>
                <ChevronRight />
              </button>
            )
          })}
        </div>
      </div>
    </main>
  )
}

export const bridges = ['SigCurve', 'FlowCyto', 'pStash']
export const ports: readonly (number | null)[] = [47841, 47831, null]

export function Footer({ u, hud, status }: { u: Studio; hud?: string; status: string[] }) {
  const mobileHost = isOsiMobileHost()
  return (
    <footer>
      <div className="flex gap-2 items-center truncate" title={hud}>
        <i className="led on" />
        <span className="truncate">
          {hud || (mobileHost ? 'Local iOS workspace · RUO' : 'Local workspace')}
        </span>
      </div>
      {!hud && !mobileHost && (
        <div className="flex gap-1 items-center opacity-80">
          <i className="divider" />
          <Command size={12} /> {u.fiji ? '⇧ P' : 'K'} &nbsp; Commands
        </div>
      )}
      <button className="ml-auto" onClick={() => u.handoff(0)}>
        <Network />
        {mobileHost ? 'Handoff' : 'Open BioSuite'}
      </button>
      {!mobileHost &&
        bridges.map((b, i) => {
          const port = ports[i]
          return (
            <button
              key={b}
              title={port != null ? `${b} · ${status[i]}` : `${b} · JSON import`}
              onClick={() => u.handoff(i)}
            >
              {port != null && <i className={'led ' + status[i]} />}
              {b} <span>{port != null ? ':' + port : 'JSON'}</span>
            </button>
          )
        })}
      {!mobileHost && (
        <IconButton icon={Workflow} label="Open BioSuite bridges" click={() => u.handoff(0)} />
      )}
    </footer>
  )
}
