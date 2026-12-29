import { useEffect, useRef, useState } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import {
  ArrowRight,
  BookOpen,
  ChevronRight,
  Command,
  Download,
  ExternalLink,
  FileImage,
  RefreshCw,
  Search,
  Terminal,
  X,
} from 'lucide-react'
import type { Session, Studio } from '../studio'
import { allStudioModes, extraModes, fixtures, modes, realSamples } from '../lib/model'
import { invokeOpenGuideWindow, isOsiMobileHost, isTauriDesktop } from '../lib/desktop-bridge'
import { toPrivacyTier } from '../lib/ai'
import {
  PIXELOGY_APP_VERSION,
  PIXELOGY_DOWNLOAD_PAGE_URL,
  PIXELOGY_RELEASES_PAGE_URL,
  sanitizeReleaseUrl,
} from '../lib/updateChecker'
import { STUDIO_ASSAYS } from '../lib/v2-assays'
import { guideIcons, guides, IconButton, Samples, spring, Toggle, Wordmark } from './Shell'
import { Copilot, Hub, Privacy } from './AI'
import { Audit, Composer, Recipe } from './Reports'
import { Bridges } from './Bridges'
import { BatchPanel } from './BatchPanel'

type Props = { u: Studio; v?: Session; status: string[] }
function keymap({ u, v }: Props): [string, string, () => void][] {
  const actions: [string, string, () => void][] = [
    ['Search commands', u.fiji ? '⌘ ⇧ P' : '⌘ K', () => u.setPanel('Commands')],
    ['Open image', '⌘ O', u.open],
    ['Batch folder runner', '', () => u.setPanel('Batch')],
    ['Copilot', '⌘ J', () => u.setPanel('Copilot')],
    ['Workflow guides', '⌘ /', () => u.setPanel('Workflow guides')],
    ['AI Studio · Connect your AI', '', () => u.setPanel('AI Studio')],
    ['Privacy shield', '', () => u.setPanel('Privacy')],
    ['Open BioSuite', '', () => u.handoff(0)],
    [u.light ? 'Dark Studio' : 'Light Print', '', u.theme],
  ]
  if (v)
    actions.push(
      ['Plot profile', u.fiji ? '⌘ K' : '⇧ K', () => u.setQuant(true)],
      ['Rectangle', 'R', () => v.setTool('Rectangle')],
      ['Line', 'L', () => v.setTool('Line')],
      ['Oval', 'O', () => v.setTool('Oval')],
      ['Pan', 'H', () => v.setTool('Pan')],
      ['Select', 'V', () => v.setTool('Select')],
      ['Fit image', '⌘ 0', () => v.camera.current('fit')],
      ['Display channels', '⇧ Z', () => v.setTab('Display')],
      ['Previous slice', ',', () => v.slice(-1)],
      ['Next slice', '.', () => v.slice(1)],
      ['Undo', '⌘ Z', () => v.restore(v.index - 1)],
      ['Redo', '⌘ ⇧ Z', () => v.restore(v.index + 1)],
      ['Reviewer #2', '', () => u.setPanel('Reviewer #2')],
      ['Figure composer', '', () => u.setPanel('Figure composer')],
      ['RecipeV1 · Python / IJM', '', () => u.setPanel('Recipe inspector')],
      ['Import .roi/.zip/.geojson', '', u.open],
      ['Export Fiji (.roi/.zip)', '', () => void v.exportFijiRois()],
      ['Export QuPath (.geojson)', '', v.exportQuPathGeoJson],
    )
  return actions
}
function guideChapterForContext(mode?: string, guideIndex = 0): string {
  if (mode === modes[0]) return 'blot-gel'
  if (mode === modes[1]) return 'fluorescence-3d'
  if (mode === modes[2]) return 'spatial-ai'
  if (mode === modes[3] || mode === modes[4] || mode === extraModes[0] || mode === extraModes[1]) {
    return 'pathology-micro-live'
  }
  if (mode === extraModes[2]) return 'integrity-preclinical'
  const byGuide = ['blot-gel', 'display-firewall', 'western-blot-playbook', 'fluorescence-3d']
  return byGuide[guideIndex] ?? 'quickstart'
}
function openGuideInDesktopIfAvailable(e: React.MouseEvent<HTMLAnchorElement>, chapter: string) {
  if (!isTauriDesktop()) return
  e.preventDefault()
  void invokeOpenGuideWindow(chapter)
}
function Shortcuts(props: Props) {
  const { u } = props
  return (
    <>
      <Toggle on={u.fiji} change={u.setFiji}>
        Fiji Classic Keymap
      </Toggle>
      <small>Use Ctrl in place of ⌘ on Windows and Linux. Select a command to run it.</small>
      {!isOsiMobileHost() && (
        <a
          className="update-action-secondary"
          href="./guide/#cheatsheet"
          target="_blank"
          rel="noopener noreferrer"
          onClick={(e) => openGuideInDesktopIfAvailable(e, 'cheatsheet')}
        >
          <BookOpen size={12} /> Printable 1-page cheat sheet (PDF) <ExternalLink size={11} />
        </a>
      )}
      {keymap(props)
        .filter(([, k]) => k)
        .map(([name, key, act]) => (
          <button
            key={name}
            className="option"
            onClick={() => {
              u.setPanel(undefined)
              act()
            }}
          >
            {name}
            <kbd>{key}</kbd>
          </button>
        ))}
    </>
  )
}
function Palette(props: Props) {
  const { u, v } = props
  const [filter, search] = useState(''),
    [index, choose] = useState(0)
  const list = useRef<HTMLDivElement>(null)
  const actions = keymap(props).slice(1)
  allStudioModes.forEach((m, idx) =>
    actions.push([`Mode ${idx + 1} · ${m}`, 'Studio Mode', () => u.mode(m)]),
  )
  STUDIO_ASSAYS.forEach((assay) =>
    actions.push([
      `${assay.label} · ${assay.mode}`,
      assay.ruo ? 'Assay · RUO' : 'Assay',
      () => u.openAssay(assay.mode, assay.id),
    ]),
  )
  realSamples.forEach((s, i) => actions.push([s.name, 'Real sample', () => u.loadSample(i)]))
  fixtures.forEach((f, i) => actions.push([f.name, 'Phantom', () => u.load(i)]))
  const q = filter.trim().toLowerCase()
  const options = actions.filter(([label, tag]) => {
    if (!q) return true
    if (label.toLowerCase().includes(q) || tag.toLowerCase().includes(q)) return true
    const matchedAssay = STUDIO_ASSAYS.find((a) => label.startsWith(a.label + ' · '))
    return Boolean(matchedAssay?.keywords?.some((kw) => kw.includes(q)))
  })
  useEffect(() => {
    list.current?.children[index]?.scrollIntoView({ block: 'nearest' })
  }, [index])
  function run(i: number) {
    if (options[i]) {
      u.setPanel(undefined)
      options[i][2]()
    }
  }
  return (
    <div className="stack">
      <label className="row">
        <Search />
        <input
          autoFocus
          className="grow"
          value={filter}
          onChange={(e) => {
            search(e.target.value)
            choose(0)
          }}
          placeholder="Search tools, samples and actions…"
          onKeyDown={(e) => {
            if (e.key === 'Enter') run(index)
            if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
              e.preventDefault()
              choose((index + (e.key === 'ArrowDown' ? 1 : -1) + options.length) % (options.length || 1))
            }
          }}
        />
      </label>
      {v && (
        <div className="row" style={{ flexWrap: 'wrap' }} aria-label="ROI import and export">
          <button
            type="button"
            className="secondary"
            onClick={() => {
              u.setPanel(undefined)
              u.open()
            }}
          >
            Import .roi/.zip/.geojson
          </button>
          <button
            type="button"
            className="secondary"
            disabled={!v.s.rois.length}
            onClick={() => {
              u.setPanel(undefined)
              void v.exportFijiRois()
            }}
          >
            Export Fiji (.roi/.zip)
          </button>
          <button
            type="button"
            className="secondary"
            disabled={!v.s.rois.length}
            onClick={() => {
              u.setPanel(undefined)
              v.exportQuPathGeoJson()
            }}
          >
            Export QuPath (.geojson)
          </button>
        </div>
      )}
      <div className="results" ref={list}>
        {options.map(([label, key], i) => (
          <button
            key={label}
            onMouseMove={() => choose(i)}
            className={'option ' + (index === i ? 'active' : '')}
            onClick={() => run(i)}
          >
            {label}
            {key ? <kbd>{key}</kbd> : <ChevronRight />}
          </button>
        ))}
        {!options.length && <p>No matching commands</p>}
      </div>
    </div>
  )
}
const instructions = [
  [
    'Open the Western blot sample or a matching raw image.',
    'Detect lanes and bands. Check the ladder and adjust boxes before measuring.',
    'Compare integrated signal in the raw slice. Verify the normalizer and inspect clipping.',
  ],
  [
    'Confirm the acquisition depth. A 12-bit detector may store 4,095 in a 16-bit image.',
    'Enable HiLo on a single raw slice. A magenta pixel marks the upper detector limit.',
    'Review the raw histogram and acquisition metadata. Display clipping alone is insufficient.',
  ],
  [
    'Keep the uncropped native file and acquisition records.',
    'Inspect the full frame for saturated signal, excessive cropping and missing lane disclosures.',
    'Select the journal preset. For PLOS, mark excluded lanes with X on the full frame.',
  ],
  [
    'Check registration, bleed-through and dynamic range on paired channels.',
    'Select the relevant compartment before interpreting overlap. Whole-field Pearson r is descriptive.',
    'For Costes, verify automatic thresholds and randomization in PSF-sized blocks separately.',
  ],
]
function Guidelines(props: Props) {
  const { u, v } = props
  const [keys, show] = useState(false)
  const i = u.guide,
    I = guideIcons[i]
  const sample = i === 3 ? 2 : 0
  const ready = v && (i === 3 ? v.d.names.length >= 2 : v.d.mode === modes[0])
  function action() {
    if (!ready) {
      void u.load(sample)
      return
    }
    u.setPanel(undefined)
    if (i === 0) v.auto()
    if (i === 1) v.change({ hilo: true, projection: 'Slice' })
    if (i === 2) u.setPanel('Figure composer')
    if (i === 3) {
      v.setTab('Analysis')
      u.setQuant(true)
    }
  }
  return (
    <div className="stack">
      <div className="segment">
        <button className={keys ? '' : 'active'} onClick={() => show(false)}>
          <BookOpen />
          Guides
        </button>
        <button className={keys ? 'active' : ''} onClick={() => show(true)}>
          <Command />
          Shortcuts
        </button>
      </div>
      {keys ? (
        <Shortcuts {...props} />
      ) : (
        <>
          <select value={i} onChange={(e) => u.guides(+e.target.value)}>
            {guides.map((g, j) => (
              <option key={j} value={j}>
                {g[2]}
              </option>
            ))}
          </select>
          <motion.div
            className="stack"
            key={i}
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            transition={spring}
          >
            <div className="guide-head">
              <I />
              <h2>{guides[i][2]}</h2>
            </div>
            {instructions[i].map((step, j) => (
              <motion.div
                key={j}
                initial={{ opacity: 0, y: 7 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ ...spring, delay: j * 0.07 }}
                className="step"
              >
                <b>{j + 1}</b>
                <p>{step}</p>
              </motion.div>
            ))}
            <button className="primary" onClick={action}>
              {ready
                ? ['Detect lanes', 'Show HiLo', 'Preview source data', 'View correlation'][i]
                : 'Load ' + fixtures[sample].short}
              <ArrowRight />
            </button>
          </motion.div>
          <Toggle on={u.fiji} change={u.setFiji}>
            Fiji Classic Keymap
          </Toggle>
          {!isOsiMobileHost() &&
            (() => {
              const chapter = guideChapterForContext(v?.d.mode, i)
              return (
                <a
                  className="update-action-secondary"
                  href={`./guide/#${chapter}`}
                  target="_blank"
                  rel="noopener noreferrer"
                  data-testid="open-full-guide-link"
                  onClick={(e) => openGuideInDesktopIfAvailable(e, chapter)}
                >
                  <BookOpen size={12} /> Open full Guide Book <ExternalLink size={11} />
                </a>
              )
            })()}
        </>
      )}
    </div>
  )
}
function UpdateCheckerCard({ u }: { u: Studio }) {
  const airgapped = u.privacy === 'Air-gapped'
  const statusBadge = airgapped
    ? { cls: '', label: 'Offline (Air-Gapped)' }
    : u.updateStatus === 'checking'
      ? { cls: '', label: 'Checking...' }
      : u.updateStatus === 'update-available' && u.updateRelease
        ? { cls: 'amber', label: `v${u.updateRelease.version} available` }
        : u.updateStatus === 'up-to-date'
          ? { cls: 'green', label: `Up to date · v${PIXELOGY_APP_VERSION}` }
          : u.updateStatus === 'error'
            ? { cls: 'danger', label: 'Check failed' }
            : { cls: '', label: `v${PIXELOGY_APP_VERSION}` }

  const release = !airgapped && u.updateStatus === 'update-available' ? u.updateRelease : null

  return (
    <div className="card stack" data-testid="update-checker-card">
      <div className="row" style={{ flexWrap: 'wrap' }}>
        <strong>Software updates</strong>
        <span className={'tag ' + statusBadge.cls} data-testid="update-status-badge">
          {statusBadge.label}
        </span>
      </div>
      <div className="row" style={{ flexWrap: 'wrap' }}>
        <button
          type="button"
          className="secondary grow"
          disabled={airgapped || u.updateStatus === 'checking'}
          title={airgapped ? 'Disabled in Air-Gapped mode' : 'Check GitHub Releases for a newer version'}
          onClick={() => void u.checkUpdatesNow()}
        >
          <RefreshCw size={12} />
          {u.updateStatus === 'checking' ? 'Checking...' : 'Check for updates'}
        </button>
      </div>
      <label className="update-check-label">
        <input
          type="checkbox"
          checked={u.checkUpdatesOnStartup}
          disabled={airgapped}
          onChange={(e) => u.setCheckUpdatesOnStartup(e.target.checked)}
        />
        <span>Check for updates on startup</span>
      </label>
      {u.updateStatus === 'error' && u.updateError && <small className="danger">{u.updateError}</small>}
      {release && (
        <div className="row" style={{ flexWrap: 'wrap' }}>
          <a
            className="update-action-primary"
            href={sanitizeReleaseUrl(release.downloadUrl, PIXELOGY_DOWNLOAD_PAGE_URL)}
            target="_blank"
            rel="noopener noreferrer"
          >
            <Download size={12} /> Download update
          </a>
          <a
            className="update-action-secondary"
            href={sanitizeReleaseUrl(release.htmlUrl, PIXELOGY_RELEASES_PAGE_URL)}
            target="_blank"
            rel="noopener noreferrer"
          >
            <ExternalLink size={12} /> Release notes
          </a>
          <button
            type="button"
            className="secondary"
            onClick={() => u.dismissUpdate(release.version)}
          >
            Dismiss
          </button>
        </div>
      )}
      <small>
        {airgapped
          ? 'Disabled in Air-Gapped mode (zero outbound network requests).'
          : 'Checks GitHub Releases only on click or when startup opt-in is enabled. Zero telemetry.'}
      </small>
    </div>
  )
}

function Content(props: Props) {
  const { u, v } = props
  switch (u.panel) {
    case 'Preferences':
      return (
        <div className="stack">
          <div className="brand-card">
            <Wordmark light={u.light} />
            <small>v{PIXELOGY_APP_VERSION} · MIT · Open BioSuite</small>
          </div>
          {!isOsiMobileHost() && <UpdateCheckerCard u={u} />}
          <Toggle on={u.light} change={u.theme}>
            Light Print
          </Toggle>
          <Toggle on={u.autoTheme} change={u.toggleAutoTheme}>
            Choose theme by analysis mode
          </Toggle>
          <Shortcuts {...props} />
        </div>
      )
    case 'Commands':
      return <Palette {...props} />
    case 'Workflow guides':
      return <Guidelines {...props} />
    case 'Privacy':
      return <Privacy u={u} />
    case 'AI Studio':
      return <Hub u={u} />
    case 'Copilot':
      return <Copilot u={u} v={v} />
    case 'Reviewer #2':
      return v && <Audit v={v} />
    case 'Figure composer':
      return v && <Composer v={v} />
    case 'Recipe inspector':
      return v && <Recipe v={v} />
    case 'Open BioSuite':
      return <Bridges {...props} />
    case 'Recent files':
      return (
        <div className="stack">
          {u.recent.length ? (
            u.recent.map((d) => (
              <button className="option" key={d.name} onClick={() => u.show(d)}>
                <FileImage />
                {d.name}
                <ChevronRight />
              </button>
            ))
          ) : (
            <p>Images opened in this session will appear here.</p>
          )}
          <button className="primary" onClick={u.open}>
            Open image
          </button>
        </div>
      )
    case 'Samples':
      return <Samples u={u} />
    case 'Batch':
      return (
        <BatchPanel
          onClose={() => u.setPanel(undefined)}
          onNotify={u.notify}
          privacyTier={toPrivacyTier(u.privacy)}
        />
      )
  }
}
export function Panels(props: Props) {
  const { u } = props
  const drawer = [
    'Copilot',
    'Workflow guides',
    'Reviewer #2',
    'Recipe inspector',
    'Preferences',
    'Privacy',
    'Recent files',
    'Open BioSuite',
  ].includes(u.panel ?? '')
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!u.panel) return
    const prior = document.activeElement as HTMLElement
    const dialog = ref.current
    const focus = setTimeout(() => {
      if (dialog && !dialog.contains(document.activeElement)) dialog.focus()
    }, 0)
    function trap(e: KeyboardEvent) {
      if (e.key !== 'Tab' || !dialog) return
      const items = dialog.querySelectorAll<HTMLElement>(
        'a[href], button:enabled, input:enabled, select:enabled, summary',
      )
      const first = items[0],
        last = items[items.length - 1]
      if (e.shiftKey && [first, dialog].includes(document.activeElement as HTMLElement)) {
        e.preventDefault()
        last?.focus()
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault()
        first?.focus()
      }
    }
    document.addEventListener('keydown', trap)
    return () => {
      clearTimeout(focus)
      document.removeEventListener('keydown', trap)
      prior?.focus()
    }
  }, [u.panel])
  return (
    <AnimatePresence>
      {u.panel && (
        <motion.div
          className={'curtain ' + (drawer ? 'drawer ' : '') + (u.panel === 'Copilot' ? 'copilot' : '')}
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.15 }}
          onMouseDown={(e) => {
            if (e.target === e.currentTarget) u.setPanel(undefined)
          }}
        >
          <motion.div
            ref={ref}
            tabIndex={-1}
            role="dialog"
            aria-modal="true"
            aria-label={u.panel}
            key={u.panel}
            className={
              'sheet ' +
              (u.panel === 'Figure composer' || u.panel === 'Batch'
                ? 'wide'
                : u.panel === 'AI Studio'
                  ? 'hub'
                  : '')
            }
            initial={drawer ? { x: 18, opacity: 0 } : { scale: 0.99, y: 5, opacity: 0 }}
            animate={{ scale: 1, x: 0, y: 0, opacity: 1 }}
            exit={drawer ? { x: 12 } : { scale: 0.99 }}
            transition={spring}
          >
            <div className="sheet-title">
              {['AI Studio', 'Copilot'].includes(u.panel) && <Terminal />}
              <h2>{u.panel}</h2>
              <IconButton label="Close" icon={X} click={() => u.setPanel(undefined)} />
            </div>
            <div className="sheet-body scroll">
              <Content {...props} />
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  )
}
