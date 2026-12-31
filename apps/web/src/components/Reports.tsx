import { useEffect, useMemo, useState } from 'react'
import { BookOpen, CheckCircle2, Copy, Download, ExternalLink, FileJson, ShieldAlert, ShieldCheck, MessageSquare } from 'lucide-react'
import { JOURNAL_PRESETS, type JournalPresetId, type Reviewer2AuditReport } from '@pixelogy/data'
import {
  FigureComposer,
  PIXELOGY_VERSION,
  buildUncroppedSourceDataPackage,
  computeOptimalScaleBar,
  computeStructuralSpliceMarkers,
  transpileRecipeToIjm,
  transpileRecipeToPython,
} from '@pixelogy/core'
import type { Session } from '../studio'
import { copy, download, effectivePixelSize, modes, stats } from '../lib/model'
import { audit, detect } from '../lib/measure'
import { runAuditWithWasm } from '../lib/data'
import { invokeOpenGuideWindow, isOsiMobileHost, isTauriDesktop } from '../lib/desktop-bridge'
import { preview, stainPlane } from './Viewport'
import { FigureStripComposer } from './FigureStripComposer'

function viewerMethods({ d, ch, s }: Session) {
  const c = s.channels[ch]
  const effPx = effectivePixelSize(d, s)
  return (
    'This image was viewed in Pixelogy ' +
    PIXELOGY_VERSION +
    ' (' +
    (d.fixture != null ? 'synthetic fixture, ' : '') +
    d.engine +
    '). The selected raw plane was ' +
    d.names[ch] +
    ', T ' +
    (s.t + 1) +
    ', Z ' +
    (s.z + 1) +
    ' (' +
    d.width +
    ' × ' +
    d.height +
    ' pixels). ' +
    (effPx ? 'Pixel size was ' + effPx + ' µm. ' : 'No physical calibration was available. ') +
    'The source values were kept separate from the display settings. The display used ' +
    s.projection +
    ', ' +
    c.lut +
    ', window ' +
    c.min +
    ' to ' +
    c.max +
    ', gamma ' +
    c.gamma +
    '. ' +
    s.rois.length +
    ' regions were recorded. ' +
    (Number.isFinite(d.ceiling)
      ? 'The selected detector limit was ' + d.ceiling + '.'
      : 'Detector saturation requires calibration.')
  )
}

const RULE_TITLES = [
  'Detector saturation',
  'Linear display gamma',
  'Matched display windows',
  'Lane continuity & splicing',
  'Blot crop margins',
  'Calibrated scale bar',
  'CVD palette safety',
  'Background & clipping bias',
  'Pre-Proofig duplication scan',
  'Normalization & raw digest',
  'Journal technical preflight',
]

export function Audit({ v }: { v: Session }) {
  const [journal, setJournal] = useState<JournalPresetId>('nature')
  const [wasmAudit, setWasmAudit] = useState<Reviewer2AuditReport | null>(null)

  useEffect(() => {
    let active = true
    setWasmAudit(null)
    void runAuditWithWasm(v.d, v.s, journal, v.ch)
      .then((res) => {
        if (active) setWasmAudit(res)
      })
      .catch(() => {
        if (active) setWasmAudit(null)
      })
    return () => {
      active = false
    }
  }, [v.d, v.s, journal, v.ch])

  const fallbackRules = useMemo(() => audit(v.d, v.s), [v.d, v.s])

  // Merge exact Rust WASM 11-rule findings onto the 11 canonical slots INT-001..INT-011
  const rules: [string, string, string][] = useMemo(() => {
    if (!wasmAudit) return fallbackRules
    const byCode = new Map<string, { severity: string; message: string }>()
    for (const f of wasmAudit.findings) {
      const prev = byCode.get(f.code)
      if (!prev || f.severity === 'error' || (prev.severity === 'info' && f.severity === 'warning')) {
        byCode.set(f.code, { severity: f.severity, message: f.message })
      }
    }
    return RULE_TITLES.map((title, idx) => {
      const code = `INT-${String(idx + 1).padStart(3, '0')}`
      const hit = byCode.get(code)
      if (!hit) {
        // No finding is not evidence that an inapplicable check was performed.
        const untested: Record<number, string> = {
          2: 'Requires a linked comparison group.',
          4: 'No crop margins were measured.',
          7: 'Background statistics were not supplied.',
          8: 'No multi-panel image patches were compared.',
          9: 'Verify the source digest and any normalization controls.',
          10: 'Run technical preflight on the final submission file.',
        }
        if (v.d.mode === modes[3] && (idx === 0 || idx === 6))
          return [title, 'pass', 'Exempt for brightfield RGB. Check stained tissue separately.']
        if (idx === 0 && !Number.isFinite(v.d.ceiling))
          return [title, 'warn', 'Float detector limit unavailable.']
        if (untested[idx]) return [title, 'warn', untested[idx]]
        if (idx === 0) return [title, 'pass', 'No clipping detected on the selected raw channel and slice.']
        return [title, 'pass', 'No finding in this single-panel preview.']
      }
      const status = hit.severity === 'error' ? 'error' : hit.severity === 'warning' ? 'warn' : 'pass'
      return [title, status, hit.message]
    })
  }, [wasmAudit, fallbackRules, v.wasmSnap])

  const passed = rules.filter(([, st]) => st === 'pass').length
  const errorCount = rules.filter(([, st]) => st === 'error').length
  const warnCount = rules.filter(([, st]) => st === 'warn').length
  const methodsProse = viewerMethods(v)

  return (
    <div className="stack audit">
      <div className="segment">
        {(['nature', 'cell', 'science', 'jbc', 'plos'] as JournalPresetId[]).map((p) => (
          <button key={p} className={p === journal ? 'active' : ''} onClick={() => setJournal(p)}>
            {JOURNAL_PRESETS[p].displayName.split(' ')[0]}
          </button>
        ))}
      </div>
      <div className="score">
        <div className="row">
          <strong>Single-panel audit · Z {v.s.z + 1}</strong>
          <span className="tag">{wasmAudit ? 'Rust WASM' : 'Preliminary'}</span>
        </div>
        <div className="audit-totals">
          <span className="green">{passed} passed</span>
          <span className="amber">
            {warnCount} {warnCount === 1 ? 'warning' : 'warnings'}
          </span>
          <span className={errorCount ? 'danger' : ''}>
            {errorCount} {errorCount === 1 ? 'blocker' : 'blockers'}
          </span>
        </div>
        {v.d.sha256 && (
          <small className="mono" title={v.d.sha256}>
            SHA-256 · {v.d.sha256.slice(0, 16)}…
          </small>
        )}
      </div>
      {rules.map(([title, status, desc], i) => {
        const ruleCode = `INT-${String(i + 1).padStart(3, '0')}`
        return (
          <div className="rule" key={title}>
            <code>{ruleCode}</code>
            <div className="grow">
              <strong>{title}</strong>
              <small>{desc}</small>
            </div>
            {status !== 'pass' && (
              <button
                className="secondary"
                aria-label={`Ask AI about ${ruleCode}`}
                onClick={() =>
                  v.u.ask({
                    kind: 'finding',
                    index: i,
                    journal,
                    rules,
                    remediation:
                      wasmAudit?.findings
                        .filter((f) => f.code === ruleCode)
                        .map((f) => f.remediation)
                        .join(' ') ?? '',
                  })
                }
              >
                <MessageSquare size={11} />
                Ask AI
              </button>
            )}
            <span
              className={'tag ' + (status === 'pass' ? 'green' : status === 'error' ? 'danger' : 'amber')}
            >
              {status}
            </span>
          </div>
        )
      })}
      <button className="secondary" onClick={() => copy(methodsProse, v.u.notify)}>
        <Copy />
        Copy Methods boilerplate ({JOURNAL_PRESETS[journal].displayName.split(' ')[0]})
      </button>
      {!isOsiMobileHost() && (
        <a
          className="update-action-secondary"
          href="./guide/#integrity-rules"
          target="_blank"
          rel="noopener noreferrer"
          onClick={(e) => {
            if (!isTauriDesktop()) return
            e.preventDefault()
            void invokeOpenGuideWindow('integrity-rules')
          }}
        >
          <BookOpen size={12} /> INT-001 to INT-011 rule reference <ExternalLink size={11} />
        </a>
      )}
    </div>
  )
}

export function Composer({ v }: { v: Session }) {
  const [composerTab, setComposerTab] = useState<'strip' | 'source'>(() =>
    v.d.mode === modes[0] ? 'source' : 'strip',
  )
  const [preset, set] = useState<JournalPresetId>('nature')
  const [url, image] = useState('')
  const [wide, size] = useState(false)
  const { s, d } = v,
    excluded = s.excluded,
    exclude = v.exclude,
    profile = JOURNAL_PRESETS[preset]

  const lanes = useMemo(() => {
    if (d.mode !== modes[0]) return []
    const regions = s.rois.filter((r) => r.kind === 'Lane')
    if (regions.length) return regions
    if (v.wasmSnap?.blot?.lanes.length) {
      return v.wasmSnap.blot.lanes.map((ln) => {
        const half = Math.max(10, Math.round(ln.lane.lane_width_px / 2))
        const x = Math.max(0, Math.round(ln.lane.initial_center_x - half))
        return { kind: 'Lane' as const, x, y: 0, w: Math.min(d.width - x, half * 2), h: d.height }
      })
    }
    return detect(d, s.z).filter((r) => r.kind === 'Lane')
  }, [s, d, v.wasmSnap])

  const width = wide ? profile.columnWidthsMm.double : profile.columnWidthsMm.single

  // Live @pixelogy/core FigureComposer + structural splice dividers + Uncropped Source Data Package
  const corePackage = useMemo(() => {
    const composer = new FigureComposer({
      figureId: 'fig1',
      title: d.name,
      journalPreset: preset,
      columnSpan: wide ? 'double' : 'single',
    })
    const activeLanes = lanes
      .map((ln, idx) => ({ laneIndex: idx + 1, sourceGelId: d.fixtureId ?? d.name, widthPx: ln.w }))
      .filter((_, idx) => !excluded.includes(idx))

    const splice = computeStructuralSpliceMarkers(activeLanes, width - 12, {
      totalLanesOnRawGel: lanes.length,
    })

    if (d.mode === modes[0] && activeLanes.length > 0) {
      composer.addBlotStripPanel({
        panelId: 'main_blot',
        kind: d.dna ? 'dna_gel' : 'western_blot',
        targetProtein: d.names[v.ch] ?? 'Target',
        sourceAssetId: d.fixtureId ?? d.name,
        lanes: activeLanes,
        totalLanesOnRawGel: lanes.length,
        kdaTicks: (d.ladder ?? []).slice(0, 4).map(([val, y]) => ({
          value: Math.max(1, val),
          unit: d.dna ? 'bp' : 'kDa',
          yOffsetMm: Number(((y / d.height) * 35).toFixed(2)),
        })),
      })
    } else {
      const effPx = effectivePixelSize(d, s)
      let scaleBar = undefined
      if (effPx != null && Number.isFinite(effPx) && effPx > 0) {
        try {
          scaleBar = computeOptimalScaleBar(width, d.width, effPx, {
            colorHex: '#FFFFFF',
            fontPt: Math.max(profile.minFontPt, 7),
            position: 'bottom_right',
          }).scaleBar
        } catch {
          scaleBar = undefined
        }
      }
      composer.addPanel({
        panelId: 'main_panel',
        kind: d.mode === modes[4] ? 'quant_plot' : 'micrograph',
        sourceAssetId: d.fixtureId ?? d.name,
        scaleBar,
      })
    }

    const preflight = composer.preflight()
    const mainFigure = composer.toSceneIR()
    const c = s.channels[v.ch] ?? s.channels[0]
    const sourcePack = buildUncroppedSourceDataPackage({
      mainFigure,
      forcePlosExcludedLaneX: preset === 'plos' || excluded.length > 0,
      membranes: [
        {
          assetId: d.fixtureId ?? d.name,
          uri: d.fixtureId ? 'fixture:' + d.fixtureId : './raw/' + encodeURIComponent(d.name),
          sha256: d.sha256 ?? 'unavailable',
          dtype: d.planes[0][0] instanceof Float32Array ? 'float32' : 'uint16',
          widthPx: d.width,
          heightPx: d.height,
          detectorCeiling: Number.isFinite(d.ceiling) ? d.ceiling : 65535,
          saturatedPixels:
            v.wasmSnap?.saturation?.saturated_pixel_count ?? stats(d.planes[s.z][v.ch], d.ceiling).clipped,
          displayMin: c.min,
          displayMax: c.max,
          gamma: c.gamma,
          invert: c.lut.toLowerCase().includes('invert'),
          allLanes: lanes.map((ln, idx) => ({
            laneIndex: idx + 1,
            sampleLabel: `Lane_${idx + 1}`,
            xCenterPx: ln.x + ln.w / 2,
            widthPx: ln.w,
          })),
        },
      ],
      panelLinks: [
        {
          mainPanelId: mainFigure.panels[0]!.panelId,
          mainPanelLabel: mainFigure.panels[0]!.label,
          targetName: d.names[v.ch] ?? d.name,
          sourceAssetId: d.fixtureId ?? d.name,
          sourceCropPx: { x: 0, y: 0, width: d.width, height: d.height },
          includedLanes: activeLanes.map((l) => l.laneIndex),
          spliced: splice.spliced,
        },
      ],
    })
    return { splice, preflight, sourcePack }
  }, [d, s, v.ch, v.wasmSnap, preset, wide, lanes, excluded, width])

  useEffect(() => {
    let live = true
    image('')
    void preview(
      d,
      { ...s, projection: 'Slice' },
      Math.max(d.width, d.height),
      false,
      lanes.filter((_, i) => excluded.includes(i)),
      stainPlane(v),
    )
      .then((nextUrl) => {
        if (live) image(nextUrl)
      })
      .catch(() => {
        if (live) image('')
      })
    return () => {
      live = false
    }
  }, [lanes, excluded, s, d, v.wasmSnap, v.split])

  const effectiveDpi = (d.width * 25.4) / width
  const passed = corePackage.preflight.passed && effectiveDpi >= profile.minDpi

  function savePng() {
    const bytes = Uint8Array.from(atob(url.split(',')[1]), (c) => c.charCodeAt(0))
    download(preset + '-uncropped-preview.png', new Blob([bytes], { type: 'image/png' }))
  }

  function saveSourceDataPackage() {
    download(
      `${preset}-${corePackage.sourcePack.manifest.recommendedSourceDataFilename.replace(/\.(pdf|zip)$/i, '')}.pixelogy-source-pack.json`,
      JSON.stringify(corePackage.sourcePack, null, 2),
    )
    v.u.notify(`Exported ${profile.displayName} FigureSceneIR + Uncropped Source Data Package`)
  }

  return (
    <div className="stack">
      <div className="segment" role="tablist" aria-label="Figure composer mode">
        <button
          type="button"
          role="tab"
          aria-selected={composerTab === 'strip'}
          className={composerTab === 'strip' ? 'active' : ''}
          onClick={() => setComposerTab('strip')}
        >
          Channel Strip &amp; Zoom Inset
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={composerTab === 'source'}
          className={composerTab === 'source' ? 'active' : ''}
          onClick={() => setComposerTab('source')}
        >
          Blot &amp; Uncropped Source Pack
        </button>
      </div>
      {composerTab === 'strip' ? (
        <FigureStripComposer v={v} />
      ) : (
        <>
          <div className="segment">
            {(Object.keys(JOURNAL_PRESETS) as JournalPresetId[]).map((p) => (
              <button key={p} className={p === preset ? 'active' : ''} onClick={() => set(p)}>
                {JOURNAL_PRESETS[p].displayName.split(' ')[0]}
              </button>
            ))}
          </div>
      <div className="row">
        <h3>Uncropped source data · {corePackage.sourcePack.manifest.recommendedSourceDataFilename}</h3>
        <select value={wide ? 'Double' : 'Single'} onChange={(e) => size(e.target.value === 'Double')}>
          <option>Single</option>
          <option>Double</option>
        </select>
      </div>
      <div className="paper">
        <strong>{profile.panelLabelCase === 'lowercase_bold' ? 'a' : 'A'}</strong>
        {url && <img src={url} alt="Full frame source preview" style={{ maxWidth: wide ? '94%' : '69%' }} />}
      </div>
      {d.pngDisplayAlpha && (
        <small>Transparent areas stay transparent in this preview. Measurements use stored pixel values.</small>
      )}
      {!!lanes.length && (
        <>
          <div className="row">
            <h4>Exclude lanes · structural splice + PLOS &ldquo;X&rdquo;</h4>
            {corePackage.splice.spliced && (
              <span className="tag amber">
                {corePackage.splice.markers.length} non-removable splice divider
                {corePackage.splice.markers.length > 1 ? 's' : ''}
              </span>
            )}
          </div>
          <div className="flex gap-1 flex-wrap">
            {lanes.map((_, i) => (
              <button
                key={i}
                disabled={excluded.length === lanes.length - 1 && !excluded.includes(i)}
                className={excluded.includes(i) ? 'active' : 'secondary'}
                onClick={() =>
                  exclude(excluded.includes(i) ? excluded.filter((j) => j !== i) : [...excluded, i])
                }
              >
                {excluded.includes(i) ? 'X ' : ''}
                {i + 1}
              </button>
            ))}
          </div>
          {corePackage.splice.disclosureText && (
            <small className="amber">{corePackage.splice.disclosureText}</small>
          )}
        </>
      )}
      <div className="row">
        <strong>
          {width} mm · {Math.floor(effectiveDpi)} effective dpi
        </strong>
        <span className={'tag ' + (passed ? 'green' : 'amber')}>
          {passed ? <CheckCircle2 size={12} /> : <ShieldAlert size={12} />}
          {effectiveDpi < profile.minDpi
            ? 'Below ' + profile.minDpi + ' dpi'
            : corePackage.preflight.passed
              ? 'Layout checks passed'
              : `${corePackage.preflight.errors.length} preflight flag(s)`}
        </span>
      </div>
      <p>{profile.notes}</p>
      <small>
        JSON layout and source references only. Keep original image files separately. ·{' '}
        {corePackage.sourcePack.sourceDataSheets[0]?.annotations.filter((a) => a.kind === 'excluded_lane_x')
          .length ?? 0}{' '}
        PLOS &ldquo;X&rdquo; marker(s) · Okabe-Ito crop rectangles · linear adjustment log included.
      </small>
      <div className="row">
        <button onClick={() => v.u.setPanel('Reviewer #2')}>
          <ShieldCheck />
          Review integrity
        </button>
        <button
          className="secondary"
          disabled={!d.sha256 || !Number.isFinite(d.ceiling)}
          onClick={saveSourceDataPackage}
        >
          <FileJson />
          Source Data Pack
        </button>
        <button disabled={!url} className="primary" onClick={savePng}>
          <Download />
          Save preview PNG
        </button>
      </div>
        </>
      )}
    </div>
  )
}

export function Recipe({ v }: { v: Session }) {
  const [tab, set] = useState(0)
  const recipe = v.recipe()

  const pyResult = useMemo(() => transpileRecipeToPython(recipe, { includeNapari: true }), [recipe])
  const ijmResult = useMemo(() => transpileRecipeToIjm(recipe), [recipe])

  const activeTranspiled = tab === 1 ? pyResult : tab === 2 ? ijmResult : undefined
  const source = [JSON.stringify(recipe, null, 2), pyResult.code, ijmResult.code][tab]!
  const badgeByStep = useMemo(() => {
    const map = new Map<string, 'exact' | 'approximate' | 'manual'>()
    const list = tab === 2 ? ijmResult.stepReports : pyResult.stepReports
    for (const r of list) map.set(r.stepId, r.badge)
    return map
  }, [tab, pyResult, ijmResult])

  return (
    <div className="stack">
      <div className="row">
        <h4>RecipeV1 · deterministic DAG</h4>
        <span
          className={
            'tag ' +
            ((activeTranspiled?.overallParity ?? pyResult.overallParity) === 'exact' ? 'green' : 'amber')
          }
        >
          Parity · {(activeTranspiled?.overallParity ?? pyResult.overallParity).toUpperCase()}
        </span>
      </div>
      <div className="dag">
        {recipe.steps.map((step) => {
          const badge = badgeByStep.get(step.stepId) ?? 'exact'
          return (
            <div className="card" key={step.stepId}>
              <div className="row">
                <code>
                  {step.inputs?.join(' + ') || 'raw'} → {step.stepId}
                </code>
                <span
                  className={'tag ' + (badge === 'exact' ? 'green' : badge === 'approximate' ? 'amber' : '')}
                >
                  {badge}
                </span>
              </div>
              <strong>{step.op}</strong>
            </div>
          )
        })}
      </div>
      <div className="segment">
        {['RecipeV1', 'Python', 'IJM'].map((name, i) => (
          <button className={tab === i ? 'active' : ''} key={name} onClick={() => set(i)}>
            {name}
          </button>
        ))}
      </div>
      <small>
        {tab === 0
          ? 'Type-firewalled quantitative recipe (DisplayNodes excluded).'
          : tab === 1
            ? 'Zero-lock-in standalone Python (tifffile / scikit-image / scipy / napari) via @pixelogy/core.'
            : 'Hardened headless ImageJ Macro (.ijm) with getArgument(), setBatchMode(true), BackgroundSubtracter & Coloc 2.'}
      </small>
      <pre>{source}</pre>
      <div className="row">
        <button onClick={() => copy(source, v.u.notify)}>
          <Copy />
          Copy
        </button>
        <button
          className="primary"
          onClick={() =>
            download(
              tab === 0 ? 'pixelogy.recipe.json' : tab === 1 ? pyResult.filename : ijmResult.filename,
              source,
            )
          }
        >
          <Download />
          Save
        </button>
      </div>
    </div>
  )
}
