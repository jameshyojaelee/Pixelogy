import { useState } from 'react'
import { type CopilotProposedAction, transpileRecipeToIjm, transpileRecipeToPython } from '@pixelogy/core'
import { RecipeV1Schema, type RecipeV1 } from '@pixelogy/data'
import { LUT_NAMES } from '@pixelogy/gpu'
import { download, modes, type Stage, type Roi } from '../lib/model'
import { detectLanesWasm } from '../lib/data'
import type { Session } from '../studio'

type Patch = Partial<Stage>

function detectorPatch(v: Session, value: unknown): Patch | null {
  if (
    typeof value !== 'number' ||
    ![255, 4095, 16383, 65535].includes(value) ||
    !Number.isFinite(v.d.ceiling)
  )
    return null
  return {
    detector: value,
    channels: v.s.channels.map((c) => ({ ...c, min: Math.min(c.min, value - 1), max: value })),
  }
}

function pairPatch(v: Session, a: unknown, b: unknown): Patch | null {
  const valid = (x: unknown): x is number =>
    typeof x === 'number' && Number.isInteger(x) && x >= 0 && x < v.d.names.length
  return v.d.mode === modes[1] && valid(a) && valid(b) && a !== b ? { channelA: a, channelB: b } : null
}

function stainPatch(v: Session, stain: unknown, scoring: unknown): Patch | null {
  if (v.d.mode !== modes[3] || v.d.names.length < 3 || (scoring !== 'Pixel' && scoring !== 'Nuclear'))
    return null
  if (stain !== 'H&E' && stain !== 'H-DAB' && stain !== 'H-AEC' && stain !== 'FastRed/Blue/DAB') return null
  return { stain, scoring }
}

function patchForAction(v: Session, action: CopilotProposedAction): Patch | null {
  const p = action.payload
  switch (action.kind) {
    case 'set_detector_ceiling':
      return detectorPatch(v, p.ceiling ?? p.detector)
    case 'apply_lut': {
      const lut = LUT_NAMES.find((l) => l !== 'hi-lo' && l === String(p.lut).toLowerCase())
      return lut ? { channels: v.s.channels.map((c, i) => (i === v.ch ? { ...c, lut } : c)) } : null
    }
    case 'run_coloc':
      return pairPatch(v, p.channelA ?? p.channel1 ?? v.s.channelA, p.channelB ?? p.channel2 ?? v.s.channelB)
    case 'run_histology':
      return stainPatch(v, p.stain ?? p.preset ?? v.s.stain, p.scoring ?? v.s.scoring)
    case 'run_segmentation':
      return v.d.mode === modes[2] ? { mask: true } : null
    case 'run_blot_lanes':
      return v.d.mode === modes[0] ? {} : null
    case 'apply_recipe':
      return null
    default:
      return {}
  }
}

// Resolve only supported edits against the open document. No proposed paths,
// source replacements or executable strings enter the live recipe or transpilers.
function patchForRecipe(v: Session, recipe: RecipeV1): Patch | null {
  const current = v.recipe()
  const patch: Patch = {}
  const seen = new Set<string>()
  for (const step of recipe.steps) {
    if (seen.has(step.stepId) || step.inputs?.some((id) => id !== 'source' && !seen.has(id))) return null
    seen.add(step.stepId)
    const p = step.params
    const existing = current.steps.find((st) => st.stepId === step.stepId && st.op === step.op)
    if (existing && JSON.stringify(p) === JSON.stringify(existing.params)) continue
    const unchanged = (keys: string[]) =>
      Object.keys(p).every(
        (k) => keys.includes(k) || (existing && JSON.stringify(existing.params[k]) === JSON.stringify(p[k])),
      )
    if (step.op === 'io.open' && (!p.sha256 || p.sha256 === v.d.sha256) && unchanged(['name', 'sha256']))
      continue
    let next: Patch | null = null
    if (step.op === 'audit.checkSaturation' && unchanged(['ceiling'])) next = detectorPatch(v, p.ceiling)
    if (step.op === 'quant.colocalization' && unchanged(['channel1', 'channel2', 'channelA', 'channelB']))
      next = pairPatch(v, p.channel1 ?? p.channelA, p.channel2 ?? p.channelB)
    if (step.op === 'segment.threshold' && unchanged(['stain', 'scoring']))
      next = stainPatch(v, p.stain ?? v.s.stain, p.scoring ?? v.s.scoring)
    if (
      step.op === 'quant.colony' &&
      v.d.mode === modes[4] &&
      unchanged(['rim']) &&
      typeof p.rim === 'number' &&
      p.rim >= 0 &&
      p.rim <= 35
    )
      next = { spheroid: false, rim: p.rim }
    if (step.op === 'quant.spheroid' && v.d.mode === modes[4] && unchanged([])) next = { spheroid: true }
    if (!next || Object.keys(next).some((k) => Object.hasOwn(patch, k))) return null
    Object.assign(patch, next)
  }
  return patch
}

export function Proposal({
  v,
  action,
  recipe,
}: {
  v: Session
  action?: CopilotProposedAction
  recipe?: RecipeV1
}) {
  const [preview, show] = useState(false)
  const [before, remember] = useState<Stage>()
  const [regions, proposed] = useState<Roi[]>()
  const [pending, busy] = useState(false)
  const candidate =
    recipe ??
    (action?.kind === 'apply_recipe'
      ? RecipeV1Schema.safeParse(action.payload.recipe ?? action.payload).data
      : undefined)
  const patch = candidate ? patchForRecipe(v, candidate) : action ? patchForAction(v, action) : null
  const live = patch && candidate ? v.recipe(patch) : undefined
  const changed = !!patch && Object.keys(patch).length > 0
  const applied = !!before && v.history[v.index - 1] === before
  const overlay = !!regions && regions === v.pending
  function save(language: 'Python' | 'IJM') {
    const source = live ?? v.recipe()
    const output =
      language === 'Python'
        ? transpileRecipeToPython(source, { includeNapari: true })
        : transpileRecipeToIjm(source)
    download(output.filename, output.code)
  }
  async function apply() {
    if (!patch) return
    if (changed) {
      remember(v.s)
      v.change(patch)
      if (
        action?.kind === 'run_coloc' ||
        action?.kind === 'run_histology' ||
        action?.kind === 'run_segmentation'
      )
        v.rerun()
      if (!patch.channels) v.setTab('Analysis')
      return
    }
    if (!action) return
    switch (action.kind) {
      case 'run_blot_lanes': {
        busy(true)
        try {
          const rs = await detectLanesWasm(v.d, v.s.z, v.s, v.ch)
          if (rs.length) {
            v.propose(rs)
            proposed(rs)
          } else v.u.notify('No lanes found. Draw a lane manually.')
        } finally {
          busy(false)
        }
        break
      }
      case 'run_reviewer2_audit':
        v.u.setPanel('Reviewer #2')
        break
      case 'handoff_sigcurve':
        v.u.handoff(0)
        break
      case 'handoff_flowcyto':
        v.u.handoff(1)
        break
      case 'export_python':
        save('Python')
        break
      case 'export_ijm':
        save('IJM')
        break
    }
  }
  return (
    <div className="card stack proposal">
      <strong>{candidate ? 'RecipeV1 · ' + candidate.steps.length + ' steps' : action?.title}</strong>
      <small>
        {candidate
          ? 'Preview uses the active source. Check code parity in Recipe inspector.'
          : action?.rationale}
      </small>
      {!patch && <small className="amber">Unsupported parameters or source. No changes applied.</small>}
      <div className="row">
        <button aria-expanded={preview} onClick={() => show(!preview)}>
          {preview ? 'Hide preview' : 'Preview'}
        </button>
        {applied || overlay ? (
          <button
            onClick={() => {
              if (overlay) v.propose([])
              else v.restore(v.index - 1)
              remember(undefined)
              proposed(undefined)
            }}
          >
            Undo
          </button>
        ) : (
          <button
            className="primary"
            disabled={pending || !patch || (!!candidate && !changed)}
            onClick={() => void apply()}
          >
            {candidate && patch && !changed ? 'Current settings' : 'Apply'}
          </button>
        )}
      </div>
      {preview && (
        <pre>
          {JSON.stringify(
            live ?? candidate ?? (changed ? patch : { action: action?.kind, parameters: action?.payload }),
            null,
            2,
          )}
        </pre>
      )}
      {live && (
        <div className="row">
          <button onClick={() => save('Python')}>Export Python</button>
          <button onClick={() => save('IJM')}>Export IJM</button>
        </div>
      )}
    </div>
  )
}
