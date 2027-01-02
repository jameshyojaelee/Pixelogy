import { describe, expect, it } from 'vitest'
import {
  GRANDPLAN_TASK_CARDS,
  filterTaskCards,
  resolveStudioModeForTask,
  validateStudyFileName,
  computeCompositeUncertainty,
  selectHardestCells,
  createInitialTriageState,
  mapTriageShortcutKey,
  applyTriageAction,
  summarizeTriageProgress,
  buildDefaultHardestCells,
  DEFAULT_PIPELINE_NODES,
  DEFAULT_PIPELINE_EDGES,
  validateDagFirewall,
  expandParameterSweep,
  serializePipelineExport,
  layoutLineageTree,
  cutTrackAtFrame,
  joinTracks,
  reparentTrack,
  buildDefaultLineageTracks,
  applyEasing,
  interpolateAngleDeg,
  interpolateKeyframes,
  buildMovieExportSpec,
  getPlateDimensions,
  formatExtendedWellId,
  classifyFovQc,
  classifyMapHit,
  drilldownReducer,
  buildSigCurveMorphologyPayload,
  generateDemoPlateWells,
  evaluatePsfPassport,
  sealBlindingMap,
  verifyAndUnblindStudy,
  rankRepresentativeFovs,
  validateC2paReceipt,
  type PipelineDagNode,
  type PipelineDagEdge,
  type MovieKeyframe,
  type PlateDrilldownState,
  type C2paFigureReceipt,
} from './index'

describe('TaskLauncher pure workflow logic', () => {
  it('defines exactly 6 progressive-disclosure cards with RUO flagging and Studio mode mapping', () => {
    expect(GRANDPLAN_TASK_CARDS).toHaveLength(6)
    expect(GRANDPLAN_TASK_CARDS.map((c) => c.title)).toEqual([
      'Blots & Gels',
      'Cells & 3D',
      'Whole Slides & Spatial',
      'Live-Cell 4D',
      'Plates & Screens',
      'Forensics & Verify',
    ])
    expect(resolveStudioModeForTask('blots_gels')).toBe('Blot & Gel')
    expect(resolveStudioModeForTask('live_cell_4d')).toBe('Live, Kinetics & Behavior')
    expect(GRANDPLAN_TASK_CARDS.find((c) => c.id === 'wsi_spatial')?.ruo).toBe(true)

    expect(filterTaskCards('c2pa').map((c) => c.id)).toEqual(['forensics_verify'])
    expect(filterTaskCards('  ')).toHaveLength(6)
    expect(validateStudyFileName('cohort.pixelogy-study')).toBe(true)
    expect(validateStudyFileName('.pixelogy-study')).toBe(false)
    expect(validateStudyFileName('cohort.json')).toBe(false)
  })
})

describe('ProofreadTriageQueue keyboard shortcuts & Hardest-30 ranking', () => {
  it('selects top-30 cells sorted descending by composite uncertainty', () => {
    const raw = buildDefaultHardestCells(45)
    const hardest = selectHardestCells(raw, 30)
    expect(hardest).toHaveLength(30)
    for (let i = 1; i < hardest.length; i++) {
      expect(computeCompositeUncertainty(hardest[i - 1]!.uncertainty)).toBeGreaterThanOrEqual(
        computeCompositeUncertainty(hardest[i]!.uncertainty),
      )
    }
  })

  it('dispatches A/S/M/D/Space/Undo shortcuts cleanly and ignores editable targets or modifiers', () => {
    expect(mapTriageShortcutKey('a')).toBe('accept')
    expect(mapTriageShortcutKey('S')).toBe('split')
    expect(mapTriageShortcutKey('m')).toBe('merge')
    expect(mapTriageShortcutKey('D')).toBe('delete')
    expect(mapTriageShortcutKey(' ')).toBe('next')
    expect(mapTriageShortcutKey('z', { ctrlKey: true })).toBe('undo')
    expect(mapTriageShortcutKey('a', { isEditableTarget: true })).toBeNull()
    expect(mapTriageShortcutKey('s', { metaKey: true })).toBeNull()

    let state = createInitialTriageState(buildDefaultHardestCells(5), 5)
    const firstId = state.items[0]!.cellId
    const secondId = state.items[1]!.cellId
    const thirdId = state.items[2]!.cellId

    state = applyTriageAction(state, 'accept')
    expect(state.decisions[firstId]).toBe('accepted')
    expect(state.activeIndex).toBe(1)

    state = applyTriageAction(state, 'split')
    expect(state.decisions[secondId]).toBe('split')
    expect(state.activeIndex).toBe(2)

    state = applyTriageAction(state, 'next')
    expect(state.decisions[thirdId]).toBe('pending')
    expect(state.activeIndex).toBe(3)

    state = applyTriageAction(state, 'delete')
    const progress = summarizeTriageProgress(state)
    expect(progress.reviewed).toBe(3)
    expect(progress.corrected).toBe(2)
    expect(progress.pctComplete).toBe(60)

    state = applyTriageAction(state, 'undo')
    expect(summarizeTriageProgress(state).reviewed).toBe(2)
    expect(state.activeIndex).toBe(3)
  })
})

describe('PipelineBuilder QuantDag vs DisplayDag firewall & exports', () => {
  it('validates clean one-way QuantDag -> DisplayDag taps and rejects firewall breaches, retouch ops, and cycles', () => {
    const clean = validateDagFirewall(DEFAULT_PIPELINE_NODES, DEFAULT_PIPELINE_EDGES)
    expect(clean.valid).toBe(true)
    expect(clean.violations).toHaveLength(0)

    // Forbidden DisplayDag -> QuantDag edge
    const badEdges: PipelineDagEdge[] = [
      ...DEFAULT_PIPELINE_EDGES,
      { id: 'e_breach', from: 'd_window', to: 'q_quant', kind: 'data' },
    ]
    const breach = validateDagFirewall(DEFAULT_PIPELINE_NODES, badEdges)
    expect(breach.valid).toBe(false)
    expect(breach.violations.some((v) => v.code === 'DISPLAY_TO_QUANT_VIOLATION')).toBe(true)

    // Forbidden retouch op + RGBA8 quant output
    const badNodes: PipelineDagNode[] = [
      ...DEFAULT_PIPELINE_NODES,
      {
        id: 'q_illegal',
        label: 'Clone Stamp',
        op: 'retouch.clone_stamp',
        lane: 'quant',
        outputDtype: 'rgba8-display',
        params: [],
      },
    ]
    const badNodeRes = validateDagFirewall(badNodes, DEFAULT_PIPELINE_EDGES)
    expect(badNodeRes.valid).toBe(false)
    expect(badNodeRes.violations.some((v) => v.code === 'FORBIDDEN_RETOUCH_OP')).toBe(true)
    expect(badNodeRes.violations.some((v) => v.code === 'QUANT_NODE_RGBA8_OUTPUT')).toBe(true)

    // Cycle detection
    const cyclicEdges: PipelineDagEdge[] = [
      ...DEFAULT_PIPELINE_EDGES,
      { id: 'e_cycle', from: 'q_quant', to: 'q_open', kind: 'data' },
    ]
    const cyclicRes = validateDagFirewall(DEFAULT_PIPELINE_NODES, cyclicEdges)
    expect(cyclicRes.valid).toBe(false)
    expect(cyclicRes.violations.some((v) => v.code === 'CYCLE_DETECTED')).toBe(true)
  })

  it('expands parameter sweeps and exports YAML, Slurm, Nextflow nf-core, and Snakemake', () => {
    const sweep = { enabled: true, nodeId: 'q_seg', paramKey: 'probThreshold', min: 0.4, max: 0.7, step: 0.1 }
    expect(expandParameterSweep(sweep)).toEqual([0.4, 0.5, 0.6, 0.7])

    const yaml = serializePipelineExport('yaml', 'Test Pipe', DEFAULT_PIPELINE_NODES, DEFAULT_PIPELINE_EDGES, sweep)
    expect(yaml.filename).toBe('test_pipe.pixelogy-pipeline.yaml')
    expect(yaml.content).toContain('enforce_display_quant_isolation: true')
    expect(yaml.content).toContain('values: [0.4, 0.5, 0.6, 0.7]')

    const slurm = serializePipelineExport('slurm', 'Test Pipe', DEFAULT_PIPELINE_NODES, DEFAULT_PIPELINE_EDGES, sweep)
    expect(slurm.content).toContain('#SBATCH --array=0-3')
    expect(slurm.content).toContain('--prefer=v6')

    const nf = serializePipelineExport('nextflow', 'Test Pipe', DEFAULT_PIPELINE_NODES, DEFAULT_PIPELINE_EDGES)
    expect(nf.content).toContain('nextflow.enable.dsl = 2')
    expect(nf.content).toContain('process PIXELOGY_QUANT_DAG')

    const smk = serializePipelineExport('snakemake', 'Test Pipe', DEFAULT_PIPELINE_NODES, DEFAULT_PIPELINE_EDGES)
    expect(smk.content).toContain('rule pixelogy_quant_dag:')
  })
})

describe('LineageWorkbench SVG tree layout & Cut/Join/Reparent editing', () => {
  it('computes deterministic phylogenetic SVG geometry with mitosis bifurcations and generations', () => {
    const tracks = buildDefaultLineageTracks()
    const layout = layoutLineageTree(tracks, 460, 200)

    expect(layout.nodes).toHaveLength(6)
    expect(layout.mitosisMarkers).toHaveLength(2) // T1 -> (T1a, T1b) and T1a -> (T1a1, T1a2)
    expect(layout.maxGeneration).toBe(2)

    const t1 = layout.nodes.find((n) => n.trackId === 'T1')!
    const t1a = layout.nodes.find((n) => n.trackId === 'T1a')!
    const t1b = layout.nodes.find((n) => n.trackId === 'T1b')!
    const t1a1 = layout.nodes.find((n) => n.trackId === 'T1a1')!

    expect(t1.generation).toBe(0)
    expect(t1a.generation).toBe(1)
    expect(t1a1.generation).toBe(2)
    // Parent Y sits cleanly between daughters' Y coordinates
    expect(t1.y).toBeCloseTo((t1a.y + t1b.y) / 2, 6)
    expect(t1a.xStart).toBeGreaterThan(t1.xStart)
  })

  it('supports Cut, Join, and Reparent while rejecting temporal inversions and cycles', () => {
    const tracks = buildDefaultLineageTracks()

    // Cut T2 (frames 4..34) at frame 20
    const cut = cutTrackAtFrame(tracks, 'T2', 20)
    expect(cut.error).toBeUndefined()
    expect(cut.newTrackId).toBe('T2_cut1')
    expect(cut.tracks.find((t) => t.trackId === 'T2')?.endFrame).toBe(19)
    expect(cut.tracks.find((t) => t.trackId === 'T2_cut1')?.startFrame).toBe(20)

    // Join T2 and T2_cut1 back together
    const joined = joinTracks(cut.tracks, 'T2', 'T2_cut1')
    expect(joined.error).toBeUndefined()
    expect(joined.tracks.find((t) => t.trackId === 'T2')?.endFrame).toBe(34)

    // Overlapping join rejected
    const badJoin = joinTracks(tracks, 'T1a', 'T1b')
    expect(badJoin.error).toMatch(/overlap/i)

    // Valid reparent: T1a1 (starts at 27) -> T1 (ends at 12)
    const rep = reparentTrack(tracks, 'T1a1', 'T1')
    expect(rep.error).toBeUndefined()
    expect(rep.tracks.find((t) => t.trackId === 'T1a1')?.parentId).toBe('T1')

    // Invalid temporal inversion / self-parenting
    expect(reparentTrack(tracks, 'T1', 'T1').error).toMatch(/own parent/i)
    expect(reparentTrack(tracks, 'T1', 'T1a').error).toMatch(/ends at frame/i)
  })
})

describe('MovieComposer keyframe interpolation math & export spec', () => {
  it('interpolates camera angles via shortest arc, Z-clip planes, channel fades, and easing curves', () => {
    expect(applyEasing(0.5, 'linear')).toBeCloseTo(0.5, 9)
    expect(applyEasing(0.5, 'ease-in-out')).toBeCloseTo(0.5, 9)
    expect(applyEasing(0.25, 'ease-in-out')).toBeLessThan(0.25)
    // Shortest-path wrap across 0/360° boundary
    expect(interpolateAngleDeg(350, 10, 0.5)).toBeCloseTo(0, 6)
    expect(interpolateAngleDeg(10, 350, 0.5)).toBeCloseTo(0, 6)

    const kfs: MovieKeyframe[] = [
      {
        id: 'k1',
        timeSec: 0,
        yawDeg: 350,
        pitchDeg: 0,
        zoom: 1,
        zClipMin: 0.0,
        zClipMax: 1.0,
        channelOpacities: { DAPI: 1.0, GFP: 0.0 },
        timepoint: 0,
        easing: 'linear',
      },
      {
        id: 'k2',
        timeSec: 4,
        yawDeg: 10,
        pitchDeg: 40,
        zoom: 2,
        zClipMin: 0.2,
        zClipMax: 0.8,
        channelOpacities: { DAPI: 0.2, GFP: 1.0 },
        timepoint: 20,
        easing: 'linear',
      },
    ]

    const mid = interpolateKeyframes(kfs, 2)
    expect(mid.yawDeg).toBeCloseTo(0, 3)
    expect(mid.pitchDeg).toBeCloseTo(20, 3)
    expect(mid.zoom).toBeCloseTo(1.5, 4)
    expect(mid.zClipMin).toBeCloseTo(0.1, 4)
    expect(mid.zClipMax).toBeCloseTo(0.9, 4)
    expect(mid.channelOpacities.DAPI).toBeCloseTo(0.6, 4)
    expect(mid.channelOpacities.GFP).toBeCloseTo(0.5, 4)
    expect(mid.timepoint).toBe(10)

    // Clamping outside keyframe range
    expect(interpolateKeyframes(kfs, -5).timepoint).toBe(0)
    expect(interpolateKeyframes(kfs, 12).timepoint).toBe(20)

    const spec = buildMovieExportSpec(
      {
        title: 'Live Mitosis',
        durationSec: 6,
        fps: 30,
        container: 'webm',
        codec: 'vp9',
        resolution: '4K',
        bitrateMbps: 35,
        overlays: {
          burnInTimestamp: true,
          timestampFormat: 'HH:MM:SS',
          burnInScaleBar: true,
          scaleBarUm: 25,
          syncTraceStrip: true,
        },
      },
      kfs,
    )
    expect(spec.filename).toBe('live_mitosis.webm')
    expect(spec.widthPx).toBe(3840)
    expect(spec.heightPx).toBe(2160)
    expect(spec.totalFrames).toBe(180)
  })
})

describe('PlateDrilldownPanel 96/384/1536 state, FOV QC & SigCurve EC50 handoff', () => {
  it('supports 96/384/1536 plate geometry, extended well IDs, FOV QC, and hierarchical drill-down', () => {
    expect(getPlateDimensions('96')).toEqual({ rows: 8, cols: 12, totalWells: 96 })
    expect(getPlateDimensions('384')).toEqual({ rows: 16, cols: 24, totalWells: 384 })
    expect(getPlateDimensions('1536')).toEqual({ rows: 32, cols: 48, totalWells: 1536 })
    expect(formatExtendedWellId(0, 0)).toBe('A01')
    expect(formatExtendedWellId(25, 23)).toBe('Z24')
    expect(formatExtendedWellId(31, 47)).toBe('AF48')

    expect(classifyFovQc({ focusScore: 0.3, debrisFraction: 0.02, saturatedFraction: 0 })).toBe('out-of-focus')
    expect(classifyFovQc({ focusScore: 0.85, debrisFraction: 0.25, saturatedFraction: 0 })).toBe('debris')
    expect(classifyFovQc({ focusScore: 0.85, debrisFraction: 0.02, saturatedFraction: 0.05 })).toBe('saturated')
    expect(classifyFovQc({ focusScore: 0.85, debrisFraction: 0.02, saturatedFraction: 0 })).toBe('pass')
    expect(classifyMapHit(0.82, 'sample')).toBe('strong-hit')
    expect(classifyMapHit(0.6, 'sample')).toBe('hit')
    expect(classifyMapHit(0.95, 'positive_control')).toBe('control')

    let st: PlateDrilldownState = {
      format: '96',
      level: 'plate',
      selectedWellId: null,
      selectedFovId: null,
      selectedCellId: null,
    }
    st = drilldownReducer(st, { type: 'select_well', wellId: 'B04' })
    expect(st.level).toBe('well')
    st = drilldownReducer(st, { type: 'select_fov', fovId: 'B04_FOV1' })
    expect(st.level).toBe('fov')
    st = drilldownReducer(st, { type: 'select_cell', cellId: 10301 })
    expect(st.level).toBe('cell')
    st = drilldownReducer(st, { type: 'jump_level', level: 'well' })
    expect(st.level).toBe('well')
    expect(st.selectedFovId).toBeNull()
    st = drilldownReducer(st, { type: 'set_format', format: '1536' })
    expect(st.format).toBe('1536')
    expect(st.selectedWellId).toBeNull()
  })

  it('builds a sorted SigCurve morphological EC50 dose-response handoff payload', () => {
    const wells = generateDemoPlateWells('96')
    const payload = buildSigCurveMorphologyPayload(wells, 'CMPD-02')
    expect(payload.targetApp).toBe('SigCurve')
    expect(payload.points.length).toBeGreaterThanOrEqual(4)
    expect(payload.estimatedEc50Um).not.toBeNull()
    expect(payload.estimatedEc50Um!).toBeGreaterThan(0.05)
    expect(payload.estimatedEc50Um!).toBeLessThan(10)
  })
})

describe('CalibrationAndRigorPanel PSF, Blinding, Representative FOV & C2PA', () => {
  it('grades TetraSpeck 3D bead PSF & chromatic shifts accurately', () => {
    const passRes = evaluatePsfPassport([
      {
        channel: '488',
        wavelengthNm: 515,
        measuredFwhmXyNm: 230,
        measuredFwhmZNm: 560,
        theoreticalFwhmXyNm: 215,
        theoreticalFwhmZNm: 520,
        chromaticShiftNm: { dx: 20, dy: 15, dz: 30 },
        strehlProxy: 0.88,
      },
    ])
    expect(passRes.overallStatus).toBe('pass')
    expect(passRes.chromaticPass).toBe(true)

    const failRes = evaluatePsfPassport([
      {
        channel: '640',
        wavelengthNm: 670,
        measuredFwhmXyNm: 410,
        measuredFwhmZNm: 1100,
        theoreticalFwhmXyNm: 260,
        theoreticalFwhmZNm: 620,
        chromaticShiftNm: { dx: 140, dy: 90, dz: 180 },
        strehlProxy: 0.42,
      },
    ])
    expect(failRes.overallStatus).toBe('fail')
    expect(failRes.chromaticPass).toBe(false)
  })

  it('transitions cryptographic blinding -> verified_unblinded and detects tampering', () => {
    const samples = [
      { sampleId: 'S1', trueCondition: 'Control', fileName: 'c1.tif' },
      { sampleId: 'S2', trueCondition: 'Treated', fileName: 't1.tif' },
      { sampleId: 'S3', trueCondition: 'Control', fileName: 'c2.tif' },
    ]
    const sealed = sealBlindingMap(samples, 1337, '2026-04-12T00:00:00Z')
    expect(sealed.status).toBe('blinded')
    expect(sealed.sealDigestHex).toMatch(/^[0-9a-f]{64}$/)

    const verified = verifyAndUnblindStudy(sealed)
    expect(verified.verified).toBe(true)
    expect(verified.state.status).toBe('verified_unblinded')

    // Tamper with a condition label after sealing
    const tampered = {
      ...sealed,
      aliases: sealed.aliases.map((a, i) => (i === 0 ? { ...a, trueCondition: 'Hacked' } : a)),
    }
    const tamperedCheck = verifyAndUnblindStudy(tampered)
    expect(tamperedCheck.verified).toBe(false)
    expect(tamperedCheck.state.status).toBe('tamper_detected')
  })

  it('ranks representative FOVs by distance to median and triggers cherry-pick warning on outliers', () => {
    const fovs = [
      { fovId: 'F1', condition: 'Drug', metricValue: 10, cellCount: 100 },
      { fovId: 'F2', condition: 'Drug', metricValue: 49, cellCount: 100 },
      { fovId: 'F3', condition: 'Drug', metricValue: 50, cellCount: 100 },
      { fovId: 'F4', condition: 'Drug', metricValue: 51, cellCount: 100 },
      { fovId: 'F5', condition: 'Drug', metricValue: 140, cellCount: 100 },
    ]
    const rec = rankRepresentativeFovs(fovs, 'F3')
    expect(rec.recommendedFovId).toBe('F3')
    expect(rec.medianValue).toBe(50)
    expect(rec.isCherryPickRisk).toBe(false)

    const outlier = rankRepresentativeFovs(fovs, 'F5')
    expect(outlier.isCherryPickRisk).toBe(true)
    expect(outlier.warningMessage).toContain('Cherry-pick risk')
    expect(outlier.warningMessage).toContain('F3')
  })

  it('validates C2PA Verified Figure Receipts and flags unsigned/unverified receipts', () => {
    const validReceipt: C2paFigureReceipt = {
      claimGenerator: 'Pixelogy 0.4.0',
      figureId: 'fig1',
      issuedUtc: '2026-04-12T00:00:00Z',
      rawInputSha256: 'a'.repeat(64),
      quantDagHash: 'b'.repeat(64),
      displayDagHash: 'c'.repeat(64),
      firewallVerified: true,
      signatureStatus: 'verified',
      assertions: ['pixelogy.firewall.display_ne_quant'],
    }
    expect(validateC2paReceipt(validReceipt).valid).toBe(true)

    const badReceipt: C2paFigureReceipt = {
      ...validReceipt,
      signatureStatus: 'tampered',
      firewallVerified: false,
      rawInputSha256: 'not-a-hash',
    }
    const res = validateC2paReceipt(badReceipt)
    expect(res.valid).toBe(false)
    expect(res.issues.length).toBeGreaterThanOrEqual(3)
  })
})
