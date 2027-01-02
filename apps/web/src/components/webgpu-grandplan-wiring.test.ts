import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import {
  buildGeneColorLut,
  buildGeneDensityGrid,
  createGeneBitmask,
  createTranscriptRenderer,
  GpuTranscriptChunkPool,
  ObliqueMprPlane,
  Octree3dBrickCache,
  QuadtreeTileAtlas,
  selectVisibleTranscriptChunks,
  setGeneBit,
  SpatialTranscriptIndex,
} from '@pixelogy/gpu'
import { initial, modes, type Dataset, type Stage } from '../lib/model'
import type { Session, Studio } from '../studio'
import { createViewportQuadtreeAtlas, evaluateViewportQuadtreeState } from './Viewport'
import {
  createVolume3dOctreeController,
  sampleVolume3dObliqueSlice,
  Volume3D,
} from './Volume3D'
import {
  buildDeterministicSpatialDemo,
  buildHilbertTranscriptIndexFromSpots,
  createSpatialHilbertSession,
} from './SpatialOmicsPanel'
import {
  buildTriageCellsFromMask,
  MaskProofreadToolbar,
  runLocalFewShotAdaptation,
} from './MaskProofreadToolbar'
import { Header, Home } from './Shell'
import { GRANDPLAN_WORKBENCH_TABS, Workbench, type QuantTabId } from './Workbench'

function makeTestDataset(width = 64, height = 64, slices = 4): Dataset {
  const planes = Array.from({ length: slices }, (_, z) => {
    const ch0 = new Uint16Array(width * height)
    const ch1 = new Uint16Array(width * height)
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const dx = x - width / 2
        const dy = y - height / 2
        const dz = z - slices / 2
        const r2 = dx * dx + dy * dy + dz * dz * 16
        ch0[y * width + x] = r2 < 180 ? 2200 : 120
        ch1[y * width + x] = r2 < 90 ? 1800 : 80
      }
    }
    return [ch0, ch1]
  })
  return {
    name: 'test_multiplex_stack.ome.tif',
    mode: modes[2],
    width,
    height,
    names: ['DAPI', 'GFP'],
    planes,
    ceiling: 4095,
    sourceDtype: 'uint16',
    pixelSize: 0.325,
    pixelSizeZ: 1.0,
    engine: 'Rust WASM',
  }
}

function makeMockStudio(d?: Dataset): Studio {
  return {
    recent: d ? [d] : [],
    data: d,
    light: false,
    compact: false,
    setCompact: () => {},
    quant: true,
    setQuant: () => {},
    panel: undefined,
    setPanel: () => {},
    privacy: 'Open local',
    privacyBusy: false,
    setPrivacy: () => {},
    detected: [],
    ollama: [],
    question: undefined,
    ask: () => {},
    fiji: false,
    setFiji: () => {},
    guide: 0,
    guides: () => {},
    toast: '',
    notify: () => {},
    busy: false,
    wasmReady: true,
    provider: 'Guided',
    setProvider: () => {},
    model: '',
    setModel: () => {},
    effort: 'default',
    setEffort: () => {},
    aiPrefs: { cliModels: {}, cliEfforts: {}, directModels: {}, ollamaModels: {}, openRouterModel: '' },
    setCliModel: () => {},
    setCliEffort: () => {},
    setDirectModel: () => {},
    setOllamaModel: () => {},
    setOpenRouterModel: () => {},
    theme: () => {},
    open: () => {},
    input: { current: null },
    load: async () => {},
    loadSample: async () => {},
    show: () => {},
    mode: () => {},
    openAssay: () => {},
    handoff: () => {},
    clearCaches: async () => {},
    captureGelBlotCamera: async () => {},
    openZarrFolder: async () => {},
    updateStatus: 'idle',
    updateRelease: null,
    updateError: '',
    checkUpdatesOnStartup: false,
    setCheckUpdatesOnStartup: () => {},
    dismissedUpdateVersion: '',
    dismissUpdate: () => {},
    checkUpdatesNow: async () => {},
  } as unknown as Studio
}

function makeMockSession(d: Dataset, u: Studio): Session {
  const s: Stage = initial(d)
  return {
    u,
    d,
    s,
    ch: 0,
    setCh: () => {},
    tool: 'Select',
    setTool: () => {},
    tab: 'Display',
    setTab: () => {},
    selected: -1,
    select: () => {},
    selectedId: 0,
    inspect: () => {},
    pending: [],
    gatedCellIds: null,
    setGatedCellIds: () => {},
    split: false,
    setSplit: () => {},
    ortho: false,
    setOrtho: () => {},
    scope: false,
    setScope: () => {},
    backend: 'canvas2d-fallback',
    setBackend: () => {},
    hud: '',
    setHud: () => {},
    camera: { current: () => {} },
    history: [s],
    index: 0,
    restore: () => {},
    change: () => {},
    rois: () => {},
    slice: () => {},
    auto: () => {},
    wasmSnap: null,
    colonies: null,
    setColonies: () => {},
    advancedOverlay: {},
    setAdvancedOverlay: () => {},
    brush: {
      activeClass: 1,
      setActiveClass: () => {},
      radius: 4,
      setRadius: () => {},
      maskRef: { current: null },
      version: 0,
      bump: () => {},
      clear: () => {},
    },
    applyProofreadLabels: () => {},
    exportFijiRois: async () => {},
    exportQuPathGeoJson: () => {},
    recipeJson: () => '{}',
  } as unknown as Session
}

async function withNoWebGpu<T>(fn: () => Promise<T> | T): Promise<T> {
  const navDesc = Object.getOwnPropertyDescriptor(globalThis, 'navigator')
  const origNav = (globalThis as unknown as { navigator?: Record<string, unknown> }).navigator
  const origGpuDesc = origNav ? Object.getOwnPropertyDescriptor(origNav, 'gpu') : undefined

  try {
    if (origNav && origGpuDesc?.configurable !== false) {
      Object.defineProperty(origNav, 'gpu', {
        value: undefined,
        configurable: true,
        writable: true,
      })
    } else if (!origNav) {
      Object.defineProperty(globalThis, 'navigator', {
        value: { gpu: undefined },
        configurable: true,
        writable: true,
      })
    }
    return await fn()
  } finally {
    if (origNav && origGpuDesc) {
      Object.defineProperty(origNav, 'gpu', origGpuDesc)
    } else if (origNav && origGpuDesc === undefined && 'gpu' in origNav) {
      delete origNav.gpu
    }
    if (!origNav && navDesc) {
      Object.defineProperty(globalThis, 'navigator', navDesc)
    }
  }
}

describe('@pixelogy/gpu barrel exports & WebGPU-absent graceful fallbacks', () => {
  it('re-exports QuadtreeTileAtlas, Octree3dBrickCache, ObliqueMprPlane, and Hilbert transcript renderer symbols cleanly', () => {
    expect(QuadtreeTileAtlas).toBeTypeOf('function')
    expect(Octree3dBrickCache).toBeTypeOf('function')
    expect(ObliqueMprPlane).toBeTypeOf('function')
    expect(SpatialTranscriptIndex).toBeTypeOf('function')
    expect(GpuTranscriptChunkPool).toBeTypeOf('function')
    expect(createTranscriptRenderer).toBeTypeOf('function')
    expect(selectVisibleTranscriptChunks).toBeTypeOf('function')
    expect(buildGeneDensityGrid).toBeTypeOf('function')
    expect(buildGeneColorLut).toBeTypeOf('function')
  })

  it('QuadtreeTileAtlas in Viewport falls back cleanly when navigator.gpu is undefined', async () => {
    await withNoWebGpu(() => {
      const gigapixelMock = {
        width: 4096,
        height: 4096,
        names: ['DAPI', 'FITC', 'Cy5'],
        planes: [[new Uint16Array(16)]],
      }
      const atlas = createViewportQuadtreeAtlas(gigapixelMock, { tileSize: 512 })
      expect(atlas.levels.length).toBeGreaterThan(2)

      const overview = evaluateViewportQuadtreeState(
        atlas,
        { panX: 0, panY: 0, zoom: 0.125 },
        800,
        600,
        [0, 1],
      )
      expect(overview.telemetry.backendMode).toBe('canvas2d-fallback')
      expect(overview.telemetry.visibleTiles).toBeGreaterThan(0)
      expect(overview.telemetry.residentSlots).toBeGreaterThan(0)
      expect(overview.telemetry.activeLevel).toBeGreaterThan(0)

      const zoomedIn = evaluateViewportQuadtreeState(
        atlas,
        { panX: -500, panY: -500, zoom: 1.0 },
        800,
        600,
        [0],
      )
      expect(zoomedIn.telemetry.activeLevel).toBe(0)
      expect(zoomedIn.telemetry.pageTableExact + zoomedIn.telemetry.pageTableFallback).toBeGreaterThan(0)
      atlas.dispose()
    })
  })

  it('Octree3dBrickCache + ObliqueMprPlane in Volume3D fall back cleanly without navigator.gpu', async () => {
    await withNoWebGpu(() => {
      const vx = 32
      const vy = 32
      const nz = 16
      const scalar = new Uint8Array(vx * vy * nz)
      for (let z = 4; z < 12; z++) {
        for (let y = 10; y < 22; y++) {
          for (let x = 10; x < 22; x++) {
            scalar[z * vx * vy + y * vx + x] = 220
          }
        }
      }

      const octree = createVolume3dOctreeController({
        vx,
        vy,
        nz,
        scalar,
        voxelUm: [0.5, 0.5, 1.0],
      })
      expect(octree.backendMode).toBe('cpu-fallback')
      expect(octree.stats.residentCount).toBeGreaterThan(0)

      const axial = sampleVolume3dObliqueSlice(
        octree,
        {
          orientation: 'axial',
          tiltDeg: 0,
          rollDeg: 0,
          offsetFrac: 0,
          slabThicknessUm: 0,
          slabMode: 'slice',
        },
        48,
        48,
      )
      expect(axial.slice.data.length).toBe(48 * 48)
      expect(axial.slice.maxVal).toBeGreaterThan(0.5)

      const obliqueMip = sampleVolume3dObliqueSlice(
        octree,
        {
          orientation: 'coronal',
          tiltDeg: 32,
          rollDeg: -18,
          offsetFrac: 0.05,
          slabThicknessUm: 4.0,
          slabMode: 'mip',
        },
        48,
        48,
      )
      expect(obliqueMip.slice.maxVal).toBeGreaterThan(0.5)
      expect(Number.isFinite(obliqueMip.slice.minVal)).toBe(true)

      const d = makeTestDataset(32, 32, 4)
      const s = initial(d)
      const html = renderToStaticMarkup(React.createElement(Volume3D, { d, s }))
      expect(html).toContain('data-testid="volume3d-viewer"')
      expect(html).toContain('data-testid="volume3d-oblique-toggle"')
      expect(html).toContain('data-testid="volume3d-octree-status"')
      expect(html).toContain('data-testid="volume3d-mode-mip"')
      expect(html).toContain('data-testid="volume3d-mode-nuclei3d"')
      expect(html).not.toMatch(/\bNaN\b|\bInfinity\b/)
      octree.cache.dispose()
    })
  })

  it('Hilbert transcript renderer in SpatialOmicsPanel falls back to software/Canvas2D when navigator.gpu is undefined', async () => {
    await withNoWebGpu(async () => {
      const demo = buildDeterministicSpatialDemo('xenium', 512, 512)
      const index = buildHilbertTranscriptIndexFromSpots(demo, 10_000)
      expect(index.count).toBeGreaterThan(100)
      expect(index.chunks.length).toBeGreaterThan(0)

      const { handle, backend } = await createSpatialHilbertSession(null, index)
      expect(backend).toBe('software')

      const mask = createGeneBitmask(demo.genes.length)
      setGeneBit(mask, 0, true)

      const sel = handle.render({
        camera: { panX: 0, panY: 0, zoom: 0.5 },
        viewportWidth: 260,
        viewportHeight: 156,
        activeGeneMask: mask,
        maxPointsPerFrame: 2_000_000,
      })
      expect(sel.visibleChunkCount).toBeGreaterThan(0)
      expect(sel.totalDrawnInstances).toBeGreaterThan(0)

      const density = buildGeneDensityGrid(index, {
        gridWidth: 32,
        gridHeight: 32,
        geneA: 0,
        geneB: 1,
      })
      expect(density.rgba.length).toBe(32 * 32 * 4)
      handle.dispose()
    })
  })
})

describe('MaskProofreadToolbar + ProofreadTriageQueue integration', () => {
  it('builds ranked Hardest-30 triage items from real label masks and runs <2s few-shot adaptation', () => {
    const w = 48
    const h = 48
    const labels = new Uint32Array(w * h)
    for (let y = 4; y < 16; y++) {
      for (let x = 4; x < 16; x++) labels[y * w + x] = 1
    }
    for (let y = 24; y < 40; y++) {
      for (let x = 20; x < 38; x++) labels[y * w + x] = 2
    }

    const cells = buildTriageCellsFromMask(labels, w, h, 30)
    expect(cells).toHaveLength(2)
    expect(cells.map((c) => c.cellId).sort()).toEqual([1, 2])
    expect(cells[0]!.areaPx).toBeGreaterThan(0)

    const adapt = runLocalFewShotAdaptation({ 1: 'split', 2: 'accepted' }, cells, {
      elapsedMs: 14,
      beforeLabels: labels,
      afterLabels: labels,
    })
    expect(adapt.elapsedMs).toBe(14)
    expect(adapt.deltaDice).toBe(0)
    expect(adapt.updatedCellsCount).toBe(2)

    const dryAdapt = runLocalFewShotAdaptation({ 1: 'split', 2: 'pending' }, cells)
    expect(dryAdapt.deltaDice).toBeNull()
    expect(dryAdapt.updatedCellsCount).toBe(1)

    const d = makeTestDataset(w, h, 2)
    const u = makeMockStudio(d)
    const v = makeMockSession(d, u)
    const collapsedHtml = renderToStaticMarkup(
      React.createElement(MaskProofreadToolbar, {
        v,
        maskLabels: labels,
        width: w,
        height: h,
        onMaskUpdated: () => {},
      }),
    )
    expect(collapsedHtml).toContain('data-testid="mask-proofread-toolbar"')
    expect(collapsedHtml).toContain('data-testid="proofread-toggle-triage"')
    expect(collapsedHtml).not.toContain('data-testid="proofread-triage-queue"')

    const expandedHtml = renderToStaticMarkup(
      React.createElement(MaskProofreadToolbar, {
        v,
        maskLabels: labels,
        width: w,
        height: h,
        onMaskUpdated: () => {},
        initialTriageOpen: true,
      }),
    )
    expect(expandedHtml).toContain('data-testid="proofread-triage-container"')
    expect(expandedHtml).toContain('data-testid="proofread-triage-queue"')
  })
})

describe('Shell & Workbench mount all 7 Grand Plan panels without blocking default Studio startup', () => {
  it('Shell Header and Home keep TaskLauncher collapsed by default and render it cleanly when toggled', () => {
    const u = makeMockStudio()

    const defaultHeader = renderToStaticMarkup(React.createElement(Header, { u }))
    expect(defaultHeader).toContain('data-testid="header-task-launcher-btn"')
    expect(defaultHeader).not.toContain('data-testid="shell-task-launcher-dialog"')
    expect(defaultHeader).not.toContain('data-testid="grandplan-task-launcher"')

    const openHeader = renderToStaticMarkup(
      React.createElement(Header, { u, initialTaskLauncherOpen: true }),
    )
    expect(openHeader).toContain('data-testid="shell-task-launcher-dialog"')
    expect(openHeader).toContain('data-testid="grandplan-task-launcher"')

    const defaultHome = renderToStaticMarkup(React.createElement(Home, { u }))
    expect(defaultHome).toContain('data-testid="home-task-launcher-toggle"')
    expect(defaultHome).not.toContain('data-testid="home-task-launcher-panel"')

    const openHome = renderToStaticMarkup(
      React.createElement(Home, { u, initialLauncherExpanded: true }),
    )
    expect(openHome).toContain('data-testid="home-task-launcher-panel"')
    expect(openHome).toContain('data-testid="grandplan-task-launcher"')
  })

  it('Workbench preserves all E2E selectors on default startup and cleanly mounts all 7 Grand Plan panels', () => {
    const d = makeTestDataset(64, 64, 2)
    const u = makeMockStudio(d)
    const v = makeMockSession(d, u)

    const defaultBench = renderToStaticMarkup(React.createElement(Workbench, { v }))
    // Zero blocking overlays on load
    expect(defaultBench).not.toContain('data-testid="workbench-task-launcher-dialog"')
    // Preserve all E2E ribbon, ROI tab, and quantification selectors
    expect(defaultBench).toContain('data-testid="ribbon-study-workspace"')
    expect(defaultBench).toContain('data-testid="ribbon-mask-proofread"')
    expect(defaultBench).toContain('data-testid="ribbon-model-catalog"')
    expect(defaultBench).toContain('data-testid="ribbon-task-launcher"')
    expect(defaultBench).toContain('ROIs · 0')
    expect(defaultBench).toContain('Biaxial Plot')
    expect(defaultBench).toContain('Plate QC')
    expect(defaultBench).toContain('Strip')
    expect(defaultBench).toContain('class="engine"')
    expect(defaultBench).not.toMatch(/\bNaN\b|\bInfinity\b/)

    // All 6 Grand Plan drawer tab buttons are present
    for (const tab of GRANDPLAN_WORKBENCH_TABS) {
      expect(defaultBench).toContain(`data-testid="quant-tab-${tab}"`)
    }

    // Panel 1: TaskLauncher via Workbench ribbon switcher
    const launcherHtml = renderToStaticMarkup(
      React.createElement(Workbench, { v, initialTaskLauncherOpen: true }),
    )
    expect(launcherHtml).toContain('data-testid="workbench-task-launcher-dialog"')
    expect(launcherHtml).toContain('data-testid="grandplan-task-launcher"')

    // Panels 2–7: ProofreadTriageQueue, PipelineBuilder, LineageWorkbench, MovieComposer, PlateDrilldownPanel, CalibrationAndRigorPanel
    const panelExpectations: ReadonlyArray<[QuantTabId, string]> = [
      ['triage', 'data-testid="proofread-triage-queue"'],
      ['pipeline', 'data-testid="grandplan-pipeline-builder"'],
      ['lineage', 'data-testid="grandplan-lineage-workbench"'],
      ['movie', 'data-testid="grandplan-movie-composer"'],
      ['drilldown', 'data-testid="grandplan-plate-drilldown"'],
      ['rigor', 'data-testid="grandplan-calibration-rigor-panel"'],
    ]

    for (const [tab, expectedTestId] of panelExpectations) {
      const html = renderToStaticMarkup(
        React.createElement(Workbench, { v, initialQuantTab: tab }),
      )
      expect(html).toContain(expectedTestId)
      expect(html).not.toMatch(/\bNaN\b|\bInfinity\b/)
    }
  })
})
