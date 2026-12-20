import { describe, expect, it } from 'vitest'
import { allStudioModes, extraModes, modes } from './model'
import {
  RUO_NOTICE_TEXT,
  STUDIO_ASSAYS,
  activeTimeStackF32,
  assaysForMode,
  buildDemoArenaStack,
  buildDemoDendriteMask,
  buildDemoFlimData,
  buildDemoFrapTraces,
  buildDemoMicroCtVolume,
  buildDemoSmlmCoords,
  buildStereologyFrames,
  defaultArenaZones,
  resolveAssayForMode,
} from './v2-assays'

describe('V2 8-Mode Studio Assay Registry', () => {
  it('defines all 8 official Studio Modes with non-empty assay sub-pickers and inline Quick Guides', () => {
    expect(modes).toHaveLength(5)
    expect(extraModes).toHaveLength(3)
    expect(allStudioModes).toHaveLength(8)

    for (const mode of allStudioModes) {
      const assays = assaysForMode(mode)
      expect(assays.length).toBeGreaterThanOrEqual(3)
      for (const a of assays) {
        expect(a.quickGuide.trim().length).toBeGreaterThan(15)
        expect(resolveAssayForMode(mode, a.id).id).toBe(a.id)
      }
      // Fallback to mode's default assay when subMode belongs to another mode
      expect(resolveAssayForMode(mode, 'nonexistent_assay').id).toBe(assays[0]!.id)
    }
  })

  it('enforces mandatory RUO flags on FISH, Kirby-Bauer, all Mode 4 Pathology assays, IVIS, and Micro-CT', () => {
    expect(RUO_NOTICE_TEXT).toMatch(/Research Use Only/i)
    expect(RUO_NOTICE_TEXT).not.toContain('—')
    const byId = new Map(STUDIO_ASSAYS.map((a) => [a.id, a]))
    expect(byId.get('fish')?.ruo).toBe(true)
    expect(byId.get('kirby')?.ruo).toBe(true)
    expect(byId.get('ivis')?.ruo).toBe(true)
    expect(byId.get('microct')?.ruo).toBe(true)
    for (const patho of assaysForMode(modes[3])) {
      expect(patho.ruo).toBe(true)
    }
    const onnx = byId.get('onnx')!
    for (const family of ['InstanSeg', 'Spotiflow', 'StarDist', 'CAREamics', 'PanSeg', 'nnU-Net', 'SAM 2', 'CellSeg3D', 'Trackastra']) {
      expect(onnx.quickGuide).toContain(family)
    }
  })

  it('marks activeTimeStackF32 as isDemo when repurposing 3D Z-slices or a single frame', () => {
    const zPlanes = Array.from({ length: 6 }, () => [new Uint16Array(16 * 16)])
    const zStack = activeTimeStackF32(
      {
        name: 'zstack.tif',
        mode: modes[1],
        width: 16,
        height: 16,
        names: ['Ch1'],
        planes: zPlanes,
        ceiling: 65535,
        sourceDtype: 'u16',
        engine: 'test',
      },
      0,
      0,
    )
    expect(zStack.isDemo).toBe(true)
    expect(zStack.demoReason).toBe('z_slices')
    expect(zStack.frameCount).toBe(6)
  })

  it('produces deterministic numeric demo datasets with finite bounds', () => {
    const frap1 = buildDemoFrapTraces()
    const frap2 = buildDemoFrapTraces()
    expect(frap1).toEqual(frap2)
    expect(frap1.timeS).toHaveLength(40)

    const flim = buildDemoFlimData()
    expect(flim.decayStack).toHaveLength(flim.width * flim.height * flim.timeBins)

    const smlm = buildDemoSmlmCoords()
    expect(smlm.xNm.length).toBeGreaterThan(200)

    const arena = buildDemoArenaStack(32, 32, 12)
    expect(arena.frames).toHaveLength(32 * 32 * 12)
    expect(defaultArenaZones(128, 128)).toHaveLength(2)

    const frames = buildStereologyFrames(200, 200, 3, 3)
    expect(frames).toHaveLength(9)

    const ct = buildDemoMicroCtVolume()
    expect(ct.volumeHu).toHaveLength(ct.width * ct.height * ct.depth)

    const dendrite = buildDemoDendriteMask()
    expect(dendrite.mask).toHaveLength(dendrite.width * dendrite.height)
  })
})
