import { test, expect, type Page } from '@playwright/test'
import fs from 'node:fs'
import path from 'node:path'

const SHOT_DIR = process.env.PIXELOGY_BRAIN_SHOT_DIR || ''
async function maybeShot(page: Page, name: string) {
  if (!SHOT_DIR) return
  fs.mkdirSync(SHOT_DIR, { recursive: true })
  await page.screenshot({ path: path.join(SHOT_DIR, name), animations: 'disabled' })
}

const ALL_8_MODES = [
  'Blot & Gel',
  'Fluorescence & 3D',
  'Spatial IF & AI',
  'Histology & Pathology',
  'Microbiology & Plates',
  'Live, Kinetics & Behavior',
  'Morphology, EM & Bioeng',
  'Preclinical 3D & Integrity',
] as const

const click = (p: Page, name: string) => p.getByRole('button', { name, exact: true }).first().click()
const issues = new Map<Page, string[]>()

test.beforeEach(async ({ page }) => {
  issues.set(page, [])
  page.on('pageerror', (e) => issues.get(page)?.push(`pageerror: ${e.message}`))
  page.on('console', (msg) => {
    if (msg.type() === 'error') issues.get(page)?.push(`console.error: ${msg.text()}`)
  })
  await page.goto('/')
})

test.afterEach(({ page }) => {
  expect(issues.get(page)).toEqual([])
})

test('all 8 Studio Modes + Cmd+K Command Palette + Inline Quick Guides', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 })
  await click(page, 'Western Blot Dilution')
  await expect(page.locator('.engine')).toContainText(/webgpu|webgl2|canvas2d/)

  for (const modeName of ALL_8_MODES) {
    await page.locator('nav').getByRole('button', { name: modeName, exact: true }).click()
    await expect(page.locator('.mode-switch')).toContainText(modeName)
    await click(page, 'Analysis')
    await expect(page.getByTestId('assay-sub-picker')).toBeVisible()
    await expect(page.getByTestId('assay-quick-guide')).toBeVisible()
  }

  // Cmd+K Command Palette deep-jumps directly into a V2 assay
  await page.keyboard.press('Control+k')
  const dlg = page.getByRole('dialog', { name: 'Commands' })
  await expect(dlg).toBeVisible()
  await dlg.locator('input').fill('Manuscript')
  await dlg.locator('.results button', { hasText: 'Manuscript Scanner' }).first().click()
  await expect(page.getByTestId('manuscript-scanner-panel')).toBeVisible()
})

test('Mode 1 (EMSA) & Mode 2 (RL Deconv, 3D Objects, FRAP, FISH RUO, FLIM, SMLM) execute real WASM', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 900 })
  // Mode 1: EMSA Kd fit
  await click(page, 'Western Blot Dilution')
  await click(page, 'Analysis')
  await page.getByRole('tab', { name: 'EMSA' }).click()
  await page.getByRole('button', { name: /Run EMSA Kd Fit/i }).click()
  await expect(page.getByTestId('emsa-panel')).toContainText('Kd (nM)')
  await expect(page.locator('[aria-label="EMSA Hill binding curve"]')).toBeVisible()

  // Mode 2: RL Deconvolution, FRAP, FISH (RUO), FLIM, SMLM
  await click(page, 'Home')
  await click(page, 'Confocal 4-Ch 3D Z-Stack')
  await click(page, 'Analysis')

  await page.getByRole('tab', { name: 'Deconv' }).click()
  await page.getByLabel('PSF model').selectOption('gaussian2d')
  await page.getByRole('button', { name: /Run RL Deconvolution/i }).click()
  await expect(page.getByTestId('deconv-panel')).toContainText('Sharpening')
  await expect(page.getByTestId('deconv-panel')).toContainText('Flux Err')

  await page.getByRole('tab', { name: 'FRAP' }).click()
  await page.getByRole('button', { name: /Run FRAP Recovery Fit/i }).click()
  await expect(page.getByTestId('frap-panel')).toContainText('Mobile Mf')
  await expect(page.getByTestId('frap-panel')).toContainText('t½ (s)')
  await expect(page.locator('[aria-label="FRAP recovery curve"]')).toBeVisible()

  await page.getByRole('tab', { name: /FISH/ }).click()
  await expect(page.getByTestId('ruo-banner')).toContainText('Research Use Only')
  await page.getByRole('button', { name: /Run RNAscope \/ FISH/i }).click()
  await expect(page.getByTestId('fish-panel')).toContainText('RNAscope H')

  await page.getByRole('tab', { name: 'FLIM' }).click()
  await page.getByRole('button', { name: /Run FLIM Phasor/i }).click()
  await expect(page.locator('[aria-label="FLIM universal semicircle phasor plot"]')).toBeVisible()

  await page.getByRole('tab', { name: 'SMLM' }).click()
  await page.getByRole('button', { name: /Run DBSCAN & FRC/i }).click()
  await expect(page.getByTestId('smlm-panel')).toContainText('FRC Res (nm)')
})

test('Mode 3: Interactive Brush Pixel Classifier (real WASM RF + overlay + JSON) & Local ONNX Catalog', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 900 })
  await click(page, '12-Plex Spatial Tissue')
  await expect(page.locator('.engine')).toContainText(/webgpu|webgl2|canvas2d/)
  await click(page, 'Analysis')
  await page.getByRole('tab', { name: 'Brush RF' }).click()
  await expect(page.getByTestId('pixel-classifier-panel')).toBeVisible()

  // Paint Class 1 & Class 2 directly on the interactive viewport canvas
  const box = (await page.locator('.viewport').boundingBox())!
  await page.getByRole('button', { name: /C1/ }).click()
  await page.mouse.move(box.x + box.width * 0.28, box.y + box.height * 0.35)
  await page.mouse.down()
  await page.mouse.move(box.x + box.width * 0.36, box.y + box.height * 0.38, { steps: 6 })
  await page.mouse.up()

  await page.getByRole('button', { name: /C2/ }).click()
  await page.mouse.move(box.x + box.width * 0.55, box.y + box.height * 0.52)
  await page.mouse.down()
  await page.mouse.move(box.x + box.width * 0.63, box.y + box.height * 0.56, { steps: 6 })
  await page.mouse.up()

  await expect(page.locator('.science-layer')).toHaveAttribute('data-brush-pixels', /[1-9]\d*/)

  // Train & Predict in real Rust WASM
  await page.getByRole('button', { name: /Train & Predict \(WASM\)/i }).click()
  await expect(page.getByTestId('pixel-classifier-panel')).toContainText('OOB Accuracy', { timeout: 15000 })
  await expect(page.getByTestId('pixel-classifier-panel')).toContainText('Top Feature Importances')
  await expect(page.locator('.science-layer')).toHaveAttribute('data-classifier-classes', /[2-4]/)
  await maybeShot(page, 'v2-mode3-brush-classifier.png')

  // Probability overlay toggle + JSON model export
  await click(page, 'Probability P(c)')
  const [dl] = await Promise.all([
    page.waitForEvent('download'),
    page.getByRole('button', { name: /Export Model JSON/i }).click(),
  ])
  expect(dl.suggestedFilename()).toBe('pixelogy-rf-classifier.json')

  // Local ONNX Manager panel (14 commercial-safe templates, Tier A/B filters, runtime pills, recipes)
  await page.getByRole('tab', { name: 'ONNX AI' }).click()
  const onnx = page.getByTestId('onnx-models-panel')
  await expect(onnx).toContainText('0 Bundled Weights')
  await expect(onnx.getByTestId('onnx-runtime-status')).toContainText('tract-onnx')
  await expect(onnx.getByTestId('onnx-filter-all')).toContainText('All (14)')
  await expect(onnx.getByTestId('onnx-filter-tier-a')).toContainText('Tier A: tract-onnx (9)')
  await expect(onnx.getByTestId('onnx-filter-tier-b')).toContainText('Tier B: GPU / 3D ORT (5)')
  await expect(onnx).toContainText('InstanSeg 2D Brightfield Nuclei')
  await expect(onnx).toContainText('Spotiflow 2D Synthetic Complex Puncta')
  await expect(onnx).toContainText('StarDist 2D Versatile Fluorescence')
  await expect(onnx).toContainText('CAREamics N2V2 2D Denoising')
  await expect(onnx).toContainText('Meta SAM 2 Hiera-Tiny Interactive')
  await expect(onnx).toContainText('Apache-2.0')
  await expect(onnx).toContainText('BSD-3-Clause')
  await expect(onnx).toContainText('MIT')
  await expect(onnx).toContainText('SHA-256')

  // Verify Tier A vs Tier B filter pills & Export .onnx Recipe toggle
  await onnx.getByTestId('onnx-filter-tier-a').click()
  await expect(onnx.locator('[data-testid^="onnx-model-card-"]')).toHaveCount(9)
  await onnx.getByTestId('onnx-filter-tier-b').click()
  await expect(onnx.locator('[data-testid^="onnx-model-card-"]')).toHaveCount(5)
  await expect(onnx).toContainText('Meta SAM 2 Hiera-Tiny Interactive')
  await onnx.getByTestId('onnx-filter-all').click()
  await expect(onnx.locator('[data-testid^="onnx-model-card-"]')).toHaveCount(14)

  const firstCard = onnx.getByTestId('onnx-model-card-instanseg-2d-brightfield-nuclei-onnx')
  await firstCard.getByRole('button', { name: /Export \.onnx Recipe/i }).click()
  await expect(firstCard).toContainText('scripts/export_byo_onnx.py')

  // Zero em-dashes and zero horizontal overflow on ONNX AI panel (Dark Studio & Light Print at 1440x900 & 1280x720)
  const panelText = await onnx.innerText()
  expect(panelText).not.toContain('—')
  for (const [w, h] of [
    [1440, 900],
    [1280, 720],
  ] as const) {
    await page.setViewportSize({ width: w, height: h })
    for (let t = 0; t < 2; t++) {
      const overflow = await page.evaluate(() => {
        const aside = document.querySelector('aside')
        return {
          doc: Math.max(0, document.documentElement.scrollWidth - document.documentElement.clientWidth),
          aside: aside ? Math.max(0, aside.scrollWidth - aside.clientWidth) : 0,
        }
      })
      expect(overflow, `ONNX AI panel overflow at ${w}x${h} theme=${t}`).toEqual({ doc: 0, aside: 0 })
      await page.getByRole('button', { name: /Dark Studio|Light Print/ }).click()
    }
  }
  await page.setViewportSize({ width: 1440, height: 900 })
})

test('Mode 4: Pathology IHC (RUO), 5 Brightfield Stains, and Live Stereology Grid Overlay', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.locator('nav').getByRole('button', { name: 'Histology & Pathology' }).click()
  await expect(page.locator('.engine')).toContainText(/webgpu|webgl2|canvas2d/)
  await click(page, 'Analysis')
  await expect(page.getByTestId('ruo-banner')).toContainText('Research Use Only')

  // IHC Scoring (Ki-67 + HER2)
  await page.getByRole('tab', { name: /IHC/ }).click()
  await page.getByRole('button', { name: /Run KI67 Scoring/i }).click()
  await expect(page.getByTestId('ihc-scoring-panel')).toContainText('H-Score', { timeout: 15000 })
  await click(page, 'HER2')
  await page.getByRole('button', { name: /Run HER2 Scoring/i }).click()
  await expect(page.getByTestId('ihc-scoring-panel')).toContainText('HER2 Score', { timeout: 15000 })

  // 5 Brightfield Stains
  await page.getByRole('tab', { name: /5 Stains/ }).click()
  await page.getByRole('button', { name: /Quantify Brightfield Stain/i }).click()
  await expect(page.getByTestId('brightfield-stains-panel')).toContainText('Positive %', { timeout: 15000 })

  // Unbiased Stereology + Live Viewport Grid Overlay (Cavalieri & Fractionator)
  await page.getByRole('tab', { name: /Stereology/ }).click()
  await expect(page.locator('.science-layer')).toHaveAttribute('data-stereology-mode', 'cavalieri')
  await page.getByRole('button', { name: /Run Unbiased Stereology/i }).click()
  await expect(page.getByTestId('stereology-panel')).toContainText('Gundersen CE', { timeout: 15000 })

  await click(page, 'Fractionator')
  await expect(page.locator('.science-layer')).toHaveAttribute('data-stereology-mode', 'fractionator')
  await page.getByRole('button', { name: /Run Unbiased Stereology/i }).click()
  await expect(page.getByTestId('stereology-panel')).toContainText('Est. Total N')
  await maybeShot(page, 'v2-mode4-stereology-ruo.png')
})

test('Mode 5 (Kirby-Bauer, ELISPOT), Mode 6 (Arena Zone Overlay + Beat), Mode 7 (Frangi + TEM/SEM)', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 900 })
  // Mode 5
  await page.locator('nav').getByRole('button', { name: 'Microbiology & Plates' }).click()
  await expect(page.locator('.engine')).toContainText(/webgpu|webgl2|canvas2d/)
  await click(page, 'Analysis')
  await page.getByRole('tab', { name: 'Kirby' }).click()
  await page.getByRole('button', { name: /Run Kirby–Bauer/i }).click()
  await expect(page.getByTestId('kirby-bauer-panel')).toContainText('Disks')

  await page.getByRole('tab', { name: 'ELISPOT' }).click()
  await page.getByRole('button', { name: /Run ELISPOT/i }).click()
  await expect(page.getByTestId('elispot-panel')).toContainText('SFU / 10⁶')

  // Mode 6: Arena Behavior Zone Polygon Overlay + Occupancy Heatmap + Beat Kinetics
  await page.locator('nav').getByRole('button', { name: 'Live, Kinetics & Behavior' }).click()
  await expect(page.locator('.engine')).toContainText(/webgpu|webgl2|canvas2d/)
  await click(page, 'Analysis')
  await page.getByRole('tab', { name: 'Arena' }).click()
  await expect(page.locator('.science-layer')).toHaveAttribute('data-arena-zones', '2')
  await page.getByRole('button', { name: 'Zone', exact: true }).click()
  await expect(page.locator('.science-layer')).toHaveAttribute('data-arena-zones', '3')
  await page.getByRole('button', { name: /Run Arena Behavior/i }).click()
  await expect(page.getByTestId('arena-behavior-panel')).toContainText('Distance (cm)', { timeout: 15000 })
  await expect(page.getByTestId('arena-behavior-panel')).toContainText('Freezing %')

  await page.getByRole('tab', { name: 'Beat BPM' }).click()
  await page.getByRole('button', { name: /Run Beat & Contraction/i }).click()
  await expect(page.getByTestId('beat-panel')).toContainText('Beat Rate')

  // Mode 7: Frangi Vesselness + TEM/SEM Suite
  await page.locator('nav').getByRole('button', { name: 'Morphology, EM & Bioeng' }).click()
  await expect(page.locator('.engine')).toContainText(/webgpu|webgl2|canvas2d/)
  await click(page, 'Analysis')
  await page.getByRole('tab', { name: 'Vesselness' }).click()
  await page.getByRole('button', { name: /Run Frangi Vesselness/i }).click()
  await expect(page.getByTestId('vesselness-panel')).toContainText('Max Response', { timeout: 15000 })

  await page.getByRole('tab', { name: 'TEM/SEM' }).click()
  await page.getByRole('button', { name: /Run TEM \/ SEM Analysis/i }).click()
  await expect(page.getByTestId('em-suite-panel')).toContainText('Particles', { timeout: 15000 })
})

test('Mode 8: Local Manuscript Integrity Scanner (Rot90 + Blot Splice), IVIS (RUO) & Micro-CT (RUO)', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.locator('nav').getByRole('button', { name: 'Preclinical 3D & Integrity' }).click()
  await expect(page.locator('.engine')).toContainText(/webgpu|webgl2|canvas2d/)
  await click(page, 'Analysis')

  // 1. Local Manuscript Integrity Scanner
  const scanner = page.getByTestId('manuscript-scanner-panel')
  await expect(scanner).toBeVisible()
  await expect(page.getByTestId('local-privacy-badge')).toContainText('100% Local')
  await page.getByRole('button', { name: 'Demo Audit Set' }).click()
  await expect(page.getByTestId('manuscript-verdict')).toContainText('Flagged', { timeout: 20000 })
  await expect(page.getByTestId('manuscript-match-card').first()).toContainText('Rot90')
  await expect(page.getByTestId('manuscript-match-card').first()).toContainText(/NCC 0\.9\d|NCC 1\.00/)
  await expect(page.getByTestId('manuscript-seam-card').first()).toContainText(/splice @/i)
  await maybeShot(page, 'v2-mode8-manuscript-scanner.png')

  // 2. IVIS Bioluminescence / Fluorescence Flux (RUO)
  await page.getByRole('tab', { name: /IVIS/ }).click()
  await expect(page.getByTestId('ruo-banner')).toContainText('Research Use Only')
  await page.getByRole('button', { name: /Run IVIS Photon Flux/i }).click()
  await expect(page.getByTestId('ivis-flux-panel')).toContainText('Total Flux (p/s)')
  await expect(page.getByTestId('ivis-flux-panel')).toContainText('Avg Radiance')

  // 3. Micro-CT Bone Morphometry & 3D Tumor Volume (RUO)
  await page.getByRole('tab', { name: /Micro-CT/ }).click()
  await expect(page.getByTestId('ruo-banner')).toContainText('Research Use Only')
  await page.getByRole('button', { name: /Run Micro-CT Bone/i }).click()
  await expect(page.getByTestId('microct-panel')).toContainText('BV / TV', { timeout: 15000 })
  await expect(page.getByTestId('microct-panel')).toContainText('Tb.Th (µm)')

  await click(page, '3D Tumor / RECIST')
  await page.getByRole('button', { name: /Run 3D Tumor Volume/i }).click()
  await expect(page.getByTestId('microct-panel')).toContainText('RECIST 3D (mm)', { timeout: 15000 })
})

test('Mode 6 video file drop (.webm) uses video.ts frame sampler and routes to Live, Kinetics & Behavior', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 900 })
  const supported = await page.evaluate(async () => {
    if (typeof MediaRecorder === 'undefined') return false
    const canvas = document.createElement('canvas')
    canvas.width = 64
    canvas.height = 64
    const ctx = canvas.getContext('2d')!
    const stream = canvas.captureStream(15)
    const mime = MediaRecorder.isTypeSupported('video/webm;codecs=vp8')
      ? 'video/webm;codecs=vp8'
      : 'video/webm'
    const recorder = new MediaRecorder(stream, { mimeType: mime })
    const chunks: BlobPart[] = []
    recorder.ondataavailable = (ev) => {
      if (ev.data.size > 0) chunks.push(ev.data)
    }
    const done = new Promise<Blob>((resolve) => {
      recorder.onstop = () => resolve(new Blob(chunks, { type: 'video/webm' }))
    })
    recorder.start()
    for (let f = 0; f < 6; f++) {
      ctx.fillStyle = '#dcdcdc'
      ctx.fillRect(0, 0, 64, 64)
      ctx.fillStyle = '#18181b'
      ctx.beginPath()
      ctx.arc(16 + f * 6, 32, 7, 0, Math.PI * 2)
      ctx.fill()
      await new Promise((r) => setTimeout(r, 45))
    }
    recorder.stop()
    const blob = await done
    const dt = new DataTransfer()
    dt.items.add(new File([blob], 'open_field_arena.webm', { type: 'video/webm' }))
    window.dispatchEvent(new DragEvent('drop', { dataTransfer: dt }))
    return true
  })
  test.skip(!supported, 'MediaRecorder unavailable in test browser')
  await expect(page.locator('.filename')).toHaveText('open_field_arena.webm', { timeout: 15000 })
  await expect(page.locator('.mode-switch')).toContainText('Live, Kinetics & Behavior')
  await expect(page.locator('.engine')).toContainText(/Video Frame Sampler/)
})

for (const [width, height] of [
  [1280, 720],
  [1440, 900],
] as const) {
  test(`strict 0 px horizontal overflow across ALL 8 modes (Analysis tab) at ${width}x${height} in Dark & Light`, async ({
    page,
  }) => {
    await page.setViewportSize({ width, height })
    await click(page, 'Western Blot Dilution')
    for (const modeName of ALL_8_MODES) {
      await page.locator('nav').getByRole('button', { name: modeName, exact: true }).click()
      await expect(page.locator('.engine')).toContainText(/webgpu|webgl2|canvas2d/)
      await click(page, 'Analysis')
      await expect(page.getByTestId('assay-sub-picker')).toBeVisible()
      for (let t = 0; t < 2; t++) {
        const overflow = await page.evaluate(() => ({
          doc: document.documentElement.scrollWidth - document.documentElement.clientWidth,
          nav: (document.querySelector('nav')?.scrollWidth ?? 0) - (document.querySelector('nav')?.clientWidth ?? 0),
          center:
            (document.querySelector('.center')?.scrollWidth ?? 0) -
            (document.querySelector('.center')?.clientWidth ?? 0),
          aside:
            (document.querySelector('aside')?.scrollWidth ?? 0) -
            (document.querySelector('aside')?.clientWidth ?? 0),
          ribbon:
            (document.querySelector('.ribbon')?.scrollWidth ?? 0) -
            (document.querySelector('.ribbon')?.clientWidth ?? 0),
        }))
        expect(overflow, `${modeName} theme=${t}`).toEqual({
          doc: 0,
          nav: 0,
          center: 0,
          aside: 0,
          ribbon: 0,
        })
        await page.getByRole('button', { name: /Dark Studio|Light Print/ }).click()
      }
    }
  })
}
