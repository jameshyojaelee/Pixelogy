import fs from 'node:fs'
import path from 'node:path'
import { test, expect, type Page } from '@playwright/test'

const click = (p: Page, name: string) => p.getByRole('button', { name, exact: true }).first().click()
const issues = new Map<Page, string[]>()

function makeTinyGray16Tiff(w = 32, h = 32, baseVal = 1200): Buffer {
  // Minimal valid Little-Endian Classic TIFF: 16-bit grayscale, uncompressed, single strip
  const headerSize = 8
  const numEntries = 10
  const ifdOffset = headerSize
  const ifdSize = 2 + numEntries * 12 + 4
  const pixelOffset = ifdOffset + ifdSize
  const pixelBytes = w * h * 2
  const buf = Buffer.alloc(pixelOffset + pixelBytes)
  buf.write('II', 0, 'ascii')
  buf.writeUInt16LE(42, 2)
  buf.writeUInt32LE(ifdOffset, 4)
  buf.writeUInt16LE(numEntries, ifdOffset)
  const writeEntry = (idx: number, tag: number, type: number, count: number, value: number) => {
    const o = ifdOffset + 2 + idx * 12
    buf.writeUInt16LE(tag, o)
    buf.writeUInt16LE(type, o + 2)
    buf.writeUInt32LE(count, o + 4)
    if (type === 3 && count === 1) buf.writeUInt16LE(value, o + 8)
    else buf.writeUInt32LE(value, o + 8)
  }
  writeEntry(0, 256, 4, 1, w) // ImageWidth
  writeEntry(1, 257, 4, 1, h) // ImageLength
  writeEntry(2, 258, 3, 1, 16) // BitsPerSample
  writeEntry(3, 259, 3, 1, 1) // Compression = none
  writeEntry(4, 262, 3, 1, 1) // Photometric = BlackIsZero
  writeEntry(5, 273, 4, 1, pixelOffset) // StripOffsets
  writeEntry(6, 277, 3, 1, 1) // SamplesPerPixel
  writeEntry(7, 278, 4, 1, h) // RowsPerStrip
  writeEntry(8, 279, 4, 1, pixelBytes) // StripByteCounts
  writeEntry(9, 339, 3, 1, 1) // SampleFormat = uint
  buf.writeUInt32LE(0, ifdOffset + 2 + numEntries * 12)
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const dx = x - w / 2
      const dy = y - h / 2
      const v = Math.min(60000, Math.round(baseVal + (dx * dx + dy * dy < 64 ? 18000 : (x + y) * 20)))
      buf.writeUInt16LE(v, pixelOffset + (y * w + x) * 2)
    }
  }
  return buf
}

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

test('Polygon, Freehand, Wand ROIs, Boolean Union/Subtract, and Set Scale wizard', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 })
  await click(page, 'Confocal 4-Ch 3D Z-Stack')
  await expect(page.locator('.engine')).toContainText(/webgpu|webgl2|canvas2d/)
  const stage = page.locator('.viewport')
  const box = (await stage.boundingBox())!

  // 1. Polygon ROI (3 vertices + double-click close)
  await page.getByRole('button', { name: /^ROIs/ }).first().click()
  await click(page, 'Polygon')
  await page.mouse.click(box.x + box.width * 0.35, box.y + box.height * 0.35)
  await page.mouse.click(box.x + box.width * 0.55, box.y + box.height * 0.35)
  await page.mouse.dblclick(box.x + box.width * 0.45, box.y + box.height * 0.55)
  await expect(page.locator('.roi-list .roi-row')).toHaveCount(1)

  // 2. Freehand ROI (drag stroke)
  await click(page, 'Freehand')
  await page.mouse.move(box.x + box.width * 0.42, box.y + box.height * 0.42)
  await page.mouse.down()
  await page.mouse.move(box.x + box.width * 0.62, box.y + box.height * 0.42, { steps: 6 })
  await page.mouse.move(box.x + box.width * 0.62, box.y + box.height * 0.62, { steps: 6 })
  await page.mouse.move(box.x + box.width * 0.42, box.y + box.height * 0.62, { steps: 6 })
  await page.mouse.up()
  await expect(page.locator('.roi-list .roi-row')).toHaveCount(2)

  // 3. Boolean Union & Subtract on the two overlapping ROIs
  await click(page, 'Union (A ∪ B)')
  await expect(page.locator('.roi-list .roi-row')).toHaveCount(3)
  await click(page, 'Subtract (A − B)')
  await expect(page.locator('.roi-list .roi-row')).toHaveCount(4)

  // 4. Magic Wand single-click ROI
  await click(page, 'Wand')
  await page.mouse.click(box.x + box.width * 0.5, box.y + box.height * 0.5)
  await expect(page.locator('.roi-list .roi-row')).toHaveCount(5)

  // 5. Line ROI + Set Scale wizard updates physical calibration
  await page.locator('.ribbon').getByRole('button', { name: 'Line', exact: true }).click()
  await page.mouse.move(box.x + box.width * 0.35, box.y + box.height * 0.48)
  await page.mouse.down()
  await page.mouse.move(box.x + box.width * 0.62, box.y + box.height * 0.48, { steps: 6 })
  await page.mouse.up()
  await expect(page.locator('.roi-list .roi-row')).toHaveCount(6)
  await page.locator('.roi-list .roi-row').last().click()
  await expect(page.locator('.scale-wizard')).toBeVisible()
  await page.locator('.scale-wizard input[type="number"]').fill('50')
  await page.locator('.scale-wizard button', { hasText: 'Apply' }).click()
  await expect(page.locator('.scale-wizard button', { hasText: 'Reset' })).toBeVisible()
})

test('Batch Folder Runner executes real Rust WASM across multiple TIFF files', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 })
  await click(page, 'Batch folder runner')
  const dlg = page.getByRole('dialog')
  await expect(dlg).toBeVisible()
  const fileInputs = dlg.locator('input[type="file"]')
  await fileInputs.first().setInputFiles([
    { name: 'sample_ctrl_1.tif', mimeType: 'image/tiff', buffer: makeTinyGray16Tiff(32, 32, 1200) },
    { name: 'sample_treat_2.tif', mimeType: 'image/tiff', buffer: makeTinyGray16Tiff(32, 32, 2400) },
  ])
  await dlg.getByRole('button', { name: /Run Batch/i }).click()
  await expect(dlg.locator('tbody tr')).toHaveCount(2)
  await expect(dlg.locator('.batch-badge')).toHaveCount(2, { timeout: 15000 })
  await expect(dlg.getByRole('cell', { name: 'sample_ctrl_1.tif' })).toBeVisible()
  await expect(dlg.getByRole('cell', { name: 'sample_treat_2.tif' })).toBeVisible()
})

test('Non-destructive Preprocessing (Drift, Flat-Field, NNLS) and exact Raw Reset', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 })
  await click(page, 'Confocal 4-Ch 3D Z-Stack')
  await click(page, 'Analysis')
  await expect(page.locator('aside .metrics')).toContainText('Pearson r')
  const rawMetrics = (await page.locator('aside .metrics').textContent()) ?? ''

  const details = page.locator('details', { hasText: 'Preprocessing (WASM)' })
  await details.locator('summary').click()
  await click(page, '2D Drift Correct')
  await expect(details.locator('summary')).toContainText('2D Drift Corrected')
  await click(page, 'Auto Flat-Field')
  await expect(details.locator('summary')).toContainText('Flat-Field (Auto)')
  await click(page, 'NNLS Spectral Unmix (4 ch)')
  await expect(details.locator('summary')).toContainText('NNLS Unmixed')

  await click(page, 'Reset to Raw Pixels')
  await expect(details.locator('summary')).not.toContainText('NNLS Unmixed')
  await expect(page.locator('aside .metrics')).toHaveText(rawMetrics)
})

test('Blot Standard Curve (R²) and interactive lane nudge / Alt+Click peak edit', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 })
  await click(page, 'Western Blot Dilution')
  await click(page, 'Analysis')
  await expect(page.locator('aside .metrics')).toBeVisible()

  // Lane nudge handle drag
  const handle = page.locator('.lane-nudge-handle').first()
  await expect(handle).toBeVisible()
  const hb = (await handle.boundingBox())!
  await page.mouse.move(hb.x + hb.width / 2, hb.y + hb.height / 2)
  await page.mouse.down()
  await page.mouse.move(hb.x + hb.width / 2 + 12, hb.y + hb.height / 2, { steps: 4 })
  await page.mouse.up()
  await expect(page.getByRole('button', { name: 'Reset edits' })).toBeVisible()

  // Alt+Click add manual band peak on canvas
  const stage = page.locator('.viewport')
  const sb = (await stage.boundingBox())!
  await page.keyboard.down('Alt')
  await page.mouse.click(sb.x + sb.width * 0.3, sb.y + sb.height * 0.5)
  await page.keyboard.up('Alt')

  // Standard Curve (WASM linear regression R²)
  const curveDetails = page.locator('details', { hasText: 'Standard Curve' })
  await curveDetails.locator('summary').click()
  await curveDetails.getByLabel('Standard lane').selectOption('0')
  await curveDetails.getByLabel('Known concentration').fill('10')
  await curveDetails.getByRole('button', { name: '+ Add' }).click()
  await curveDetails.getByLabel('Standard lane').selectOption('1')
  await curveDetails.getByLabel('Known concentration').fill('20')
  await curveDetails.getByRole('button', { name: '+ Add' }).click()
  await expect(curveDetails).toContainText(/R²\s+0\.\d{4}|R²\s+1\.0000/)
  await expect(curveDetails).toContainText(/est:.*ng/)
})

test('Spatial IF Hierarchical Gate Tree (+ Gate & nested child %p / %t)', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 })
  await click(page, '12-Plex Spatial Tissue')
  await click(page, 'Analysis')
  const tree = page.locator('.gate-tree')
  await expect(tree).toBeVisible()
  await tree.getByRole('button', { name: '+ Gate' }).click()
  await expect(tree).toContainText(/%p \/ \d+%t/)
  await tree.getByTitle('Add child gate under this node').first().click()
  await expect(tree.locator('button[title*="of parent"]')).toHaveCount(2)
})

test('Histology Custom Stain Eyedropper recalculates Macenko-OD matrix via WASM', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.locator('nav').getByRole('button', { name: 'Histology' }).click()
  await click(page, 'Analysis')
  await expect(page.getByText('Pixel H-score').first()).toBeVisible()
  const stage = page.locator('.viewport')
  const sb = (await stage.boundingBox())!

  await click(page, 'Pick Stain 1')
  await expect(page.locator('.eyedropper-banner')).toBeVisible()
  await page.mouse.click(sb.x + sb.width * 0.42, sb.y + sb.height * 0.42)

  await click(page, 'Pick Stain 2')
  await page.mouse.click(sb.x + sb.width * 0.58, sb.y + sb.height * 0.52)

  await expect(page.getByText(/Custom Macenko-OD matrix active/)).toBeVisible({ timeout: 10000 })
  await expect(page.getByRole('button', { name: 'Reset Vectors' })).toBeVisible()
})

test('3D Volume MIP, Mode 6 (Live & Kinetics), Mode 7 (Morphology & HCS) + screenshots', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 900 })
  const outDir = path.resolve(process.cwd(), 'playwright-report')
  fs.mkdirSync(outDir, { recursive: true })

  // 1. 3D Volume MIP viewer on 3D Confocal Z-Stack
  await click(page, 'Confocal 4-Ch 3D Z-Stack')
  await expect(page.locator('.engine')).toContainText(/webgpu|webgl2|canvas2d/)
  await page.getByRole('button', { name: '3D Volume MIP' }).click()
  const vol = page.locator('[aria-label="3D Volume MIP Viewer"]')
  await expect(vol).toBeVisible()
  const volNonBlank = await vol.locator('canvas').evaluate((el) => {
    const c = el as HTMLCanvasElement
    const ctx = c.getContext('2d')
    if (!ctx || c.width === 0 || c.height === 0) return false
    const data = ctx.getImageData(0, 0, c.width, c.height).data
    let lit = 0
    for (let i = 0; i < data.length; i += 16) {
      if (data[i]! + data[i + 1]! + data[i + 2]! > 30) lit++
    }
    return lit > 50
  })
  expect(volNonBlank).toBe(true)
  await page.screenshot({ path: path.join(outDir, 'volume-3d.png') })

  // 2. Mode 6: Live, Kinetics & Behavior (ΔF/F0 & FRET + Cell Tracking)
  await page.locator('nav').getByRole('button', { name: 'Live, Kinetics & Behavior' }).click()
  await click(page, 'Analysis')
  await expect(page.locator('[aria-label="Calcium FRET dF/F0 traces"]')).toBeVisible({ timeout: 15000 })
  // Scrub time slider to mid-stack T 9/16 where the fluorescence transient peaks
  const tSlider = page.getByRole('slider', { name: 'Timepoint' })
  if ((await tSlider.count()) > 0) {
    await tSlider.fill('9')
    await tSlider.dispatchEvent('input')
    await expect(page.locator('.scrub')).toContainText('T 9 / 16')
  }
  await page.screenshot({ path: path.join(outDir, 'live-kinetics.png') })

  await page.getByRole('tab', { name: 'Cell Tracking' }).click()
  await expect(page.locator('[aria-label="Chemotaxis rose plot"]')).toBeVisible({ timeout: 15000 })

  // 3. Mode 7: Morphology, EM & Bioeng (Skeleton & Sholl, Cell Cycle, HCS Plate)
  await page.locator('nav').getByRole('button', { name: 'Morphology, EM & Bioeng' }).click()
  await click(page, 'Analysis')
  await expect(page.getByText('Zhang–Suen Skeleton & Sholl (WASM)')).toBeVisible()
  await expect(page.getByText('Total length')).toBeVisible({ timeout: 15000 })

  await page.getByRole('tab', { name: 'Cell Cycle' }).click()
  await expect(page.locator('[aria-label="DNA cell cycle histogram"]')).toBeVisible({ timeout: 15000 })

  await page.getByRole('tab', { name: 'HCS Plate' }).click()
  await expect(page.locator('[aria-label="96-well HCS plate heatmap"]')).toBeVisible({ timeout: 15000 })
  await expect(page.getByText("Z′-factor", { exact: true })).toBeVisible()
  await page.screenshot({ path: path.join(outDir, 'morphology-hcs.png') })
})

for (const [width, height] of [
  [1280, 720],
  [1440, 900],
]) {
  test(`zero horizontal overflow across all 8 modes at ${width}x${height} (Dark & Light)`, async ({
    page,
  }) => {
    await page.setViewportSize({ width, height })
    const allModes = [
      'Blot & Gel',
      'Fluorescence & 3D',
      'Spatial IF & AI',
      'Histology & Pathology',
      'Microbiology & Plates',
      'Live, Kinetics & Behavior',
      'Morphology, EM & Bioeng',
      'Preclinical 3D & Integrity',
    ]
    await click(page, 'Western Blot Dilution')
    for (const modeName of allModes) {
      await page.locator('nav').getByRole('button', { name: modeName }).click()
      await expect(page.locator('.engine')).toContainText(/webgpu|webgl2|canvas2d/)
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
        }))
        expect(overflow, `${modeName} theme=${t}`).toEqual({ doc: 0, nav: 0, center: 0, aside: 0 })
        await page.getByRole('button', { name: /Dark Studio|Light Print/ }).click()
      }
    }
  })
}
