import { test, expect, type Page } from '@playwright/test'
import { existsSync } from 'node:fs'
import { deconvolvePixels } from '../src/lib/scientific'

const root = '/tmp/pixelogy-real-data/'
const click = (p: Page, name: string) => p.getByRole('button', { name, exact: true }).first().click()
const open = async (p: Page, name: string) => {
  await p.goto('/')
  await click(p, name)
  await expect(p.locator('.engine')).toContainText(/webgpu|webgl2|canvas2d/)
}
const file = async (p: Page, path: string) => {
  test.skip(!existsSync(root + path), 'External public corpus unavailable')
  await p.goto('/')
  // Dispatch the same browser drop event as a Finder drop, retaining the original File bytes.
  const handle = await p.evaluateHandle(() => {
    const input = document.createElement('input')
    input.type = 'file'
    return input
  })
  await handle.setInputFiles(root + path)
  await handle.evaluate((input) => {
    const dt = new DataTransfer()
    dt.items.add(input.files![0])
    window.dispatchEvent(new DragEvent('drop', { dataTransfer: dt }))
  })
  await expect(p.locator('.filename')).toHaveText(path.split('/').at(-1)!, { timeout: 15000 })
  await expect(p.locator('.engine')).toContainText(/webgpu|webgl2|canvas2d/)
}
const failures = new Map<Page, string[]>()
test.beforeEach(({ page }) => {
  failures.set(page, [])
  page.on('pageerror', (e) => failures.get(page)?.push(e.message))
})
test.afterEach(({ page }) => {
  expect(failures.get(page)).toEqual([])
  failures.delete(page)
})

test('H-DAB pixel and nuclear H-scores match the real slide CLI tier counts', async ({ page }) => {
  await file(page, 'histology/ihc_hdab.tif')
  await expect(page.locator('.channels .channel')).toHaveCount(3)
  for (const ch of ['Red', 'Green', 'Blue']) {
    await page.locator('.channel').filter({ hasText: ch }).click()
    await expect(page.getByLabel('Min value')).toHaveValue('0')
    await expect(page.getByLabel('Max value')).toHaveValue('255')
  }
  await click(page, 'Analysis')
  const panel = page.locator('aside')
  await expect(panel.getByLabel('Stain', { exact: true })).toHaveValue('H-DAB')
  // Independent native CLI results in /tmp/pixelogy-real-data/cli_stress_report_v2.json
  const tissue = 45716 + 40184 + 86804 + 33224
  await expect(panel).toContainText('160212 / ' + tissue)
  await expect(panel).toContainText(((100 * (40184 + 2 * 86804 + 3 * 33224)) / tissue).toFixed(1))
  await expect(panel).toContainText('77.80%')
  await click(page, 'DAB OD')
  await expect(page.locator('.image-label')).toContainText('DAB OD')
  await click(page, 'Nuclear score')
  await expect(panel).toContainText(((100 * (321 * 2 + 67 * 3)) / 388).toFixed(1))
  await expect(panel).toContainText('7 / 8')
  await click(page, 'Reviewer #2')
  await expect(page.locator('.score')).toContainText('Rust WASM')
  for (const rule of ['INT-001', 'INT-007'])
    await expect(page.locator('.rule').filter({ hasText: rule })).toContainText('pass')
})

test('TS deconvolution recovers known optical density and excludes white glass', () => {
  const rgb = [0.268, 0.57, 0.776].map((v) => new Float32Array([255, 255, 255, 255 * 10 ** (-0.4 * v)]))
  const result = deconvolvePixels(rgb, 'H-DAB')
  expect(result.stain2Od[3]).toBeCloseTo(0.4, 3)
  expect(result.tissue).toBe(1)
  expect(result.score).toBe(200)
})

test('real RGB fluorescence, Costes plot, channel swaps and ROI mask denominator', async ({ page }) => {
  await file(page, 'fluorescence/FluorescentCells.tif')
  await expect(page.locator('.mode-switch')).toContainText('Fluorescence')
  await click(page, 'Rectangle')
  const b = (await page.locator('.viewport').boundingBox())!
  const x = b.x + b.width / 2,
    y = b.y + b.height / 2
  await page.mouse.move(x - 55, y - 44)
  await page.mouse.down()
  await page.mouse.move(x + 45, y + 77)
  await page.mouse.up()
  await click(page, 'Analysis')
  await page.getByLabel('Channel B', { exact: true }).selectOption('2')
  await page.getByRole('switch', { name: /Scope analysis/ }).click()
  const count = Number((await page.getByTestId('scope-stats').innerText()).split(' ')[0])
  expect(count).toBeGreaterThan(100)
  expect(count).toBeLessThan(512 * 512)
  await expect(page.locator('aside')).toContainText('Red × Blue · selected ROI · ' + count + ' px')
  await expect(page.locator('.cyto-svg line')).toHaveCount(0)
  await expect(page.locator('aside')).toContainText('No positive correlation')
  await expect(page.locator('aside')).toContainText('LoG puncta')
})

test('real 51-frame TIFF retains Z and T, including last timepoint', async ({ page }) => {
  await file(page, 'fluorescence/mitosis.tif')
  await expect(page.locator('.scrub')).toContainText('T 1 / 51')
  const slider = page.getByLabel('Timepoint')
  await slider.press('End')
  await expect(page.locator('.scrub')).toContainText('T 51 / 51')
  await page.locator('.sensor').hover()
  await expect(page.locator('footer')).toContainText(/Z 3 T 51.*C1.*raw.*C2/)
  await page.keyboard.press('Control+z')
  await expect(slider).toHaveValue('1')
})

test('real gel uses light paper, explicit polarity and different peak baselines', async ({ page }) => {
  await file(page, 'blot/gel.tif')
  await expect(page.locator('aside select').first()).toHaveValue('grays')
  await click(page, 'Analysis')
  await page.getByText(/Peak summary/).click()
  const values = new Set<string>()
  for (const method of ['Sliding paraboloid', 'Rolling ball', 'Lane border median', 'Valley-to-valley']) {
    await page.getByLabel('Background method').selectOption(method)
    const table = page.locator('aside details tbody')
    await expect(table).not.toContainText('NaN')
    values.add(await table.innerText())
  }
  expect(values.size).toBe(4)
  await page.getByLabel('Blot polarity').selectOption('Light on dark')
  await click(page, 'Display')
  await expect(page.locator('aside select').first()).toHaveValue('grays-inverted')
})

test('single dish, actual watershed contours and uncalibrated spheroid units', async ({ page }) => {
  await file(page, 'assays/Cell_Colony.tif')
  await click(page, 'Analysis')
  await expect(page.getByLabel('Plate layout')).toHaveValue('Single Dish')
  await page.getByRole('switch', { name: /Colony contours/ }).click()
  await expect(page.locator('aside')).toContainText('Area covered')
  await page.getByRole('switch', { name: /Spheroid/ }).click()
  await expect(page.locator('aside')).toContainText('Volume · px³')
  await expect(page.locator('aside')).toContainText('Circularity')
})

test('spatial centroids and the CSR band follow the manual watershed cutoff', async ({ page }) => {
  await open(page, '12-Plex Spatial Tissue')
  await click(page, 'Analysis')
  await expect(page.locator('.chart-svg polygon')).toHaveCount(1)
  const count = page.locator('aside .metrics strong').first()
  const before = await count.innerText()
  await page.getByLabel('Segmentation threshold').selectOption('manual')
  await page.getByLabel('Cut %').press('End')
  await expect(count).not.toHaveText(before)
  await expect(page.locator('aside')).toContainText('Nuclei (WASM)')
})

test('one histogram gesture, resized region, raw multichannel HUD, shared split camera and crosshair', async ({
  page,
}) => {
  await open(page, 'Confocal 4-Ch 3D Z-Stack')
  await click(page, 'Analysis')
  await expect(page.locator('.cyto-svg line')).toHaveCount(2)
  await click(page, 'Display')
  const histogram = (await page.locator('.hist-bc').boundingBox())!
  const min = page.getByLabel('Min value'),
    before = await min.inputValue()
  const left = (await page.locator('[data-bc=min]').boundingBox())!
  await page.mouse.move(left.x + left.width / 2 + 1, left.y + 12)
  await page.mouse.down()
  await page.mouse.move(histogram.x + 20, left.y + 12, { steps: 6 })
  await page.mouse.up()
  await expect(min).not.toHaveValue(before)
  await page.keyboard.press('Control+z')
  await expect(min).toHaveValue(before)
  await expect(page.getByRole('button', { name: 'Undo', exact: true })).toBeDisabled()
  await page.locator('.sensor').hover()
  await expect(page.locator('footer')).toContainText(/X \d+\s+Y \d+.*µm.*DAPI.*raw.*GFP.*mCherry.*Cy5/)
  await page.keyboard.press('Shift+s')
  const first = page.locator('.split-tile canvas').first()
  await first.hover()
  await expect(page.locator('.crosshair')).toHaveCount(5)
  const coords = await page
    .locator('.crosshair')
    .evaluateAll((nodes) => nodes.map((n) => n.getAttribute('style')))
  expect(new Set(coords).size).toEqual(1)
  const thumb = () => first.evaluate((c: HTMLCanvasElement) => c.toDataURL().slice(-200))
  const original = await thumb()
  await click(page, 'Zoom in')
  await expect.poll(thumb).not.toBe(original)
  await page.keyboard.press('Shift+s')
  await expect(page.locator('.split-grid')).toHaveCount(0)
})

test('macOS startup applies native safe area and IPC privacy, CLI and exports honor the bridge', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1280, height: 720 })
  await page.route('http://127.0.0.1:11434/api/tags', (r) => r.fulfill({ json: { models: [] } }))
  await page.addInitScript(() => {
    Object.defineProperty(navigator, 'userAgent', { value: 'Macintosh' })
    Object.defineProperty(screen, 'width', { value: 1440 })
    Object.defineProperty(screen, 'height', { value: 900 })
    const log: Array<{ cmd: string; args: Record<string, unknown> }> = []
    Object.assign(window, {
      ipcCalls: log,
      __TAURI_INTERNALS__: {
        invoke: async (cmd: string, args: Record<string, unknown>) => {
          log.push({ cmd, args })
          if (cmd === 'get_privacy_tier') return 'metrics_only_redaction'
          if (cmd === 'set_privacy_tier') return args.tier
          if (cmd === 'detect_external_tools')
            return { personal_ai_clis: [{ tool: 'codex', available: true }] }
          if (cmd === 'save_export_file') return { path: 'Downloads/example.tsv' }
          if (cmd === 'run_personal_ai_cli')
            return {
              executed: true,
              exit_code: 0,
              stdout: JSON.stringify({
                summary: 'Set the acquisition ceiling after verification.',
                proposedActions: [
                  { kind: 'set_detector_ceiling', title: 'Check 12-bit ceiling', payload: { ceiling: 4095 } },
                ],
              }),
            }
          throw Error(cmd)
        },
      },
    })
  })
  await open(page, 'Confocal 4-Ch 3D Z-Stack')
  const header = page.locator('header')
  await expect(header).toHaveCSS('padding-left', '92px')
  await expect(header).toHaveCSS('height', '44px')
  await expect(header.locator('[data-tauri-drag-region].filename')).toHaveCount(1)
  for (const name of ['.header-left', '.header-right', '.brand', '.filename']) {
    await expect(header.locator(name)).toHaveAttribute('data-tauri-drag-region', '')
  }
  await expect(header).toContainText('Metrics only')
  await page.setViewportSize({ width: 1440, height: 900 })
  await expect(header).toHaveCSS('padding-left', '14px')
  await page.keyboard.press('Meta+j')
  await click(page, 'Activate codex')
  await expect(page.getByRole('switch', { name: /Annotated preview/ })).toBeDisabled()
  await page.getByPlaceholder('Ask Codex CLI (Sub)').fill('Inspect /Users/Example/Private.tif; MRN=1234567')
  await click(page, 'Send prompt')
  const card = page.locator('.proposal')
  await card.getByRole('button', { name: 'Preview', exact: true }).click()
  await expect(card.locator('pre')).toContainText('4095')
  await card.getByText('Apply').click()
  const limit = page.getByRole('combobox', { name: /Detector limit/ })
  await expect(limit).toHaveValue('4095')
  await card.getByText('Undo').click()
  await expect(limit).toHaveValue('65535')
  await page.keyboard.press('Escape')
  await click(page, 'Metrics only')
  await page.getByText('Air-Gapped Local-Only').click()
  await expect(header).toContainText('Air-gapped')
  await page.keyboard.press('Escape')
  await page.keyboard.press('Meta+j')
  await expect(page.locator('.sheet')).toContainText('Guided local actions')
  await expect(page.getByText('Activate codex')).toHaveCount(0)
  await page.keyboard.press('Escape')
  await click(page, 'TSV')
  await expect(page.locator('.toast')).toContainText('Saved · Downloads/example.tsv')
  const calls = (await page.evaluate(() => Reflect.get(window, 'ipcCalls'))) as {
    cmd: string
    args: Record<string, unknown>
  }[]
  const prompts = calls.filter((c) => c.cmd === 'run_personal_ai_cli')
  expect(prompts).toHaveLength(1)
  expect(prompts[0].args.request).toMatchObject({
    privacy_tier: 'metrics_only_redaction',
    has_image_attachment: false,
    tool: 'codex',
  })
  expect(JSON.stringify(prompts)).not.toMatch(/Private|Example|1234567/)
  expect(calls.find((c) => c.cmd === 'set_privacy_tier')?.args.tier).toBe('airgapped_local_only')
  const save = calls.find((c) => c.cmd === 'save_export_file')!.args
  expect(Buffer.from(String(save.bytesBase64), 'base64').toString()).toContain('Region\tPixels')
})

test('structured NL recipe preview, apply, Python and IJM export stay bound to the open image', async ({
  page,
}) => {
  const proposal = {
    schemaVersion: 'bioimg-recipe-v1',
    name: 'Scoped readout',
    recipeId: 'test',
    engineVersion: '0.1.0',
    createdAt: '2026-12-19T00:00:00Z',
    steps: [{ stepId: 'qc', op: 'audit.checkSaturation', params: { ceiling: 16383 } }],
  }
  await page.route('http://localhost:11434/**', async (route) => {
    if (route.request().url().endsWith('/tags'))
      await route.fulfill({ json: { models: [{ name: 'qwen3-vl:demo' }] } })
    else
      await route.fulfill({
        json: {
          message: { content: JSON.stringify({ summary: 'Review the threshold', recipeProposal: proposal }) },
        },
      })
  })
  await open(page, 'Confocal 4-Ch 3D Z-Stack')
  await click(page, 'AI Studio')
  await click(page, 'Local & API keys')
  await click(page, 'qwen3-vl:demo')
  await page.getByPlaceholder('Ask Ollama').fill('Use the 14-bit ceiling')
  await click(page, 'NL → Recipe')
  const card = page.locator('.proposal')
  await card.getByRole('button', { name: 'Preview', exact: true }).click()
  await expect(card.locator('pre')).toContainText('16383')
  await expect(card.locator('pre')).toContainText('confocal_4ch_3d_v1')
  for (const target of ['Python', 'IJM']) {
    const [f] = await Promise.all([page.waitForEvent('download'), card.getByText('Export ' + target).click()])
    expect(f.suggestedFilename()).toMatch(target === 'Python' ? /\.py$/ : /\.ijm$/)
  }
  await card.getByText('Apply').click()
  await expect(page.getByRole('combobox', { name: /Detector limit/ })).toHaveValue('16383')
  await card.getByText('Undo').click()
  await expect(page.getByRole('combobox', { name: /Detector limit/ })).toHaveValue('65535')
})

test('explicit dark studio choice and Reviewer rule context persist through guided action approval', async ({
  page,
}) => {
  await page.goto('/')
  await click(page, 'Light Print')
  await click(page, 'Dark Studio')
  await click(page, 'Western Blot Dilution')
  await expect(page.locator('.app')).not.toHaveClass(/light/)
  await click(page, 'Reviewer #2')
  await click(page, 'PLOS')
  await click(page, 'Ask AI about INT-001')
  await expect(page.locator('.reply')).toContainText('plos')
  await click(page, 'Analysis coach')
  const action = page.locator('.proposal').filter({ hasText: 'Run Viterbi lane detection' })
  await action.getByText('Preview').click()
  await expect(action.locator('pre')).toContainText('run_blot_lanes')
  await action.getByText('Apply').click()
  await expect(page.locator('.overlay .proposed').first()).toBeVisible()
  await action.getByText('Undo').click()
  await expect(page.locator('.overlay .proposed')).toHaveCount(0)
})

test('real HeLa channels support spatial segmentation and raw cell export', async ({ page }) => {
  await file(page, 'multiplex/hela-cells.tif')
  await page.locator('nav [aria-label="Spatial IF & AI"]').click()
  await expect(page.locator('.filename')).toHaveText('hela-cells.tif')
  await click(page, 'Analysis')
  await page.getByLabel('Nuclear channel').selectOption('2')
  await expect(page.locator('aside')).toContainText('Nuclei (WASM)')
  await expect(page.locator('.quant')).toContainText(/Cells \([1-9]/)
  await click(page, 'Quantification')
  await page.getByRole('button', { name: /^Cells \(/ }).click()
  await expect(page.locator('.quant table')).toContainText('#1')
  await expect(page.locator('.quant table')).not.toContainText('NaN')
  const [tsv] = await Promise.all([page.waitForEvent('download'), click(page, 'TSV')])
  const raw = await (await import('node:fs/promises')).readFile(await tsv.path(), 'utf8')
  const [head, row] = raw.split('\n')
  expect(head).toContain('C3_nuclear_mean')
  expect(Number(row.split('\t').at(-1))).toBeGreaterThan(0)
})

test('real multiple-frame import retains time calibration in the wound chart', async ({ page }) => {
  await file(page, 'fluorescence/mitosis.tif')
  await page.locator('nav [aria-label="Microbiology & Plates"]').click()
  await click(page, 'Analysis')
  const chart = page.getByLabel('Wound closure vs time chart')
  await expect(chart.locator('circle')).toHaveCount(51)
  await expect(chart).toContainText('OLS v')
  await expect(chart).toContainText('µm/h')
  await chart.locator('circle').last().click({ force: true })
  await expect(page.getByLabel('Timepoint')).toHaveValue('51')
})

test('all 5 modes expose interactive overlays, cell auto-gating, and zero overflow', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.goto('/')

  // 1. Fluorescence: real BPAE cells + Auto-gate cells & nuclei + Puncta overlay + Costes overlap + plain-English readout
  await page.getByRole('button', { name: 'BPAE Fluorescent Cells (NIH)' }).click()
  await click(page, 'Analysis')
  await page.getByRole('switch', { name: 'Auto-gate cells & nuclei' }).click()
  await page.getByRole('switch', { name: 'Puncta overlay' }).click()
  await page.getByRole('switch', { name: 'Costes overlap mask' }).click()
  await expect(page.getByTestId('coloc-interpretation')).toContainText(/correlation/i)
  await expect(page.locator('.science-layer')).toHaveAttribute('data-puncta', /[1-9]\d*/)
  await expect(page.locator('.science-layer')).toHaveAttribute('data-nuclei', /[1-9]\d*/)
  await page.screenshot({ path: 'playwright-report/mode-fluorescence-autogate.png' })

  // 2. Spatial IF: real BBBC039 U2OS nuclei + 2D cell scatter auto-gate + k-NN graph + Cross-NND + cell inspection
  await page.locator('nav [aria-label="Spatial IF & AI"]').click()
  await click(page, 'Analysis')
  await page.getByRole('switch', { name: 'k-NN graph' }).click()
  await expect(page.getByLabel('Single-cell scatter plot')).toBeVisible()
  await expect(page.locator('.science-layer')).toHaveAttribute('data-nuclei', /[1-9]\d*/)
  await expect(page.locator('.science-layer')).toHaveAttribute('data-edges', /[1-9]\d*/)
  await page.getByRole('button', { name: 'Top 25%' }).click()
  await expect(page.locator('.gate-summary')).toContainText(/Cross-NND \+ → − · median [0-9]/)
  await page.screenshot({ path: 'playwright-report/mode-spatial-autogate.png' })

  // 3. Blot & Gel: real NIH gel + Show lanes & bands + Fold-change bar chart + PLOS × lane exclusion
  await page.locator('nav [aria-label="Blot & Gel"]').click()
  await click(page, 'Analysis')
  await expect(page.locator('.science-layer')).toHaveAttribute('data-lanes', /[1-9]\d*/)
  await expect(page.getByLabel('Relative fold-change bar chart')).toBeVisible()
  await page.getByRole('button', { name: 'Exclude lane (×)' }).click()
  await expect(page.locator('.science-layer')).toHaveAttribute('data-exclusions', '0')
  await page.screenshot({ path: 'playwright-report/mode-blot-lanes.png' })

  // 4. Histology: real H-DAB + 4-tier positivity overlay + Tissue mask outline + 4-tier breakdown bar
  await page.locator('nav [aria-label="Histology & Pathology"]').click()
  await click(page, 'Analysis')
  await page.getByRole('switch', { name: '4-tier positivity overlay' }).click()
  await page.getByRole('switch', { name: 'Tissue mask outline' }).click()
  await expect(page.getByLabel('4-tier stacked breakdown')).toBeVisible()
  await expect(page.locator('.science-layer')).toHaveAttribute('data-mask-pixels', /[1-9]\d*/)
  await page.screenshot({ path: 'playwright-report/mode-histology-tiers.png' })

  // 5. Colony & Wound: real NIH dish + Colony contours + size/circularity gating + histogram
  await page.locator('nav [aria-label="Microbiology & Plates"]').click()
  await click(page, 'Analysis')
  await page.getByRole('switch', { name: /Colony contours/ }).click()
  await expect(page.locator('.science-layer')).toHaveAttribute('data-accepted', /[1-9]\d*/)
  await page.screenshot({ path: 'playwright-report/mode-colony-filter.png' })

  // Zero horizontal overflow check at 1440x900
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
  expect(overflow).toBe(0)
})
