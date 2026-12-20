import fs from 'node:fs'
import { test, expect, type Page } from '@playwright/test'
const samples = [
  'Western Blot Dilution',
  'DNA Gel Digest',
  'Confocal 4-Ch 3D Z-Stack',
  '12-Plex Spatial Tissue',
  'Colony & Wound Assays',
]
const click = (p: Page, name: string) => p.getByRole('button', { name, exact: true }).first().click()
const dialog = (p: Page) => p.getByRole('dialog')
const close = async (p: Page) => {
  await p.keyboard.press('Escape')
  await expect(dialog(p)).toHaveCount(0)
}
const issues = new Map<Page, string[]>()
test.beforeEach(async ({ page }) => {
  issues.set(page, [])
  page.on('pageerror', (e) => issues.get(page)?.push(e.message))
  await page.goto('/')
})
test.afterEach(({ page }) => {
  expect(issues.get(page)).toEqual([])
})

for (const [width, height, left, center, right] of [
  [1280, 720, 44, 936, 300],
  [1440, 900, 220, 880, 340],
]) {
  test('geometry and dual themes at ' + width, async ({ page }) => {
    await page.setViewportSize({ width, height })
    await expect(page.getByText('Explore sample data')).toBeVisible()
    for (let i = 0; i < 2; i++) {
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(width)
      expect(
        await page
          .locator('.welcome, .plate, .samples')
          .evaluateAll((els) => els.map((el) => el.scrollWidth - el.clientWidth)),
      ).toEqual([0, 0, 0])
      await click(page, i ? 'Dark Studio' : 'Light Print')
    }
    for (const name of samples) {
      await click(page, name)
      await expect(page.locator('.engine')).toContainText(/webgpu|webgl2|canvas2d/)
      for (let i = 0; i < 2; i++) {
        const layout = await page.evaluate(() =>
          ['html', 'nav', '.center', 'aside', '.ribbon'].map((s) => {
            const e = document.querySelector(s)!
            return [e.getBoundingClientRect().width, e.scrollWidth - e.clientWidth]
          }),
        )
        expect(layout).toEqual([
          [width, 0],
          [left, 0],
          [center, 0],
          [right, 0],
          [width - left, 0],
        ])
        if (name === samples[2]) {
          const inspector = page.locator('aside .scroll')
          expect(await inspector.evaluate((el) => el.scrollHeight - el.clientHeight)).toBe(0)
          expect(
            await page
              .locator('.channel .truncate')
              .evaluateAll((els) => els.map((el) => el.scrollWidth - el.clientWidth)),
          ).toEqual([0, 0, 0, 0])
        }
        await page.getByRole('button', { name: /Dark Studio|Light Print/ }).click()
      }
      await click(page, 'Analysis')
      await expect(page.locator('aside .metrics')).toBeVisible()
      await click(page, 'Home')
    }
    await page.locator('nav').getByRole('button', { name: 'Histology' }).click()
    await click(page, 'Analysis')
    await expect(page.getByText('Pixel H-score').first()).toBeVisible()
  })
}
test('local proposal, undo, audit, source preview, shortcuts and RecipeV1', async ({ page }) => {
  await click(page, samples[0])
  await page.keyboard.press('Control+j')
  await click(page, 'Auto-detect lanes & check saturation')
  expect(await page.locator('.proposed').count()).toBeGreaterThan(3)
  if ((await page.locator('.engine').innerText()).includes('JS'))
    await expect(page.getByText(/9 candidate lanes/)).toBeVisible()
  await click(page, 'Nudge +2')
  await click(page, 'Accept')
  await close(page)
  await expect(page.locator('svg.overlay .Lane').first()).toBeVisible()
  await click(page, 'Undo')
  await expect(page.locator('svg.overlay g')).toHaveCount(0)
  await click(page, 'Redo')
  await click(page, 'Reviewer #2')
  await expect(page.locator('.rule')).toHaveCount(11)
  await close(page)
  await click(page, 'Export')
  await click(page, 'PLOS')
  await click(page, '1')
  await expect(page.getByAltText('Full frame source preview')).toBeVisible()
  await close(page)
  await click(page, 'Recipe')
  await expect(page.locator('.sheet pre')).toContainText('bioimg-recipe-v1')
  await click(page, 'Python')
  await expect(page.locator('.sheet pre')).toContainText('tifffile')
  await close(page)
  await page.keyboard.press('Control+/')
  await page.getByRole('switch', { name: 'Fiji Classic Keymap' }).click()
  await close(page)
  await page.keyboard.press('Control+Shift+p')
  await expect(dialog(page)).toBeVisible()
})
test('channel solo, Z scrubbing, display edits and orthogonal views', async ({ page }) => {
  await click(page, samples[2])
  await expect(page.locator('.engine')).toContainText(/webgpu|webgl2|canvas2d/)
  await page
    .locator('.channels button[aria-label^=Toggle]')
    .nth(1)
    .click({ modifiers: ['Alt'] })
  await expect(page.locator('.channels .lucide-eye-off')).toHaveCount(3)
  await page.keyboard.press('0')
  await page.keyboard.press('.')
  await page.getByLabel('Projection').selectOption('Mean')
  await click(page, 'Orthogonal XY/XZ/YZ')
  await expect(page.locator('.ortho canvas')).toHaveCount(2)
  await page.locator('aside select').first().selectOption('fire')
  await page.locator('.sensor').hover()
  await expect(page.locator('footer')).toContainText('raw')
})
test('privacy choices limit vision and cloud controls', async ({ page }) => {
  await click(page, 'AI Studio')
  await expect(page.locator('.hosts>div')).toHaveCount(4)
  await click(page, 'Privacy Shield')
  await page.getByText('Air-Gapped Local-Only').click()
  await click(page, 'Local & API keys')
  await page.getByPlaceholder('API key').fill('test')
  await page.getByPlaceholder('Model ID').fill('test')
  await expect(page.getByRole('button', { name: 'Use OpenAI' })).toBeDisabled()
  await close(page)
  await click(page, samples[0])
  await page.getByText('Air-gapped', { exact: true }).click()
  await page.getByText('Metrics-Only Redaction').click()
  await close(page)
  await page.keyboard.press('Control+j')
  await expect(page.getByRole('switch', { name: /Annotated preview/ })).toBeDisabled()
})
test('drop a native 16-bit TIFF, verify raw readout and ImageJ ROI import', async ({ page }) => {
  const bytes = Buffer.alloc(256 + 32 * 32 * 2)
  bytes.write('II')
  bytes.writeUInt16LE(42, 2)
  bytes.writeUInt32LE(8, 4)
  const tags = [
    [256, 32],
    [257, 32],
    [258, 16],
    [259, 1],
    [262, 1],
    [273, 256],
    [277, 1],
    [278, 32],
    [279, 2048],
  ]
  bytes.writeUInt16LE(tags.length, 8)
  tags.forEach(([tag, value], i) => {
    const p = 10 + i * 12
    bytes.writeUInt16LE(tag, p)
    bytes.writeUInt16LE([273, 279].includes(tag) ? 4 : 3, p + 2)
    bytes.writeUInt32LE(1, p + 4)
    bytes.writeUInt32LE(value, p + 8)
  })
  for (let i = 256; i < bytes.length; i += 2) bytes.writeUInt16LE(49153, i)
  await page.evaluate(
    (array) => {
      const files = new DataTransfer()
      files.items.add(new File([Uint8Array.from(array)], 'raw.tif'))
      window.dispatchEvent(new DragEvent('drop', { dataTransfer: files }))
    },
    [...bytes],
  )
  await expect(page.locator('.engine')).toContainText(/webgpu|webgl2|canvas2d/)
  await page.locator('.sensor').hover()
  await expect(page.locator('footer')).toContainText('49153 raw')
  await page.locator('aside select').first().selectOption('fire')
  await page.locator('.sensor').hover({ position: { x: 450, y: 240 } })
  await expect(page.locator('footer')).toContainText('49153 raw')
  const roi = Buffer.alloc(64)
  roi.write('Iout')
  roi[6] = 1
  roi.writeUInt16BE(15, 12)
  roi.writeUInt16BE(10, 14)
  await page
    .locator('[type=file]')
    .setInputFiles({ name: 'region.roi', mimeType: 'application/octet-stream', buffer: roi })
  await expect(page.getByText('Rectangle 1 · 10 × 15 px')).toBeVisible()

  // Replacing the same filename must start a fresh renderer and history.
  for (let i = 256; i < bytes.length; i += 2) bytes.writeUInt16LE(18231, i)
  await page.locator('[type=file]').setInputFiles({ name: 'raw.tif', mimeType: 'image/tiff', buffer: bytes })
  await expect(page.locator('.tabs')).toContainText('ROIs · 0')
  await expect(page.locator('.engine')).toContainText(/webgpu|webgl2|canvas2d/)
  await expect(page.getByRole('button', { name: 'Undo' })).toBeDisabled()
  await page.locator('.sensor').hover()
  await expect(page.locator('footer')).toContainText('18231 raw')
})
test('local provider probe, bounded vision request and metrics-only redaction', async ({ page }) => {
  const requests: { messages: { images?: string[]; content: string }[]; options: { num_ctx: number } }[] = []
  await page.route('http://localhost:11434/**', async (route) => {
    const req = route.request()
    if (req.url().endsWith('/api/tags')) {
      await route.fulfill({ json: { models: [{ name: 'qwen3-vl:demo' }] } })
    } else {
      expect(req.url()).toBe('http://localhost:11434/api/chat')
      requests.push(req.postDataJSON())
      await route.fulfill({ json: { message: { content: 'Mock inference result' } } })
    }
  })
  await click(page, samples[0])
  await click(page, 'AI Studio')
  await click(page, 'Local & API keys')
  await click(page, 'qwen3-vl:demo')
  await page.getByRole('switch', { name: /Annotated preview/ }).click()
  await expect(dialog(page).getByRole('img')).toBeVisible()
  await page.getByPlaceholder('Ask Ollama').fill('Describe this sample')
  await click(page, 'Send prompt')
  await expect(page.getByText('Mock inference result')).toBeVisible()
  expect(requests[0].messages[0].images?.[0]).toMatch(/^iVBOR/)
  expect(requests[0].options.num_ctx).toBeGreaterThanOrEqual(16384)
  await close(page)
  await page.getByText('Open local', { exact: true }).click()
  await page.getByText('Metrics-Only Redaction').click()
  await close(page)
  await page.keyboard.press('Control+j')
  await page
    .getByPlaceholder('Ask Ollama')
    .fill(
      String.raw`Audit lane 2, /Users/Jane Doe/sample.tif; C:\Data\Amy\ID.tif; \\nas\patients\Kim.tif; MRN: abc123; PatientName=R Jones`,
    )
  await click(page, 'Send prompt')
  await expect(page.getByText('Mock inference result')).toBeVisible()
  expect(requests).toHaveLength(2)
  expect(requests[1].messages[0].content).toContain('Audit lane 2')
  expect(requests[1].messages[0].content.match(/REDACTED_PATH/g)).toHaveLength(3)
  expect(requests[1].messages[0].content.match(/REDACTED_PHI/g)).toHaveLength(2)
  expect(requests[1].messages[0].content).toContain('[Metadata Context]')
  expect(requests[1].messages[0].content).toContain('"slice":1')
  expect(JSON.stringify(requests[1])).not.toMatch(
    /images|base64|image_url|Western Blot Dilution|Jane|Amy|Kim|abc123|Jones|\.tif/,
  )
  await close(page)
  await page.getByText('Metrics only', { exact: true }).click()
  await page.getByText('Air-Gapped Local-Only').click()
  await close(page)
  await page.keyboard.press('Control+j')
  await page.getByPlaceholder('Ask Ollama').fill('Inspect file:///private/Research/test.tif; DOB=1975-03-23')
  await click(page, 'Send prompt')
  await expect(page.getByText('Mock inference result')).toBeVisible()
  expect(requests).toHaveLength(3)
  expect(requests[2].messages[0].content).toContain('Inspect [REDACTED_PATH]; [REDACTED_PHI]')
  expect(JSON.stringify(requests[2])).not.toMatch(/Research|1975/)
})
test('reviewed ROIs survive home and recent files, detector selection is undoable', async ({ page }) => {
  await click(page, samples[0])
  await expect(page.locator('.engine')).toContainText(/webgpu|webgl2|canvas2d/)
  await click(page, 'Rectangle')
  const box = (await page.locator('.sensor').boundingBox())!
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2)
  await page.mouse.down()
  await page.mouse.move(box.x + box.width / 2 + 45, box.y + box.height / 2 + 35, { steps: 4 })
  await page.mouse.up()
  await expect(page.locator('svg.overlay rect')).toHaveCount(1)
  const limit = page.getByLabel('Detector limit')
  const original = await limit.inputValue()
  await limit.selectOption('16383')
  await click(page, 'Undo')
  await expect(limit).toHaveValue(original)
  await click(page, 'Home')
  await click(page, 'Recent files')
  await dialog(page).getByText(samples[0]).click()
  await expect(page.locator('svg.overlay rect')).toHaveCount(1)
})

test('bridge exports keep one replicate, exact event offsets and imported ladder labels', async ({
  page,
}) => {
  await click(page, samples[3])
  await page.locator('footer').getByText('FlowCyto').click()
  const [fcsFile] = await Promise.all([page.waitForEvent('download'), click(page, 'Save FCS 3.1')])
  const { readFile } = await import('node:fs/promises')
  const file = await readFile(await fcsFile.path())
  expect(file.subarray(0, 6).toString()).toBe('FCS3.1')
  const start = Number(file.subarray(26, 34).toString())
  const end = Number(file.subarray(34, 42).toString())
  const count = Number(
    file
      .subarray(58, start)
      .toString()
      .match(/\$TOT\|(\d+)/)?.[1],
  )
  expect(end + 1).toBe(file.length)
  expect(end + 1 - start).toBe(16 * count)
  expect(file.readFloatLE(start)).toBe(1)
  await dialog(page).getByText('SigCurve', { exact: true }).click()
  await expect(page.getByRole('button', { name: 'JSON' })).toBeDisabled()
  await page.getByPlaceholder('Biological replicate ID').fill('rep-1')
  const [json] = await Promise.all([page.waitForEvent('download'), click(page, 'JSON')])
  const payload = JSON.parse(await readFile(await json.path(), 'utf8'))
  expect(payload.tables[0].rowTitles).toEqual(['rep-1'])
  expect(payload.tables[0].columns[0].values).toHaveLength(1)
  await close(page)
  await click(page, 'Home')
  await click(page, samples[1])
  await page.locator('footer').getByText('pStash').click()
  const expected = {
    protocol: 'pstash-gel-ladder-v1',
    sourceApp: 'pStash',
    sourceVersion: '0.1',
    handoffId: 'example',
    sentAt: new Date().toISOString(),
    studyTitle: 'Test',
    gelConditions: { percentage: 1, stain: 'Example' },
    ladder: { name: 'Test ladder', presetId: 'demo', laneIndex: 1, bandsBp: [250, 500] },
    lanes: [{ laneIndex: 1, role: 'ladder', label: 'Ladder' }],
  }
  await page.getByLabel('pStash JSON').setInputFiles({
    name: 'ladder.json',
    mimeType: 'application/json',
    buffer: Buffer.from(JSON.stringify(expected)),
  })
  await expect(page.getByText('Test ladder')).toBeVisible()
})

test('all 5 Rust WASM fixtures render non-blank WebGPU/WebGL2 pixels with real Rust readouts & @pixelogy/core exports', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 900 })
  for (const name of samples) {
    await click(page, name)
    await expect(page.locator('.engine')).toContainText(/Rust WASM · (webgpu|webgl2|canvas2d)/)

    // Verify rendered scientific canvas is genuinely non-blank (captures visual variance on screen)
    const canvasShot = await page.locator('.sensor').screenshot()
    expect(canvasShot.byteLength).toBeGreaterThan(2500)

    await click(page, 'Analysis')
    await expect(page.locator('aside .tag', { hasText: 'Rust WASM' })).toBeVisible()

    if (name === samples[0]) {
      // Western blot: verify real Rust saturation + Viterbi lanes + @pixelogy/core IJM transpiler & Source Data Pack
      await expect(page.locator('aside .metrics')).toContainText('Viterbi lanes')
      await click(page, 'Recipe')
      await click(page, 'IJM')
      await expect(page.locator('.sheet pre')).toContainText('setBatchMode(true)')
      await expect(page.locator('.sheet pre')).toContainText('Subtract Background...')
      await close(page)

      await click(page, 'Export')
      await click(page, 'PLOS')
      await click(page, '2')
      await expect(page.getByText(/non-removable splice divider/)).toBeVisible()
      const [packFile] = await Promise.all([page.waitForEvent('download'), click(page, 'Source Data Pack')])
      const { readFile } = await import('node:fs/promises')
      const pack = JSON.parse(await readFile(await packFile.path(), 'utf8'))
      expect(pack.manifest.recommendedSourceDataFilename).toBe('S1_raw_images.pdf')
      expect(pack.manifest.plosExcludedLaneXEnforced).toBe(true)
      await close(page)
    } else if (name === samples[2]) {
      // Confocal: real Rust WASM Costes p-value & Manders tM1
      await expect(page.locator('aside .metrics')).toContainText('Costes p')
      await expect(page.locator('aside .metrics')).toContainText('Manders tM1')
    } else if (name === samples[3]) {
      // 12-plex Spatial: real Rust WASM watershed nuclei + Besag L
      await expect(page.locator('aside .metrics')).toContainText('Nuclei (WASM)')
      await expect(page.locator('aside .metrics')).toContainText('Besag L AUC')
    } else if (name === samples[4]) {
      // Colony & Wound: real Rust WASM 6-well colony + scratch-wound front velocity
      await expect(page.locator('aside')).toContainText(/µm\/h/)
    }

    await click(page, 'Home')
  }
})

test('SigCurve exports the same Pearson value and channel pair shown in Analysis', async ({ page }) => {
  await click(page, samples[2])
  await click(page, 'Analysis')
  const metrics = page.locator('aside .metrics')
  await expect(metrics).toContainText('Costes p')
  const shown = Number(
    await metrics.getByText('Pearson r', { exact: true }).locator('..').locator('strong').innerText(),
  )
  await click(page, 'SigCurve SuperPlot :47841')
  await page.getByPlaceholder('Biological replicate ID').fill('replicate')
  const [download] = await Promise.all([page.waitForEvent('download'), click(page, 'JSON')])
  const { readFile } = await import('node:fs/promises')
  const data = JSON.parse(await readFile(await download.path(), 'utf8'))
  expect(data.metricChannel).toMatch(/GFP.*mCherry/)
  expect(data.tables[0].columns[0].values[0]).toBeCloseTo(shown, 4)
})

test('AI Studio offers valid installer hosts and manual MCP setup for other clients', async ({ page }) => {
  await page.evaluate(() => {
    let value = ''
    Object.defineProperty(navigator, 'clipboard', {
      value: {
        writeText: async (text: string) => {
          value = text
        },
        readText: async () => value,
      },
    })
  })
  await click(page, 'AI Studio')
  await click(page, 'cursor')
  const config = JSON.parse(await page.locator('.steps pre').innerText())
  expect(config.mcpServers.pixelogy.args).toEqual(['mcp', 'stdio', '--privacy', 'open'])
  await click(page, 'codex')
  await expect(page.locator('.steps pre')).toHaveText('pixelogy install-agent --host codex')
  await expect.poll(() => page.evaluate(() => navigator.clipboard.readText())).toContain('--host codex')
})

test('Reviewer flags saturation and leaves unavailable cross-panel checks open', async ({ page }) => {
  await click(page, samples[0])
  await click(page, 'Reviewer #2')
  await expect(page.locator('.score')).toContainText('Rust WASM')
  await expect(page.locator('.rule').first()).toContainText('192 saturated')
  await expect(page.locator('.rule').nth(8)).toContainText('warn')
  await expect(page.locator('.rule').last()).toContainText('warn')
})

test('missing loader is visible and leaves synthetic data usable', async ({ page }) => {
  await page.route('**/pixelogy_wasm.js*', (route) => route.abort())
  await page.reload()
  await expect(page.getByText('Local JS fallback')).toBeVisible()
  await click(page, samples[0])
  await expect(page.locator('.engine')).toContainText('Synthetic · JS')
  await click(page, 'Analysis')
  await click(page, 'Auto-detect lanes & bands')
  await expect(page.locator('.overlay .Lane')).toHaveCount(9)
})

test('macOS Overlay header 78px safe-zone, data-tauri-drag-region, and fullscreen inset collapse', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1280, height: 720 })
  await click(page, samples[0])
  await page.evaluate(() => document.documentElement.classList.add('tauri-macos'))
  const headerMetrics = await page.evaluate(() => {
    const header = document.querySelector('header')!
    const brand = document.querySelector('.brand')!
    const search = document.querySelector('header .search')!
    const right = document.querySelector('.header-right')!
    const buttonsWithDrag = Array.from(header.querySelectorAll('button, input, select')).filter((el) =>
      el.hasAttribute('data-tauri-drag-region'),
    ).length
    return {
      padLeft: parseFloat(getComputedStyle(header).paddingLeft),
      brandLeft: brand.getBoundingClientRect().left,
      searchLeft: search.getBoundingClientRect().left,
      searchRight: search.getBoundingClientRect().right,
      rightLeft: right.getBoundingClientRect().left,
      overflow: document.documentElement.scrollWidth - innerWidth,
      headerDrag: header.hasAttribute('data-tauri-drag-region'),
      brandDrag: brand.hasAttribute('data-tauri-drag-region'),
      buttonsWithDrag,
    }
  })
  expect(headerMetrics.padLeft).toBeGreaterThanOrEqual(90) // 14px + 78px safe zone
  expect(headerMetrics.brandLeft).toBeGreaterThanOrEqual(78) // strictly clear of macOS traffic lights
  expect(headerMetrics.searchRight).toBeLessThanOrEqual(headerMetrics.rightLeft + 1)
  expect(headerMetrics.overflow).toBe(0)
  expect(headerMetrics.headerDrag).toBe(true)
  expect(headerMetrics.brandDrag).toBe(true)
  expect(headerMetrics.buttonsWithDrag).toBe(0)

  // Fullscreen collapses inset cleanly
  await page.evaluate(() => document.documentElement.classList.add('tauri-fullscreen'))
  const fullPad = await page.evaluate(() =>
    parseFloat(getComputedStyle(document.querySelector('header')!).paddingLeft),
  )
  expect(fullPad).toBeLessThan(30)
})

test('interactive histogram B&C, 8-point ROI resize handles, rich ROI manager, and synchronized split-channel grid', async ({
  page,
}) => {
  await click(page, samples[2])
  await expect(page.locator('.engine')).toContainText(/webgpu|webgl2|canvas2d/)

  // 1. Interactive histogram B&C + inline numeric inputs
  const hist = page.locator('.hist-bc')
  await expect(hist).toBeVisible()
  const maxInput = page.getByLabel('Max value')
  const beforeMax = await maxInput.inputValue()
  const hb = (await hist.boundingBox())!
  await page.mouse.move(hb.x + hb.width * 0.9, hb.y + hb.height / 2)
  await page.mouse.down()
  await page.mouse.move(hb.x + hb.width * 0.6, hb.y + hb.height / 2, { steps: 5 })
  await page.mouse.up()
  expect(await maxInput.inputValue()).not.toEqual(beforeMax)

  // 2. Draw Rectangle ROI -> verify 8 resize handles -> drag SE handle -> verify Rich ROI Manager
  await click(page, 'Rectangle')
  const vb = (await page.locator('.viewport').boundingBox())!
  const cx = vb.x + vb.width / 2
  const cy = vb.y + vb.height / 2
  await page.mouse.move(cx - 40, cy - 40)
  await page.mouse.down()
  await page.mouse.move(cx + 20, cy + 20, { steps: 4 })
  await page.mouse.up()
  await expect(page.locator('.overlay .roi-handle')).toHaveCount(8)

  const se = page.locator('.overlay .roi-handle[data-handle="se"]')
  const widthBefore = Number(await page.locator('.overlay .chosen rect').getAttribute('width'))
  const seb = (await se.boundingBox())!
  await page.mouse.move(seb.x + 3, seb.y + 3)
  await page.mouse.down()
  await page.mouse.move(seb.x + 25, seb.y + 25, { steps: 4 })
  await page.mouse.up()

  expect(Number(await page.locator('.overlay .chosen rect').getAttribute('width'))).toBeGreaterThan(
    widthBefore,
  )
  await page.locator('.tabs button', { hasText: 'ROIs' }).click()
  await expect(page.getByLabel('ROI name')).toBeVisible()
  await page.getByLabel('ROI name').fill('Puncta ROI')
  await expect(page.locator('.roi-list')).toContainText('Puncta ROI')
  await page.getByLabel('Color #0072B2').click()
  await expect(page.locator('.overlay .chosen')).toHaveCSS('stroke', 'rgb(0, 114, 178)')
  await click(page, 'BG')
  await expect(page.locator('.roi-list')).toContainText('[BG]')
  await click(page, 'Hide Puncta ROI')
  await expect(page.locator('.overlay .chosen')).toHaveCount(0)
  await click(page, 'Show Puncta ROI')
  const x = Number(await page.locator('.overlay .chosen rect').getAttribute('x'))
  await page.keyboard.press('Shift+ArrowRight')
  expect(Number(await page.locator('.overlay .chosen rect').getAttribute('x'))).toBeGreaterThan(x)
  await page.keyboard.press('Delete')
  await expect(page.locator('.overlay .chosen')).toHaveCount(0)

  // 3. Synchronized Split-Channel Grid (Shift+S)
  await click(page, 'Split channels (⇧S)')
  await expect(page.locator('.split-grid .split-tile canvas')).toHaveCount(5) // 4 visible channels + Merge
  await click(page, 'Split channels (⇧S)')
  await expect(page.locator('.split-grid')).toHaveCount(0)
})

test('Reviewer #2 Ask AI deep-link and structured Copilot workflows', async ({ page }) => {
  await click(page, samples[0])
  await click(page, 'Reviewer #2')
  await expect(page.locator('.score')).toContainText('Rust WASM')
  const askBtn = page.getByRole('button', { name: 'Ask AI about INT-001' })
  await expect(askBtn).toBeVisible()
  await askBtn.click()
  await expect(dialog(page)).toContainText('Copilot')
  await expect(page.locator('.reply').first()).toContainText('INT-001')

  // Guided structured workflows: Diagnose image & Draft Methods
  await click(page, 'Diagnose image')
  await expect(page.locator('.reply').last()).toContainText('Dimensions')
  await click(page, 'Draft Methods')
  await expect(dialog(page)).toContainText('[N = ? biological replicates]')
})

test('real-data bench drops classify accurately and display native sourceDtype badges', async ({ page }) => {
  const realRoot = '/tmp/pixelogy-real-data'
  test.skip(!fs.existsSync(realRoot), 'Real-data corpus not present in /tmp/pixelogy-real-data')

  const cases: Array<{ rel: string; expectedMode: string; expectedDtype: string; expectedLut?: string }> = [
    { rel: 'fluorescence/FluorescentCells.tif', expectedMode: 'Fluorescence', expectedDtype: 'u8' },
    { rel: 'blot/gel.tif', expectedMode: 'Blot & Gel', expectedDtype: 'u8', expectedLut: 'grays' },
    { rel: 'histology/ihc_hdab.tif', expectedMode: 'Histology', expectedDtype: 'u8' },
    { rel: 'histology/CMU-1-Small-Region.svs', expectedMode: 'Histology', expectedDtype: 'u8' },
  ]

  for (const c of cases) {
    const full = `${realRoot}/${c.rel}`
    if (!fs.existsSync(full)) continue
    await page.locator('input[type=file]').setInputFiles(full)
    await expect(page.locator('.image-label')).toContainText(`· ${c.expectedDtype}`)
    await expect(page.locator('.mode-switch')).toContainText(c.expectedMode)
    if (c.expectedLut) {
      await expect(page.locator('aside select').first()).toHaveValue(c.expectedLut)
    }
  }
})

test('real-data regressions: 16-bit RGB fluorescence hela-cells renders bright and companion OME-TIFF opens cleanly', async ({
  page,
}) => {
  const realRoot = '/tmp/pixelogy-real-data'
  const helaPath = `${realRoot}/multiplex/hela-cells.tif`
  const omeC0Path = `${realRoot}/fluorescence/tubhiswt_C0_TP0.ome.tif`
  const omeC1Path = `${realRoot}/fluorescence/tubhiswt_C1_TP0.ome.tif`
  test.skip(
    !fs.existsSync(helaPath) || !fs.existsSync(omeC0Path),
    'Real-data regression fixtures not present in /tmp/pixelogy-real-data',
  )

  // 1. 16-bit RGB fluorescence with 12-bit peak (4095) & embedded [165, 2832] must NOT lock to [0, 65535]
  await page.locator('input[type=file]').setInputFiles(helaPath)
  await expect(page.locator('.image-label')).toContainText('672 × 512')
  await expect(page.locator('.image-label')).toContainText('· u16')
  await expect(page.locator('.mode-switch')).toContainText('Fluorescence')
  await expect(page.locator('.engine')).toContainText(/webgpu|webgl2|canvas2d/)

  const maxVal = Number(await page.getByLabel('Max value').inputValue())
  expect(maxVal).toBeGreaterThan(0)
  expect(maxVal).toBeLessThan(5000)

  // Verify the rendered viewport pixels are genuinely bright multi-color fluorescence (not near-black [2,1.6,2.1])
  const shot = await page.locator('.viewport').screenshot()
  const statsRgb = await page.evaluate(async (b64) => {
    const img = new Image()
    img.src = 'data:image/png;base64,' + b64
    await img.decode()
    const c = document.createElement('canvas')
    c.width = img.width
    c.height = img.height
    const ctx = c.getContext('2d')!
    ctx.drawImage(img, 0, 0)
    const { data } = ctx.getImageData(
      Math.floor(c.width * 0.2),
      Math.floor(c.height * 0.2),
      Math.floor(c.width * 0.6),
      Math.floor(c.height * 0.6),
    )
    let r = 0,
      g = 0,
      b = 0,
      peak = 0
    const n = data.length / 4
    for (let i = 0; i < data.length; i += 4) {
      r += data[i]!
      g += data[i + 1]!
      b += data[i + 2]!
      peak = Math.max(peak, data[i]!, data[i + 1]!, data[i + 2]!)
    }
    return { meanR: r / n, meanG: g / n, meanB: b / n, peak }
  }, shot.toString('base64'))
  expect(statsRgb.meanR).toBeGreaterThan(10)
  expect(statsRgb.meanG).toBeGreaterThan(10)
  expect(statsRgb.meanB).toBeGreaterThan(10)
  expect(statsRgb.peak).toBeGreaterThan(150)

  // 2. Single-file drop of companion OME-TIFF (size_c=2, size_t=43 declared, only C0/TP0 present) opens cleanly
  await page.locator('input[type=file]').setInputFiles(omeC0Path)
  await expect(page.locator('.image-label')).toContainText('512 × 512')
  await expect(page.locator('.image-label')).toContainText('· u8')
  await expect(page.locator('.engine')).toContainText('partial companion')
  await expect(page.locator('.engine')).toContainText(/webgpu|webgl2|canvas2d/)
  await expect(page.locator('body')).not.toContainText('Incomplete co-registered stack')
  await expect(page.locator('.channels')).toContainText('Channel 0')

  // Also verify sparse non-zero channel index (C1 only, without C0) unpacks cleanly
  if (fs.existsSync(omeC1Path)) {
    await page.locator('input[type=file]').setInputFiles(omeC1Path)
    await expect(page.locator('.image-label')).toContainText('512 × 512')
    await expect(page.locator('.engine')).toContainText('partial companion')
    await expect(page.locator('body')).not.toContainText('Incomplete co-registered stack')
    await expect(page.locator('.channels')).toContainText('Channel 1')
  }
})
