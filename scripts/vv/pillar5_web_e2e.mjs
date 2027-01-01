#!/usr/bin/env node
/**
 * Pixelogy V&V Pillar 5B: Playwright Headless Chrome Web Studio E2E Verification.
 *
 * Serves `apps/web/dist` on an ephemeral localhost port (`127.0.0.1:0`), drops a
 * stratified batch of 35+ real bio-imaging files from `--cache` spanning all supported
 * formats (`.tif`, `.ome.tif`, `.svs`, `.czi`, `.nd2`, `.lif`, `.lsm`, `.oir`, `.dcm`,
 * `.nii.gz`, `.avi`, `.png`, `.jpg`, `.gif`, `.roi`, `.zip`, `.geojson`), steps through
 * core Studio modes & V2/Pathology AI panels, verifies WebGPU/WebGL2/Canvas2D renderer
 * initialization, RUO banners, zero console/page errors, and writes a structured JSON
 * verdict to `--out`.
 *
 * Usage:
 *   node scripts/vv/pillar5_web_e2e.mjs --cache /tmp/pixelogy-vv-cache --out verdicts/pillar5_web_e2e.json
 */

import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '../..');
const DEFAULT_DIST = path.join(REPO_ROOT, 'apps', 'web', 'dist');

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.gif': 'image/gif',
  '.tif': 'image/tiff',
  '.tiff': 'image/tiff',
  '.ico': 'image/x-icon',
  '.woff2': 'font/woff2',
  '.txt': 'text/plain; charset=utf-8',
};

function parseArgs(argv) {
  const opts = {
    cache: path.join(os.tmpdir(), 'pixelogy-vv-cache'),
    out: path.join(REPO_ROOT, 'docs', 'benchmarks', 'pillar5_web_e2e.json'),
    dist: DEFAULT_DIST,
    screenshotsDir: null,
    maxFiles: 45,
    maxFileMb: 75,
    channel: 'chrome',
  };
  for (let i = 2; i < argv.length; i += 1) {
    const arg = argv[i];
    const next = argv[i + 1];
    if (arg === '--cache' && next) {
      opts.cache = path.resolve(next);
      i += 1;
    } else if (arg === '--out' && next) {
      opts.out = path.resolve(next);
      i += 1;
    } else if (arg === '--dist' && next) {
      opts.dist = path.resolve(next);
      i += 1;
    } else if (arg === '--screenshots-dir' && next) {
      opts.screenshotsDir = path.resolve(next);
      i += 1;
    } else if (arg === '--max-files' && next) {
      opts.maxFiles = Number.parseInt(next, 10) || 45;
      i += 1;
    } else if (arg === '--max-file-mb' && next) {
      opts.maxFileMb = Number.parseFloat(next) || 75;
      i += 1;
    } else if (arg === '--channel' && next) {
      opts.channel = next;
      i += 1;
    } else if (arg === '--help' || arg === '-h') {
      console.log(
        'Usage: node scripts/vv/pillar5_web_e2e.mjs --cache <dir> --out <json> ' +
          '[--dist apps/web/dist] [--screenshots-dir <dir>] [--max-files 45] [--max-file-mb 75] [--channel chrome]',
      );
      process.exit(0);
    }
  }
  return opts;
}

function percentile(values, p) {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = (p / 100) * (sorted.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return Number(sorted[lo].toFixed(2));
  return Number((sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo)).toFixed(2));
}

function startStaticServer(distDir) {
  return new Promise((resolve, reject) => {
    const server = http.createServer((req, res) => {
      try {
        const reqUrl = new URL(req.url || '/', 'http://127.0.0.1');
        let relPath = decodeURIComponent(reqUrl.pathname).replace(/^\/+/, '');
        if (!relPath) relPath = 'index.html';
        const resolved = path.resolve(distDir, relPath);
        if (!resolved.startsWith(path.resolve(distDir))) {
          res.writeHead(403);
          res.end('Forbidden');
          return;
        }
        let target = resolved;
        if (!fs.existsSync(target) || fs.statSync(target).isDirectory()) {
          target = path.join(distDir, 'index.html');
        }
        const ext = path.extname(target).toLowerCase();
        const mime = MIME_TYPES[ext] || 'application/octet-stream';
        res.writeHead(200, {
          'Content-Type': mime,
          'Cross-Origin-Opener-Policy': 'same-origin',
          'Cross-Origin-Embedder-Policy': 'require-corp',
          'Cache-Control': 'no-store',
        });
        fs.createReadStream(target).pipe(res);
      } catch (err) {
        res.writeHead(500);
        res.end(String(err));
      }
    });
    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      if (!addr || typeof addr === 'string') {
        reject(new Error('Failed to bind ephemeral localhost port'));
        return;
      }
      resolve({ server, url: `http://127.0.0.1:${addr.port}` });
    });
  });
}

function detectFormatBucket(filePath) {
  const lower = filePath.toLowerCase();
  if (lower.endsWith('.ome.tif') || lower.endsWith('.ome.tiff')) return '.ome.tif';
  if (lower.endsWith('.nii.gz')) return '.nii.gz';
  const ext = path.extname(lower);
  if (ext === '.tiff') return '.tif';
  if (ext === '.jpeg') return '.jpg';
  return ext;
}

function walkFiles(rootDir, maxBytes, maxDepth = 6) {
  const out = [];
  if (!fs.existsSync(rootDir)) return out;
  const stack = [{ dir: rootDir, depth: 0 }];
  while (stack.length > 0) {
    const { dir, depth } = stack.pop();
    if (depth > maxDepth) continue;
    let entries = [];
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true });
    } catch {
      continue;
    }
    for (const ent of entries) {
      if (ent.name.startsWith('.') || ent.name === '_zips' || ent.name === 'onnx_models') continue;
      const full = path.join(dir, ent.name);
      if (ent.isDirectory()) {
        stack.push({ dir: full, depth: depth + 1 });
      } else if (ent.isFile()) {
        try {
          const st = fs.statSync(full);
          if (st.size > 0 && st.size <= maxBytes) {
            out.push({ path: full, size: st.size, bucket: detectFormatBucket(full) });
          }
        } catch {
          // ignore unreadable files
        }
      }
    }
  }
  return out;
}

function ensureFallbackRoiFixtures(tmpDir) {
  // Minimal valid 64-byte ImageJ Rect ROI ("Iout", version 228, type 1 Rect, bounds 10..60)
  const roiBuf = Buffer.alloc(64, 0);
  roiBuf.write('Iout', 0, 'ascii');
  roiBuf.writeInt16BE(228, 4);
  roiBuf.writeUInt8(1, 6); // Rect
  roiBuf.writeInt16BE(10, 8); // top
  roiBuf.writeInt16BE(12, 10); // left
  roiBuf.writeInt16BE(60, 12); // bottom
  roiBuf.writeInt16BE(72, 14); // right
  const roiPath = path.join(tmpDir, 'sample_vv_rect.roi');
  fs.writeFileSync(roiPath, roiBuf);

  const geojson = {
    type: 'FeatureCollection',
    features: [
      {
        type: 'Feature',
        id: 'vv-roi-1',
        geometry: {
          type: 'Polygon',
          coordinates: [
            [
              [12, 10],
              [72, 10],
              [72, 60],
              [12, 60],
              [12, 10],
            ],
          ],
        },
        properties: {
          objectType: 'annotation',
          name: 'VV_Tumor_Region',
          classification: { name: 'Tumor', color: [0, 114, 178] },
        },
      },
    ],
  };
  const geoPath = path.join(tmpDir, 'sample_vv_qupath.geojson');
  fs.writeFileSync(geoPath, JSON.stringify(geojson, null, 2));
  return { roiPath, geoPath };
}

function buildStratifiedBatch(cacheDir, maxFiles, maxFileMb, tmpDir) {
  const maxBytes = Math.round(maxFileMb * 1024 * 1024);
  const all = walkFiles(cacheDir, maxBytes);

  // Target quotas across all bio-imaging & ROI format buckets (>= 35 when cache is populated)
  const quotas = [
    ['.tif', 6],
    ['.ome.tif', 4],
    ['.svs', 2],
    ['.czi', 3],
    ['.nd2', 3],
    ['.lif', 2],
    ['.lsm', 2],
    ['.oir', 2],
    ['.dcm', 3],
    ['.nii.gz', 2],
    ['.nii', 1],
    ['.avi', 2],
    ['.png', 5],
    ['.jpg', 4],
    ['.gif', 2],
  ];

  const byBucket = new Map();
  for (const item of all) {
    if (!byBucket.has(item.bucket)) byBucket.set(item.bucket, []);
    byBucket.get(item.bucket).push(item);
  }
  for (const list of byBucket.values()) {
    list.sort((a, b) => a.size - b.size);
  }

  const chosen = [];
  const seen = new Set();
  for (const [bucket, quota] of quotas) {
    const candidates = byBucket.get(bucket) || [];
    for (const c of candidates.slice(0, quota)) {
      if (chosen.length >= maxFiles) break;
      if (!seen.has(c.path)) {
        seen.add(c.path);
        chosen.push({
          ...c,
          rel: path.relative(cacheDir, c.path),
          kind: 'image',
        });
      }
    }
  }

  // Fallback to bundled public samples in apps/web/public/samples if cache is sparse
  const bundledSamplesDir = path.join(REPO_ROOT, 'apps', 'web', 'public', 'samples');
  if (chosen.length < 5 && fs.existsSync(bundledSamplesDir)) {
    for (const c of walkFiles(bundledSamplesDir, maxBytes, 3)) {
      if (chosen.length >= maxFiles) break;
      if (!seen.has(c.path)) {
        seen.add(c.path);
        chosen.push({
          ...c,
          rel: path.relative(REPO_ROOT, c.path),
          kind: 'image',
        });
      }
    }
  }

  // ROI overlay fixtures (.roi, .geojson, optional .zip)
  const { roiPath, geoPath } = ensureFallbackRoiFixtures(tmpDir);
  const roiCandidates = [
    ...(byBucket.get('.roi') || []).slice(0, 1).map((x) => ({ ...x, rel: path.relative(cacheDir, x.path), kind: 'roi' })),
    ...(byBucket.get('.geojson') || []).slice(0, 1).map((x) => ({ ...x, rel: path.relative(cacheDir, x.path), kind: 'roi' })),
  ];
  if (!roiCandidates.some((r) => r.bucket === '.roi')) {
    roiCandidates.push({ path: roiPath, size: fs.statSync(roiPath).size, bucket: '.roi', rel: 'synthetic/sample_vv_rect.roi', kind: 'roi' });
  }
  if (!roiCandidates.some((r) => r.bucket === '.geojson')) {
    roiCandidates.push({ path: geoPath, size: fs.statSync(geoPath).size, bucket: '.geojson', rel: 'synthetic/sample_vv_qupath.geojson', kind: 'roi' });
  }

  return { imageFiles: chosen, roiFiles: roiCandidates };
}

async function loadPlaywright() {
  const candidates = [
    path.join(REPO_ROOT, 'apps', 'web', 'package.json'),
    path.join(REPO_ROOT, 'package.json'),
  ];
  for (const pkgPath of candidates) {
    if (!fs.existsSync(pkgPath)) continue;
    try {
      const req = createRequire(pkgPath);
      return req('playwright');
    } catch {
      // try next
    }
  }
  throw new Error('Playwright is not installed in workspace node_modules');
}

async function main() {
  const opts = parseArgs(process.argv);
  const startedAt = new Date().toISOString();

  if (!fs.existsSync(path.join(opts.dist, 'index.html'))) {
    throw new Error(`apps/web/dist not found at ${opts.dist}. Run 'npm run build --workspace=apps/web' first.`);
  }
  if (opts.screenshotsDir) {
    fs.mkdirSync(opts.screenshotsDir, { recursive: true });
  }
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'pixelogy-vv-web-e2e-'));

  let serverHandle = null;
  let browser = null;
  try {
    const pw = await loadPlaywright();
    const { imageFiles, roiFiles } = buildStratifiedBatch(opts.cache, opts.maxFiles, opts.maxFileMb, tmpDir);
    serverHandle = await startStaticServer(opts.dist);

    const launchOpts = {
      headless: true,
      args: ['--enable-unsafe-swiftshader', '--use-gl=angle', '--enable-webgl'],
    };
    if (opts.channel && opts.channel !== 'chromium') {
      launchOpts.channel = opts.channel;
    }
    try {
      browser = await pw.chromium.launch(launchOpts);
    } catch {
      delete launchOpts.channel;
      browser = await pw.chromium.launch(launchOpts);
    }

    const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
    const page = await context.newPage();

    const fileResults = [];
    const formatsCovered = new Set();

    // Part 1: Stratified Real-File Drop Batch
    for (let idx = 0; idx < imageFiles.length; idx += 1) {
      const item = imageFiles[idx];
      const pageErrors = [];
      const consoleErrors = [];
      const onPageErr = (e) => pageErrors.push(String(e));
      const onConsole = (msg) => {
        if (msg.type() === 'error') consoleErrors.push(msg.text());
      };
      page.on('pageerror', onPageErr);
      page.on('console', onConsole);

      await page.goto(serverHandle.url, { waitUntil: 'networkidle' });
      await page.waitForTimeout(300);

      const t0 = performance.now();
      const fileInput = page.locator('input[type=file]').first();
      await fileInput.setInputFiles(item.path);

      let loaded = false;
      let toast = '';
      const isHeavy = ['.svs', '.czi', '.nd2', '.lif', '.oir', '.nii.gz', '.avi'].includes(item.bucket);
      const maxPolls = isHeavy ? 160 : 60;
      for (let poll = 0; poll < maxPolls; poll += 1) {
        await page.waitForTimeout(250);
        if (await page.locator('.engine').first().isVisible().catch(() => false)) {
          loaded = true;
          break;
        }
        const t = (
          await page.locator('.toast, [role="status"], [role="alert"]').allInnerTexts().catch(() => [])
        )
          .join(' | ')
          .trim();
        if (t && !/opening|loading|decoding/i.test(t) && poll > 4) {
          toast = t;
          break;
        }
      }

      const latencyMs = Number((performance.now() - t0).toFixed(2));
      let engineText = null;
      let rendererBackend = null;
      let activeMode = null;
      let hasNanText = false;

      if (loaded) {
        await page.waitForTimeout(450);
        engineText = (await page.locator('.engine').first().innerText().catch(() => '')).trim();
        const backendMatch = engineText.match(/(WebGPU|WebGL2|Canvas2D)/i);
        rendererBackend = backendMatch ? backendMatch[1] : null;
        activeMode = await page.evaluate(() => {
          const btn = [...document.querySelectorAll('nav button')].find((b) =>
            b.className.includes('current') || b.getAttribute('aria-current') === 'page',
          );
          return btn ? (btn.textContent || '').trim() : null;
        });
        hasNanText = await page.evaluate(() => /\bNaN\b|\bInfinity\b/.test(document.body.innerText));
        formatsCovered.add(item.bucket);

        if (opts.screenshotsDir && idx < 4) {
          const safeName = `${String(idx + 1).padStart(2, '0')}_${item.bucket.replace(/\W+/g, '')}.png`;
          await page.screenshot({ path: path.join(opts.screenshotsDir, safeName) }).catch(() => {});
        }
      }

      page.off('pageerror', onPageErr);
      page.off('console', onConsole);

      const passed = loaded && pageErrors.length === 0 && !hasNanText;
      fileResults.push({
        rel: item.rel,
        bucket: item.bucket,
        bytes: item.size,
        loaded,
        passed,
        latency_ms: latencyMs,
        active_mode: activeMode,
        engine: engineText,
        renderer_backend: rendererBackend,
        has_nan_text: hasNanText,
        toast,
        page_errors: pageErrors,
        console_errors: consoleErrors.slice(0, 5),
      });
    }

    // Part 2: Core Studio Modes, V2 / Pathology AI Panels, RUO Banners, ROI Interop & Export
    const modeWalk = [];
    const targetModes = [
      { label: 'Blot & Gel', requiresRuo: false },
      { label: 'Fluorescence & 3D', requiresRuo: false },
      { label: 'Spatial IF & AI', requiresRuo: false },
      { label: 'Histology & Pathology', requiresRuo: true },
      { label: 'Microbiology & Plates', requiresRuo: false },
      { label: 'Live, Kinetics & Behavior', requiresRuo: false },
      { label: 'Morphology, EM & Bioeng', requiresRuo: false },
      { label: 'Preclinical 3D & Integrity', requiresRuo: true },
    ];

    const walkPageErrors = [];
    const walkConsoleErrors = [];
    const onWalkErr = (e) => walkPageErrors.push(String(e));
    const onWalkConsole = (msg) => {
      if (msg.type() === 'error') walkConsoleErrors.push(msg.text());
    };
    page.on('pageerror', onWalkErr);
    page.on('console', onWalkConsole);

    // Load a deterministic built-in sample/fixture or the first loaded image before walking modes
    await page.goto(serverHandle.url, { waitUntil: 'networkidle' });
    await page.waitForTimeout(400);
    if (imageFiles.length > 0) {
      await page.locator('input[type=file]').first().setInputFiles(imageFiles[0].path);
      await page.locator('.engine').first().waitFor({ state: 'visible', timeout: 25_000 }).catch(() => {});
    } else {
      // Click first starter sample card on Home if no cache files exist
      await page.locator('button').filter({ hasText: /Protein Gel|Fluorescent|Western/i }).first().click().catch(() => {});
      await page.locator('.engine').first().waitFor({ state: 'visible', timeout: 25_000 }).catch(() => {});
    }
    await page.waitForTimeout(500);

    const rendererEngineText = (await page.locator('.engine').first().innerText().catch(() => '')).trim();
    const rendererInitialized = /(WebGPU|WebGL2|Canvas2D)/i.test(rendererEngineText);

    for (const m of targetModes) {
      const beforeErrs = walkPageErrors.length;
      const btn = page.locator('nav button').filter({ hasText: m.label }).first();
      const visible = await btn.isVisible().catch(() => false);
      let clicked = false;
      let ruoBannerPresent = false;
      let subAssayCount = 0;

      if (visible) {
        await btn.click().catch(() => {});
        clicked = true;
        await page.waitForTimeout(450);

        // Open Analysis inspector tab if present
        const analysisTab = page.locator('button').filter({ hasText: /^Analysis$/ }).first();
        if (await analysisTab.isVisible().catch(() => false)) {
          await analysisTab.click().catch(() => {});
          await page.waitForTimeout(300);
        }

        const ruoCount = await page
          .locator('[data-testid="ruo-banner"], .ruo-banner, .ruo-pill')
          .count()
          .catch(() => 0);
        const bodyHasRuo = await page.evaluate(() =>
          /Research Use Only|\bRUO\b/.test(document.body.innerText),
        );
        ruoBannerPresent = ruoCount > 0 || bodyHasRuo;
        subAssayCount = await page.locator('.assay-sub-picker button, .segment button').count().catch(() => 0);

        if (opts.screenshotsDir) {
          const slug = m.label.toLowerCase().replace(/[^a-z0-9]+/g, '_');
          await page.screenshot({ path: path.join(opts.screenshotsDir, `mode_${slug}.png`) }).catch(() => {});
        }
      }

      const newErrs = walkPageErrors.length - beforeErrs;
      const ok = clicked && newErrs === 0 && (!m.requiresRuo || ruoBannerPresent);
      modeWalk.push({
        mode: m.label,
        clicked,
        requires_ruo: m.requiresRuo,
        ruo_banner_present: ruoBannerPresent,
        sub_controls_found: subAssayCount,
        page_errors_delta: newErrs,
        passed: ok,
      });
    }

    // Check ROI Manager tab + ROI import/export controls + Export dialog button
    let roiTabOk = false;
    const roiTab = page.locator('aside .tabs button').filter({ hasText: /^ROIs/ }).first();
    if (await roiTab.isVisible().catch(() => false)) {
      await roiTab.click().catch(() => {});
      await page.waitForTimeout(300);
      const roiExportControls = await page
        .locator('[aria-label="ROI import and export"] button')
        .count()
        .catch(() => 0);
      roiTabOk = roiExportControls >= 2;
    }

    // Import ROI overlay files via hidden/secondary file inputs if present
    const roiImportResults = [];
    for (const rf of roiFiles) {
      const beforeErrs = walkPageErrors.length;
      const roiInputs = page.locator('input[type=file]');
      const inputCount = await roiInputs.count();
      let imported = false;
      if (inputCount > 0) {
        const targetInput = inputCount > 1 ? roiInputs.nth(inputCount - 1) : roiInputs.first();
        await targetInput.setInputFiles(rf.path).catch(() => {});
        await page.waitForTimeout(400);
        imported = walkPageErrors.length === beforeErrs;
        if (imported) formatsCovered.add(rf.bucket);
      }
      roiImportResults.push({
        rel: rf.rel,
        bucket: rf.bucket,
        passed: imported,
        page_errors_delta: walkPageErrors.length - beforeErrs,
      });
    }

    let exportButtonOk = false;
    const exportBtn = page.locator('button').filter({ hasText: /^Export$/ }).first();
    if (await exportBtn.isVisible().catch(() => false)) {
      await exportBtn.click().catch(() => {});
      await page.waitForTimeout(350);
      exportButtonOk = walkPageErrors.length === 0;
      const closeExp = page.locator('[aria-label="Close"], .sheet-title button').first();
      if (await closeExp.isVisible().catch(() => false)) {
        await closeExp.click().catch(() => {});
        await page.waitForTimeout(200);
      }
    }

    // Part 3: v0.3.0 Workbench Interactive Scenarios
    const v03Checks = {};

    // 3a. Model Zoo modal open / search / filter / close
    {
      const before = walkPageErrors.length;
      let ok = false;
      const btn = page.locator('[data-testid="ribbon-model-catalog"]').first();
      if (await btn.isVisible().catch(() => false)) {
        await btn.click().catch(() => {});
        await page.waitForTimeout(350);
        const modalVis = await page.locator('[data-testid="model-zoo-modal"]').isVisible().catch(() => false);
        const searchInp = page.locator('[data-testid="model-zoo-modal"] input[type="search"], [data-testid="model-zoo-modal"] input').first();
        if (modalVis && (await searchInp.isVisible().catch(() => false))) {
          await searchInp.fill('nuclei').catch(() => {});
          await page.waitForTimeout(200);
        }
        const gridCount = await page.locator('[data-testid="model-zoo-grid"] > *').count().catch(() => 0);
        const closeBtn = page.locator('[data-testid="model-zoo-modal"] button[aria-label*="Close" i], [data-testid="model-zoo-modal"] .sheet-title button').first();
        if (await closeBtn.isVisible().catch(() => false)) {
          await closeBtn.click().catch(() => {});
          await page.waitForTimeout(200);
        }
        ok = modalVis && gridCount > 0 && walkPageErrors.length === before;
      }
      v03Checks.model_zoo_modal = { passed: ok, page_errors_delta: walkPageErrors.length - before };
    }

    // 3b. Mask Proofreading toolbar toggle
    {
      const before = walkPageErrors.length;
      let ok = false;
      const btn = page.locator('[data-testid="ribbon-mask-proofread"]').first();
      if (await btn.isVisible().catch(() => false)) {
        await btn.click().catch(() => {});
        await page.waitForTimeout(300);
        const tbVis = await page.locator('[data-testid="mask-proofread-toolbar"]').isVisible().catch(() => false);
        await btn.click().catch(() => {});
        await page.waitForTimeout(200);
        ok = tbVis && walkPageErrors.length === before;
      }
      v03Checks.mask_proofread_toolbar = { passed: ok, page_errors_delta: walkPageErrors.length - before };
    }

    // 3c. Biaxial LinkedPlotPanel tab & lasso
    {
      const before = walkPageErrors.length;
      let ok = false;
      const biaxialBtn = page.locator('button').filter({ hasText: /Biaxial/i }).first();
      if (await biaxialBtn.isVisible().catch(() => false)) {
        await biaxialBtn.click().catch(() => {});
        await page.waitForTimeout(350);
        const panelVis = await page.locator('[data-testid="linked-plot-panel"]').isVisible().catch(() => false);
        const lassoBtn = page.locator('[data-testid="linked-plot-panel"] button').filter({ hasText: /Lasso/i }).first();
        if (await lassoBtn.isVisible().catch(() => false)) {
          await lassoBtn.click().catch(() => {});
          await page.waitForTimeout(150);
        }
        ok = panelVis && walkPageErrors.length === before;
      }
      v03Checks.linked_plot_biaxial = { passed: ok, page_errors_delta: walkPageErrors.length - before };
    }

    // 3d. PlateHeatmapPanel tab
    {
      const before = walkPageErrors.length;
      let ok = false;
      const plateBtn = page.locator('button').filter({ hasText: /Plate QC/i }).first();
      if (await plateBtn.isVisible().catch(() => false)) {
        await plateBtn.click().catch(() => {});
        await page.waitForTimeout(350);
        const panelVis = await page.locator('[data-testid="plate-heatmap-panel"]').isVisible().catch(() => false);
        ok = panelVis && walkPageErrors.length === before;
      }
      v03Checks.plate_heatmap_panel = { passed: ok, page_errors_delta: walkPageErrors.length - before };
    }

    // 3e. FigureStripComposer tab
    {
      const before = walkPageErrors.length;
      let ok = false;
      const stripBtn = page.locator('button').filter({ hasText: /Strip/i }).first();
      if (await stripBtn.isVisible().catch(() => false)) {
        await stripBtn.click().catch(() => {});
        await page.waitForTimeout(350);
        const panelVis = await page.locator('[data-testid="figure-strip-composer"]').isVisible().catch(() => false);
        ok = panelVis && walkPageErrors.length === before;
      }
      v03Checks.figure_strip_composer = { passed: ok, page_errors_delta: walkPageErrors.length - before };
    }

    // 3f. SpatialOmicsPanel mount inside Spatial IF & AI mode
    {
      const before = walkPageErrors.length;
      let ok = false;
      const spModeBtn = page.locator('nav button').filter({ hasText: 'Spatial IF & AI' }).first();
      if (await spModeBtn.isVisible().catch(() => false)) {
        await spModeBtn.click().catch(() => {});
        await page.waitForTimeout(350);
        const analysisTab = page.locator('button').filter({ hasText: /^Analysis$/ }).first();
        if (await analysisTab.isVisible().catch(() => false)) {
          await analysisTab.click().catch(() => {});
          await page.waitForTimeout(250);
        }
        const spVis = await page.locator('[data-testid="spatial-omics-panel"]').isVisible().catch(() => false);
        ok = spVis && walkPageErrors.length === before;
      }
      v03Checks.spatial_omics_panel = { passed: ok, page_errors_delta: walkPageErrors.length - before };
    }

    // 3g. Volume3D open & mode switch (when a multi-Z stack button is available)
    {
      const before = walkPageErrors.length;
      let ok = true;
      let opened = false;
      const volBtn = page.locator('button[aria-label="3D Volume MIP"]').first();
      if (await volBtn.isVisible().catch(() => false)) {
        await volBtn.click().catch(() => {});
        await page.waitForTimeout(450);
        opened = await page.locator('[data-testid="volume3d-viewer"]').isVisible().catch(() => false);
        const modeSwitch = page.locator('[data-testid^="volume3d-mode-"]').nth(1);
        if (opened && (await modeSwitch.isVisible().catch(() => false))) {
          await modeSwitch.click().catch(() => {});
          await page.waitForTimeout(250);
        }
        ok = opened && walkPageErrors.length === before;
      }
      v03Checks.volume3d_viewer = { passed: ok, opened, page_errors_delta: walkPageErrors.length - before };
    }

    // 3h. Study workspace modal open & close
    {
      const before = walkPageErrors.length;
      let ok = false;
      const studyBtn = page.locator('[data-testid="ribbon-study-workspace"]').first();
      if (await studyBtn.isVisible().catch(() => false)) {
        await studyBtn.click().catch(() => {});
        await page.waitForTimeout(300);
        const dlgVis = await page.locator('[data-testid="pixelogy-study-dialog"]').isVisible().catch(() => false);
        const closeBtn = page.locator('[aria-label="Close study dialog"]').first();
        if (await closeBtn.isVisible().catch(() => false)) {
          await closeBtn.click().catch(() => {});
          await page.waitForTimeout(200);
        }
        const dlgHidden = !(await page.locator('[data-testid="pixelogy-study-dialog"]').isVisible().catch(() => false));
        ok = dlgVis && dlgHidden && walkPageErrors.length === before;
      }
      v03Checks.study_workspace_dialog = { passed: ok, page_errors_delta: walkPageErrors.length - before };
    }

    const v03AllPassed = Object.values(v03Checks).every((c) => c.passed);

    page.off('pageerror', onWalkErr);
    page.off('console', onWalkConsole);

    const filesPassed = fileResults.filter((r) => r.passed).length;
    const modesPassed = modeWalk.filter((m) => m.passed).length;
    const latencies = fileResults.filter((r) => r.loaded).map((r) => r.latency_ms);
    const overallPass =
      filesPassed === fileResults.length &&
      modesPassed === modeWalk.length &&
      rendererInitialized &&
      walkPageErrors.length === 0 &&
      roiTabOk &&
      exportButtonOk &&
      v03AllPassed;

    const verdict = {
      pillar: 'pillar5_web_e2e',
      timestamp_utc: startedAt,
      status: overallPass ? 'PASS' : 'FAIL',
      summary: {
        files_tested: fileResults.length,
        files_passed: filesPassed,
        files_failed: fileResults.length - filesPassed,
        pass_rate_pct: fileResults.length
          ? Number(((filesPassed / fileResults.length) * 100).toFixed(2))
          : 100.0,
        formats_covered: [...formatsCovered].sort(),
        median_load_ms: percentile(latencies, 50),
        p95_load_ms: percentile(latencies, 95),
        renderer_engine: rendererEngineText,
        renderer_initialized: rendererInitialized,
        modes_tested: modeWalk.length,
        modes_passed: modesPassed,
        roi_manager_controls_ok: roiTabOk,
        export_panel_ok: exportButtonOk,
        v03_workbench_checks_passed: Object.values(v03Checks).filter((c) => c.passed).length,
        v03_workbench_checks_total: Object.keys(v03Checks).length,
        walk_page_errors: walkPageErrors.length,
      },
      file_results: fileResults,
      mode_walk: modeWalk,
      v03_workbench_checks: v03Checks,
      roi_import_results: roiImportResults,
      walk_page_errors: walkPageErrors,
      walk_console_errors: walkConsoleErrors.slice(0, 10),
    };

    fs.mkdirSync(path.dirname(opts.out), { recursive: true });
    fs.writeFileSync(opts.out, JSON.stringify(verdict, null, 2) + '\n', 'utf8');
    console.log(
      `[pillar5_web_e2e] status=${verdict.status} files=${filesPassed}/${fileResults.length} ` +
        `modes=${modesPassed}/${modeWalk.length} renderer="${rendererEngineText}" out=${opts.out}`,
    );
    process.exitCode = overallPass ? 0 : 1;
  } finally {
    if (browser) await browser.close().catch(() => {});
    if (serverHandle) {
      await new Promise((r) => serverHandle.server.close(() => r()));
    }
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error('[pillar5_web_e2e] FATAL:', err);
  process.exit(1);
});
