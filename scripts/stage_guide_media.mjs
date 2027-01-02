#!/usr/bin/env node
/**
 * Copies the guide's large media into apps/web/dist/guide/media/ after the web build.
 *
 * Run this in the GitHub Pages workflow only. The desktop app embeds apps/web/dist and has a size
 * cap, so these files must not go through apps/web/public or the normal build. Without them the
 * guide shows its built-in offline panel.
 */
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const GUIDE = path.join(ROOT, 'apps', 'web', 'dist', 'guide')
const OUT = path.join(GUIDE, 'media')

const REQUIRED = [
  'assets/pixelogy-commercial.webp',
  'assets/pixelogy-commercial-poster.png',
  'assets/pixelogy-guide-walkthrough.mp4',
  'docs/benchmarks/pixelogy-accuracy-benchmarks.png',
  'docs/benchmarks/pixelogy-forensics-and-speed.png',
  'docs/benchmarks/pixelogy-qualitative-visual-grid.png',
]

const fail = (message) => {
  console.error(`[stage-guide-media] ${message}`)
  process.exit(1)
}

if (!fs.existsSync(path.join(GUIDE, 'index.html'))) {
  fail('apps/web/dist/guide/index.html not found. Run the web build first.')
}

const demos = fs
  .readdirSync(path.join(ROOT, 'assets'))
  .filter((name) => /^demo-.*\.webp$/.test(name))
  .sort()
  .map((name) => `assets/${name}`)

const files = [...REQUIRED, ...demos]
const missing = files.filter((file) => {
  const stat = fs.statSync(path.join(ROOT, file), { throwIfNoEntry: false })
  return !stat?.isFile() || stat.size === 0
})
if (demos.length === 0) missing.push('assets/demo-*.webp')
if (missing.length > 0) fail(`Missing or empty:\n  ${missing.join('\n  ')}`)

fs.mkdirSync(OUT, { recursive: true })
let bytes = 0
for (const file of files) {
  const target = path.join(OUT, path.basename(file))
  fs.copyFileSync(path.join(ROOT, file), target)
  const { size } = fs.statSync(target)
  bytes += size
  console.log(`  ${path.basename(file)}  ${(size / 2 ** 20).toFixed(2)} MiB`)
}
console.log(
  `[stage-guide-media] Staged ${files.length} files, ${(bytes / 2 ** 20).toFixed(2)} MiB, in ${path.relative(ROOT, OUT)}`,
)
