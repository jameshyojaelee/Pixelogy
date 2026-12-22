#!/usr/bin/env node
/**
 * build-ios-module.mjs
 *
 * Builds Pixelogy's decoupled iOS/iPadOS Studio Module for OpenScienceInfra-iOS:
 * 1. Runs Vite build for `@pixelogy/web` with `VITE_OSI_MOBILE=1` (base: "./", main app entrypoint
 *    only, omitting `download/` and `guide/`) into `apps/web/dist-ios/`.
 * 2. Strips any public `guide/` or `download/` assets copied from `apps/web/public/` so the IPA
 *    stays lean.
 * 3. Emits `apps/web/dist-ios/icon.svg` and `apps/web/dist-ios/studio.manifest.json` matching
 *    OpenScienceInfra-iOS `STUDIO_CONTRACT.md` (schemaVersion: 1).
 */
import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const WEB_DIR = path.join(ROOT, 'apps', 'web')
const DIST_IOS = path.join(WEB_DIR, 'dist-ios')
const PKG = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8'))

const wasmLoader = path.join(ROOT, 'packages', 'pixelogy-data', 'wasm', 'pixelogy_wasm.js')
if (!fs.existsSync(wasmLoader)) {
  console.log('[build:ios-module] Building missing Rust WASM package first...')
  execFileSync('npm', ['run', 'build:wasm'], {
    cwd: ROOT,
    stdio: 'inherit',
    env: {
      ...process.env,
      CARGO_INCREMENTAL: '0',
      CARGO_PROFILE_DEV_DEBUG: 'line-tables-only',
    },
  })
}

console.log('[build:ios-module] Building Vite iOS module (VITE_OSI_MOBILE=1) -> apps/web/dist-ios/')
execFileSync('npx', ['vite', 'build'], {
  cwd: WEB_DIR,
  stdio: 'inherit',
  env: {
    ...process.env,
    VITE_OSI_MOBILE: '1',
  },
})

// Omit marketing/guide pages copied from public/ so the mobile bundle stays minimal.
for (const omitted of ['guide', 'download']) {
  const dir = path.join(DIST_IOS, omitted)
  if (fs.existsSync(dir)) {
    fs.rmSync(dir, { recursive: true, force: true })
  }
}

// Copy canonical Pixelogy SVG icon.
const iconCandidates = [
  path.join(ROOT, 'assets', 'icon.svg'),
  path.join(WEB_DIR, 'public', 'pixelogy-icon.svg'),
]
const iconSrc = iconCandidates.find((p) => fs.existsSync(p))
if (!iconSrc) {
  throw new Error('Missing Pixelogy icon.svg (expected assets/icon.svg)')
}
fs.copyFileSync(iconSrc, path.join(DIST_IOS, 'icon.svg'))

// Emit OpenScienceInfra-iOS STUDIO_CONTRACT v1 manifest.
const manifest = {
  schemaVersion: 1,
  slug: 'pixelogy',
  name: 'Pixelogy',
  version: PKG.version,
  discipline: 'biology',
  tagline: 'Bio-imaging, 3D confocal, blots, gels & histology (RUO)',
  replaces: 'Image Lab, Imaris & HALO',
  accentHex: '#fbbf24',
  icon: 'icon.svg',
  entry: 'index.html',
  pluginName: 'pixelogy',
  supportedExtensions: [
    'tif',
    'tiff',
    'btf',
    'ome',
    'czi',
    'nd2',
    'lif',
    'scn',
    'lsm',
    'oir',
    'vsi',
    'oib',
    'svs',
    'qptiff',
    'gel',
    'dcm',
    'nii',
    'dng',
    'png',
    'jpg',
    'jpeg',
    'gif',
    'zarr',
    'roi',
  ],
  handoffIn: ['image/tiff', 'image/png', 'application/vnd.pstash.gel-ladder+json'],
  handoffOut: ['text/csv', 'image/png', 'image/tiff', 'application/pdf'],
  minRamMb: 384,
  supportsApplePencil: true,
  requiresCamera: true,
  requiresVideoExport: false,
  odrPacks: [],
}

const manifestPath = path.join(DIST_IOS, 'studio.manifest.json')
fs.writeFileSync(manifestPath, JSON.stringify(manifest, null, 2) + '\n', 'utf8')

// Strict post-build sanity checks.
for (const required of ['index.html', 'studio.manifest.json', 'icon.svg']) {
  const target = path.join(DIST_IOS, required)
  if (!fs.existsSync(target)) {
    throw new Error(`[build:ios-module] Missing required output file: ${target}`)
  }
}
for (const forbidden of ['download', 'guide']) {
  const dir = path.join(DIST_IOS, forbidden)
  if (fs.existsSync(dir)) {
    throw new Error(`[build:ios-module] Omitted directory still present: ${dir}`)
  }
}

console.log(`[build:ios-module] Ready: ${path.relative(ROOT, DIST_IOS)} (v${manifest.version})`)
