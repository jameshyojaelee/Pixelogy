#!/usr/bin/env node
/**
 * Dependency-ordered npm release & preflight script for @pixelogy/* packages.
 *
 * Usage:
 *   node scripts/publish-npm.mjs --dry-run    # Validate manifests, WASM files, and tarballs locally
 *   node scripts/publish-npm.mjs --publish    # Publish all 6 packages in dependency order (requires npm auth or NODE_AUTH_TOKEN/NPM_TOKEN)
 */
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..');

const PUBLISH_ORDER = [
  'packages/pixelogy-data',
  'packages/pixelogy-gpu',
  'packages/pixelogy-core',
  'packages/plugin-sdk',
  'packages/mcp-server',
  'packages/cli',
];

function parseCliArgs(rawArgs) {
  let doPublish = false;
  let doDryRun = false;
  let distTag = 'latest';

  for (let i = 0; i < rawArgs.length; i += 1) {
    const token = rawArgs[i];
    if (token === '--publish') {
      doPublish = true;
    } else if (token === '--dry-run') {
      doDryRun = true;
    } else if (token === '--tag') {
      const next = rawArgs[i + 1];
      if (!next || next.startsWith('-') || next.trim().length === 0) {
        console.error('Error: --tag requires a non-empty dist-tag value.');
        process.exit(2);
      }
      distTag = next.trim();
      i += 1;
    } else if (token.startsWith('--tag=')) {
      const val = token.slice('--tag='.length).trim();
      if (val.length === 0) {
        console.error('Error: --tag=<tag> requires a non-empty dist-tag value.');
        process.exit(2);
      }
      distTag = val;
    } else {
      console.error(`Error: Unknown argument "${token}". Supported: --dry-run, --publish, --tag <tag>.`);
      process.exit(2);
    }
  }

  if (doPublish && doDryRun) {
    console.error('Error: Specify either --dry-run or --publish, not both.');
    process.exit(2);
  }
  if (!doPublish) {
    doDryRun = true;
  }
  return { doPublish, doDryRun, distTag };
}

const { doPublish, doDryRun, distTag } = parseCliArgs(process.argv.slice(2));

function readJson(filePath) {
  return JSON.parse(fs.readFileSync(filePath, 'utf8'));
}

function runNpm(npmArgs, opts = {}) {
  return execFileSync('npm', npmArgs, {
    cwd: opts.cwd ?? REPO_ROOT,
    env: opts.env ?? process.env,
    encoding: 'utf8',
    stdio: opts.stdio ?? ['ignore', 'pipe', 'pipe'],
  });
}

function collectDistJsFiles(dir, acc = []) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      collectDistJsFiles(full, acc);
    } else if (entry.isFile() && /\.(?:m?js|cjs)$/.test(entry.name)) {
      acc.push(full);
    }
  }
  return acc;
}

function findRuntimeScopedImports(distDir) {
  const imports = new Set();
  const re = /(?:from\s+|import\s*\(\s*)['"](@pixelogy\/[a-z0-9-]+)(?:\/[^'"]*)?['"]/g;
  for (const file of collectDistJsFiles(distDir)) {
    const src = fs.readFileSync(file, 'utf8');
    let match;
    while ((match = re.exec(src)) !== null) {
      imports.add(match[1]);
    }
  }
  return imports;
}

function checkPreflight() {
  const rootPkg = readJson(path.join(REPO_ROOT, 'package.json'));
  const expectedVersion = rootPkg.version;
  console.log(`Preflight checking 6 @pixelogy/* packages at version ${expectedVersion}...`);

  const packages = [];
  for (const relDir of PUBLISH_ORDER) {
    const absDir = path.join(REPO_ROOT, relDir);
    const pkg = readJson(path.join(absDir, 'package.json'));

    if (pkg.version !== expectedVersion) {
      throw new Error(`${pkg.name} version (${pkg.version}) != root package.json (${expectedVersion})`);
    }
    if (pkg.publishConfig?.access !== 'public') {
      throw new Error(`${pkg.name} is missing publishConfig.access = "public"`);
    }
    if (!fs.existsSync(path.join(absDir, 'LICENSE'))) {
      throw new Error(`${pkg.name} is missing LICENSE file in ${relDir}`);
    }
    const distDir = path.join(absDir, 'dist');
    if (!fs.existsSync(distDir)) {
      throw new Error(`${pkg.name} is missing built dist/ directory. Run npm run build first.`);
    }

    const declaredDeps = new Set(Object.keys(pkg.dependencies ?? {}));
    for (const [dep, range] of Object.entries(pkg.dependencies ?? {})) {
      if (dep.startsWith('@pixelogy/') && range !== expectedVersion && range !== `^${expectedVersion}`) {
        throw new Error(`${pkg.name} depends on ${dep}@${range}, expected ${expectedVersion}`);
      }
    }

    // Verify every runtime @pixelogy/* import in dist/ is declared in package.json dependencies
    for (const importedPkg of findRuntimeScopedImports(distDir)) {
      if (importedPkg !== pkg.name && !declaredDeps.has(importedPkg)) {
        throw new Error(
          `${pkg.name} imports "${importedPkg}" in dist/ but omits it from dependencies in ${relDir}/package.json`,
        );
      }
    }

    if (pkg.name === '@pixelogy/data') {
      const wasmDir = path.join(absDir, 'wasm');
      if (fs.existsSync(path.join(wasmDir, '.gitignore'))) {
        throw new Error(`${relDir}/wasm/.gitignore exists and would exclude WASM files from npm pack!`);
      }
      for (const reqFile of ['pixelogy_wasm_bg.wasm', 'pixelogy_wasm.js', 'pixelogy_wasm.d.ts']) {
        if (!fs.existsSync(path.join(wasmDir, reqFile))) {
          throw new Error(`Missing required WASM artifact: ${relDir}/wasm/${reqFile}`);
        }
      }
    }

    const packOut = runNpm(['pack', '--dry-run', '--json'], { cwd: absDir });
    const packInfo = JSON.parse(packOut)[0];
    const packedPaths = new Set((packInfo.files ?? []).map((f) => f.path));

    if (!packedPaths.has('LICENSE')) {
      throw new Error(`${pkg.name} tarball is missing LICENSE`);
    }
    if (pkg.main) {
      const cleanMain = String(pkg.main).replace(/^\.\//, '');
      if (!packedPaths.has(cleanMain)) {
        throw new Error(`${pkg.name} tarball is missing main entry ${cleanMain}`);
      }
    }
    if (pkg.types) {
      const cleanTypes = String(pkg.types).replace(/^\.\//, '');
      if (!packedPaths.has(cleanTypes)) {
        throw new Error(`${pkg.name} tarball is missing types entry ${cleanTypes}`);
      }
    }
    if (pkg.name === '@pixelogy/data') {
      for (const wasmEntry of ['wasm/pixelogy_wasm_bg.wasm', 'wasm/pixelogy_wasm.js', 'wasm/pixelogy_wasm.d.ts']) {
        if (!packedPaths.has(wasmEntry)) {
          throw new Error(`${pkg.name} tarball is missing ${wasmEntry}!`);
        }
      }
    }
    if (pkg.bin) {
      for (const binRel of Object.values(pkg.bin)) {
        const cleanRel = String(binRel).replace(/^\.\//, '');
        if (!packedPaths.has(cleanRel)) {
          throw new Error(`${pkg.name} tarball is missing bin entry ${cleanRel}`);
        }
      }
    }

    const sizeKb = (packInfo.size / 1024).toFixed(1);
    console.log(`  OK  ${pkg.name}@${pkg.version}  (${packInfo.entryCount} files, ${sizeKb} KB packed)`);
    packages.push({ relDir, absDir, pkg, packInfo });
  }
  return packages;
}

function buildAuthEnv() {
  const token = process.env.NODE_AUTH_TOKEN || process.env.NPM_TOKEN;
  if (!token) {
    return { env: process.env, cleanup: () => {} };
  }
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'pixelogy-npm-'));
  const npmrcPath = path.join(tmpDir, '.npmrc');
  fs.writeFileSync(npmrcPath, `//registry.npmjs.org/:_authToken=${token.trim()}\n`, { mode: 0o600 });

  let cleaned = false;
  const doCleanup = () => {
    if (cleaned) return;
    cleaned = true;
    try {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    } catch {
      // Best-effort cleanup
    }
  };
  const onSigInt = () => {
    doCleanup();
    process.exit(130);
  };
  const onSigTerm = () => {
    doCleanup();
    process.exit(143);
  };
  process.once('SIGINT', onSigInt);
  process.once('SIGTERM', onSigTerm);

  return {
    env: { ...process.env, npm_config_userconfig: npmrcPath },
    cleanup: () => {
      process.off('SIGINT', onSigInt);
      process.off('SIGTERM', onSigTerm);
      doCleanup();
    },
  };
}

function isAlreadyPublished(name, version, env) {
  try {
    const out = runNpm(['view', `${name}@${version}`, 'version', '--json'], { env });
    return out.trim().replace(/^"|"$/g, '') === version;
  } catch {
    return false;
  }
}

function main() {
  const packages = checkPreflight();
  if (doDryRun) {
    console.log('\nDry-run preflight PASSED for all 6 @pixelogy/* packages.');
    return;
  }

  const { env, cleanup } = buildAuthEnv();
  try {
    const whoami = runNpm(['whoami'], { env }).trim();
    console.log(`\nAuthenticated to npm as: ${whoami}`);
    for (const { absDir, pkg } of packages) {
      if (isAlreadyPublished(pkg.name, pkg.version, env)) {
        console.log(`  SKIP ${pkg.name}@${pkg.version} (already published on npm)`);
        continue;
      }
      console.log(`  PUB  ${pkg.name}@${pkg.version} (--access public --tag ${distTag})...`);
      runNpm(['publish', '--access', 'public', '--tag', distTag], {
        cwd: absDir,
        env,
        stdio: 'inherit',
      });
      console.log(`  DONE ${pkg.name}@${pkg.version}`);
    }
    console.log('\nAll 6 @pixelogy/* packages published cleanly.');
  } finally {
    cleanup();
  }
}

main();
