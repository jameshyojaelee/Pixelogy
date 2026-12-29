import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  BIOSUITE_PORTS,
  DesktopRuntimeFileSchema,
  type DesktopRuntimeFile,
  type PrivacyTier,
} from '@pixelogy/data';
import { resolvePixelogyHomeDir } from './privacy.js';
import { MCP_SERVER_VERSION } from './types.js';

export const DEFAULT_MCP_HOST = '127.0.0.1' as const;
export const DEFAULT_MCP_PORT = BIOSUITE_PORTS.pixelogy; // 47851
export const DEFAULT_OSI_VAULT_DIR = path.join(os.homedir(), 'OSI-Vault');

const ALLOWED_CUSTOM_SCHEME_ORIGINS = [
  /^tauri:\/\/localhost$/i,
  /^http:\/\/tauri\.localhost$/i,
  /^https:\/\/tauri\.localhost$/i,
  /^bioimg:\/\/localhost$/i,
  /^http:\/\/bioimg\.localhost$/i,
  /^https:\/\/bioimg\.localhost$/i,
];

const ALLOWED_STATIC_LOOPBACK_PORTS = new Set<number>([
  BIOSUITE_PORTS.flowcyto, // 47831
  BIOSUITE_PORTS.sigcurve, // 47841
  BIOSUITE_PORTS.pixelogy, // 47851
]);

const VITE_DEV_LOOPBACK_PORTS = new Set<number>([
  5173, // Vite dev server
  4173, // Vite preview server
]);

export function assertLoopbackBindHost(host: string): '127.0.0.1' {
  if (host !== '127.0.0.1') {
    throw new Error(
      `Security violation: Pixelogy MCP HTTP server MUST bind strictly to 127.0.0.1 (got "${host}").`,
    );
  }
  return '127.0.0.1';
}

export function isAllowedHostHeader(hostHeader: string | undefined, boundPort: number): boolean {
  if (!hostHeader) {
    return false;
  }
  const normalized = hostHeader.trim().toLowerCase();
  const allowed = new Set([
    `127.0.0.1:${boundPort}`,
    `localhost:${boundPort}`,
    `[::1]:${boundPort}`,
  ]);
  if (boundPort === 80) {
    allowed.add('127.0.0.1');
    allowed.add('localhost');
    allowed.add('[::1]');
  }
  return allowed.has(normalized);
}

export function isAllowedOriginHeader(
  originHeader: string | undefined,
  boundPort?: number,
  options?: { allowDevOrigins?: boolean; env?: NodeJS.ProcessEnv },
): boolean {
  if (originHeader === undefined) {
    // Native CLI / curl / desktop clients legitimately omit Origin
    return true;
  }
  const trimmed = originHeader.trim();
  if (trimmed.length === 0 || trimmed.toLowerCase() === 'null') {
    return false;
  }
  if (ALLOWED_CUSTOM_SCHEME_ORIGINS.some((pattern) => pattern.test(trimmed))) {
    return true;
  }
  const loopbackMatch = /^http:\/\/(?:127\.0\.0\.1|localhost|\[::1\]):(\d{1,5})$/i.exec(trimmed);
  if (!loopbackMatch?.[1]) {
    return false;
  }
  const port = Number.parseInt(loopbackMatch[1], 10);
  if (!Number.isInteger(port) || port <= 0 || port > 65535) {
    return false;
  }
  if (ALLOWED_STATIC_LOOPBACK_PORTS.has(port) || (boundPort !== undefined && port === boundPort)) {
    return true;
  }
  const env = options?.env ?? process.env;
  const allowDevOrigins =
    options?.allowDevOrigins ??
    (env.PIXELOGY_DEV_CORS === '1' ||
      env.PIXELOGY_DEV_CORS === 'true' ||
      env.NODE_ENV === 'development');
  return allowDevOrigins && VITE_DEV_LOOPBACK_PORTS.has(port);
}

export function verifyBearerToken(authHeader: string | undefined, expectedToken: string): boolean {
  if (!authHeader) {
    return false;
  }
  const match = /^Bearer\s+(.+)$/i.exec(authHeader.trim());
  if (!match?.[1]) {
    return false;
  }
  const provided = match[1].trim();
  const expectedBuf = Buffer.from(expectedToken, 'utf8');
  const providedBuf = Buffer.from(provided, 'utf8');
  if (expectedBuf.length !== providedBuf.length) {
    // Perform dummy comparison to keep timing uniform
    crypto.timingSafeEqual(expectedBuf, expectedBuf);
    return false;
  }
  return crypto.timingSafeEqual(expectedBuf, providedBuf);
}

export function ensureMcpToken(
  pixelogyHomeDir?: string,
  options?: { rotate?: boolean },
): { token: string; tokenPath: string } {
  const homeDir = resolvePixelogyHomeDir(pixelogyHomeDir);
  const tokenPath = path.join(homeDir, 'mcp-token');
  assertNoSymlinkComponentsMcp(tokenPath);
  fs.mkdirSync(homeDir, { recursive: true, mode: 0o700 });
  enforceOwnerOnlyDirMode(homeDir);

  let existingLstat: fs.Stats | null = null;
  try {
    existingLstat = fs.lstatSync(tokenPath);
  } catch {
    existingLstat = null;
  }

  if (existingLstat) {
    if (existingLstat.isSymbolicLink() || !existingLstat.isFile()) {
      throw new Error(
        `Security violation: MCP token path "${tokenPath}" must be a regular file (symlinks and special files are rejected).`,
      );
    }
    if (!options?.rotate) {
      const existing = fs.readFileSync(tokenPath, 'utf8').trim();
      if (existing.length >= 32) {
        enforceOwnerOnlyMode(tokenPath);
        return { token: existing, tokenPath };
      }
    }
  }

  const token = crypto.randomBytes(32).toString('hex');
  const tmpPath = `${tokenPath}.tmp.${process.pid}.${crypto.randomBytes(4).toString('hex')}`;
  const createFlags =
    fs.constants.O_WRONLY |
    fs.constants.O_CREAT |
    fs.constants.O_EXCL |
    (fs.constants.O_NOFOLLOW ?? 0);
  try {
    const fd = fs.openSync(tmpPath, createFlags, 0o600);
    try {
      fs.writeFileSync(fd, `${token}\n`, 'utf8');
      fs.fsyncSync(fd);
    } finally {
      fs.closeSync(fd);
    }
    if (options?.rotate) {
      // Per-launch atomic rotation (0600 temp file -> rename over regular token file)
      fs.renameSync(tmpPath, tokenPath);
    } else {
      try {
        fs.linkSync(tmpPath, tokenPath);
      } catch (linkErr) {
        if ((linkErr as NodeJS.ErrnoException).code === 'EEXIST') {
          const lstat = fs.lstatSync(tokenPath);
          if (lstat.isSymbolicLink() || !lstat.isFile()) {
            throw new Error(
              `Security violation: MCP token path "${tokenPath}" must be a regular file (symlinks and special files are rejected).`,
            );
          }
          const winner = fs.readFileSync(tokenPath, 'utf8').trim();
          if (winner.length >= 32) {
            enforceOwnerOnlyMode(tokenPath);
            return { token: winner, tokenPath };
          }
          fs.renameSync(tmpPath, tokenPath);
        } else {
          throw linkErr;
        }
      }
    }
  } finally {
    try {
      if (fs.existsSync(tmpPath)) {
        fs.unlinkSync(tmpPath);
      }
    } catch {
      // ignore cleanup error
    }
  }
  enforceOwnerOnlyMode(tokenPath);
  return { token, tokenPath };
}

/** Generate and atomically persist a fresh per-launch 0600 MCP bearer token (P0-PX-7). */
export function rotateMcpToken(pixelogyHomeDir?: string): { token: string; tokenPath: string } {
  return ensureMcpToken(pixelogyHomeDir, { rotate: true });
}

const MACOS_SYSTEM_ALIASES = new Set(['/var', '/tmp', '/etc']);

/**
 * Rejects any live or dangling symlink along `targetPath` (from `stopAtDir` down to leaf)
 * using `fs.lstatSync` (P0-PX-1).
 */
export function assertNoSymlinkComponentsMcp(targetPath: string, stopAtDir?: string): void {
  const resolved = path.resolve(targetPath);
  const stopResolved = stopAtDir ? path.resolve(stopAtDir) : undefined;
  const parsed = path.parse(resolved);
  const parts = resolved
    .slice(parsed.root.length)
    .split(path.sep)
    .filter((p) => p.length > 0);
  let cur = parsed.root;
  for (const seg of parts) {
    cur = path.join(cur, seg);
    if (process.platform === 'darwin' && MACOS_SYSTEM_ALIASES.has(cur)) continue;
    if (
      stopResolved &&
      cur.length < stopResolved.length &&
      stopResolved.startsWith(`${cur}${path.sep}`)
    ) {
      continue;
    }
    try {
      const st = fs.lstatSync(cur);
      if (st.isSymbolicLink()) {
        throw new Error(
          `SYMLINK_REFUSED: Refusing symlink component "${cur}" while accessing "${targetPath}".`,
        );
      }
    } catch (err) {
      if (err instanceof Error && err.message.startsWith('SYMLINK_REFUSED:')) throw err;
      if ((err as NodeJS.ErrnoException).code === 'ENOENT') continue;
      throw err;
    }
  }
}

/**
 * Atomically writes `content` to `targetPath` (`0600` file, `0700` newly created directories)
 * using `O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW` and refusing any symlink target or ancestor (P0-PX-1).
 */
export function writeAtomicPrivate0600(
  targetPath: string,
  content: string,
  options?: { dirMode?: number; stopAtDir?: string },
): void {
  const resolved = path.resolve(targetPath);
  const dirMode = options?.dirMode ?? 0o700;
  assertNoSymlinkComponentsMcp(resolved, options?.stopAtDir);

  const parentDir = path.dirname(resolved);
  const parsed = path.parse(parentDir);
  let cur = parsed.root;
  for (const seg of parentDir.slice(parsed.root.length).split(path.sep).filter(Boolean)) {
    cur = path.join(cur, seg);
    if (process.platform === 'darwin' && MACOS_SYSTEM_ALIASES.has(cur)) continue;
    try {
      const st = fs.lstatSync(cur);
      if (st.isSymbolicLink() || !st.isDirectory()) {
        throw new Error(`SYMLINK_REFUSED: Refusing symlink or non-directory ancestor "${cur}".`);
      }
    } catch (err) {
      if (err instanceof Error && err.message.startsWith('SYMLINK_REFUSED:')) throw err;
      if ((err as NodeJS.ErrnoException).code === 'ENOENT') {
        fs.mkdirSync(cur, { mode: dirMode });
        enforceOwnerOnlyDirMode(cur);
        continue;
      }
      throw err;
    }
  }

  try {
    const existing = fs.lstatSync(resolved);
    if (existing.isSymbolicLink() || !existing.isFile()) {
      throw new Error(`SYMLINK_REFUSED: Refusing to overwrite symlink or non-regular file "${resolved}".`);
    }
  } catch (err) {
    if (err instanceof Error && err.message.startsWith('SYMLINK_REFUSED:')) throw err;
    if ((err as NodeJS.ErrnoException).code !== 'ENOENT') throw err;
  }

  const createFlags =
    fs.constants.O_WRONLY |
    fs.constants.O_CREAT |
    fs.constants.O_EXCL |
    (fs.constants.O_NOFOLLOW ?? 0);
  const tmpPath = `${resolved}.tmp.${process.pid}.${crypto.randomBytes(6).toString('hex')}`;
  try {
    const fd = fs.openSync(tmpPath, createFlags, 0o600);
    try {
      if (process.platform !== 'win32') {
        fs.fchmodSync(fd, 0o600);
      }
      fs.writeFileSync(fd, content, 'utf8');
      fs.fsyncSync(fd);
    } finally {
      fs.closeSync(fd);
    }
    try {
      const preRename = fs.lstatSync(resolved);
      if (preRename.isSymbolicLink()) {
        throw new Error(`SYMLINK_REFUSED: Target "${resolved}" became a symlink before rename.`);
      }
    } catch (err) {
      if (err instanceof Error && err.message.startsWith('SYMLINK_REFUSED:')) throw err;
    }
    fs.renameSync(tmpPath, resolved);
  } catch (err) {
    try {
      if (fs.lstatSync(tmpPath)) fs.unlinkSync(tmpPath);
    } catch {
      // ignore cleanup error
    }
    throw err;
  }
}

export function writeDesktopRuntimeFile(params: {
  pixelogyHomeDir?: string;
  port: number;
  token: string;
  privacyMode: PrivacyTier;
  pid?: number;
}): { runtimePath: string; runtime: DesktopRuntimeFile } {
  const homeDir = resolvePixelogyHomeDir(params.pixelogyHomeDir);
  const runtimePath = path.join(homeDir, 'desktop-runtime.json');
  assertNoSymlinkComponentsMcp(runtimePath);

  const runtime: DesktopRuntimeFile = DesktopRuntimeFileSchema.parse({
    version: 1,
    app: 'pixelogy',
    appVersion: MCP_SERVER_VERSION,
    pid: params.pid ?? process.pid,
    startedAt: new Date().toISOString(),
    wsUrl: `ws://127.0.0.1:${params.port}`,
    mcpHttpUrl: `http://127.0.0.1:${params.port}/mcp`,
    handoffToken: params.token,
    privacyMode: params.privacyMode,
    protocols: [
      'osi-handoff-v2',
      'sigcurve-handoff-v1',
      'flowcyto-handoff-v1',
      'flowcyto-gate-backsync-v1',
      'pstash-gel-ladder-v1',
      'bioimg-canvas-sync-v1',
    ],
  });

  writeAtomicPrivate0600(runtimePath, `${JSON.stringify(runtime, null, 2)}\n`);
  enforceOwnerOnlyDirMode(homeDir);
  enforceOwnerOnlyMode(runtimePath);

  return { runtimePath, runtime };
}

export function removeDesktopRuntimeFile(pixelogyHomeDir?: string, expectedPid = process.pid): void {
  const homeDir = resolvePixelogyHomeDir(pixelogyHomeDir);
  const runtimePath = path.join(homeDir, 'desktop-runtime.json');
  try {
    const lst = fs.lstatSync(runtimePath);
    if (lst.isSymbolicLink() || !lst.isFile()) {
      return;
    }
    const raw = JSON.parse(fs.readFileSync(runtimePath, 'utf8')) as { pid?: number };
    if (raw.pid === undefined || raw.pid === expectedPid) {
      fs.unlinkSync(runtimePath);
    }
  } catch {
    // Best-effort cleanup
  }
}

export function enforceOwnerOnlyDirMode(dirPath: string): void {
  if (process.platform === 'win32') {
    return;
  }
  try {
    fs.chmodSync(dirPath, 0o700);
  } catch {
    // Ignore on filesystems that don't support POSIX chmod
  }
}

export function enforceOwnerOnlyMode(filePath: string): void {
  if (process.platform === 'win32') {
    return;
  }
  try {
    fs.chmodSync(filePath, 0o600);
  } catch {
    // Ignore on filesystems that don't support POSIX chmod
  }
}

function isPathEqualOrInside(candidate: string, baseDir: string): boolean {
  const rel = path.relative(baseDir, candidate);
  return rel === '' || (!rel.startsWith('..') && !path.isAbsolute(rel));
}

function isForbiddenWorkspaceRoot(candidate: string, homeVariants: string[], tmpVariants: string[]): boolean {
  const parsed = path.parse(candidate);
  if (candidate === parsed.root) {
    return true;
  }
  if (homeVariants.includes(candidate)) {
    return true;
  }
  const forbiddenExact = new Set<string>([
    '/tmp',
    '/private/tmp',
    '/var',
    '/private/var',
    '/usr',
    '/bin',
    '/sbin',
    '/System',
    ...tmpVariants,
  ]);
  if (forbiddenExact.has(candidate)) {
    return true;
  }
  for (const sysPrefix of ['/etc', '/private/etc']) {
    if (isPathEqualOrInside(candidate, sysPrefix)) {
      return true;
    }
  }
  for (const h of homeVariants) {
    for (const secretSub of ['.ssh', '.aws', '.gnupg']) {
      if (isPathEqualOrInside(candidate, path.join(h, secretSub))) {
        return true;
      }
    }
  }
  return false;
}

/**
 * Enforces mandatory `workspaceRoot` filesystem containment using `fs.realpathSync` so neither
 * `..` traversal nor symlinks can escape the configured workspace root (P0-PX-7).
 * Unbounded filesystem access (missing `workspaceRoot`, `/`, `$HOME`, `/tmp`, `/etc`, or credential dirs) is rejected.
 */
export function assertWorkspacePathAllowed(filePath: string, workspaceRoot?: string): string {
  if (!workspaceRoot || workspaceRoot.trim().length === 0) {
    throw new Error(
      'WORKSPACE_ROOT_REQUIRED: Local filesystem access requires an explicit --workspace-root (unbounded filesystem access is disabled).',
    );
  }
  const normalizedRoot = path.resolve(workspaceRoot);
  const realRoot = fs.existsSync(normalizedRoot)
    ? fs.realpathSync(normalizedRoot)
    : normalizedRoot;
  const homeDir = path.resolve(os.homedir());
  const realHomeDir = fs.existsSync(homeDir) ? fs.realpathSync(homeDir) : homeDir;
  const homeVariants = Array.from(new Set([homeDir, realHomeDir]));
  const resolvedTmp = path.resolve(os.tmpdir());
  const realTmp = fs.existsSync(resolvedTmp) ? fs.realpathSync(resolvedTmp) : resolvedTmp;
  const tmpVariants = Array.from(new Set([resolvedTmp, realTmp]));

  if (
    isForbiddenWorkspaceRoot(normalizedRoot, homeVariants, tmpVariants) ||
    isForbiddenWorkspaceRoot(realRoot, homeVariants, tmpVariants)
  ) {
    throw new Error(
      `WORKSPACE_BOUNDARY_VIOLATION: Refusing overly broad or sensitive workspaceRoot "${workspaceRoot}". Specify a dedicated workspace or ~/OSI-Vault directory.`,
    );
  }
  const resolved = path.resolve(filePath);

  // Check lexical containment relative to normalizedRoot or realRoot
  const relLexRoot = path.relative(normalizedRoot, resolved);
  const relLexReal = path.relative(realRoot, resolved);
  const lexicallyInside =
    (!relLexRoot.startsWith('..') && !path.isAbsolute(relLexRoot)) ||
    (!relLexReal.startsWith('..') && !path.isAbsolute(relLexReal));
  if (!lexicallyInside) {
    throw new Error(
      `WORKSPACE_BOUNDARY_VIOLATION: path "${filePath}" is outside configured workspaceRoot.`,
    );
  }

  // Resolve realpath for existing target (following any symlinks) and enforce strict containment
  if (fs.existsSync(resolved)) {
    const realTarget = fs.realpathSync(resolved);
    const relReal = path.relative(realRoot, realTarget);
    if (relReal.startsWith('..') || path.isAbsolute(relReal)) {
      throw new Error(
        `WORKSPACE_BOUNDARY_VIOLATION: symlink target for "${filePath}" escapes configured workspaceRoot.`,
      );
    }
    return realTarget;
  }

  // Target does not exist (or is a dangling symlink): verify lstat symlink target & nearest ancestor
  try {
    const lstat = fs.lstatSync(resolved);
    if (lstat.isSymbolicLink()) {
      const linkTarget = path.resolve(path.dirname(resolved), fs.readlinkSync(resolved));
      const relLink = path.relative(realRoot, linkTarget);
      if (relLink.startsWith('..') || path.isAbsolute(relLink)) {
        throw new Error(
          `WORKSPACE_BOUNDARY_VIOLATION: dangling symlink "${filePath}" escapes configured workspaceRoot.`,
        );
      }
    }
  } catch (err) {
    if (err instanceof Error && err.message.startsWith('WORKSPACE_BOUNDARY_VIOLATION:')) {
      throw err;
    }
  }

  let ancestor = path.dirname(resolved);
  while (!fs.existsSync(ancestor)) {
    const parent = path.dirname(ancestor);
    if (parent === ancestor) break;
    ancestor = parent;
  }
  if (fs.existsSync(ancestor)) {
    const realAncestor = fs.realpathSync(ancestor);
    const relAnc = path.relative(realRoot, realAncestor);
    if (relAnc.startsWith('..') || path.isAbsolute(relAnc)) {
      throw new Error(
        `WORKSPACE_BOUNDARY_VIOLATION: parent path for "${filePath}" escapes configured workspaceRoot.`,
      );
    }
  }
  return resolved;
}
