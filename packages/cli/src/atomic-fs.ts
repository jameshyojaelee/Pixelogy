import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';

export interface AtomicWriteResult {
  targetPath: string;
  backupPath: string | null;
  created: boolean;
  overwritten: boolean;
}

const EXCLUSIVE_NOFOLLOW_FLAGS =
  fs.constants.O_WRONLY |
  fs.constants.O_CREAT |
  fs.constants.O_EXCL |
  (fs.constants.O_NOFOLLOW ?? 0);

function pathExistsLstat(candidatePath: string): boolean {
  try {
    fs.lstatSync(candidatePath);
    return true;
  } catch {
    return false;
  }
}

export function formatBackupTimestamp(date = new Date()): string {
  const pad = (n: number) => String(n).padStart(2, '0');
  return [
    date.getFullYear(),
    pad(date.getMonth() + 1),
    pad(date.getDate()),
    '-',
    pad(date.getHours()),
    pad(date.getMinutes()),
    pad(date.getSeconds()),
  ].join('');
}

export function computeBackupPath(targetPath: string, date = new Date()): string {
  const base = `${targetPath}.bak.${formatBackupTimestamp(date)}`;
  if (!pathExistsLstat(base)) {
    return base;
  }
  for (let i = 1; i < 1000; i += 1) {
    const candidate = `${base}.${i}`;
    if (!pathExistsLstat(candidate)) {
      return candidate;
    }
  }
  return `${base}.${crypto.randomBytes(4).toString('hex')}`;
}

function openExclusiveNoFollow(
  makeCandidatePath: (attempt: number) => string,
  mode: number,
  maxAttempts = 64,
): { filePath: string; fd: number } {
  for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
    const candidate = makeCandidatePath(attempt);
    try {
      const fd = fs.openSync(candidate, EXCLUSIVE_NOFOLLOW_FLAGS, mode);
      return { filePath: candidate, fd };
    } catch (err) {
      const code = (err as NodeJS.ErrnoException).code;
      if (code === 'EEXIST') {
        continue;
      }
      throw err;
    }
  }
  throw new Error('Failed to create unique atomic file after maximum retry attempts.');
}

const READ_NOFOLLOW_FLAGS =
  fs.constants.O_RDONLY |
  (fs.constants.O_NOFOLLOW ?? 0) |
  (fs.constants.O_NONBLOCK ?? 0);

const MACOS_SYSTEM_ROOT_ALIASES = new Set(['/var', '/tmp', '/etc']);

function isSystemRootAlias(candidate: string): boolean {
  return process.platform === 'darwin' && MACOS_SYSTEM_ROOT_ALIASES.has(candidate);
}

/**
 * Rejects any live or dangling symlink along `targetPath` (from `stopAtDir` down to leaf)
 * using `fs.lstatSync` (P0-PX-1 / P0-XS-1).
 */
export function assertNoSymlinkComponents(targetPath: string, stopAtDir?: string): void {
  const resolved = path.resolve(targetPath);
  const stopResolved = stopAtDir ? path.resolve(stopAtDir) : undefined;
  const parsed = path.parse(resolved);
  const relFromRoot = resolved.slice(parsed.root.length);
  const parts = relFromRoot.split(path.sep).filter((p) => p.length > 0);

  let cur = parsed.root;
  for (const seg of parts) {
    cur = path.join(cur, seg);
    if (isSystemRootAlias(cur)) {
      continue;
    }
    if (stopResolved && cur.length < stopResolved.length && stopResolved.startsWith(`${cur}${path.sep}`)) {
      continue;
    }
    try {
      const st = fs.lstatSync(cur);
      if (st.isSymbolicLink()) {
        throw new Error(
          `SYMLINK_REFUSED: Refusing to follow symlink component "${cur}" while accessing "${targetPath}".`,
        );
      }
    } catch (err) {
      if (err instanceof Error && err.message.startsWith('SYMLINK_REFUSED:')) {
        throw err;
      }
      const code = (err as NodeJS.ErrnoException).code;
      if (code === 'ENOENT') {
        continue;
      }
      throw err;
    }
  }
}

/**
 * Reads an existing regular file strictly with `O_NOFOLLOW | O_NONBLOCK` and bounded size
 * (refusing symlinks, FIFOs, sockets, and directories — P0-PX-1 / P0-XS-1).
 */
export function readRegularFileNoFollow(filePath: string, maxBytes = 8 * 1024 * 1024): Buffer {
  const resolved = path.resolve(filePath);
  const lst = fs.lstatSync(resolved);
  if (lst.isSymbolicLink()) {
    throw new Error(`SYMLINK_REFUSED: Refusing to read symlink "${filePath}".`);
  }
  if (!lst.isFile()) {
    throw new Error(`NON_REGULAR_FILE: Refusing to read non-regular file "${filePath}".`);
  }
  const fd = fs.openSync(resolved, READ_NOFOLLOW_FLAGS);
  try {
    const fst = fs.fstatSync(fd);
    if (!fst.isFile()) {
      throw new Error(`NON_REGULAR_FILE: Refusing to read non-regular file "${filePath}".`);
    }
    if (fst.size > maxBytes) {
      throw new Error(
        `FILE_TOO_LARGE: Config file "${filePath}" (${fst.size} bytes) exceeds ${maxBytes} byte limit.`,
      );
    }
    const buf = Buffer.allocUnsafe(fst.size);
    let offset = 0;
    while (offset < fst.size) {
      const n = fs.readSync(fd, buf, offset, fst.size - offset, offset);
      if (n <= 0) break;
      offset += n;
    }
    return offset === fst.size ? buf : buf.subarray(0, offset);
  } finally {
    fs.closeSync(fd);
  }
}

function ensurePrivateDirectoryTree(dirPath: string, dirMode = 0o700, stopAtDir?: string): void {
  const resolved = path.resolve(dirPath);
  assertNoSymlinkComponents(resolved, stopAtDir);
  const stopResolved = stopAtDir ? path.resolve(stopAtDir) : undefined;
  const parsed = path.parse(resolved);
  const parts = resolved
    .slice(parsed.root.length)
    .split(path.sep)
    .filter((p) => p.length > 0);

  let cur = parsed.root;
  for (const seg of parts) {
    cur = path.join(cur, seg);
    if (isSystemRootAlias(cur)) continue;
    try {
      const st = fs.lstatSync(cur);
      if (st.isSymbolicLink() || !st.isDirectory()) {
        throw new Error(
          `SYMLINK_REFUSED: Refusing symlink or non-directory ancestor "${cur}".`,
        );
      }
    } catch (err) {
      if (err instanceof Error && err.message.startsWith('SYMLINK_REFUSED:')) {
        throw err;
      }
      const code = (err as NodeJS.ErrnoException).code;
      if (code === 'ENOENT') {
        fs.mkdirSync(cur, { mode: dirMode });
        if (
          process.platform !== 'win32' &&
          (!stopResolved || cur === stopResolved || cur.startsWith(`${stopResolved}${path.sep}`))
        ) {
          fs.chmodSync(cur, dirMode);
        }
        continue;
      }
      throw err;
    }
  }
}

/**
 * Verifies that `targetPath` stays strictly contained within `allowedRootDir`, refusing
 * symlink components by default unless `allowFollowSymlinks` is explicitly enabled.
 */
export function assertPathContainedInRoot(
  targetPath: string,
  allowedRootDir: string,
  options?: { allowFollowSymlinks?: boolean },
): string {
  const resolvedRoot = path.resolve(allowedRootDir);
  if (!options?.allowFollowSymlinks) {
    assertNoSymlinkComponents(targetPath, resolvedRoot);
  }
  const realRoot = fs.existsSync(resolvedRoot) ? fs.realpathSync(resolvedRoot) : resolvedRoot;
  const resolved = path.resolve(targetPath);

  const checkInside = (candidate: string, reason: string) => {
    const rel = path.relative(realRoot, candidate);
    if (rel.startsWith('..') || path.isAbsolute(rel)) {
      throw new Error(reason);
    }
  };

  let effectiveTarget = resolved;
  try {
    const lstat = fs.lstatSync(resolved);
    if (lstat.isSymbolicLink()) {
      if (!options?.allowFollowSymlinks) {
        throw new Error(`SYMLINK_REFUSED: Refusing to follow symlink "${targetPath}".`);
      }
      try {
        effectiveTarget = fs.realpathSync(resolved);
      } catch {
        throw new Error(`SYMLINK_REFUSED: Refusing to follow dangling symlink "${targetPath}".`);
      }
      checkInside(
        effectiveTarget,
        `SYMLINK_REFUSED: Refusing to follow symlink "${targetPath}" resolving outside "${realRoot}".`,
      );
    }
  } catch (err) {
    if (
      err instanceof Error &&
      (err.message.startsWith('SYMLINK_REFUSED:') || err.message.startsWith('Refusing to '))
    ) {
      throw err;
    }
  }

  let ancestor = effectiveTarget;
  const tailSegments: string[] = [];
  while (!fs.existsSync(ancestor)) {
    const parent = path.dirname(ancestor);
    if (parent === ancestor) break;
    tailSegments.unshift(path.basename(ancestor));
    ancestor = parent;
  }
  if (fs.existsSync(ancestor)) {
    const realAncestor = fs.realpathSync(ancestor);
    const reconstructed =
      tailSegments.length > 0 ? path.join(realAncestor, ...tailSegments) : realAncestor;
    checkInside(
      reconstructed,
      `Refusing to access "${targetPath}": resolved path escapes "${realRoot}".`,
    );
    return reconstructed;
  }

  checkInside(
    effectiveTarget,
    `Refusing to access "${targetPath}": path escapes "${realRoot}".`,
  );
  return effectiveTarget;
}

/**
 * Non-destructive surgical write (P0-PX-1 / P0-XS-1 / P2-XS-1):
 * 1. Validates replacement content before touching disk or creating `.bak`.
 * 2. Refuses live and dangling symlinks on target and ancestor directories by default
 *    (unless `allowFollowSymlinks: true` AND strictly contained within `allowedRootDir`).
 * 3. Refuses overwriting read-only (`0444`) files.
 * 4. Creates missing parent directories with owner-only `0700` permissions.
 * 5. Copies exact original bytes via `O_NOFOLLOW | O_NONBLOCK` into `0600` `.bak.<YYYYMMDD-HHMMSS>`.
 * 6. Writes sibling `.tmp.<pid>.<rand>` using `O_CREAT|O_EXCL|O_NOFOLLOW` (`0600`), `fchmodSync`,
 *    `fsyncSync`, verifies non-symlink target, and atomically renames.
 */
export function writeFileAtomicWithBackup(
  targetPath: string,
  content: string,
  options?: {
    dirMode?: number;
    fileMode?: number;
    validate?: (text: string) => void;
    now?: Date;
    allowedRootDir?: string;
    allowFollowSymlinks?: boolean;
  },
): AtomicWriteResult {
  if (options?.validate) {
    options.validate(content);
  }

  const allowFollow = Boolean(options?.allowFollowSymlinks);
  if (!allowFollow) {
    assertNoSymlinkComponents(targetPath, options?.allowedRootDir);
  } else if (!options?.allowedRootDir) {
    throw new Error('SYMLINK_REFUSED: allowFollowSymlinks requires an explicit allowedRootDir.');
  }

  let resolved = options?.allowedRootDir
    ? assertPathContainedInRoot(targetPath, options.allowedRootDir, {
        allowFollowSymlinks: allowFollow,
      })
    : path.resolve(targetPath);
  let existed = false;

  try {
    const lstat = fs.lstatSync(resolved);
    if (lstat.isSymbolicLink()) {
      if (!allowFollow) {
        throw new Error(`SYMLINK_REFUSED: Refusing to overwrite symlink "${targetPath}".`);
      }
      try {
        resolved = fs.realpathSync(resolved);
      } catch {
        throw new Error(`SYMLINK_REFUSED: Refusing to follow dangling symlink "${targetPath}".`);
      }
      resolved = assertPathContainedInRoot(resolved, options!.allowedRootDir!, {
        allowFollowSymlinks: true,
      });
      existed = fs.existsSync(resolved);
    } else {
      if (!lstat.isFile()) {
        throw new Error(`NON_REGULAR_FILE: Refusing to overwrite non-regular file "${resolved}".`);
      }
      existed = true;
    }
  } catch (err) {
    if (
      err instanceof Error &&
      (err.message.startsWith('SYMLINK_REFUSED:') ||
        err.message.startsWith('NON_REGULAR_FILE:') ||
        err.message.startsWith('Refusing to '))
    ) {
      throw err;
    }
    const code = (err as NodeJS.ErrnoException).code;
    if (code !== 'ENOENT') {
      throw err;
    }
    existed = false;
  }

  const parentDir = path.dirname(resolved);
  ensurePrivateDirectoryTree(parentDir, options?.dirMode ?? 0o700, options?.allowedRootDir);

  let backupPath: string | null = null;
  let originalMode: number | undefined;

  if (existed) {
    const stat = fs.lstatSync(resolved);
    if (stat.isSymbolicLink()) {
      throw new Error(`SYMLINK_REFUSED: Refusing to overwrite symlink "${resolved}".`);
    }
    if (process.platform !== 'win32' && (stat.mode & 0o222) === 0) {
      throw new Error(
        `READ_ONLY_REFUSED: Refusing to overwrite read-only file "${resolved}" (mode 0${(stat.mode & 0o777).toString(8)}).`,
      );
    }
    originalMode = stat.mode & 0o777;
    const backupMode = options?.fileMode ?? 0o600;
    const originalBytes = readRegularFileNoFollow(resolved);
    const baseTimestamp = formatBackupTimestamp(options?.now);
    const openedBackup = openExclusiveNoFollow(
      (attempt) =>
        attempt === 0
          ? computeBackupPath(resolved, options?.now)
          : `${resolved}.bak.${baseTimestamp}.${attempt}.${crypto.randomBytes(3).toString('hex')}`,
      backupMode,
    );
    backupPath = openedBackup.filePath;
    try {
      if (process.platform !== 'win32') {
        fs.fchmodSync(openedBackup.fd, backupMode);
      }
      fs.writeFileSync(openedBackup.fd, originalBytes);
      fs.fsyncSync(openedBackup.fd);
    } finally {
      fs.closeSync(openedBackup.fd);
    }
  }

  const finalMode = options?.fileMode ?? 0o600;
  let tmpPath = '';
  try {
    const openedTmp = openExclusiveNoFollow(
      () => `${resolved}.tmp.${process.pid}.${crypto.randomBytes(6).toString('hex')}`,
      finalMode,
    );
    tmpPath = openedTmp.filePath;
    try {
      if (process.platform !== 'win32') {
        fs.fchmodSync(openedTmp.fd, finalMode);
      }
      fs.writeFileSync(openedTmp.fd, content, 'utf8');
      fs.fsyncSync(openedTmp.fd);
    } finally {
      fs.closeSync(openedTmp.fd);
    }

    if (options?.validate) {
      const verifyContent = readRegularFileNoFollow(tmpPath).toString('utf8');
      options.validate(verifyContent);
    }

    try {
      const preRenameStat = fs.lstatSync(resolved);
      if (preRenameStat.isSymbolicLink() && !allowFollow) {
        throw new Error(`SYMLINK_REFUSED: Target "${resolved}" became a symlink before rename.`);
      }
    } catch (err) {
      if (err instanceof Error && err.message.startsWith('SYMLINK_REFUSED:')) {
        throw err;
      }
    }

    fs.renameSync(tmpPath, resolved);
  } catch (err) {
    try {
      if (tmpPath && pathExistsLstat(tmpPath)) {
        fs.unlinkSync(tmpPath);
      }
    } catch {
      // Best-effort cleanup of temp file
    }
    throw err;
  }

  return {
    targetPath: resolved,
    backupPath,
    created: !existed,
    overwritten: existed,
  };
}
