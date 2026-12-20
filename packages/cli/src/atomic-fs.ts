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

/**
 * Verifies that `targetPath` (resolving symlinks and nearest existing ancestor via
 * `fs.realpathSync`) stays strictly contained within `allowedRootDir`.
 */
export function assertPathContainedInRoot(targetPath: string, allowedRootDir: string): string {
  const resolvedRoot = path.resolve(allowedRootDir);
  const realRoot = fs.existsSync(resolvedRoot) ? fs.realpathSync(resolvedRoot) : resolvedRoot;
  const resolved = path.resolve(targetPath);

  const checkInside = (candidate: string, reason: string) => {
    const rel = path.relative(realRoot, candidate);
    if (rel.startsWith('..') || path.isAbsolute(rel)) {
      throw new Error(reason);
    }
  };

  // Resolve symlink if target itself is a symlink
  let effectiveTarget = resolved;
  try {
    const lstat = fs.lstatSync(resolved);
    if (lstat.isSymbolicLink()) {
      try {
        effectiveTarget = fs.realpathSync(resolved);
      } catch {
        const linkTarget = fs.readlinkSync(resolved);
        effectiveTarget = path.resolve(path.dirname(resolved), linkTarget);
      }
      checkInside(
        effectiveTarget,
        `Refusing to follow symlink "${targetPath}" resolving outside "${realRoot}".`,
      );
    }
  } catch (err) {
    if (err instanceof Error && err.message.startsWith('Refusing to follow symlink')) {
      throw err;
    }
  }

  // Also resolve nearest existing ancestor to catch symlinked parent directories (e.g. .codex -> /etc)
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
 * Non-destructive surgical write:
 * 1. Validates replacement content before touching disk.
 * 2. Preserves symlinks (Nix/Stow/chezmoi) by resolving symlink target via `realpathSync`,
 *    while enforcing `allowedRootDir` containment when requested (rejecting escaping symlinks).
 * 3. Copies exact original bytes to `<target>.bak.<YYYYMMDD-HHMMSS>` using O_CREAT|O_EXCL|O_NOFOLLOW.
 * 4. Writes to sibling `.tmp.<pid>.<rand>` using O_CREAT|O_EXCL|O_NOFOLLOW, fsyncs, verifies
 *    readable, atomically renames, and unlinks `.tmp.*` cleanly on any failure.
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
  },
): AtomicWriteResult {
  if (options?.validate) {
    options.validate(content);
  }

  let resolved = options?.allowedRootDir
    ? assertPathContainedInRoot(targetPath, options.allowedRootDir)
    : path.resolve(targetPath);
  let existed = false;

  // Preserve symlinks by updating the real target file rather than replacing the symlink
  try {
    const lstat = fs.lstatSync(resolved);
    if (lstat.isSymbolicLink()) {
      try {
        resolved = fs.realpathSync(resolved);
        existed = fs.existsSync(resolved);
      } catch {
        // Dangling symlink: resolve target relative to symlink's directory
        const linkTarget = fs.readlinkSync(resolved);
        resolved = path.resolve(path.dirname(resolved), linkTarget);
        existed = fs.existsSync(resolved);
      }
      if (options?.allowedRootDir) {
        resolved = assertPathContainedInRoot(resolved, options.allowedRootDir);
      }
    } else {
      existed = true;
    }
  } catch (err) {
    if (err instanceof Error && err.message.startsWith('Refusing to ')) {
      throw err;
    }
    existed = false;
  }

  const parentDir = path.dirname(resolved);
  fs.mkdirSync(parentDir, { recursive: true, mode: options?.dirMode ?? 0o755 });

  let backupPath: string | null = null;
  let originalMode: number | undefined;

  if (existed) {
    const stat = fs.statSync(resolved);
    originalMode = stat.mode & 0o777;
    const backupMode =
      options?.fileMode !== undefined ? originalMode & options.fileMode : originalMode;
    const originalBytes = fs.readFileSync(resolved);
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
      fs.writeFileSync(openedBackup.fd, originalBytes);
      fs.fsyncSync(openedBackup.fd);
    } finally {
      fs.closeSync(openedBackup.fd);
    }
    if (process.platform !== 'win32') {
      try {
        fs.chmodSync(backupPath, backupMode);
      } catch {
        // Ignore chmod failure on restricted filesystems
      }
    }
  }

  const finalMode = options?.fileMode ?? originalMode ?? 0o644;
  let tmpPath = '';
  try {
    const openedTmp = openExclusiveNoFollow(
      () => `${resolved}.tmp.${process.pid}.${crypto.randomBytes(6).toString('hex')}`,
      finalMode,
    );
    tmpPath = openedTmp.filePath;
    try {
      fs.writeFileSync(openedTmp.fd, content, 'utf8');
      fs.fsyncSync(openedTmp.fd);
    } finally {
      fs.closeSync(openedTmp.fd);
    }

    // Re-read temporary file to confirm write integrity before atomic swap
    if (options?.validate) {
      const verifyContent = fs.readFileSync(tmpPath, 'utf8');
      options.validate(verifyContent);
    }

    fs.renameSync(tmpPath, resolved);
    if (process.platform !== 'win32') {
      try {
        fs.chmodSync(resolved, finalMode);
      } catch {
        // Ignore chmod failure on restricted filesystems
      }
    }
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
