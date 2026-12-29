import fs from 'node:fs';
import path from 'node:path';
import { McpAuditEntrySchema, type McpAuditEntry, type PrivacyTier } from '@pixelogy/data';
import { hashArgumentsCanonical, resolvePixelogyHomeDir } from './privacy.js';
import {
  assertNoSymlinkComponentsMcp,
  enforceOwnerOnlyDirMode,
  enforceOwnerOnlyMode,
} from './security.js';

export const MAX_AUDIT_LOG_BYTES = 16 * 1024 * 1024; // 16 MiB bounded read/write cap

export interface AuditWriteInput {
  tool: string;
  args: unknown;
  imageSha256?: string;
  privacyTier: PrivacyTier;
  pixelBlockEmitted: boolean;
  outcome: 'ok' | 'privacy_pixel_redacted' | 'error';
}

export class McpAuditLogger {
  readonly filePath: string;
  private readonly homeDir: string;
  private readonly maxBytes: number;

  constructor(pixelogyHomeDir?: string, options?: { maxBytes?: number }) {
    this.homeDir = resolvePixelogyHomeDir(pixelogyHomeDir);
    this.filePath = path.join(this.homeDir, 'mcp-audit.jsonl');
    this.maxBytes = options?.maxBytes ?? MAX_AUDIT_LOG_BYTES;
  }

  /**
   * Appends a strictly metadata-only audit entry (never logging raw pixels or PHI).
   * Enforces 0700 directory and 0600 file permissions, O_NOFOLLOW regular-file checks,
   * and bounded size caps on POSIX systems even if paths pre-existed.
   */
  record(input: AuditWriteInput): McpAuditEntry {
    const entry: McpAuditEntry = McpAuditEntrySchema.parse({
      timestamp: new Date().toISOString(),
      tool: input.tool,
      argsHash: hashArgumentsCanonical(input.args),
      imageSha256:
        input.imageSha256 && /^[0-9a-fA-F]{64}$/.test(input.imageSha256)
          ? input.imageSha256
          : undefined,
      privacyTier: input.privacyTier,
      pixelBlockEmitted: input.pixelBlockEmitted,
      outcome: input.outcome,
    });

    assertNoSymlinkComponentsMcp(this.filePath);
    fs.mkdirSync(this.homeDir, { recursive: true, mode: 0o700 });
    enforceOwnerOnlyDirMode(this.homeDir);

    try {
      const lstat = fs.lstatSync(this.filePath);
      if (lstat.isSymbolicLink() || !lstat.isFile()) {
        throw new Error(
          `Security violation: audit log path "${this.filePath}" must be a regular file (symlinks are rejected).`,
        );
      }
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code !== 'ENOENT') {
        throw err;
      }
    }

    const line = `${JSON.stringify(entry)}\n`;
    const openFlags =
      fs.constants.O_WRONLY |
      fs.constants.O_CREAT |
      fs.constants.O_APPEND |
      (fs.constants.O_NOFOLLOW ?? 0);
    const fd = fs.openSync(this.filePath, openFlags, 0o600);
    try {
      const fst = fs.fstatSync(fd);
      if (!fst.isFile()) {
        throw new Error(
          `Security violation: audit log path "${this.filePath}" is not a regular file.`,
        );
      }
      if (fst.size + Buffer.byteLength(line, 'utf8') > this.maxBytes) {
        throw new Error(
          `AUDIT_LOG_SIZE_LIMIT: audit log "${this.filePath}" exceeds maximum size of ${this.maxBytes} bytes.`,
        );
      }
      if (process.platform !== 'win32') {
        try {
          fs.fchmodSync(fd, 0o600);
        } catch {
          // Ignore on filesystems that don't support POSIX fchmod
        }
      }
      fs.writeSync(fd, line, undefined, 'utf8');
    } finally {
      fs.closeSync(fd);
    }
    enforceOwnerOnlyMode(this.filePath);
    return entry;
  }

  /**
   * Reads all valid audit entries using O_NOFOLLOW + regular-file + max-size cap,
   * safely skipping truncated/corrupted JSONL lines.
   */
  readAll(): McpAuditEntry[] {
    assertNoSymlinkComponentsMcp(this.filePath);
    let lstat: fs.Stats;
    try {
      lstat = fs.lstatSync(this.filePath);
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code === 'ENOENT') {
        return [];
      }
      throw err;
    }
    if (lstat.isSymbolicLink() || !lstat.isFile()) {
      throw new Error(
        `Security violation: audit log path "${this.filePath}" must be a regular file (symlinks are rejected).`,
      );
    }

    const openFlags =
      fs.constants.O_RDONLY |
      (fs.constants.O_NOFOLLOW ?? 0) |
      (fs.constants.O_NONBLOCK ?? 0);
    const fd = fs.openSync(this.filePath, openFlags);
    let rawText = '';
    try {
      const fst = fs.fstatSync(fd);
      if (!fst.isFile()) {
        throw new Error(
          `Security violation: audit log path "${this.filePath}" is not a regular file.`,
        );
      }
      if (fst.size > this.maxBytes) {
        throw new Error(
          `AUDIT_LOG_SIZE_LIMIT: audit log "${this.filePath}" exceeds maximum readable size of ${this.maxBytes} bytes.`,
        );
      }
      const chunks: Buffer[] = [];
      let total = 0;
      const chunkBuf = Buffer.allocUnsafe(64 * 1024);
      while (true) {
        const bytesRead = fs.readSync(fd, chunkBuf, 0, chunkBuf.length, null);
        if (bytesRead <= 0) break;
        total += bytesRead;
        if (total > this.maxBytes) {
          throw new Error(
            `AUDIT_LOG_SIZE_LIMIT: audit log "${this.filePath}" exceeds maximum readable size of ${this.maxBytes} bytes.`,
          );
        }
        chunks.push(Buffer.from(chunkBuf.subarray(0, bytesRead)));
      }
      rawText = Buffer.concat(chunks, total).toString('utf8');
    } finally {
      fs.closeSync(fd);
    }

    const lines = rawText
      .split(/\r?\n/)
      .filter((line) => line.trim().length > 0);
    const out: McpAuditEntry[] = [];
    for (const line of lines) {
      try {
        const parsed = McpAuditEntrySchema.safeParse(JSON.parse(line));
        if (parsed.success) {
          out.push(parsed.data);
        }
      } catch {
        // Ignore truncated or corrupted JSONL lines without crashing provenance queries
      }
    }
    return out;
  }
}
