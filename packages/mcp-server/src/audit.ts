import fs from 'node:fs';
import path from 'node:path';
import { McpAuditEntrySchema, type McpAuditEntry, type PrivacyTier } from '@pixelogy/data';
import { hashArgumentsCanonical, resolvePixelogyHomeDir } from './privacy.js';
import { enforceOwnerOnlyDirMode, enforceOwnerOnlyMode } from './security.js';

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

  constructor(pixelogyHomeDir?: string) {
    this.homeDir = resolvePixelogyHomeDir(pixelogyHomeDir);
    this.filePath = path.join(this.homeDir, 'mcp-audit.jsonl');
  }

  /**
   * Appends a strictly metadata-only audit entry (never logging raw pixels or PHI).
   * Enforces 0700 directory and 0600 file permissions on POSIX systems even if paths pre-existed.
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
    fs.appendFileSync(this.filePath, line, { encoding: 'utf8', mode: 0o600 });
    enforceOwnerOnlyMode(this.filePath);
    return entry;
  }

  /**
   * Reads all valid audit entries, safely skipping truncated/corrupted JSONL lines.
   */
  readAll(): McpAuditEntry[] {
    if (!fs.existsSync(this.filePath)) {
      return [];
    }
    const lines = fs
      .readFileSync(this.filePath, 'utf8')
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
