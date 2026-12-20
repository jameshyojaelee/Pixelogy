/**
 * Canonical deterministic exit codes for `@pixelogy/cli` (Slurm / Nextflow / Snakemake contract).
 */
export const EXIT_CODES = {
  /** Execution succeeded with zero blocking integrity errors. */
  OK: 0,
  /** Invalid CLI usage, unknown flags/subcommand, or schema validation failure. */
  USAGE_OR_SCHEMA: 2,
  /** Missing/unreadable file, corrupted header, unrecognized format, or I/O error. */
  FORMAT_OR_IO: 3,
  /** Reviewer #2 integrity, saturation, or pseudoreplication blocker (overrideable via --allow-flagged). */
  INTEGRITY_BLOCKER: 4,
  /** Loopback `:47851` desktop/MCP bridge unavailable, stale PID, or auth handshake failure. */
  BRIDGE_UNAVAILABLE: 5,
} as const;

export type ExitCode = (typeof EXIT_CODES)[keyof typeof EXIT_CODES];

export function exitCodeName(code: ExitCode): string {
  switch (code) {
    case EXIT_CODES.OK:
      return 'OK';
    case EXIT_CODES.USAGE_OR_SCHEMA:
      return 'USAGE_OR_SCHEMA_ERROR';
    case EXIT_CODES.FORMAT_OR_IO:
      return 'FORMAT_OR_IO_ERROR';
    case EXIT_CODES.INTEGRITY_BLOCKER:
      return 'INTEGRITY_BLOCKER';
    case EXIT_CODES.BRIDGE_UNAVAILABLE:
      return 'BRIDGE_UNAVAILABLE';
  }
}
