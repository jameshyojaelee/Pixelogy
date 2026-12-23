#!/usr/bin/env node
import { type PrivacyTier } from '@pixelogy/data';
import { startMcpHttpServer } from './http.js';
import { maxStrictnessTier, normalizePrivacyTierInput } from './privacy.js';
import { DEFAULT_MCP_PORT, DEFAULT_OSI_VAULT_DIR } from './security.js';
import { startMcpStdioServer } from './stdio.js';

const HELP_TEXT = [
  'Pixelogy MCP Server (STDIO & Streamable HTTP)',
  '',
  'Usage:',
  '  pixelogy-mcp [stdio|http] [options]',
  '',
  'Options:',
  `  --port <port>              Loopback HTTP port (default: ${DEFAULT_MCP_PORT}, supports --port=47851)`,
  '  --privacy <tier>           Privacy tier: summary_only | strict_offline | open | metrics_only | airgapped (default: summary_only)',
  '  --metrics-only             Shortcut for --privacy metrics_only (Summary-Only)',
  '  --airgapped                Shortcut for --privacy airgapped (Strict Offline)',
  `  --workspace-root <dir>     Confine local file reads to the specified directory (default: ${DEFAULT_OSI_VAULT_DIR})`,
  '  --demo                     Preload starter Western blot demo fixture (default: --no-demo)',
  '  --no-demo                  Start with an empty workspace without preloading demo fixtures (default)',
  '  -h, --help                 Show this help message',
  '',
  'Exit Codes:',
  '  0  OK',
  '  2  Invalid CLI usage / flags',
  '  5  Server / bridge startup failure',
].join('\n') + '\n';

async function main(): Promise<void> {
  const args = process.argv.slice(2);

  if (args.includes('--help') || args.includes('-h')) {
    process.stdout.write(HELP_TEXT);
    process.exit(0);
  }

  let mode: 'stdio' | 'http' = 'stdio';
  let startIdx = 0;

  if (args[0] === 'stdio' || args[0] === 'http') {
    mode = args[0];
    startIdx = 1;
  } else if (args[0] && !args[0].startsWith('-')) {
    process.stderr.write(`Error: Unknown transport "${args[0]}". Expected "stdio" or "http".\n`);
    process.exit(2);
  }

  let port: number = DEFAULT_MCP_PORT;
  let privacyTier: PrivacyTier | undefined;
  let workspaceRoot: string | undefined;
  let preloadStarterFixture = false;

  for (let i = startIdx; i < args.length; i += 1) {
    const rawArg = args[i]!;
    const eqIdx = rawArg.startsWith('--') ? rawArg.indexOf('=') : -1;
    const flag = eqIdx > 0 ? rawArg.slice(0, eqIdx) : rawArg;
    const inlineValue = eqIdx > 0 ? rawArg.slice(eqIdx + 1) : undefined;

    if (flag === '--port') {
      const next = inlineValue !== undefined ? inlineValue : args[i + 1];
      if (!next || !/^\d+$/.test(next)) {
        process.stderr.write(`Error: Invalid or missing --port value "${next ?? ''}".\n`);
        process.exit(2);
      }
      port = Number.parseInt(next, 10);
      if (port < 0 || port > 65535) {
        process.stderr.write(`Error: Port ${port} out of valid range (0-65535).\n`);
        process.exit(2);
      }
      if (inlineValue === undefined) {
        i += 1;
      }
    } else if (flag === '--privacy') {
      const next = inlineValue !== undefined ? inlineValue : args[i + 1];
      const parsed = normalizePrivacyTierInput(next);
      if (!next || !parsed) {
        process.stderr.write(
          `Error: Invalid or missing --privacy value "${next ?? ''}". Expected open | metrics_only | airgapped.\n`,
        );
        process.exit(2);
      }
      privacyTier = privacyTier ? maxStrictnessTier(privacyTier, parsed) : parsed;
      if (inlineValue === undefined) {
        i += 1;
      }
    } else if (flag === '--workspace-root') {
      const next = inlineValue !== undefined ? inlineValue : args[i + 1];
      if (!next || (inlineValue === undefined && next.startsWith('-'))) {
        process.stderr.write('Error: Missing value for --workspace-root.\n');
        process.exit(2);
      }
      workspaceRoot = next;
      if (inlineValue === undefined) {
        i += 1;
      }
    } else if (flag === '--metrics-only' && inlineValue === undefined) {
      privacyTier = privacyTier
        ? maxStrictnessTier(privacyTier, 'metrics_only_redaction')
        : 'metrics_only_redaction';
    } else if (flag === '--airgapped' && inlineValue === undefined) {
      privacyTier = 'airgapped_local_only';
    } else if (flag === '--demo' && inlineValue === undefined) {
      preloadStarterFixture = true;
    } else if (flag === '--no-demo' && inlineValue === undefined) {
      preloadStarterFixture = false;
    } else {
      process.stderr.write(`Error: Unknown flag "${rawArg}".\n`);
      process.exit(2);
    }
  }

  const effectiveWorkspaceRoot = workspaceRoot ?? DEFAULT_OSI_VAULT_DIR;

  if (mode === 'http') {
    const handle = await startMcpHttpServer({
      port,
      privacyTier,
      workspaceRoot: effectiveWorkspaceRoot,
      preloadStarterFixture,
    });
    process.stderr.write(
      `Pixelogy MCP Streamable HTTP listening at ${handle.mcpUrl} (privacy=${handle.server.policy.tier})\n`,
    );
    const shutdown = () => {
      void handle.close().finally(() => process.exit(0));
    };
    process.on('SIGINT', shutdown);
    process.on('SIGTERM', shutdown);
  } else {
    startMcpStdioServer({
      privacyTier,
      workspaceRoot: effectiveWorkspaceRoot,
      preloadStarterFixture,
    });
  }
}

void main().catch((err) => {
  process.stderr.write(
    `Fatal MCP server error: ${err instanceof Error ? err.message : String(err)}\n`,
  );
  process.exit(5);
});
