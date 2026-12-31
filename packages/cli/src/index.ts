import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  BIOSUITE_PORTS,
  JournalPresetIdSchema,
  PixelogyWorkspaceV1Schema,
  type JournalPresetId,
  type PrivacyTier,
} from '@pixelogy/data';
import {
  AGENT_HOSTS,
  initAgentProject,
  installAgentHosts,
  isProjectScopedHost,
  validateSafeWorkspaceRoot,
  type AgentHost,
  type AgentHostTarget,
} from './agent-installer.js';
import { writeFileAtomicWithBackup } from './atomic-fs.js';
import {
  probeRuntimeBridge,
  runDoctorDiagnostics,
  type DoctorDependencies,
} from './doctor.js';
import { EXIT_CODES, exitCodeName, type ExitCode } from './exit-codes.js';
import { CLI_VERSION } from './version.js';
import { loadMcpServerModule } from './mcp-loader.js';
import { loadModelCatalogModule } from './models-loader.js';
import {
  runPluginCli,
  runScanManuscriptCli,
  runV2AssayCli,
  type DynamicPluginSdkModule,
} from './v2-cli.js';

export interface CliRunOptions {
  cwd?: string;
  homeDir?: string;
  pixelogyHomeDir?: string;
  platform?: NodeJS.Platform;
  env?: NodeJS.ProcessEnv;
  stdout?: (chunk: string) => void;
  stderr?: (chunk: string) => void;
  doctorDeps?: DoctorDependencies;
  /** Optional override for `mcp` command execution during unit tests. */
  mcpStarter?: (params: {
    transport: 'stdio' | 'http';
    port: number;
    privacyTier: PrivacyTier;
  }) => Promise<{ started: boolean; details?: Record<string, unknown> }>;
  /** Optional override for dynamic `@pixelogy/plugin-sdk` loading during unit tests. */
  pluginSdkOverride?: DynamicPluginSdkModule | null;
}

export interface CliEnvelope {
  schemaVersion: 'bioimg-cli-result-v1';
  ok: boolean;
  exitCode: ExitCode;
  exitCodeName: string;
  command: string;
  durationMs: number;
  data?: unknown;
  error?: { code: string; message: string };
}

export interface CliRunResult {
  exitCode: ExitCode;
  envelope: CliEnvelope;
  stdoutText: string;
  stderrText: string;
}

interface ParsedFlags {
  positionals: string[];
  flags: Map<string, string | boolean>;
  missingValueFlags: string[];
  invalidBoolFlags: string[];
}

const VALUE_FLAGS = new Set([
  '--target',
  '--out',
  '--port',
  '--privacy',
  '--host',
  '--scope',
  '--input',
  '--fixture',
  '--journal',
  '--command',
  '--params',
  '--assay',
  '--min-ncc',
  '--dir',
  '--timeout-ms',
  '--tier',
  '--workspace-root',
]);

const PRIVACY_RANK: Record<PrivacyTier, number> = {
  open_local_default: 0,
  metrics_only_redaction: 1,
  airgapped_local_only: 2,
};

function stricterPrivacy(a: PrivacyTier, b: PrivacyTier): PrivacyTier {
  return PRIVACY_RANK[b] > PRIVACY_RANK[a] ? b : a;
}

const NEGATIVE_NUMBER_RE = /^-(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;

function parseArgv(argv: string[]): ParsedFlags {
  const positionals: string[] = [];
  const flags = new Map<string, string | boolean>();
  const missingValueFlags: string[] = [];
  const invalidBoolFlags: string[] = [];

  for (let i = 0; i < argv.length; i += 1) {
    const token = argv[i]!;
    if (token === '--') {
      positionals.push(...argv.slice(i + 1));
      break;
    }
    if (token.startsWith('--')) {
      const eqIdx = token.indexOf('=');
      if (eqIdx > 0) {
        const key = token.slice(0, eqIdx);
        const val = token.slice(eqIdx + 1);
        if (VALUE_FLAGS.has(key)) {
          if (val.length === 0) {
            missingValueFlags.push(key);
          } else {
            flags.set(key, val);
          }
        } else {
          const norm = val.toLowerCase();
          if (norm === 'true') {
            flags.set(key, true);
          } else if (norm === 'false') {
            flags.set(key, false);
          } else {
            invalidBoolFlags.push(`${key}=${val}`);
          }
        }
      } else if (VALUE_FLAGS.has(token)) {
        const next = argv[i + 1];
        if (!next || (next.startsWith('-') && !NEGATIVE_NUMBER_RE.test(next))) {
          missingValueFlags.push(token);
        } else {
          flags.set(token, next);
          i += 1;
        }
      } else {
        flags.set(token, true);
      }
    } else if (token === '-h') {
      flags.set('--help', true);
    } else if (token === '-v') {
      flags.set('--version', true);
    } else if (token.startsWith('-') && token.length > 1) {
      // Preserve unknown short flags so per-command validation rejects them with exit 2
      flags.set(token, true);
    } else {
      positionals.push(token);
    }
  }
  return { positionals, flags, missingValueFlags, invalidBoolFlags };
}

function getStringFlag(flags: Map<string, string | boolean>, name: string): string | undefined {
  const val = flags.get(name);
  return typeof val === 'string' ? val : undefined;
}

function getBoolFlag(flags: Map<string, string | boolean>, name: string): boolean {
  return flags.get(name) === true;
}

function validateAllowedFlags(
  parsed: ParsedFlags,
  allowed: readonly string[],
): string | null {
  if (parsed.missingValueFlags.length > 0) {
    return `Missing required value for flag(s): ${parsed.missingValueFlags.join(', ')}`;
  }
  if (parsed.invalidBoolFlags.length > 0) {
    return `Invalid boolean value for flag(s): ${parsed.invalidBoolFlags.join(', ')} (expected true or false)`;
  }
  const allowedSet = new Set([...allowed, '--json', '--help']);
  const unknown: string[] = [];
  for (const key of parsed.flags.keys()) {
    if (!allowedSet.has(key)) {
      unknown.push(key);
    }
  }
  if (unknown.length > 0) {
    return `Unknown or unsupported flag(s): ${unknown.join(', ')}`;
  }
  return null;
}

function parsePrivacyFlag(raw: string | undefined): PrivacyTier | null {
  if (!raw) return 'open_local_default';
  const norm = raw.trim().toLowerCase().replace(/-/g, '_');
  if (norm === 'open' || norm === 'open_local' || norm === 'open_local_default') {
    return 'open_local_default';
  }
  if (norm === 'metrics_only' || norm === 'metrics' || norm === 'metrics_only_redaction') {
    return 'metrics_only_redaction';
  }
  if (norm === 'airgapped' || norm === 'airgap' || norm === 'airgapped_local_only') {
    return 'airgapped_local_only';
  }
  return null;
}

function resolveCombinedPrivacyFlags(
  flags: Map<string, string | boolean>,
): { tier: PrivacyTier; explicit: boolean } | { error: string } {
  const rawPrivacy = getStringFlag(flags, '--privacy');
  const metricsFlag = getBoolFlag(flags, '--metrics-only');
  const airgappedFlag = getBoolFlag(flags, '--airgapped');
  const explicit = rawPrivacy !== undefined || metricsFlag || airgappedFlag;

  let tier: PrivacyTier = 'open_local_default';
  if (rawPrivacy !== undefined) {
    const parsed = parsePrivacyFlag(rawPrivacy);
    if (!parsed) {
      return {
        error: `Invalid --privacy value "${rawPrivacy}"; expected open | metrics_only | airgapped.`,
      };
    }
    tier = parsed;
  }
  if (metricsFlag) {
    tier = stricterPrivacy(tier, 'metrics_only_redaction');
  }
  if (airgappedFlag) {
    tier = stricterPrivacy(tier, 'airgapped_local_only');
  }
  return { tier, explicit };
}

const HELP_TEXT = `Pixelogy Deterministic Bio-Imaging CLI (v${CLI_VERSION})

Usage:
  pixelogy sniff <file> [--json]
  pixelogy fixtures list [--json]
  pixelogy fixtures inspect <id> [--json]
  pixelogy audit <workspace.pixelogy.json> [--allow-flagged] [--journal nature|cell|science|jbc|embo|elife|plos] [--json]
  pixelogy recipe run <recipe.json> [--input <file> | --fixture <id>] [--sync] [--allow-flagged] [--json]
  pixelogy recipe transpile <recipe.json> --target python|ijm [--out <path>] [--json]
  pixelogy mcp stdio|http [--port 47851] [--privacy open|metrics_only|airgapped] [--metrics-only] [--airgapped]
  pixelogy init-agent [dir] [--force] [--with-project-mcp] [--privacy open|metrics_only|airgapped] [--metrics-only] [--airgapped] [--json]
  pixelogy install-agent [--host claude-code|claude-desktop|codex|antigravity|chatgpt|ollama|all] [--scope user|project] [--privacy open|metrics_only|airgapped] [--metrics-only] [--airgapped] [--dry-run] [--json]
  pixelogy doctor [--strict-bridge] [--json]
  pixelogy sync status [--json]
  pixelogy models list [--tier tier_a|tier_b] [--json]
  pixelogy models inspect <id> [--json]
  pixelogy scan-manuscript <files-or-dirs...> [--allow-flagged] [--params <json>] [--min-ncc <f>] [--no-splice] [--no-intra-panel] [--json]
  pixelogy v2 <assay> [--input <file> | --fixture <id>] [--assay <sub-assay>] [--params <json>] [--json]
  pixelogy plugin list [--dir <dir>] [--json]
  pixelogy plugin validate <manifest|dir> [--json]
  pixelogy plugin run <id|path> [--input <file> | --fixture <id>] [--params <json>] [--timeout-ms <ms>] [--json]

Exit Codes:
  0  OK
  2  Usage / Schema Error
  3  Format / IO Error
  4  Integrity / Saturation / Pseudoreplication Blocker (override via --allow-flagged)
  5  :47851 Bridge Unavailable
`;

export async function runCli(argv: string[], options?: CliRunOptions): Promise<CliRunResult> {
  const started = Date.now();
  const cwd = path.resolve(options?.cwd ?? process.cwd());
  const homeDir = path.resolve(options?.homeDir ?? os.homedir());
  const pixelogyHomeDir = path.resolve(
    options?.pixelogyHomeDir ?? path.join(homeDir, '.pixelogy'),
  );
  const parsed = parseArgv(argv);
  const { positionals, flags } = parsed;
  const jsonMode = getBoolFlag(flags, '--json');

  let stdoutText = '';
  let stderrText = '';
  const emitOut = (text: string) => {
    stdoutText += text;
    options?.stdout?.(text);
  };
  const emitErr = (text: string) => {
    stderrText += text;
    options?.stderr?.(text);
  };

  const finish = (
    command: string,
    exitCode: ExitCode,
    payload: { data?: unknown; error?: { code: string; message: string }; humanText?: string },
  ): CliRunResult => {
    const envelope: CliEnvelope = {
      schemaVersion: 'bioimg-cli-result-v1',
      ok: exitCode === EXIT_CODES.OK,
      exitCode,
      exitCodeName: exitCodeName(exitCode),
      command,
      durationMs: Date.now() - started,
      ...(payload.data !== undefined ? { data: payload.data } : {}),
      ...(payload.error ? { error: payload.error } : {}),
    };
    if (jsonMode) {
      // Stream purity: ONLY valid JSON envelope on stdout
      emitOut(`${JSON.stringify(envelope, null, 2)}\n`);
      if (payload.error) {
        emitErr(`[${envelope.exitCodeName}] ${payload.error.message}\n`);
      }
    } else if (payload.error) {
      emitErr(`Error (${exitCode} ${envelope.exitCodeName}): ${payload.error.message}\n`);
    } else if (payload.humanText) {
      emitOut(payload.humanText.endsWith('\n') ? payload.humanText : `${payload.humanText}\n`);
    } else {
      emitOut(`${JSON.stringify(payload.data ?? { ok: true }, null, 2)}\n`);
    }
    return { exitCode, envelope, stdoutText, stderrText };
  };

  try {
    if (getBoolFlag(flags, '--help') || (positionals.length === 0 && !getBoolFlag(flags, '--version'))) {
      const flagErr = positionals.length === 0 ? validateAllowedFlags(parsed, ['--version']) : null;
      if (flagErr && !getBoolFlag(flags, '--help')) {
        return finish('help', EXIT_CODES.USAGE_OR_SCHEMA, {
          error: { code: 'INVALID_FLAGS', message: flagErr },
        });
      }
      return finish('help', EXIT_CODES.OK, {
        data: { version: CLI_VERSION, usage: HELP_TEXT },
        humanText: HELP_TEXT,
      });
    }
    if (getBoolFlag(flags, '--version')) {
      const flagErr = validateAllowedFlags(parsed, ['--version']);
      if (flagErr || positionals.length > 0) {
        return finish('version', EXIT_CODES.USAGE_OR_SCHEMA, {
          error: {
            code: 'INVALID_FLAGS',
            message:
              flagErr ?? `Unexpected argument(s) with --version: ${positionals.join(', ')}`,
          },
        });
      }
      return finish('version', EXIT_CODES.OK, {
        data: { name: '@pixelogy/cli', version: CLI_VERSION },
        humanText: `pixelogy ${CLI_VERSION}`,
      });
    }

    const cmd = positionals[0]!;

    // =========================================================================
    // 1. `pixelogy sniff <file> [--json]`
    // =========================================================================
    if (cmd === 'sniff') {
      const flagErr = validateAllowedFlags(parsed, []);
      if (flagErr) {
        return finish('sniff', EXIT_CODES.USAGE_OR_SCHEMA, {
          error: { code: 'INVALID_FLAGS', message: flagErr },
        });
      }
      const targetFile = positionals[1];
      if (!targetFile) {
        return finish('sniff', EXIT_CODES.USAGE_OR_SCHEMA, {
          error: { code: 'MISSING_ARGUMENT', message: 'Usage: pixelogy sniff <file> [--json]' },
        });
      }
      const resolved = path.resolve(cwd, targetFile);
      if (!fs.existsSync(resolved)) {
        return finish('sniff', EXIT_CODES.FORMAT_OR_IO, {
          error: { code: 'FILE_NOT_FOUND', message: `File not found: ${resolved}` },
        });
      }
      try {
        const mcp = await loadMcpServerModule();
        const report = mcp.sniffFormatPath(resolved, path.dirname(resolved));
        if (!report.recognized) {
          return finish('sniff', EXIT_CODES.FORMAT_OR_IO, {
            data: report,
            error: {
              code: 'UNRECOGNIZED_FORMAT',
              message: `Unrecognized or corrupted bio-imaging format: ${resolved}`,
            },
          });
        }
        return finish('sniff', EXIT_CODES.OK, {
          data: report,
          humanText: `Format: ${report.format} (${report.tier}) | Bytes: ${report.byteLength} | SHA-256: ${report.sha256}`,
        });
      } catch (err) {
        return finish('sniff', EXIT_CODES.FORMAT_OR_IO, {
          error: {
            code: 'IO_ERROR',
            message: err instanceof Error ? err.message : String(err),
          },
        });
      }
    }

    // =========================================================================
    // 2. `pixelogy fixtures list|inspect <id> [--json]`
    // =========================================================================
    if (cmd === 'fixtures') {
      const flagErr = validateAllowedFlags(parsed, []);
      if (flagErr) {
        return finish('fixtures', EXIT_CODES.USAGE_OR_SCHEMA, {
          error: { code: 'INVALID_FLAGS', message: flagErr },
        });
      }
      const sub = positionals[1];
      const mcp = await loadMcpServerModule();
      if (sub === 'list') {
        const lines = mcp.FIXTURE_CATALOG.map(
          (f) => `${f.id}  [${f.modality}]  ${f.dimensions.X}x${f.dimensions.Y}x${f.dimensions.C} (${f.bitDepth}-bit)`,
        );
        return finish('fixtures.list', EXIT_CODES.OK, {
          data: { count: mcp.FIXTURE_CATALOG.length, fixtures: mcp.FIXTURE_CATALOG },
          humanText: lines.join('\n'),
        });
      }
      if (sub === 'inspect') {
        const id = positionals[2];
        if (!id) {
          return finish('fixtures.inspect', EXIT_CODES.USAGE_OR_SCHEMA, {
            error: { code: 'MISSING_ARGUMENT', message: 'Usage: pixelogy fixtures inspect <id> [--json]' },
          });
        }
        const match = mcp.FIXTURE_CATALOG.find((f) => f.id === id);
        if (!match) {
          return finish('fixtures.inspect', EXIT_CODES.USAGE_OR_SCHEMA, {
            error: {
              code: 'UNKNOWN_FIXTURE',
              message: `Unknown fixture "${id}". Valid IDs: ${mcp.FIXTURE_CATALOG.map((f) => f.id).join(', ')}`,
            },
          });
        }
        const generated = mcp.generateSyntheticFixture(match.id);
        const histograms = generated.planes.map((_, idx) => {
          const { bins: _bins, ...summary } = mcp.computeChannelHistogram(generated, idx);
          return summary;
        });
        const detail = {
          ...match,
          sha256: generated.sha256,
          histograms,
        };
        return finish('fixtures.inspect', EXIT_CODES.OK, {
          data: detail,
          humanText: `${match.id}: ${match.name}\nModality: ${match.modality} | SHA-256: ${generated.sha256}`,
        });
      }
      return finish('fixtures', EXIT_CODES.USAGE_OR_SCHEMA, {
        error: {
          code: 'INVALID_SUBCOMMAND',
          message: 'Usage: pixelogy fixtures list | pixelogy fixtures inspect <id> [--json]',
        },
      });
    }

    // =========================================================================
    // 3. `pixelogy audit <workspace.pixelogy.json> [--allow-flagged] [--journal <preset>] [--json]`
    // =========================================================================
    if (cmd === 'audit') {
      const flagErr = validateAllowedFlags(parsed, ['--allow-flagged', '--journal']);
      if (flagErr) {
        return finish('audit', EXIT_CODES.USAGE_OR_SCHEMA, {
          error: { code: 'INVALID_FLAGS', message: flagErr },
        });
      }
      const fileArg = positionals[1];
      if (!fileArg) {
        return finish('audit', EXIT_CODES.USAGE_OR_SCHEMA, {
          error: {
            code: 'MISSING_ARGUMENT',
            message: 'Usage: pixelogy audit <workspace.pixelogy.json> [--allow-flagged] [--json]',
          },
        });
      }

      const journalFlag = getStringFlag(flags, '--journal');
      let validatedJournal: JournalPresetId | undefined;
      if (journalFlag !== undefined) {
        const parsedJournal = JournalPresetIdSchema.safeParse(journalFlag);
        if (!parsedJournal.success) {
          return finish('audit', EXIT_CODES.USAGE_OR_SCHEMA, {
            error: {
              code: 'INVALID_JOURNAL_PRESET',
              message: `Invalid --journal "${journalFlag}". Expected one of: nature, cell, science, jbc, embo, elife, plos.`,
            },
          });
        }
        validatedJournal = parsedJournal.data;
      }

      const resolved = path.resolve(cwd, fileArg);
      if (!fs.existsSync(resolved)) {
        return finish('audit', EXIT_CODES.FORMAT_OR_IO, {
          error: { code: 'FILE_NOT_FOUND', message: `Workspace file not found: ${resolved}` },
        });
      }

      let rawJson: unknown;
      try {
        rawJson = JSON.parse(fs.readFileSync(resolved, 'utf8'));
      } catch (err) {
        return finish('audit', EXIT_CODES.FORMAT_OR_IO, {
          error: {
            code: 'INVALID_JSON',
            message: `Failed to parse workspace JSON: ${err instanceof Error ? err.message : String(err)}`,
          },
        });
      }

      const parsedWs = PixelogyWorkspaceV1Schema.safeParse(rawJson);
      if (!parsedWs.success) {
        return finish('audit', EXIT_CODES.USAGE_OR_SCHEMA, {
          error: {
            code: 'WORKSPACE_SCHEMA_ERROR',
            message: parsedWs.error.issues
              .map((i) => `${i.path.join('.') || '<root>'}: ${i.message}`)
              .join('; '),
          },
        });
      }

      const rawProfile = parsedWs.data.integrity_verdict?.journal_profile;
      const normalizedProfile: JournalPresetId | undefined =
        rawProfile === 'nature_portfolio' || rawProfile === 'quarep_limi'
          ? 'nature'
          : rawProfile === 'cell_press'
            ? 'cell'
            : rawProfile === 'science_aaas'
              ? 'science'
              : rawProfile === 'jbc_asbmb'
                ? 'jbc'
                : rawProfile === 'embo_press'
                  ? 'embo'
                  : rawProfile === 'e_life'
                    ? 'elife'
                    : rawProfile;
      const journal: JournalPresetId = validatedJournal ?? normalizedProfile ?? 'nature';

      const allowFlagged = getBoolFlag(flags, '--allow-flagged');
      const mcp = await loadMcpServerModule();
      const verdict = mcp.runReviewer2AuditOnWorkspace(parsedWs.data, journal);
      const blocked = !verdict.passed;

      const payload = {
        workspaceId: parsedWs.data.workspace_id,
        verdict,
        integrityBlocked: blocked,
        integrityBlockedOverridden: blocked && allowFlagged,
      };

      if (blocked && !allowFlagged) {
        return finish('audit', EXIT_CODES.INTEGRITY_BLOCKER, {
          data: payload,
          error: {
            code: 'INTEGRITY_BLOCKER',
            message: `Reviewer #2 audit failed with ${verdict.errors} error(s) and ${verdict.warnings} warning(s). Re-run with --allow-flagged only after scientific review.`,
          },
        });
      }

      if (blocked && allowFlagged) {
        emitErr(
          `Warning: --allow-flagged overrode ${verdict.errors} Reviewer #2 blocker(s); recorded in provenance.\n`,
        );
      }

      return finish('audit', EXIT_CODES.OK, {
        data: payload,
        humanText: `Audit ${blocked ? 'OVERRIDDEN (--allow-flagged)' : 'PASSED'} [${journal}]: ${verdict.errors} error(s), ${verdict.warnings} warning(s).`,
      });
    }

    // =========================================================================
    // 4. `pixelogy recipe run|transpile <recipe.json> ...`
    // =========================================================================
    if (cmd === 'recipe') {
      const sub = positionals[1];
      const recipeArg = positionals[2];
      if ((sub !== 'run' && sub !== 'transpile') || !recipeArg) {
        return finish('recipe', EXIT_CODES.USAGE_OR_SCHEMA, {
          error: {
            code: 'USAGE_ERROR',
            message:
              'Usage: pixelogy recipe run <recipe.json> [--input <file> | --fixture <id>] [--sync] [--allow-flagged] [--json] | pixelogy recipe transpile <recipe.json> --target python|ijm [--out <path>] [--json]',
          },
        });
      }

      const flagErr = validateAllowedFlags(
        parsed,
        sub === 'run'
          ? ['--input', '--fixture', '--sync', '--allow-flagged']
          : ['--target', '--out'],
      );
      if (flagErr) {
        return finish(`recipe.${sub}`, EXIT_CODES.USAGE_OR_SCHEMA, {
          error: { code: 'INVALID_FLAGS', message: flagErr },
        });
      }

      const resolved = path.resolve(cwd, recipeArg);
      if (!fs.existsSync(resolved)) {
        return finish(`recipe.${sub}`, EXIT_CODES.FORMAT_OR_IO, {
          error: { code: 'FILE_NOT_FOUND', message: `Recipe file not found: ${resolved}` },
        });
      }

      let rawJson: unknown;
      try {
        rawJson = JSON.parse(fs.readFileSync(resolved, 'utf8'));
      } catch (err) {
        return finish(`recipe.${sub}`, EXIT_CODES.FORMAT_OR_IO, {
          error: {
            code: 'INVALID_JSON',
            message: `Failed to parse recipe JSON: ${err instanceof Error ? err.message : String(err)}`,
          },
        });
      }

      const mcp = await loadMcpServerModule();
      let recipe;
      try {
        recipe = mcp.validateRecipeStrict(rawJson);
      } catch (err) {
        return finish(`recipe.${sub}`, EXIT_CODES.USAGE_OR_SCHEMA, {
          error: {
            code: 'RECIPE_SCHEMA_ERROR',
            message: err instanceof Error ? err.message : String(err),
          },
        });
      }

      if (sub === 'transpile') {
        const target = getStringFlag(flags, '--target');
        if (target !== 'python' && target !== 'ijm') {
          return finish('recipe.transpile', EXIT_CODES.USAGE_OR_SCHEMA, {
            error: {
              code: 'INVALID_TARGET',
              message: 'Missing or invalid --target flag; expected "--target python" or "--target ijm".',
            },
          });
        }
        const transpiled = mcp.transpileRecipeToCode(recipe, target);
        const outFlag = getStringFlag(flags, '--out');
        let writtenPath: string | undefined;
        if (outFlag) {
          try {
            const writeRes = writeFileAtomicWithBackup(path.resolve(cwd, outFlag), transpiled.code);
            writtenPath = writeRes.targetPath;
          } catch (err) {
            return finish('recipe.transpile', EXIT_CODES.FORMAT_OR_IO, {
              error: {
                code: 'OUTPUT_WRITE_ERROR',
                message: err instanceof Error ? err.message : String(err),
              },
            });
          }
        }
        return finish('recipe.transpile', EXIT_CODES.OK, {
          data: { ...transpiled, writtenPath },
          humanText: transpiled.code,
        });
      }

      // `recipe run`
      const inputFlag = getStringFlag(flags, '--input');
      const fixtureFlag = getStringFlag(flags, '--fixture');
      if (inputFlag && fixtureFlag) {
        return finish('recipe.run', EXIT_CODES.USAGE_OR_SCHEMA, {
          error: {
            code: 'CONFLICTING_FLAGS',
            message: 'Specify either --input <file> or --fixture <id>, not both.',
          },
        });
      }

      const syncMode = getBoolFlag(flags, '--sync');
      if (syncMode) {
        const bridgeProbe = await probeRuntimeBridge({
          service: 'pixelogy',
          defaultPort: BIOSUITE_PORTS.pixelogy,
          runtimePath: path.join(pixelogyHomeDir, 'desktop-runtime.json'),
          probeHealth: options?.doctorDeps?.probeHttpHealth,
        });
        if (!bridgeProbe.reachable) {
          return finish('recipe.run', EXIT_CODES.BRIDGE_UNAVAILABLE, {
            data: { bridge: bridgeProbe },
            error: {
              code: 'BRIDGE_UNAVAILABLE',
              message: `Loopback :${BIOSUITE_PORTS.pixelogy} bridge unavailable (${bridgeProbe.reason ?? 'unreachable'}).`,
            },
          });
        }
      }

      let asset;
      if (inputFlag) {
        const resolvedInput = path.resolve(cwd, inputFlag);
        if (!fs.existsSync(resolvedInput)) {
          return finish('recipe.run', EXIT_CODES.FORMAT_OR_IO, {
            error: { code: 'FILE_NOT_FOUND', message: `Input image not found: ${resolvedInput}` },
          });
        }
        try {
          const state = new mcp.PixelogyMcpState();
          const loaded = await state.registerImageFromFile(resolvedInput, path.dirname(resolvedInput));
          if (!loaded.sniff.recognized) {
            return finish('recipe.run', EXIT_CODES.FORMAT_OR_IO, {
              error: {
                code: 'UNRECOGNIZED_FORMAT',
                message: `Unrecognized input image format: ${resolvedInput}`,
              },
            });
          }
          asset = loaded.asset;
        } catch (err) {
          return finish('recipe.run', EXIT_CODES.FORMAT_OR_IO, {
            error: {
              code: 'INPUT_IO_ERROR',
              message: err instanceof Error ? err.message : String(err),
            },
          });
        }
      } else {
        const chosenFixture = fixtureFlag ?? 'western_blot_dilution_v1';
        const matchFixture = mcp.FIXTURE_CATALOG.find((f) => f.id === chosenFixture);
        if (!matchFixture) {
          return finish('recipe.run', EXIT_CODES.USAGE_OR_SCHEMA, {
            error: { code: 'UNKNOWN_FIXTURE', message: `Unknown fixture "${chosenFixture}".` },
          });
        }
        asset = mcp.generateSyntheticFixture(matchFixture.id);
      }

      const maxClipped = recipe.inputContract?.rejectSaturatedFractionAbove ?? 0.005;
      let saturationBlocked = false;

      const executedSteps: Array<Record<string, unknown>> = [];
      for (const step of recipe.steps) {
        const params = (step.params ?? {}) as Record<string, unknown>;
        const channelIndex =
          typeof params.channelIndex === 'number'
            ? Math.max(0, Math.floor(params.channelIndex))
            : 0;
        const expectedLanes =
          typeof params.expectedLanes === 'number'
            ? Math.floor(params.expectedLanes)
            : typeof params.expectedLaneCount === 'number'
              ? Math.floor(params.expectedLaneCount)
              : undefined;
        const minAreaPx =
          typeof params.minAreaPx === 'number'
            ? Math.max(1, Math.floor(params.minAreaPx))
            : typeof params.min_area_px === 'number'
              ? Math.max(1, Math.floor(params.min_area_px))
              : 8;

        if (step.op === 'audit.checkSaturation') {
          const h = mcp.computeChannelHistogram(asset, channelIndex);
          const limit =
            typeof params.maxClippedFraction === 'number'
              ? params.maxClippedFraction
              : maxClipped;
          if (h.saturatedFraction > limit) {
            saturationBlocked = true;
          }
          executedSteps.push({
            stepId: step.stepId,
            op: step.op,
            saturatedFraction: h.saturatedFraction,
            limit,
            passed: h.saturatedFraction <= limit,
          });
        } else if (step.op === 'blot.detectLanes') {
          const lanes = await mcp.detectBlotLanesWasm(asset, channelIndex, expectedLanes);
          executedSteps.push({
            stepId: step.stepId,
            op: step.op,
            expectedLanes: expectedLanes ?? null,
            laneCount: lanes.length,
            lanes,
          });
        } else if (step.op === 'blot.quantifyBands') {
          const { bands } = await mcp.quantifyBlotBandsWasm(asset, channelIndex, expectedLanes);
          executedSteps.push({
            stepId: step.stepId,
            op: step.op,
            expectedLanes: expectedLanes ?? null,
            bandCount: bands.length,
          });
        } else if (step.op === 'segment.watershed') {
          const seg = await mcp.segmentCellsInPlaneWasm(asset, channelIndex, minAreaPx);
          executedSteps.push({
            stepId: step.stepId,
            op: step.op,
            minAreaPx,
            cellCount: seg.cellCount,
            labelsSha256: seg.labelsSha256,
            um_per_px: seg.um_per_px,
            physicalMetrics: seg.physicalMetrics,
          });
        } else if (step.op === 'quant.colocalization') {
          const chA =
            typeof params.channelAIndex === 'number' ? Math.floor(params.channelAIndex) : 0;
          const chB =
            typeof params.channelBIndex === 'number'
              ? Math.floor(params.channelBIndex)
              : Math.min(1, asset.planes.length - 1);
          const coloc = await mcp.computeColocalizationMetricsWasm(
            asset,
            chA,
            chB,
            recipe.determinism.seed,
          );
          executedSteps.push({
            stepId: step.stepId,
            op: step.op,
            pearsonR: coloc.pearsonR,
            mandersM1: coloc.mandersM1,
            mandersM2: coloc.mandersM2,
          });
        } else if (
          step.op === 'preprocess.subtractBackground' ||
          step.op === 'preprocess.gaussian' ||
          step.op === 'preprocess.flatfield'
        ) {
          const pre = mcp.applyPreprocessingStepToAsset(asset, step.op, params);
          asset = pre.derivedAsset;
          executedSteps.push({
            stepId: step.stepId,
            op: step.op,
            ok: true,
            paramsApplied: params,
            meanIntensityBefore: pre.meanIntensityBefore,
            meanIntensityAfter: pre.meanIntensityAfter,
            workingPlanesSha256: pre.workingPlanesSha256,
          });
        } else {
          // NEVER silently return ok: true for unexecuted/unsupported recipe steps!
          return finish('recipe.run', EXIT_CODES.USAGE_OR_SCHEMA, {
            data: {
              recipeId: recipe.recipeId,
              assetId: asset.assetId,
              failedStepId: step.stepId,
              unsupportedOp: step.op,
              executedSteps,
            },
            error: {
              code: 'UNSUPPORTED_RECIPE_STEP',
              message: `Unsupported or unimplemented recipe step "${step.stepId}" (op="${step.op}"). Refusing silent no-op execution.`,
            },
          });
        }
      }

      const allowFlagged = getBoolFlag(flags, '--allow-flagged');
      if (saturationBlocked && !allowFlagged) {
        return finish('recipe.run', EXIT_CODES.INTEGRITY_BLOCKER, {
          data: {
            recipeId: recipe.recipeId,
            assetId: asset.assetId,
            inputSha256: asset.sha256,
            seed: recipe.determinism.seed,
            executedSteps,
            integrityBlocked: true,
          },
          error: {
            code: 'SATURATION_BLOCKER',
            message:
              'Saturation ceiling exceeded during recipe execution. Pass --allow-flagged only after scientific review.',
          },
        });
      }

      return finish('recipe.run', EXIT_CODES.OK, {
        data: {
          recipeId: recipe.recipeId,
          assetId: asset.assetId,
          inputSha256: asset.sha256,
          seed: recipe.determinism.seed,
          executedSteps,
          integrityBlockedOverridden: saturationBlocked && allowFlagged,
        },
        humanText: `Executed recipe "${recipe.recipeId}" (${executedSteps.length} steps) on ${asset.assetId}.`,
      });
    }

    // =========================================================================
    // 5. `pixelogy mcp stdio|http [--port 47851] [--privacy ...] [--metrics-only] [--airgapped]`
    // =========================================================================
    if (cmd === 'mcp') {
      const flagErr = validateAllowedFlags(parsed, [
        '--port',
        '--privacy',
        '--metrics-only',
        '--airgapped',
        '--workspace-root',
      ]);
      if (flagErr) {
        return finish('mcp', EXIT_CODES.USAGE_OR_SCHEMA, {
          error: { code: 'INVALID_FLAGS', message: flagErr },
        });
      }
      const transport = positionals[1];
      if (transport !== 'stdio' && transport !== 'http') {
        return finish('mcp', EXIT_CODES.USAGE_OR_SCHEMA, {
          error: {
            code: 'INVALID_TRANSPORT',
            message:
              'Usage: pixelogy mcp stdio|http [--port 47851] [--privacy open|metrics_only|airgapped] [--metrics-only] [--airgapped] [--workspace-root <dir>]',
          },
        });
      }

      const rawWorkspaceRoot = getStringFlag(flags, '--workspace-root');
      let workspaceRoot: string;
      try {
        workspaceRoot = validateSafeWorkspaceRoot(
          rawWorkspaceRoot ?? path.join(homeDir, 'OSI-Vault'),
          homeDir,
        );
      } catch (err) {
        return finish('mcp', EXIT_CODES.USAGE_OR_SCHEMA, {
          error: {
            code: 'FORBIDDEN_WORKSPACE_ROOT',
            message: err instanceof Error ? err.message : String(err),
          },
        });
      }

      const privacyResolved = resolveCombinedPrivacyFlags(flags);
      if ('error' in privacyResolved) {
        return finish('mcp', EXIT_CODES.USAGE_OR_SCHEMA, {
          error: { code: 'INVALID_PRIVACY_TIER', message: privacyResolved.error },
        });
      }
      const privacyTier = privacyResolved.tier;

      const portRaw = getStringFlag(flags, '--port');
      let port: number = BIOSUITE_PORTS.pixelogy;
      if (portRaw !== undefined) {
        if (!/^\d+$/.test(portRaw)) {
          return finish('mcp', EXIT_CODES.USAGE_OR_SCHEMA, {
            error: { code: 'INVALID_PORT', message: `Invalid numeric --port "${portRaw}".` },
          });
        }
        port = Number.parseInt(portRaw, 10);
        if (!Number.isInteger(port) || port < 0 || port > 65535) {
          return finish('mcp', EXIT_CODES.USAGE_OR_SCHEMA, {
            error: { code: 'INVALID_PORT', message: `Port ${port} out of range (0-65535).` },
          });
        }
      }

      if (options?.mcpStarter) {
        const startedRes = await options.mcpStarter({ transport, port, privacyTier });
        return finish(`mcp.${transport}`, EXIT_CODES.OK, {
          data: { transport, port, privacyTier, workspaceRoot, ...startedRes },
        });
      }

      try {
        const mcp = await loadMcpServerModule();
        if (transport === 'stdio') {
          const handle = mcp.startMcpStdioServer({ pixelogyHomeDir, privacyTier, workspaceRoot });
          await handle.closed;
          return finish('mcp.stdio', EXIT_CODES.OK, {
            data: { transport: 'stdio', privacyTier, workspaceRoot },
          });
        }

        const handle = await mcp.startMcpHttpServer({
          pixelogyHomeDir,
          port,
          privacyTier,
          workspaceRoot,
        });
        emitErr(
          `Pixelogy MCP Streamable HTTP listening at ${handle.mcpUrl} (privacy=${handle.server.policy.tier})\n`,
        );
        await new Promise<void>((resolve) => {
          const onSignal = () => {
            void handle.close().finally(resolve);
          };
          process.once('SIGINT', onSignal);
          process.once('SIGTERM', onSignal);
        });
        return finish('mcp.http', EXIT_CODES.OK, {
          data: { transport: 'http', port: handle.port, mcpUrl: handle.mcpUrl, privacyTier },
        });
      } catch (err) {
        return finish(`mcp.${transport}`, EXIT_CODES.BRIDGE_UNAVAILABLE, {
          error: {
            code: 'MCP_SERVER_START_ERROR',
            message: err instanceof Error ? err.message : String(err),
          },
        });
      }
    }

    // =========================================================================
    // 6. `pixelogy init-agent [dir] [--force] [--with-project-mcp] [--privacy ...] [--metrics-only] [--airgapped] [--json]`
    // =========================================================================
    if (cmd === 'init-agent') {
      const flagErr = validateAllowedFlags(parsed, [
        '--force',
        '--with-project-mcp',
        '--privacy',
        '--metrics-only',
        '--airgapped',
      ]);
      if (flagErr) {
        return finish('init-agent', EXIT_CODES.USAGE_OR_SCHEMA, {
          error: { code: 'INVALID_FLAGS', message: flagErr },
        });
      }
      const targetDir = positionals[1] ? path.resolve(cwd, positionals[1]!) : cwd;
      const privacyResolved = resolveCombinedPrivacyFlags(flags);
      if ('error' in privacyResolved) {
        return finish('init-agent', EXIT_CODES.USAGE_OR_SCHEMA, {
          error: { code: 'INVALID_PRIVACY_TIER', message: privacyResolved.error },
        });
      }
      try {
        const res = initAgentProject({
          targetDir,
          force: getBoolFlag(flags, '--force'),
          withProjectMcp: getBoolFlag(flags, '--with-project-mcp'),
          privacyTier: privacyResolved.tier,
          platform: options?.platform,
          env: options?.env,
        });
        const summaryLines = res.files.map(
          (f) =>
            `  [${f.status}] ${f.file}${f.backupPath ? ` (backup: ${path.basename(f.backupPath)})` : ''}`,
        );
        return finish('init-agent', EXIT_CODES.OK, {
          data: res,
          humanText: `Initialized Pixelogy agent files in ${res.targetDir}:\n${summaryLines.join('\n')}`,
        });
      } catch (err) {
        return finish('init-agent', EXIT_CODES.FORMAT_OR_IO, {
          error: {
            code: 'INIT_AGENT_IO_ERROR',
            message: err instanceof Error ? err.message : String(err),
          },
        });
      }
    }

    // =========================================================================
    // 7. `pixelogy install-agent [--host ...] [--scope user|project] [--dry-run] [--json]`
    // =========================================================================
    if (cmd === 'install-agent') {
      const flagErr = validateAllowedFlags(parsed, [
        '--host',
        '--scope',
        '--privacy',
        '--metrics-only',
        '--airgapped',
        '--dry-run',
        '--command',
        '--workspace-root',
        '--follow-symlinks',
      ]);
      if (flagErr) {
        return finish('install-agent', EXIT_CODES.USAGE_OR_SCHEMA, {
          error: { code: 'INVALID_FLAGS', message: flagErr },
        });
      }
      const rawHost = getStringFlag(flags, '--host') ?? 'all';
      const validHosts = new Set<string>([...AGENT_HOSTS, 'all']);
      if (!validHosts.has(rawHost)) {
        return finish('install-agent', EXIT_CODES.USAGE_OR_SCHEMA, {
          error: {
            code: 'INVALID_HOST',
            message: `Unknown --host "${rawHost}". Supported: ${[...AGENT_HOSTS, 'all'].join(', ')}.`,
          },
        });
      }

      const scopeRaw = getStringFlag(flags, '--scope') ?? 'user';
      if (scopeRaw !== 'user' && scopeRaw !== 'project') {
        return finish('install-agent', EXIT_CODES.USAGE_OR_SCHEMA, {
          error: { code: 'INVALID_SCOPE', message: 'Invalid --scope; expected "user" or "project".' },
        });
      }

      if (scopeRaw === 'project' && rawHost !== 'all' && !isProjectScopedHost(rawHost as AgentHost)) {
        return finish('install-agent', EXIT_CODES.USAGE_OR_SCHEMA, {
          error: {
            code: 'UNSUPPORTED_PROJECT_SCOPE_HOST',
            message: `Host "${rawHost}" only supports --scope user; project-scoped hosts are claude-code, codex, antigravity.`,
          },
        });
      }

      const privacyResolved = resolveCombinedPrivacyFlags(flags);
      if ('error' in privacyResolved) {
        return finish('install-agent', EXIT_CODES.USAGE_OR_SCHEMA, {
          error: { code: 'INVALID_PRIVACY_TIER', message: privacyResolved.error },
        });
      }

      try {
        const res = installAgentHosts({
          host: rawHost as AgentHostTarget,
          scope: scopeRaw,
          dryRun: getBoolFlag(flags, '--dry-run'),
          ...(privacyResolved.explicit ? { privacyTier: privacyResolved.tier } : {}),
          explicitPrivacy: privacyResolved.explicit,
          workspaceRoot: getStringFlag(flags, '--workspace-root'),
          allowFollowSymlinks: getBoolFlag(flags, '--follow-symlinks'),
          command: getStringFlag(flags, '--command'),
          homeDir,
          cwd,
          platform: options?.platform,
          env: options?.env,
        });

        const lines = res.actions.map(
          (a) =>
            `  [${a.status}] ${a.host}${a.configPath ? ` -> ${a.configPath}` : ''}${a.backupPath ? ` (backup: ${a.backupPath})` : ''}`,
        );
        return finish('install-agent', EXIT_CODES.OK, {
          data: res,
          humanText: `Pixelogy MCP agent registration (${res.dryRun ? 'DRY RUN' : 'APPLIED'}):\n${lines.join('\n')}`,
        });
      } catch (err) {
        return finish('install-agent', EXIT_CODES.FORMAT_OR_IO, {
          error: {
            code: 'INSTALL_IO_ERROR',
            message: err instanceof Error ? err.message : String(err),
          },
        });
      }
    }

    // =========================================================================
    // 8. `pixelogy doctor [--strict-bridge] [--json]`
    // =========================================================================
    if (cmd === 'doctor') {
      const flagErr = validateAllowedFlags(parsed, ['--strict-bridge']);
      if (flagErr) {
        return finish('doctor', EXIT_CODES.USAGE_OR_SCHEMA, {
          error: { code: 'INVALID_FLAGS', message: flagErr },
        });
      }
      const report = await runDoctorDiagnostics({
        homeDir,
        pixelogyHomeDir,
        ...options?.doctorDeps,
      });
      const strictBridge = getBoolFlag(flags, '--strict-bridge');
      if (strictBridge && !report.bridge.reachable) {
        return finish('doctor', EXIT_CODES.BRIDGE_UNAVAILABLE, {
          data: report,
          error: {
            code: 'BRIDGE_UNAVAILABLE',
            message: `Pixelogy :${BIOSUITE_PORTS.pixelogy} bridge unavailable: ${report.bridge.reason ?? 'not running'}`,
          },
        });
      }

      if (!report.ok) {
        return finish('doctor', EXIT_CODES.INTEGRITY_BLOCKER, {
          data: report,
          error: {
            code: 'INSECURE_RUNTIME_PERMISSIONS',
            message:
              'Insecure permissions detected on ~/.pixelogy/mcp-token or desktop-runtime.json (must be 0600 owner-only).',
          },
        });
      }

      const lines = [
        `Pixelogy Bridge (:${report.bridge.port}): ${report.bridge.reachable ? 'ONLINE' : 'OFFLINE'}`,
        `SigCurve Bridge (:47841): ${report.siblingBridges.sigcurve.reachable ? 'ONLINE' : 'OFFLINE'}`,
        `FlowCyto Bridge (:47831): ${report.siblingBridges.flowcyto.reachable ? 'ONLINE' : 'OFFLINE'}`,
        `bioformats2raw: ${report.bioformats2raw.installed ? report.bioformats2raw.path : 'not installed (optional)'}`,
        `Personal AI CLIs: ${Object.entries(report.personalAiClis)
          .map(([k, v]) => `${k}=${v.installed ? 'installed' : 'missing'}`)
          .join(', ')}`,
      ];
      return finish('doctor', EXIT_CODES.OK, {
        data: report,
        humanText: lines.join('\n'),
      });
    }

    // =========================================================================
    // 9. `pixelogy sync status [--json]`
    // =========================================================================
    if (cmd === 'sync') {
      const flagErr = validateAllowedFlags(parsed, []);
      if (flagErr) {
        return finish('sync', EXIT_CODES.USAGE_OR_SCHEMA, {
          error: { code: 'INVALID_FLAGS', message: flagErr },
        });
      }
      const sub = positionals[1];
      if (sub !== 'status') {
        return finish('sync', EXIT_CODES.USAGE_OR_SCHEMA, {
          error: { code: 'INVALID_SUBCOMMAND', message: 'Usage: pixelogy sync status [--json]' },
        });
      }
      const bridge = await probeRuntimeBridge({
        service: 'pixelogy',
        defaultPort: BIOSUITE_PORTS.pixelogy,
        runtimePath: path.join(pixelogyHomeDir, 'desktop-runtime.json'),
        probeHealth: options?.doctorDeps?.probeHttpHealth,
      });
      if (!bridge.reachable) {
        return finish('sync.status', EXIT_CODES.BRIDGE_UNAVAILABLE, {
          data: bridge,
          error: {
            code: 'BRIDGE_UNAVAILABLE',
            message: `Bridge :${BIOSUITE_PORTS.pixelogy} unavailable (${bridge.reason ?? 'not running'}).`,
          },
        });
      }
      return finish('sync.status', EXIT_CODES.OK, {
        data: bridge,
        humanText: `Pixelogy bridge ONLINE at ${bridge.mcpHttpUrl ?? `127.0.0.1:${bridge.port}`} (PID ${bridge.pid})`,
      });
    }

    // =========================================================================
    // 10. `pixelogy models list [--tier tier_a|tier_b] [--json] | inspect <id> [--json]`
    // =========================================================================
    if (cmd === 'models') {
      const sub = positionals[1] ?? 'list';
      const allowedModelFlags = sub === 'list' ? ['--tier'] : [];
      const flagErr = validateAllowedFlags(parsed, allowedModelFlags);
      if (flagErr) {
        return finish('models', EXIT_CODES.USAGE_OR_SCHEMA, {
          error: { code: 'INVALID_FLAGS', message: flagErr },
        });
      }
      const catalogMod = await loadModelCatalogModule();
      const formatTierBadge = (tier?: string): string =>
        tier === 'tier_b_gpu_ort' ? 'TIER B: GPU/ORT' : 'TIER A: tract-onnx';

      if (sub === 'list') {
        const rawTier = getStringFlag(parsed.flags, '--tier');
        let tierFilter: 'tier_a_tract' | 'tier_b_gpu_ort' | undefined;
        if (rawTier !== undefined) {
          const norm = rawTier.trim().toLowerCase().replace(/-/g, '_');
          if (norm === 'tier_a' || norm === 'tier_a_tract' || norm === 'a') {
            tierFilter = 'tier_a_tract';
          } else if (norm === 'tier_b' || norm === 'tier_b_gpu_ort' || norm === 'b') {
            tierFilter = 'tier_b_gpu_ort';
          } else {
            return finish('models.list', EXIT_CODES.USAGE_OR_SCHEMA, {
              error: {
                code: 'INVALID_TIER',
                message: `Invalid --tier "${rawTier}". Expected tier_a or tier_b.`,
              },
            });
          }
        }

        const filteredEntries = tierFilter
          ? catalogMod.MODEL_CATALOG.filter((entry) => entry.tier === tierFilter)
          : catalogMod.MODEL_CATALOG;

        const models = filteredEntries.map((entry) => ({
          ...entry,
          licenseValidation: catalogMod.validateModelLicense(entry, { allowTemplateDigest: true }),
        }));
        const allValid = models.every((m) => m.licenseValidation.valid);
        const lines = [
          `Pixelogy Opt-In V2 ONNX Model Catalog (${models.length} license-cleared entries, 0 bundled weights${tierFilter ? `, tier=${tierFilter}` : ''}):`,
          ...models.flatMap((m) => [
            `  - ${m.id} [${formatTierBadge(m.tier)} | ${m.runtime ?? 'tract_onnx_cpu'} | ${m.decoderTask ?? 'unknown'} | ${m.spdxId} | ${m.sizeMb.toFixed(1)} MB | ${m.licenseValidation.valid ? 'CLEARED' : 'BLOCKED'}]: ${m.name}`,
            `    Datasets: ${m.trainingDatasets.join(', ')}`,
            ...(m.exportRecipe ? [`    Export: ${m.exportRecipe}`] : []),
          ]),
        ];
        return finish('models.list', allValid ? EXIT_CODES.OK : EXIT_CODES.INTEGRITY_BLOCKER, {
          data: {
            models,
            count: models.length,
            tierFilter: tierFilter ?? null,
            allLicenseCleared: allValid,
          },
          humanText: lines.join('\n'),
        });
      }

      if (sub === 'inspect') {
        const id = positionals[2];
        if (!id) {
          return finish('models.inspect', EXIT_CODES.USAGE_OR_SCHEMA, {
            error: {
              code: 'MISSING_MODEL_ID',
              message: 'Usage: pixelogy models inspect <model-id> [--json]',
            },
          });
        }
        const lookup = catalogMod.findCatalogModel ?? catalogMod.getModelCatalogEntry;
        const entry = lookup(id);
        if (!entry) {
          return finish('models.inspect', EXIT_CODES.USAGE_OR_SCHEMA, {
            error: { code: 'MODEL_NOT_FOUND', message: `Unknown model catalog ID "${id}".` },
          });
        }
        const licenseValidation = catalogMod.validateModelLicense(entry, {
          allowTemplateDigest: true,
        });
        const resolvedFromAlias = entry.id !== id ? id : undefined;
        const humanLines = [
          `${entry.name} (${entry.id})`,
          ...(resolvedFromAlias ? [`  Alias Resolved: ${resolvedFromAlias} -> ${entry.id}`] : []),
          `  Tier: ${formatTierBadge(entry.tier)} (${entry.tier ?? 'tier_a_tract'})`,
          `  Runtime: ${entry.runtime ?? 'tract_onnx_cpu'}`,
          ...(entry.decoderTask ? [`  Decoder Task: ${entry.decoderTask}`] : []),
          `  License: ${entry.spdxId} (${entry.license})`,
          `  Size: ${entry.sizeMb} MB`,
          `  SHA-256: ${entry.expectedSha256 ?? 'BYO-ONNX user-supplied (0 bundled weights)'}`,
          `  Datasets: ${entry.trainingDatasets.join(', ')}`,
          ...(entry.exportRecipe ? [`  Export Recipe: ${entry.exportRecipe}`] : []),
          `  Source: ${entry.sourceUrl}`,
          ...(entry.notes ? [`  Notes: ${entry.notes}`] : []),
          `  Validation: ${licenseValidation.valid ? 'CLEARED' : licenseValidation.reasons.join('; ')}`,
        ];
        return finish(
          'models.inspect',
          licenseValidation.valid ? EXIT_CODES.OK : EXIT_CODES.INTEGRITY_BLOCKER,
          {
            data: {
              model: entry,
              licenseValidation,
              ...(resolvedFromAlias ? { resolvedFromAlias } : {}),
            },
            humanText: humanLines.join('\n'),
          },
        );
      }

      return finish('models', EXIT_CODES.USAGE_OR_SCHEMA, {
        error: {
          code: 'INVALID_SUBCOMMAND',
          message:
            'Usage: pixelogy models list [--tier tier_a|tier_b] [--json] | pixelogy models inspect <id> [--json]',
        },
      });
    }

    // =========================================================================
    // 11. `pixelogy scan-manuscript <files...> [--allow-flagged] [--params ...] [--json]`
    // =========================================================================
    if (cmd === 'scan-manuscript') {
      const flagErr = validateAllowedFlags(parsed, [
        '--allow-flagged',
        '--params',
        '--min-ncc',
        '--no-splice',
        '--no-intra-panel',
      ]);
      if (flagErr) {
        return finish('scan-manuscript', EXIT_CODES.USAGE_OR_SCHEMA, {
          error: { code: 'INVALID_FLAGS', message: flagErr },
        });
      }
      const res = await runScanManuscriptCli({
        inputs: positionals.slice(1),
        cwd,
        allowFlagged: getBoolFlag(flags, '--allow-flagged'),
        paramsArg: getStringFlag(flags, '--params'),
        minNccArg: getStringFlag(flags, '--min-ncc'),
        noSplice: getBoolFlag(flags, '--no-splice'),
        noIntraPanel: getBoolFlag(flags, '--no-intra-panel'),
      });
      if (res.stderrNote) {
        emitErr(res.stderrNote);
      }
      return finish(res.command, res.exitCode, {
        data: res.data,
        error: res.error,
        humanText: res.humanText,
      });
    }

    // =========================================================================
    // 12. `pixelogy v2 <assay> [--input <file> | --fixture <id>] [--assay <sub-assay>] [--params <json>] [--json]`
    // =========================================================================
    if (cmd === 'v2') {
      const flagErr = validateAllowedFlags(parsed, [
        '--input',
        '--fixture',
        '--assay',
        '--params',
      ]);
      if (flagErr) {
        return finish('v2', EXIT_CODES.USAGE_OR_SCHEMA, {
          error: { code: 'INVALID_FLAGS', message: flagErr },
        });
      }
      const res = await runV2AssayCli({
        assayRaw: positionals[1],
        cwd,
        pixelogyHomeDir,
        inputArg: getStringFlag(flags, '--input'),
        fixtureArg: getStringFlag(flags, '--fixture'),
        subAssayArg: getStringFlag(flags, '--assay'),
        paramsArg: getStringFlag(flags, '--params'),
      });
      return finish(res.command, res.exitCode, {
        data: res.data,
        error: res.error,
        humanText: res.humanText,
      });
    }

    // =========================================================================
    // 13. `pixelogy plugin list|validate|run ... [--json]`
    // =========================================================================
    if (cmd === 'plugin') {
      const flagErr = validateAllowedFlags(parsed, [
        '--dir',
        '--input',
        '--fixture',
        '--params',
        '--timeout-ms',
      ]);
      if (flagErr) {
        return finish('plugin', EXIT_CODES.USAGE_OR_SCHEMA, {
          error: { code: 'INVALID_FLAGS', message: flagErr },
        });
      }
      const res = await runPluginCli({
        subcommand: positionals[1],
        targetArg: positionals[2],
        cwd,
        pixelogyHomeDir,
        dirArg: getStringFlag(flags, '--dir'),
        inputArg: getStringFlag(flags, '--input'),
        fixtureArg: getStringFlag(flags, '--fixture'),
        paramsArg: getStringFlag(flags, '--params'),
        timeoutMsArg: getStringFlag(flags, '--timeout-ms'),
        pluginSdkOverride: options?.pluginSdkOverride,
      });
      return finish(res.command, res.exitCode, {
        data: res.data,
        error: res.error,
        humanText: res.humanText,
      });
    }

    return finish(cmd, EXIT_CODES.USAGE_OR_SCHEMA, {
      error: {
        code: 'UNKNOWN_COMMAND',
        message: `Unknown command "${cmd}". Run "pixelogy --help" for usage.`,
      },
    });
  } catch (err) {
    return finish(positionals[0] ?? 'cli', EXIT_CODES.FORMAT_OR_IO, {
      error: {
        code: 'UNEXPECTED_IO_ERROR',
        message: err instanceof Error ? err.message : String(err),
      },
    });
  }
}

export * from './agent-installer.js';
export * from './atomic-fs.js';
export * from './doctor.js';
export * from './exit-codes.js';
export * from './toml-merge.js';
export * from './v2-cli.js';
