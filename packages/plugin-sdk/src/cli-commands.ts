import { readFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import path from 'node:path';
import {
  BUILTIN_PLUGINS,
  getBuiltinPlugin,
} from './builtins.js';
import {
  DEFAULT_PLUGIN_TIMEOUT_MS,
  PluginSandboxError,
  PluginValidationError,
  runPluginSourceInSandbox,
  runSandboxedPlugin,
  validatePluginManifest,
} from './sandbox.js';
import {
  createImmutableRawPlaneView,
  deserializeRawPlane,
  type PixelogyPluginDefinition,
  type PixelogyPluginManifestInput,
  type RawPlaneView,
} from './schema.js';

export const PLUGIN_CLI_EXIT_CODES = {
  OK: 0,
  USAGE_OR_SCHEMA: 2,
  FORMAT_OR_IO: 3,
  INTEGRITY_BLOCKER: 4,
} as const;

export type PluginCliExitCode =
  (typeof PLUGIN_CLI_EXIT_CODES)[keyof typeof PLUGIN_CLI_EXIT_CODES];

export interface PluginCliOptions {
  cwd?: string;
  extraPlugins?: readonly PixelogyPluginDefinition[];
  timeoutMs?: number;
  maxOutputBytes?: number;
  writeStdout?: (chunk: string) => void;
  writeStderr?: (chunk: string) => void;
}

export interface PluginCliResult {
  exitCode: number;
  stdout: string;
  stderr: string;
  data?: unknown;
}

interface ParsedArgs {
  positionals: string[];
  flags: Map<string, string | boolean>;
  invalidBoolFlags: string[];
}

const NEGATIVE_NUMBER_RE = /^-(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;

function parseArgv(argv: readonly string[]): ParsedArgs {
  const positionals: string[] = [];
  const flags = new Map<string, string | boolean>();
  const invalidBoolFlags: string[] = [];

  const valueFlags = new Set(['input', 'params', 'manifest', 'timeout-ms', 'max-output-bytes']);

  for (let i = 0; i < argv.length; i++) {
    const token = argv[i] ?? '';
    if (token.startsWith('--')) {
      const stripped = token.slice(2);
      const eqIdx = stripped.indexOf('=');
      if (eqIdx !== -1) {
        const key = stripped.slice(0, eqIdx);
        const val = stripped.slice(eqIdx + 1);
        if (valueFlags.has(key)) {
          flags.set(key, val);
        } else {
          const norm = val.toLowerCase();
          if (norm === 'true') {
            flags.set(key, true);
          } else if (norm === 'false') {
            flags.set(key, false);
          } else {
            invalidBoolFlags.push(`--${key}=${val}`);
          }
        }
      } else if (valueFlags.has(stripped)) {
        const next = argv[i + 1];
        if (next !== undefined && (!next.startsWith('-') || NEGATIVE_NUMBER_RE.test(next))) {
          flags.set(stripped, next);
          i++;
        } else {
          flags.set(stripped, '');
        }
      } else {
        flags.set(stripped, true);
      }
    } else if (token === '-h') {
      flags.set('help', true);
    } else {
      positionals.push(token);
    }
  }

  return { positionals, flags, invalidBoolFlags };
}

class CliIoError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'CliIoError';
  }
}

async function readJsonFromPathOrInline(
  spec: string,
  cwd: string,
): Promise<unknown> {
  const trimmed = spec.trim();
  if (trimmed.startsWith('{') || trimmed.startsWith('[')) {
    return JSON.parse(trimmed) as unknown;
  }
  const resolved = path.resolve(cwd, trimmed);
  let content: string;
  try {
    content = await readFile(resolved, 'utf8');
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    throw new CliIoError(msg, { cause: err });
  }
  try {
    return JSON.parse(content) as unknown;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    throw new CliIoError(`Invalid JSON in file ${resolved}: ${msg}`, { cause: err });
  }
}

function isIntegrityOrLicenseIssue(messages: readonly string[]): boolean {
  const joined = messages.join(' ');
  return /(spdxlicense|license|gpl|lgpl|agpl|cc-by-nc|commons|forbidden.*permission|permissions:|network|fs_read|fs_write|mutate_raw_plane|privacy)/i.test(
    joined,
  );
}

function classifyPluginCliError(err: unknown): PluginCliExitCode {
  if (err instanceof CliIoError) {
    return PLUGIN_CLI_EXIT_CODES.FORMAT_OR_IO;
  }
  if (err instanceof PluginSandboxError) {
    return PLUGIN_CLI_EXIT_CODES.INTEGRITY_BLOCKER;
  }
  if (err instanceof PluginValidationError) {
    return isIntegrityOrLicenseIssue([err.message, ...err.issues])
      ? PLUGIN_CLI_EXIT_CODES.INTEGRITY_BLOCKER
      : PLUGIN_CLI_EXIT_CODES.USAGE_OR_SCHEMA;
  }
  if (err && typeof err === 'object') {
    const code = (err as NodeJS.ErrnoException).code;
    if (
      code === 'ENOENT' ||
      code === 'EACCES' ||
      code === 'EPERM' ||
      code === 'EISDIR' ||
      code === 'ENOTDIR'
    ) {
      return PLUGIN_CLI_EXIT_CODES.FORMAT_OR_IO;
    }
    const name = (err as Error).name;
    if (name === 'ZodError' || name === 'SyntaxError') {
      return PLUGIN_CLI_EXIT_CODES.USAGE_OR_SCHEMA;
    }
  }
  const msg = err instanceof Error ? err.message : String(err);
  if (/file not found|enoent|eisdir|unreadable|codec/i.test(msg)) {
    return PLUGIN_CLI_EXIT_CODES.FORMAT_OR_IO;
  }
  if (isIntegrityOrLicenseIssue([msg])) {
    return PLUGIN_CLI_EXIT_CODES.INTEGRITY_BLOCKER;
  }
  return PLUGIN_CLI_EXIT_CODES.USAGE_OR_SCHEMA;
}

function createSyntheticCalibrationPlane(): RawPlaneView {
  const width = 32;
  const height = 32;
  const data = new Float32Array(width * height);
  const cx = 15.5;
  const cy = 15.5;
  const sigma = 4.5;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const r2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
      data[y * width + x] = 100 + 1000 * Math.exp(-r2 / (2 * sigma * sigma));
    }
  }
  return createImmutableRawPlaneView({
    width,
    height,
    dtype: 'float32',
    bitDepth: 32,
    pixelSizeUm: 0.25,
    channelName: 'synthetic-gaussian',
    metadata: { syntheticDefault: true },
    data,
  });
}

function emitOutput(
  result: PluginCliResult,
  opts: PluginCliOptions,
): PluginCliResult {
  if (result.stdout && opts.writeStdout) {
    opts.writeStdout(result.stdout);
  }
  if (result.stderr && opts.writeStderr) {
    opts.writeStderr(result.stderr);
  }
  return result;
}

const HELP_TEXT = [
  'Usage: pixelogy plugin <command> [options]',
  '',
  'Commands:',
  '  list [--json]                                  List built-in and registered plugins',
  '  validate <manifest.json> [--json]              Validate a plugin manifest against SPDX & read-only schema',
  '  run <pluginId-or-file> [options]               Run a built-in or sandboxed JS plugin on a raw plane',
  '',
  'Run Options:',
  '  --input <path-or-json>       Serialized RawPlaneView JSON (uses 32x32 synthetic Gaussian plane if omitted)',
  '  --params <path-or-json>      JSON object of plugin parameters',
  '  --manifest <path>            Explicit manifest JSON file when running a raw JS plugin file',
  '  --timeout-ms <ms>            Hard sandbox termination timeout in ms (default: 5000)',
  '  --max-output-bytes <bytes>   Maximum serialized plugin output size in bytes',
  '  --json                       Emit machine-readable JSON output',
].join('\n') + '\n';

/**
 * Composable CLI dispatcher for `pixelogy plugin list|validate|run`.
 * Never invokes `process.exit`; returns structured `{ exitCode, stdout, stderr, data }`.
 * Maps errors strictly by contract class: 0=OK, 2=Validation/Usage, 3=I/O/Codec, 4=Integrity/License/Sandbox.
 */
export async function runPluginCliCommand(
  argv: readonly string[],
  opts: PluginCliOptions = {},
): Promise<PluginCliResult> {
  const cwd = opts.cwd ?? process.cwd();
  const parsed = parseArgv(argv);
  const subcommand = parsed.positionals[0];
  const asJson = parsed.flags.get('json') === true;

  if (parsed.invalidBoolFlags.length > 0) {
    const msg = `Invalid boolean flag value(s): ${parsed.invalidBoolFlags.join(', ')} (expected true or false)`;
    return emitOutput(
      {
        exitCode: PLUGIN_CLI_EXIT_CODES.USAGE_OR_SCHEMA,
        stdout: asJson ? `${JSON.stringify({ ok: false, error: msg }, null, 2)}\n` : '',
        stderr: asJson ? '' : `Error: ${msg}\n`,
      },
      opts,
    );
  }

  if (!subcommand || subcommand === 'help' || parsed.flags.get('help') === true) {
    return emitOutput(
      {
        exitCode: PLUGIN_CLI_EXIT_CODES.OK,
        stdout: asJson
          ? `${JSON.stringify({ commands: ['list', 'validate', 'run'], help: HELP_TEXT.trim() }, null, 2)}\n`
          : HELP_TEXT,
        stderr: '',
      },
      opts,
    );
  }

  const allPlugins: PixelogyPluginDefinition[] = [
    ...BUILTIN_PLUGINS,
    ...(opts.extraPlugins ?? []),
  ];

  if (subcommand === 'list') {
    const items = allPlugins.map((p) => ({
      id: p.manifest.id,
      name: p.manifest.name,
      version: p.manifest.version,
      spdxLicense: p.manifest.spdxLicense,
      permissions: p.manifest.permissions,
      description: p.manifest.description,
    }));

    const stdout = asJson
      ? `${JSON.stringify({ plugins: items }, null, 2)}\n`
      : items
          .map(
            (p) =>
              `${p.id}  v${p.version}  [${p.spdxLicense}]  (${p.permissions.join(', ')}) — ${p.name}`,
          )
          .join('\n') + '\n';

    return emitOutput({ exitCode: PLUGIN_CLI_EXIT_CODES.OK, stdout, stderr: '', data: items }, opts);
  }

  if (subcommand === 'validate') {
    const manifestArg = parsed.positionals[1];
    if (!manifestArg) {
      const stderr = 'Error: Missing <manifest.json> argument. Usage: pixelogy plugin validate <manifest.json>\n';
      return emitOutput({ exitCode: PLUGIN_CLI_EXIT_CODES.USAGE_OR_SCHEMA, stdout: '', stderr }, opts);
    }

    let rawManifest: unknown;
    try {
      rawManifest = await readJsonFromPathOrInline(manifestArg, cwd);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      const payload = { ok: false, errors: [`Failed to read manifest JSON: ${msg}`] };
      const exitCode = classifyPluginCliError(err);
      return emitOutput(
        {
          exitCode,
          stdout: asJson ? `${JSON.stringify(payload, null, 2)}\n` : '',
          stderr: asJson ? '' : `Error: Failed to read manifest JSON: ${msg}\n`,
          data: payload,
        },
        opts,
      );
    }

    const validation = validatePluginManifest(rawManifest);
    if (validation.ok) {
      const payload = { ok: true, manifest: validation.manifest };
      const stdout = asJson
        ? `${JSON.stringify(payload, null, 2)}\n`
        : `VALID: ${validation.manifest.id}@${validation.manifest.version} (${validation.manifest.spdxLicense}; permissions: ${validation.manifest.permissions.join(', ')})\n`;
      return emitOutput({ exitCode: PLUGIN_CLI_EXIT_CODES.OK, stdout, stderr: '', data: payload }, opts);
    }

    const payload = { ok: false, errors: validation.errors };
    const exitCode = isIntegrityOrLicenseIssue(validation.errors)
      ? PLUGIN_CLI_EXIT_CODES.INTEGRITY_BLOCKER
      : PLUGIN_CLI_EXIT_CODES.USAGE_OR_SCHEMA;
    const stderr = asJson
      ? ''
      : `INVALID MANIFEST:\n${validation.errors.map((e) => `  - ${e}`).join('\n')}\n`;
    const stdout = asJson ? `${JSON.stringify(payload, null, 2)}\n` : '';
    return emitOutput({ exitCode, stdout, stderr, data: payload }, opts);
  }

  if (subcommand === 'run') {
    const target = parsed.positionals[1];
    if (!target) {
      const stderr =
        'Error: Missing <pluginId-or-file> argument. Usage: pixelogy plugin run <pluginId-or-file> [--input <json>] [--params <json>] [--json]\n';
      return emitOutput({ exitCode: PLUGIN_CLI_EXIT_CODES.USAGE_OR_SCHEMA, stdout: '', stderr }, opts);
    }

    let plane: RawPlaneView;
    let usedDefaultPlane = false;
    const inputFlag = parsed.flags.get('input');
    if (typeof inputFlag === 'string' && inputFlag.length > 0) {
      try {
        const rawInput = await readJsonFromPathOrInline(inputFlag, cwd);
        plane = deserializeRawPlane(rawInput);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        return emitOutput(
          {
            exitCode: classifyPluginCliError(err),
            stdout: asJson ? `${JSON.stringify({ ok: false, error: msg }, null, 2)}\n` : '',
            stderr: asJson ? '' : `Error loading --input plane: ${msg}\n`,
          },
          opts,
        );
      }
    } else {
      plane = createSyntheticCalibrationPlane();
      usedDefaultPlane = true;
    }

    let params: Record<string, unknown> = {};
    const paramsFlag = parsed.flags.get('params');
    if (typeof paramsFlag === 'string' && paramsFlag.length > 0) {
      try {
        const parsedParams = await readJsonFromPathOrInline(paramsFlag, cwd);
        if (parsedParams === null || typeof parsedParams !== 'object' || Array.isArray(parsedParams)) {
          throw new PluginValidationError('--params must be a JSON object');
        }
        params = parsedParams as Record<string, unknown>;
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        return emitOutput(
          {
            exitCode: classifyPluginCliError(err),
            stdout: asJson ? `${JSON.stringify({ ok: false, error: msg }, null, 2)}\n` : '',
            stderr: asJson ? '' : `Error loading --params: ${msg}\n`,
          },
          opts,
        );
      }
    }

    const timeoutFlag = parsed.flags.get('timeout-ms');
    const timeoutMs =
      typeof timeoutFlag === 'string' && timeoutFlag.length > 0
        ? Number(timeoutFlag)
        : (opts.timeoutMs ?? DEFAULT_PLUGIN_TIMEOUT_MS);

    const maxOutFlag = parsed.flags.get('max-output-bytes');
    const maxOutputBytes =
      typeof maxOutFlag === 'string' && maxOutFlag.length > 0
        ? Number(maxOutFlag)
        : opts.maxOutputBytes;

    try {
      const registered =
        allPlugins.find((p) => p.manifest.id === target) ?? getBuiltinPlugin(target);

      let result;
      if (registered) {
        result = await runSandboxedPlugin(registered, plane, params, {
          timeoutMs,
          ...(maxOutputBytes !== undefined ? { maxOutputBytes } : {}),
        });
      } else {
        const filePath = path.resolve(cwd, target);
        if (!existsSync(filePath)) {
          throw new CliIoError(
            `Unknown plugin id "${target}" and file not found at ${filePath}`,
          );
        }
        let source: string;
        try {
          source = await readFile(filePath, 'utf8');
        } catch (err) {
          throw new CliIoError(err instanceof Error ? err.message : String(err), { cause: err });
        }
        let explicitManifest: PixelogyPluginManifestInput | undefined;
        const manifestFlag = parsed.flags.get('manifest');
        if (typeof manifestFlag === 'string' && manifestFlag.length > 0) {
          explicitManifest = (await readJsonFromPathOrInline(
            manifestFlag,
            cwd,
          )) as PixelogyPluginManifestInput;
        }
        result = await runPluginSourceInSandbox(source, plane, {
          manifest: explicitManifest,
          params,
          timeoutMs,
          ...(maxOutputBytes !== undefined ? { maxOutputBytes } : {}),
        });
      }

      const finalResult = usedDefaultPlane
        ? {
            ...result,
            warnings: [
              ...result.warnings,
              'Using default 32x32 synthetic Gaussian calibration plane because --input was omitted.',
            ],
          }
        : result;

      const stdout = asJson
        ? `${JSON.stringify(finalResult, null, 2)}\n`
        : [
            `Plugin: ${finalResult.provenance.pluginId}@${finalResult.provenance.pluginVersion} (${finalResult.provenance.runtime}, ${finalResult.provenance.durationMs.toFixed(2)} ms)`,
            `Input SHA-256: ${finalResult.provenance.inputSha256} (unmodified=${String(finalResult.provenance.inputUnmodified)})`,
            `Metrics: ${JSON.stringify(finalResult.metrics)}`,
            `Tables: ${finalResult.tables.length}, Overlays: ${finalResult.overlays.length}, Warnings: ${finalResult.warnings.length}`,
          ].join('\n') + '\n';

      return emitOutput({ exitCode: PLUGIN_CLI_EXIT_CODES.OK, stdout, stderr: '', data: finalResult }, opts);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      return emitOutput(
        {
          exitCode: classifyPluginCliError(err),
          stdout: asJson ? `${JSON.stringify({ ok: false, error: msg }, null, 2)}\n` : '',
          stderr: asJson ? '' : `Error running plugin "${target}": ${msg}\n`,
        },
        opts,
      );
    }
  }

  return emitOutput(
    {
      exitCode: PLUGIN_CLI_EXIT_CODES.USAGE_OR_SCHEMA,
      stdout: '',
      stderr: `Unknown plugin subcommand "${subcommand}". Run "pixelogy plugin help" for usage.\n`,
    },
    opts,
  );
}
