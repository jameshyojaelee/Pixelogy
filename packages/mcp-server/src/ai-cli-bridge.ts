import { execFileSync, spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { z } from 'zod';
import type { PrivacyPolicy, PrivacyTier } from '@pixelogy/data';
import type { McpAuditLogger } from './audit.js';
import {
  PRIVACY_AIRGAP_CLOUD_CLI_BLOCKED,
  PRIVACY_PIXEL_REDACTED,
  isLoopbackUrl,
  maxStrictnessTier,
  redactFilePath,
  sanitizeErrorMessage,
  scrubJsonValue,
} from './privacy.js';

export const MAX_CLI_OUTPUT_BYTES = 4 * 1024 * 1024;
export const PRIVACY_CLOUD_CLI_TOOLS_BLOCKED = 'PRIVACY_CLOUD_CLI_TOOLS_BLOCKED' as const;
export const PRIVACY_AIRGAPPED_MODEL_NOT_LOCAL = 'PRIVACY_AIRGAPPED_MODEL_NOT_LOCAL' as const;
const SAFE_MODEL_RE = /^[A-Za-z0-9][A-Za-z0-9._:/@-]{0,127}$/;
const DEFAULT_OLLAMA_MODEL = 'qwen2.5vl:7b';

const EMBEDDED_IMAGE_B64_MAGICS = [
  'ivborw0kgg',
  '/9j/4',
  'sukqa',
  'tu0ak',
  'sukra',
  'tu0akw',
  'r0lgoddh',
  'r0lgodlh',
  'uklgr',
  'wkltukfxrklm',
] as const;

/**
 * Detects embedded `data:image/...` URIs or large base64 image payloads in prompt text
 * (parity with Rust `bridge.rs::prompt_contains_embedded_pixels`).
 */
export function promptContainsEmbeddedPixels(text: string): boolean {
  const lower = text.toLowerCase();
  if (lower.includes('data:image/') || lower.includes('data:application/octet-stream;base64,')) {
    return true;
  }
  for (const magic of EMBEDDED_IMAGE_B64_MAGICS) {
    const pos = lower.indexOf(magic);
    if (pos !== -1) {
      let run = 0;
      for (let i = pos; i < lower.length; i += 1) {
        const c = lower[i]!;
        if (
          (c >= 'a' && c <= 'z') ||
          (c >= '0' && c <= '9') ||
          c === '+' ||
          c === '/' ||
          c === '=' ||
          c === '\n' ||
          c === '\r'
        ) {
          run += 1;
          if (run >= 64) return true;
        } else {
          break;
        }
      }
    }
  }
  return false;
}

function isOllamaCloudTag(model: string): boolean {
  const lower = model.trim().toLowerCase();
  return lower.endsWith(':cloud') || lower.includes('-cloud');
}

export type OllamaLocalModelChecker = (params: {
  binary: string;
  model: string;
  ollamaHost: string;
}) => Promise<{ ok: boolean; reason?: string }>;

export async function defaultCheckOllamaModelInstalled(params: {
  binary: string;
  model: string;
  ollamaHost: string;
}): Promise<{ ok: boolean; reason?: string }> {
  try {
    const stdout = execFileSync(params.binary, ['list'], {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'pipe'],
      timeout: 5000,
      env: { ...process.env, OLLAMA_HOST: params.ollamaHost },
    });
    const wantExact = params.model.trim().toLowerCase();
    const wantLatest = wantExact.includes(':') ? wantExact : `${wantExact}:latest`;
    const lines = stdout.split(/\r?\n/).slice(1);
    const found = lines.some((line) => {
      const col0 = line.trim().split(/\s+/)[0]?.toLowerCase();
      return col0 === wantExact || col0 === wantLatest;
    });
    if (!found) {
      return {
        ok: false,
        reason: `Ollama model "${params.model}" is not installed locally; refusing to auto-pull over network in airgapped_local_only mode.`,
      };
    }
    return { ok: true };
  } catch (err) {
    return {
      ok: false,
      reason: `Cannot verify locally cached Ollama models via "ollama list" in airgapped_local_only mode: ${err instanceof Error ? err.message : String(err)}`,
    };
  }
}

export const SupportedAiCliSchema = z.enum(['claude', 'codex', 'gemini', 'ollama']);
export type SupportedAiCli = z.infer<typeof SupportedAiCliSchema>;

export type AuthenticatedHint = 'likely_signed_in' | 'needs_login' | 'unknown';

export const AiCliAttachmentSchema = z.object({
  type: z.enum(['image', 'metrics_json']),
  mimeType: z.string().optional(),
  data: z.string().optional(),
  filename: z.string().optional(),
});
export type AiCliAttachment = z.infer<typeof AiCliAttachmentSchema>;

export const SupportedAiCliEffortSchema = z.enum([
  'default',
  'minimal',
  'low',
  'medium',
  'high',
  'xhigh',
  'max',
]);
export type SupportedAiCliEffort = z.infer<typeof SupportedAiCliEffortSchema>;

const CLAUDE_ALLOWED_EFFORTS = new Set<string>(['low', 'medium', 'high', 'xhigh', 'max']);
const CODEX_ALLOWED_EFFORTS = new Set<string>(['minimal', 'low', 'medium', 'high', 'xhigh', 'max']);

export const AiCliPromptRequestSchema = z
  .object({
    cli: SupportedAiCliSchema.optional(),
    /** Wire alias matching Tauri desktop `PersonalAiCliRequest.tool` and `PixelogyAiClient`. */
    tool: SupportedAiCliSchema.optional(),
    prompt: z.string().min(1).max(64_000),
    systemPrompt: z.string().max(16_000).optional(),
    /** Snake-case alias matching Tauri desktop `PersonalAiCliRequest.system_prompt`. */
    system_prompt: z.string().max(16_000).optional(),
    model: z
      .string()
      .regex(
        SAFE_MODEL_RE,
        'Model identifier must start with alphanumeric and contain only [A-Za-z0-9._:/@-].',
      )
      .optional(),
    effort: SupportedAiCliEffortSchema.optional(),
    privacyTier: z
      .enum(['open_local_default', 'metrics_only_redaction', 'airgapped_local_only'])
      .optional(),
    /** Snake-case alias matching Tauri desktop `PersonalAiCliRequest.privacy_tier`. */
    privacy_tier: z
      .enum(['open_local_default', 'metrics_only_redaction', 'airgapped_local_only'])
      .optional(),
    imagePreviewBase64: z.string().optional(),
    imagePreviewMimeType: z.string().optional(),
    attachments: z.array(AiCliAttachmentSchema).default([]),
    timeoutMs: z.number().int().min(1000).max(120_000).default(30_000),
  })
  .superRefine((data, ctx) => {
    const resolvedCli = data.cli ?? data.tool;
    if (!resolvedCli) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['cli'],
        message: 'Either "cli" or "tool" must be provided (claude, codex, gemini, ollama).',
      });
      return;
    }
    if (data.effort && data.effort !== 'default') {
      if (resolvedCli === 'claude' && !CLAUDE_ALLOWED_EFFORTS.has(data.effort)) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['effort'],
          message: `Unsupported Claude CLI effort "${data.effort}". Allowed: low, medium, high, xhigh, max.`,
        });
      } else if (resolvedCli === 'codex' && !CODEX_ALLOWED_EFFORTS.has(data.effort)) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['effort'],
          message: `Unsupported Codex CLI effort "${data.effort}". Allowed: minimal, low, medium, high, xhigh, max.`,
        });
      } else if (resolvedCli === 'gemini' || resolvedCli === 'ollama') {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['effort'],
          message: `CLI "${resolvedCli}" does not support a reasoning effort flag.`,
        });
      }
    }
  })
  .transform((data) => {
    const resolvedCli = (data.cli ?? data.tool)!;
    const resolvedSystemPrompt = data.systemPrompt ?? data.system_prompt;
    const resolvedPrivacyTier = data.privacyTier ?? data.privacy_tier;
    const resolvedEffort = data.effort && data.effort !== 'default' ? data.effort : undefined;
    return {
      ...data,
      cli: resolvedCli,
      ...(resolvedSystemPrompt !== undefined ? { systemPrompt: resolvedSystemPrompt } : {}),
      ...(resolvedPrivacyTier !== undefined ? { privacyTier: resolvedPrivacyTier } : {}),
      ...(resolvedEffort !== undefined ? { effort: resolvedEffort } : { effort: undefined }),
    };
  });
export type AiCliPromptRequest = z.infer<typeof AiCliPromptRequestSchema>;

export interface DetectedAiCliInfo {
  cli: SupportedAiCli;
  installed: boolean;
  binaryPath: string | null;
  version: string | null;
  authenticatedHint: AuthenticatedHint;
  isLocalLoopback: boolean;
  allowedUnderCurrentPrivacy: boolean;
  blockedReason?: string;
}

export interface AiCliStatusReport {
  privacyTier: PrivacyPolicy['tier'];
  clis: DetectedAiCliInfo[];
  detectedClis: DetectedAiCliInfo[];
  installedCount: number;
  allowedCount: number;
}

export interface AiCliExecutionResult {
  ok: boolean;
  httpStatus: number;
  code?: string;
  cli: SupportedAiCli;
  model?: string;
  effectivePrivacyTier?: PrivacyTier;
  exitCode?: number;
  text?: string;
  output?: string;
  stdout?: string;
  stderr?: string;
  parsedJson?: unknown;
  message?: string;
}

export type CliBinaryProbe = (binaryName: SupportedAiCli) => {
  installed: boolean;
  binaryPath: string | null;
  version: string | null;
};

export type CliAuthProbe = (
  cli: SupportedAiCli,
  installed: boolean,
) => AuthenticatedHint;

export interface CliCommandRunParams {
  binary: string;
  args: string[];
  stdin: string;
  timeoutMs: number;
  cwd?: string;
  env?: Record<string, string | undefined>;
}

export type CliCommandRunner = (
  params: CliCommandRunParams,
) => Promise<{ exitCode: number; stdout: string; stderr: string }>;

const ALL_CLIS: SupportedAiCli[] = ['claude', 'codex', 'gemini', 'ollama'];

/**
 * Curated fallback search directories for macOS/Linux GUI-launched processes
 * that inherit a minimal PATH (`/usr/bin:/bin`). Never invokes a user shell.
 */
function curatedFallbackBinDirs(homeDir = os.homedir()): string[] {
  if (process.platform === 'win32') {
    return [];
  }
  const dirs = [
    '/opt/homebrew/bin',
    '/usr/local/bin',
    path.join(homeDir, '.local', 'bin'),
    path.join(homeDir, '.claude', 'local'),
    path.join(homeDir, '.npm-global', 'bin'),
    path.join(homeDir, '.volta', 'bin'),
    path.join(homeDir, '.bun', 'bin'),
    '/Applications/Ollama.app/Contents/Resources',
  ];
  const nvmVersionsDir = path.join(homeDir, '.nvm', 'versions', 'node');
  try {
    if (fs.existsSync(nvmVersionsDir)) {
      const entries = fs.readdirSync(nvmVersionsDir).sort().reverse();
      for (const ver of entries.slice(0, 3)) {
        dirs.push(path.join(nvmVersionsDir, ver, 'bin'));
      }
    }
  } catch {
    // Ignore unreadable nvm dir
  }
  return dirs;
}

function findBinaryWithFallbacks(binaryName: SupportedAiCli): string | null {
  const locator = process.platform === 'win32' ? 'where' : 'which';
  try {
    const out = execFileSync(locator, [binaryName], {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
      timeout: 2000,
    }).trim();
    const binPath = out.split(/\r?\n/)[0]?.trim();
    if (binPath) {
      return binPath;
    }
  } catch {
    // Fall through to deterministic GUI fallback directories
  }

  for (const dir of curatedFallbackBinDirs()) {
    const candidate = path.join(dir, binaryName);
    try {
      fs.accessSync(candidate, fs.constants.X_OK);
      if (fs.statSync(candidate).isFile()) {
        return candidate;
      }
    } catch {
      // Continue searching
    }
  }
  return null;
}

export function defaultProbeCliBinary(binaryName: SupportedAiCli): {
  installed: boolean;
  binaryPath: string | null;
  version: string | null;
} {
  const binaryPath = findBinaryWithFallbacks(binaryName);
  if (!binaryPath) {
    return { installed: false, binaryPath: null, version: null };
  }
  let version: string | null = null;
  try {
    const verOut = execFileSync(binaryPath, ['--version'], {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'pipe'],
      timeout: 2000,
    }).trim();
    version = verOut.split(/\r?\n/)[0]?.slice(0, 120) ?? null;
  } catch {
    version = null;
  }
  return { installed: true, binaryPath, version };
}

/**
 * Lightweight, metadata-only (`fs.existsSync`) authentication readiness probe.
 * NEVER reads credential files, cookies, or secret tokens.
 */
export function probeCliAuthenticatedHint(
  cli: SupportedAiCli,
  installed: boolean,
  options?: { homeDir?: string; env?: NodeJS.ProcessEnv },
): AuthenticatedHint {
  if (!installed) {
    return 'unknown';
  }
  const home = path.resolve(options?.homeDir ?? os.homedir());
  const env = options?.env ?? process.env;

  try {
    switch (cli) {
      case 'claude': {
        const hasConfig =
          fs.existsSync(path.join(home, '.claude.json')) ||
          fs.existsSync(path.join(home, '.claude', '.credentials.json')) ||
          fs.existsSync(path.join(home, '.claude', 'settings.json'));
        return hasConfig ? 'likely_signed_in' : 'needs_login';
      }
      case 'codex': {
        const codexHome =
          env.CODEX_HOME && env.CODEX_HOME.trim().length > 0
            ? path.resolve(env.CODEX_HOME)
            : path.join(home, '.codex');
        return fs.existsSync(path.join(codexHome, 'auth.json'))
          ? 'likely_signed_in'
          : 'needs_login';
      }
      case 'gemini': {
        const hasCreds =
          fs.existsSync(path.join(home, '.gemini', 'oauth_creds.json')) ||
          fs.existsSync(path.join(home, '.gemini', 'google_accounts.json'));
        return hasCreds ? 'likely_signed_in' : 'needs_login';
      }
      case 'ollama': {
        // Local Ollama requires no cloud sign-in; check for local models dir if present
        const hasModelsDir =
          fs.existsSync(path.join(home, '.ollama', 'models')) ||
          fs.existsSync(path.join(home, '.ollama'));
        return hasModelsDir ? 'likely_signed_in' : 'unknown';
      }
    }
  } catch {
    return 'unknown';
  }
}

export function defaultRunCliCommand(
  params: CliCommandRunParams,
): Promise<{ exitCode: number; stdout: string; stderr: string }> {
  return new Promise((resolve) => {
    const child = spawn(params.binary, params.args, {
      shell: false,
      stdio: ['pipe', 'pipe', 'pipe'],
      ...(params.cwd ? { cwd: params.cwd } : {}),
      env: { ...process.env, ...(params.env ?? {}) },
    });

    const stdoutChunks: Buffer[] = [];
    const stderrChunks: Buffer[] = [];
    let stdoutBytes = 0;
    let stderrBytes = 0;
    let outputExceeded = false;
    let settled = false;
    let killTimer: ReturnType<typeof setTimeout> | undefined;

    const scheduleSigkill = () => {
      if (killTimer) return;
      killTimer = setTimeout(() => {
        try {
          child.kill('SIGKILL');
        } catch {
          // Process already exited
        }
      }, 2000);
      killTimer.unref();
    };

    const finish = (exitCode: number, extraStderr?: string) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (killTimer) {
        clearTimeout(killTimer);
      }
      const stdout = Buffer.concat(stdoutChunks).toString('utf8');
      const baseStderr = Buffer.concat(stderrChunks).toString('utf8');
      const stderr = extraStderr ? `${baseStderr}\n${extraStderr}`.trim() : baseStderr;
      resolve({ exitCode, stdout, stderr });
    };

    const timer = setTimeout(() => {
      if (settled) return;
      try {
        child.kill('SIGTERM');
      } catch {
        // ignore
      }
      scheduleSigkill();
      finish(124, `Timed out after ${params.timeoutMs}ms`);
    }, params.timeoutMs);

    child.stdout.on('data', (chunk: Buffer) => {
      if (settled || outputExceeded) return;
      if (stdoutBytes + chunk.length > MAX_CLI_OUTPUT_BYTES) {
        const remaining = Math.max(0, MAX_CLI_OUTPUT_BYTES - stdoutBytes);
        if (remaining > 0) {
          stdoutChunks.push(chunk.subarray(0, remaining));
          stdoutBytes += remaining;
        }
        outputExceeded = true;
        try {
          child.kill('SIGTERM');
        } catch {
          // ignore
        }
        scheduleSigkill();
        finish(137, `CLI stdout exceeded ${MAX_CLI_OUTPUT_BYTES} byte cap.`);
        return;
      }
      stdoutChunks.push(chunk);
      stdoutBytes += chunk.length;
    });

    child.stderr.on('data', (chunk: Buffer) => {
      if (settled || outputExceeded) return;
      if (stderrBytes + chunk.length > MAX_CLI_OUTPUT_BYTES) {
        const remaining = Math.max(0, MAX_CLI_OUTPUT_BYTES - stderrBytes);
        if (remaining > 0) {
          stderrChunks.push(chunk.subarray(0, remaining));
          stderrBytes += remaining;
        }
        outputExceeded = true;
        try {
          child.kill('SIGTERM');
        } catch {
          // ignore
        }
        scheduleSigkill();
        finish(137, `CLI stderr exceeded ${MAX_CLI_OUTPUT_BYTES} byte cap.`);
        return;
      }
      stderrChunks.push(chunk);
      stderrBytes += chunk.length;
    });

    child.stdin.on('error', () => {
      // Ignore EPIPE if child closes stdin early
    });
    child.stdin.end(params.stdin, 'utf8');

    child.on('error', (err) => {
      finish(127, err.message);
    });

    child.on('close', (code) => {
      finish(code ?? 1);
    });
  });
}

export function getAiCliBridgeStatus(
  policy: PrivacyPolicy,
  probe: CliBinaryProbe = defaultProbeCliBinary,
  authProbe: CliAuthProbe = (cli, installed) => probeCliAuthenticatedHint(cli, installed),
): AiCliStatusReport {
  const clis: DetectedAiCliInfo[] = ALL_CLIS.map((cli) => {
    const found = probe(cli);
    const isLocalLoopback = cli === 'ollama';
    const blockedByAirgap = policy.tier === 'airgapped_local_only' && !isLocalLoopback;
    const blockedByMetricsTools =
      policy.tier === 'metrics_only_redaction' && !isLocalLoopback && cli !== 'claude';
    const blocked = blockedByAirgap || blockedByMetricsTools;
    const authenticatedHint = authProbe(cli, found.installed);
    return {
      cli,
      installed: found.installed,
      binaryPath: found.binaryPath
        ? redactFilePath(found.binaryPath, policy.scrubPhiMetadata)
        : null,
      version: found.version,
      authenticatedHint,
      isLocalLoopback,
      allowedUnderCurrentPrivacy: !blocked,
      ...(blockedByAirgap
        ? {
            blockedReason: `${PRIVACY_AIRGAP_CLOUD_CLI_BLOCKED}: cloud subscription CLI "${cli}" is blocked under airgapped_local_only.`,
          }
        : blockedByMetricsTools
          ? {
              blockedReason: `${PRIVACY_CLOUD_CLI_TOOLS_BLOCKED}: cloud CLI "${cli}" retains file-reading tools; only tool-free "claude" or local "ollama" is permitted under metrics_only_redaction.`,
            }
          : {}),
    };
  });

  return {
    privacyTier: policy.tier,
    clis,
    detectedClis: clis,
    installedCount: clis.filter((c) => c.installed).length,
    allowedCount: clis.filter((c) => c.installed && c.allowedUnderCurrentPrivacy).length,
  };
}

/**
 * Formats the prompt delivered via `stdin` (including `systemPrompt` and any `metrics_json`
 * attachments) so untrusted user prompts never appear in CLI `argv` and cannot trigger flag injection.
 * When `scrub` is true (e.g. Tier 1 `metrics_only_redaction` to cloud CLIs), embedded local paths
 * and PHI metadata fields inside `prompt`, `systemPrompt`, and `metrics_json` are scrubbed.
 */
export function buildSafeCliPromptInput(req: AiCliPromptRequest, scrub = false): string {
  const parts: string[] = [];
  if (req.systemPrompt) {
    const sys = scrub ? sanitizeErrorMessage(req.systemPrompt, true) : req.systemPrompt;
    parts.push(`[System Instructions]\n${sys}`);
  }
  const promptText = scrub ? sanitizeErrorMessage(req.prompt, true) : req.prompt;
  parts.push(promptText);

  const metricsAttachments = req.attachments.filter((att) => att.type === 'metrics_json');
  for (let i = 0; i < metricsAttachments.length; i += 1) {
    const att = metricsAttachments[i]!;
    const rawLabel = att.filename ? att.filename.replace(/[\r\n]/g, ' ') : `metrics_${i + 1}.json`;
    const label = scrub ? redactFilePath(rawLabel, true) : rawLabel;
    if (att.data && att.data.length > 0) {
      let body = att.data;
      if (scrub) {
        try {
          const parsed = JSON.parse(att.data) as unknown;
          body = JSON.stringify(scrubJsonValue(parsed, true));
        } catch {
          body = sanitizeErrorMessage(att.data, true);
        }
      }
      parts.push(`[Attached metrics_json: ${label}]\n${body}`);
    }
  }
  return parts.join('\n\n');
}

/**
 * Builds option-injection-safe, read-only/plan-locked CLI arguments matching `apps/desktop/src-tauri/src/bridge.rs`.
 * Prompts are ALWAYS delivered via `stdin`, never as positional CLI arguments.
 */
export function buildSafeCliArgv(
  req: Pick<AiCliPromptRequest, 'cli' | 'model'> & Partial<AiCliPromptRequest>,
): string[] {
  const effort = req.effort;
  switch (req.cli) {
    case 'claude': {
      const args = [
        '-p',
        '--output-format',
        'json',
        '--tools',
        '',
        '--permission-mode',
        'plan',
      ];
      if (req.model) args.push('--model', req.model);
      if (effort && CLAUDE_ALLOWED_EFFORTS.has(effort)) {
        args.push('--effort', effort);
      }
      return args;
    }
    case 'codex': {
      const args = [
        'exec',
        '--sandbox',
        'read-only',
        '--skip-git-repo-check',
      ];
      if (req.model) args.push('--model', req.model);
      if (effort && CODEX_ALLOWED_EFFORTS.has(effort)) {
        args.push('-c', `model_reasoning_effort="${effort}"`);
      }
      args.push('-'); // Explicitly read prompt from stdin
      return args;
    }
    case 'gemini': {
      const args = ['-p', '', '--approval-mode', 'plan'];
      if (req.model) args.push('-m', req.model);
      return args;
    }
    case 'ollama': {
      const model = req.model ?? DEFAULT_OLLAMA_MODEL;
      return ['run', model];
    }
  }
}

/**
 * Parses CLI stdout JSON (including NDJSON event streams where the final line is the result envelope)
 * and unwraps Claude CLI's `--output-format json` `result` field so callers receive clean assistant
 * text rather than the raw JSON envelope string.
 */
export function unwrapCliResponseText(
  cli: SupportedAiCli,
  stdout: string,
): { text: string; parsedJson?: unknown; envelopeIsError?: boolean } {
  const trimmed = stdout.trim();
  let parsedJson: unknown = undefined;

  if (trimmed.startsWith('{') || trimmed.startsWith('[')) {
    try {
      parsedJson = JSON.parse(trimmed);
    } catch {
      // Try last valid JSON object line (NDJSON / stream-json output)
      const lines = trimmed
        .split(/\r?\n/)
        .map((l) => l.trim())
        .filter((l) => l.startsWith('{') && l.endsWith('}'));
      for (let i = lines.length - 1; i >= 0; i -= 1) {
        try {
          parsedJson = JSON.parse(lines[i]!);
          break;
        } catch {
          // keep scanning backwards
        }
      }
    }
  }

  if (cli === 'claude' && parsedJson && typeof parsedJson === 'object' && !Array.isArray(parsedJson)) {
    const env = parsedJson as Record<string, unknown>;
    const envelopeIsError = env['is_error'] === true;
    if (typeof env['result'] === 'string') {
      return { text: env['result'], parsedJson, envelopeIsError };
    }
    if (typeof env['text'] === 'string') {
      return { text: env['text'], parsedJson, envelopeIsError };
    }
    if (typeof env['content'] === 'string') {
      return { text: env['content'], parsedJson, envelopeIsError };
    }
    if (Array.isArray(env['content'])) {
      const joined = (env['content'] as Array<{ type?: string; text?: string }>)
        .filter((block) => block && typeof block.text === 'string')
        .map((block) => block.text!)
        .join('\n')
        .trim();
      if (joined.length > 0) {
        return { text: joined, parsedJson, envelopeIsError };
      }
    }
  }

  return { text: stdout, parsedJson };
}

export async function executeAiCliBridgeRequest(
  rawBody: unknown,
  deps: {
    policy: PrivacyPolicy;
    audit: McpAuditLogger;
    probe?: CliBinaryProbe;
    runner?: CliCommandRunner;
    ollamaModelChecker?: OllamaLocalModelChecker;
  },
): Promise<AiCliExecutionResult> {
  const parsed = AiCliPromptRequestSchema.safeParse(rawBody);
  if (!parsed.success) {
    return {
      ok: false,
      httpStatus: 400,
      code: 'INVALID_REQUEST',
      cli: 'claude',
      message: sanitizeErrorMessage(
        parsed.error.issues.map((i) => `${i.path.join('.')}: ${i.message}`).join('; '),
        deps.policy.scrubPhiMetadata,
      ),
    };
  }

  const req = parsed.data;
  // Monotonically enforce the STRICTER of server policy and request-declared privacyTier
  const effectiveTier = maxStrictnessTier(deps.policy.tier, req.privacyTier);
  const hasPixelAttachment =
    req.attachments.some((att) => att.type === 'image') ||
    Boolean(req.imagePreviewBase64 && req.imagePreviewBase64.trim().length > 0);
  const hasEmbeddedPixels =
    promptContainsEmbeddedPixels(req.prompt) ||
    Boolean(req.systemPrompt && promptContainsEmbeddedPixels(req.systemPrompt)) ||
    req.attachments.some(
      (att) =>
        att.type === 'metrics_json' &&
        typeof att.data === 'string' &&
        promptContainsEmbeddedPixels(att.data),
    );

  // 1. Hard air-gap check: block cloud personal subscription CLIs under airgapped_local_only
  if (effectiveTier === 'airgapped_local_only' && req.cli !== 'ollama') {
    deps.audit.record({
      tool: `api/ai-cli:${req.cli}`,
      args: { cli: req.cli, model: req.model, attachmentCount: req.attachments.length },
      privacyTier: effectiveTier,
      pixelBlockEmitted: false,
      outcome: 'error',
    });
    return {
      ok: false,
      httpStatus: 403,
      code: PRIVACY_AIRGAP_CLOUD_CLI_BLOCKED,
      cli: req.cli,
      effectivePrivacyTier: effectiveTier,
      message: `Cloud CLI "${req.cli}" is blocked under airgapped_local_only privacy tier. Only loopback local Ollama is permitted.`,
    };
  }

  // 2. Under metrics_only_redaction, allow ONLY tool-free `claude` (--tools "") for cloud CLIs;
  //    block `codex` and `gemini` because they retain file-reading tools.
  if (effectiveTier === 'metrics_only_redaction' && req.cli !== 'ollama' && req.cli !== 'claude') {
    deps.audit.record({
      tool: `api/ai-cli:${req.cli}`,
      args: { cli: req.cli, model: req.model, blockedReason: PRIVACY_CLOUD_CLI_TOOLS_BLOCKED },
      privacyTier: effectiveTier,
      pixelBlockEmitted: false,
      outcome: 'error',
    });
    return {
      ok: false,
      httpStatus: 403,
      code: PRIVACY_CLOUD_CLI_TOOLS_BLOCKED,
      cli: req.cli,
      effectivePrivacyTier: effectiveTier,
      message: `Metrics-only redaction blocks cloud CLI "${req.cli}" because it retains file-reading tools; only tool-free "claude" (--tools "") or local "ollama" is permitted under metrics_only.`,
    };
  }

  // 3. Reject remote `:cloud` / `-cloud` Ollama tags under Tier 1 & Tier 2
  const effectiveOllamaModel =
    req.cli === 'ollama' ? (req.model ?? DEFAULT_OLLAMA_MODEL) : undefined;
  if (
    effectiveOllamaModel &&
    isOllamaCloudTag(effectiveOllamaModel) &&
    (effectiveTier === 'airgapped_local_only' || effectiveTier === 'metrics_only_redaction')
  ) {
    const code =
      effectiveTier === 'airgapped_local_only'
        ? PRIVACY_AIRGAP_CLOUD_CLI_BLOCKED
        : PRIVACY_PIXEL_REDACTED;
    deps.audit.record({
      tool: `api/ai-cli:${req.cli}`,
      args: { cli: req.cli, model: effectiveOllamaModel, blockedCloudTag: true },
      privacyTier: effectiveTier,
      pixelBlockEmitted: false,
      outcome: 'error',
    });
    return {
      ok: false,
      httpStatus: 403,
      code,
      cli: req.cli,
      effectivePrivacyTier: effectiveTier,
      message: `Ollama remote cloud model tag "${effectiveOllamaModel}" is blocked under ${effectiveTier}.`,
    };
  }

  // 4. Hard pixel attachment & embedded base64/data:image privacy gate
  if (hasPixelAttachment || hasEmbeddedPixels) {
    const allowedInAirgap =
      effectiveTier === 'airgapped_local_only' &&
      req.cli === 'ollama' &&
      isLoopbackUrl(deps.policy.localVisionEndpoint);
    if (
      effectiveTier === 'metrics_only_redaction' ||
      (effectiveTier === 'airgapped_local_only' && !allowedInAirgap)
    ) {
      deps.audit.record({
        tool: `api/ai-cli:${req.cli}`,
        args: { cli: req.cli, model: req.model, hasPixelAttachment: true },
        privacyTier: effectiveTier,
        pixelBlockEmitted: false,
        outcome: 'privacy_pixel_redacted',
      });
      return {
        ok: false,
        httpStatus: 403,
        code: PRIVACY_PIXEL_REDACTED,
        cli: req.cli,
        effectivePrivacyTier: effectiveTier,
        message: `Pixel image attachments and embedded base64 image payloads are hard-blocked under ${effectiveTier}. Submit structured numeric metrics_json instead.`,
      };
    }

    if (hasPixelAttachment) {
      // Even when privacy tier permits pixels, stdin-only CLI invocation does not reliably
      // transport raw image binaries; fail explicitly instead of silently dropping pixels or
      // logging an inaccurate pixelBlockEmitted=true audit record.
      deps.audit.record({
        tool: `api/ai-cli:${req.cli}`,
        args: { cli: req.cli, model: req.model, hasPixelAttachment: true },
        privacyTier: effectiveTier,
        pixelBlockEmitted: false,
        outcome: 'error',
      });
      return {
        ok: false,
        httpStatus: 422,
        code: 'UNSUPPORTED_IMAGE_ATTACHMENT',
        cli: req.cli,
        effectivePrivacyTier: effectiveTier,
        message:
          'Non-interactive CLI bridges accept structured prompts and metrics_json attachments only. Use MCP render_preview_png or a loopback Ollama /api/chat vision endpoint for pixel previews.',
      };
    }
  }

  const probe = deps.probe ?? defaultProbeCliBinary;
  const found = probe(req.cli);
  if (!found.installed || !found.binaryPath) {
    deps.audit.record({
      tool: `api/ai-cli:${req.cli}`,
      args: { cli: req.cli, installed: false },
      privacyTier: effectiveTier,
      pixelBlockEmitted: false,
      outcome: 'error',
    });
    return {
      ok: false,
      httpStatus: 404,
      code: 'CLI_NOT_INSTALLED',
      cli: req.cli,
      effectivePrivacyTier: effectiveTier,
      message: `Personal subscription CLI "${req.cli}" was not found on PATH.`,
    };
  }

  // Pin OLLAMA_HOST strictly to a verified loopback URL under both Tier 1
  // (metrics_only_redaction) and Tier 2 (airgapped_local_only) so inherited remote
  // process.env.OLLAMA_HOST cannot silently exfiltrate prompts/metrics to a remote server.
  let spawnEnv: Record<string, string | undefined> | undefined;
  if (
    req.cli === 'ollama' &&
    (effectiveTier === 'airgapped_local_only' || effectiveTier === 'metrics_only_redaction')
  ) {
    const pinnedLoopback = isLoopbackUrl(deps.policy.localVisionEndpoint)
      ? deps.policy.localVisionEndpoint!
      : 'http://127.0.0.1:11434';
    spawnEnv = { OLLAMA_HOST: pinnedLoopback };

    // Under airgapped_local_only, verify the requested model is already cached locally via `ollama list`
    // so `ollama run` never triggers an outbound pull.
    if (effectiveTier === 'airgapped_local_only') {
      const checker = deps.ollamaModelChecker ?? defaultCheckOllamaModelInstalled;
      const localCheck = await checker({
        binary: found.binaryPath,
        model: effectiveOllamaModel ?? DEFAULT_OLLAMA_MODEL,
        ollamaHost: pinnedLoopback,
      });
      if (!localCheck.ok) {
        deps.audit.record({
          tool: `api/ai-cli:${req.cli}`,
          args: { cli: req.cli, model: effectiveOllamaModel, localCheckFailed: true },
          privacyTier: effectiveTier,
          pixelBlockEmitted: false,
          outcome: 'error',
        });
        return {
          ok: false,
          httpStatus: 403,
          code: PRIVACY_AIRGAPPED_MODEL_NOT_LOCAL,
          cli: req.cli,
          effectivePrivacyTier: effectiveTier,
          message:
            localCheck.reason ??
            `Ollama model "${effectiveOllamaModel ?? DEFAULT_OLLAMA_MODEL}" is not installed locally in airgapped_local_only mode.`,
        };
      }
    }
  }

  // Under Tier 1 (metrics_only_redaction) or when policy.scrubPhiMetadata is enabled for
  // cloud CLIs, scrub local paths & PHI keys from prompt, systemPrompt, and metrics_json.
  const shouldScrubPrompt =
    (effectiveTier === 'metrics_only_redaction' || deps.policy.scrubPhiMetadata) &&
    req.cli !== 'ollama';

  // Spawn ALL cloud CLI subprocesses inside a fresh empty 0700 temp directory cleaned up on exit
  // so they never inherit `/` or a user project directory.
  let tempCwd: string | undefined;
  if (req.cli !== 'ollama') {
    tempCwd = fs.mkdtempSync(path.join(os.tmpdir(), 'pixelogy-cli-cwd-'));
    if (process.platform !== 'win32') {
      try {
        fs.chmodSync(tempCwd, 0o700);
      } catch {
        // Ignore chmod errors on non-POSIX filesystems
      }
    }
  }

  const runner = deps.runner ?? defaultRunCliCommand;
  const argv = buildSafeCliArgv(req);
  const stdin = buildSafeCliPromptInput(req, shouldScrubPrompt);
  let runResult: { exitCode: number; stdout: string; stderr: string };
  try {
    runResult = await runner({
      binary: found.binaryPath,
      args: argv,
      stdin,
      timeoutMs: req.timeoutMs,
      ...(tempCwd ? { cwd: tempCwd } : {}),
      env: spawnEnv,
    });
  } finally {
    if (tempCwd) {
      try {
        fs.rmSync(tempCwd, { recursive: true, force: true });
      } catch {
        // Best-effort cleanup
      }
    }
  }

  const unwrapped = unwrapCliResponseText(req.cli, runResult.stdout);
  const ok = runResult.exitCode === 0 && !unwrapped.envelopeIsError;

  deps.audit.record({
    tool: `api/ai-cli:${req.cli}`,
    args: {
      cli: req.cli,
      model: req.model,
      attachmentTypes: req.attachments.map((a) => a.type),
    },
    privacyTier: effectiveTier,
    pixelBlockEmitted: false,
    outcome: ok ? 'ok' : 'error',
  });

  const shouldScrubOutputPaths =
    effectiveTier !== 'open_local_default' || deps.policy.scrubPhiMetadata;
  const sanitizeOutText = (val: string): string => {
    const redacted = redactCliOutputSecrets(val);
    return shouldScrubOutputPaths ? sanitizeErrorMessage(redacted, true) : redacted;
  };

  const safeText = sanitizeOutText(unwrapped.text);
  const safeStdout = sanitizeOutText(runResult.stdout);
  const safeStderr = sanitizeOutText(runResult.stderr);
  const safeParsedJson =
    unwrapped.parsedJson !== undefined
      ? sanitizeCliOutputValue(unwrapped.parsedJson, shouldScrubOutputPaths)
      : undefined;

  return {
    ok,
    httpStatus: ok ? 200 : 502,
    cli: req.cli,
    model: req.model ?? req.cli,
    effectivePrivacyTier: effectiveTier,
    exitCode: runResult.exitCode,
    text: safeText,
    output: safeText,
    stdout: safeStdout,
    stderr: safeStderr,
    parsedJson: safeParsedJson,
  };
}

/**
 * Recursively redacts secrets (and, when `scrubPaths` is true, scrubs PHI metadata keys
 * and embedded local filesystem paths) across structured JSON payloads returned by local AI CLIs.
 */
export function sanitizeCliOutputValue(value: unknown, scrubPaths: boolean): unknown {
  const redactDeep = (node: unknown, depth = 0): unknown => {
    if (depth > 32 || node === null || node === undefined) {
      return node;
    }
    if (typeof node === 'string') {
      return redactCliOutputSecrets(node);
    }
    if (Array.isArray(node)) {
      return node.map((item) => redactDeep(item, depth + 1));
    }
    if (typeof node === 'object') {
      const out: Record<string, unknown> = {};
      for (const [k, v] of Object.entries(node as Record<string, unknown>)) {
        out[k] = redactDeep(v, depth + 1);
      }
      return out;
    }
    return node;
  };

  const secretRedacted = redactDeep(value);
  return scrubPaths ? scrubJsonValue(secretRedacted, true) : secretRedacted;
}

/**
 * Redacts echoed API keys, Bearer tokens, and secret assignments from captured local AI CLI
 * subprocess stdout/stderr (P0-PX-3).
 */
export function redactCliOutputSecrets(text: string): string {
  if (!text) return text;
  let out = text;
  out = out.replace(/\b(Bearer)\s+[A-Za-z0-9._~+/=-]{6,}/gi, '$1 [REDACTED]');
  out = out.replace(/\b(x-api-key|x-goog-api-key)\s*[:=]\s*[^\s"',;]+/gi, '$1: [REDACTED]');
  out = out.replace(
    /\b(openai_api_key|anthropic_api_key|gemini_api_key|google_api_key|openrouter_api_key|api_key|apikey|access_token)\s*([:=])\s*("[^"]*"|'[^']*'|[^\s"',;]+)/gi,
    '$1$2[REDACTED]',
  );
  out = out.replace(/\bsk-ant-[A-Za-z0-9_-]{8,}/g, '[REDACTED]');
  out = out.replace(/\bsk-proj-[A-Za-z0-9_-]{8,}/g, '[REDACTED]');
  out = out.replace(/\bsk-[A-Za-z0-9_-]{16,}/g, '[REDACTED]');
  out = out.replace(/\bAIza[0-9A-Za-z_-]{20,}/g, '[REDACTED]');
  out = out.replace(/\b(?:ghp_|github_pat_|ntn_|secret_|xox[baprs]-)[A-Za-z0-9_-]{10,}/g, '[REDACTED]');
  return out;
}
