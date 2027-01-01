import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  buildSafeCliArgv,
  probeCliAuthenticatedHint,
  startMcpHttpServer,
  unwrapCliResponseText,
  type CliCommandRunParams,
  type HttpMcpServerHandle,
} from '../src/index.js';

const handles: HttpMcpServerHandle[] = [];
const tempDirs: string[] = [];

function makeTempDir(prefix = 'pixelogy-ai-bridge-'): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

afterEach(async () => {
  while (handles.length > 0) {
    await handles.pop()!.close();
  }
  while (tempDirs.length > 0) {
    fs.rmSync(tempDirs.pop()!, { recursive: true, force: true });
  }
});

function rawHttpRequest(params: {
  port: number;
  method: 'GET' | 'POST';
  path: string;
  headers?: Record<string, string>;
  body?: string;
}): Promise<{ statusCode: number; body: string }> {
  return new Promise((resolve, reject) => {
    const req = http.request(
      {
        host: '127.0.0.1',
        port: params.port,
        method: params.method,
        path: params.path,
        headers: {
          Host: `127.0.0.1:${params.port}`,
          ...(params.body ? { 'Content-Type': 'application/json' } : {}),
          ...(params.headers ?? {}),
        },
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on('data', (c: Buffer) => chunks.push(c));
        res.on('end', () =>
          resolve({
            statusCode: res.statusCode ?? 0,
            body: Buffer.concat(chunks).toString('utf8'),
          }),
        );
      },
    );
    req.on('error', reject);
    if (params.body) req.write(params.body);
    req.end();
  });
}

describe('@pixelogy/mcp-server Phase-B Personal AI CLI bridge upgrades', () => {
  it('enforces exact read-only / plan lockdown flags across claude, codex, gemini & ollama', () => {
    const claudeArgs = buildSafeCliArgv({
      cli: 'claude',
      prompt: 'Diagnose blot',
      model: 'claude-sonnet-4-5',
      attachments: [],
      timeoutMs: 30_000,
    });
    expect(claudeArgs).toEqual([
      '-p',
      '--output-format',
      'json',
      '--tools',
      '',
      '--permission-mode',
      'plan',
      '--model',
      'claude-sonnet-4-5',
    ]);

    const codexArgs = buildSafeCliArgv({
      cli: 'codex',
      prompt: 'Diagnose blot',
      model: 'o4-mini',
      attachments: [],
      timeoutMs: 30_000,
    });
    expect(codexArgs).toEqual([
      'exec',
      '--sandbox',
      'read-only',
      '--skip-git-repo-check',
      '--model',
      'o4-mini',
      '-',
    ]);

    const geminiArgs = buildSafeCliArgv({
      cli: 'gemini',
      prompt: 'Diagnose blot',
      model: 'gemini-2.5-pro',
      attachments: [],
      timeoutMs: 30_000,
    });
    expect(geminiArgs).toEqual([
      '-p',
      '',
      '--approval-mode',
      'plan',
      '-m',
      'gemini-2.5-pro',
    ]);

    const ollamaArgs = buildSafeCliArgv({
      cli: 'ollama',
      prompt: 'Diagnose blot',
      model: 'qwen2.5vl:7b',
      attachments: [],
      timeoutMs: 30_000,
    });
    expect(ollamaArgs).toEqual(['run', 'qwen2.5vl:7b']);
  });

  it('unwraps Claude CLI --output-format json result cleanly (including NDJSON & error envelopes)', () => {
    const claudeEnvelope = JSON.stringify({
      type: 'result',
      subtype: 'success',
      is_error: false,
      result: 'Lane 8 peaks at 65535 ADU (INT-001 saturation detected).',
      session_id: 'sess_123',
    });
    const unwrapped = unwrapCliResponseText('claude', claudeEnvelope);
    expect(unwrapped.text).toBe('Lane 8 peaks at 65535 ADU (INT-001 saturation detected).');
    expect(unwrapped.envelopeIsError).toBe(false);
    expect((unwrapped.parsedJson as { session_id: string }).session_id).toBe('sess_123');

    // NDJSON stream ending with result object
    const ndjson = [
      '{"type":"system","subtype":"init"}',
      '{"type":"result","subtype":"success","is_error":false,"result":"TPN recommended for JBC."}',
    ].join('\n');
    const unwrappedNdjson = unwrapCliResponseText('claude', ndjson);
    expect(unwrappedNdjson.text).toBe('TPN recommended for JBC.');

    // is_error: true envelope flagged
    const errEnv = JSON.stringify({
      type: 'result',
      is_error: true,
      result: 'Not authenticated. Please run claude login.',
    });
    const unwrappedErr = unwrapCliResponseText('claude', errEnv);
    expect(unwrappedErr.envelopeIsError).toBe(true);
    expect(unwrappedErr.text).toContain('claude login');
  });

  it('probes authenticatedHint metadata-only without reading secrets and serves it on GET /api/ai-cli/status', async () => {
    const fakeHome = makeTempDir('pixelogy-auth-hint-');
    // Before auth files exist -> installed CLIs report needs_login, uninstalled -> unknown
    expect(probeCliAuthenticatedHint('claude', false, { homeDir: fakeHome, env: {} })).toBe('unknown');
    expect(probeCliAuthenticatedHint('claude', true, { homeDir: fakeHome, env: {} })).toBe('needs_login');
    expect(probeCliAuthenticatedHint('codex', true, { homeDir: fakeHome, env: {} })).toBe('needs_login');
    expect(probeCliAuthenticatedHint('gemini', true, { homeDir: fakeHome, env: {} })).toBe('needs_login');

    // Create marker files (empty files — proves prober never depends on reading credentials)
    fs.writeFileSync(path.join(fakeHome, '.claude.json'), '{}');
    fs.mkdirSync(path.join(fakeHome, '.codex'), { recursive: true });
    fs.writeFileSync(path.join(fakeHome, '.codex', 'auth.json'), '');
    fs.mkdirSync(path.join(fakeHome, '.gemini'), { recursive: true });
    fs.writeFileSync(path.join(fakeHome, '.gemini', 'oauth_creds.json'), '');

    expect(probeCliAuthenticatedHint('claude', true, { homeDir: fakeHome, env: {} })).toBe('likely_signed_in');
    expect(probeCliAuthenticatedHint('codex', true, { homeDir: fakeHome, env: {} })).toBe('likely_signed_in');
    expect(probeCliAuthenticatedHint('gemini', true, { homeDir: fakeHome, env: {} })).toBe('likely_signed_in');

    // End-to-end HTTP test for GET /api/ai-cli/status + POST /api/ai-cli with Claude JSON unwrapping & systemPrompt
    const runtimeHome = makeTempDir('pixelogy-http-bridge-');
    const captured: CliCommandRunParams[] = [];

    const handle = await startMcpHttpServer({
      pixelogyHomeDir: runtimeHome,
      port: 0,
      cliProbe: (cli) => ({
        installed: cli === 'claude' || cli === 'codex',
        binaryPath: cli === 'claude' || cli === 'codex' ? `/opt/homebrew/bin/${cli}` : null,
        version: '2.0.0',
      }),
      cliAuthProbe: (cli, installed) =>
        !installed ? 'unknown' : cli === 'claude' ? 'likely_signed_in' : 'needs_login',
      cliRunner: async (params) => {
        captured.push(params);
        return {
          exitCode: 0,
          stdout: JSON.stringify({
            type: 'result',
            subtype: 'success',
            is_error: false,
            result: '{"schemaVersion":"copilot-turn-v1","summary":"Use TPN normalization.","severity":"info","proposedActions":[]}',
          }),
          stderr: '',
        };
      },
    });
    handles.push(handle);

    const statusRes = await rawHttpRequest({
      port: handle.port,
      method: 'GET',
      path: '/api/ai-cli/status',
      headers: { Authorization: `Bearer ${handle.token}` },
    });
    expect(statusRes.statusCode).toBe(200);
    const statusJson = JSON.parse(statusRes.body) as {
      clis: Array<{ cli: string; authenticatedHint: string }>;
    };
    expect(statusJson.clis.find((c) => c.cli === 'claude')?.authenticatedHint).toBe('likely_signed_in');
    expect(statusJson.clis.find((c) => c.cli === 'codex')?.authenticatedHint).toBe('needs_login');
    expect(statusJson.clis.find((c) => c.cli === 'gemini')?.authenticatedHint).toBe('unknown');

    const execRes = await rawHttpRequest({
      port: handle.port,
      method: 'POST',
      path: '/api/ai-cli',
      headers: { Authorization: `Bearer ${handle.token}` },
      body: JSON.stringify({
        cli: 'claude',
        systemPrompt: 'You are Pixelogy Copilot. Never hallucinate N.',
        prompt: 'What normalization should I use for JBC?',
      }),
    });
    expect(execRes.statusCode).toBe(200);
    const execJson = JSON.parse(execRes.body) as { ok: boolean; text: string; output: string };
    expect(execJson.ok).toBe(true);
    // Unwrapped inner result string — NOT the outer {"type":"result","subtype":"success",...} envelope!
    expect(execJson.text).not.toContain('"subtype":"success"');
    expect(JSON.parse(execJson.text).summary).toBe('Use TPN normalization.');
    expect(execJson.output).toBe(execJson.text);

    // Verified lockdown args, isolated empty temp cwd & systemPrompt prepended in stdin
    expect(captured[0]!.args).toContain('--tools');
    expect(captured[0]!.args).toContain('--permission-mode');
    expect(captured[0]!.args).toContain('plan');
    expect(captured[0]!.cwd).toBeTruthy();
    expect(fs.existsSync(captured[0]!.cwd!)).toBe(false); // cleaned up after exit!
    expect(captured[0]!.stdin).toContain('You are Pixelogy Copilot. Never hallucinate N.');
    expect(captured[0]!.stdin).toContain('What normalization should I use for JBC?');

    // Under metrics_only_redaction, codex & gemini are blocked with PRIVACY_CLOUD_CLI_TOOLS_BLOCKED
    const metricsHome = makeTempDir('pixelogy-metrics-tools-');
    const hMetrics = await startMcpHttpServer({
      pixelogyHomeDir: metricsHome,
      port: 0,
      privacyTier: 'metrics_only_redaction',
      cliProbe: (cli) => ({ installed: true, binaryPath: `/opt/homebrew/bin/${cli}`, version: '2.0.0' }),
      cliRunner: async () => ({ exitCode: 0, stdout: 'ok', stderr: '' }),
    });
    handles.push(hMetrics);
    for (const blockedCli of ['codex', 'gemini']) {
      const resp = await rawHttpRequest({
        port: hMetrics.port,
        method: 'POST',
        path: '/api/ai-cli',
        headers: { Authorization: `Bearer ${hMetrics.token}` },
        body: JSON.stringify({ cli: blockedCli, prompt: 'Summarize metrics' }),
      });
      expect(resp.statusCode).toBe(403);
      expect(JSON.parse(resp.body).code).toBe('PRIVACY_CLOUD_CLI_TOOLS_BLOCKED');
    }
  });

  it('forwards Claude 5.5 / 5 models, effort flags, and tool/privacy_tier aliases while rejecting invalid effort or injected models', async () => {
    expect(
      buildSafeCliArgv({
        cli: 'claude',
        model: 'claude-sonnet-5-5',
        effort: 'high',
      }),
    ).toEqual([
      '-p',
      '--output-format',
      'json',
      '--tools',
      '',
      '--permission-mode',
      'plan',
      '--model',
      'claude-sonnet-5-5',
      '--effort',
      'high',
    ]);

    expect(
      buildSafeCliArgv({
        cli: 'codex',
        model: 'gpt-5.4',
        effort: 'minimal',
      }),
    ).toEqual([
      'exec',
      '--sandbox',
      'read-only',
      '--skip-git-repo-check',
      '--model',
      'gpt-5.4',
      '-c',
      'model_reasoning_effort="minimal"',
      '-',
    ]);

    const runtimeHome = makeTempDir('pixelogy-model-effort-bridge-');
    const captured: CliCommandRunParams[] = [];
    const handle = await startMcpHttpServer({
      pixelogyHomeDir: runtimeHome,
      port: 0,
      cliProbe: (cli) => ({
        installed: true,
        binaryPath: `/opt/homebrew/bin/${cli}`,
        version: '2.1.0',
      }),
      cliRunner: async (params) => {
        captured.push(params);
        return {
          exitCode: 0,
          stdout: JSON.stringify({ type: 'result', is_error: false, result: 'Claude 5.5 response' }),
          stderr: '',
        };
      },
    });
    handles.push(handle);

    // Wire-compatible payload using `tool` + `privacy_tier` + `model: "claude-opus-5-5"` + `effort: "xhigh"`
    const okRes = await rawHttpRequest({
      port: handle.port,
      method: 'POST',
      path: '/api/ai-cli',
      headers: { Authorization: `Bearer ${handle.token}` },
      body: JSON.stringify({
        tool: 'claude',
        model: 'claude-opus-5-5',
        effort: 'xhigh',
        privacy_tier: 'open_local_default',
        prompt: 'Analyze IHC H-score threshold calibration',
      }),
    });
    expect(okRes.statusCode).toBe(200);
    expect(JSON.parse(okRes.body).text).toBe('Claude 5.5 response');
    expect(captured[0]!.args).toContain('--model');
    expect(captured[0]!.args).toContain('claude-opus-5-5');
    expect(captured[0]!.args).toContain('--effort');
    expect(captured[0]!.args).toContain('xhigh');

    // Reject unsupported effort for Claude (`minimal`), unsupported effort for Gemini, and leading-dash model
    for (const badBody of [
      { cli: 'claude', model: 'claude-sonnet-5', effort: 'minimal', prompt: 'hi' },
      { cli: 'gemini', model: 'gemini-2.5-pro', effort: 'high', prompt: 'hi' },
      { cli: 'claude', model: '--dangerously-skip-permissions', prompt: 'hi' },
      { cli: 'claude', model: 'claude-opus-5; rm -rf /', prompt: 'hi' },
    ]) {
      const badRes = await rawHttpRequest({
        port: handle.port,
        method: 'POST',
        path: '/api/ai-cli',
        headers: { Authorization: `Bearer ${handle.token}` },
        body: JSON.stringify(badBody),
      });
      expect(badRes.statusCode).toBe(400);
    }
  });
});
