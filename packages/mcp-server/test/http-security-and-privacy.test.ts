import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  PRIVACY_AIRGAP_CLOUD_CLI_BLOCKED,
  PRIVACY_PIXEL_REDACTED,
  PixelogyMcpServer,
  startMcpHttpServer,
  type HttpMcpServerHandle,
} from '../src/index.js';

const handles: HttpMcpServerHandle[] = [];
const tempDirs: string[] = [];

function makeTempHome(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'pixelogy-http-test-'));
  tempDirs.push(dir);
  return dir;
}

afterEach(async () => {
  while (handles.length > 0) {
    const h = handles.pop()!;
    await h.close();
  }
  while (tempDirs.length > 0) {
    const d = tempDirs.pop()!;
    fs.rmSync(d, { recursive: true, force: true });
  }
});

function rawHttpRequest(params: {
  port: number;
  method: 'GET' | 'POST' | 'OPTIONS';
  path: string;
  headers?: Record<string, string>;
  body?: string;
}): Promise<{ statusCode: number; headers: http.IncomingHttpHeaders; body: string }> {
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
            headers: res.headers,
            body: Buffer.concat(chunks).toString('utf8'),
          }),
        );
      },
    );
    req.on('error', reject);
    if (params.body) {
      req.write(params.body);
    }
    req.end();
  });
}

describe('@pixelogy/mcp-server Streamable HTTP security, 3-tier privacy & local AI CLI bridge', () => {
  it('refuses to bind to non-loopback 0.0.0.0 and enforces 0600 token + ephemeral port fallback', async () => {
    const home1 = makeTempHome();
    await expect(
      startMcpHttpServer({ pixelogyHomeDir: home1, host: '0.0.0.0', port: 0 }),
    ).rejects.toThrow(/127\.0\.0\.1/);

    const h1 = await startMcpHttpServer({ pixelogyHomeDir: home1, port: 0 });
    handles.push(h1);
    expect(h1.host).toBe('127.0.0.1');
    expect(h1.port).toBeGreaterThan(0);

    // Token and desktop-runtime.json must exist with 0600 permissions
    expect(fs.existsSync(h1.tokenPath)).toBe(true);
    expect(fs.existsSync(h1.runtimePath)).toBe(true);
    if (process.platform !== 'win32') {
      expect(fs.statSync(h1.tokenPath).mode & 0o077).toBe(0);
      expect(fs.statSync(h1.runtimePath).mode & 0o077).toBe(0);
    }

    // Start a second server requesting h1.port -> must cleanly fall back to ephemeral port & persist to desktop-runtime.json
    const home2 = makeTempHome();
    const h2 = await startMcpHttpServer({
      pixelogyHomeDir: home2,
      port: h1.port,
      allowEphemeralFallback: true,
    });
    handles.push(h2);
    expect(h2.usedEphemeralFallback).toBe(true);
    expect(h2.port).not.toBe(h1.port);

    const runtimeJson = JSON.parse(fs.readFileSync(h2.runtimePath, 'utf8')) as {
      mcpHttpUrl: string;
      handoffToken: string;
    };
    expect(runtimeJson.mcpHttpUrl).toBe(`http://127.0.0.1:${h2.port}/mcp`);
    expect(runtimeJson.handoffToken).toBe(h2.token);
  });

  it('rejects bad Host & cross-site Origin with HTTP 403, missing/bad Bearer token with 401, and supports JSON + SSE on /mcp', async () => {
    const home = makeTempHome();
    const h = await startMcpHttpServer({ pixelogyHomeDir: home, port: 0 });
    handles.push(h);

    // 1. Bad Host header (DNS rebinding) -> 403
    const badHost = await rawHttpRequest({
      port: h.port,
      method: 'POST',
      path: '/mcp',
      headers: {
        Host: 'attacker.evil:47851',
        Authorization: `Bearer ${h.token}`,
      },
      body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'ping' }),
    });
    expect(badHost.statusCode).toBe(403);
    expect(JSON.parse(badHost.body).error).toBe('FORBIDDEN_HOST');

    // 2. Cross-site Origin header -> 403
    for (const evilOrigin of ['https://evil.example', 'http://127.0.0.1.evil.com', 'null']) {
      const badOrigin = await rawHttpRequest({
        port: h.port,
        method: 'POST',
        path: '/mcp',
        headers: {
          Origin: evilOrigin,
          Authorization: `Bearer ${h.token}`,
        },
        body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'ping' }),
      });
      expect(badOrigin.statusCode).toBe(403);
      expect(JSON.parse(badOrigin.body).error).toBe('FORBIDDEN_ORIGIN');
    }

    // 3. Missing or wrong Bearer token -> 401
    const noAuth = await rawHttpRequest({
      port: h.port,
      method: 'POST',
      path: '/mcp',
      body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'ping' }),
    });
    expect(noAuth.statusCode).toBe(401);

    const wrongAuth = await rawHttpRequest({
      port: h.port,
      method: 'POST',
      path: '/mcp',
      headers: { Authorization: 'Bearer wrong-token-0000' },
      body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'ping' }),
    });
    expect(wrongAuth.statusCode).toBe(401);

    // 4. Valid Host + allowed Origin + Bearer token -> 200 JSON with Mcp-Method header
    const okJson = await rawHttpRequest({
      port: h.port,
      method: 'POST',
      path: '/mcp',
      headers: {
        Origin: 'tauri://localhost',
        Authorization: `Bearer ${h.token}`,
      },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 10,
        method: 'tools/call',
        params: { name: 'get_privacy_policy', arguments: {} },
      }),
    });
    expect(okJson.statusCode).toBe(200);
    expect(okJson.headers['mcp-method']).toBe('tools/call');
    expect(okJson.headers['mcp-name']).toBe('get_privacy_policy');
    // OSI v2 default privacy tier is Summary-Only (`metrics_only_redaction`)
    expect(JSON.parse(okJson.body).result.structuredContent.tier).toBe('metrics_only_redaction');

    // 5. Streamable HTTP SSE mode (`Accept: text/event-stream`)
    const okSse = await rawHttpRequest({
      port: h.port,
      method: 'POST',
      path: '/mcp',
      headers: {
        Accept: 'text/event-stream',
        Authorization: `Bearer ${h.token}`,
      },
      body: JSON.stringify({ jsonrpc: '2.0', id: 11, method: 'ping' }),
    });
    expect(okSse.statusCode).toBe(200);
    expect(String(okSse.headers['content-type'])).toContain('text/event-stream');
    expect(okSse.body).toContain('event: message');
    expect(okSse.body).toContain('"id":11');
  });

  it('hard-blocks pixel egress with PRIVACY_PIXEL_REDACTED and drops non-allowlisted PHI under metrics_only_redaction', async () => {
    const home = makeTempHome();
    const server = new PixelogyMcpServer({
      pixelogyHomeDir: home,
      privacyTier: 'metrics_only_redaction',
    });
    await server.handleMessage({
      jsonrpc: '2.0',
      id: 0,
      method: 'tools/call',
      params: { name: 'load_fixture', arguments: { fixtureId: 'western_blot_dilution_v1' } },
    });
    const blotId = 'fixture_western_blot_dilution_v1';

    // render_preview_png MUST NOT emit type: "image" block
    const prevResp = await server.handleMessage({
      jsonrpc: '2.0',
      id: 1,
      method: 'tools/call',
      params: { name: 'render_preview_png', arguments: { assetId: blotId, maxDim: 512 } },
    });
    const prevRes = prevResp!.result as {
      isError: boolean;
      content: Array<{ type: string }>;
      structuredContent: Record<string, unknown>;
    };
    expect(prevRes.isError).toBe(true);
    expect(prevRes.structuredContent.code).toBe(PRIVACY_PIXEL_REDACTED);
    expect(prevRes.structuredContent.redacted).toBe(true);
    expect(prevRes.content.some((c) => c.type === 'image')).toBe(false);
    expect(prevRes.structuredContent.histogramSummary).toBeDefined();

    // bioimg:// preview resource also hard-blocked
    const resRead = await server.handleMessage({
      jsonrpc: '2.0',
      id: 2,
      method: 'resources/read',
      params: { uri: 'bioimg://image/fixture_western_blot_dilution_v1/preview/0/512' },
    });
    expect(String(resRead!.error?.message)).toContain(PRIVACY_PIXEL_REDACTED);

    // inspect_image enforces typed metadata allowlist (drops PatientName & Operator completely!)
    const inspectResp = await server.handleMessage({
      jsonrpc: '2.0',
      id: 3,
      method: 'tools/call',
      params: { name: 'inspect_image', arguments: { assetId: blotId } },
    });
    const meta = (
      inspectResp!.result as { structuredContent: { metadata: Record<string, unknown> } }
    ).structuredContent.metadata;
    expect(meta.PatientName).toBeUndefined();
    expect(meta.Operator).toBeUndefined();
    expect(meta.width).toBe(256);
    expect(meta.bit_depth).toBe(16);
  });

  it('enforces airgapped_local_only: blocks cloud vision & external SigCurve URLs while permitting verified loopback Ollama vision', async () => {
    const home = makeTempHome();

    // Non-loopback default client under airgapped_local_only -> blocked with PRIVACY_PIXEL_REDACTED
    const airgapCloudClient = new PixelogyMcpServer({
      pixelogyHomeDir: home,
      privacyTier: 'airgapped_local_only',
      clientHost: 'claude_desktop',
    });
    await airgapCloudClient.handleMessage({
      jsonrpc: '2.0',
      id: 0,
      method: 'tools/call',
      params: { name: 'load_fixture', arguments: { fixtureId: 'western_blot_dilution_v1' } },
    });
    const blockedPreview = await airgapCloudClient.handleMessage({
      jsonrpc: '2.0',
      id: 1,
      method: 'tools/call',
      params: {
        name: 'render_preview_png',
        arguments: { assetId: 'fixture_western_blot_dilution_v1', maxDim: 512 },
      },
    });
    const blockedRes = blockedPreview!.result as {
      isError: boolean;
      structuredContent: Record<string, unknown>;
    };
    expect(blockedRes.isError).toBe(true);
    expect(blockedRes.structuredContent.code).toBe(PRIVACY_PIXEL_REDACTED);

    // SigCurve handoff under airgapped_local_only blocks external z1. URL fallback
    const airgapSig = await airgapCloudClient.handleMessage({
      jsonrpc: '2.0',
      id: 2,
      method: 'tools/call',
      params: {
        name: 'handoff_sigcurve',
        arguments: {
          studyTitle: 'Airgapped Study',
          yTitle: 'Signal',
          replicates: [
            { donor: 'D1', condition: 'Ctrl', value: 1.0 },
            { donor: 'D2', condition: 'Ctrl', value: 1.1 },
            { donor: 'D1', condition: 'Drug', value: 2.0 },
            { donor: 'D2', condition: 'Drug', value: 2.2 },
          ],
        },
      },
    });
    const sigRes = (airgapSig!.result as { structuredContent: Record<string, unknown> })
      .structuredContent;
    expect(sigRes.airgappedUrlBlocked).toBe(true);
    expect(sigRes.z1UrlHash).toBeUndefined();

    // Verified loopback Ollama vision host under airgapped_local_only -> permitted!
    const airgapOllama = new PixelogyMcpServer({
      pixelogyHomeDir: home,
      privacyTier: 'airgapped_local_only',
      clientHost: 'local_ollama',
      localVisionEndpoint: 'http://127.0.0.1:11434',
    });
    await airgapOllama.handleMessage({
      jsonrpc: '2.0',
      id: 0,
      method: 'tools/call',
      params: { name: 'load_fixture', arguments: { fixtureId: 'western_blot_dilution_v1' } },
    });
    const allowedPreview = await airgapOllama.handleMessage({
      jsonrpc: '2.0',
      id: 3,
      method: 'tools/call',
      params: {
        name: 'render_preview_png',
        arguments: { assetId: 'fixture_western_blot_dilution_v1', maxDim: 512 },
      },
    });
    const allowedRes = allowedPreview!.result as {
      isError?: boolean;
      content: Array<{ type: string }>;
      structuredContent: Record<string, unknown>;
    };
    expect(allowedRes.isError).toBeUndefined();
    expect(allowedRes.structuredContent.redacted).toBe(false);
    expect(allowedRes.content.some((c) => c.type === 'image')).toBe(true);
  });

  it('enforces privacy tiers on /api/ai-cli and /api/ai-cli/status (metrics_only pixel block + airgapped cloud CLI block)', async () => {
    const fakeProbe = (cli: string) => ({
      installed: cli === 'claude' || cli === 'ollama',
      binaryPath: cli === 'claude' || cli === 'ollama' ? `/usr/local/bin/${cli}` : null,
      version: '1.0.0-test',
    });
    const capturedCalls: Array<{ binary: string; args: string[] }> = [];
    const fakeRunner = async (params: { binary: string; args: string[]; timeoutMs: number }) => {
      capturedCalls.push({ binary: params.binary, args: params.args });
      return { exitCode: 0, stdout: JSON.stringify({ summary: 'Quantification verified' }), stderr: '' };
    };

    // Case A: metrics_only_redaction -> blocks image attachment, allows metrics-only prompt to claude
    const homeMetrics = makeTempHome();
    const hMetrics = await startMcpHttpServer({
      pixelogyHomeDir: homeMetrics,
      port: 0,
      privacyTier: 'metrics_only_redaction',
      cliProbe: fakeProbe,
      cliRunner: fakeRunner,
    });
    handles.push(hMetrics);

    const statusResp = await rawHttpRequest({
      port: hMetrics.port,
      method: 'GET',
      path: '/api/ai-cli/status',
      headers: { Authorization: `Bearer ${hMetrics.token}` },
    });
    expect(statusResp.statusCode).toBe(200);
    expect(JSON.parse(statusResp.body).installedCount).toBe(2);

    const blockedPixel = await rawHttpRequest({
      port: hMetrics.port,
      method: 'POST',
      path: '/api/ai-cli',
      headers: { Authorization: `Bearer ${hMetrics.token}` },
      body: JSON.stringify({
        cli: 'claude',
        prompt: 'Inspect this blot',
        attachments: [{ type: 'image', mimeType: 'image/png', data: 'iVBORw0KGgo=' }],
      }),
    });
    expect(blockedPixel.statusCode).toBe(403);
    expect(JSON.parse(blockedPixel.body).code).toBe(PRIVACY_PIXEL_REDACTED);

    // Also blocks PixelogyAiClient's `imagePreviewBase64` wire field
    const blockedPreviewB64 = await rawHttpRequest({
      port: hMetrics.port,
      method: 'POST',
      path: '/api/ai-cli',
      headers: { Authorization: `Bearer ${hMetrics.token}` },
      body: JSON.stringify({
        cli: 'claude',
        prompt: 'Inspect preview',
        imagePreviewBase64: 'iVBORw0KGgo=',
        imagePreviewMimeType: 'image/png',
      }),
    });
    expect(blockedPreviewB64.statusCode).toBe(403);
    expect(JSON.parse(blockedPreviewB64.body).code).toBe(PRIVACY_PIXEL_REDACTED);

    const okMetrics = await rawHttpRequest({
      port: hMetrics.port,
      method: 'POST',
      path: '/api/ai-cli',
      headers: { Authorization: `Bearer ${hMetrics.token}` },
      body: JSON.stringify({
        cli: 'claude',
        prompt: 'Interpret these normalized fold changes',
        attachments: [{ type: 'metrics_json', data: '{"foldChange":[1.0,2.4]}' }],
      }),
    });
    expect(okMetrics.statusCode).toBe(200);
    expect(JSON.parse(okMetrics.body).parsedJson.summary).toBe('Quantification verified');
    expect(capturedCalls[0]!.binary).toBe('/usr/local/bin/claude');

    // Case B: airgapped_local_only -> blocks cloud claude CLI, permits loopback ollama when model is locally installed
    const homeAirgap = makeTempHome();
    const hAirgap = await startMcpHttpServer({
      pixelogyHomeDir: homeAirgap,
      port: 0,
      privacyTier: 'airgapped_local_only',
      localVisionEndpoint: 'http://127.0.0.1:11434',
      cliProbe: fakeProbe,
      cliRunner: fakeRunner,
      ollamaModelChecker: async ({ model }) =>
        model === 'qwen2.5vl:7b'
          ? { ok: true }
          : { ok: false, reason: `Model ${model} not cached locally` },
    });
    handles.push(hAirgap);

    const blockedCloudCli = await rawHttpRequest({
      port: hAirgap.port,
      method: 'POST',
      path: '/api/ai-cli',
      headers: { Authorization: `Bearer ${hAirgap.token}` },
      body: JSON.stringify({
        cli: 'claude',
        prompt: 'Run cloud analysis',
      }),
    });
    expect(blockedCloudCli.statusCode).toBe(403);
    expect(JSON.parse(blockedCloudCli.body).code).toBe(PRIVACY_AIRGAP_CLOUD_CLI_BLOCKED);

    // Uninstalled local Ollama model blocked in airgap (prevents auto-pull)
    const missingModelOllama = await rawHttpRequest({
      port: hAirgap.port,
      method: 'POST',
      path: '/api/ai-cli',
      headers: { Authorization: `Bearer ${hAirgap.token}` },
      body: JSON.stringify({
        cli: 'ollama',
        model: 'unpulled-model:latest',
        prompt: 'Analyze locally',
      }),
    });
    expect(missingModelOllama.statusCode).toBe(403);
    expect(JSON.parse(missingModelOllama.body).code).toBe('PRIVACY_AIRGAPPED_MODEL_NOT_LOCAL');

    // Remote `:cloud` Ollama tag blocked in airgap
    const cloudTagOllama = await rawHttpRequest({
      port: hAirgap.port,
      method: 'POST',
      path: '/api/ai-cli',
      headers: { Authorization: `Bearer ${hAirgap.token}` },
      body: JSON.stringify({
        cli: 'ollama',
        model: 'qwen3-coder:cloud',
        prompt: 'Analyze locally',
      }),
    });
    expect(cloudTagOllama.statusCode).toBe(403);
    expect(JSON.parse(cloudTagOllama.body).code).toBe(PRIVACY_AIRGAP_CLOUD_CLI_BLOCKED);

    const okOllama = await rawHttpRequest({
      port: hAirgap.port,
      method: 'POST',
      path: '/api/ai-cli',
      headers: { Authorization: `Bearer ${hAirgap.token}` },
      body: JSON.stringify({
        cli: 'ollama',
        model: 'qwen2.5vl:7b',
        prompt: 'Analyze locally in air-gapped mode',
      }),
    });
    expect(okOllama.statusCode).toBe(200);
    expect(JSON.parse(okOllama.body).ok).toBe(true);
  });
});
