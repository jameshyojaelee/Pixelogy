import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  McpAuditLogger,
  PRIVACY_AIRGAP_CLOUD_CLI_BLOCKED,
  PRIVACY_PIXEL_REDACTED,
  PixelogyMcpServer,
  defaultRunCliCommand,
  loadEffectivePrivacyPolicy,
  scrubMetadataRecord,
  sniffFormatPath,
  startMcpHttpServer,
  transpileRecipeToCode,
  type CliCommandRunParams,
  type HttpMcpServerHandle,
} from '../src/index.js';

const handles: HttpMcpServerHandle[] = [];
const tempDirs: string[] = [];

function makeTempDir(prefix = 'pixelogy-sec-reg-'): string {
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

describe('@pixelogy/mcp-server security & privacy regression tests (#44)', () => {
  it('P0-1 & P2-1: survives malformed URLs (400), CRLF Mcp-Method/Name headers, and returns clean HTTP 413 on oversized bodies', async () => {
    const home = makeTempDir();
    const h = await startMcpHttpServer({
      pixelogyHomeDir: home,
      port: 0,
      maxBodyBytes: 256,
    });
    handles.push(h);

    // Pre-auth malformed URL `//[` -> 400 INVALID_URL (no unhandled rejection / crash)
    const badUrl = await rawHttpRequest({
      port: h.port,
      method: 'GET',
      path: '//[',
    });
    expect(badUrl.statusCode).toBe(400);
    expect(JSON.parse(badUrl.body).error).toBe('INVALID_URL');

    // Authenticated CRLF / invalid token characters in JSON-RPC method & tool name -> sanitized header, no crash
    const crlfRpc = await rawHttpRequest({
      port: h.port,
      method: 'POST',
      path: '/mcp',
      headers: { Authorization: `Bearer ${h.token}` },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 1,
        method: 'tools/call',
        params: { name: 'bad\r\nX-Injected: evil', arguments: {} },
      }),
    });
    expect(crlfRpc.statusCode).toBe(200);
    expect(crlfRpc.headers['mcp-name']).toBeUndefined();
    expect(crlfRpc.headers['x-injected']).toBeUndefined();

    // Oversized body on BOTH /mcp and /api/ai-cli -> clean HTTP 413 without socket ECONNRESET
    const bigBody = JSON.stringify({ prompt: 'A'.repeat(1024), cli: 'claude' });
    const tooLargeAi = await rawHttpRequest({
      port: h.port,
      method: 'POST',
      path: '/api/ai-cli',
      headers: { Authorization: `Bearer ${h.token}` },
      body: bigBody,
    });
    expect(tooLargeAi.statusCode).toBe(413);
    expect(JSON.parse(tooLargeAi.body).code).toBe('PAYLOAD_TOO_LARGE');

    const tooLargeMcp = await rawHttpRequest({
      port: h.port,
      method: 'POST',
      path: '/mcp',
      headers: { Authorization: `Bearer ${h.token}` },
      body: bigBody,
    });
    expect(tooLargeMcp.statusCode).toBe(413);
  });

  it('P0-2, P0-4 & P2-7: enforces request privacyTier, blocks CLI option injection, pins OLLAMA_HOST, and forwards metrics_json via stdin', async () => {
    const home = makeTempDir();
    const captured: CliCommandRunParams[] = [];

    const fakeProbe = (cli: string) => ({
      installed: true,
      binaryPath: `/usr/local/bin/${cli}`,
      version: '1.0.0',
    });
    const fakeRunner = async (params: CliCommandRunParams) => {
      captured.push(params);
      return { exitCode: 0, stdout: '{"ok":true}', stderr: '' };
    };

    // Open-local server MUST still honor stricter request.privacyTier!
    const hOpen = await startMcpHttpServer({
      pixelogyHomeDir: home,
      port: 0,
      privacyTier: 'open_local_default',
      cliProbe: fakeProbe,
      cliRunner: fakeRunner,
      ollamaModelChecker: async () => ({ ok: true }),
    });
    handles.push(hOpen);

    // 1. Request declaring airgapped_local_only blocks cloud claude CLI
    const reqAirgap = await rawHttpRequest({
      port: hOpen.port,
      method: 'POST',
      path: '/api/ai-cli',
      headers: { Authorization: `Bearer ${hOpen.token}` },
      body: JSON.stringify({
        cli: 'claude',
        prompt: 'Analyze',
        privacyTier: 'airgapped_local_only',
      }),
    });
    expect(reqAirgap.statusCode).toBe(403);
    expect(JSON.parse(reqAirgap.body).code).toBe(PRIVACY_AIRGAP_CLOUD_CLI_BLOCKED);

    // 2. Request declaring metrics_only_redaction blocks imagePreviewBase64
    const reqMetricsPixel = await rawHttpRequest({
      port: hOpen.port,
      method: 'POST',
      path: '/api/ai-cli',
      headers: { Authorization: `Bearer ${hOpen.token}` },
      body: JSON.stringify({
        cli: 'claude',
        prompt: 'Inspect',
        privacyTier: 'metrics_only_redaction',
        imagePreviewBase64: 'iVBORw0KGgo=',
      }),
    });
    expect(reqMetricsPixel.statusCode).toBe(403);
    expect(JSON.parse(reqMetricsPixel.body).code).toBe(PRIVACY_PIXEL_REDACTED);

    // 3. Airgapped ollama WITHOUT configured loopback localVisionEndpoint blocks pixel attachment (no unsafe fallback)
    const reqAirgapOllamaPixel = await rawHttpRequest({
      port: hOpen.port,
      method: 'POST',
      path: '/api/ai-cli',
      headers: { Authorization: `Bearer ${hOpen.token}` },
      body: JSON.stringify({
        cli: 'ollama',
        prompt: 'Inspect',
        privacyTier: 'airgapped_local_only',
        imagePreviewBase64: 'iVBORw0KGgo=',
      }),
    });
    expect(reqAirgapOllamaPixel.statusCode).toBe(403);
    expect(JSON.parse(reqAirgapOllamaPixel.body).code).toBe(PRIVACY_PIXEL_REDACTED);

    // 4. Leading-dash model rejected with 400 (CLI option injection guard)
    const badModel = await rawHttpRequest({
      port: hOpen.port,
      method: 'POST',
      path: '/api/ai-cli',
      headers: { Authorization: `Bearer ${hOpen.token}` },
      body: JSON.stringify({
        cli: 'claude',
        model: '--dangerously-skip-permissions',
        prompt: 'Hello',
      }),
    });
    expect(badModel.statusCode).toBe(400);

    // 5. Leading-dash prompt delivered safely via stdin (never in argv), metrics_json forwarded, and OLLAMA_HOST pinned in airgapped
    const safeOllama = await rawHttpRequest({
      port: hOpen.port,
      method: 'POST',
      path: '/api/ai-cli',
      headers: { Authorization: `Bearer ${hOpen.token}` },
      body: JSON.stringify({
        cli: 'ollama',
        model: 'qwen2.5vl:7b',
        prompt: '--help should not be treated as a flag',
        privacyTier: 'airgapped_local_only',
        attachments: [
          { type: 'metrics_json', filename: 'blot.json', data: '{"foldChange":2.5}' },
        ],
      }),
    });
    expect(safeOllama.statusCode).toBe(200);
    expect(captured.length).toBe(1);
    expect(captured[0]!.args).toEqual(['run', 'qwen2.5vl:7b']);
    expect(captured[0]!.stdin).toContain('--help should not be treated as a flag');
    expect(captured[0]!.stdin).toContain('{"foldChange":2.5}');
    expect(captured[0]!.env?.OLLAMA_HOST).toBe('http://127.0.0.1:11434');

    // 6. Open-local image attachment to stdin-only CLI bridge fails explicitly with 422 and logs pixelBlockEmitted=false
    const unsupportedImg = await rawHttpRequest({
      port: hOpen.port,
      method: 'POST',
      path: '/api/ai-cli',
      headers: { Authorization: `Bearer ${hOpen.token}` },
      body: JSON.stringify({
        cli: 'claude',
        prompt: 'Inspect raw pixels',
        imagePreviewBase64: 'iVBORw0KGgo=',
      }),
    });
    expect(unsupportedImg.statusCode).toBe(422);
    expect(JSON.parse(unsupportedImg.body).code).toBe('UNSUPPORTED_IMAGE_ATTACHMENT');
    const lastAudit = hOpen.server.audit.readAll().at(-1)!;
    expect(lastAudit.pixelBlockEmitted).toBe(false);
  });

  it('P0-3 & P1-1: fails CLOSED on schema-invalid privacy-policy.json and supports PIXELOGY_* env vars', () => {
    const home1 = makeTempDir();
    // Invalid non-loopback localVisionEndpoint fails PrivacyPolicySchema -> MUST NOT fall open to open_local_default!
    fs.writeFileSync(
      path.join(home1, 'privacy-policy.json'),
      JSON.stringify({
        tier: 'airgapped_local_only',
        localVisionEndpoint: 'http://10.0.0.5:11434',
      }),
    );
    const p1 = loadEffectivePrivacyPolicy({ pixelogyHomeDir: home1, env: {} });
    expect(p1.tier).toBe('airgapped_local_only');
    expect(p1.localVisionEndpoint).toBeUndefined();
    expect(p1.scrubPhiMetadata).toBe(true);

    // Unknown schema field / invalid tier string -> fails closed to metrics_only_redaction
    const home2 = makeTempDir();
    fs.writeFileSync(
      path.join(home2, 'privacy-policy.json'),
      JSON.stringify({ tier: 'INVALID_TIER_TYPO' }),
    );
    const p2 = loadEffectivePrivacyPolicy({ pixelogyHomeDir: home2, env: {} });
    expect(p2.tier).toBe('metrics_only_redaction');

    // PIXELOGY_PRIVACY_MODE & PIXELOGY_LOCAL_VISION_ENDPOINT honored (and strictest wins)
    const home3 = makeTempDir();
    const p3 = loadEffectivePrivacyPolicy({
      pixelogyHomeDir: home3,
      env: {
        PIXELOGY_PRIVACY_MODE: 'airgapped_local_only',
        PIXELOLOGY_PRIVACY_MODE: 'open_local_default',
        PIXELOGY_LOCAL_VISION_ENDPOINT: 'http://127.0.0.1:11434',
      },
    });
    expect(p3.tier).toBe('airgapped_local_only');
    expect(p3.localVisionEndpoint).toBe('http://127.0.0.1:11434');
  });

  it('P0-5: blocks Python and ImageJ (.ijm) code injection and NaN emission in transpileRecipeToCode', () => {
    const maliciousRecipe = {
      schemaVersion: 'bioimg-recipe-v1' as const,
      recipeId: 'evil"""\nimport os; os.system("pwn")\n"""',
      name: 'Blot\nexec("bad")',
      createdAt: '2026-12-18T00:00:00Z',
      engineVersion: '0.1.0"""\nprint("injected")',
      determinism: {
        prng: 'chacha8' as const,
        seed: 42,
        floatPolicy: 'exact-u64-i128-and-neumaier-f64' as const,
        rawInputHashRequired: true,
      },
      steps: [
        {
          stepId: 's1\nimport subprocess',
          op: 'preprocess.subtractBackground' as const,
          params: { radiusPx: 'not-a-number' },
        },
        {
          stepId: 's2\nexec("pwn")',
          op: 'preprocess.gaussian' as const,
          params: { sigma: Number.NaN },
        },
      ],
    };

    const py = transpileRecipeToCode(maliciousRecipe, 'python');
    // No unescaped breakout lines starting with import os / exec / import subprocess
    const pyLines = py.code.split('\n');
    expect(pyLines.some((l) => l.trim().startsWith('import os'))).toBe(false);
    expect(pyLines.some((l) => l.trim().startsWith('import subprocess'))).toBe(false);
    expect(pyLines.some((l) => l.trim().startsWith('exec('))).toBe(false);
    expect(py.code).not.toContain('radius=NaN');
    expect(py.code).not.toContain('sigma=NaN');
    expect(py.code).toContain('radius=50');
    expect(py.code).toContain('sigma=1');

    const ijm = transpileRecipeToCode(maliciousRecipe, 'ijm');
    const ijmLines = ijm.code.split('\n');
    expect(ijmLines.some((l) => l.trim().startsWith('exec('))).toBe(false);
    expect(ijm.code).not.toContain('rolling=NaN');
    expect(ijm.code).not.toContain('sigma=NaN');
  });

  it('P1-2, P2-2 & P2-4: scrubs auditLogPath/nested arrays/error paths, streams sniffFormatPath, and survives corrupted JSONL', async () => {
    const home = makeTempDir();
    // Pre-create insecure 0755 dir & 0644 audit file with a corrupted line
    if (process.platform !== 'win32') {
      fs.chmodSync(home, 0o755);
    }
    const auditPath = path.join(home, 'mcp-audit.jsonl');
    fs.writeFileSync(auditPath, '{"truncated": true\nnot-json\n', { mode: 0o644 });

    const logger = new McpAuditLogger(home);
    // Must not crash on corrupted lines
    expect(logger.readAll()).toEqual([]);
    // Recording tightens both dir (0700) and file (0600)
    logger.record({
      tool: 'test_tool',
      args: {},
      privacyTier: 'metrics_only_redaction',
      pixelBlockEmitted: false,
      outcome: 'ok',
    });
    expect(logger.readAll().length).toBe(1);
    if (process.platform !== 'win32') {
      expect(fs.statSync(home).mode & 0o077).toBe(0);
      expect(fs.statSync(auditPath).mode & 0o077).toBe(0);
    }

    // Scrub nested arrays of objects & path strings
    const scrubbed = scrubMetadataRecord(
      {
        samples: [
          { PatientName: 'Jane Doe', filePath: '/Users/alice/clinic/scan1.tif' },
          '/Users/alice/clinic/scan2.tif',
        ],
      },
      true,
    );
    const samples = scrubbed.samples as [Record<string, string>, string];
    expect(samples[0].PatientName).toBe('[REDACTED_PHI]');
    expect(samples[0].filePath).toMatch(/^redacted:\/\//);
    expect(samples[1]).toMatch(/^redacted:\/\//);

    // Server under metrics_only_redaction redacts auditLogPath, flowcyto fcsPath, and fs error paths
    const server = new PixelogyMcpServer({
      pixelogyHomeDir: home,
      privacyTier: 'metrics_only_redaction',
      workspaceRoot: home,
    });
    await server.handleMessage({
      jsonrpc: '2.0',
      id: 0,
      method: 'tools/call',
      params: { name: 'load_fixture', arguments: { fixtureId: 'multiplex_12plex_roi_v1' } },
    });

    const policyResp = await server.handleMessage({
      jsonrpc: '2.0',
      id: 1,
      method: 'tools/call',
      params: { name: 'get_privacy_policy', arguments: {} },
    });
    const policyStruct = (policyResp!.result as { structuredContent: { auditLogPath: string } })
      .structuredContent;
    expect(policyStruct.auditLogPath).toMatch(/^redacted:\/\//);
    expect(policyStruct.auditLogPath).not.toContain(home);

    const policyResRead = await server.handleMessage({
      jsonrpc: '2.0',
      id: 2,
      method: 'resources/read',
      params: { uri: 'bioimg://privacy/policy' },
    });
    const resPolicy = JSON.parse(
      (policyResRead!.result as { contents: Array<{ text: string }> }).contents[0]!.text,
    ) as { auditLogPath: string };
    expect(resPolicy.auditLogPath).toMatch(/^redacted:\/\//);

    const errResp = await server.handleMessage({
      jsonrpc: '2.0',
      id: 3,
      method: 'tools/call',
      params: { name: 'sniff_format', arguments: { filePath: '/Users/secret_patient/missing.tif' } },
    });
    const errMsg = String(
      (errResp!.result as { structuredContent: { message: string } }).structuredContent.message,
    );
    expect(errMsg).not.toContain('secret_patient');
    expect(errMsg).toContain('redacted://');

    const fcResp = await server.handleMessage({
      jsonrpc: '2.0',
      id: 4,
      method: 'tools/call',
      params: {
        name: 'handoff_flowcyto',
        arguments: {
          assetId: 'fixture_multiplex_12plex_roi_v1',
          studyTitle: 'Clinical',
          fcsPath: '/Users/secret_patient/out.fcs',
        },
      },
    });
    const fcPath = (
      fcResp!.result as { structuredContent: { handoff: { fcsPath: string } } }
    ).structuredContent.handoff.fcsPath;
    expect(fcPath).toMatch(/^redacted:\/\//);

    // Streaming sniffFormatPath works on files larger than the 64 KB header read window
    const largeTiffPath = path.join(home, 'large.tif');
    const bigBuf = Buffer.alloc(150_000, 0);
    bigBuf.write('II', 0, 'ascii');
    bigBuf.writeUInt16LE(42, 2);
    bigBuf.writeUInt32LE(8, 4);
    fs.writeFileSync(largeTiffPath, bigBuf);
    const sniffed = sniffFormatPath(largeTiffPath, home);
    expect(sniffed.format).toBe('tiff');
    expect(sniffed.byteLength).toBe(150_000);
    expect(sniffed.sha256).toMatch(/^[0-9a-f]{64}$/);
  });

  it('P0-3 (bin.ts) & P2-3 (defaultRunCliCommand): rejects invalid --privacy in bin.ts and enforces stdin + timeout/output caps', async () => {
    // bin.ts must fail closed (exit 2) when given an invalid --privacy argument
    const binPath = path.resolve(import.meta.dirname, '../src/bin.ts');
    const tsxBin = path.resolve(import.meta.dirname, '../../../node_modules/.bin/tsx');
    const proc = spawnSync(tsxBin, [binPath, 'stdio', '--privacy', 'invalid_typo'], {
      encoding: 'utf8',
      timeout: 10_000,
    });
    expect(proc.status).toBe(2);
    expect(proc.stderr).toContain('Invalid or missing --privacy');

    // defaultRunCliCommand delivers prompt via stdin (zero argv exposure) and times out cleanly
    const echoRes = await defaultRunCliCommand({
      binary: process.execPath,
      args: ['-e', 'let d=""; process.stdin.on("data",c=>d+=c); process.stdin.on("end",()=>process.stdout.write("GOT:"+d));'],
      stdin: '--leading-dash-prompt',
      timeoutMs: 5000,
    });
    expect(echoRes.exitCode).toBe(0);
    expect(echoRes.stdout).toBe('GOT:--leading-dash-prompt');

    const timeoutRes = await defaultRunCliCommand({
      binary: process.execPath,
      args: ['-e', 'setInterval(() => {}, 1000)'],
      stdin: '',
      timeoutMs: 120,
    });
    expect(timeoutRes.exitCode).toBe(124);
    expect(timeoutRes.stderr).toContain('Timed out');
  });
});
