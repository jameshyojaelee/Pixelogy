import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { PassThrough } from 'node:stream';
import { afterEach, describe, expect, it } from 'vitest';
import {
  McpAuditLogger,
  PixelogyMcpServer,
  assertWorkspacePathAllowed,
  ensureMcpToken,
  executeAiCliBridgeRequest,
  isAllowedOriginHeader,
  loadEffectivePrivacyPolicy,
  readBioimgResource,
  sanitizeErrorMessage,
  startMcpHttpServer,
  startMcpStdioServer,
  writeDesktopRuntimeFile,
  type HttpMcpServerHandle,
} from '../src/index.js';

const handles: HttpMcpServerHandle[] = [];
const tempDirs: string[] = [];

function makeTempDir(prefix = 'pixelogy-w1-mcp-'): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

afterEach(async () => {
  while (handles.length > 0) {
    const h = handles.pop()!;
    await h.close();
  }
  while (tempDirs.length > 0) {
    fs.rmSync(tempDirs.pop()!, { recursive: true, force: true });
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

describe('Wave 1 Security & Privacy Hardening (D4B-01, D4B-06, D4B-08..D4B-12)', () => {
  it('D4B-01: desktop-runtime.json acts strictly as a monotonic upward floor and never downgrades default MCP privacy', () => {
    const homeDir = makeTempDir('px-w1-priv-');

    // Desktop writing open_local_default MUST NOT downgrade default MCP from metrics_only_redaction
    writeDesktopRuntimeFile({
      pixelogyHomeDir: homeDir,
      port: 47851,
      token: 'a'.repeat(64),
      privacyMode: 'open_local_default',
    });

    const defaultPolicy = loadEffectivePrivacyPolicy({ pixelogyHomeDir: homeDir, env: {} });
    expect(defaultPolicy.tier).toBe('metrics_only_redaction');
    expect(defaultPolicy.scrubPhiMetadata).toBe(true);

    // Explicit overrideTier can still select open_local_default when desktop-runtime.json is open_local_default
    const explicitOverride = loadEffectivePrivacyPolicy({
      pixelogyHomeDir: homeDir,
      overrideTier: 'open_local_default',
      env: {},
    });
    expect(explicitOverride.tier).toBe('open_local_default');

    // Explicit env var can select open_local_default when desktop-runtime.json is open_local_default
    const explicitEnv = loadEffectivePrivacyPolicy({
      pixelogyHomeDir: homeDir,
      env: { PIXELOGY_PRIVACY_MODE: 'open_local_default' },
    });
    expect(explicitEnv.tier).toBe('open_local_default');

    // Upward floor: desktop-runtime.json with airgapped_local_only overrides open_local_default
    writeDesktopRuntimeFile({
      pixelogyHomeDir: homeDir,
      port: 47851,
      token: 'a'.repeat(64),
      privacyMode: 'airgapped_local_only',
    });
    const escalated = loadEffectivePrivacyPolicy({
      pixelogyHomeDir: homeDir,
      overrideTier: 'open_local_default',
      env: { PIXELOGY_PRIVACY_MODE: 'open_local_default' },
    });
    expect(escalated.tier).toBe('airgapped_local_only');
  });

  it('D4B-06: recursively redacts secrets and scrubs paths from AI CLI text, stdout, stderr, and parsedJson', async () => {
    const homeDir = makeTempDir('px-w1-aicli-');
    const policy = loadEffectivePrivacyPolicy({ pixelogyHomeDir: homeDir, env: {} });
    const audit = new McpAuditLogger(homeDir);

    const claudeEnvelope = JSON.stringify({
      type: 'result',
      result: 'Analyzed /Users/alice/My Clinical Scans/patient 01.tif with key sk-ant-secretvalue12345',
      nested: {
        token: 'Bearer super_secret_bearer_token_9999',
        filePath: '/Users/alice/My Clinical Scans/patient 01.tif',
        patient_name: 'Jane Doe',
        extra: ['ghp_1234567890abcdef1234', 'C:\\Users\\Dr Alice\\My Scans\\blot 2.tif'],
      },
    });

    const res = await executeAiCliBridgeRequest(
      {
        cli: 'claude',
        prompt: 'Summarize QC',
        privacyTier: 'metrics_only_redaction',
      },
      {
        policy,
        audit,
        probe: () => ({ installed: true, binaryPath: '/usr/local/bin/claude', version: '1.0.0' }),
        runner: async () => ({
          exitCode: 0,
          stdout: claudeEnvelope,
          stderr: 'debug: /Users/alice/My Clinical Scans/patient 01.tif OPENAI_API_KEY=sk-proj-abcdef1234567890',
        }),
      },
    );

    expect(res.ok).toBe(true);
    expect(res.text).not.toContain('sk-ant-secretvalue12345');
    expect(res.text).not.toContain('patient 01.tif');
    expect(res.text).not.toContain('My Clinical Scans');
    expect(res.stdout).not.toContain('sk-ant-secretvalue12345');
    expect(res.stdout).not.toContain('patient 01.tif');
    expect(res.stderr).not.toContain('sk-proj-abcdef1234567890');
    expect(res.stderr).not.toContain('patient 01.tif');

    const parsed = res.parsedJson as {
      result: string;
      nested: { token: string; filePath: string; patient_name: string; extra: string[] };
    };
    expect(parsed.result).not.toContain('sk-ant-secretvalue12345');
    expect(parsed.result).not.toContain('patient 01.tif');
    expect(parsed.nested.token).toContain('[REDACTED]');
    expect(parsed.nested.token).not.toContain('super_secret_bearer_token_9999');
    expect(parsed.nested.filePath).toMatch(/^redacted:\/\//);
    expect(parsed.nested.patient_name).toBe('[REDACTED_PHI]');
    expect(parsed.nested.extra[0]).toBe('[REDACTED]');
    expect(parsed.nested.extra[1]).not.toContain('Dr Alice');
  });

  it('D4B-08: configures HTTP timeouts/maxConnections, destroys socket on 413, gates Vite CORS to dev mode, and preserves foreign runtime token', async () => {
    // 1. Vite :5173/:4173 CORS gated behind dev mode
    expect(isAllowedOriginHeader('http://localhost:5173', 47851, { env: {} })).toBe(false);
    expect(isAllowedOriginHeader('http://127.0.0.1:4173', 47851, { env: {} })).toBe(false);
    expect(
      isAllowedOriginHeader('http://localhost:5173', 47851, { allowDevOrigins: true }),
    ).toBe(true);
    expect(
      isAllowedOriginHeader('http://127.0.0.1:4173', 47851, {
        env: { PIXELOGY_DEV_CORS: '1' },
      }),
    ).toBe(true);
    expect(isAllowedOriginHeader('tauri://localhost', 47851, { env: {} })).toBe(true);

    // 2. HTTP server timeouts, maxConnections, and 413 Connection: close
    const homeDir = makeTempDir('px-w1-http-');
    const h = await startMcpHttpServer({
      pixelogyHomeDir: homeDir,
      port: 0,
      maxBodyBytes: 256,
    });
    handles.push(h);

    expect(h.httpServer.headersTimeout).toBe(5_000);
    expect(h.httpServer.requestTimeout).toBe(15_000);
    expect(h.httpServer.keepAliveTimeout).toBe(5_000);
    expect(h.httpServer.maxConnections).toBe(32);

    const tooLarge = await rawHttpRequest({
      port: h.port,
      method: 'POST',
      path: '/mcp',
      headers: { Authorization: `Bearer ${h.token}` },
      body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'ping', pad: 'x'.repeat(1024) }),
    });
    expect(tooLarge.statusCode).toBe(413);
    expect(String(tooLarge.headers.connection ?? '').toLowerCase()).toContain('close');

    // 3. Secondary server with live foreign runtime does NOT rotate/clobber mcp-token
    const originalToken = fs.readFileSync(h.tokenPath, 'utf8').trim();
    // Simulate foreign PID owning the runtime file (pointing to live h.port /health)
    writeDesktopRuntimeFile({
      pixelogyHomeDir: homeDir,
      port: h.port,
      token: originalToken,
      privacyMode: 'metrics_only_redaction',
      pid: process.ppid > 1 ? process.ppid : 1,
    });
    const h2 = await startMcpHttpServer({
      pixelogyHomeDir: homeDir,
      port: 0,
    });
    handles.push(h2);
    expect(fs.readFileSync(h.tokenPath, 'utf8').trim()).toBe(originalToken);
    expect(h2.token).toBe(originalToken);

    // 4. assertWorkspacePathAllowed rejects system/credential dirs and realpath(homedir)
    const realHome = fs.realpathSync(os.homedir());
    for (const forbidden of [
      '/',
      os.homedir(),
      realHome,
      os.tmpdir(),
      '/etc',
      path.join(os.homedir(), '.ssh'),
      path.join(os.homedir(), '.aws'),
      path.join(os.homedir(), '.gnupg'),
    ]) {
      expect(() =>
        assertWorkspacePathAllowed(path.join(forbidden, 'test.tif'), forbidden),
      ).toThrow(/WORKSPACE_BOUNDARY_VIOLATION/);
    }

    // 5. ensureMcpToken rejects symlinked ancestor directory
    const symParentBase = makeTempDir('px-w1-symtok-');
    const realTargetDir = makeTempDir('px-w1-symtok-dst-');
    const symlinkedHome = path.join(symParentBase, 'linked-home');
    fs.symlinkSync(realTargetDir, symlinkedHome);
    expect(() => ensureMcpToken(symlinkedHome)).toThrow(/SYMLINK_REFUSED/);
  });

  it('D4B-09 & D4B-10: scrubs + audits all bioimg:// resources, caps STDIO line size, handles spaces in paths, and enforces audit log caps/symlinks', async () => {
    const homeDir = makeTempDir('px-w1-res-');
    const wsDir = makeTempDir('px-w1-ws-');
    const server = new PixelogyMcpServer({
      pixelogyHomeDir: homeDir,
      workspaceRoot: wsDir,
      privacyTier: 'metrics_only_redaction',
    });

    // Seed recipe, audit report, and table containing PHI keys & paths with spaces
    server.state.recipes.set('rcp_1', {
      id: 'rcp_1',
      patient_name: 'John Smith',
      sourcePath: '/Users/alice/My Clinical Scans/patient 01.tif',
    } as never);
    server.state.auditReports.set('aud_1', {
      runId: 'aud_1',
      note: 'Checked "/Users/alice/My Clinical Scans/patient 01.tif" cleanly.',
    } as never);
    server.state.tables.set('tbl_1', {
      tableId: 'tbl_1',
      operator: 'Dr. Secret',
      file: 'C:\\Users\\Alice Smith\\My Scans\\blot 2.tif',
    } as never);

    for (const uri of [
      'bioimg://privacy/policy',
      'bioimg://fixtures/catalog',
      'bioimg://recipe/rcp_1',
      'bioimg://audit/aud_1/report',
      'bioimg://table/tbl_1/summary',
    ]) {
      const contents = readBioimgResource(uri, {
        state: server.state,
        policy: server.policy,
        ctx: {
          privacyTier: server.policy.tier,
          pixelogyHomeDir: homeDir,
          workspaceRoot: wsDir,
          clientHost: 'test',
          isLocalLoopbackVisionCaller: false,
        },
        audit: server.audit,
      });
      const text = contents[0]!.text ?? '';
      expect(text).not.toContain('John Smith');
      expect(text).not.toContain('Dr. Secret');
      expect(text).not.toContain('My Clinical Scans');
      expect(text).not.toContain('patient 01.tif');
      expect(text).not.toContain('Alice Smith');
    }

    const auditEntries = server.audit.readAll();
    const auditedTools = auditEntries.map((e) => e.tool);
    expect(auditedTools).toContain('resources/read:privacy/policy');
    expect(auditedTools).toContain('resources/read:fixtures/catalog');
    expect(auditedTools).toContain('resources/read:recipe');
    expect(auditedTools).toContain('resources/read:audit/report');
    expect(auditedTools).toContain('resources/read:table/summary');

    // Space-containing path scrubbing preserves surrounding prose
    const scrubbedUnquoted = sanitizeErrorMessage(
      'Loaded /Users/alice/My Clinical Scans/patient 01.tif cleanly.',
      true,
    );
    expect(scrubbedUnquoted).not.toContain('My Clinical Scans');
    expect(scrubbedUnquoted).not.toContain('patient 01.tif');
    expect(scrubbedUnquoted).toContain('Loaded redacted://');
    expect(scrubbedUnquoted).toContain(' cleanly.');

    // STDIO transport: 4 MiB (configurable) line cap + sanitized JSON parse errors + resilience
    const input = new PassThrough();
    const output = new PassThrough();
    const outChunks: string[] = [];
    output.on('data', (c: Buffer) => outChunks.push(c.toString('utf8')));

    const stdioHandle = startMcpStdioServer({
      server,
      input,
      output,
      maxLineBytes: 512,
    });

    // 1. Oversized line rejected with INVALID_REQUEST without hanging subsequent messages
    input.write(`${'a'.repeat(1024)}\n`);
    // 2. Malformed JSON containing a local path -> sanitized PARSE_ERROR
    input.write('{"bad": /Users/alice/My Scans/secret 01.tif}\n');
    // 3. Valid ping still succeeds after errors
    input.write(`${JSON.stringify({ jsonrpc: '2.0', id: 99, method: 'ping' })}\n`);
    input.end();
    await stdioHandle.closed;

    const lines = outChunks
      .join('')
      .trim()
      .split('\n')
      .map((l) => JSON.parse(l) as { id: unknown; error?: { code: number; message: string }; result?: unknown });
    expect(lines.length).toBe(3);
    expect(lines[0]!.error?.message).toContain('exceeds maximum line size');
    expect(lines[1]!.error?.code).toBe(-32700);
    expect(lines[1]!.error?.message).not.toContain('My Scans');
    expect(lines[2]!.id).toBe(99);
    expect(lines[2]!.result).toBeDefined();

    // Audit logger size cap & symlink rejection
    const cappedAudit = new McpAuditLogger(makeTempDir('px-w1-auditcap-'), { maxBytes: 350 });
    cappedAudit.record({
      tool: 'ping',
      args: {},
      privacyTier: 'metrics_only_redaction',
      pixelBlockEmitted: false,
      outcome: 'ok',
    });
    expect(() =>
      cappedAudit.record({
        tool: 'ping_second_overflow_entry',
        args: {},
        privacyTier: 'metrics_only_redaction',
        pixelBlockEmitted: false,
        outcome: 'ok',
      }),
    ).toThrow(/AUDIT_LOG_SIZE_LIMIT/);
  });

  it('D4B-12: isolates per-invocation metrologyQc across concurrent V2 tool calls', async () => {
    const homeDir = makeTempDir('px-w1-conc-');
    const wsDir = makeTempDir('px-w1-conc-ws-');
    const server = new PixelogyMcpServer({
      pixelogyHomeDir: homeDir,
      workspaceRoot: wsDir,
      privacyTier: 'metrics_only_redaction',
    });

    // Inject two distinct assets with completely different calibrations & bit depths
    const planeA = new Uint16Array(16 * 16).fill(1000);
    planeA[8 * 16 + 8] = 40000;
    const planeB = new Uint16Array(16 * 16).fill(50);
    planeB[8 * 16 + 8] = 255;

    server.state.assets.set('asset_calibrated_16bit', {
      assetId: 'asset_calibrated_16bit',
      uri: path.join(wsDir, 'a.tif'),
      format: 'tiff',
      modality: 'fluorescence_2d',
      sha256: '1'.repeat(64),
      width: 16,
      height: 16,
      depthZ: 1,
      timepointsT: 1,
      channels: ['GFP'],
      bitDepth: 16,
      dtype: 'uint16',
      detectorCeiling: 65535,
      pixelSizeUm: 0.325,
      calibrationSource: 'embedded_metadata',
      planes: [planeA],
      metadata: {},
    });

    server.state.assets.set('asset_uncalibrated_8bit', {
      assetId: 'asset_uncalibrated_8bit',
      uri: path.join(wsDir, 'b.tif'),
      format: 'png',
      modality: 'fluorescence_2d',
      sha256: '2'.repeat(64),
      width: 16,
      height: 16,
      depthZ: 1,
      timepointsT: 1,
      channels: ['Gray'],
      bitDepth: 8,
      dtype: 'uint8',
      detectorCeiling: 255,
      pixelSizeUm: null,
      calibrationSource: 'uncalibrated',
      planes: [planeB],
      metadata: {},
    });

    // Dispatch many concurrent V2 tool invocations interleaved across both assets
    const promises = Array.from({ length: 8 }, (_, i) => {
      const useA = i % 2 === 0;
      const assetId = useA ? 'asset_calibrated_16bit' : 'asset_uncalibrated_8bit';
      return server
        .handleMessage({
          jsonrpc: '2.0',
          id: i + 1,
          method: 'tools/call',
          params: {
            name: 'pixelogy_vesselness',
            arguments: { assetId },
          },
        })
        .then((resp) => ({ useA, resp }));
    });

    const results = await Promise.all(promises);
    for (const { useA, resp } of results) {
      const res = resp!.result as {
        isError?: boolean;
        structuredContent: {
          metrologyQc: {
            calibrationStatus: string;
            umPerPx: number | null;
            bitDepth: number;
          };
        };
      };
      expect(res.isError).toBeUndefined();
      if (useA) {
        expect(res.structuredContent.metrologyQc.calibrationStatus).toBe('measured');
        expect(res.structuredContent.metrologyQc.umPerPx).toBe(0.325);
        expect(res.structuredContent.metrologyQc.bitDepth).toBe(16);
      } else {
        expect(res.structuredContent.metrologyQc.calibrationStatus).toBe('uncalibrated');
        expect(res.structuredContent.metrologyQc.umPerPx).toBeNull();
        expect(res.structuredContent.metrologyQc.bitDepth).toBe(8);
      }
    }
  });
});
