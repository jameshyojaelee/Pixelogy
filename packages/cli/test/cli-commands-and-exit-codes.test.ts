import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { startMcpHttpServer, type HttpMcpServerHandle } from '../../mcp-server/src/index.js';
import { EXIT_CODES, runCli } from '../src/index.js';

const tempDirs: string[] = [];
const httpHandles: HttpMcpServerHandle[] = [];

function makeTempDir(prefix = 'pixelogy-cli-test-'): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

function buildValidWorkspace(overrides?: Record<string, unknown>): Record<string, unknown> {
  const sha = 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855';
  const blake = 'af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262';
  return {
    schema_version: 'bioimg-workspace-v1',
    workspace_id: 'ws_test_001',
    name: 'Western Blot Validation',
    created_utc: '2026-12-18T12:00:00Z',
    privacy_tier: 'open_local_default',
    software: { name: 'Pixelogy', version: '0.1.0' },
    raw_assets: [
      {
        asset_id: 'asset_1',
        uri: 'file:///data/blot.tif',
        modality: 'western_blot',
        hash_mode: 'full_file_sha256',
        sha256: sha,
        blake3: blake,
        file_bytes: 65536,
        dimensions: { T: 1, C: 1, Z: 1, Y: 100, X: 100 },
        dtype: 'uint16',
        effective_bit_depth: 16,
        detector_ceiling: 65535,
        pixel_calibration: { physical_size_x: 85, physical_size_y: 85, unit: 'um' },
        raw_histogram_summary: {
          Ch0: {
            min: 400,
            p01: 450,
            median: 900,
            p99: 38000,
            max: 42000,
            saturated_pixels: 0,
            zero_pixels: 0,
          },
        },
      },
    ],
    replicate_hierarchy: [
      {
        experiment_id: 'exp1',
        biological_replicate_id: 'donor_1',
        technical_replicate_id: 'lane_1',
        condition: 'Vehicle',
      },
      {
        experiment_id: 'exp1',
        biological_replicate_id: 'donor_2',
        technical_replicate_id: 'lane_2',
        condition: 'Drug',
      },
    ],
    quant_dag: {
      schemaVersion: 'bioimg-recipe-v1',
      recipeId: 'rcp_blot_01',
      name: 'Blot Pipeline',
      createdAt: '2026-12-18T12:00:00Z',
      engineVersion: '0.1.0',
      steps: [
        { stepId: 's1', op: 'preprocess.subtractBackground', params: { radiusPx: 50 } },
        { stepId: 's2', op: 'blot.detectLanes', params: {} },
      ],
    },
    display_dag: {
      display_groups: [
        {
          group_id: 'grp_1',
          locked_contrast: true,
          channel_settings: {
            Ch0: { min: 400, max: 45000, gamma: 1.0, invert: false, lut: 'grays_inverted', visible: true },
          },
        },
      ],
      nodes: [],
    },
    overlays: [],
    figures: [],
    audit_log: [],
    ...(overrides ?? {}),
  };
}

afterEach(async () => {
  while (httpHandles.length > 0) {
    await httpHandles.pop()!.close();
  }
  while (tempDirs.length > 0) {
    fs.rmSync(tempDirs.pop()!, { recursive: true, force: true });
  }
});

describe('@pixelogy/cli deterministic exit codes (0/2/3/4/5) and subcommands', () => {
  it('verifies exit code 0 on sniff, fixtures list/inspect, recipe run/transpile, mcp & clean audit', async () => {
    const dir = makeTempDir();

    // Minimal valid little-endian TIFF header
    const tiffPath = path.join(dir, 'sample.tif');
    const tiffBuf = Buffer.alloc(16);
    tiffBuf.write('II', 0, 'ascii');
    tiffBuf.writeUInt16LE(42, 2);
    tiffBuf.writeUInt32LE(8, 4);
    tiffBuf.writeUInt16LE(0, 8);
    fs.writeFileSync(tiffPath, tiffBuf);

    const sniffRes = await runCli(['sniff', tiffPath, '--json'], { cwd: dir });
    expect(sniffRes.exitCode).toBe(EXIT_CODES.OK);
    const parsedSniff = JSON.parse(sniffRes.stdoutText) as { ok: boolean; data: { format: string } };
    expect(parsedSniff.ok).toBe(true);
    expect(parsedSniff.data.format).toBe('tiff');

    // fixtures list & inspect
    const listRes = await runCli(['fixtures', 'list', '--json'], { cwd: dir });
    expect(listRes.exitCode).toBe(EXIT_CODES.OK);
    expect((listRes.envelope.data as { count: number }).count).toBe(5);

    const inspectRes = await runCli(['fixtures', 'inspect', 'western_blot_dilution_v1', '--json'], {
      cwd: dir,
    });
    expect(inspectRes.exitCode).toBe(EXIT_CODES.OK);
    expect((inspectRes.envelope.data as { sha256: string }).sha256).toMatch(/^[0-9a-f]{64}$/);

    // clean workspace audit -> exit 0
    const wsPath = path.join(dir, 'clean.pixelogy.json');
    fs.writeFileSync(wsPath, JSON.stringify(buildValidWorkspace(), null, 2));
    const auditOk = await runCli(['audit', wsPath, '--json'], { cwd: dir });
    expect(auditOk.exitCode).toBe(EXIT_CODES.OK);

    // recipe run + transpile (python & ijm)
    const recipePath = path.join(dir, 'pipeline.recipe.json');
    fs.writeFileSync(
      recipePath,
      JSON.stringify({
        schemaVersion: 'bioimg-recipe-v1',
        recipeId: 'rcp_cli_test',
        name: 'CLI Test Recipe',
        createdAt: '2026-12-18T12:00:00Z',
        engineVersion: '0.1.0',
        steps: [
          { stepId: 's1', op: 'preprocess.subtractBackground', params: { radiusPx: 40 } },
          { stepId: 's2', op: 'blot.detectLanes', params: {} },
        ],
      }),
    );

    const runRes = await runCli(['recipe', 'run', recipePath, '--json'], { cwd: dir });
    expect(runRes.exitCode).toBe(EXIT_CODES.OK);

    const pyOutPath = path.join(dir, 'exported.py');
    const transpilePy = await runCli(
      ['recipe', 'transpile', recipePath, '--target', 'python', '--out', pyOutPath, '--json'],
      { cwd: dir },
    );
    expect(transpilePy.exitCode).toBe(EXIT_CODES.OK);
    expect(fs.readFileSync(pyOutPath, 'utf8')).toContain('skimage');

    const transpileIjm = await runCli(
      ['recipe', 'transpile', recipePath, '--target', 'ijm', '--json'],
      { cwd: dir },
    );
    expect(transpileIjm.exitCode).toBe(EXIT_CODES.OK);
    expect((transpileIjm.envelope.data as { code: string }).code).toContain('setBatchMode(true)');

    // mcp command flag validation & starter delegation
    const mcpRes = await runCli(
      ['mcp', 'http', '--port', '47851', '--privacy', 'airgapped', '--json'],
      {
        cwd: dir,
        mcpStarter: async (params) => ({ started: true, details: params }),
      },
    );
    expect(mcpRes.exitCode).toBe(EXIT_CODES.OK);
    expect((mcpRes.envelope.data as { privacyTier: string }).privacyTier).toBe(
      'airgapped_local_only',
    );
  });

  it('returns exit code 2 on usage / schema / firewall errors', async () => {
    const dir = makeTempDir();

    expect((await runCli(['unknown-cmd', '--json'], { cwd: dir })).exitCode).toBe(
      EXIT_CODES.USAGE_OR_SCHEMA,
    );
    expect((await runCli(['sniff', '--json'], { cwd: dir })).exitCode).toBe(
      EXIT_CODES.USAGE_OR_SCHEMA,
    );
    expect((await runCli(['fixtures', 'inspect', 'nonexistent', '--json'], { cwd: dir })).exitCode).toBe(
      EXIT_CODES.USAGE_OR_SCHEMA,
    );

    // Invalid workspace schema (Display->Quant firewall violation)
    const badWsPath = path.join(dir, 'bad-firewall.pixelogy.json');
    const badWs = buildValidWorkspace({
      display_dag: {
        display_groups: [],
        nodes: [
          {
            node_id: 'disp_lut_1',
            domain: 'display',
            op: 'display.set_lut',
            inputs: ['asset_1'],
            params: {},
          },
        ],
      },
      quant_dag: {
        schemaVersion: 'bioimg-recipe-v1',
        recipeId: 'rcp_bad',
        name: 'Bad Firewall',
        createdAt: '2026-12-18T12:00:00Z',
        engineVersion: '0.1.0',
        steps: [{ stepId: 'q1', op: 'blot.quantifyBands', inputs: ['disp_lut_1'], params: {} }],
      },
    });
    fs.writeFileSync(badWsPath, JSON.stringify(badWs));
    const firewallRes = await runCli(['audit', badWsPath, '--json'], { cwd: dir });
    expect(firewallRes.exitCode).toBe(EXIT_CODES.USAGE_OR_SCHEMA);
    expect(firewallRes.envelope.error?.message).toContain('Firewall violation');
  });

  it('returns exit code 3 on missing files, corrupted JSON, or unrecognized binary formats', async () => {
    const dir = makeTempDir();

    expect((await runCli(['sniff', path.join(dir, 'missing.tif'), '--json'], { cwd: dir })).exitCode).toBe(
      EXIT_CODES.FORMAT_OR_IO,
    );

    const garbagePath = path.join(dir, 'garbage.bin');
    fs.writeFileSync(garbagePath, Buffer.from([0xde, 0xad, 0xbe, 0xef, 0x01, 0x02]));
    expect((await runCli(['sniff', garbagePath, '--json'], { cwd: dir })).exitCode).toBe(
      EXIT_CODES.FORMAT_OR_IO,
    );

    const corruptJsonPath = path.join(dir, 'corrupt.pixelogy.json');
    fs.writeFileSync(corruptJsonPath, '{not json');
    expect((await runCli(['audit', corruptJsonPath, '--json'], { cwd: dir })).exitCode).toBe(
      EXIT_CODES.FORMAT_OR_IO,
    );
  });

  it('returns exit code 4 on Reviewer #2 saturation / pseudoreplication blockers and allows --allow-flagged override', async () => {
    const dir = makeTempDir();

    // Workspace with both INT-001 saturation (>0.5%) AND INT-010 pseudoreplication (3 rows, 1 donor)
    const flaggedWsPath = path.join(dir, 'flagged.pixelogy.json');
    const ws = buildValidWorkspace({
      raw_assets: [
        {
          ...(buildValidWorkspace().raw_assets as Record<string, unknown>[])[0],
          raw_histogram_summary: {
            Ch0: {
              min: 400,
              p01: 450,
              median: 1200,
              p99: 65535,
              max: 65535,
              saturated_pixels: 350, // 3.5% > 0.5% threshold
              zero_pixels: 0,
            },
          },
        },
      ],
      replicate_hierarchy: [
        { experiment_id: 'e1', biological_replicate_id: 'mouse_1', technical_replicate_id: 'cell_1', condition: 'Ctrl' },
        { experiment_id: 'e1', biological_replicate_id: 'mouse_1', technical_replicate_id: 'cell_2', condition: 'Ctrl' },
        { experiment_id: 'e1', biological_replicate_id: 'mouse_1', technical_replicate_id: 'cell_3', condition: 'Drug' },
      ],
    });
    fs.writeFileSync(flaggedWsPath, JSON.stringify(ws));

    // Without --allow-flagged -> exit 4
    const blocked = await runCli(['audit', flaggedWsPath, '--json'], { cwd: dir });
    expect(blocked.exitCode).toBe(EXIT_CODES.INTEGRITY_BLOCKER);
    expect(blocked.envelope.ok).toBe(false);
    const findings = (
      blocked.envelope.data as { verdict: { findings: Array<{ rule_id: string }> } }
    ).verdict.findings;
    expect(findings.some((f) => f.rule_id === 'INT-001')).toBe(true);
    expect(findings.some((f) => f.rule_id === 'INT-010')).toBe(true);

    // With --allow-flagged -> exit 0 with explicit override flag in provenance
    const overridden = await runCli(['audit', flaggedWsPath, '--allow-flagged', '--json'], {
      cwd: dir,
    });
    expect(overridden.exitCode).toBe(EXIT_CODES.OK);
    expect(
      (overridden.envelope.data as { integrityBlockedOverridden: boolean })
        .integrityBlockedOverridden,
    ).toBe(true);

    // recipe run saturation check -> exit 4 without --allow-flagged, exit 0 with --allow-flagged
    const satRecipePath = path.join(dir, 'sat-check.recipe.json');
    fs.writeFileSync(
      satRecipePath,
      JSON.stringify({
        schemaVersion: 'bioimg-recipe-v1',
        recipeId: 'rcp_sat_gate',
        name: 'Strict Saturation Gate',
        createdAt: '2026-12-18T12:00:00Z',
        engineVersion: '0.1.0',
        steps: [
          {
            stepId: 's1',
            op: 'audit.checkSaturation',
            params: { maxClippedFraction: 0.0001 },
          },
        ],
      }),
    );
    const satBlocked = await runCli(
      ['recipe', 'run', satRecipePath, '--fixture', 'western_blot_dilution_v1', '--json'],
      { cwd: dir },
    );
    expect(satBlocked.exitCode).toBe(EXIT_CODES.INTEGRITY_BLOCKER);

    const satOverridden = await runCli(
      [
        'recipe',
        'run',
        satRecipePath,
        '--fixture',
        'western_blot_dilution_v1',
        '--allow-flagged',
        '--json',
      ],
      { cwd: dir },
    );
    expect(satOverridden.exitCode).toBe(EXIT_CODES.OK);
  });

  it('returns exit code 5 when :47851 bridge is unavailable and exit 0 when live bridge is running', async () => {
    const home = makeTempDir('pixelogy-bridge-home-');
    const pixelogyHome = path.join(home, '.pixelogy');

    // Offline bridge -> exit 5 on sync status, recipe run --sync, and doctor --strict-bridge
    const offlineSync = await runCli(['sync', 'status', '--json'], {
      homeDir: home,
      pixelogyHomeDir: pixelogyHome,
    });
    expect(offlineSync.exitCode).toBe(EXIT_CODES.BRIDGE_UNAVAILABLE);

    const rcpPath = path.join(home, 'sync.recipe.json');
    fs.writeFileSync(
      rcpPath,
      JSON.stringify({
        schemaVersion: 'bioimg-recipe-v1',
        recipeId: 'rcp_sync',
        name: 'Sync Recipe',
        createdAt: '2026-12-18T12:00:00Z',
        engineVersion: '0.1.0',
        steps: [{ stepId: 's1', op: 'blot.detectLanes', params: {} }],
      }),
    );
    const offlineRecipeSync = await runCli(['recipe', 'run', rcpPath, '--sync', '--json'], {
      cwd: home,
      homeDir: home,
      pixelogyHomeDir: pixelogyHome,
    });
    expect(offlineRecipeSync.exitCode).toBe(EXIT_CODES.BRIDGE_UNAVAILABLE);

    const offlineDoctorStrict = await runCli(['doctor', '--strict-bridge', '--json'], {
      homeDir: home,
      pixelogyHomeDir: pixelogyHome,
      doctorDeps: {
        probeBinary: (name) => ({
          name,
          installed: name === 'claude' || name === 'bioformats2raw',
          path: `/usr/local/bin/${name}`,
          version: '1.0.0',
        }),
      },
    });
    expect(offlineDoctorStrict.exitCode).toBe(EXIT_CODES.BRIDGE_UNAVAILABLE);

    // Start real Streamable HTTP MCP server bound to 127.0.0.1 ephemeral port writing desktop-runtime.json
    const handle = await startMcpHttpServer({ pixelogyHomeDir: pixelogyHome, port: 0 });
    httpHandles.push(handle);

    const onlineSync = await runCli(['sync', 'status', '--json'], {
      homeDir: home,
      pixelogyHomeDir: pixelogyHome,
    });
    expect(onlineSync.exitCode).toBe(EXIT_CODES.OK);
    expect((onlineSync.envelope.data as { reachable: boolean }).reachable).toBe(true);

    const onlineDoctor = await runCli(['doctor', '--strict-bridge', '--json'], {
      homeDir: home,
      pixelogyHomeDir: pixelogyHome,
      doctorDeps: {
        probeBinary: (name) => ({
          name,
          installed: name === 'claude' || name === 'ollama' || name === 'bioformats2raw',
          path: `/usr/local/bin/${name}`,
          version: '2.0.0',
        }),
      },
    });
    expect(onlineDoctor.exitCode).toBe(EXIT_CODES.OK);
    const docData = onlineDoctor.envelope.data as {
      bridge: { reachable: boolean };
      bioformats2raw: { installed: boolean };
      personalAiClis: Record<string, { installed: boolean }>;
    };
    expect(docData.bridge.reachable).toBe(true);
    expect(docData.bioformats2raw.installed).toBe(true);
    expect(docData.personalAiClis.claude!.installed).toBe(true);
    expect(docData.personalAiClis.ollama!.installed).toBe(true);
  });

  it('rejects unknown flags, missing flag values, invalid --journal/--port, insecure doctor permissions, and honors recipe run --input', async () => {
    const dir = makeTempDir('pixelogy-cli-reg-');
    const home = makeTempDir('pixelogy-cli-reg-home-');
    const pixelogyHome = path.join(home, '.pixelogy');

    // 1. Unknown flag typos fail fast with exit 2 instead of silently mutating files
    expect(
      (await runCli(['install-agent', '--dryrun', '--json'], { cwd: dir, homeDir: home })).exitCode,
    ).toBe(EXIT_CODES.USAGE_OR_SCHEMA);
    expect(
      (await runCli(['doctor', '--strict', '--json'], { cwd: dir, homeDir: home })).exitCode,
    ).toBe(EXIT_CODES.USAGE_OR_SCHEMA);

    // 2. Missing values for value flags fail with exit 2
    expect(
      (await runCli(['install-agent', '--host', '--json'], { cwd: dir, homeDir: home })).exitCode,
    ).toBe(EXIT_CODES.USAGE_OR_SCHEMA);
    expect(
      (await runCli(['mcp', 'http', '--privacy', '--port', '47851', '--json'], { cwd: dir }))
        .exitCode,
    ).toBe(EXIT_CODES.USAGE_OR_SCHEMA);

    // 3. Invalid --journal and non-numeric --port fail with exit 2
    const wsPath = path.join(dir, 'ws.pixelogy.json');
    fs.writeFileSync(wsPath, JSON.stringify(buildValidWorkspace()));
    expect(
      (await runCli(['audit', wsPath, '--journal', 'bogus', '--json'], { cwd: dir })).exitCode,
    ).toBe(EXIT_CODES.USAGE_OR_SCHEMA);
    expect(
      (await runCli(['mcp', 'http', '--port', '47851abc', '--json'], { cwd: dir })).exitCode,
    ).toBe(EXIT_CODES.USAGE_OR_SCHEMA);

    // 4. --airgapped / --metrics-only and explicit =true / =false boolean parsing work on `mcp` & `install-agent`
    const mcpAirgap = await runCli(['mcp', 'stdio', '--airgapped', '--json'], {
      cwd: dir,
      mcpStarter: async (params) => ({ started: true, details: params }),
    });
    expect(mcpAirgap.exitCode).toBe(EXIT_CODES.OK);
    expect((mcpAirgap.envelope.data as { privacyTier: string }).privacyTier).toBe(
      'airgapped_local_only',
    );

    const mcpAirgapEqTrue = await runCli(['mcp', 'stdio', '--airgapped=true', '--json=true'], {
      cwd: dir,
      mcpStarter: async (params) => ({ started: true, details: params }),
    });
    expect(mcpAirgapEqTrue.exitCode).toBe(EXIT_CODES.OK);
    expect((mcpAirgapEqTrue.envelope.data as { privacyTier: string }).privacyTier).toBe(
      'airgapped_local_only',
    );

    const mcpAirgapEqFalse = await runCli(['mcp', 'stdio', '--airgapped=false', '--json'], {
      cwd: dir,
      mcpStarter: async (params) => ({ started: true, details: params }),
    });
    expect(mcpAirgapEqFalse.exitCode).toBe(EXIT_CODES.OK);
    expect((mcpAirgapEqFalse.envelope.data as { privacyTier: string }).privacyTier).toBe(
      'open_local_default',
    );

    const badBoolFlag = await runCli(['mcp', 'stdio', '--airgapped=maybe', '--json'], { cwd: dir });
    expect(badBoolFlag.exitCode).toBe(EXIT_CODES.USAGE_OR_SCHEMA);

    // 5. doctor exits non-zero (4) when mcp-token has insecure 0644 permissions on POSIX
    if (process.platform !== 'win32') {
      fs.mkdirSync(pixelogyHome, { recursive: true });
      const tokPath = path.join(pixelogyHome, 'mcp-token');
      fs.writeFileSync(tokPath, 'a'.repeat(64));
      fs.chmodSync(tokPath, 0o644);
      const insecureDoctor = await runCli(['doctor', '--json'], {
        homeDir: home,
        pixelogyHomeDir: pixelogyHome,
        doctorDeps: {
          probeBinary: (name) => ({ name, installed: false, path: null, version: null }),
        },
      });
      expect(insecureDoctor.exitCode).toBe(EXIT_CODES.INTEGRITY_BLOCKER);
    }

    // 6. recipe run --input decodes real 16-bit TIFF pixels, fails cleanly on corrupt header-only TIFF,
    //    and triggers SATURATION_BLOCKER (exit 4) when real pixels hit 65535
    const writeGrayscale16Tiff = (filePath: string, width: number, height: number, pixels: Uint16Array) => {
      const numEntries = 9;
      const ifdOffset = 8;
      const pixelOffset = ifdOffset + 2 + numEntries * 12 + 4;
      const buf = Buffer.alloc(pixelOffset + pixels.length * 2);
      buf.write('II', 0, 'ascii');
      buf.writeUInt16LE(42, 2);
      buf.writeUInt32LE(ifdOffset, 4);
      let pos = ifdOffset;
      buf.writeUInt16LE(numEntries, pos);
      pos += 2;
      const writeEntry = (tag: number, type: number, count: number, value: number) => {
        buf.writeUInt16LE(tag, pos);
        buf.writeUInt16LE(type, pos + 2);
        buf.writeUInt32LE(count, pos + 4);
        if (type === 3 && count === 1) buf.writeUInt16LE(value, pos + 8);
        else buf.writeUInt32LE(value, pos + 8);
        pos += 12;
      };
      writeEntry(256, 4, 1, width);
      writeEntry(257, 4, 1, height);
      writeEntry(258, 3, 1, 16);
      writeEntry(259, 3, 1, 1);
      writeEntry(262, 3, 1, 1);
      writeEntry(273, 4, 1, pixelOffset);
      writeEntry(277, 3, 1, 1);
      writeEntry(278, 4, 1, height);
      writeEntry(279, 4, 1, pixels.length * 2);
      buf.writeUInt32LE(0, pos);
      for (let i = 0; i < pixels.length; i += 1) buf.writeUInt16LE(pixels[i]!, pixelOffset + i * 2);
      fs.writeFileSync(filePath, buf);
    };

    const tiffPath = path.join(dir, 'real-blot.tif');
    const cleanPixels = new Uint16Array(16 * 16).fill(2500);
    writeGrayscale16Tiff(tiffPath, 16, 16, cleanPixels);

    const rcpPath = path.join(dir, 'run-input.recipe.json');
    fs.writeFileSync(
      rcpPath,
      JSON.stringify({
        schemaVersion: 'bioimg-recipe-v1',
        recipeId: 'rcp_input_test',
        name: 'Input Test',
        createdAt: '2026-12-18T12:00:00Z',
        engineVersion: '0.1.0',
        steps: [
          { stepId: 's0', op: 'audit.checkSaturation', params: { maxClippedFraction: 0.005 } },
          { stepId: 's1', op: 'blot.detectLanes', params: {} },
        ],
      }),
    );

    const runInput = await runCli(['recipe', 'run', rcpPath, '--input', tiffPath, '--json'], {
      cwd: dir,
    });
    expect(runInput.exitCode).toBe(EXIT_CODES.OK);
    expect((runInput.envelope.data as { assetId: string }).assetId).toMatch(/^img_/);

    // Saturated 16-bit TIFF (65535 pixels > 0.5%) triggers SATURATION_BLOCKER (exit 4)
    const satTiffPath = path.join(dir, 'sat-blot.tif');
    const satPixels = new Uint16Array(16 * 16).fill(1000);
    for (let i = 0; i < 20; i += 1) satPixels[i] = 65535;
    writeGrayscale16Tiff(satTiffPath, 16, 16, satPixels);
    const runSat = await runCli(['recipe', 'run', rcpPath, '--input', satTiffPath, '--json'], {
      cwd: dir,
    });
    expect(runSat.exitCode).toBe(EXIT_CODES.INTEGRITY_BLOCKER);

    // Corrupt header-only TIFF fails cleanly with exit 3 (never fabricates PRNG noise)
    const corruptTiffPath = path.join(dir, 'corrupt-blot.tif');
    const corruptBuf = Buffer.alloc(32);
    corruptBuf.write('II', 0, 'ascii');
    corruptBuf.writeUInt16LE(42, 2);
    corruptBuf.writeUInt32LE(8, 4);
    fs.writeFileSync(corruptTiffPath, corruptBuf);
    const runCorrupt = await runCli(
      ['recipe', 'run', rcpPath, '--input', corruptTiffPath, '--json'],
      { cwd: dir },
    );
    expect(runCorrupt.exitCode).toBe(EXIT_CODES.FORMAT_OR_IO);

    // Conflicting --input + --fixture -> exit 2
    const conflictRun = await runCli(
      ['recipe', 'run', rcpPath, '--input', tiffPath, '--fixture', 'dna_gel_digest_v1', '--json'],
      { cwd: dir },
    );
    expect(conflictRun.exitCode).toBe(EXIT_CODES.USAGE_OR_SCHEMA);

    // 7. Validate flags before --version, and allow negative numeric flag values like --min-ncc -0.5
    const badVersion = await runCli(['--version', '--bogus-flag', '--json'], { cwd: dir });
    expect(badVersion.exitCode).toBe(EXIT_CODES.USAGE_OR_SCHEMA);

    const negMinNcc = await runCli(
      ['scan-manuscript', tiffPath, '--min-ncc', '-0.5', '--json'],
      { cwd: dir },
    );
    expect(negMinNcc.exitCode).toBe(EXIT_CODES.USAGE_OR_SCHEMA);
    expect(negMinNcc.envelope.error?.code).toBe('INVALID_MIN_NCC');
  });

  it('recipe run fails non-zero on unsupported ops, honors expectedLanes, and executes segment.watershed', async () => {
    const dir = makeTempDir();

    // 1. Unsupported/unimplemented recipe step MUST fail non-zero (never silent ok: true!)
    const unsupportedPath = path.join(dir, 'unsupported.recipe.json');
    fs.writeFileSync(
      unsupportedPath,
      JSON.stringify({
        schemaVersion: 'bioimg-recipe-v1',
        recipeId: 'rcp_unsupported',
        name: 'Unsupported Step Test',
        createdAt: '2026-12-23T00:00:00Z',
        engineVersion: '0.2.0',
        steps: [{ stepId: 's1', op: 'segment.objects3d', params: {} }],
      }),
    );
    const badRes = await runCli(['recipe', 'run', unsupportedPath, '--json'], { cwd: dir });
    expect(badRes.exitCode).toBe(EXIT_CODES.USAGE_OR_SCHEMA);
    expect(badRes.envelope.error?.code).toBe('UNSUPPORTED_RECIPE_STEP');

    // 2. blot.detectLanes honors explicit `expectedLanes: 1` (never silently ignores it and returns 8!)
    const oneLanePath = path.join(dir, 'one-lane.recipe.json');
    fs.writeFileSync(
      oneLanePath,
      JSON.stringify({
        schemaVersion: 'bioimg-recipe-v1',
        recipeId: 'rcp_one_lane',
        name: 'Single Lane Honor Test',
        createdAt: '2026-12-23T00:00:00Z',
        engineVersion: '0.2.0',
        steps: [{ stepId: 's1', op: 'blot.detectLanes', params: { expectedLanes: 1 } }],
      }),
    );
    const oneLaneRes = await runCli(['recipe', 'run', oneLanePath, '--json'], { cwd: dir });
    expect(oneLaneRes.exitCode).toBe(EXIT_CODES.OK);
    const oneLaneSteps = (oneLaneRes.envelope.data as { executedSteps: Array<{ laneCount: number }> })
      .executedSteps;
    expect(oneLaneSteps[0]!.laneCount).toBe(1);

    // 3. segment.watershed executes real WASM nuclear watershed and returns cellCount + labelsSha256
    const segPath = path.join(dir, 'watershed.recipe.json');
    fs.writeFileSync(
      segPath,
      JSON.stringify({
        schemaVersion: 'bioimg-recipe-v1',
        recipeId: 'rcp_watershed',
        name: 'Watershed Exec Test',
        createdAt: '2026-12-23T00:00:00Z',
        engineVersion: '0.2.0',
        steps: [{ stepId: 's1', op: 'segment.watershed', params: { minAreaPx: 8 } }],
      }),
    );
    const segRes = await runCli(
      ['recipe', 'run', segPath, '--fixture', 'confocal_4ch_3d_v1', '--json'],
      { cwd: dir },
    );
    expect(segRes.exitCode).toBe(EXIT_CODES.OK);
    const segStep = (
      segRes.envelope.data as { executedSteps: Array<{ cellCount: number; labelsSha256: string }> }
    ).executedSteps[0]!;
    expect(segStep.cellCount).toBeGreaterThanOrEqual(8);
    expect(segStep.labelsSha256).toMatch(/^[0-9a-f]{64}$/);

    // 4. --version and --help reflect dynamic package.json version (never stale 0.2.0)
    const pkgJson = JSON.parse(
      fs.readFileSync(new URL('../package.json', import.meta.url), 'utf8'),
    ) as { version: string };
    const verRes = await runCli(['--version', '--json'], { cwd: dir });
    expect(verRes.exitCode).toBe(EXIT_CODES.OK);
    expect((verRes.envelope.data as { version: string }).version).toBe(pkgJson.version);
    const helpRes = await runCli(['--help'], { cwd: dir });
    expect(helpRes.exitCode).toBe(EXIT_CODES.OK);
    expect(helpRes.stdoutText).toContain(`(v${pkgJson.version})`);
    expect(helpRes.stdoutText).not.toContain('(v0.2.0)');
  });
});
