import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { PassThrough } from 'node:stream';
import { afterEach, describe, expect, it } from 'vitest';
import {
  GRANDPLAN_MCP_TOOL_NAMES,
  PixelogyMcpServer,
  V2_MCP_TOOL_NAMES,
  V3_MCP_TOOL_NAMES,
  startMcpStdioServer,
} from '../src/index.js';

const EXPECTED_V1_TOOLS = [
  'sniff_format',
  'inspect_image',
  'list_fixtures',
  'load_fixture',
  'get_provenance',
  'get_privacy_policy',
  'get_biosuite_status',
  'render_preview_png',
  'set_display_lut',
  'toggle_hilo',
  'set_cvd_mode',
  'detect_lanes',
  'quantify_bands',
  'calibrate_mw',
  'normalize_blot',
  'compute_colocalization',
  'detect_puncta',
  'segment_cells',
  'compute_spatial_metrics',
  'quantify_assay',
  'run_reviewer2_audit',
  'generate_methods_text',
  'compose_figure',
  'export_figure_package',
  'apply_recipe',
  'transpile_recipe',
  'push_proposed_overlay',
  'handoff_sigcurve',
  'handoff_flowcyto',
  'match_pstash_gel',
] as const;

const EXPECTED_TOOLS = [
  ...EXPECTED_V1_TOOLS,
  ...V2_MCP_TOOL_NAMES,
  ...V3_MCP_TOOL_NAMES,
  ...GRANDPLAN_MCP_TOOL_NAMES,
] as const;

const tempDirs: string[] = [];

function makeTempHome(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'pixelogy-mcp-test-'));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

describe('@pixelogy/mcp-server tools registration, HITL guards & STDIO roundtrip', () => {
  it('registers all annotated MCP tools (>= 27) with inputSchema, outputSchema & MCP hints', () => {
    const server = new PixelogyMcpServer({ pixelogyHomeDir: makeTempHome() });
    const tools = server.listTools();

    expect(tools.length).toBeGreaterThanOrEqual(27);
    expect(tools.length).toBe(EXPECTED_TOOLS.length);

    const names = new Set(tools.map((t) => t.name));
    for (const expectedName of EXPECTED_TOOLS) {
      expect(names.has(expectedName)).toBe(true);
    }

    for (const tool of tools) {
      expect(tool.inputSchema.type).toBe('object');
      expect(tool.outputSchema.type).toBe('object');
      expect(typeof tool.annotations.readOnlyHint).toBe('boolean');
      expect(typeof tool.annotations.idempotentHint).toBe('boolean');
      expect(tool.annotations.destructiveHint).toBe(false);
      expect(typeof tool.annotations.openWorldHint).toBe('boolean');
    }
  });

  it('completes full STDIO JSON-RPC 2.0 roundtrip including initialize, tools/call & resources/read', async () => {
    const homeDir = makeTempHome();
    const input = new PassThrough();
    const output = new PassThrough();
    const chunks: string[] = [];
    output.on('data', (chunk: Buffer) => chunks.push(chunk.toString('utf8')));

    const handle = startMcpStdioServer({ pixelogyHomeDir: homeDir, input, output });

    const messages = [
      { jsonrpc: '2.0', id: 1, method: 'initialize', params: { protocolVersion: '2025-06-18' } },
      { jsonrpc: '2.0', method: 'notifications/initialized' },
      { jsonrpc: '2.0', id: 2, method: 'ping' },
      { jsonrpc: '2.0', id: 3, method: 'tools/list' },
      { jsonrpc: '2.0', id: 4, method: 'tools/call', params: { name: 'list_fixtures', arguments: {} } },
      { jsonrpc: '2.0', id: 5, method: 'resources/list' },
      { jsonrpc: '2.0', id: 6, method: 'resources/templates/list' },
      { jsonrpc: '2.0', id: 7, method: 'resources/read', params: { uri: 'bioimg://workspace/active' } },
      { jsonrpc: '2.0', id: 8, method: 'unknown/method' },
    ];

    for (const msg of messages) {
      input.write(`${JSON.stringify(msg)}\n`);
    }
    input.write('{not-valid-json\n');
    input.end();

    await handle.closed;

    const lines = chunks
      .join('')
      .split(/\r?\n/)
      .filter((l) => l.trim().length > 0)
      .map((l) => JSON.parse(l) as Record<string, unknown>);

    // 8 requests + 1 parse error (notification produces no response)
    expect(lines.length).toBe(9);
    expect((lines[0]!.result as { serverInfo: { name: string } }).serverInfo.name).toBe(
      '@pixelogy/mcp-server',
    );
    expect(lines[1]!.id).toBe(2);
    expect(((lines[2]!.result as { tools: unknown[] }).tools).length).toBe(EXPECTED_TOOLS.length);

    const listFixturesRes = lines[3]!.result as {
      structuredContent: { count: number };
    };
    expect(listFixturesRes.structuredContent.count).toBe(5);

    const resList = lines[4]!.result as { resources: Array<{ uri: string }> };
    expect(resList.resources.some((r) => r.uri === 'bioimg://workspace/active')).toBe(true);

    const tmplList = lines[5]!.result as { resourceTemplates: Array<{ uriTemplate: string }> };
    expect(tmplList.resourceTemplates.length).toBeGreaterThanOrEqual(6);

    const wsRead = lines[6]!.result as { contents: Array<{ uri: string; text: string }> };
    expect(wsRead.contents[0]!.uri).toBe('bioimg://workspace/active');
    expect(JSON.parse(wsRead.contents[0]!.text).schema_version).toBe('bioimg-workspace-v1');

    expect((lines[7]!.error as { code: number }).code).toBe(-32601);
    expect((lines[8]!.error as { code: number }).code).toBe(-32700);
  });

  it('enforces HITL safeguards: locked DisplayGroup contrast, proposed-only overlays & non-waivable Reviewer #2 flags', async () => {
    const homeDir = makeTempHome();
    const server = new PixelogyMcpServer({
      pixelogyHomeDir: homeDir,
      privacyTier: 'open_local_default',
    });
    const blotLoaded = await server.handleMessage({
      jsonrpc: '2.0',
      id: 0,
      method: 'tools/call',
      params: { name: 'load_fixture', arguments: { fixtureId: 'western_blot_dilution_v1' } },
    });
    const blotAssetId = (
      blotLoaded!.result as { structuredContent: { assetId: string } }
    ).structuredContent.assetId;

    // 1. Attempting to mutate locked DisplayGroup contrast returns status: "proposed"
    const lockedRes = await server.handleMessage({
      jsonrpc: '2.0',
      id: 1,
      method: 'tools/call',
      params: {
        name: 'set_display_lut',
        arguments: {
          displayGroupId: 'default_comparison_group',
          lut: 'viridis',
          min: 100,
          max: 12000,
        },
      },
    });
    const lockedStruct = (lockedRes!.result as { structuredContent: Record<string, unknown> })
      .structuredContent;
    expect(lockedStruct.status).toBe('proposed');
    expect(lockedStruct.requiresHumanSignOff).toBe(true);
    expect(lockedStruct.lockedContrastPreserved).toBe(true);
    // Original locked min/max untouched
    expect(
      server.state.displayGroups.get('default_comparison_group')!.channel_settings.chemi_pAKT!.max,
    ).toBe(45000);

    // 2. push_proposed_overlay forces status: "proposed" even if caller sends "accepted"
    const ovlRes = await server.handleMessage({
      jsonrpc: '2.0',
      id: 2,
      method: 'tools/call',
      params: {
        name: 'push_proposed_overlay',
        arguments: {
          assetId: blotAssetId,
          kind: 'blot_lane',
          label: 'AI Lane 1',
          status: 'accepted',
          geometryPx: { x: 10, y: 0, width: 24, height: 128 },
        },
      },
    });
    const ovlStruct = (ovlRes!.result as { structuredContent: Record<string, unknown> })
      .structuredContent;
    expect(ovlStruct.status).toBe('proposed');
    expect(ovlStruct.requiresHumanSignOff).toBe(true);

    // 3. Reviewer #2 waiver attempt by AI is blocked with HUMAN_SIGNOFF_REQUIRED
    const waiveRes = await server.handleMessage({
      jsonrpc: '2.0',
      id: 3,
      method: 'tools/call',
      params: {
        name: 'run_reviewer2_audit',
        arguments: { journalProfile: 'jbc', waiveRuleIds: ['INT-001'] },
      },
    });
    const waiveResult = waiveRes!.result as {
      isError: boolean;
      structuredContent: Record<string, unknown>;
    };
    expect(waiveResult.isError).toBe(true);
    expect(waiveResult.structuredContent.error).toBe('HUMAN_SIGNOFF_REQUIRED');
  });

  it('executes blot, microscopy, spatial, assay, figure, recipe transpiler & BioSuite handoff tools end-to-end', async () => {
    const homeDir = makeTempHome();
    const server = new PixelogyMcpServer({
      pixelogyHomeDir: homeDir,
      privacyTier: 'open_local_default',
    });

    const callTool = async (name: string, args: Record<string, unknown> = {}) => {
      const resp = await server.handleMessage({
        jsonrpc: '2.0',
        id: name,
        method: 'tools/call',
        params: { name, arguments: args },
      });
      return resp!.result as {
        isError?: boolean;
        content: Array<{ type: string; data?: string; mimeType?: string; text?: string }>;
        structuredContent: Record<string, unknown>;
      };
    };

    // Explicitly load starter fixture (no silent demo preload)
    const blotLoad = await callTool('load_fixture', { fixtureId: 'western_blot_dilution_v1' });
    const blotId = String(blotLoad.structuredContent.assetId);

    // Sniff Bio-Rad .scn vs TIFF
    const bioradSniff = await callTool('sniff_format', {
      headerBase64: Buffer.from('Generated by Image Lab 6.1 binary data').toString('base64'),
      filenameHint: 'blot.scn',
    });
    expect(bioradSniff.structuredContent.format).toBe('biorad_scn');
    expect(bioradSniff.structuredContent.requiresExternalBridge).toBe(true);

    // Render preview PNG (valid PNG magic bytes)
    const preview = await callTool('render_preview_png', { assetId: blotId, maxDim: 512, lut: 'viridis' });
    expect(preview.isError).toBeUndefined();
    const imgBlock = preview.content.find((c) => c.type === 'image');
    expect(imgBlock?.mimeType).toBe('image/png');
    const pngBuf = Buffer.from(imgBlock!.data!, 'base64');
    expect(pngBuf.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]))).toBe(true);

    // Blot workflow
    const lanes = await callTool('detect_lanes', { assetId: blotId, expectedLaneCount: 8 });
    expect(lanes.structuredContent.laneCount).toBe(8);
    const bands = await callTool('quantify_bands', { assetId: blotId, expectedLaneCount: 8 });
    expect((bands.structuredContent.bandCount as number)).toBeGreaterThan(0);
    expect(bands.structuredContent.anySaturated).toBe(true);

    const mw = await callTool('calibrate_mw', {
      ladderPositionsPx: [20, 36, 52, 72, 96],
      ladderValues: [250, 150, 75, 50, 25],
      unit: 'kDa',
      queryPositionsPx: [48],
    });
    expect((mw.structuredContent.rSquared as number)).toBeGreaterThan(0.95);

    const norm = await callTool('normalize_blot', {
      targetSignals: [10000, 20000, 40000],
      normalizerSignals: [5000, 5050, 4950],
      method: 'total_protein',
    });
    expect((norm.structuredContent.normalizedLanes as unknown[]).length).toBe(3);

    // Confocal colocalization & puncta & segmentation
    const confocalLoad = await callTool('load_fixture', { fixtureId: 'confocal_4ch_3d_v1' });
    const confocalId = String(confocalLoad.structuredContent.assetId);
    const coloc = await callTool('compute_colocalization', { assetId: confocalId, channelAIndex: 1, channelBIndex: 2 });
    expect((coloc.structuredContent.pearsonR as number)).toBeGreaterThan(0.7);
    const puncta = await callTool('detect_puncta', { assetId: confocalId, channelIndex: 1, snrThreshold: 2.5 });
    expect((puncta.structuredContent.punctaCount as number)).toBeGreaterThan(0);
    const cells = await callTool('segment_cells', { assetId: confocalId, nuclearChannelIndex: 0 });
    expect((cells.structuredContent.cellCount as number)).toBeGreaterThanOrEqual(8);

    // Multiplex spatial + FlowCyto handoff
    const mpxLoad = await callTool('load_fixture', { fixtureId: 'multiplex_12plex_roi_v1' });
    const mpxId = String(mpxLoad.structuredContent.assetId);
    const spatial = await callTool('compute_spatial_metrics', { assetId: mpxId, radiiUm: [5, 10, 15] });
    expect((spatial.structuredContent.cellCount as number)).toBeGreaterThan(10);
    const fcHandoff = await callTool('handoff_flowcyto', { assetId: mpxId, studyTitle: 'Tonsil 12-plex' });
    expect((fcHandoff.structuredContent.handoff as { protocol: string }).protocol).toBe(
      'flowcyto-handoff-v1',
    );

    // Assays
    const assayLoad = await callTool('load_fixture', { fixtureId: 'assays_colony_wound_v1' });
    const assayId = String(assayLoad.structuredContent.assetId);
    const colony = await callTool('quantify_assay', { assetId: assayId, assayType: 'colony', seededCells: 100 });
    expect((colony.structuredContent.colonyCount as number)).toBeGreaterThan(5);

    // Figures & PLOS S1 source data
    const fig = await callTool('compose_figure', {
      title: 'Figure 1',
      journalPreset: 'plos',
      assetIds: [blotId],
      excludedLaneIndices: [8],
    });
    expect((fig.structuredContent.panels as Array<{ label: string }>)[0]!.label).toBe('A');
    const pkg = await callTool('export_figure_package', {
      figureId: fig.structuredContent.figureId as string,
      format: 'tiff_lzw_8bit',
    });
    expect(
      (pkg.structuredContent.packageFiles as Array<{ filename: string }>).some(
        (f) => f.filename === 'S1_raw_images.pdf',
      ),
    ).toBe(true);

    // Recipe apply & transpile
    const sampleRecipe = {
      schemaVersion: 'bioimg-recipe-v1',
      recipeId: 'rcp_test_01',
      name: 'Blot QC',
      createdAt: '2026-12-18T00:00:00Z',
      engineVersion: '0.1.0',
      steps: [
        { stepId: 's1', op: 'preprocess.subtractBackground', params: { radiusPx: 50 } },
        { stepId: 's2', op: 'quant.colocalization', params: {} },
      ],
    };
    const applied = await callTool('apply_recipe', { assetId: confocalId, recipe: sampleRecipe });
    expect(applied.structuredContent.stepCount).toBe(2);
    const py = await callTool('transpile_recipe', { recipe: sampleRecipe, target: 'python' });
    expect(String(py.structuredContent.code)).toContain('tifffile.imread');
    const ijm = await callTool('transpile_recipe', { recipe: sampleRecipe, target: 'ijm' });
    expect(String(ijm.structuredContent.code)).toContain('setBatchMode(true)');

    // SigCurve handoff (valid N=3 vs pseudoreplicated N=1)
    const sigOk = await callTool('handoff_sigcurve', {
      studyTitle: 'pAKT Activation',
      yTitle: 'Fold Change',
      replicates: [
        { donor: 'D1', condition: 'Vehicle', value: 1.0 },
        { donor: 'D2', condition: 'Vehicle', value: 1.05 },
        { donor: 'D1', condition: 'Drug', value: 2.4 },
        { donor: 'D2', condition: 'Drug', value: 2.7 },
      ],
    });
    expect(sigOk.isError).toBeUndefined();
    expect(typeof sigOk.structuredContent.z1UrlHash).toBe('string');

    const sigPseudo = await callTool('handoff_sigcurve', {
      studyTitle: 'Bad Pseudorep',
      yTitle: 'Intensity',
      replicates: [
        { donor: 'OnlyOneMouse', condition: 'Ctrl', value: 1.0 },
        { donor: 'OnlyOneMouse', condition: 'Drug', value: 2.0 },
      ],
    });
    expect(sigPseudo.isError).toBe(true);
    expect(String(sigPseudo.structuredContent.message)).toContain('PSEUDOREPLICATION_BLOCKER');

    // pStash gel match
    const pstash = await callTool('match_pstash_gel', {
      handoff: {
        protocol: 'pstash-gel-ladder-v1',
        sourceApp: 'pStash',
        sourceVersion: '1.2.0',
        handoffId: 'psg_1',
        sentAt: '2026-12-18T12:00:00Z',
        studyTitle: 'Digest Check',
        gelConditions: { matrix: 'agarose', percentage: 1.0, buffer: 'TAE', stain: 'SYBR_Safe' },
        ladder: {
          presetId: 'NEB_1kb_Plus',
          name: 'NEB 1 kb Plus',
          laneIndex: 1,
          bandsBp: [10000, 3000, 1000, 500],
          brightReferenceBandsBp: [3000, 1000],
        },
        lanes: [
          { laneIndex: 1, role: 'ladder', label: 'Ladder' },
          { laneIndex: 2, role: 'restriction_digest', label: 'Clone 1', expectedFragmentsBp: [4680, 720] },
          { laneIndex: 3, role: 'restriction_digest', label: 'Partial', expectedFragmentsBp: [4680, 720] },
          { laneIndex: 4, role: 'uncut_control', label: 'Uncut', topology: 'supercoiled_circular', expectedTotalSizeBp: 5400 },
          { laneIndex: 5, role: 'negative_control', label: 'NTC', expectedFragmentsBp: [] },
        ],
      },
      observedBandBpByLane: {
        '1': [10000, 3000, 1000, 500],
        '2': [4700, 715],
        '3': [5420, 4690, 710],
        '4': [3400],
        '5': [750],
      },
    });
    const verdicts = pstash.structuredContent.laneVerdicts as Array<{ status: string }>;
    expect(verdicts.map((v) => v.status)).toEqual([
      'LADDER_ANCHOR',
      'MATCH_OK',
      'Likely Partial Digest',
      'SUPERCOILED_SHIFT_EXPECTED',
      'NTC_CONTAMINATION',
    ]);

    // Verify metadata-only audit trail written to ~/.pixelogy/mcp-audit.jsonl without raw pixel data
    const auditPath = path.join(homeDir, 'mcp-audit.jsonl');
    expect(fs.existsSync(auditPath)).toBe(true);
    const auditRaw = fs.readFileSync(auditPath, 'utf8');
    expect(auditRaw).not.toContain('iVBORw0KGgo'); // never logs base64 PNG pixels
    if (process.platform !== 'win32') {
      expect(fs.statSync(auditPath).mode & 0o077).toBe(0);
    }
  });
});
