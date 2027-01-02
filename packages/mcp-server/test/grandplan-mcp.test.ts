/**
 * Comprehensive Vitest unit & MCP protocol test suite for Track 9B Grand Plan tools:
 *  - Exact tool count verification (`58 -> 88` tools, 30 new strictly Zod-validated tools, zero duplicates)
 *  - Closed inputSchema / outputSchema validation across all 30 new tools
 *  - Closed-loop Pilot -> QC -> Approve -> Batch Scientific Agent (`PilotQcWorkflow`):
 *      * Refuses batch execution BEFORE human approval token is supplied (both direct & via QuantDAG)
 *      * Refuses approval before Pilot QC runs
 *      * Executes full QuantDAG -> Forensics/Reviewer #2 -> Verified Package after valid HMAC approval token
 *      * Enforces strict Air-Gapped VLM policy (blocks remote endpoints & pixel egress; allows loopback metadata)
 *  - Smart-Microscopy Live Watch-Folder & Hardware Feedback Bridge (`Micro-Manager` / `Pycro-Manager`):
 *      * Detects focus drift, photobleaching slope, detector saturation spikes, and rare events accurately
 *      * Blocks non-loopback hardware feedback endpoints unconditionally
 *  - Air-gapped policy pixel egress hard-block (`PRIVACY_PIXEL_REDACTED`) across ALL 30 new tools
 *  - End-to-end execution & outputSchema parity for AI/Proofreading, Rigor/Integrity, Physics/Scale, and Commercial Killers
 */

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  GRANDPLAN_MCP_TOOL_NAMES,
  PixelogyMcpServer,
  V2_MCP_TOOL_NAMES,
  V3_MCP_TOOL_NAMES,
  validateStructuredOutputAgainstSchema,
} from '../src/index.js';

const tempDirs: string[] = [];

function makeTempDir(prefix: string): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tempDirs.length > 0) {
    fs.rmSync(tempDirs.pop()!, { recursive: true, force: true });
  }
});

async function callMcpTool(
  server: PixelogyMcpServer,
  name: string,
  args: Record<string, unknown>,
  contextOverrides?: Parameters<PixelogyMcpServer['handleMessage']>[1],
): Promise<{
  isError?: boolean;
  content: Array<{ type: string; text?: string; data?: string }>;
  structuredContent: Record<string, unknown>;
}> {
  const resp = await server.handleMessage(
    {
      jsonrpc: '2.0',
      id: `gp-${name}-${Math.random().toString(36).slice(2, 8)}`,
      method: 'tools/call',
      params: { name, arguments: args },
    },
    contextOverrides,
  );
  return resp!.result as {
    isError?: boolean;
    content: Array<{ type: string; text?: string; data?: string }>;
    structuredContent: Record<string, unknown>;
  };
}

/** Generate a synthetic 2D frame with configurable sharpness (checker/edge contrast) & saturation. */
function makeSyntheticFrame(
  width: number,
  height: number,
  opts: { contrast: number; base: number; saturateCount?: number },
): number[] {
  const out = new Array<number>(width * height).fill(opts.base);
  for (let y = 2; y < height - 2; y += 1) {
    for (let x = 2; x < width - 2; x += 1) {
      const wave = ((x >> 1) + (y >> 1)) % 2 === 0 ? opts.contrast : -opts.contrast;
      out[y * width + x] = Math.max(0, Math.min(65535, Math.round(opts.base + wave)));
    }
  }
  const satCount = opts.saturateCount ?? 0;
  for (let i = 0; i < Math.min(satCount, out.length); i += 1) {
    out[i] = 65535;
  }
  return out;
}

describe('@pixelogy/mcp-server Track 9B Grand Plan MCP tools (58 -> 88)', () => {
  it('registers exact expected tool count (88 total: 30 V1 + 21 V2 + 7 V3 + 30 Grand Plan) with zero duplicates and strict schemas', () => {
    const server = new PixelogyMcpServer({ pixelogyHomeDir: makeTempDir('gp-reg-') });
    const tools = server.listTools();

    expect(GRANDPLAN_MCP_TOOL_NAMES).toHaveLength(30);
    const expectedTotal = 30 + V2_MCP_TOOL_NAMES.length + V3_MCP_TOOL_NAMES.length + GRANDPLAN_MCP_TOOL_NAMES.length;
    expect(expectedTotal).toBe(88);
    expect(tools).toHaveLength(expectedTotal);

    // Zero duplicate names across entire registry
    const uniqueNames = new Set(tools.map((t) => t.name));
    expect(uniqueNames.size).toBe(tools.length);

    const byName = new Map(tools.map((t) => [t.name, t]));
    for (const gpName of GRANDPLAN_MCP_TOOL_NAMES) {
      const desc = byName.get(gpName);
      expect(desc, `Missing Grand Plan tool: ${gpName}`).toBeDefined();
      expect(desc!.title.length).toBeGreaterThan(3);
      expect(desc!.description.length).toBeGreaterThan(20);
      expect(desc!.inputSchema.type).toBe('object');
      expect(desc!.inputSchema.additionalProperties).toBe(false);
      expect(desc!.outputSchema.type).toBe('object');
      expect(desc!.outputSchema.additionalProperties).toBe(false);
      expect(desc!.annotations.destructiveHint).toBe(false);
      expect(desc!.annotations.openWorldHint).toBe(false);
    }
  });

  it('rejects unknown arguments with UNKNOWN_ARGUMENT and validates Zod contracts on new tools', async () => {
    const server = new PixelogyMcpServer({ pixelogyHomeDir: makeTempDir('gp-zod-') });

    const unknownArgRes = await callMcpTool(server, 'pilot_workflow_start', {
      cohortName: 'test_cohort',
      bogusArg: 123,
    });
    expect(unknownArgRes.isError).toBe(true);
    expect(unknownArgRes.structuredContent.code).toBe('UNKNOWN_ARGUMENT');

    const missingReqRes = await callMcpTool(server, 'audit_assay_sensitivity_mde', {
      nPerGroup: 3,
    });
    expect(missingReqRes.isError).toBe(true);
    expect(missingReqRes.structuredContent.code).toBe('INVALID_TOOL_ARGUMENTS');
  });

  it('closed-loop Pilot -> QC -> Approve -> Batch workflow refuses batch execution BEFORE explicit human approval token is supplied', async () => {
    const home = makeTempDir('gp-pilot-home-');
    const ws = makeTempDir('gp-pilot-ws-');
    const server = new PixelogyMcpServer({
      pixelogyHomeDir: home,
      workspaceRoot: ws,
      privacyTier: 'airgapped_local_only',
    });

    // Load 2 deterministic synthetic fixtures as cohort assets
    const load1 = await callMcpTool(server, 'load_fixture', {
      fixtureId: 'confocal_4ch_3d_v1',
    });
    expect(load1.isError).toBeUndefined();
    const asset1 = String(load1.structuredContent.assetId);

    // 1. Start workflow (inspect_cohort -> run_3fov_pilot) with loopback-only metadata VLM
    const startRes = await callMcpTool(server, 'pilot_workflow_start', {
      cohortName: 'confocal_drug_screen_v1',
      assetIds: [asset1],
      vlmAssist: {
        enabled: true,
        endpoint: 'http://127.0.0.1:11434/api/generate',
        modelName: 'qwen2.5-vl-local',
        includePixels: false,
      },
    });
    expect(startRes.isError).toBeUndefined();
    expect(startRes.structuredContent.stage).toBe('run_3fov_pilot');
    expect(startRes.structuredContent.humanApprovalRequiredBeforeBatch).toBe(true);
    expect((startRes.structuredContent.vlmResolution as { mode: string }).mode).toBe(
      'loopback_local_metadata_only',
    );
    const workflowId = String(startRes.structuredContent.workflowId);

    // 2. Attempting to approve BEFORE pilot_workflow_qc MUST FAIL
    const prematureApprove = await callMcpTool(server, 'pilot_workflow_approve', {
      workflowId,
      approverId: 'dr_scientist',
      approvalToken: '00000000000000000000000000000000',
    });
    expect(prematureApprove.isError).toBe(true);
    expect(prematureApprove.structuredContent.code).toBe('PILOT_QC_REQUIRED_BEFORE_APPROVAL');
    expect(prematureApprove.structuredContent.executed).toBe(false);

    // 3. Attempting to run QuantDAG bound to unapproved workflow BEFORE QC MUST FAIL
    const prematureDag = await callMcpTool(server, 'run_quantdag_pipeline', {
      pipelineName: 'full_batch_quant',
      pilotWorkflowId: workflowId,
      nodes: [{ nodeId: 'n1', op: 'measure_intensity', dependsOn: [] }],
    });
    expect(prematureDag.isError).toBe(true);
    expect(prematureDag.structuredContent.code).toBe('PILOT_QC_REQUIRED_BEFORE_APPROVAL');
    expect(prematureDag.structuredContent.executed).toBe(false);

    // 4. Run evaluate_pilot_qc -> propose_tuning_or_fewshot -> await_human_approval
    const qcRes = await callMcpTool(server, 'pilot_workflow_qc', {
      workflowId,
    });
    expect(qcRes.isError).toBeUndefined();
    expect(qcRes.structuredContent.stage).toBe('await_human_approval');
    expect(qcRes.structuredContent.humanApprovalRequired).toBe(true);
    const checks = qcRes.structuredContent.qcChecks as Array<{ axis: string }>;
    expect(checks.map((c) => c.axis)).toEqual([
      'size_shape_outlier_rate',
      'blank_well_fp_rate',
      'intensity_bimodality',
      'focus_sharpness',
      'saturation_fraction',
    ]);
    const approvalToken = String(qcRes.structuredContent.issuedApprovalToken);
    expect(approvalToken).toMatch(/^[0-9a-f]{32}$/);

    // 5. Refuses batch execution without approvalToken
    const noTokenApprove = await callMcpTool(server, 'pilot_workflow_approve', {
      workflowId,
      approverId: 'dr_scientist',
    });
    expect(noTokenApprove.isError).toBe(true);
    expect(noTokenApprove.structuredContent.code).toBe('HUMAN_APPROVAL_REQUIRED');
    expect(noTokenApprove.structuredContent.executed).toBe(false);

    // 6. Refuses batch execution with forged/wrong approvalToken
    const badTokenApprove = await callMcpTool(server, 'pilot_workflow_approve', {
      workflowId,
      approverId: 'dr_scientist',
      approvalToken: 'deadbeefdeadbeefdeadbeefdeadbeef',
    });
    expect(badTokenApprove.isError).toBe(true);
    expect(badTokenApprove.structuredContent.code).toBe('HUMAN_APPROVAL_REQUIRED');
    expect(badTokenApprove.structuredContent.executed).toBe(false);

    // 7. Refuses QuantDAG bound to workflow still awaiting human approval
    const blockedDag = await callMcpTool(server, 'run_quantdag_pipeline', {
      pipelineName: 'full_batch_quant',
      pilotWorkflowId: workflowId,
      nodes: [{ nodeId: 'n1', op: 'measure_intensity', dependsOn: [] }],
    });
    expect(blockedDag.isError).toBe(true);
    expect(blockedDag.structuredContent.code).toBe('HUMAN_APPROVAL_REQUIRED');
    expect(blockedDag.structuredContent.executed).toBe(false);

    // 8. Supplying the valid human approvalToken executes full QuantDAG -> Forensics/Reviewer #2 -> Verified Package
    const okApprove = await callMcpTool(server, 'pilot_workflow_approve', {
      workflowId,
      approverId: 'dr_scientist',
      approvalToken,
      notes: 'Pilot QC verified by scientist; cleared for cohort batch.',
    });
    expect(okApprove.isError).toBeUndefined();
    expect(okApprove.structuredContent.approved).toBe(true);
    expect(okApprove.structuredContent.executed).toBe(true);
    expect(okApprove.structuredContent.stage).toBe('completed');

    const pkg = okApprove.structuredContent.verifiedPackage as Record<string, unknown>;
    expect(pkg).toBeTruthy();
    expect(String(pkg.packageSha256)).toMatch(/^[0-9a-f]{64}$/);
    expect(pkg.approvedBy).toBe('dr_scientist');

    // 9. Check pilot_workflow_status reflects complete state machine trace
    const statusRes = await callMcpTool(server, 'pilot_workflow_status', { workflowId });
    expect(statusRes.isError).toBeUndefined();
    const stages = (statusRes.structuredContent.stageHistory as Array<{ stage: string }>).map(
      (s) => s.stage,
    );
    expect(stages).toEqual([
      'inspect_cohort',
      'run_3fov_pilot',
      'evaluate_pilot_qc',
      'propose_tuning_or_fewshot',
      'await_human_approval',
      'execute_full_quantdag',
      'run_forensics_and_reviewer2',
      'assemble_verified_package',
      'completed',
    ]);

    // 10. Now QuantDAG bound to this approved workflow SUCCEEDS!
    const okDag = await callMcpTool(server, 'run_quantdag_pipeline', {
      pipelineName: 'full_batch_quant',
      pilotWorkflowId: workflowId,
      assetIds: [asset1],
      nodes: [
        { nodeId: 'n_bg', op: 'rolling_ball_bg', dependsOn: [] },
        { nodeId: 'n_seg', op: 'gradient_flow_seg', dependsOn: ['n_bg'] },
        { nodeId: 'n_quant', op: 'summarize_replicates', dependsOn: ['n_seg'] },
      ],
    });
    expect(okDag.isError).toBeUndefined();
    expect(okDag.structuredContent.executed).toBe(true);
    expect(okDag.structuredContent.executionOrder).toEqual(['n_bg', 'n_seg', 'n_quant']);
  });

  it('enforces strict Air-Gapped VLM & pixel egress blocks across ALL 30 Grand Plan tools', async () => {
    const home = makeTempDir('gp-airgap-home-');
    const server = new PixelogyMcpServer({
      pixelogyHomeDir: home,
      privacyTier: 'airgapped_local_only',
    });

    // 1. Air-gapped blocks remote (non-loopback) VLM endpoint on pilot_workflow_start
    const remoteVlm = await callMcpTool(server, 'pilot_workflow_start', {
      cohortName: 'remote_vlm_test',
      syntheticPilotFovs: [
        {
          fovId: 'fov_1',
          objectCount: 20,
          sizeShapeOutlierRate: 0.05,
          blankWellFpRate: 0.0,
          intensityBimodality: 0.72,
          focusSharpness: 0.15,
          saturationFraction: 0.0,
          meanIntensity: 12000,
        },
      ],
      vlmAssist: {
        enabled: true,
        endpoint: 'https://api.openai.com/v1/chat/completions',
        includePixels: false,
      },
    });
    expect(remoteVlm.isError).toBe(true);
    expect(remoteVlm.structuredContent.code).toBe('PRIVACY_AIRGAP_EXTERNAL_URL_BLOCKED');

    // 2. Air-gapped blocks pixel egress in VLM even for loopback when caller is not verified local vision host
    const pixelVlm = await callMcpTool(server, 'pilot_workflow_start', {
      cohortName: 'pixel_vlm_test',
      syntheticPilotFovs: [
        {
          fovId: 'fov_1',
          objectCount: 20,
          sizeShapeOutlierRate: 0.05,
          blankWellFpRate: 0.0,
          intensityBimodality: 0.72,
          focusSharpness: 0.15,
          saturationFraction: 0.0,
          meanIntensity: 12000,
        },
      ],
      vlmAssist: {
        enabled: true,
        endpoint: 'http://127.0.0.1:11434/api/generate',
        includePixels: true,
      },
    });
    expect(pixelVlm.isError).toBe(true);
    expect(pixelVlm.structuredContent.code).toBe('PRIVACY_PIXEL_REDACTED');

    // 3. Minimal valid arguments map for EVERY SINGLE ONE of the 30 Grand Plan tools + includePreviewPng: true
    // MUST return PRIVACY_PIXEL_REDACTED with zero `type: "image"` blocks under airgapped_local_only!
    const minimalArgsByTool: Record<string, Record<string, unknown>> = {
      pilot_workflow_start: { cohortName: 'c1' },
      pilot_workflow_qc: { workflowId: 'w1' },
      pilot_workflow_approve: { workflowId: 'w1', approverId: 'u1' },
      pilot_workflow_status: { workflowId: 'w1' },
      segment_gradient_flows: { assetId: 'a1' },
      adapt_model_from_mask: {
        assetId: 'a1',
        modelId: 'm1',
        baselineMask: [0, 1, 1, 0],
        correctedMask: [0, 1, 1, 1],
        width: 2,
        height: 2,
      },
      propose_prompts_by_example: {
        assetId: 'a1',
        exampleBox: { x: 0, y: 0, width: 4, height: 4 },
      },
      get_uncertainty_triage_queue: {},
      submit_triage_decision: { instanceId: 'i1', action: 'accept', reviewerId: 'r1' },
      blind_study: {
        studyName: 's1',
        samples: [
          { sampleId: 's1', condition: 'ctrl' },
          { sampleId: 's2', condition: 'drug' },
        ],
      },
      unblind_study: { studyId: 'st1', unblindKey: 'a'.repeat(32) },
      pick_objective_representative: {
        fovs: [
          { fovId: 'f1', group: 'ctrl', features: { area: 10 } },
          { fovId: 'f2', group: 'ctrl', features: { area: 12 } },
        ],
      },
      verify_figure_receipt: {},
      export_reviewer_sandbox: { sandboxTitle: 'sb1' },
      run_replicate_superplot_stats: {
        metricName: 'intensity',
        unit: 'a.u.',
        observations: [
          { group: 'ctrl', replicateId: 'r1', value: 10 },
          { group: 'ctrl', replicateId: 'r2', value: 11 },
        ],
      },
      audit_assay_sensitivity_mde: { nPerGroup: 4, baselineMean: 100, replicateSd: 10 },
      calibrate_beads_3d_psf: {
        profileX: [10, 100, 10],
        profileY: [10, 100, 10],
        profileZ: [10, 100, 10],
        umPerPxXY: 0.1,
        umPerPxZ: 0.2,
        wavelengthNm: 525,
        numericalAperture: 1.4,
      },
      audit_acquisition_qc: { assetId: 'a1' },
      stitch_mosaic_tiles: {
        tiles: [
          { tileId: 't1', gridRow: 0, gridCol: 0, widthPx: 100, heightPx: 100 },
          { tileId: 't2', gridRow: 0, gridCol: 1, widthPx: 100, heightPx: 100 },
        ],
        overlapFraction: 0.1,
      },
      run_quantdag_pipeline: {
        pipelineName: 'p1',
        nodes: [{ nodeId: 'n1', op: 'noop', dependsOn: [] }],
      },
      export_hpc_workflow: { workflowName: 'wf1', engine: 'slurm_sbatch' },
      extract_3d_surfaces_distances: {
        populationA: [{ id: 'a1', xUm: 0, yUm: 0, zUm: 0, radiusUm: 1 }],
        populationB: [{ id: 'b1', xUm: 3, yUm: 0, zUm: 0, radiusUm: 1 }],
      },
      trace_filaments_3d: {
        nodes: [
          { id: 1, parentId: -1, xUm: 0, yUm: 0, zUm: 0 },
          { id: 2, parentId: 1, xUm: 5, yUm: 0, zUm: 0 },
        ],
      },
      link_lineage_4d: {
        frames: [
          { t: 0, objects: [{ id: 'o1', xUm: 0, yUm: 0 }] },
          { t: 1, objects: [{ id: 'o2', xUm: 1, yUm: 0 }] },
        ],
        maxDisplacementUm: 5,
      },
      reassign_spatial_transcripts: {
        cells: [{ cellId: 'c1', xUm: 0, yUm: 0, radiusUm: 5 }],
        transcripts: [{ transcriptId: 't1', gene: 'GAPDH', xUm: 1, yUm: 1 }],
      },
      dearray_tma_slide: {
        rows: 2,
        cols: 2,
        cores: [{ coreId: 'k1', xPx: 10, yPx: 10, radiusPx: 5 }],
      },
      run_cell_painting_profile: {
        samples: [
          { sampleId: 's1', wellId: 'A1', treatment: 'DMSO', isControl: true, features: { f1: 1 } },
          { sampleId: 's2', wellId: 'A2', treatment: 'DrugA', isControl: false, features: { f1: 5 } },
        ],
      },
      quantify_qpi_dry_mass: { wavelengthNm: 532, umPerPx: 0.2, phaseRadians: [0.5, 0.6] },
      vault_search_and_dup_check: { action: 'search' },
      smart_microscopy_eval_frame: {
        sessionId: 'sm1',
        metrics: { sharpness: 0.2, meanIntensity: 1000, saturatedFraction: 0 },
      },
    };

    expect(Object.keys(minimalArgsByTool).sort()).toEqual([...GRANDPLAN_MCP_TOOL_NAMES].sort());

    for (const toolName of GRANDPLAN_MCP_TOOL_NAMES) {
      const res = await callMcpTool(server, toolName, {
        ...minimalArgsByTool[toolName]!,
        includePreviewPng: true,
      });
      expect(res.isError, `${toolName} should block pixel egress under airgapped`).toBe(true);
      expect(res.structuredContent.code, `${toolName} wrong error code`).toBe(
        'PRIVACY_PIXEL_REDACTED',
      );
      expect(res.content.some((c) => c.type === 'image')).toBe(false);
    }
  });

  it('smart-microscopy bridge accurately detects focus drift, photobleaching slope, saturation spikes & rare events while blocking external endpoints', async () => {
    const home = makeTempDir('gp-smart-home-');
    const ws = makeTempDir('gp-smart-ws-');
    const server = new PixelogyMcpServer({
      pixelogyHomeDir: home,
      workspaceRoot: ws,
      privacyTier: 'metrics_only_redaction',
    });

    const w = 24;
    const h = 24;
    // Frame 0: crisp sharp baseline, zero saturation, mean ~10000
    const f0Pixels = makeSyntheticFrame(w, h, { base: 10000, contrast: 5000, saturateCount: 0 });
    const f0 = await callMcpTool(server, 'smart_microscopy_eval_frame', {
      sessionId: 'mm_live_01',
      frameIndex: 0,
      width: w,
      height: h,
      detectorCeiling: 65535,
      pixels: f0Pixels,
      feedbackEndpoint: 'http://127.0.0.1:4827/pycro-manager/hook',
      currentExposureMs: 100,
      currentLaserPowerPct: 40,
    });
    expect(f0.isError).toBeUndefined();
    expect(f0.structuredContent.overallStatus).toBe('nominal');
    expect(f0.structuredContent.transport).toBe('loopback_only');
    expect(f0.structuredContent.alerts).toEqual([]);

    // Frame 1: severe focus drift (blurred low contrast) + detector saturation spike!
    const f1Pixels = makeSyntheticFrame(w, h, { base: 9200, contrast: 800, saturateCount: 40 });
    const f1 = await callMcpTool(server, 'smart_microscopy_eval_frame', {
      sessionId: 'mm_live_01',
      frameIndex: 1,
      width: w,
      height: h,
      detectorCeiling: 65535,
      pixels: f1Pixels,
      feedbackEndpoint: 'http://127.0.0.1:4827/pycro-manager/hook',
      currentExposureMs: 100,
      currentLaserPowerPct: 40,
    });
    expect(f1.isError).toBeUndefined();
    expect(f1.structuredContent.overallStatus).toBe('action_required');
    const f1Alerts = f1.structuredContent.alerts as Array<{
      kind: string;
      hardwareCommand: string;
    }>;
    const kinds = f1Alerts.map((a) => a.kind);
    expect(kinds).toContain('focus_drift');
    expect(kinds).toContain('saturation_spike');
    const cmds = f1Alerts.map((a) => a.hardwareCommand);
    expect(cmds).toContain('AUTOFOCUS_REACQUIRE_Z');
    expect(cmds).toContain('REDUCE_EXPOSURE_OR_GAIN');

    // Frame 2-4: steep photobleaching decay + rare event spike on frame 4
    await callMcpTool(server, 'smart_microscopy_eval_frame', {
      sessionId: 'mm_bleach_02',
      frameIndex: 0,
      metrics: { sharpness: 0.2, meanIntensity: 10000, saturatedFraction: 0, rareEventFeatureValue: 100 },
    });
    await callMcpTool(server, 'smart_microscopy_eval_frame', {
      sessionId: 'mm_bleach_02',
      frameIndex: 1,
      metrics: { sharpness: 0.2, meanIntensity: 8500, saturatedFraction: 0, rareEventFeatureValue: 102 },
    });
    await callMcpTool(server, 'smart_microscopy_eval_frame', {
      sessionId: 'mm_bleach_02',
      frameIndex: 2,
      metrics: { sharpness: 0.2, meanIntensity: 7000, saturatedFraction: 0, rareEventFeatureValue: 98 },
    });
    const fRare = await callMcpTool(server, 'smart_microscopy_eval_frame', {
      sessionId: 'mm_bleach_02',
      frameIndex: 3,
      metrics: {
        sharpness: 0.2,
        meanIntensity: 5500,
        saturatedFraction: 0,
        rareEventFeatureValue: 500,
        rareEventScore: 0.94,
      },
      stagePositionUm: { x: 120.5, y: 84.2, z: 12.0 },
    });
    expect(fRare.isError).toBeUndefined();
    const rareKinds = (fRare.structuredContent.alerts as Array<{ kind: string }>).map(
      (a) => a.kind,
    );
    expect(rareKinds).toContain('photobleaching_slope');
    expect(rareKinds).toContain('rare_event_detected');

    // External (non-loopback) feedbackEndpoint MUST be unconditionally blocked
    const extBlocked = await callMcpTool(server, 'smart_microscopy_eval_frame', {
      sessionId: 'mm_live_01',
      metrics: { sharpness: 0.2, meanIntensity: 5000, saturatedFraction: 0 },
      feedbackEndpoint: 'https://cloud.microscope-vendor.example/trigger',
    });
    expect(extBlocked.isError).toBe(true);
    expect(extBlocked.structuredContent.code).toBe('PRIVACY_AIRGAP_EXTERNAL_URL_BLOCKED');
  });

  it('executes AI/Proofreading, Rigor/Integrity, Physics/Scale & Commercial Killer tools end-to-end with outputSchema parity', async () => {
    const home = makeTempDir('gp-e2e-home-');
    const ws = makeTempDir('gp-e2e-ws-');
    const server = new PixelogyMcpServer({
      pixelogyHomeDir: home,
      workspaceRoot: ws,
      privacyTier: 'metrics_only_redaction',
    });
    const schemaByName = new Map(server.listTools().map((t) => [t.name, t.outputSchema]));

    const runChecked = async (name: string, args: Record<string, unknown>) => {
      const res = await callMcpTool(server, name, args);
      expect(res.isError, `${name} failed: ${JSON.stringify(res.structuredContent)}`).toBeUndefined();
      const errs = validateStructuredOutputAgainstSchema(
        res.structuredContent,
        schemaByName.get(name)! as unknown as Record<string, unknown>,
      );
      expect(errs, `outputSchema mismatch on ${name}: ${errs.join('; ')}`).toEqual([]);
      expect(res.content.some((c) => c.type === 'image')).toBe(false);
      return res.structuredContent;
    };

    const loadConf = await runChecked('load_fixture', { fixtureId: 'confocal_4ch_3d_v1' });
    const confId = String(loadConf.assetId);

    // AI & Active Proofreading
    const seg = await runChecked('segment_gradient_flows', { assetId: confId, channelIndex: 0 });
    expect(Number(seg.instanceCount)).toBeGreaterThan(0);
    expect(Number(seg.triageQueuedCount)).toBeGreaterThan(0);

    const queue = await runChecked('get_uncertainty_triage_queue', { assetId: confId, limit: 5 });
    const items = queue.items as Array<{ instanceId: string }>;
    expect(items.length).toBeGreaterThan(0);

    const dec = await runChecked('submit_triage_decision', {
      instanceId: items[0]!.instanceId,
      action: 'accept',
      reviewerId: 'annotator_1',
    });
    expect(dec.status).toBe('accepted');

    const adapt = await runChecked('adapt_model_from_mask', {
      assetId: confId,
      modelId: 'pixelogy-nuclei-2d-fluo',
      baselineMask: [0, 1, 1, 0, 0, 1, 0, 0, 0],
      correctedMask: [0, 1, 1, 0, 0, 1, 1, 0, 0],
      width: 3,
      height: 3,
    });
    expect(Number(adapt.adaptedDice)).toBeGreaterThanOrEqual(Number(adapt.baselineDice));

    const promptRes = await runChecked('propose_prompts_by_example', {
      assetId: confId,
      channelIndex: 0,
      exampleBox: { x: 12, y: 16, width: 12, height: 12 },
      minNccScore: 0.5,
    });
    expect(promptRes.status).toBe('proposed');
    expect(Number(promptRes.proposalCount)).toBeGreaterThan(0);

    // Rigor & Integrity
    const blinded = await runChecked('blind_study', {
      studyName: 'drug_vs_vehicle_2027',
      seed: 42,
      samples: [
        { sampleId: 'S1', condition: 'vehicle', replicateId: 'R1' },
        { sampleId: 'S2', condition: 'vehicle', replicateId: 'R2' },
        { sampleId: 'S3', condition: 'drug_10uM', replicateId: 'R1' },
        { sampleId: 'S4', condition: 'drug_10uM', replicateId: 'R2' },
      ],
    });
    expect(blinded.blindedCount).toBe(4);
    const unblind = await runChecked('unblind_study', {
      studyId: String(blinded.studyId),
      unblindKey: String(blinded.unblindKey),
    });
    expect(unblind.verified).toBe(true);
    expect((unblind.mapping as unknown[]).length).toBe(4);

    const rep = await runChecked('pick_objective_representative', {
      fovs: [
        { fovId: 'ctrl_1', group: 'ctrl', features: { intensity: 100, area: 50 } },
        { fovId: 'ctrl_2', group: 'ctrl', features: { intensity: 102, area: 51 } },
        { fovId: 'ctrl_3', group: 'ctrl', features: { intensity: 98, area: 49 } },
        { fovId: 'ctrl_outlier', group: 'ctrl', features: { intensity: 450, area: 200 } },
      ],
      nominatedFovByGroup: { ctrl: 'ctrl_outlier' },
      cherryPickZThreshold: 2.0,
    });
    expect(rep.anyCherryPickFlagged).toBe(true);

    const receipt = await runChecked('verify_figure_receipt', {
      expectedAssetSha256s: [String(loadConf.sha256)],
      requireLockedDisplayGroup: true,
    });
    expect(receipt.verified).toBe(true);

    const sandboxPath = path.join(ws, 'reviewer-sandbox.json');
    const sandbox = await runChecked('export_reviewer_sandbox', {
      sandboxTitle: 'Nature_Revision_Sandbox',
      includeBlindedStudyChecksums: true,
      writeOutputPath: sandboxPath,
    });
    expect(fs.existsSync(sandboxPath)).toBe(true);
    expect(String(sandbox.writtenPath)).toMatch(/^redacted:\/\//);

    const superplot = await runChecked('run_replicate_superplot_stats', {
      metricName: 'nuclear_translocation_ratio',
      unit: 'ratio',
      controlGroup: 'vehicle',
      observations: [
        { group: 'vehicle', replicateId: 'donor_1', value: 1.0 },
        { group: 'vehicle', replicateId: 'donor_1', value: 1.1 },
        { group: 'vehicle', replicateId: 'donor_2', value: 1.05 },
        { group: 'vehicle', replicateId: 'donor_3', value: 0.95 },
        { group: 'drug', replicateId: 'donor_1', value: 2.8 },
        { group: 'drug', replicateId: 'donor_2', value: 3.0 },
        { group: 'drug', replicateId: 'donor_3', value: 2.9 },
      ],
    });
    expect(superplot.unitOfReplication).toBe('biological_replicate');
    expect(superplot.pseudoreplicationDetected).toBe(false);
    const comps = superplot.pairwiseComparisons as Array<{ significantAtFdr: boolean }>;
    expect(comps[0]!.significantAtFdr).toBe(true);

    const mde = await runChecked('audit_assay_sensitivity_mde', {
      nPerGroup: 6,
      baselineMean: 100,
      replicateSd: 10,
      targetEffectDelta: 20,
    });
    expect(Number(mde.mdeCohenD)).toBeGreaterThan(0);
    expect(Number(mde.achievedPowerForTargetEffect)).toBeGreaterThan(0.8);

    // Physics & Scale
    const psf = await runChecked('calibrate_beads_3d_psf', {
      profileX: [10, 40, 180, 500, 180, 40, 10],
      profileY: [10, 42, 175, 495, 178, 38, 10],
      profileZ: [10, 30, 120, 400, 125, 32, 10],
      umPerPxXY: 0.1,
      umPerPxZ: 0.25,
      wavelengthNm: 525,
      numericalAperture: 1.4,
      refractiveIndex: 1.515,
    });
    expect(Number(psf.lateralRatioToDiffractionLimit)).toBeGreaterThan(0);

    const acqQc = await runChecked('audit_acquisition_qc', { assetId: confId });
    expect(acqQc.calibrated).toBe(true);

    const stitch = await runChecked('stitch_mosaic_tiles', {
      tiles: [
        { tileId: 't00', gridRow: 0, gridCol: 0, widthPx: 512, heightPx: 512 },
        { tileId: 't01', gridRow: 0, gridCol: 1, widthPx: 512, heightPx: 512 },
      ],
      overlapFraction: 0.1,
      umPerPx: 0.325,
      pairwiseShifts: [{ fromTileId: 't00', toTileId: 't01', dxPx: 460, dyPx: 2, correlation: 0.96 }],
    });
    expect(stitch.tileCount).toBe(2);
    expect(Number(stitch.seamRmsePx)).toBeLessThan(0.01);

    const hpc = await runChecked('export_hpc_workflow', {
      workflowName: 'cohort_quant_nf',
      engine: 'nextflow_dsl2',
      partition: 'cpu',
      preferNodeFeature: 'v6',
      assetIds: [confId],
    });
    expect(String(hpc.scriptContent)).toContain('nextflow.enable.dsl=2');

    // Commercial Killers
    const surf = await runChecked('extract_3d_surfaces_distances', {
      populationA: [
        { id: 'mito_1', xUm: 0, yUm: 0, zUm: 0, radiusUm: 1.0 },
        { id: 'mito_2', xUm: 10, yUm: 0, zUm: 0, radiusUm: 1.0 },
      ],
      populationB: [{ id: 'er_1', xUm: 2.2, yUm: 0, zUm: 0, radiusUm: 1.0 }],
      contactThresholdUm: 0.5,
    });
    expect(surf.contactFraction).toBe(0.5);

    const fil = await runChecked('trace_filaments_3d', {
      nodes: [
        { id: 1, parentId: -1, xUm: 0, yUm: 0, zUm: 0 },
        { id: 2, parentId: 1, xUm: 10, yUm: 0, zUm: 0 },
        { id: 3, parentId: 2, xUm: 20, yUm: 10, zUm: 0 },
        { id: 4, parentId: 2, xUm: 20, yUm: -10, zUm: 0 },
      ],
      shollStepUm: 10,
    });
    expect(fil.branchPointCount).toBe(1);
    expect(fil.terminalTipCount).toBe(2);

    const lineage = await runChecked('link_lineage_4d', {
      frames: [
        { t: 0, objects: [{ id: 'c0', xUm: 0, yUm: 0 }] },
        { t: 1, objects: [{ id: 'c1', xUm: 1, yUm: 0 }] },
        {
          t: 2,
          objects: [
            { id: 'd1', xUm: 2, yUm: 1 },
            { id: 'd2', xUm: 2, yUm: -1 },
          ],
        },
      ],
      maxDisplacementUm: 5,
      detectMitosis: true,
    });
    expect(lineage.mitosisEventCount).toBe(1);

    const tx = await runChecked('reassign_spatial_transcripts', {
      cells: [
        { cellId: 'T_cell', xUm: 0, yUm: 0, radiusUm: 5, geneCounts: { CD3E: 30, EPCAM: 0 } },
        { cellId: 'Tumor', xUm: 6, yUm: 0, radiusUm: 5, geneCounts: { CD3E: 0, EPCAM: 30 } },
      ],
      transcripts: [
        { transcriptId: 'm1', gene: 'CD3E', xUm: 3.1, yUm: 0, currentCellId: 'Tumor' },
        { transcriptId: 'm2', gene: 'EPCAM', xUm: 2.9, yUm: 0, currentCellId: 'T_cell' },
      ],
      expressionPriorWeight: 2.0,
    });
    expect(tx.reassignedCount).toBe(2);

    const tma = await runChecked('dearray_tma_slide', {
      rows: 2,
      cols: 2,
      cores: [
        { coreId: 'k1', xPx: 100, yPx: 100, radiusPx: 30, tissueFraction: 0.9 },
        { coreId: 'k2', xPx: 300, yPx: 100, radiusPx: 30, tissueFraction: 0.85 },
        { coreId: 'k3', xPx: 100, yPx: 300, radiusPx: 30, tissueFraction: 0.15 },
      ],
    });
    expect(tma.missingCoreLabels).toEqual(['B2']);
    expect(tma.lowTissueCoreLabels).toEqual(['B1']);

    const cp = await runChecked('run_cell_painting_profile', {
      samples: [
        { sampleId: 'w1', wellId: 'A1', treatment: 'DMSO', isControl: true, features: { area: 100, mito: 10 } },
        { sampleId: 'w2', wellId: 'A2', treatment: 'DMSO', isControl: true, features: { area: 104, mito: 11 } },
        { sampleId: 'w3', wellId: 'A3', treatment: 'DMSO', isControl: true, features: { area: 96, mito: 9 } },
        { sampleId: 'w4', wellId: 'B1', treatment: 'Taxol', isControl: false, features: { area: 240, mito: 35 } },
        { sampleId: 'w5', wellId: 'B2', treatment: 'Taxol', isControl: false, features: { area: 250, mito: 34 } },
      ],
    });
    const profs = cp.treatmentProfiles as Array<{ treatment: string; perturbationScoreRmsZ: number }>;
    expect(profs[0]!.treatment).toBe('Taxol');
    expect(profs[0]!.perturbationScoreRmsZ).toBeGreaterThan(5);

    const qpi = await runChecked('quantify_qpi_dry_mass', {
      wavelengthNm: 532,
      umPerPx: 0.2,
      alphaUm3PerPg: 0.19,
      phaseRadians: new Array<number>(500).fill(0.8),
      timepointsHr: [
        { timeHr: 0, integratedPhaseRadPx2: 400 },
        { timeHr: 24, integratedPhaseRadPx2: 800 },
      ],
    });
    expect(Number(qpi.dryMassPg)).toBeGreaterThan(0);
    expect(Number(qpi.doublingTimeHr)).toBeCloseTo(24, 0);

    const vault = await runChecked('vault_search_and_dup_check', {
      action: 'index_workspace',
      additionalEntries: [
        {
          assetId: 'dup_clone',
          modality: 'fluorescence_3d_zstack',
          channels: ['DAPI'],
          sha256: String(loadConf.sha256),
          dhashHex: '0000000000000000',
          calibrated: true,
        },
      ],
    });
    expect((vault.duplicatePairs as unknown[]).length).toBeGreaterThanOrEqual(1);
  });
});
