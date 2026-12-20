import { describe, expect, it } from 'vitest';
import {
  CommandDispatcher,
  FirewallViolationError,
  HumanApprovalRequiredError,
  OverlayTransitionError,
  createWorkspace,
  sha256Hex,
  verifyWorkspaceFirewall,
} from '../src/index.js';

const SAMPLE_SHA256 = 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855';
const SAMPLE_BLAKE3 = 'af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262';
const NOW = '2026-12-18T15:00:00Z';

function makeRawAsset(assetId = 'raw_blot_pakt') {
  return {
    asset_id: assetId,
    uri: './raw/pakt_16bit.tif',
    modality: 'western_blot',
    hash_mode: 'full_file_sha256' as const,
    sha256: SAMPLE_SHA256,
    blake3: SAMPLE_BLAKE3,
    file_bytes: 8_388_608,
    dimensions: { T: 1, C: 2, Z: 1, Y: 2048, X: 2048 },
    dtype: 'uint16' as const,
    effective_bit_depth: 16,
    detector_ceiling: 65535,
    pixel_calibration: { physical_size_x: 85, physical_size_y: 85, unit: 'um', source: 'ome_tiff' },
    acquisition_metadata: { instrument: 'ChemiDoc MP' },
    raw_histogram_summary: {},
  };
}

describe('SHA-256 pure-TS cryptographic helper (NIST FIPS 180-4 vectors)', () => {
  it('matches official NIST SHA-256 test vectors', () => {
    expect(sha256Hex('')).toBe('e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855');
    expect(sha256Hex('abc')).toBe('ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad');
    expect(sha256Hex('abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq')).toBe(
      '248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1',
    );
  });
});

describe('CommandDispatcher: Undo/Redo, Firewall & HITL Overlays', () => {
  it('executes RecipeV1 commands with unlimited non-destructive Undo/Redo and content-addressed cache hits', () => {
    const ws = createWorkspace({ name: 'Western Blot Study', createdUtc: NOW, rawAssets: [makeRawAsset()] });
    const dispatcher = new CommandDispatcher(ws);

    let bgRunCount = 0;
    dispatcher.registerExecutor('preprocess.subtractBackground', (step) => {
      bgRunCount += 1;
      return { radiusUsed: step.params['radiusPx'], runNumber: bgRunCount };
    });

    const h0 = dispatcher.getStateHash();
    const r1 = dispatcher.dispatch(
      {
        stepId: 's1',
        op: 'preprocess.subtractBackground',
        inputs: ['raw_blot_pakt:ch0'],
        params: { method: 'rolling_ball', radiusPx: 50 },
      },
      { timestamp: NOW },
    );
    expect(r1.execution.cacheHit).toBe(false);
    expect(bgRunCount).toBe(1);
    expect(dispatcher.canUndo()).toBe(true);
    expect(dispatcher.canRedo()).toBe(false);

    const r2 = dispatcher.dispatch(
      {
        stepId: 's2',
        op: 'blot.detectLanes',
        inputs: ['s1'],
        params: { expectedLaneCount: 8 },
      },
      { timestamp: NOW },
    );
    expect(r2.state.quant_dag.steps).toHaveLength(2);

    // Undo twice back to exact initial state hash
    const u1 = dispatcher.undo();
    expect(u1.undone).toBe(true);
    expect(u1.state.quant_dag.steps).toHaveLength(1);
    expect(dispatcher.canRedo()).toBe(true);

    const u2 = dispatcher.undo();
    expect(u2.undone).toBe(true);
    expect(u2.state.quant_dag.steps).toHaveLength(0);
    expect(u2.stateHash).toBe(h0);
    expect(dispatcher.undo().undone).toBe(false);

    // Redo hits cache for s1
    const redo1 = dispatcher.redo();
    expect(redo1.redone).toBe(true);
    expect(redo1.cacheHit).toBe(true);
    expect(redo1.state.quant_dag.steps).toHaveLength(1);

    // Dispatching a new branch clears redo stack
    dispatcher.dispatch(
      {
        stepId: 's2_alt',
        op: 'blot.quantifyBands',
        inputs: ['s1'],
        params: { normalization: 'TPN' },
      },
      { timestamp: NOW },
    );
    expect(dispatcher.canRedo()).toBe(false);
    expect(dispatcher.getState().quant_dag.steps.map((s) => s.stepId)).toEqual(['s1', 's2_alt']);
    expect(dispatcher.getCacheStats().hits).toBeGreaterThanOrEqual(1);
  });

  it('strictly enforces QuantNode <-> DisplayNode firewall and blocks prohibited pixel-retouching ops', () => {
    const ws = createWorkspace({ name: 'Firewall Test', createdUtc: NOW, rawAssets: [makeRawAsset()] });
    const dispatcher = new CommandDispatcher(ws);

    // Add a valid display node
    dispatcher.dispatchDisplayNode(
      {
        node_id: 'd_lut_01',
        domain: 'display',
        op: 'display.window_level',
        inputs: ['raw_blot_pakt:ch0'],
        params: { min: 150, max: 52000, gamma: 1.0 },
      },
      { timestamp: NOW },
    );

    // QuantNode consuming DisplayNode MUST throw FirewallViolationError
    expect(() =>
      dispatcher.dispatch({
        stepId: 'q_bad',
        op: 'blot.quantifyBands',
        inputs: ['d_lut_01'],
        params: {},
      }),
    ).toThrow(FirewallViolationError);

    // Also catches channel-suffixed display references (`d_lut_01:ch0`)
    expect(() =>
      dispatcher.dispatch({
        stepId: 'q_bad_ch',
        op: 'quant.colocalization',
        inputs: ['d_lut_01:ch0'],
        params: {},
      }),
    ).toThrow(FirewallViolationError);

    // Prohibited Photoshop/GenAI retouch ops rejected in BOTH quant_dag and display_dag
    for (const forbidden of [
      'retouch.clone_stamp',
      'retouch.healing_brush',
      'retouch.content_aware_fill',
      'retouch.genai_inpaint',
      'display.setLut',
    ]) {
      expect(() =>
        dispatcher.dispatch({ stepId: 'bad_op', op: forbidden, params: {} }),
      ).toThrow(FirewallViolationError);
    }

    expect(() =>
      dispatcher.dispatchDisplayNode({
        node_id: 'd_bad_retouch',
        domain: 'display',
        op: 'retouch.clone_stamp',
        inputs: ['raw_blot_pakt:ch0'],
        params: {},
      }),
    ).toThrow(FirewallViolationError);

    // Immutable raw asset cannot be overwritten
    expect(() => dispatcher.addRawAsset(makeRawAsset('raw_blot_pakt'))).toThrow(FirewallViolationError);
    expect(verifyWorkspaceFirewall(dispatcher.getState()).ok).toBe(true);
  });

  it('enforces HITL proposed -> accepted | rejected transitions and blocks AI self-approval or locked DisplayGroup mutation', () => {
    const ws = createWorkspace({ name: 'HITL Study', createdUtc: NOW, rawAssets: [makeRawAsset()] });
    const dispatcher = new CommandDispatcher(ws);

    // Human creates locked DisplayGroup
    dispatcher.upsertDisplayGroup(
      {
        group_id: 'dg_locked',
        name: 'WT vs KO Matched Contrast',
        locked_contrast: true,
        channel_settings: {
          ch0: { min: 100, max: 40000, gamma: 1.0, invert: false, lut: 'grayscale', visible: true },
        },
      },
      { actor: 'human_gui', timestamp: NOW },
    );

    // AI agent CANNOT mutate a locked DisplayGroup
    expect(() =>
      dispatcher.upsertDisplayGroup(
        {
          group_id: 'dg_locked',
          locked_contrast: true,
          channel_settings: {
            ch0: { min: 500, max: 12000, gamma: 1.0, invert: false, lut: 'grayscale', visible: true },
          },
        },
        { actor: 'mcp_ai_agent', agentId: 'copilot', timestamp: NOW },
      ),
    ).toThrow(HumanApprovalRequiredError);

    // AI agent proposes an overlay (even if params tries to sneak status: 'accepted', forced to 'proposed')
    dispatcher.dispatch(
      {
        stepId: 's_prop_1',
        op: 'overlay.propose',
        params: {
          overlay_id: 'ovl_lane_1',
          asset_id: 'raw_blot_pakt',
          kind: 'blot_lane',
          label: 'Lane 1',
          status: 'accepted',
          geometry_px: { x: 100, y: 50, w: 60, h: 400 },
        },
      },
      { actor: 'mcp_ai_agent', agentId: 'claude-mcp', timestamp: NOW },
    );

    const proposed = dispatcher.getOverlays('proposed');
    expect(proposed).toHaveLength(1);
    expect(proposed[0]!.status).toBe('proposed');

    // AI agent CANNOT self-accept its own proposal
    expect(() =>
      dispatcher.dispatch(
        { stepId: 's_self_acc', op: 'overlay.accept', params: { overlay_id: 'ovl_lane_1' } },
        { actor: 'mcp_ai_agent', agentId: 'claude-mcp', timestamp: NOW },
      ),
    ).toThrow(HumanApprovalRequiredError);

    // Human accepts with geometry nudge
    dispatcher.dispatch(
      {
        stepId: 's_human_acc',
        op: 'overlay.accept',
        params: { overlay_id: 'ovl_lane_1', edited_geometry_px: { x: 102 } },
      },
      { actor: 'human_gui', user: 'scientist', timestamp: NOW },
    );

    const accepted = dispatcher.getOverlays('accepted');
    expect(accepted).toHaveLength(1);
    expect(accepted[0]!.geometry_px['x']).toBe(102);

    // Re-rejecting an already accepted overlay fails OverlayTransitionError
    expect(() =>
      dispatcher.dispatch(
        { stepId: 's_bad_rej', op: 'overlay.reject', params: { overlay_id: 'ovl_lane_1' } },
        { actor: 'human_gui', timestamp: NOW },
      ),
    ).toThrow(OverlayTransitionError);

    // Propose and reject a second overlay, then confirm exportCleanRecipe strips rejected proposals
    dispatcher.dispatch(
      {
        stepId: 's_prop_2',
        op: 'overlay.propose',
        params: { overlay_id: 'ovl_lane_bad', asset_id: 'raw_blot_pakt', kind: 'blot_lane', label: 'Spurious' },
      },
      { actor: 'mcp_ai_agent', timestamp: NOW },
    );
    dispatcher.dispatch(
      { stepId: 's_rej_2', op: 'overlay.reject', params: { overlay_id: 'ovl_lane_bad' } },
      { actor: 'human_gui', timestamp: NOW },
    );

    const cleanRecipe = dispatcher.exportCleanRecipe();
    expect(cleanRecipe.steps.map((s) => s.stepId)).toEqual(['s_prop_1', 's_human_acc']);
  });

  it('prevents AI agents from waiving Reviewer #2 findings and blocks waiving ERROR blockers', () => {
    const ws = createWorkspace({ name: 'Audit Governance', createdUtc: NOW, rawAssets: [makeRawAsset()] });
    ws.integrity_verdict = {
      auditor_version: '0.1.0',
      journal_profile: 'nature',
      errors: 1,
      warnings: 1,
      infos: 0,
      passed: false,
      checked_utc: NOW,
      findings: [
        {
          rule_id: 'INT-001',
          severity: 'error',
          title: 'Detector saturation',
          message: '3 saturated pixels in band 2',
          acknowledged: false,
        },
        {
          rule_id: 'INT-005',
          severity: 'warning',
          title: 'Tight blot crop',
          message: '4.2 BW above band',
          acknowledged: false,
        },
      ],
    };

    const dispatcher = new CommandDispatcher(ws);

    // AI agent cannot waive WARNING
    expect(() =>
      dispatcher.acknowledgeIntegrityWarning('INT-005', 'AI auto-waive', {
        actor: 'mcp_ai_agent',
        agentId: 'bot',
        timestamp: NOW,
      }),
    ).toThrow(HumanApprovalRequiredError);

    // Even human cannot waive ERROR blocker
    expect(() =>
      dispatcher.acknowledgeIntegrityWarning('INT-001', 'Trying to ignore saturation', {
        actor: 'human_gui',
        timestamp: NOW,
      }),
    ).toThrow(FirewallViolationError);

    // Human can acknowledge WARNING with non-empty scientific justification, and undo restores it
    dispatcher.acknowledgeIntegrityWarning('INT-005', 'Bounded by physical membrane edge at top of strip.', {
      actor: 'human_gui',
      user: 'scientist',
      timestamp: NOW,
    });
    const acked = dispatcher
      .getState()
      .integrity_verdict!.findings.find((f) => f.rule_id === 'INT-005')!;
    expect(acked.acknowledged).toBe(true);
    expect(acked.acknowledgement_note).toContain('physical membrane edge');

    dispatcher.undo();
    const afterUndo = dispatcher
      .getState()
      .integrity_verdict!.findings.find((f) => f.rule_id === 'INT-005')!;
    expect(afterUndo.acknowledged).toBe(false);
  });

  it('blocks deferred port-suffixed firewall bypass, all 8 retouching ops, locked DisplayGroup detachment, and non-human HITL actors', () => {
    const ws = createWorkspace({ name: 'Hardening Test', createdUtc: NOW, rawAssets: [makeRawAsset()] });
    const dispatcher = new CommandDispatcher(ws);

    // 1. Deferred firewall violation: quant step references "d_evil:ch0" before d_evil exists;
    //    subsequent dispatchDisplayNode({ node_id: "d_evil" }) MUST throw FirewallViolationError
    dispatcher.dispatch(
      { stepId: 'q_early', op: 'preprocess.gaussian', inputs: ['d_evil:ch0'], params: { sigma: 1 } },
      { timestamp: NOW },
    );
    expect(() =>
      dispatcher.dispatchDisplayNode(
        {
          node_id: 'd_evil',
          domain: 'display',
          op: 'display.window_level',
          inputs: ['raw_blot_pakt:ch0'],
          params: { min: 0, max: 1000 },
        },
        { timestamp: NOW },
      ),
    ).toThrow(FirewallViolationError);
    expect(dispatcher.getState().display_dag.nodes).toHaveLength(0);

    // 2. All 8 prohibited pixel-retouching basenames blocked on display_dag
    for (const badOp of [
      'display.local_dodge_burn',
      'display.spot_healing',
      'display.eraser',
      'display.patch',
      ' retouch.eraser',
    ]) {
      expect(() =>
        dispatcher.dispatchDisplayNode({
          node_id: 'd_bad',
          domain: 'display',
          op: badOp,
          inputs: ['raw_blot_pakt:ch0'],
          params: {},
        }),
      ).toThrow(FirewallViolationError);
    }

    // 3. Locked DisplayGroup bypass: AI / cli_sync / hpc_batch cannot detach an existing locked node
    dispatcher.upsertDisplayGroup(
      {
        group_id: 'dg_lock',
        locked_contrast: true,
        channel_settings: {
          ch0: { min: 100, max: 40000, gamma: 1.0, invert: false, lut: 'grayscale', visible: true },
        },
      },
      { actor: 'human_gui', timestamp: NOW },
    );
    dispatcher.dispatchDisplayNode(
      {
        node_id: 'd_bound',
        domain: 'display',
        op: 'display.window_level',
        inputs: ['raw_blot_pakt:ch0'],
        display_group: 'dg_lock',
        params: { min: 100, max: 40000 },
      },
      { actor: 'human_gui', timestamp: NOW },
    );
    for (const nonHuman of ['mcp_ai_agent', 'cli_sync', 'hpc_batch'] as const) {
      expect(() =>
        dispatcher.dispatchDisplayNode(
          {
            node_id: 'd_bound',
            domain: 'display',
            op: 'display.window_level',
            inputs: ['raw_blot_pakt:ch0'],
            display_group: undefined,
            params: { min: 500, max: 9000 },
          },
          { actor: nonHuman, timestamp: NOW },
        ),
      ).toThrow(HumanApprovalRequiredError);
    }

    // 4. HITL governance: AI cannot clobber accepted overlay; auto-ID overlay stripped by exportCleanRecipe();
    //    cli_sync & hpc_batch cannot accept overlays
    dispatcher.dispatch(
      {
        stepId: 's_prop_auto',
        op: 'overlay.propose',
        params: { asset_id: 'raw_blot_pakt', kind: 'blot_lane', label: 'AutoID Lane' },
      },
      { actor: 'mcp_ai_agent', timestamp: NOW },
    );
    const autoOvlId = dispatcher.getOverlays('proposed')[0]!.overlay_id;
    expect(dispatcher.exportCleanRecipe().steps.some((s) => s.stepId === 's_prop_auto')).toBe(false);

    for (const nonHuman of ['cli_sync', 'hpc_batch'] as const) {
      expect(() =>
        dispatcher.dispatch(
          { stepId: 's_nonhuman_acc', op: 'overlay.accept', params: { overlay_id: autoOvlId } },
          { actor: nonHuman, timestamp: NOW },
        ),
      ).toThrow(HumanApprovalRequiredError);
    }

    dispatcher.dispatch(
      { stepId: 's_human_acc_auto', op: 'overlay.accept', params: { overlay_id: autoOvlId } },
      { actor: 'human_gui', timestamp: NOW },
    );
    expect(() =>
      dispatcher.dispatch(
        {
          stepId: 's_clobber',
          op: 'overlay.propose',
          params: { overlay_id: autoOvlId, asset_id: 'raw_blot_pakt', kind: 'blot_lane', label: 'Clobbered' },
        },
        { actor: 'mcp_ai_agent', timestamp: NOW },
      ),
    ).toThrow(HumanApprovalRequiredError);

    // 5. Malformed JSON passed to verifyWorkspaceFirewall returns structured violations (no TypeError)
    const malformed = verifyWorkspaceFirewall({} as unknown as ReturnType<typeof createWorkspace>);
    expect(malformed.ok).toBe(false);
    expect(malformed.violations.length).toBeGreaterThan(0);
  });

  it('prevents shared-reference mutation corruption and stale cache hits across undo + branched re-dispatch', () => {
    const ws = createWorkspace({ name: 'Immutability & Cache Test', createdUtc: NOW, rawAssets: [makeRawAsset()] });
    const dispatcher = new CommandDispatcher(ws);

    // 1. Shared-reference mutation isolation
    const mutableParams: Record<string, unknown> = { nested: { sigma: 1.5 } };
    const dispatched = dispatcher.dispatch(
      { stepId: 's_mut', op: 'io.assignMetadata', params: mutableParams },
      { timestamp: NOW },
    );
    const hashBefore = dispatcher.getStateHash();
    (mutableParams['nested'] as { sigma: number }).sigma = 9999;
    expect(dispatcher.getStateHash()).toBe(hashBefore);
    expect((dispatcher.getState().quant_dag.steps[0]!.params['nested'] as { sigma: number }).sigma).toBe(1.5);
    expect(dispatched.stateHash).toBe(hashBefore);

    const dispRes = dispatcher.dispatchDisplayNode(
      {
        node_id: 'd_mut',
        domain: 'display',
        op: 'display.window_level',
        inputs: ['raw_blot_pakt:ch0'],
        params: { nested: { gamma: 1.0 } },
      },
      { timestamp: NOW },
    );
    const hashAfterDisp = dispatcher.getStateHash();
    (dispRes.node.params['nested'] as { gamma: number }).gamma = 4.2;
    expect(dispatcher.getStateHash()).toBe(hashAfterDisp);

    // 2. Stale result cache collision across undo() + upstream parameter edit
    let threshCalls = 0;
    dispatcher.registerExecutor('segment.threshold', (_step, state) => {
      threshCalls += 1;
      const upstream = state.quant_dag.steps.find((s) => s.stepId === 's_gauss');
      return { seenSigma: upstream?.params['sigma'], call: threshCalls };
    });

    dispatcher.dispatch(
      { stepId: 's_gauss', op: 'preprocess.gaussian', inputs: ['raw_blot_pakt:ch0'], params: { sigma: 1 } },
      { timestamp: NOW },
    );
    const firstThresh = dispatcher.dispatch(
      { stepId: 's_thresh', op: 'segment.threshold', inputs: ['s_gauss'], params: { method: 'otsu' } },
      { timestamp: NOW },
    );
    expect(firstThresh.execution.cacheHit).toBe(false);
    expect(firstThresh.execution.output?.['seenSigma']).toBe(1);

    // Undo both steps, change upstream sigma to 50, and re-dispatch identical s_thresh
    dispatcher.undo();
    dispatcher.undo();
    dispatcher.dispatch(
      { stepId: 's_gauss', op: 'preprocess.gaussian', inputs: ['raw_blot_pakt:ch0'], params: { sigma: 50 } },
      { timestamp: NOW },
    );
    const secondThresh = dispatcher.dispatch(
      { stepId: 's_thresh', op: 'segment.threshold', inputs: ['s_gauss'], params: { method: 'otsu' } },
      { timestamp: NOW },
    );
    expect(secondThresh.execution.cacheHit).toBe(false);
    expect(secondThresh.execution.output?.['seenSigma']).toBe(50);
  });

  it('updates physical calibration from both camelCase and snake_case params including Z spacing', () => {
    const ws = createWorkspace({ name: 'Calibration Test', createdUtc: NOW, rawAssets: [makeRawAsset()] });
    const dispatcher = new CommandDispatcher(ws);

    dispatcher.dispatch(
      {
        stepId: 's_cal_snake',
        op: 'io.setCalibration',
        params: {
          asset_id: 'raw_blot_pakt',
          physical_size_x: 0.325,
          physical_size_y: 0.325,
          physical_size_z: 1.5,
          unit: 'um',
        },
      },
      { timestamp: NOW },
    );
    const cal1 = dispatcher.getState().raw_assets[0]!.pixel_calibration;
    expect(cal1.physical_size_x).toBe(0.325);
    expect(cal1.physical_size_y).toBe(0.325);
    expect(cal1.physical_size_z).toBe(1.5);

    dispatcher.dispatch(
      {
        stepId: 's_cal_camel',
        op: 'io.setCalibration',
        params: {
          assetId: 'raw_blot_pakt',
          physicalSizeX: 0.5,
          physicalSizeY: 0.5,
          physicalSizeZ: 2.25,
          unit: 'um',
        },
      },
      { timestamp: NOW },
    );
    const cal2 = dispatcher.getState().raw_assets[0]!.pixel_calibration;
    expect(cal2.physical_size_x).toBe(0.5);
    expect(cal2.physical_size_y).toBe(0.5);
    expect(cal2.physical_size_z).toBe(2.25);
  });

  it('rejects duplicate stepId before running executors, blocks non-human overwrite of human-authored proposed overlays, and replaces geometry_px on edit', () => {
    const ws = createWorkspace({ name: 'Audit Commands Test', createdUtc: NOW, rawAssets: [makeRawAsset()] });
    const dispatcher = new CommandDispatcher(ws);

    let execCount = 0;
    dispatcher.registerExecutor('preprocess.gaussian', () => {
      execCount += 1;
      return { ok: true };
    });

    dispatcher.dispatch({ stepId: 'dup_step', op: 'preprocess.gaussian', params: { sigma: 1 } }, { timestamp: NOW });
    expect(execCount).toBe(1);
    expect(() =>
      dispatcher.dispatch({ stepId: 'dup_step', op: 'preprocess.gaussian', params: { sigma: 2 } }, { timestamp: NOW }),
    ).toThrow(FirewallViolationError);
    // Duplicate stepId MUST be rejected BEFORE executing side-effecting executor!
    expect(execCount).toBe(1);

    // Human-authored proposed overlay cannot be overwritten by non-human actor
    dispatcher.dispatch(
      {
        stepId: 's_human_prop',
        op: 'overlay.propose',
        params: {
          overlay_id: 'ovl_human_1',
          asset_id: 'raw_blot_pakt',
          kind: 'roi_rect',
          label: 'Human ROI',
          geometry_px: { x: 10, y: 20, w: 30, h: 40 },
        },
      },
      { actor: 'human_gui', timestamp: NOW },
    );
    expect(() =>
      dispatcher.dispatch(
        {
          stepId: 's_ai_overwrite',
          op: 'overlay.propose',
          params: {
            overlay_id: 'ovl_human_1',
            asset_id: 'raw_blot_pakt',
            kind: 'roi_rect',
            label: 'AI Overwrite',
            geometry_px: { x: 0, y: 0, w: 1, h: 1 },
          },
        },
        { actor: 'mcp_ai_agent', timestamp: NOW },
      ),
    ).toThrow(HumanApprovalRequiredError);

    // Accepting with edited_geometry_px REPLACES geometry_px cleanly (no stale keys from shallow merge)
    dispatcher.dispatch(
      {
        stepId: 's_human_accept_replace',
        op: 'overlay.accept',
        params: {
          overlay_id: 'ovl_human_1',
          edited_geometry_px: { points: [[0, 0], [10, 0], [10, 10]] },
        },
      },
      { actor: 'human_gui', timestamp: NOW },
    );
    const accepted = dispatcher.getOverlays('accepted').find((o) => o.overlay_id === 'ovl_human_1')!;
    expect(accepted.geometry_px).toEqual({ points: [[0, 0], [10, 0], [10, 10]] });
    expect(accepted.geometry_px['w']).toBeUndefined();
  });
});
