import { describe, expect, it } from 'vitest';
import {
  AiCopilotProposalSchema,
  AiProviderConfigSchema,
  BIOSUITE_PORTS,
  DesktopRuntimeFileSchema,
  FigureSceneIRSchema,
  FlowCytoGateBacksyncV1Schema,
  FlowCytoHandoffV1Schema,
  InsetCalloutSpecSchema,
  JOURNAL_PRESETS,
  JournalPresetIdSchema,
  JournalPresetSchema,
  OKABE_ITO_PALETTE,
  PStashGelLadderV1Schema,
  PixelogyWorkspaceV1Schema,
  PrivacyPolicySchema,
  PrivacyTierSchema,
  RecipeV1Schema,
  STUDY_SCHEMA_VERSION,
  SigCurveHandoffV1Schema,
  SpatialGeneVectorSchema,
  SpatialOmicsDatasetSchema,
  StudyManifestSchema,
  decodeZ1Handoff,
  encodeZ1Handoff,
  isForbiddenRetouchOp,
  isPixelEgressAllowed,
} from '../src/schemas/index.js';

const VALID_SHA256 = 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855';
const VALID_BLAKE3 = 'af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262';
const NOW_ISO = '2026-12-18T14:22:10Z';

describe('RecipeV1Schema', () => {
  it('validates a complete deterministic RecipeV1', () => {
    const parsed = RecipeV1Schema.parse({
      schemaVersion: 'bioimg-recipe-v1',
      recipeId: 'rcp_western_pakt_2026',
      name: 'pAKT / Total AKT Western Blot + TPN',
      createdAt: NOW_ISO,
      engineVersion: '0.1.0',
      determinism: {
        prng: 'chacha8',
        seed: 42,
        floatPolicy: 'exact-u64-i128-and-neumaier-f64',
        rawInputHashRequired: true,
      },
      inputContract: {
        modality: 'western_blot',
        requiredChannels: ['chemi_pAKT', 'stain_totalProtein'],
        expectedBitDepth: [12, 14, 16],
        rejectSaturatedFractionAbove: 0.005,
      },
      steps: [
        {
          stepId: 's1',
          op: 'audit.checkSaturation',
          params: { maxClippedFraction: 0.005 },
        },
        {
          stepId: 's2',
          op: 'preprocess.subtractBackground',
          inputs: ['raw_blot:ch0'],
          params: { method: 'rolling_ball', radiusPx: 50 },
          parityBadge: 'EXACT',
        },
        {
          stepId: 's3',
          op: 'blot.quantifyBands',
          inputs: ['s2'],
          params: { normalization: 'tpn' },
        },
      ],
    });
    expect(parsed.determinism.prng).toBe('chacha8');
    expect(parsed.steps).toHaveLength(3);
  });

  it('rejects display.* and prohibited retouching operations in RecipeV1', () => {
    expect(isForbiddenRetouchOp('retouch.clone_stamp')).toBe(true);
    expect(isForbiddenRetouchOp('retouch.healing_brush')).toBe(true);
    expect(isForbiddenRetouchOp('display.setMinMax')).toBe(true);
    expect(isForbiddenRetouchOp('blot.quantifyBands')).toBe(false);

    const bad = RecipeV1Schema.safeParse({
      schemaVersion: 'bioimg-recipe-v1',
      recipeId: 'rcp_bad',
      name: 'Bad Recipe',
      createdAt: NOW_ISO,
      engineVersion: '0.1.0',
      steps: [{ stepId: 's1', op: 'retouch.clone_stamp', params: {} }],
    });
    expect(bad.success).toBe(false);
  });
});

describe('FigureSceneIRSchema & 7 Journal Presets', () => {
  it('defines all 7 validated journal presets with exact publisher constraints', () => {
    const ids = JournalPresetIdSchema.options;
    expect(ids).toEqual(['nature', 'cell', 'science', 'jbc', 'embo', 'elife', 'plos']);

    for (const id of ids) {
      const preset = JOURNAL_PRESETS[id];
      expect(() => JournalPresetSchema.parse(preset)).not.toThrow();
      expect(preset.zeroLossyJpeg).toBe(true);
      expect(preset.minDpi).toBeGreaterThanOrEqual(300);
    }

    expect(JOURNAL_PRESETS.nature.columnWidthsMm.single).toBe(89);
    expect(JOURNAL_PRESETS.nature.columnWidthsMm.double).toBe(183);
    expect(JOURNAL_PRESETS.nature.panelLabelCase).toBe('lowercase_bold');
    expect(JOURNAL_PRESETS.nature.requiresEditableVectorText).toBe(true);

    expect(JOURNAL_PRESETS.plos.requiresExcludedLaneXMarker).toBe(true);
    expect(JOURNAL_PRESETS.plos.requiresFlatLzwTiffNoAlpha).toBe(true);
    expect(JOURNAL_PRESETS.plos.maxDpi).toBe(600);
    expect(JOURNAL_PRESETS.jbc.prefersTotalProteinNorm).toBe(true);
    expect(OKABE_ITO_PALETTE).toHaveLength(8);
  });

  it('validates a millimeter-calibrated FigureSceneIR with blot splice markers and scale bar', () => {
    const fig = FigureSceneIRSchema.parse({
      schemaVersion: 'figure-scene-ir-v1',
      figureId: 'fig_01',
      title: 'Figure 1 — pAKT Immunoblot & Confocal Micrograph',
      journalPreset: 'nature',
      widthMm: 183,
      heightMm: 120,
      targetDpi: 300,
      panels: [
        {
          panelId: 'panel_a',
          label: 'a',
          kind: 'western_blot',
          boundsMm: { xMm: 4, yMm: 6, widthMm: 80, heightMm: 45 },
          sourceAssetId: 'raw_blot_1',
          spliceMarkers: [{ afterLaneIndex: 3, xOffsetMm: 40, style: 'white_gap_2pt', crossGel: false }],
          kdaTicks: [{ value: 60, unit: 'kDa', yOffsetMm: 22 }],
        },
        {
          panelId: 'panel_b',
          label: 'b',
          kind: 'micrograph',
          boundsMm: { xMm: 92, yMm: 6, widthMm: 85, heightMm: 85 },
          sourceAssetId: 'raw_confocal_1',
          scaleBar: { physicalLength: 20, unit: 'um', position: 'bottom_right' },
        },
      ],
      annotations: [
        {
          id: 'ann_x_4',
          kind: 'excluded_lane_x',
          xMm: 45,
          yMm: 4,
          laneIndex: 4,
        },
      ],
    });
    expect(fig.losslessOnly).toBe(true);
    expect(fig.panels).toHaveLength(2);
  });
});

describe('Open BioSuite Bridge Wire Contracts', () => {
  it('validates sigcurve-handoff-v1 and roundtrips via z1 deflate codec', () => {
    const payload = SigCurveHandoffV1Schema.parse({
      protocol: 'sigcurve-handoff-v1',
      sourceApp: 'Pixelogy',
      sourceVersion: '0.1.0',
      handoffId: 'hnd_01JX9B7M4K2P8Q6R',
      sentAt: NOW_ISO,
      studyTitle: 'YAP Nuclear Translocation — Donor SuperPlot (N=4)',
      metricChannel: 'YAP-AF488 / DAPI',
      tables: [
        {
          id: 'tbl_donor_means',
          title: 'YAP Nuclear/Cytoplasmic Ratio (Donor Means)',
          yTitle: 'Nuclear / Cytoplasmic MFI Ratio',
          yUnits: 'ratio',
          kind: 'column',
          rowTitles: ['Donor_01', 'Donor_02', 'Donor_03', 'Donor_04'],
          columns: [
            { id: 'col_soft', name: 'Soft (1 kPa)', values: [0.84, 0.91, 0.79, 0.88] },
            { id: 'col_stiff', name: 'Stiff (40 kPa)', values: [2.41, 2.68, 2.19, 2.55] },
          ],
        },
      ],
      conditionAssignments: [
        { sampleName: 'Donor_01_Soft', condition: 'Soft (1 kPa)', donor: 'Donor_01' },
        { sampleName: 'Donor_01_Stiff', condition: 'Stiff (40 kPa)', donor: 'Donor_01' },
      ],
    });

    const encoded = encodeZ1Handoff(payload);
    expect(encoded.startsWith('z1.')).toBe(true);
    const decoded = SigCurveHandoffV1Schema.parse(decodeZ1Handoff(encoded));
    expect(decoded).toEqual(payload);
  });

  it('validates flowcyto-handoff-v1 and flowcyto-gate-backsync-v1', () => {
    const forward = FlowCytoHandoffV1Schema.parse({
      protocol: 'flowcyto-handoff-v1',
      sourceApp: 'Pixelogy',
      sourceVersion: '0.1.0',
      handoffId: 'fch_01JX9C2E8W',
      sentAt: NOW_ISO,
      studyTitle: 'Tonsil CODEX 12-plex ROI',
      imageId: 'img_tonsil_01',
      imageSha256: VALID_SHA256,
      cellCount: 12450,
      fcsPath: '/tmp/fch_01JX9C2E8W.fcs',
      spatialMeta: {
        widthUm: 1200,
        heightUm: 900,
        roiLabels: { '1': 'Germinal_Center', '2': 'T_Cell_Zone' },
      },
      recommendedPreset: {
        transform: 'arcsinh',
        cofactor: 150,
        initialAxes: ['Ch2_Cell_Mean', 'Ch3_Cell_Mean'],
        enableSpatialPlot: true,
      },
      backsync: {
        enabled: true,
        targetWsUrl: `ws://127.0.0.1:${BIOSUITE_PORTS.pixelogy}`,
      },
    });
    expect(forward.fcsVersion).toBe('3.1');

    const backsync = FlowCytoGateBacksyncV1Schema.parse({
      type: 'biosuite_selection_sync',
      protocol: 'flowcyto-gate-backsync-v1',
      imageId: 'img_tonsil_01',
      handoffId: 'fch_01JX9C2E8W',
      seq: 42,
      interactionState: 'dragging',
      totalCells: 12450,
      populations: [
        {
          popId: 1,
          name: 'CD3+ CD8+ T cells',
          colorHex: '#E63946',
          cellCount: 2150,
          gateSummary: 'CD3 > 1200 AND CD8 > 900',
        },
      ],
      encoding: 'u8_pop_lut_rle_b64',
      binaryPayload: 'AAAA',
    });
    expect(backsync.populations[0]?.popId).toBe(1);
  });

  it('validates pstash-gel-ladder-v1 and desktop-runtime.json', () => {
    const pstash = PStashGelLadderV1Schema.parse({
      protocol: 'pstash-gel-ladder-v1',
      sourceApp: 'pStash',
      sourceVersion: '1.2.0',
      handoffId: 'psg_01JX9D4K7N',
      sentAt: NOW_ISO,
      studyTitle: 'pAAV-CAG-GFP Verification Digest',
      gelConditions: { matrix: 'agarose', percentage: 1.0, buffer: 'TAE', stain: 'SYBR_Safe' },
      ladder: {
        presetId: 'NEB_1kb_Plus_N3200',
        name: 'NEB 1 kb Plus DNA Ladder',
        laneIndex: 1,
        bandsBp: [10000, 3000, 1000, 500, 100],
        brightReferenceBandsBp: [3000, 1000, 500],
      },
      lanes: [
        { laneIndex: 1, role: 'ladder', label: '1 kb Plus' },
        {
          laneIndex: 2,
          role: 'restriction_digest',
          label: 'Clone #1',
          enzymes: ['EcoRI-HF', 'NotI-HF'],
          topology: 'linear',
          expectedFragmentsBp: [4680, 720],
        },
        { laneIndex: 3, role: 'negative_control', label: 'H2O NTC', expectedFragmentsBp: [] },
      ],
    });
    expect(pstash.matchingDefaults.sizeTolerancePct).toBe(6.0);

    const runtime = DesktopRuntimeFileSchema.parse({
      version: 1,
      app: 'pixelogy',
      appVersion: '0.1.0',
      pid: 42190,
      startedAt: NOW_ISO,
      wsUrl: 'ws://127.0.0.1:47851',
      mcpHttpUrl: 'http://127.0.0.1:47851/mcp',
      handoffToken: 'a'.repeat(64),
      protocols: ['sigcurve-handoff-v1', 'flowcyto-handoff-v1', 'flowcyto-gate-backsync-v1', 'pstash-gel-ladder-v1'],
    });
    expect(runtime.privacyMode).toBe('open_local_default');
  });
});

describe('AI Privacy, Provider Config & HITL Copilot Proposal Schemas', () => {
  it('supports all 4 AI provider modes and enforces privacy pixel egress rules', () => {
    expect(PrivacyTierSchema.options).toEqual([
      'open_local_default',
      'metrics_only_redaction',
      'airgapped_local_only',
    ]);

    const mcp = AiProviderConfigSchema.parse({
      mode: 'mcp_host_connector',
      host: 'claude_desktop',
      transport: 'stdio',
    });
    const cli = AiProviderConfigSchema.parse({
      mode: 'cli_subscription_bridge',
      cli: 'claude',
    });
    const api = AiProviderConfigSchema.parse({
      mode: 'direct_api',
      provider: 'anthropic',
      model: 'claude-sonnet-4-5',
    });
    const ollama = AiProviderConfigSchema.parse({
      mode: 'local_endpoint',
      runtime: 'ollama',
      baseUrl: 'http://127.0.0.1:11434',
      model: 'qwen2.5vl:7b',
      numCtx: 16384,
      visionCapable: true,
    });

    expect(isPixelEgressAllowed('open_local_default', api)).toBe(true);
    expect(isPixelEgressAllowed('metrics_only_redaction', api)).toBe(false);
    expect(isPixelEgressAllowed('metrics_only_redaction', cli)).toBe(false);
    expect(isPixelEgressAllowed('metrics_only_redaction', mcp)).toBe(false);
    expect(isPixelEgressAllowed('metrics_only_redaction', ollama)).toBe(true);
    expect(isPixelEgressAllowed('airgapped_local_only', ollama)).toBe(true);
    expect(isPixelEgressAllowed('airgapped_local_only', api)).toBe(false);

    // Reject non-loopback URL for local_endpoint
    const badLocal = AiProviderConfigSchema.safeParse({
      mode: 'local_endpoint',
      runtime: 'ollama',
      baseUrl: 'https://remote-server.example.com:11434',
      model: 'qwen2.5vl:7b',
    });
    expect(badLocal.success).toBe(false);

    const policy = PrivacyPolicySchema.parse({ tier: 'airgapped_local_only', allowExternalHandoffUrls: false });
    expect(policy.telemetryEnabled).toBe(false);
  });

  it('validates AiCopilotProposalSchema in HITL proposed state', () => {
    const proposal = AiCopilotProposalSchema.parse({
      proposalId: 'prop_lanes_01',
      status: 'proposed',
      targetAssetId: 'raw_blot_1',
      targetDomain: 'blot_lanes',
      actor: { agentId: 'ollama-qwen2.5vl', model: 'qwen2.5vl:7b', toolCallId: 'call_01' },
      summary: 'Detected 8 Western blot lanes with 1.1 deg smile correction',
      rationale: 'Peak column projection SNR > 12 across all 8 lanes',
      confidence: 0.94,
      geometries: [
        {
          shape: 'lane_spine',
          laneIndex: 1,
          label: 'Lane 1 (Vehicle)',
          widthPx: 42,
          spinePointsPx: [
            [60, 20],
            [61, 200],
          ],
        },
      ],
      visionTokensUsed: 255,
      createdAt: NOW_ISO,
    });
    expect(proposal.status).toBe('proposed');
  });
});

describe('PixelogyWorkspaceV1Schema (.pixelogy.json)', () => {
  const baseWorkspace = {
    schema_version: 'bioimg-workspace-v1' as const,
    workspace_id: 'ws_01JH8X4N9P2Q7R6M',
    name: 'pAKT Western Blot Study',
    created_utc: NOW_ISO,
    software: { name: 'Pixelogy', version: '0.1.0' },
    raw_assets: [
      {
        asset_id: 'raw_blot_pAKT',
        uri: './raw/pAKT.tif',
        modality: 'western_blot_chemiluminescence',
        hash_mode: 'full_file_sha256' as const,
        sha256: VALID_SHA256,
        blake3: VALID_BLAKE3,
        file_bytes: 131072,
        dimensions: { T: 1, C: 2, Z: 1, Y: 256, X: 512 },
        dtype: 'uint16' as const,
        effective_bit_depth: 16,
        detector_ceiling: 65535,
        pixel_calibration: { physical_size_x: 85, physical_size_y: 85, unit: 'um', source: 'ome_tiff' },
      },
    ],
    replicate_hierarchy: [
      {
        experiment_id: 'exp_2026_01',
        biological_replicate_id: 'donor_01',
        technical_replicate_id: 'lane_01',
        object_id: 'band_pAKT_01',
        condition: 'Vehicle',
      },
    ],
    quant_dag: {
      schemaVersion: 'bioimg-recipe-v1' as const,
      recipeId: 'rcp_01',
      name: 'Densitometry',
      createdAt: NOW_ISO,
      engineVersion: '0.1.0',
      steps: [
        {
          stepId: 'q_bg_01',
          op: 'preprocess.subtractBackground' as const,
          inputs: ['raw_blot_pAKT'],
          params: { radiusPx: 50 },
        },
      ],
    },
    display_dag: {
      display_groups: [
        {
          group_id: 'dg_1',
          locked_contrast: true,
          channel_settings: {
            ch0: { min: 100, max: 50000, gamma: 1.0, invert: true, lut: 'grayscale', visible: true },
          },
        },
      ],
      nodes: [
        {
          node_id: 'd_crop_01',
          domain: 'display' as const,
          op: 'blot.strip_extract',
          inputs: ['raw_blot_pAKT'],
          display_group: 'dg_1',
          params: {},
        },
      ],
    },
    overlays: [
      {
        overlay_id: 'ov_01',
        asset_id: 'raw_blot_pAKT',
        kind: 'blot_lane' as const,
        label: 'Lane 1',
        status: 'proposed' as const,
        actor: 'mcp_ai_agent' as const,
        geometry_px: { x: 20, y: 10, w: 40, h: 200 },
        created_utc: NOW_ISO,
      },
    ],
    figures: [],
    audit_log: [
      {
        event_id: 'evt_1',
        timestamp_utc: NOW_ISO,
        actor: { type: 'human_gui' as const, user: 'scientist' },
        action: 'import_raw_asset',
        target: 'raw_blot_pAKT',
        sha256_verified: true,
      },
    ],
    integrity_verdict: {
      auditor_version: '0.1.0',
      journal_profile: 'nature' as const,
      errors: 0,
      warnings: 0,
      passed: true,
      findings: [],
      checked_utc: NOW_ISO,
    },
  };

  it('validates a complete .pixelogy.json workspace', () => {
    const ws = PixelogyWorkspaceV1Schema.parse(baseWorkspace);
    expect(ws.schema_version).toBe('bioimg-workspace-v1');
    expect(ws.overlays[0]?.status).toBe('proposed');
    expect(ws.replicate_hierarchy[0]?.biological_replicate_id).toBe('donor_01');
  });

  it('enforces the Display -> Quant DAG firewall at parse time (including :port refs)', () => {
    const violated = {
      ...baseWorkspace,
      quant_dag: {
        ...baseWorkspace.quant_dag,
        steps: [
          {
            stepId: 'q_bad',
            op: 'blot.quantifyBands' as const,
            inputs: ['d_crop_01:ch0'], // Port-suffixed DisplayNode leaked into QuantDag!
            params: {},
          },
        ],
      },
    };
    const res = PixelogyWorkspaceV1Schema.safeParse(violated);
    expect(res.success).toBe(false);
    if (!res.success) {
      expect(res.error.issues[0]?.message).toContain('Firewall violation');
    }
  });

  it('blocks all 8 prohibited retouching ops and unknown display ops in display_dag', () => {
    for (const badOp of [
      'display.local_dodge_burn',
      'display.spot_healing',
      'display.eraser',
      'display.patch',
      ' retouch.eraser',
      'display.clone_stamp',
      'display.healing_brush',
      'display.content_aware_fill',
      'display.genai_inpaint',
    ]) {
      expect(isForbiddenRetouchOp(badOp)).toBe(true);
      const parsed = PixelogyWorkspaceV1Schema.safeParse({
        ...baseWorkspace,
        display_dag: {
          ...baseWorkspace.display_dag,
          nodes: [
            {
              node_id: 'd_bad',
              domain: 'display',
              op: badOp,
              inputs: ['raw_blot_pAKT'],
              params: {},
            },
          ],
        },
      });
      expect(parsed.success).toBe(false);
    }
  });

  it('enforces DisplayChannelSettings min < max, IntegrityVerdict consistency, and Finding non-waiver', () => {
    const badRange = PixelogyWorkspaceV1Schema.safeParse({
      ...baseWorkspace,
      display_dag: {
        ...baseWorkspace.display_dag,
        display_groups: [
          {
            group_id: 'dg_bad',
            locked_contrast: true,
            channel_settings: {
              ch0: { min: 500, max: 500, gamma: 1.0, invert: false, lut: 'grayscale', visible: true },
            },
          },
        ],
      },
    });
    expect(badRange.success).toBe(false);

    const badVerdict = PixelogyWorkspaceV1Schema.safeParse({
      ...baseWorkspace,
      integrity_verdict: {
        auditor_version: '0.1.0',
        journal_profile: 'nature',
        errors: 3,
        warnings: 0,
        passed: true,
        findings: [],
        checked_utc: NOW_ISO,
      },
    });
    expect(badVerdict.success).toBe(false);

    const badWaivedError = PixelogyWorkspaceV1Schema.safeParse({
      ...baseWorkspace,
      integrity_verdict: {
        auditor_version: '0.1.0',
        journal_profile: 'nature',
        errors: 1,
        warnings: 0,
        passed: false,
        findings: [
          {
            rule_id: 'INT-001',
            severity: 'error',
            title: 'Saturation',
            message: 'Saturated pixels in ROI',
            acknowledged: true,
          },
        ],
        checked_utc: NOW_ISO,
      },
    });
    expect(badWaivedError.success).toBe(false);
  });

  it('enforces PrivacyPolicy, loopback backsync URL, bounded totalCells, and z1 decompression bomb limits', () => {
    const airgapped = PrivacyPolicySchema.parse({ tier: 'airgapped_local_only' });
    expect(airgapped.allowPixelBlocksToCloud).toBe(false);
    expect(airgapped.allowExternalHandoffUrls).toBe(false);
    expect(airgapped.scrubPhiMetadata).toBe(true);

    expect(
      PrivacyPolicySchema.safeParse({ tier: 'airgapped_local_only', allowPixelBlocksToCloud: true }).success,
    ).toBe(false);
    expect(
      PrivacyPolicySchema.safeParse({ tier: 'airgapped_local_only', allowExternalHandoffUrls: true }).success,
    ).toBe(false);
    expect(
      PrivacyPolicySchema.safeParse({ tier: 'metrics_only_redaction', allowPixelBlocksToCloud: true }).success,
    ).toBe(false);

    // Local endpoint egress checks visionCapable + loopback in both restricted tiers
    expect(
      isPixelEgressAllowed('metrics_only_redaction', {
        mode: 'local_endpoint',
        runtime: 'ollama',
        baseUrl: 'https://evil.example.com',
        model: 'x',
        numCtx: 16384,
        visionCapable: true,
        privacyTier: 'metrics_only_redaction',
      }),
    ).toBe(false);
    expect(
      isPixelEgressAllowed('metrics_only_redaction', {
        mode: 'local_endpoint',
        runtime: 'ollama',
        baseUrl: 'http://127.0.0.1:11434',
        model: 'x',
        numCtx: 16384,
        visionCapable: false,
        privacyTier: 'metrics_only_redaction',
      }),
    ).toBe(false);

    // Reject non-loopback FlowCyto backsync targetWsUrl
    expect(
      FlowCytoHandoffV1Schema.safeParse({
        protocol: 'flowcyto-handoff-v1',
        sourceApp: 'Pixelogy',
        sourceVersion: '0.1.0',
        handoffId: 'h1',
        sentAt: NOW_ISO,
        studyTitle: 'T',
        imageId: 'i1',
        imageSha256: VALID_SHA256,
        cellCount: 10,
        fcsPath: '/tmp/x.fcs',
        spatialMeta: { widthUm: 10, heightUm: 10 },
        backsync: { enabled: true, targetWsUrl: 'wss://attacker.example/ws' },
      }).success,
    ).toBe(false);

    // Reject OOM totalCells in FlowCytoGateBacksyncV1
    expect(
      FlowCytoGateBacksyncV1Schema.safeParse({
        type: 'biosuite_selection_sync',
        protocol: 'flowcyto-gate-backsync-v1',
        imageId: 'i1',
        handoffId: 'h1',
        seq: 1,
        interactionState: 'committed',
        totalCells: 1e15,
        populations: [],
        encoding: 'sparse_u32',
      }).success,
    ).toBe(false);

    // Reject a 10 MB z1 decompression bomb cleanly before allocating full output
    const bomb = encodeZ1Handoff(' '.repeat(10 * 1024 * 1024));
    expect(() => decodeZ1Handoff(bomb)).toThrow(/exceeds max output budget/i);
  });

  it('enforces finite numbers, unique workspace IDs, acknowledgement notes, AI overlay status, merkle root, and Rust IntegrityAuditReport alignment', () => {
    // 1. .finite() rejects Infinity / -Infinity on SigCurveColumn, RectMm, PStashLadder
    expect(
      SigCurveHandoffV1Schema.safeParse({
        protocol: 'sigcurve-handoff-v1',
        sourceApp: 'Pixelogy',
        sourceVersion: '0.1.0',
        handoffId: 'h_inf',
        sentAt: NOW_ISO,
        studyTitle: 'Inf Test',
        tables: [
          {
            id: 't1',
            title: 'T1',
            yTitle: 'Y',
            yUnits: null,
            columns: [{ id: 'c1', name: 'C1', values: [Number.POSITIVE_INFINITY] }],
          },
        ],
      }).success,
    ).toBe(false);

    expect(
      FigureSceneIRSchema.safeParse({
        schemaVersion: 'figure-scene-ir-v1',
        figureId: 'f_inf',
        title: 'Inf Fig',
        journalPreset: 'nature',
        widthMm: 89,
        heightMm: 89,
        panels: [
          {
            panelId: 'p1',
            label: 'a',
            kind: 'micrograph',
            boundsMm: { xMm: 0, yMm: 0, widthMm: Number.POSITIVE_INFINITY, heightMm: 40 },
          },
        ],
      }).success,
    ).toBe(false);

    expect(
      PStashGelLadderV1Schema.safeParse({
        protocol: 'pstash-gel-ladder-v1',
        sourceApp: 'pStash',
        sourceVersion: '1.0.0',
        handoffId: 'p_inf',
        sentAt: NOW_ISO,
        studyTitle: 'Inf Ladder',
        gelConditions: { matrix: 'agarose', percentage: 1.0, buffer: 'TAE', stain: 'SYBR' },
        ladder: {
          presetId: 'l1',
          name: 'L1',
          laneIndex: 1,
          bandsBp: [1000, Number.POSITIVE_INFINITY],
        },
        lanes: [{ laneIndex: 1, role: 'ladder', label: 'Ladder' }],
      }).success,
    ).toBe(false);

    // 2. Duplicate asset_id, stepId, node_id rejected
    expect(
      PixelogyWorkspaceV1Schema.safeParse({
        ...baseWorkspace,
        raw_assets: [baseWorkspace.raw_assets[0]!, baseWorkspace.raw_assets[0]!],
      }).success,
    ).toBe(false);

    expect(
      PixelogyWorkspaceV1Schema.safeParse({
        ...baseWorkspace,
        quant_dag: {
          ...baseWorkspace.quant_dag,
          steps: [baseWorkspace.quant_dag.steps[0]!, baseWorkspace.quant_dag.steps[0]!],
        },
      }).success,
    ).toBe(false);

    expect(
      PixelogyWorkspaceV1Schema.safeParse({
        ...baseWorkspace,
        display_dag: {
          ...baseWorkspace.display_dag,
          nodes: [baseWorkspace.display_dag.nodes[0]!, baseWorkspace.display_dag.nodes[0]!],
        },
      }).success,
    ).toBe(false);

    // 3. Acknowledged warning requires non-empty acknowledgement_note
    expect(
      PixelogyWorkspaceV1Schema.safeParse({
        ...baseWorkspace,
        integrity_verdict: {
          auditor_version: '0.1.0',
          journal_profile: 'nature',
          errors: 0,
          warnings: 1,
          passed: true,
          checked_utc: NOW_ISO,
          findings: [
            {
              rule_id: 'INT-005',
              severity: 'warning',
              title: 'Tight crop',
              message: 'Crop close to band',
              acknowledged: true,
              acknowledgement_note: '   ',
            },
          ],
        },
      }).success,
    ).toBe(false);

    // 4. Disallow { actor: 'mcp_ai_agent', status: 'accepted' }
    expect(
      PixelogyWorkspaceV1Schema.safeParse({
        ...baseWorkspace,
        overlays: [
          {
            ...baseWorkspace.overlays[0]!,
            actor: 'mcp_ai_agent',
            status: 'accepted',
          },
        ],
      }).success,
    ).toBe(false);

    // 5. Require chunk_merkle_root when hash_mode === 'ome_zarr_chunk_merkle'
    expect(
      PixelogyWorkspaceV1Schema.safeParse({
        ...baseWorkspace,
        raw_assets: [
          {
            ...baseWorkspace.raw_assets[0]!,
            hash_mode: 'ome_zarr_chunk_merkle',
          },
        ],
      }).success,
    ).toBe(false);

    // 6. IntegrityVerdictSchema accepts Rust IntegrityAuditReport directly
    const rustAligned = PixelogyWorkspaceV1Schema.safeParse({
      ...baseWorkspace,
      integrity_verdict: {
        auditor_version: '0.2.0',
        journal_profile: 'nature_portfolio',
        passed: true,
        error_count: 0,
        warning_count: 1,
        info_count: 0,
        findings: [
          {
            rule_id: 'INT-005',
            code: 'INT-005',
            severity: 'warning',
            panel_ids: ['panel_a'],
            message: 'Tight blot crop near membrane edge',
            remediation: 'Include full uncropped membrane in Source Data',
            acknowledged: true,
            acknowledgement_note: 'Membrane edge physically limits vertical margin',
          },
        ],
        duplication_matches: [],
      },
    });
    expect(rustAligned.success).toBe(true);
  });

  it('enforces audit schema hardening: ollama CLI, URL protocol/port, direct_api airgap, proposal review/op bans, non-human overlay accept, duplicate IDs, z1 base64url, and patch word-boundary', () => {
    // 1. ollama allowed in cli_subscription_bridge
    expect(
      AiProviderConfigSchema.safeParse({
        mode: 'cli_subscription_bridge',
        cli: 'ollama',
      }).success,
    ).toBe(true);

    // 2. HTTPS or loopback HTTP + port 1..=65535
    expect(
      AiProviderConfigSchema.safeParse({
        mode: 'direct_api',
        provider: 'openai',
        model: 'gpt-4.1',
        baseUrl: 'http://insecure.example.com/v1',
      }).success,
    ).toBe(false);
    expect(
      AiProviderConfigSchema.safeParse({
        mode: 'local_endpoint',
        runtime: 'ollama',
        baseUrl: 'http://127.0.0.1:0',
        model: 'qwen2.5vl:7b',
      }).success,
    ).toBe(false);
    expect(
      AiProviderConfigSchema.safeParse({
        mode: 'local_endpoint',
        runtime: 'ollama',
        baseUrl: 'http://127.0.0.1:70000',
        model: 'qwen2.5vl:7b',
      }).success,
    ).toBe(false);

    // 3. direct_api disallowed with airgapped_local_only
    expect(
      AiProviderConfigSchema.safeParse({
        mode: 'direct_api',
        provider: 'anthropic',
        model: 'claude-sonnet-4-5',
        privacyTier: 'airgapped_local_only',
      }).success,
    ).toBe(false);

    // 4. Non-proposed AiCopilotProposal requires reviewedAt & reviewedBy; disallows overlay.accept/reject
    const baseProposal = {
      proposalId: 'prop_1',
      targetAssetId: 'raw_1',
      targetDomain: 'overlay' as const,
      actor: { agentId: 'agent_1' },
      summary: 'Summary',
      rationale: 'Rationale',
      createdAt: NOW_ISO,
    };
    expect(
      AiCopilotProposalSchema.safeParse({ ...baseProposal, status: 'accepted' }).success,
    ).toBe(false);
    expect(
      AiCopilotProposalSchema.safeParse({
        ...baseProposal,
        status: 'accepted',
        reviewedAt: NOW_ISO,
        reviewedBy: 'Dr. Scientist',
      }).success,
    ).toBe(true);
    expect(
      AiCopilotProposalSchema.safeParse({
        ...baseProposal,
        proposedRecipeStep: { stepId: 's1', op: 'overlay.accept', params: {} },
      }).success,
    ).toBe(false);
    expect(
      AiCopilotProposalSchema.safeParse({
        ...baseProposal,
        proposedRecipeStep: { stepId: 's1', op: 'overlay.reject', params: {} },
      }).success,
    ).toBe(false);

    // 5. OverlayItemSchema blocks cli_sync / hpc_batch from holding status='accepted'
    for (const actor of ['cli_sync', 'hpc_batch'] as const) {
      expect(
        PixelogyWorkspaceV1Schema.safeParse({
          ...baseWorkspace,
          overlays: [{ ...baseWorkspace.overlays[0]!, actor, status: 'accepted' }],
        }).success,
      ).toBe(false);
    }

    // 6. Duplicate display_groups[].group_id, overlays[].overlay_id, figures[].figureId rejected
    expect(
      PixelogyWorkspaceV1Schema.safeParse({
        ...baseWorkspace,
        display_dag: {
          ...baseWorkspace.display_dag,
          display_groups: [
            baseWorkspace.display_dag.display_groups[0]!,
            baseWorkspace.display_dag.display_groups[0]!,
          ],
        },
      }).success,
    ).toBe(false);
    expect(
      PixelogyWorkspaceV1Schema.safeParse({
        ...baseWorkspace,
        overlays: [baseWorkspace.overlays[0]!, baseWorkspace.overlays[0]!],
      }).success,
    ).toBe(false);
    const sampleFigure = {
      schemaVersion: 'figure-scene-ir-v1' as const,
      figureId: 'fig_dup',
      title: 'Dup Figure',
      journalPreset: 'nature' as const,
      widthMm: 89,
      heightMm: 60,
      panels: [],
    };
    expect(
      PixelogyWorkspaceV1Schema.safeParse({
        ...baseWorkspace,
        figures: [sampleFigure, sampleFigure],
      }).success,
    ).toBe(false);

    // 7. Duplicate popId in FlowCytoGateBacksyncV1Schema & duplicate laneIndex in PStashGelLadderV1Schema
    expect(
      FlowCytoGateBacksyncV1Schema.safeParse({
        type: 'biosuite_selection_sync',
        protocol: 'flowcyto-gate-backsync-v1',
        imageId: 'i1',
        handoffId: 'h1',
        seq: 1,
        interactionState: 'committed',
        totalCells: 10,
        populations: [
          { popId: 1, name: 'A', colorHex: '#FF0000', cellCount: 3 },
          { popId: 1, name: 'B', colorHex: '#00FF00', cellCount: 4 },
        ],
        encoding: 'sparse_u32',
      }).success,
    ).toBe(false);
    expect(
      PStashGelLadderV1Schema.safeParse({
        protocol: 'pstash-gel-ladder-v1',
        sourceApp: 'pStash',
        sourceVersion: '1.0.0',
        handoffId: 'p_dup',
        sentAt: NOW_ISO,
        studyTitle: 'Dup Lane',
        gelConditions: { matrix: 'agarose', percentage: 1.0, buffer: 'TAE', stain: 'SYBR' },
        ladder: { presetId: 'l1', name: 'L1', laneIndex: 1, bandsBp: [1000, 500] },
        lanes: [
          { laneIndex: 1, role: 'ladder', label: 'L1' },
          { laneIndex: 1, role: 'sample', label: 'S1' },
        ],
      }).success,
    ).toBe(false);

    // 8. decodeZ1Handoff rejects invalid base64url characters
    expect(() => decodeZ1Handoff('z1.invalid!@#chars')).toThrow(/non-base64url/i);

    // 9. isForbiddenRetouchOp word-boundary for 'patch' does not flag 'dispatch'
    expect(isForbiddenRetouchOp('retouch.patch')).toBe(true);
    expect(isForbiddenRetouchOp('custom.patch_tool')).toBe(true);
    expect(isForbiddenRetouchOp('workflow.dispatch')).toBe(false);
    expect(isForbiddenRetouchOp('workflow.dispatcher')).toBe(false);
  });
});

describe('InsetCalloutSpec, Spatial Omics & Study Bundle Schemas', () => {
  it('validates InsetCalloutSpec inside FigureSceneIRSchema matching pixelogy-export', () => {
    const callout = InsetCalloutSpecSchema.parse({
      parentPanelId: 'panel_a',
      insetPanelId: 'panel_b',
      cropRectPx: { x: 20, y: 30, width: 64, height: 64 },
    });
    expect(callout.borderColorHex).toBe('#E69F00');
    expect(callout.strokeWidthPt).toBe(0.75);
    expect(callout.connectorLines).toBe(true);

    const fig = FigureSceneIRSchema.parse({
      schemaVersion: 'figure-scene-ir-v1',
      figureId: 'fig_inset_01',
      title: 'Figure 2 Zoom Inset',
      journalPreset: 'nature',
      widthMm: 183,
      heightMm: 90,
      panels: [
        {
          panelId: 'panel_a',
          label: 'a',
          kind: 'micrograph',
          boundsMm: { xMm: 4, yMm: 4, widthMm: 80, heightMm: 80 },
        },
        {
          panelId: 'panel_b',
          label: 'b',
          kind: 'inset_zoom',
          insetParentId: 'panel_a',
          boundsMm: { xMm: 92, yMm: 4, widthMm: 80, heightMm: 80 },
          sourceCropPx: { x: 20, y: 30, width: 64, height: 64 },
        },
      ],
      insetCallouts: [callout],
    });
    expect(fig.insetCallouts).toHaveLength(1);
    expect(fig.insetCallouts[0]?.insetPanelId).toBe('panel_b');
  });

  it('validates SpatialOmicsDatasetSchema, SpatialGeneVectorSchema, and StudyManifestSchema', () => {
    const ds = SpatialOmicsDatasetSchema.parse({
      name: 'visium_mouse_brain',
      modality: 'visium_cyt_assist',
      n_obs: 2,
      n_vars: 2,
      barcodes: ['AAAC-1', 'AAAT-1'],
      var_names: ['Mki67', 'Cd3e'],
      var_ids: ['ENSMUSG1', 'ENSMUSG2'],
      spots: [
        { barcode: 'AAAC-1', x: 100.5, y: 200.25, in_tissue: true, array_row: 1, array_col: 2 },
        { barcode: 'AAAT-1', x: 150.0, y: 240.0, in_tissue: true, array_row: 1, array_col: 3 },
      ],
      raw_counts: {
        name: 'raw_counts',
        n_obs: 2,
        n_vars: 2,
        storage: 'csr',
        is_raw_counts: true,
        data: [5, 12],
        indices: [0, 1],
        indptr: [0, 1, 2],
      },
    });
    expect(ds.raw_counts?.is_raw_counts).toBe(true);

    const gv = SpatialGeneVectorSchema.parse({
      gene_name: 'Mki67',
      gene_id: 'ENSMUSG1',
      var_index: 0,
      layer_name: 'raw_counts',
      is_raw_counts: true,
      barcodes: ['AAAC-1', 'AAAT-1'],
      x: [100.5, 150.0],
      y: [200.25, 240.0],
      values: [5, 0],
      min: 0,
      max: 5,
      mean: 2.5,
      nonzero_count: 1,
    });
    expect(gv.nonzero_count).toBe(1);

    const study = StudyManifestSchema.parse({
      schema_version: STUDY_SCHEMA_VERSION,
      study_id: 'study_ki67_01',
      title: 'Ki-67 Cohort Study',
      created_utc: NOW_ISO,
      updated_utc: NOW_ISO,
      software_version: '0.3.0',
      sources: [
        {
          source_id: 'src_1',
          path: 'raw/slide01.ome.tif',
          format: 'ome_tiff',
          sha256: VALID_SHA256,
          blake3: VALID_BLAKE3,
          byte_len: 1048576,
          dimensions_xyztc: [512, 512, 1, 1, 3],
          read_only: true,
        },
      ],
      human_edited_instances: [
        {
          edit_id: 'edit_1',
          timestamp_utc: NOW_ISO,
          mask_id: 'nuc_mask_1',
          instance_id: 4,
          action: 'split',
          reviewer: 'analyst',
          note: 'Split doublet',
          before_sha256: VALID_SHA256,
          after_sha256: VALID_BLAKE3,
        },
      ],
    });
    expect(study.ruo_flags.research_use_only).toBe(true);
    expect(study.human_edited_instances).toHaveLength(1);
  });
});
