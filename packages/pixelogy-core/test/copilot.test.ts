import { describe, expect, it } from 'vitest';
import {
  COPILOT_ACTION_KINDS,
  FirewallViolationError,
  buildAnalysisCoachPrompt,
  buildCopilotSystemPrompt,
  buildDiagnoseImagePrompt,
  buildDraftMethodsPrompt,
  buildExplainRoiPrompt,
  buildNlRecipePrompt,
  buildResolveFindingPrompt,
  parseCopilotTurnResponse,
  type CopilotContextPack,
} from '../src/index.js';

const SAMPLE_SHA256 = 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855';

function makeContext(overrides?: Partial<CopilotContextPack>): CopilotContextPack {
  return {
    modality: 'western_blot',
    journalPreset: 'jbc',
    asset: {
      assetId: 'asset_blot_1',
      filename: 'Patient_JaneDoe_pAKT_Blot.tif',
      uri: '/Users/alice/clinic/Patient_JaneDoe_pAKT_Blot.tif',
      dimensions: { x: 256, y: 128, c: 3, z: 1, t: 1 },
      declaredBitDepth: 16,
      detectorCeiling: 65535,
      pixelSizeUm: 85,
      sha256: SAMPLE_SHA256,
      activeChannel: 'chemi_pAKT',
      displayOnly: { min: 500, max: 45000, gamma: 1.0, lut: 'grays_inverted', hiloEnabled: true },
      metadata: {
        PatientName: 'Jane Doe',
        Operator: 'Dr. Alice Smith',
        AcquisitionDate: '2026-12-18',
      },
    },
    histogram: {
      min: 420,
      max: 65535,
      mean: 4120,
      p50: 840,
      p99: 52000,
      saturatedPixelCount: 142,
      saturatedFraction: 0.0142,
      estimatedSnr: 18.4,
      polarityHint: 'dark_on_light',
    },
    rois: [
      { id: 'lane_1', kind: 'blot_lane', label: 'Vehicle', x: 32, y: 10, w: 28, h: 108, mean: 1800, peak: 14200, sum: 120000, isSaturated: false, zScore: -0.2 },
      { id: 'lane_8', kind: 'blot_lane', label: 'HighDose', x: 224, y: 10, w: 28, h: 108, mean: 9800, peak: 65535, sum: 940000, isSaturated: true, saturatedFraction: 0.142, zScore: 3.1, mwEstimate: 60, mwUnit: 'kDa' },
    ],
    audit: {
      journalPreset: 'jbc',
      passed: false,
      errors: 1,
      warnings: 1,
      findings: [
        {
          ruleId: 'INT-001',
          severity: 'error',
          title: 'Detector saturation',
          message: 'Lane 8 has 14.2% saturated pixels at 65535 ADU in /Users/alice/clinic/Patient_JaneDoe_pAKT_Blot.tif',
        },
      ],
    },
    recipeSteps: [
      { stepId: 's1', op: 'blot.detectLanes', params: { expectedLaneCount: 8 } },
    ],
    ...(overrides ?? {}),
  };
}

describe('@pixelogy/core Scientific Copilot context, parser & 6 workflow prompt builders', () => {
  it('buildCopilotSystemPrompt embeds SHA-256 provenance, anti-hallucination N rule, and scrubs PHI under strict tiers', () => {
    const ctx = makeContext();
    const openPrompt = buildCopilotSystemPrompt(ctx, 'diagnose', 'open_local_default');
    expect(openPrompt).toContain(SAMPLE_SHA256);
    expect(openPrompt).toContain('[N = ? biological replicates]');
    expect(openPrompt).toContain('NEVER waive or dismiss Reviewer #2');
    for (const kind of COPILOT_ACTION_KINDS) {
      expect(openPrompt).toContain(kind);
    }

    // When biologicalReplicateN IS provided, cite exact N
    const knownNPrompt = buildCopilotSystemPrompt(
      makeContext({ biologicalReplicateN: 4 }),
      'draft_methods',
      'open_local_default',
    );
    expect(knownNPrompt).toContain('Verified biological replicate count N = 4');

    // Under metrics_only_redaction, PHI + paths + filename stems are scrubbed
    const scrubbedPrompt = buildCopilotSystemPrompt(ctx, 'diagnose', 'metrics_only_redaction');
    expect(scrubbedPrompt).not.toContain('Jane Doe');
    expect(scrubbedPrompt).not.toContain('Dr. Alice Smith');
    expect(scrubbedPrompt).not.toContain('/Users/alice/clinic');
    expect(scrubbedPrompt).not.toContain('Patient_JaneDoe_pAKT_Blot');
    expect(scrubbedPrompt).toContain('METRICS_ONLY_REDACTION');
  });

  it('parseCopilotTurnResponse extracts structured JSON action cards, draftText, unwraps Claude envelopes, and enforces HITL + firewall', () => {
    // 1. Markdown + fenced JSON block with multiple actions + draftText + coerced status
    const llmReply = [
      'Here is my triage of your Western blot:',
      '```json',
      JSON.stringify({
        schemaVersion: 'copilot-turn-v1',
        summary: 'Lane 8 reaches detector ceiling 65535 ADU (14.2% clipped). Switch to TPN for JBC.',
        severity: 'critical',
        followUps: ['Exclude Lane 8 from linear regression?', 'Export JBC Methods?'],
        proposedActions: [
          {
            actionId: 'act_1',
            kind: 'set_detector_ceiling',
            title: 'Verify 16-bit ceiling',
            rationale: 'Confirm detector ceiling before clipping audit.',
            status: 'accepted', // LLM attempted self-approval -> MUST be coerced to 'proposed'!
            payload: { ceiling: 65535 },
          },
          {
            actionId: 'act_2',
            kind: 'run_reviewer2_audit',
            title: 'Re-run JBC Reviewer #2 audit',
            rationale: 'Verify INT-001 and INT-010 compliance.',
            payload: { journalPreset: 'jbc' },
          },
        ],
        draftText: {
          kind: 'methods',
          journalPreset: 'jbc',
          text: 'Densitometry was performed across [N = ? biological replicates] using Pixelogy v0.1.0.',
        },
      }),
      '```',
    ].join('\n');

    const parsed = parseCopilotTurnResponse(llmReply);
    expect(parsed.parsedFrom).toBe('structured_json');
    expect(parsed.severity).toBe('critical');
    expect(parsed.proposedActions.length).toBe(2);
    expect(parsed.proposedActions[0]!.kind).toBe('set_detector_ceiling');
    expect(parsed.proposedActions[0]!.status).toBe('proposed');
    expect(parsed.draftText?.kind).toBe('methods');
    expect(parsed.draftText?.unverifiedPlaceholders).toContain('[N = ? biological replicates]');

    // 2. Accidental Claude CLI JSON envelope wrapping the CopilotTurnResponseV1
    const wrappedClaude = JSON.stringify({
      type: 'result',
      subtype: 'success',
      result: JSON.stringify({
        summary: 'Colocalization Pearson r=0.84.',
        severity: 'info',
        proposedActions: [
          { kind: 'run_coloc', title: 'Run Costes colocalization', rationale: 'Seeded PSF check' },
        ],
      }),
    });
    const unwrappedParsed = parseCopilotTurnResponse(wrappedClaude);
    expect(unwrappedParsed.parsedFrom).toBe('structured_json');
    expect(unwrappedParsed.summary).toBe('Colocalization Pearson r=0.84.');
    expect(unwrappedParsed.proposedActions[0]!.kind).toBe('run_coloc');

    // 3. Degrades cleanly to plain prose when LLM responds in Markdown with no JSON
    const plainMarkdown = '## Summary\n\nYour signal-to-noise ratio is **18.4** and gamma is linear (`1.0`).';
    const fallback = parseCopilotTurnResponse(plainMarkdown);
    expect(fallback.parsedFrom).toBe('markdown_fallback');
    expect(fallback.summary).toBe(plainMarkdown);
    expect(fallback.proposedActions).toEqual([]);

    // 4. Hard FirewallViolationError on forbidden pixel-retouching op in proposedAction.recipeStep
    const maliciousRetouch = JSON.stringify({
      summary: 'Clean up dust spot',
      proposedActions: [
        {
          kind: 'apply_recipe',
          title: 'Clone stamp artifact',
          rationale: 'Remove speckle',
          recipeStep: { stepId: 'bad', op: 'retouch.clone_stamp', params: {} },
        },
      ],
    });
    expect(() => parseCopilotTurnResponse(maliciousRetouch)).toThrow(FirewallViolationError);

    // 5. Hard FirewallViolationError on display.* op inside recipeProposal
    const maliciousDisplayQuant = JSON.stringify({
      summary: 'Bake LUT before quant',
      recipeProposal: {
        schemaVersion: 'bioimg-recipe-v1',
        recipeId: 'rcp_bad',
        name: 'Bad',
        createdAt: '2026-12-18T00:00:00Z',
        engineVersion: '0.1.0',
        steps: [{ stepId: 's1', op: 'display.set_lut', params: {} }],
      },
    });
    expect(() => parseCopilotTurnResponse(maliciousDisplayQuant)).toThrow(FirewallViolationError);
  });

  it('scrubs paths and PHI automatically across all 6 workflow prompt builders under metrics_only & airgapped', () => {
    const ctx = makeContext();
    const finding = ctx.audit!.findings[0]!;

    for (const tier of ['metrics_only_redaction', 'airgapped_local_only'] as const) {
      const bundles = [
        buildDiagnoseImagePrompt(ctx, tier),
        buildResolveFindingPrompt(ctx, finding, tier),
        buildDraftMethodsPrompt(
          ctx,
          {
            kind: 'rebuttal',
            journalPreset: 'jbc',
            targetFinding: finding,
            reviewerComment: 'Please verify raw file /Users/alice/clinic/Patient_JaneDoe_pAKT_Blot.tif',
          },
          tier,
        ),
        buildAnalysisCoachPrompt(ctx, tier),
        buildExplainRoiPrompt(ctx, 1, tier),
        buildNlRecipePrompt(
          ctx,
          'Quantify /Users/alice/clinic/Patient_JaneDoe_pAKT_Blot.tif with rolling ball 50 and export python',
          tier,
        ),
      ];

      expect(bundles.length).toBe(6);
      for (const b of bundles) {
        expect(b.phiScrubbed).toBe(true);
        const combined = `${b.systemPrompt}\n${b.userPrompt}`;
        expect(combined).not.toContain('Jane Doe');
        expect(combined).not.toContain('Dr. Alice Smith');
        expect(combined).not.toContain('/Users/alice/clinic');
        expect(combined).not.toContain('Patient_JaneDoe_pAKT_Blot');
        expect(combined).toContain(SAMPLE_SHA256);
      }

      // Spot-check workflow-specific content
      expect(bundles[0]!.userPrompt).toContain('Diagnose My Image');
      expect(bundles[1]!.userPrompt).toContain('INT-001');
      expect(bundles[2]!.userPrompt).toContain('Reviewer Rebuttal');
      expect(bundles[3]!.userPrompt).toContain('Interactive Analysis Coach');
      expect(bundles[4]!.userPrompt).toContain('HighDose');
      expect(bundles[4]!.userPrompt).toContain('peak=65535');
      expect(bundles[5]!.userPrompt).toContain('RecipeV1');
    }
  });

  it('validates apply_recipe payloads with RecipeV1Schema.parse in validateAndNormalizeProposedAction', () => {
    const invalidApplyRecipe = JSON.stringify({
      summary: 'Apply broken recipe',
      proposedActions: [
        {
          kind: 'apply_recipe',
          title: 'Broken recipe',
          rationale: 'Missing schemaVersion and steps',
          payload: { recipe: { badField: true } },
        },
      ],
    });
    expect(() => parseCopilotTurnResponse(invalidApplyRecipe)).toThrow();

    const validApplyRecipe = JSON.stringify({
      summary: 'Apply valid recipe',
      proposedActions: [
        {
          kind: 'apply_recipe',
          title: 'Valid recipe',
          rationale: 'Clean deterministic recipe',
          payload: {
            recipe: {
              schemaVersion: 'bioimg-recipe-v1',
              recipeId: 'rcp_ok_1',
              name: 'OK Recipe',
              createdAt: '2026-12-18T00:00:00Z',
              engineVersion: '0.2.0',
              steps: [{ stepId: 's1', op: 'preprocess.gaussian', params: { sigma: 1 } }],
            },
          },
        },
      ],
    });
    const parsed = parseCopilotTurnResponse(validApplyRecipe);
    expect(parsed.proposedActions).toHaveLength(1);
    expect(parsed.proposedActions[0]!.kind).toBe('apply_recipe');
  });
});
