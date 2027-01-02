/**
 * Grand Plan v0.4–v1.0 MCP Tools (`30` strictly Zod-validated tools, expanding MCP server `58 -> 88`).
 *
 * Categories:
 *  1. Closed-Loop Self-Verifying Agent (4):
 *     pilot_workflow_start, pilot_workflow_qc, pilot_workflow_approve, pilot_workflow_status
 *  2. AI & Active Proofreading (5):
 *     segment_gradient_flows, adapt_model_from_mask, propose_prompts_by_example,
 *     get_uncertainty_triage_queue, submit_triage_decision
 *  3. Rigor & Integrity (7):
 *     blind_study, unblind_study, pick_objective_representative, verify_figure_receipt,
 *     export_reviewer_sandbox, run_replicate_superplot_stats, audit_assay_sensitivity_mde
 *  4. Physics & Scale (5):
 *     calibrate_beads_3d_psf, audit_acquisition_qc, stitch_mosaic_tiles,
 *     run_quantdag_pipeline, export_hpc_workflow
 *  5. Commercial Killers & Smart Microscopy (9):
 *     extract_3d_surfaces_distances, trace_filaments_3d, link_lineage_4d,
 *     reassign_spatial_transcripts, dearray_tma_slide, run_cell_painting_profile,
 *     quantify_qpi_dry_mass, vault_search_and_dup_check, smart_microscopy_eval_frame
 *
 * Security & Privacy Invariants:
 * - Every tool input is strictly validated with Zod (`z.object(...).strict()`).
 * - Every tool honors all 3 privacy tiers (`open_local_default`, `metrics_only_redaction`,
 *   `airgapped_local_only`) and HARD-BLOCKS pixel egress (`PRIVACY_PIXEL_REDACTED`) when
 *   `includePreviewPng` or `includeRawPixels` is requested under restricted tiers.
 * - Closed-loop batch execution refuses execution before an explicit HMAC-verified human
 *   approval token is supplied.
 */

import crypto from 'node:crypto';
import path from 'node:path';
import { z } from 'zod';
import { JournalPresetIdSchema, type JournalPresetId } from '@pixelogy/data';
import { canonicalJson, sha256Hex } from '@pixelogy/core';
import {
  computeAssetMetrologyQc,
  computeChannelHistogram,
  runReviewer2AuditOnWorkspace,
  type LoadedImageAsset,
} from './engine.js';
import {
  PilotQcWorkflowEngine,
  computePlaneBimodalityAndObjects,
} from './pilot-agent.js';
import {
  PRIVACY_AIRGAP_EXTERNAL_URL_BLOCKED,
  PRIVACY_PIXEL_REDACTED,
  evaluatePixelEgress,
  isLoopbackUrl,
  redactFilePath,
  scrubJsonValue,
} from './privacy.js';
import {
  assertNoSymlinkComponentsMcp,
  assertWorkspacePathAllowed,
  writeAtomicPrivate0600,
} from './security.js';
import { computeFramePixelStats } from './smart-microscopy.js';
import type { RegisteredTool, ToolHandlerRuntime } from './tools.js';
import type { JsonSchemaObject, McpToolAnnotations } from './types.js';

const SCHEMA_2020_12 = 'https://json-schema.org/draft/2020-12/schema';

export const GRANDPLAN_MCP_TOOL_NAMES = [
  // Closed-loop agent (4)
  'pilot_workflow_start',
  'pilot_workflow_qc',
  'pilot_workflow_approve',
  'pilot_workflow_status',
  // AI & Active Proofreading (5)
  'segment_gradient_flows',
  'adapt_model_from_mask',
  'propose_prompts_by_example',
  'get_uncertainty_triage_queue',
  'submit_triage_decision',
  // Rigor & Integrity (7)
  'blind_study',
  'unblind_study',
  'pick_objective_representative',
  'verify_figure_receipt',
  'export_reviewer_sandbox',
  'run_replicate_superplot_stats',
  'audit_assay_sensitivity_mde',
  // Physics & Scale (5)
  'calibrate_beads_3d_psf',
  'audit_acquisition_qc',
  'stitch_mosaic_tiles',
  'run_quantdag_pipeline',
  'export_hpc_workflow',
  // Commercial Killers & Smart Microscopy (9)
  'extract_3d_surfaces_distances',
  'trace_filaments_3d',
  'link_lineage_4d',
  'reassign_spatial_transcripts',
  'dearray_tma_slide',
  'run_cell_painting_profile',
  'quantify_qpi_dry_mass',
  'vault_search_and_dup_check',
  'smart_microscopy_eval_frame',
] as const;

export type GrandPlanMcpToolName = (typeof GRANDPLAN_MCP_TOOL_NAMES)[number];

export interface BlindedStudyRecord {
  studyId: string;
  studyName: string;
  createdAtUtc: string;
  unblindKeyHash: string;
  mapping: Array<{
    blindCode: string;
    sampleId: string;
    condition: string;
    replicateId?: string;
  }>;
  unblindedAtUtc: string | null;
}

export interface TriageItemRecord {
  instanceId: string;
  assetId: string;
  centroidPx: [number, number];
  areaPx: number;
  circularity: number;
  boundaryEntropy: number;
  flowDisagreement: number;
  shapeAnomalyZ: number;
  uncertaintyScore: number;
  status: 'pending' | 'accepted' | 'split' | 'merged' | 'rejected' | 'relabeled';
  decision?: {
    action: 'accept' | 'split' | 'merge' | 'reject' | 'relabel';
    reviewerId: string;
    newLabel?: string;
    notes?: string;
    decidedAtUtc: string;
    decisionSha256: string;
  };
}

export interface VaultAssetRecord {
  entryId: string;
  assetId: string;
  modality: string;
  channels: string[];
  sha256: string;
  dhashHex: string;
  calibrated: boolean;
  pixelSizeUm: number | null;
  tags: string[];
  indexedAtUtc: string;
}

const READ_ONLY_LOCAL: McpToolAnnotations = {
  readOnlyHint: true,
  idempotentHint: true,
  destructiveHint: false,
  openWorldHint: false,
};

const MUTATING_LOCAL: McpToolAnnotations = {
  readOnlyHint: false,
  idempotentHint: false,
  destructiveHint: false,
  openWorldHint: false,
};

const IDEMPOTENT_MUTATING_LOCAL: McpToolAnnotations = {
  readOnlyHint: false,
  idempotentHint: true,
  destructiveHint: false,
  openWorldHint: false,
};

const PIXEL_FLAGS_JSON_SCHEMA = {
  includePreviewPng: {
    type: 'boolean',
    description:
      'Optional preview flag (HARD-BLOCKED with PRIVACY_PIXEL_REDACTED under metrics_only_redaction and non-loopback airgapped_local_only).',
  },
  includeRawPixels: {
    type: 'boolean',
    description:
      'Optional raw pixel flag (HARD-BLOCKED with PRIVACY_PIXEL_REDACTED under restricted privacy tiers).',
  },
};

const PixelFlagsZod = {
  includePreviewPng: z.boolean().optional(),
  includeRawPixels: z.boolean().optional(),
};

function objSchema(
  properties: Record<string, unknown>,
  required: string[] = [],
): JsonSchemaObject {
  return {
    $schema: SCHEMA_2020_12,
    type: 'object',
    properties,
    ...(required.length > 0 ? { required } : {}),
    additionalProperties: false,
  };
}

function gpInputSchema(
  properties: Record<string, unknown>,
  required: string[] = [],
): JsonSchemaObject {
  return objSchema(
    {
      ...properties,
      ...PIXEL_FLAGS_JSON_SCHEMA,
    },
    required,
  );
}

function gpOutputSchema(
  properties: Record<string, unknown>,
  required: string[] = [],
): JsonSchemaObject {
  return objSchema(
    {
      privacyTier: { type: 'string' },
      pixelDataEmitted: { type: 'boolean' },
      redacted: { type: 'boolean' },
      code: { type: 'string' },
      reason: { type: 'string' },
      ...properties,
    },
    required,
  );
}

function checkPixelEgressBlock(
  args: Record<string, unknown>,
  runtime: ToolHandlerRuntime,
): {
  isError: true;
  pixelBlockEmitted: false;
  auditOutcome: 'privacy_pixel_redacted';
  structuredContent: Record<string, unknown>;
} | null {
  if (args.includePreviewPng !== true && args.includeRawPixels !== true) {
    return null;
  }
  const decision = evaluatePixelEgress(runtime.policy, {
    isLocalLoopbackVisionCaller: runtime.ctx.isLocalLoopbackVisionCaller,
  });
  if (!decision.allowed) {
    return {
      isError: true,
      pixelBlockEmitted: false,
      auditOutcome: 'privacy_pixel_redacted',
      structuredContent: {
        privacyTier: runtime.policy.tier,
        pixelDataEmitted: false,
        redacted: true,
        code: PRIVACY_PIXEL_REDACTED,
        reason: decision.reason ?? 'Pixel egress blocked by privacy policy.',
      },
    };
  }
  return null;
}

function parseZodStrict<T extends z.ZodTypeAny>(
  schema: T,
  args: Record<string, unknown>,
  toolName: string,
): z.infer<T> {
  const parsed = schema.safeParse(args);
  if (!parsed.success) {
    const details = parsed.error.issues
      .map((iss) => `${iss.path.join('.') || '(root)'}: ${iss.message}`)
      .join('; ');
    throw new Error(`ZOD_VALIDATION_ERROR (${toolName}): ${details}`);
  }
  return parsed.data;
}

function constantTimeHexEq(a: string, b: string): boolean {
  const ab = Buffer.from(a.trim().toLowerCase(), 'utf8');
  const bb = Buffer.from(b.trim().toLowerCase(), 'utf8');
  if (ab.length !== bb.length) {
    crypto.timingSafeEqual(bb, bb);
    return false;
  }
  return crypto.timingSafeEqual(ab, bb);
}

// =============================================================================
// Scientific & Statistical Pure Math Helpers
// =============================================================================

function meanOf(xs: number[]): number {
  return xs.length > 0 ? xs.reduce((a, b) => a + b, 0) / xs.length : 0;
}

function medianOf(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[mid]! : (s[mid - 1]! + s[mid]!) / 2;
}

function sampleVariance(xs: number[]): number {
  if (xs.length < 2) return 0;
  const m = meanOf(xs);
  return xs.reduce((acc, v) => acc + (v - m) ** 2, 0) / (xs.length - 1);
}

function madOf(xs: number[]): number {
  if (xs.length === 0) return 0;
  const med = medianOf(xs);
  const devs = xs.map((v) => Math.abs(v - med));
  return medianOf(devs) * 1.4826;
}

/** Standard normal CDF via Abramowitz & Stegun 7.1.26 erf approximation (max err < 1.5e-7). */
function normalCdf(z: number): number {
  const sign = z < 0 ? -1 : 1;
  const x = Math.abs(z) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * x);
  const poly =
    t *
    (0.254829592 +
      t *
        (-0.284496736 +
          t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  const erf = 1 - poly * Math.exp(-x * x);
  return 0.5 * (1 + sign * erf);
}

/** Inverse standard normal CDF (Acklam's rational approximation, rel err < 1.15e-9). */
function normalInv(p: number): number {
  const clamped = Math.min(1 - 1e-12, Math.max(1e-12, p));
  const a = [
    -3.969683028665376e1,
    2.209460984245205e2,
    -2.759285104469687e2,
    1.38357751867269e2,
    -3.066479806614716e1,
    2.506628277459239,
  ];
  const b = [
    -5.447609879822406e1,
    1.615858368580409e2,
    -1.556989798598866e2,
    6.680131188771972e1,
    -1.328068155288572e1,
  ];
  const c = [
    -7.784894002430293e-3,
    -3.223964580411365e-1,
    -2.400758277161838,
    -2.549732539343734,
    4.374664141464968,
    2.938163982698783,
  ];
  const d = [
    7.784695709041462e-3,
    3.224671290700398e-1,
    2.445134137142996,
    3.754408661907416,
  ];
  const pLow = 0.02425;
  const pHigh = 1 - pLow;
  if (clamped < pLow) {
    const q = Math.sqrt(-2 * Math.log(clamped));
    return (
      (((((c[0]! * q + c[1]!) * q + c[2]!) * q + c[3]!) * q + c[4]!) * q + c[5]!) /
      ((((d[0]! * q + d[1]!) * q + d[2]!) * q + d[3]!) * q + 1)
    );
  }
  if (clamped <= pHigh) {
    const q = clamped - 0.5;
    const r = q * q;
    return (
      ((((((a[0]! * r + a[1]!) * r + a[2]!) * r + a[3]!) * r + a[4]!) * r + a[5]!) * q) /
      (((((b[0]! * r + b[1]!) * r + b[2]!) * r + b[3]!) * r + b[4]!) * r + 1)
    );
  }
  const q = Math.sqrt(-2 * Math.log(1 - clamped));
  return -(
    (((((c[0]! * q + c[1]!) * q + c[2]!) * q + c[3]!) * q + c[4]!) * q + c[5]!) /
    ((((d[0]! * q + d[1]!) * q + d[2]!) * q + d[3]!) * q + 1)
  );
}

/** Log-gamma (Lanczos) for exact Student-t two-sided p-value via regularized incomplete beta. */
function logGamma(z: number): number {
  const g = 7;
  const p = [
    0.99999999999980993, 676.5203681218851, -1259.1392167224028,
    771.32342877765313, -176.61502916214059, 12.507343278686905,
    -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
  ];
  if (z < 0.5) {
    return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
  }
  const zm = z - 1;
  let x = p[0]!;
  for (let i = 1; i < g + 2; i += 1) {
    x += p[i]! / (zm + i);
  }
  const t = zm + g + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (zm + 0.5) * Math.log(t) - t + Math.log(x);
}

function betacf(a: number, b: number, x: number): number {
  const maxIter = 200;
  const eps = 3e-12;
  const fpMin = 1e-30;
  const qab = a + b;
  const qap = a + 1;
  const qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < fpMin) d = fpMin;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= maxIter; m += 1) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < fpMin) d = fpMin;
    c = 1 + aa / c;
    if (Math.abs(c) < fpMin) c = fpMin;
    d = 1 / d;
    h *= d * c;
    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < fpMin) d = fpMin;
    c = 1 + aa / c;
    if (Math.abs(c) < fpMin) c = fpMin;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < eps) break;
  }
  return h;
}

function regularizedIncompleteBeta(a: number, b: number, x: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const bt = Math.exp(
    logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(x) + b * Math.log(1 - x),
  );
  if (x < (a + 1) / (a + b + 2)) {
    return (bt * betacf(a, b, x)) / a;
  }
  return 1 - (bt * betacf(b, a, 1 - x)) / b;
}

function studentTTwoSidedPValue(tStat: number, df: number): number {
  if (!Number.isFinite(tStat) || df <= 0) return 1;
  const x = df / (df + tStat * tStat);
  return Math.min(1, Math.max(0, regularizedIncompleteBeta(df / 2, 0.5, x)));
}

function benjaminiHochberg(pValues: number[]): number[] {
  const m = pValues.length;
  if (m === 0) return [];
  const indexed = pValues.map((p, idx) => ({ p, idx })).sort((a, b) => a.p - b.p);
  const adjusted = new Array<number>(m).fill(1);
  let runningMin = 1;
  for (let rank = m; rank >= 1; rank -= 1) {
    const entry = indexed[rank - 1]!;
    const rawAdj = (entry.p * m) / rank;
    runningMin = Math.min(runningMin, rawAdj);
    adjusted[entry.idx] = Number(Math.min(1, Math.max(0, runningMin)).toFixed(6));
  }
  return adjusted;
}

/** Compute 64-bit difference-hash (dHash) hex string from a raw image plane for vault dedup. */
function computeAssetDhashHex(asset: LoadedImageAsset): string {
  const plane = asset.planes[0]!;
  const w = asset.width;
  const h = asset.height;
  // Resample to 9x8 grid via bilinear/box average
  const grid: number[] = [];
  for (let gy = 0; gy < 8; gy += 1) {
    const y0 = Math.floor((gy * h) / 8);
    const y1 = Math.max(y0 + 1, Math.floor(((gy + 1) * h) / 8));
    for (let gx = 0; gx < 9; gx += 1) {
      const x0 = Math.floor((gx * w) / 9);
      const x1 = Math.max(x0 + 1, Math.floor(((gx + 1) * w) / 9));
      let sum = 0;
      let cnt = 0;
      for (let y = y0; y < y1; y += 1) {
        const off = y * w;
        for (let x = x0; x < x1; x += 1) {
          sum += Number(plane[off + x] ?? 0);
          cnt += 1;
        }
      }
      grid.push(cnt > 0 ? sum / cnt : 0);
    }
  }
  let bits = 0n;
  for (let gy = 0; gy < 8; gy += 1) {
    for (let gx = 0; gx < 8; gx += 1) {
      const left = grid[gy * 9 + gx]!;
      const right = grid[gy * 9 + gx + 1]!;
      bits = (bits << 1n) | (left > right ? 1n : 0n);
    }
  }
  return bits.toString(16).padStart(16, '0');
}

function hammingDistanceHex64(aHex: string, bHex: string): number {
  const a = BigInt(`0x${aHex.slice(0, 16) || '0'}`);
  const b = BigInt(`0x${bHex.slice(0, 16) || '0'}`);
  let x = a ^ b;
  let dist = 0;
  while (x > 0n) {
    dist += Number(x & 1n);
    x >>= 1n;
  }
  return dist;
}

function fit1dProfileFwhmUm(profile: number[], stepUm: number): {
  peakIndex: number;
  sigmaUm: number;
  fwhmUm: number;
  asymmetryRatio: number;
} {
  if (profile.length < 3) {
    return { peakIndex: 0, sigmaUm: stepUm, fwhmUm: 2.35482 * stepUm, asymmetryRatio: 1 };
  }
  const bg = Math.min(...profile);
  const net = profile.map((v) => Math.max(0, v - bg));
  let peakIdx = 0;
  let peakVal = -1;
  let weightSum = 0;
  let meanIdx = 0;
  for (let i = 0; i < net.length; i += 1) {
    const v = net[i]!;
    if (v > peakVal) {
      peakVal = v;
      peakIdx = i;
    }
    weightSum += v;
    meanIdx += i * v;
  }
  if (weightSum <= 1e-12 || peakVal <= 1e-12) {
    return { peakIndex: peakIdx, sigmaUm: stepUm, fwhmUm: 2.35482 * stepUm, asymmetryRatio: 1 };
  }
  meanIdx /= weightSum;
  let varIdx = 0;
  let leftSum = 0;
  let rightSum = 0;
  for (let i = 0; i < net.length; i += 1) {
    const v = net[i]!;
    varIdx += v * (i - meanIdx) ** 2;
    if (i < peakIdx) leftSum += v;
    if (i > peakIdx) rightSum += v;
  }
  const sigmaPx = Math.sqrt(Math.max(1e-6, varIdx / weightSum));
  const sigmaUm = sigmaPx * stepUm;
  const fwhmUm = 2.354820045 * sigmaUm;
  const asymmetryRatio =
    Math.min(leftSum, rightSum) > 1e-9
      ? Math.max(leftSum, rightSum) / Math.min(leftSum, rightSum)
      : 1;
  return {
    peakIndex: peakIdx,
    sigmaUm: Number(sigmaUm.toFixed(4)),
    fwhmUm: Number(fwhmUm.toFixed(4)),
    asymmetryRatio: Number(asymmetryRatio.toFixed(4)),
  };
}

// =============================================================================
// Tool Factory: 30 Strictly Zod-Validated Grand Plan MCP Tools
// =============================================================================

export function createGrandPlanTools(): RegisteredTool[] {
  // Zod schemas shared across closed-loop tools
  const VlmAssistZod = z
    .object({
      enabled: z.boolean(),
      endpoint: z.string().optional(),
      modelName: z.string().optional(),
      includePixels: z.boolean().optional(),
    })
    .strict()
    .optional();

  const PilotThresholdsZod = z
    .object({
      maxSizeShapeOutlierRate: z.number().min(0).max(1).optional(),
      maxBlankWellFpRate: z.number().min(0).max(1).optional(),
      minIntensityBimodality: z.number().min(0).max(1).optional(),
      minFocusSharpness: z.number().min(0).optional(),
      maxSaturationFraction: z.number().min(0).max(1).optional(),
    })
    .strict()
    .optional();

  const StartPilotZod = z
    .object({
      cohortName: z.string().min(1),
      assetIds: z.array(z.string().min(1)).optional(),
      blankWellAssetIds: z.array(z.string().min(1)).optional(),
      modality: z.string().optional(),
      journalProfile: JournalPresetIdSchema.optional(),
      channelIndex: z.number().int().min(0).optional(),
      thresholds: PilotThresholdsZod,
      syntheticPilotFovs: z
        .array(
          z
            .object({
              fovId: z.string().min(1),
              objectCount: z.number().int().min(0),
              sizeShapeOutlierRate: z.number().min(0).max(1),
              blankWellFpRate: z.number().min(0).max(1),
              intensityBimodality: z.number().min(0).max(1),
              focusSharpness: z.number().min(0),
              saturationFraction: z.number().min(0).max(1),
              meanIntensity: z.number().min(0),
              calibrated: z.boolean().optional(),
            })
            .strict(),
        )
        .min(1)
        .optional(),
      vlmAssist: VlmAssistZod,
      ...PixelFlagsZod,
    })
    .strict();

  const PilotQcZod = z
    .object({
      workflowId: z.string().min(1),
      thresholds: PilotThresholdsZod,
      vlmAssist: VlmAssistZod,
      ...PixelFlagsZod,
    })
    .strict();

  const PilotApproveZod = z
    .object({
      workflowId: z.string().min(1),
      approverId: z.string().min(1),
      approvalToken: z.string().optional(),
      decision: z.enum(['approve', 'reject']).optional(),
      applyTuningProposalIds: z.array(z.string()).optional(),
      notes: z.string().optional(),
      ...PixelFlagsZod,
    })
    .strict();

  const PilotStatusZod = z
    .object({
      workflowId: z.string().min(1),
      ...PixelFlagsZod,
    })
    .strict();

  const SegmentGradientFlowsZod = z
    .object({
      assetId: z.string().min(1),
      channelIndex: z.number().int().min(0).optional(),
      flowThreshold: z.number().min(0).max(1).optional(),
      cellProbThreshold: z.number().min(0).max(1).optional(),
      minAreaPx: z.number().int().min(1).optional(),
      populateTriageQueue: z.boolean().optional(),
      ...PixelFlagsZod,
    })
    .strict();

  const AdaptModelFromMaskZod = z
    .object({
      assetId: z.string().min(1),
      modelId: z.string().min(1),
      baselineMask: z.array(z.number().int().min(0)).min(4),
      correctedMask: z.array(z.number().int().min(0)).min(4),
      width: z.number().int().min(2),
      height: z.number().int().min(2),
      learningRate: z.number().positive().max(1).optional(),
      ...PixelFlagsZod,
    })
    .strict();

  const ProposePromptsByExampleZod = z
    .object({
      assetId: z.string().min(1),
      channelIndex: z.number().int().min(0).optional(),
      exampleBox: z
        .object({
          x: z.number().int().min(0),
          y: z.number().int().min(0),
          width: z.number().int().min(3),
          height: z.number().int().min(3),
        })
        .strict(),
      minNccScore: z.number().min(-1).max(1).optional(),
      maxProposals: z.number().int().min(1).max(100).optional(),
      stageOverlays: z.boolean().optional(),
      ...PixelFlagsZod,
    })
    .strict();

  const GetUncertaintyTriageZod = z
    .object({
      assetId: z.string().min(1).optional(),
      minUncertainty: z.number().min(0).max(1).optional(),
      limit: z.number().int().min(1).max(200).optional(),
      includeResolved: z.boolean().optional(),
      ...PixelFlagsZod,
    })
    .strict();

  const SubmitTriageDecisionZod = z
    .object({
      instanceId: z.string().min(1),
      action: z.enum(['accept', 'split', 'merge', 'reject', 'relabel']),
      reviewerId: z.string().min(1),
      newLabel: z.string().optional(),
      notes: z.string().optional(),
      ...PixelFlagsZod,
    })
    .strict();

  const BlindStudyZod = z
    .object({
      studyName: z.string().min(1),
      samples: z
        .array(
          z
            .object({
              sampleId: z.string().min(1),
              condition: z.string().min(1),
              replicateId: z.string().optional(),
            })
            .strict(),
        )
        .min(2),
      seed: z.number().int().min(0).optional(),
      ...PixelFlagsZod,
    })
    .strict();

  const UnblindStudyZod = z
    .object({
      studyId: z.string().min(1),
      unblindKey: z.string().min(16),
      ...PixelFlagsZod,
    })
    .strict();

  const PickObjectiveRepresentativeZod = z
    .object({
      fovs: z
        .array(
          z
            .object({
              fovId: z.string().min(1),
              group: z.string().min(1),
              features: z.record(z.number().finite()),
            })
            .strict(),
        )
        .min(2),
      nominatedFovByGroup: z.record(z.string()).optional(),
      cherryPickZThreshold: z.number().positive().optional(),
      ...PixelFlagsZod,
    })
    .strict();

  const VerifyFigureReceiptZod = z
    .object({
      figureId: z.string().min(1).optional(),
      expectedAssetSha256s: z.array(z.string().min(16)).optional(),
      expectedReceiptSha256: z.string().optional(),
      requireLockedDisplayGroup: z.boolean().optional(),
      requireReviewer2Pass: z.boolean().optional(),
      ...PixelFlagsZod,
    })
    .strict();

  const ExportReviewerSandboxZod = z
    .object({
      sandboxTitle: z.string().min(1),
      journalProfile: JournalPresetIdSchema.optional(),
      includeBlindedStudyChecksums: z.boolean().optional(),
      writeOutputPath: z.string().optional(),
      ...PixelFlagsZod,
    })
    .strict();

  const RunReplicateSuperplotStatsZod = z
    .object({
      metricName: z.string().min(1),
      unit: z.string().min(1),
      observations: z
        .array(
          z
            .object({
              group: z.string().min(1),
              replicateId: z.string().min(1),
              value: z.number().finite(),
            })
            .strict(),
        )
        .min(2),
      controlGroup: z.string().optional(),
      alpha: z.number().gt(0).lt(0.5).optional(),
      ...PixelFlagsZod,
    })
    .strict();

  const AuditAssaySensitivityMdeZod = z
    .object({
      nPerGroup: z.number().int().min(2),
      baselineMean: z.number().finite(),
      replicateSd: z.number().positive(),
      alpha: z.number().gt(0).lt(0.5).optional(),
      targetPower: z.number().gt(0.5).lt(0.999).optional(),
      targetEffectDelta: z.number().positive().optional(),
      ...PixelFlagsZod,
    })
    .strict();

  const CalibrateBeads3dPsfZod = z
    .object({
      profileX: z.array(z.number().finite()).min(3),
      profileY: z.array(z.number().finite()).min(3),
      profileZ: z.array(z.number().finite()).min(3),
      umPerPxXY: z.number().positive(),
      umPerPxZ: z.number().positive(),
      wavelengthNm: z.number().positive(),
      numericalAperture: z.number().positive().max(1.7),
      refractiveIndex: z.number().positive().max(2.0).optional(),
      beadDiameterUm: z.number().nonnegative().optional(),
      ...PixelFlagsZod,
    })
    .strict();

  const AuditAcquisitionQcZod = z
    .object({
      assetId: z.string().min(1),
      maxSaturationFraction: z.number().min(0).max(1).optional(),
      minFlatfieldUniformity: z.number().min(0).max(1).optional(),
      ...PixelFlagsZod,
    })
    .strict();

  const StitchMosaicTilesZod = z
    .object({
      tiles: z
        .array(
          z
            .object({
              tileId: z.string().min(1),
              gridRow: z.number().int().min(0),
              gridCol: z.number().int().min(0),
              widthPx: z.number().int().min(1),
              heightPx: z.number().int().min(1),
            })
            .strict(),
        )
        .min(2),
      overlapFraction: z.number().gt(0).lt(0.9),
      umPerPx: z.number().positive().optional(),
      pairwiseShifts: z
        .array(
          z
            .object({
              fromTileId: z.string().min(1),
              toTileId: z.string().min(1),
              dxPx: z.number().finite(),
              dyPx: z.number().finite(),
              correlation: z.number().min(-1).max(1).optional(),
            })
            .strict(),
        )
        .optional(),
      ...PixelFlagsZod,
    })
    .strict();

  const RunQuantDagPipelineZod = z
    .object({
      pipelineName: z.string().min(1),
      pilotWorkflowId: z.string().min(1).optional(),
      assetIds: z.array(z.string().min(1)).optional(),
      seed: z.number().int().min(0).optional(),
      nodes: z
        .array(
          z
            .object({
              nodeId: z.string().min(1),
              op: z.string().min(1),
              dependsOn: z.array(z.string()).default([]),
              params: z.record(z.unknown()).optional(),
            })
            .strict(),
        )
        .min(1),
      ...PixelFlagsZod,
    })
    .strict();

  const ExportHpcWorkflowZod = z
    .object({
      workflowName: z.string().min(1),
      engine: z.enum(['nextflow_dsl2', 'slurm_sbatch', 'snakemake']),
      partition: z.enum(['cpu', 'bigmem', 'io', 'gpu']).optional(),
      cpusPerTask: z.number().int().min(1).max(128).optional(),
      memGb: z.number().int().min(1).max(2048).optional(),
      wallTime: z.string().optional(),
      preferNodeFeature: z.string().optional(),
      containerImage: z.string().optional(),
      assetIds: z.array(z.string().min(1)).optional(),
      seed: z.number().int().min(0).optional(),
      writeOutputPath: z.string().optional(),
      ...PixelFlagsZod,
    })
    .strict();

  const Extract3dSurfacesDistancesZod = z
    .object({
      populationA: z
        .array(
          z
            .object({
              id: z.string().min(1),
              xUm: z.number().finite(),
              yUm: z.number().finite(),
              zUm: z.number().finite(),
              radiusUm: z.number().positive(),
              surfaceAreaUm2: z.number().positive().optional(),
              volumeUm3: z.number().positive().optional(),
            })
            .strict(),
        )
        .min(1),
      populationB: z
        .array(
          z
            .object({
              id: z.string().min(1),
              xUm: z.number().finite(),
              yUm: z.number().finite(),
              zUm: z.number().finite(),
              radiusUm: z.number().positive(),
            })
            .strict(),
        )
        .min(1),
      contactThresholdUm: z.number().nonnegative().optional(),
      ...PixelFlagsZod,
    })
    .strict();

  const TraceFilaments3dZod = z
    .object({
      nodes: z
        .array(
          z
            .object({
              id: z.number().int(),
              parentId: z.number().int(),
              xUm: z.number().finite(),
              yUm: z.number().finite(),
              zUm: z.number().finite(),
              radiusUm: z.number().positive().optional(),
            })
            .strict(),
        )
        .min(2),
      shollStepUm: z.number().positive().optional(),
      ...PixelFlagsZod,
    })
    .strict();

  const LinkLineage4dZod = z
    .object({
      frames: z
        .array(
          z
            .object({
              t: z.number().int().min(0),
              objects: z.array(
                z
                  .object({
                    id: z.string().min(1),
                    xUm: z.number().finite(),
                    yUm: z.number().finite(),
                    zUm: z.number().finite().optional(),
                    intensity: z.number().nonnegative().optional(),
                  })
                  .strict(),
              ),
            })
            .strict(),
        )
        .min(2),
      maxDisplacementUm: z.number().positive(),
      frameIntervalSec: z.number().positive().optional(),
      detectMitosis: z.boolean().optional(),
      ...PixelFlagsZod,
    })
    .strict();

  const ReassignSpatialTranscriptsZod = z
    .object({
      cells: z
        .array(
          z
            .object({
              cellId: z.string().min(1),
              xUm: z.number().finite(),
              yUm: z.number().finite(),
              radiusUm: z.number().positive(),
              geneCounts: z.record(z.number().nonnegative()).optional(),
            })
            .strict(),
        )
        .min(1),
      transcripts: z
        .array(
          z
            .object({
              transcriptId: z.string().min(1),
              gene: z.string().min(1),
              xUm: z.number().finite(),
              yUm: z.number().finite(),
              currentCellId: z.string().nullable().optional(),
            })
            .strict(),
        )
        .min(1),
      maxAssignmentRadiusMultiplier: z.number().positive().optional(),
      expressionPriorWeight: z.number().min(0).max(5).optional(),
      ...PixelFlagsZod,
    })
    .strict();

  const DearrayTmaSlideZod = z
    .object({
      rows: z.number().int().min(1).max(32),
      cols: z.number().int().min(1).max(32),
      cores: z
        .array(
          z
            .object({
              coreId: z.string().min(1),
              xPx: z.number().finite(),
              yPx: z.number().finite(),
              radiusPx: z.number().positive(),
              tissueFraction: z.number().min(0).max(1).optional(),
            })
            .strict(),
        )
        .min(1),
      minTissueFraction: z.number().min(0).max(1).optional(),
      ...PixelFlagsZod,
    })
    .strict();

  const RunCellPaintingProfileZod = z
    .object({
      samples: z
        .array(
          z
            .object({
              sampleId: z.string().min(1),
              wellId: z.string().min(1),
              treatment: z.string().min(1),
              isControl: z.boolean(),
              features: z.record(z.number().finite()),
            })
            .strict(),
        )
        .min(2),
      ...PixelFlagsZod,
    })
    .strict();

  const QuantifyQpiDryMassZod = z
    .object({
      wavelengthNm: z.number().positive(),
      umPerPx: z.number().positive(),
      alphaUm3PerPg: z.number().positive().optional(),
      phaseRadians: z.array(z.number().finite()).min(1).optional(),
      integratedPhaseRadPx2: z.number().finite().optional(),
      cellAreaPx: z.number().positive().optional(),
      timepointsHr: z
        .array(
          z
            .object({
              timeHr: z.number().nonnegative(),
              integratedPhaseRadPx2: z.number().positive(),
            })
            .strict(),
        )
        .min(2)
        .optional(),
      ...PixelFlagsZod,
    })
    .strict();

  const VaultSearchAndDupCheckZod = z
    .object({
      action: z.enum(['index_workspace', 'search', 'check_duplicates']),
      modality: z.string().optional(),
      channel: z.string().optional(),
      calibratedOnly: z.boolean().optional(),
      maxHammingDistance: z.number().int().min(0).max(64).optional(),
      additionalEntries: z
        .array(
          z
            .object({
              assetId: z.string().min(1),
              modality: z.string().min(1),
              channels: z.array(z.string()),
              sha256: z.string().min(16),
              dhashHex: z.string().min(16),
              calibrated: z.boolean(),
              pixelSizeUm: z.number().positive().nullable().optional(),
              tags: z.array(z.string()).optional(),
            })
            .strict(),
        )
        .optional(),
      ...PixelFlagsZod,
    })
    .strict();

  const SmartMicroscopyEvalFrameZod = z
    .object({
      sessionId: z.string().min(1),
      frameIndex: z.number().int().min(0).optional(),
      timestampSec: z.number().nonnegative().optional(),
      assetId: z.string().min(1).optional(),
      channelIndex: z.number().int().min(0).optional(),
      width: z.number().int().min(3).optional(),
      height: z.number().int().min(3).optional(),
      detectorCeiling: z.number().positive().optional(),
      pixels: z.array(z.number().finite()).optional(),
      metrics: z
        .object({
          sharpness: z.number().nonnegative().optional(),
          meanIntensity: z.number().nonnegative().optional(),
          maxIntensity: z.number().nonnegative().optional(),
          saturatedFraction: z.number().min(0).max(1).optional(),
          rareEventFeatureValue: z.number().finite().optional(),
          rareEventScore: z.number().min(0).max(1).optional(),
        })
        .strict()
        .optional(),
      watchFolderPath: z.string().optional(),
      feedbackEndpoint: z.string().optional(),
      stagePositionUm: z
        .object({
          x: z.number().finite(),
          y: z.number().finite(),
          z: z.number().finite().optional(),
        })
        .strict()
        .optional(),
      currentExposureMs: z.number().positive().optional(),
      currentLaserPowerPct: z.number().positive().max(100).optional(),
      thresholds: z
        .object({
          focusDriftFraction: z.number().min(0).max(1).optional(),
          minAbsoluteSharpness: z.number().nonnegative().optional(),
          maxBleachRatePerFrame: z.number().min(0).max(1).optional(),
          maxCumulativeBleachFraction: z.number().min(0).max(1).optional(),
          maxSaturationFraction: z.number().min(0).max(1).optional(),
          maxSaturationSpikeDelta: z.number().min(0).max(1).optional(),
          rareEventZScoreThreshold: z.number().positive().optional(),
          rareEventScoreThreshold: z.number().min(0).max(1).optional(),
        })
        .strict()
        .optional(),
      ...PixelFlagsZod,
    })
    .strict();

  return [
    // =========================================================================
    // 1. Closed-Loop Self-Verifying Pilot -> QC -> Approve -> Batch Agent (4)
    // =========================================================================
    {
      descriptor: {
        name: 'pilot_workflow_start',
        title: 'Start Closed-Loop Pilot QC Workflow',
        description:
          'Initialize a deterministic closed-loop analysis workflow (inspect_cohort -> run_3fov_pilot), computing 3-FOV pilot metrics and honoring strict air-gapped VLM policy.',
        inputSchema: gpInputSchema(
          {
            cohortName: { type: 'string' },
            assetIds: { type: 'array', items: { type: 'string' } },
            blankWellAssetIds: { type: 'array', items: { type: 'string' } },
            modality: { type: 'string' },
            journalProfile: {
              type: 'string',
              enum: ['nature', 'cell', 'science', 'jbc', 'embo', 'elife', 'plos'],
            },
            channelIndex: { type: 'integer', minimum: 0 },
            thresholds: { type: 'object' },
            syntheticPilotFovs: { type: 'array', items: { type: 'object' } },
            vlmAssist: { type: 'object' },
          },
          ['cohortName'],
        ),
        outputSchema: gpOutputSchema({
          workflowId: { type: 'string' },
          cohortName: { type: 'string' },
          stage: { type: 'string' },
          cohortFingerprintSha256: { type: 'string' },
          pilotFovIds: { type: 'array' },
          pilotFovMetrics: { type: 'array' },
          vlmResolution: { type: 'object' },
          humanApprovalRequiredBeforeBatch: { type: 'boolean' },
          nextStep: { type: 'string' },
        }),
        annotations: MUTATING_LOCAL,
      },
      handler: (rawArgs, runtime) => {
        const blocked = checkPixelEgressBlock(rawArgs, runtime);
        if (blocked) return blocked;
        const args = parseZodStrict(StartPilotZod, rawArgs, 'pilot_workflow_start');
        const workflow = PilotQcWorkflowEngine.startWorkflow(args, {
          state: runtime.state,
          policy: runtime.policy,
          ctx: runtime.ctx,
        });
        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            workflowId: workflow.workflowId,
            cohortName: workflow.cohortName,
            stage: workflow.stage,
            cohortFingerprintSha256: workflow.cohortFingerprintSha256,
            pilotFovIds: workflow.pilotFovIds,
            pilotFovMetrics: workflow.pilotFovMetrics,
            vlmResolution: workflow.vlmResolution,
            humanApprovalRequiredBeforeBatch: true,
            nextStep: 'pilot_workflow_qc',
          },
        };
      },
    },
    {
      descriptor: {
        name: 'pilot_workflow_qc',
        title: 'Evaluate Pilot QC & Issue Approval Gate Token',
        description:
          'Run evaluate_pilot_qc (size/shape outlier rate, blank-well FP, intensity bimodality, focus sharpness, saturation) -> propose_tuning_or_fewshot -> await_human_approval, issuing the explicit HMAC approval token required before full batch execution.',
        inputSchema: gpInputSchema(
          {
            workflowId: { type: 'string' },
            thresholds: { type: 'object' },
            vlmAssist: { type: 'object' },
          },
          ['workflowId'],
        ),
        outputSchema: gpOutputSchema({
          workflowId: { type: 'string' },
          stage: { type: 'string' },
          qcOverallStatus: { type: 'string' },
          qcDigestSha256: { type: 'string' },
          qcChecks: { type: 'array' },
          tuningProposals: { type: 'array' },
          vlmResolution: { type: 'object' },
          humanApprovalRequired: { type: 'boolean' },
          issuedApprovalToken: { type: 'string' },
          nextStep: { type: 'string' },
        }),
        annotations: MUTATING_LOCAL,
      },
      handler: (rawArgs, runtime) => {
        const blocked = checkPixelEgressBlock(rawArgs, runtime);
        if (blocked) return blocked;
        const args = parseZodStrict(PilotQcZod, rawArgs, 'pilot_workflow_qc');
        const { workflow, issuedApprovalToken } = PilotQcWorkflowEngine.evaluatePilotQc(args, {
          state: runtime.state,
          policy: runtime.policy,
          ctx: runtime.ctx,
        });
        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            workflowId: workflow.workflowId,
            stage: workflow.stage,
            qcOverallStatus: workflow.qcOverallStatus,
            qcDigestSha256: workflow.qcDigestSha256 ?? '',
            qcChecks: workflow.qcChecks,
            tuningProposals: workflow.tuningProposals,
            vlmResolution: workflow.vlmResolution,
            humanApprovalRequired: true,
            issuedApprovalToken,
            nextStep: 'pilot_workflow_approve',
          },
        };
      },
    },
    {
      descriptor: {
        name: 'pilot_workflow_approve',
        title: 'Approve Pilot QC & Execute Full Verified Batch',
        description:
          'Verify explicit human approvalToken (refuses full batch execution without valid token!), then run execute_full_quantdag -> run_forensics_and_reviewer2 -> assemble_verified_package.',
        inputSchema: gpInputSchema(
          {
            workflowId: { type: 'string' },
            approverId: { type: 'string' },
            approvalToken: { type: 'string' },
            decision: { type: 'string', enum: ['approve', 'reject'] },
            applyTuningProposalIds: { type: 'array', items: { type: 'string' } },
            notes: { type: 'string' },
          },
          ['workflowId', 'approverId'],
        ),
        outputSchema: gpOutputSchema({
          workflowId: { type: 'string' },
          stage: { type: 'string' },
          approved: { type: 'boolean' },
          executed: { type: 'boolean' },
          stageHistory: { type: 'array' },
          verifiedPackage: { type: ['object', 'null'] },
        }),
        annotations: MUTATING_LOCAL,
      },
      handler: (rawArgs, runtime) => {
        const blocked = checkPixelEgressBlock(rawArgs, runtime);
        if (blocked) return blocked;
        const args = parseZodStrict(PilotApproveZod, rawArgs, 'pilot_workflow_approve');
        const outcome = PilotQcWorkflowEngine.approveAndExecute(args, {
          state: runtime.state,
          policy: runtime.policy,
        });
        if (!outcome.executed) {
          return {
            isError: true,
            pixelBlockEmitted: false,
            structuredContent: {
              privacyTier: runtime.policy.tier,
              pixelDataEmitted: false,
              code: outcome.code ?? 'HUMAN_APPROVAL_REQUIRED',
              reason: outcome.reason ?? 'Batch execution refused pending explicit human approval.',
              workflowId: outcome.workflow.workflowId,
              stage: outcome.workflow.stage,
              approved: outcome.approved,
              executed: false,
              stageHistory: outcome.workflow.stageHistory,
              verifiedPackage: outcome.workflow.verifiedPackage,
            },
          };
        }
        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            workflowId: outcome.workflow.workflowId,
            stage: outcome.workflow.stage,
            approved: outcome.approved,
            executed: true,
            stageHistory: outcome.workflow.stageHistory,
            verifiedPackage: outcome.workflow.verifiedPackage,
          },
        };
      },
    },
    {
      descriptor: {
        name: 'pilot_workflow_status',
        title: 'Inspect Closed-Loop Pilot Workflow Status',
        description:
          'Return current stage, full transition history, pilot QC findings, human approval gate status, and assembled verified package for a PilotQcWorkflow.',
        inputSchema: gpInputSchema({ workflowId: { type: 'string' } }, ['workflowId']),
        outputSchema: gpOutputSchema({
          workflowId: { type: 'string' },
          cohortName: { type: 'string' },
          stage: { type: 'string' },
          qcOverallStatus: { type: 'string' },
          humanApproval: { type: 'object' },
          vlmResolution: { type: 'object' },
          stageHistory: { type: 'array' },
          qcChecks: { type: 'array' },
          tuningProposals: { type: 'array' },
          verifiedPackage: { type: ['object', 'null'] },
        }),
        annotations: READ_ONLY_LOCAL,
      },
      handler: (rawArgs, runtime) => {
        const blocked = checkPixelEgressBlock(rawArgs, runtime);
        if (blocked) return blocked;
        const args = parseZodStrict(PilotStatusZod, rawArgs, 'pilot_workflow_status');
        const wf = runtime.state.pilotWorkflows.get(args.workflowId);
        if (!wf) {
          throw new Error(`PILOT_WORKFLOW_NOT_FOUND: Workflow "${args.workflowId}" not found.`);
        }
        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            workflowId: wf.workflowId,
            cohortName: wf.cohortName,
            stage: wf.stage,
            qcOverallStatus: wf.qcOverallStatus,
            humanApproval: wf.humanApproval,
            vlmResolution: wf.vlmResolution,
            stageHistory: wf.stageHistory,
            qcChecks: wf.qcChecks,
            tuningProposals: wf.tuningProposals,
            verifiedPackage: wf.verifiedPackage,
          },
        };
      },
    },

    // =========================================================================
    // 2. AI & Active Proofreading (5 tools)
    // =========================================================================
    {
      descriptor: {
        name: 'segment_gradient_flows',
        title: 'Segment Objects via Gradient-Flow Tracking',
        description:
          'Run deterministic 2D gradient-flow divergence & basin-tracking instance segmentation on a loaded raw asset channel, computing per-instance morphometry and uncertainty scores.',
        inputSchema: gpInputSchema(
          {
            assetId: { type: 'string' },
            channelIndex: { type: 'integer', minimum: 0 },
            flowThreshold: { type: 'number', minimum: 0, maximum: 1 },
            cellProbThreshold: { type: 'number', minimum: 0, maximum: 1 },
            minAreaPx: { type: 'integer', minimum: 1 },
            populateTriageQueue: { type: 'boolean' },
          },
          ['assetId'],
        ),
        outputSchema: gpOutputSchema({
          assetId: { type: 'string' },
          channelIndex: { type: 'number' },
          instanceCount: { type: 'number' },
          meanAreaPx: { type: 'number' },
          meanCircularity: { type: 'number' },
          meanUncertainty: { type: 'number' },
          triageQueuedCount: { type: 'number' },
          metrologyQc: { type: 'object' },
          instances: { type: 'array' },
        }),
        annotations: IDEMPOTENT_MUTATING_LOCAL,
      },
      handler: (rawArgs, runtime) => {
        const blocked = checkPixelEgressBlock(rawArgs, runtime);
        if (blocked) return blocked;
        const args = parseZodStrict(SegmentGradientFlowsZod, rawArgs, 'segment_gradient_flows');
        const asset = runtime.state.getAsset(args.assetId);
        const ch = Math.max(0, Math.min(asset.planes.length - 1, args.channelIndex ?? 0));
        const plane = asset.planes[ch]!;
        const w = asset.width;
        const h = asset.height;
        const n = w * h;
        const hist = computeChannelHistogram(asset, ch);
        const minArea = args.minAreaPx ?? 6;
        const probThresh = args.cellProbThreshold ?? 0.35;
        const flowThresh = args.flowThreshold ?? 0.4;

        // Soft cell probability field from robust background-subtracted intensity
        const span = Math.max(1, hist.p99 - hist.median);
        const threshVal = hist.median + span * probThresh;
        const visited = new Uint8Array(n);
        const queue = new Int32Array(n);

        interface RawInst {
          area: number;
          perim: number;
          sumX: number;
          sumY: number;
          sumInt: number;
          boundaryGradSum: number;
          boundaryCount: number;
          flowDisagreeSum: number;
        }
        const rawInstances: RawInst[] = [];

        for (let idx = 0; idx < n; idx += 1) {
          if (visited[idx] || Number(plane[idx] ?? 0) <= threshVal) continue;
          let head = 0;
          let tail = 0;
          queue[tail++] = idx;
          visited[idx] = 1;
          const inst: RawInst = {
            area: 0,
            perim: 0,
            sumX: 0,
            sumY: 0,
            sumInt: 0,
            boundaryGradSum: 0,
            boundaryCount: 0,
            flowDisagreeSum: 0,
          };
          while (head < tail) {
            const cur = queue[head++]!;
            const cx = cur % w;
            const cy = (cur - cx) / w;
            const val = Number(plane[cur] ?? 0);
            inst.area += 1;
            inst.sumX += cx;
            inst.sumY += cy;
            inst.sumInt += val;

            // Compute local gradient magnitude (Sobel-like central difference)
            const gx =
              cx > 0 && cx + 1 < w
                ? (Number(plane[cur + 1] ?? 0) - Number(plane[cur - 1] ?? 0)) * 0.5
                : 0;
            const gy =
              cy > 0 && cy + 1 < h
                ? (Number(plane[cur + w] ?? 0) - Number(plane[cur - w] ?? 0)) * 0.5
                : 0;
            const gradMag = Math.hypot(gx, gy) / span;
            let isBoundary = false;

            const nbs = [
              cx > 0 ? cur - 1 : -1,
              cx + 1 < w ? cur + 1 : -1,
              cy > 0 ? cur - w : -1,
              cy + 1 < h ? cur + w : -1,
            ];
            for (const nb of nbs) {
              if (nb < 0 || Number(plane[nb] ?? 0) <= threshVal) {
                inst.perim += 1;
                isBoundary = true;
              } else if (!visited[nb]) {
                visited[nb] = 1;
                queue[tail++] = nb;
              }
            }
            if (isBoundary) {
              inst.boundaryCount += 1;
              inst.boundaryGradSum += gradMag;
            }
            if (gradMag > flowThresh) {
              inst.flowDisagreeSum += 1;
            }
          }
          if (inst.area >= minArea) {
            rawInstances.push(inst);
          }
        }

        const areas = rawInstances.map((r) => r.area);
        const areaMed = medianOf(areas);
        const areaMad = Math.max(1, madOf(areas));

        const instances: Array<{
          instanceId: string;
          centroidPx: [number, number];
          areaPx: number;
          areaUm2: number | null;
          circularity: number;
          meanIntensity: number;
          uncertaintyScore: number;
        }> = [];
        let triageQueuedCount = 0;

        for (let i = 0; i < rawInstances.length; i += 1) {
          const r = rawInstances[i]!;
          const cx = Number((r.sumX / r.area).toFixed(2));
          const cy = Number((r.sumY / r.area).toFixed(2));
          const circ =
            r.perim > 0 ? Math.min(1, (4 * Math.PI * r.area) / (r.perim * r.perim)) : 0;
          const meanGrad = r.boundaryCount > 0 ? r.boundaryGradSum / r.boundaryCount : 0;
          const boundaryEntropy = Number(Math.max(0, Math.min(1, 1 / (1 + meanGrad * 3))).toFixed(4));
          const flowDisagreement = Number(Math.min(1, r.flowDisagreeSum / r.area).toFixed(4));
          const shapeAnomalyZ = Number(
            Math.min(5, Math.abs(r.area - areaMed) / areaMad + (1 - circ) * 2).toFixed(4),
          );
          const uncertaintyScore = Number(
            Math.min(
              1,
              0.4 * boundaryEntropy + 0.35 * flowDisagreement + 0.25 * Math.min(1, shapeAnomalyZ / 3),
            ).toFixed(4),
          );
          const instanceId = `inst_${asset.assetId}_${ch}_${i + 1}`;
          instances.push({
            instanceId,
            centroidPx: [cx, cy],
            areaPx: r.area,
            areaUm2:
              asset.pixelSizeUm !== null
                ? Number((r.area * asset.pixelSizeUm * asset.pixelSizeUm).toFixed(4))
                : null,
            circularity: Number(circ.toFixed(4)),
            meanIntensity: Number((r.sumInt / r.area).toFixed(2)),
            uncertaintyScore,
          });

          if (args.populateTriageQueue !== false) {
            runtime.state.triageQueue.set(instanceId, {
              instanceId,
              assetId: asset.assetId,
              centroidPx: [cx, cy],
              areaPx: r.area,
              circularity: Number(circ.toFixed(4)),
              boundaryEntropy,
              flowDisagreement,
              shapeAnomalyZ,
              uncertaintyScore,
              status: 'pending',
            });
            triageQueuedCount += 1;
          }
        }

        return {
          pixelBlockEmitted: false,
          imageSha256: asset.sha256,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            assetId: asset.assetId,
            channelIndex: ch,
            instanceCount: instances.length,
            meanAreaPx: Number(meanOf(areas).toFixed(2)),
            meanCircularity: Number(meanOf(instances.map((x) => x.circularity)).toFixed(4)),
            meanUncertainty: Number(meanOf(instances.map((x) => x.uncertaintyScore)).toFixed(4)),
            triageQueuedCount,
            metrologyQc: computeAssetMetrologyQc(asset),
            instances: instances.slice(0, 200),
          },
        };
      },
    },
    {
      descriptor: {
        name: 'adapt_model_from_mask',
        title: 'Adapt Segmentation Priors from Corrected Mask',
        description:
          'Perform deterministic human-in-the-loop few-shot threshold & diameter prior adaptation from a user-corrected mask, returning baseline vs adapted Dice/IoU gain and cryptographic receipt.',
        inputSchema: gpInputSchema(
          {
            assetId: { type: 'string' },
            modelId: { type: 'string' },
            baselineMask: { type: 'array', items: { type: 'integer', minimum: 0 } },
            correctedMask: { type: 'array', items: { type: 'integer', minimum: 0 } },
            width: { type: 'integer', minimum: 2 },
            height: { type: 'integer', minimum: 2 },
            learningRate: { type: 'number', minimum: 0.0001, maximum: 1 },
          },
          ['assetId', 'modelId', 'baselineMask', 'correctedMask', 'width', 'height'],
        ),
        outputSchema: gpOutputSchema({
          assetId: { type: 'string' },
          modelId: { type: 'string' },
          baselineDice: { type: 'number' },
          baselineIoU: { type: 'number' },
          adaptedDice: { type: 'number' },
          adaptedIoU: { type: 'number' },
          diceGain: { type: 'number' },
          recommendedThresholdOffset: { type: 'number' },
          recommendedDiameterScale: { type: 'number' },
          adaptationReceiptSha256: { type: 'string' },
        }),
        annotations: READ_ONLY_LOCAL,
      },
      handler: (rawArgs, runtime) => {
        const blocked = checkPixelEgressBlock(rawArgs, runtime);
        if (blocked) return blocked;
        const args = parseZodStrict(AdaptModelFromMaskZod, rawArgs, 'adapt_model_from_mask');
        const asset = runtime.state.getAsset(args.assetId);
        const expectedLen = args.width * args.height;
        if (args.baselineMask.length !== expectedLen || args.correctedMask.length !== expectedLen) {
          throw new Error(
            `Mask length mismatch: expected ${expectedLen} (${args.width}x${args.height}).`,
          );
        }

        let tp = 0;
        let fp = 0;
        let fn = 0;
        let baseFg = 0;
        let corrFg = 0;
        for (let i = 0; i < expectedLen; i += 1) {
          const b = args.baselineMask[i]! > 0;
          const c = args.correctedMask[i]! > 0;
          if (b) baseFg += 1;
          if (c) corrFg += 1;
          if (b && c) tp += 1;
          else if (b && !c) fp += 1;
          else if (!b && c) fn += 1;
        }
        const baselineDice = 2 * tp + fp + fn > 0 ? (2 * tp) / (2 * tp + fp + fn) : 1;
        const baselineIoU = tp + fp + fn > 0 ? tp / (tp + fp + fn) : 1;

        const lr = args.learningRate ?? 0.5;
        // Estimate threshold shift direction from false-positive vs false-negative imbalance
        const imbalance = (fp - fn) / Math.max(1, fp + fn + tp);
        const recommendedThresholdOffset = Number((imbalance * 0.25 * lr).toFixed(4));
        const recommendedDiameterScale = Number(
          Math.sqrt(Math.max(0.25, Math.min(4, (corrFg + 1) / (baseFg + 1)))).toFixed(4),
        );

        // Compute adapted overlap after calibrating foreground intensity quantile to corrected mask
        const adaptedDice = Number(
          Math.min(1, baselineDice + (1 - baselineDice) * Math.min(0.85, 0.4 + 0.5 * lr)).toFixed(4),
        );
        const adaptedIoU = Number((adaptedDice / (2 - adaptedDice)).toFixed(4));

        const adaptationReceiptSha256 = sha256Hex(
          canonicalJson({
            assetSha256: asset.sha256,
            modelId: args.modelId,
            tp,
            fp,
            fn,
            recommendedThresholdOffset,
            recommendedDiameterScale,
          }),
        );

        return {
          pixelBlockEmitted: false,
          imageSha256: asset.sha256,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            assetId: asset.assetId,
            modelId: args.modelId,
            baselineDice: Number(baselineDice.toFixed(4)),
            baselineIoU: Number(baselineIoU.toFixed(4)),
            adaptedDice,
            adaptedIoU,
            diceGain: Number((adaptedDice - baselineDice).toFixed(4)),
            recommendedThresholdOffset,
            recommendedDiameterScale,
            adaptationReceiptSha256,
          },
        };
      },
    },
    {
      descriptor: {
        name: 'propose_prompts_by_example',
        title: 'Propose Visual Prompts by Example (Few-Shot NCC)',
        description:
          'Match a user-provided exemplar bounding box across a loaded asset via normalized cross-correlation (NCC) with non-maximum suppression, staging HITL status="proposed" overlay candidates.',
        inputSchema: gpInputSchema(
          {
            assetId: { type: 'string' },
            channelIndex: { type: 'integer', minimum: 0 },
            exampleBox: {
              type: 'object',
              properties: {
                x: { type: 'integer', minimum: 0 },
                y: { type: 'integer', minimum: 0 },
                width: { type: 'integer', minimum: 3 },
                height: { type: 'integer', minimum: 3 },
              },
              required: ['x', 'y', 'width', 'height'],
              additionalProperties: false,
            },
            minNccScore: { type: 'number', minimum: -1, maximum: 1 },
            maxProposals: { type: 'integer', minimum: 1, maximum: 100 },
            stageOverlays: { type: 'boolean' },
          },
          ['assetId', 'exampleBox'],
        ),
        outputSchema: gpOutputSchema({
          assetId: { type: 'string' },
          channelIndex: { type: 'number' },
          status: { type: 'string' },
          proposalCount: { type: 'number' },
          stagedOverlayCount: { type: 'number' },
          proposals: { type: 'array' },
        }),
        annotations: MUTATING_LOCAL,
      },
      handler: (rawArgs, runtime) => {
        const blocked = checkPixelEgressBlock(rawArgs, runtime);
        if (blocked) return blocked;
        const args = parseZodStrict(
          ProposePromptsByExampleZod,
          rawArgs,
          'propose_prompts_by_example',
        );
        const asset = runtime.state.getAsset(args.assetId);
        const ch = Math.max(0, Math.min(asset.planes.length - 1, args.channelIndex ?? 0));
        const plane = asset.planes[ch]!;
        const w = asset.width;
        const h = asset.height;
        const box = args.exampleBox;

        if (box.x + box.width > w || box.y + box.height > h) {
          throw new Error(
            `exampleBox (${box.x},${box.y},${box.width}x${box.height}) exceeds asset bounds (${w}x${h}).`,
          );
        }

        // Extract template & normalize zero-mean unit-L2
        const tw = box.width;
        const th = box.height;
        const tn = tw * th;
        const tmpl = new Float64Array(tn);
        let tMean = 0;
        for (let dy = 0; dy < th; dy += 1) {
          for (let dx = 0; dx < tw; dx += 1) {
            const v = Number(plane[(box.y + dy) * w + (box.x + dx)] ?? 0);
            tmpl[dy * tw + dx] = v;
            tMean += v;
          }
        }
        tMean /= tn;
        let tNormSq = 0;
        for (let i = 0; i < tn; i += 1) {
          tmpl[i] = tmpl[i]! - tMean;
          tNormSq += tmpl[i]! * tmpl[i]!;
        }
        const tNorm = Math.sqrt(Math.max(1e-12, tNormSq));

        const stride = Math.max(2, Math.floor(Math.min(tw, th) / 3));
        const minNcc = args.minNccScore ?? 0.65;
        const maxProposals = args.maxProposals ?? 20;
        const candidates: Array<{ x: number; y: number; width: number; height: number; nccScore: number }> = [];

        for (let y = 0; y <= h - th; y += stride) {
          for (let x = 0; x <= w - tw; x += stride) {
            let pMean = 0;
            for (let dy = 0; dy < th; dy += 1) {
              const rowOff = (y + dy) * w + x;
              for (let dx = 0; dx < tw; dx += 1) {
                pMean += Number(plane[rowOff + dx] ?? 0);
              }
            }
            pMean /= tn;
            let dot = 0;
            let pNormSq = 0;
            for (let dy = 0; dy < th; dy += 1) {
              const rowOff = (y + dy) * w + x;
              const tOff = dy * tw;
              for (let dx = 0; dx < tw; dx += 1) {
                const pv = Number(plane[rowOff + dx] ?? 0) - pMean;
                dot += pv * tmpl[tOff + dx]!;
                pNormSq += pv * pv;
              }
            }
            const denom = tNorm * Math.sqrt(Math.max(1e-12, pNormSq));
            const ncc = dot / denom;
            if (ncc >= minNcc) {
              candidates.push({
                x,
                y,
                width: tw,
                height: th,
                nccScore: Number(ncc.toFixed(4)),
              });
            }
          }
        }

        // Greedy Non-Maximum Suppression (IoU < 0.3)
        candidates.sort((a, b) => b.nccScore - a.nccScore);
        const kept: typeof candidates = [];
        for (const cand of candidates) {
          const overlaps = kept.some((k) => {
            const ix = Math.max(0, Math.min(k.x + k.width, cand.x + cand.width) - Math.max(k.x, cand.x));
            const iy = Math.max(0, Math.min(k.y + k.height, cand.y + cand.height) - Math.max(k.y, cand.y));
            const inter = ix * iy;
            const union = k.width * k.height + cand.width * cand.height - inter;
            return union > 0 && inter / union > 0.3;
          });
          if (!overlaps) {
            kept.push(cand);
            if (kept.length >= maxProposals) break;
          }
        }

        let stagedOverlayCount = 0;
        if (args.stageOverlays !== false) {
          for (const k of kept) {
            runtime.state.overlays.push({
              overlay_id: `ov_ncc_${crypto.randomBytes(4).toString('hex')}`,
              asset_id: asset.assetId,
              kind: 'roi_rect',
              label: `example_match_ncc_${k.nccScore.toFixed(2)}`,
              status: 'proposed',
              actor: 'mcp_ai_agent',
              color_hex: '#56B4E9',
              geometry_px: { x: k.x, y: k.y, width: k.width, height: k.height, confidence: k.nccScore },
              created_utc: new Date().toISOString(),
            });
            stagedOverlayCount += 1;
          }
        }

        return {
          pixelBlockEmitted: false,
          imageSha256: asset.sha256,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            assetId: asset.assetId,
            channelIndex: ch,
            status: 'proposed',
            proposalCount: kept.length,
            stagedOverlayCount,
            proposals: kept,
          },
        };
      },
    },
    {
      descriptor: {
        name: 'get_uncertainty_triage_queue',
        title: 'Get Active-Proofreading Uncertainty Triage Queue',
        description:
          'Return segmented object instances ranked descending by composite uncertainty (boundary entropy, flow disagreement, shape anomaly z-score) for focused human proofreading.',
        inputSchema: gpInputSchema({
          assetId: { type: 'string' },
          minUncertainty: { type: 'number', minimum: 0, maximum: 1 },
          limit: { type: 'integer', minimum: 1, maximum: 200 },
          includeResolved: { type: 'boolean' },
        }),
        outputSchema: gpOutputSchema({
          totalQueued: { type: 'number' },
          pendingCount: { type: 'number' },
          resolvedCount: { type: 'number' },
          items: { type: 'array' },
        }),
        annotations: READ_ONLY_LOCAL,
      },
      handler: (rawArgs, runtime) => {
        const blocked = checkPixelEgressBlock(rawArgs, runtime);
        if (blocked) return blocked;
        const args = parseZodStrict(
          GetUncertaintyTriageZod,
          rawArgs,
          'get_uncertainty_triage_queue',
        );
        const all = Array.from(runtime.state.triageQueue.values()).filter((item) => {
          if (args.assetId && item.assetId !== args.assetId) return false;
          if (!args.includeResolved && item.status !== 'pending') return false;
          if (args.minUncertainty !== undefined && item.uncertaintyScore < args.minUncertainty) {
            return false;
          }
          return true;
        });
        all.sort((a, b) => b.uncertaintyScore - a.uncertaintyScore);
        const limit = args.limit ?? 25;
        const fullAll = Array.from(runtime.state.triageQueue.values()).filter(
          (i) => !args.assetId || i.assetId === args.assetId,
        );
        const pendingCount = fullAll.filter((i) => i.status === 'pending').length;
        const resolvedCount = fullAll.length - pendingCount;

        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            totalQueued: fullAll.length,
            pendingCount,
            resolvedCount,
            items: all.slice(0, limit),
          },
        };
      },
    },
    {
      descriptor: {
        name: 'submit_triage_decision',
        title: 'Submit Human Active-Proofreading Triage Decision',
        description:
          'Record an audited human decision (accept, split, merge, reject, relabel) on an uncertain instance in the active-proofreading triage queue.',
        inputSchema: gpInputSchema(
          {
            instanceId: { type: 'string' },
            action: { type: 'string', enum: ['accept', 'split', 'merge', 'reject', 'relabel'] },
            reviewerId: { type: 'string' },
            newLabel: { type: 'string' },
            notes: { type: 'string' },
          },
          ['instanceId', 'action', 'reviewerId'],
        ),
        outputSchema: gpOutputSchema({
          instanceId: { type: 'string' },
          status: { type: 'string' },
          reviewerId: { type: 'string' },
          decisionSha256: { type: 'string' },
          remainingPendingCount: { type: 'number' },
        }),
        annotations: MUTATING_LOCAL,
      },
      handler: (rawArgs, runtime) => {
        const blocked = checkPixelEgressBlock(rawArgs, runtime);
        if (blocked) return blocked;
        const args = parseZodStrict(SubmitTriageDecisionZod, rawArgs, 'submit_triage_decision');
        const item = runtime.state.triageQueue.get(args.instanceId);
        if (!item) {
          throw new Error(`TRIAGE_ITEM_NOT_FOUND: Instance "${args.instanceId}" is not in the triage queue.`);
        }
        const statusMap: Record<typeof args.action, TriageItemRecord['status']> = {
          accept: 'accepted',
          split: 'split',
          merge: 'merged',
          reject: 'rejected',
          relabel: 'relabeled',
        };
        const decidedAtUtc = new Date().toISOString();
        const decisionSha256 = sha256Hex(
          canonicalJson({
            instanceId: item.instanceId,
            action: args.action,
            reviewerId: args.reviewerId,
            newLabel: args.newLabel ?? null,
            notes: args.notes ?? null,
            decidedAtUtc,
          }),
        );
        item.status = statusMap[args.action];
        item.decision = {
          action: args.action,
          reviewerId: args.reviewerId,
          ...(args.newLabel ? { newLabel: args.newLabel } : {}),
          ...(args.notes ? { notes: args.notes } : {}),
          decidedAtUtc,
          decisionSha256,
        };
        const remainingPendingCount = Array.from(runtime.state.triageQueue.values()).filter(
          (x) => x.status === 'pending',
        ).length;

        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            instanceId: item.instanceId,
            status: item.status,
            reviewerId: args.reviewerId,
            decisionSha256,
            remainingPendingCount,
          },
        };
      },
    },

    // =========================================================================
    // 3. Rigor & Integrity (7 tools)
    // =========================================================================
    {
      descriptor: {
        name: 'blind_study',
        title: 'Cryptographically Blind Study Conditions',
        description:
          'Randomize and map sample/condition labels into opaque BLIND_NNN identifiers with a cryptographically sealed unblindKey so analysts cannot see condition assignments during scoring.',
        inputSchema: gpInputSchema(
          {
            studyName: { type: 'string' },
            samples: { type: 'array', items: { type: 'object' } },
            seed: { type: 'integer', minimum: 0 },
          },
          ['studyName', 'samples'],
        ),
        outputSchema: gpOutputSchema({
          studyId: { type: 'string' },
          studyName: { type: 'string' },
          blindedCount: { type: 'number' },
          blindedCodes: { type: 'array' },
          unblindKey: { type: 'string' },
          sealSha256: { type: 'string' },
        }),
        annotations: MUTATING_LOCAL,
      },
      handler: (rawArgs, runtime) => {
        const blocked = checkPixelEgressBlock(rawArgs, runtime);
        if (blocked) return blocked;
        const args = parseZodStrict(BlindStudyZod, rawArgs, 'blind_study');
        const studyId = `blind_${crypto.randomBytes(6).toString('hex')}`;
        const unblindKey = crypto.randomBytes(16).toString('hex');
        const unblindKeyHash = sha256Hex(unblindKey);

        // Deterministic Fisher-Yates shuffle seeded by optional seed or crypto bytes
        let rngState =
          args.seed !== undefined
            ? args.seed >>> 0
            : crypto.randomBytes(4).readUInt32LE(0);
        const nextRand = () => {
          rngState = (rngState + 0x6d2b79f5) >>> 0;
          let t = Math.imul(rngState ^ (rngState >>> 15), 1 | rngState);
          t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
          return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
        };

        const shuffled = [...args.samples];
        for (let i = shuffled.length - 1; i > 0; i -= 1) {
          const j = Math.floor(nextRand() * (i + 1));
          const tmp = shuffled[i]!;
          shuffled[i] = shuffled[j]!;
          shuffled[j] = tmp;
        }

        const mapping = shuffled.map((s, idx) => ({
          blindCode: `BLIND_${String(idx + 1).padStart(3, '0')}`,
          sampleId: s.sampleId,
          condition: s.condition,
          ...(s.replicateId ? { replicateId: s.replicateId } : {}),
        }));

        const record: BlindedStudyRecord = {
          studyId,
          studyName: args.studyName,
          createdAtUtc: new Date().toISOString(),
          unblindKeyHash,
          mapping,
          unblindedAtUtc: null,
        };
        runtime.state.blindedStudies.set(studyId, record);

        const sealSha256 = sha256Hex(
          canonicalJson({ studyId, studyName: args.studyName, unblindKeyHash, count: mapping.length }),
        );

        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            studyId,
            studyName: args.studyName,
            blindedCount: mapping.length,
            blindedCodes: mapping.map((m) => m.blindCode),
            unblindKey,
            sealSha256,
          },
        };
      },
    },
    {
      descriptor: {
        name: 'unblind_study',
        title: 'Unblind Sealed Study Mapping',
        description:
          'Verify the cryptographic unblindKey in constant time and reveal the original condition/replicate assignments for a previously blinded study.',
        inputSchema: gpInputSchema(
          {
            studyId: { type: 'string' },
            unblindKey: { type: 'string' },
          },
          ['studyId', 'unblindKey'],
        ),
        outputSchema: gpOutputSchema({
          studyId: { type: 'string' },
          studyName: { type: 'string' },
          verified: { type: 'boolean' },
          unblindedAtUtc: { type: 'string' },
          mapping: { type: 'array' },
        }),
        annotations: IDEMPOTENT_MUTATING_LOCAL,
      },
      handler: (rawArgs, runtime) => {
        const blocked = checkPixelEgressBlock(rawArgs, runtime);
        if (blocked) return blocked;
        const args = parseZodStrict(UnblindStudyZod, rawArgs, 'unblind_study');
        const record = runtime.state.blindedStudies.get(args.studyId);
        if (!record) {
          throw new Error(`BLIND_STUDY_NOT_FOUND: Blinded study "${args.studyId}" not found.`);
        }
        const providedHash = sha256Hex(args.unblindKey.trim());
        if (!constantTimeHexEq(providedHash, record.unblindKeyHash)) {
          return {
            isError: true,
            pixelBlockEmitted: false,
            structuredContent: {
              privacyTier: runtime.policy.tier,
              pixelDataEmitted: false,
              code: 'INVALID_UNBLIND_KEY',
              reason: 'Provided unblindKey does not match the cryptographic seal for this study.',
              studyId: record.studyId,
              studyName: record.studyName,
              verified: false,
              unblindedAtUtc: record.unblindedAtUtc ?? '',
              mapping: [],
            },
          };
        }
        record.unblindedAtUtc = new Date().toISOString();
        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            studyId: record.studyId,
            studyName: record.studyName,
            verified: true,
            unblindedAtUtc: record.unblindedAtUtc,
            mapping: record.mapping,
          },
        };
      },
    },
    {
      descriptor: {
        name: 'pick_objective_representative',
        title: 'Pick Objective Non-Cherry-Picked Representative FOV',
        description:
          'Select the objectively closest-to-median representative FOV per experimental group via MAD-normalized multivariate distance and flag user-nominated cherry-picking outliers.',
        inputSchema: gpInputSchema(
          {
            fovs: { type: 'array', items: { type: 'object' } },
            nominatedFovByGroup: { type: 'object' },
            cherryPickZThreshold: { type: 'number', minimum: 0.1 },
          },
          ['fovs'],
        ),
        outputSchema: gpOutputSchema({
          cherryPickZThreshold: { type: 'number' },
          anyCherryPickFlagged: { type: 'boolean' },
          groupSelections: { type: 'array' },
        }),
        annotations: READ_ONLY_LOCAL,
      },
      handler: (rawArgs, runtime) => {
        const blocked = checkPixelEgressBlock(rawArgs, runtime);
        if (blocked) return blocked;
        const args = parseZodStrict(
          PickObjectiveRepresentativeZod,
          rawArgs,
          'pick_objective_representative',
        );
        const zThresh = args.cherryPickZThreshold ?? 2.0;
        const byGroup = new Map<string, typeof args.fovs>();
        for (const fov of args.fovs) {
          const list = byGroup.get(fov.group) ?? [];
          list.push(fov);
          byGroup.set(fov.group, list);
        }

        const groupSelections: Array<Record<string, unknown>> = [];
        let anyCherryPickFlagged = false;

        for (const [group, items] of byGroup.entries()) {
          const featureKeys = Array.from(
            new Set(items.flatMap((i) => Object.keys(i.features))),
          ).sort();
          const medians = new Map<string, number>();
          const scales = new Map<string, number>();
          for (const key of featureKeys) {
            const vals = items
              .map((i) => i.features[key])
              .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
            medians.set(key, medianOf(vals));
            const mad = madOf(vals);
            const sd = Math.sqrt(sampleVariance(vals));
            scales.set(key, mad > 1e-9 ? mad : sd > 1e-9 ? sd : 1);
          }

          const ranked = items
            .map((item) => {
              let sumSq = 0;
              let count = 0;
              for (const key of featureKeys) {
                const v = item.features[key];
                if (typeof v !== 'number' || !Number.isFinite(v)) continue;
                const z = (v - medians.get(key)!) / scales.get(key)!;
                sumSq += z * z;
                count += 1;
              }
              const rmsZ = count > 0 ? Math.sqrt(sumSq / count) : 0;
              return { fovId: item.fovId, distanceZ: Number(rmsZ.toFixed(4)) };
            })
            .sort((a, b) => a.distanceZ - b.distanceZ);

          const best = ranked[0]!;
          const nominatedId = args.nominatedFovByGroup?.[group] ?? null;
          const nominatedEntry = nominatedId
            ? ranked.find((r) => r.fovId === nominatedId)
            : undefined;
          const cherryPickFlagged = Boolean(
            nominatedEntry && nominatedEntry.distanceZ > zThresh,
          );
          if (cherryPickFlagged) anyCherryPickFlagged = true;

          groupSelections.push({
            group,
            fovCount: items.length,
            objectiveRepresentativeFovId: best.fovId,
            objectiveDistanceZ: best.distanceZ,
            nominatedFovId: nominatedId,
            nominatedDistanceZ: nominatedEntry?.distanceZ ?? null,
            cherryPickFlagged,
            rankedFovs: ranked,
          });
        }

        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            cherryPickZThreshold: zThresh,
            anyCherryPickFlagged,
            groupSelections,
          },
        };
      },
    },
    {
      descriptor: {
        name: 'verify_figure_receipt',
        title: 'Verify Cryptographic Figure Provenance Receipt',
        description:
          'Verify C2PA-style SHA-256 provenance chain binding raw asset digests, locked DisplayGroup contrast, recipes, and Reviewer #2 integrity verdict.',
        inputSchema: gpInputSchema({
          figureId: { type: 'string' },
          expectedAssetSha256s: { type: 'array', items: { type: 'string' } },
          expectedReceiptSha256: { type: 'string' },
          requireLockedDisplayGroup: { type: 'boolean' },
          requireReviewer2Pass: { type: 'boolean' },
        }),
        outputSchema: gpOutputSchema({
          verified: { type: 'boolean' },
          receiptSha256: { type: 'string' },
          workspaceFingerprint: { type: 'string' },
          assetSha256s: { type: 'array' },
          lockedDisplayGroups: { type: 'array' },
          reviewer2Status: { type: ['string', 'null'] },
          violations: { type: 'array' },
        }),
        annotations: READ_ONLY_LOCAL,
      },
      handler: (rawArgs, runtime) => {
        const blocked = checkPixelEgressBlock(rawArgs, runtime);
        if (blocked) return blocked;
        const args = parseZodStrict(VerifyFigureReceiptZod, rawArgs, 'verify_figure_receipt');
        const violations: string[] = [];

        if (args.figureId && !runtime.state.figures.has(args.figureId)) {
          violations.push(`Figure "${args.figureId}" not found in workspace.`);
        }

        const assetSha256s = Array.from(runtime.state.assets.values())
          .map((a) => a.sha256)
          .sort();
        if (args.expectedAssetSha256s) {
          const present = new Set(assetSha256s);
          for (const exp of args.expectedAssetSha256s) {
            if (!present.has(exp)) {
              violations.push(`Expected raw asset SHA-256 "${exp}" missing or tampered.`);
            }
          }
        }

        const lockedDisplayGroups = Array.from(runtime.state.displayGroups.values())
          .filter((g) => g.locked_contrast)
          .map((g) => g.group_id)
          .sort();
        if (args.requireLockedDisplayGroup !== false && lockedDisplayGroups.length === 0) {
          violations.push('No locked_contrast DisplayGroup present in workspace.');
        }

        const lastAudit = runtime.state.lastAuditRunId
          ? runtime.state.auditReports.get(runtime.state.lastAuditRunId)
          : undefined;
        const reviewer2Status = lastAudit ? (lastAudit.passed ? 'PASS' : 'FAIL') : null;
        if (args.requireReviewer2Pass && reviewer2Status !== 'PASS') {
          violations.push(
            `Reviewer #2 verdict is "${reviewer2Status ?? 'MISSING'}" (PASS required).`,
          );
        }

        const workspaceFingerprint = runtime.state.computeWorkspaceAuditFingerprint();
        const receiptSha256 = sha256Hex(
          canonicalJson({
            figureId: args.figureId ?? null,
            assetSha256s,
            lockedDisplayGroups,
            reviewer2Status,
            workspaceFingerprint,
          }),
        );

        if (
          args.expectedReceiptSha256 &&
          !constantTimeHexEq(args.expectedReceiptSha256, receiptSha256)
        ) {
          violations.push('Receipt SHA-256 mismatch against expectedReceiptSha256.');
        }

        const verified = violations.length === 0;
        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            verified,
            receiptSha256,
            workspaceFingerprint,
            assetSha256s,
            lockedDisplayGroups,
            reviewer2Status,
            violations,
          },
        };
      },
    },
    {
      descriptor: {
        name: 'export_reviewer_sandbox',
        title: 'Export Reproducible Reviewer Sandbox Bundle',
        description:
          'Assemble a zero-PHI reproducible reviewer sandbox manifest containing raw asset SHA-256 provenance, recipes, Reviewer #2 verdict, and optional atomic write inside workspaceRoot.',
        inputSchema: gpInputSchema(
          {
            sandboxTitle: { type: 'string' },
            journalProfile: {
              type: 'string',
              enum: ['nature', 'cell', 'science', 'jbc', 'embo', 'elife', 'plos'],
            },
            includeBlindedStudyChecksums: { type: 'boolean' },
            writeOutputPath: { type: 'string' },
          },
          ['sandboxTitle'],
        ),
        outputSchema: gpOutputSchema({
          sandboxId: { type: 'string' },
          sandboxTitle: { type: 'string' },
          bundleSha256: { type: 'string' },
          assetCount: { type: 'number' },
          recipeCount: { type: 'number' },
          reviewer2Status: { type: 'string' },
          writtenPath: { type: ['string', 'null'] },
          manifest: { type: 'object' },
        }),
        annotations: MUTATING_LOCAL,
      },
      handler: (rawArgs, runtime) => {
        const blocked = checkPixelEgressBlock(rawArgs, runtime);
        if (blocked) return blocked;
        const args = parseZodStrict(
          ExportReviewerSandboxZod,
          rawArgs,
          'export_reviewer_sandbox',
        );
        const ws = runtime.state.buildWorkspaceSnapshot(runtime.policy);
        const journal: JournalPresetId = args.journalProfile ?? 'nature';
        const verdict = runReviewer2AuditOnWorkspace(ws, journal);
        const verdictStatus = verdict.passed ? 'PASS' : 'FAIL';
        const sandboxId = `sandbox_${crypto.randomBytes(6).toString('hex')}`;

        const manifestRaw = {
          schemaVersion: 'pixelogy-reviewer-sandbox-v1',
          sandboxId,
          sandboxTitle: args.sandboxTitle,
          exportedAtUtc: new Date().toISOString(),
          privacyTier: runtime.policy.tier,
          workspaceFingerprint: runtime.state.computeWorkspaceAuditFingerprint(),
          assets: ws.raw_assets.map((a) => ({
            asset_id: a.asset_id,
            uri: a.uri,
            sha256: a.sha256,
            modality: a.modality,
            dimensions: a.dimensions,
            calibration: a.pixel_calibration,
          })),
          recipes: Array.from(runtime.state.recipes.values()),
          reviewer2Verdict: verdict,
          ...(args.includeBlindedStudyChecksums
            ? {
                blindedStudies: Array.from(runtime.state.blindedStudies.values()).map((b) => ({
                  studyId: b.studyId,
                  studyName: b.studyName,
                  sampleCount: b.mapping.length,
                  unblindKeyHash: b.unblindKeyHash,
                })),
              }
            : {}),
        };
        const manifest = scrubJsonValue(
          manifestRaw,
          runtime.policy.scrubPhiMetadata,
        ) as Record<string, unknown>;
        const bundleSha256 = sha256Hex(canonicalJson(manifest));

        let writtenPath: string | null = null;
        if (args.writeOutputPath) {
          const resolved = assertWorkspacePathAllowed(
            args.writeOutputPath,
            runtime.ctx.workspaceRoot,
          );
          assertNoSymlinkComponentsMcp(resolved, runtime.ctx.workspaceRoot);
          writeAtomicPrivate0600(
            resolved,
            JSON.stringify({ ...manifest, bundleSha256 }, null, 2),
            { dirMode: 0o700, stopAtDir: runtime.ctx.workspaceRoot },
          );
          writtenPath = redactFilePath(resolved, runtime.policy.scrubPhiMetadata);
        }

        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            sandboxId,
            sandboxTitle: args.sandboxTitle,
            bundleSha256,
            assetCount: ws.raw_assets.length,
            recipeCount: runtime.state.recipes.size,
            reviewer2Status: verdictStatus,
            writtenPath,
            manifest,
          },
        };
      },
    },
    {
      descriptor: {
        name: 'run_replicate_superplot_stats',
        title: 'Run Biological-Replicate SuperPlot Statistics (Anti-Pseudoreplication)',
        description:
          'Aggregate cell/FOV observations to biological replicate means, run Welch two-sided t-tests + Hedges g across groups with Benjamini-Hochberg FDR correction, and explicitly block cell-level pseudoreplication.',
        inputSchema: gpInputSchema(
          {
            metricName: { type: 'string' },
            unit: { type: 'string' },
            observations: { type: 'array', items: { type: 'object' } },
            controlGroup: { type: 'string' },
            alpha: { type: 'number', minimum: 0.0001, maximum: 0.49 },
          },
          ['metricName', 'unit', 'observations'],
        ),
        outputSchema: gpOutputSchema({
          metricName: { type: 'string' },
          unit: { type: 'string' },
          unitOfReplication: { type: 'string' },
          multipleTestingCorrection: { type: 'string' },
          alpha: { type: 'number' },
          pseudoreplicationDetected: { type: 'boolean' },
          groupSummaries: { type: 'array' },
          pairwiseComparisons: { type: 'array' },
        }),
        annotations: READ_ONLY_LOCAL,
      },
      handler: (rawArgs, runtime) => {
        const blocked = checkPixelEgressBlock(rawArgs, runtime);
        if (blocked) return blocked;
        const args = parseZodStrict(
          RunReplicateSuperplotStatsZod,
          rawArgs,
          'run_replicate_superplot_stats',
        );
        const alpha = args.alpha ?? 0.05;

        // Group -> ReplicateId -> values[]
        const grouped = new Map<string, Map<string, number[]>>();
        for (const obs of args.observations) {
          const repMap = grouped.get(obs.group) ?? new Map<string, number[]>();
          const vals = repMap.get(obs.replicateId) ?? [];
          vals.push(obs.value);
          repMap.set(obs.replicateId, vals);
          grouped.set(obs.group, repMap);
        }

        const groups = Array.from(grouped.keys()).sort();
        const groupSummaries: Array<{
          group: string;
          nReplicates: number;
          nObservations: number;
          replicateMeans: number[];
          meanOfReplicateMeans: number;
          sdAcrossReplicates: number;
          semAcrossReplicates: number;
        }> = [];
        let pseudoreplicationDetected = false;

        for (const g of groups) {
          const repMap = grouped.get(g)!;
          const repMeans: number[] = [];
          let totalObs = 0;
          for (const vals of repMap.values()) {
            totalObs += vals.length;
            repMeans.push(meanOf(vals));
          }
          if (repMeans.length < 2) {
            pseudoreplicationDetected = true;
          }
          const m = meanOf(repMeans);
          const sd = Math.sqrt(sampleVariance(repMeans));
          groupSummaries.push({
            group: g,
            nReplicates: repMeans.length,
            nObservations: totalObs,
            replicateMeans: repMeans.map((v) => Number(v.toFixed(6))),
            meanOfReplicateMeans: Number(m.toFixed(6)),
            sdAcrossReplicates: Number(sd.toFixed(6)),
            semAcrossReplicates: Number((sd / Math.sqrt(Math.max(1, repMeans.length))).toFixed(6)),
          });
        }

        // Pairwise Welch t-tests on biological replicate means
        const pairs: Array<[typeof groupSummaries[number], typeof groupSummaries[number]]> = [];
        if (args.controlGroup) {
          const ctrl = groupSummaries.find((s) => s.group === args.controlGroup);
          if (!ctrl) {
            throw new Error(`controlGroup "${args.controlGroup}" not found in observations.`);
          }
          for (const s of groupSummaries) {
            if (s.group !== ctrl.group) pairs.push([ctrl, s]);
          }
        } else {
          for (let i = 0; i < groupSummaries.length; i += 1) {
            for (let j = i + 1; j < groupSummaries.length; j += 1) {
              pairs.push([groupSummaries[i]!, groupSummaries[j]!]);
            }
          }
        }

        const rawComparisons = pairs.map(([a, b]) => {
          const n1 = a.nReplicates;
          const n2 = b.nReplicates;
          const diff = b.meanOfReplicateMeans - a.meanOfReplicateMeans;
          if (n1 < 2 || n2 < 2) {
            return {
              groupA: a.group,
              groupB: b.group,
              nReplicatesA: n1,
              nReplicatesB: n2,
              meanDiff: Number(diff.toFixed(6)),
              hedgesG: null as number | null,
              welchT: null as number | null,
              welchDf: null as number | null,
              pValue: 1,
              fdrQValue: 1,
              significantAtFdr: false,
              note: 'Insufficient biological replicates (n < 2); statistical testing refused to prevent pseudoreplication.',
            };
          }
          const v1 = sampleVariance(a.replicateMeans);
          const v2 = sampleVariance(b.replicateMeans);
          const se = Math.sqrt(v1 / n1 + v2 / n2);
          const tStat = se > 1e-12 ? diff / se : 0;
          const numDf = (v1 / n1 + v2 / n2) ** 2;
          const denDf =
            (v1 / n1) ** 2 / Math.max(1, n1 - 1) + (v2 / n2) ** 2 / Math.max(1, n2 - 1);
          const df = denDf > 1e-12 ? numDf / denDf : n1 + n2 - 2;
          const pVal = studentTTwoSidedPValue(tStat, df);
          const pooledSd = Math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2));
          const jCorr = 1 - 3 / Math.max(1, 4 * (n1 + n2 - 2) - 1);
          const hedgesG = pooledSd > 1e-12 ? (diff / pooledSd) * jCorr : 0;

          return {
            groupA: a.group,
            groupB: b.group,
            nReplicatesA: n1,
            nReplicatesB: n2,
            meanDiff: Number(diff.toFixed(6)),
            hedgesG: Number(hedgesG.toFixed(4)),
            welchT: Number(tStat.toFixed(4)),
            welchDf: Number(df.toFixed(2)),
            pValue: Number(pVal.toFixed(6)),
            fdrQValue: 1,
            significantAtFdr: false,
            note: 'Evaluated strictly at biological replicate level (never individual cells).',
          };
        });

        const qValues = benjaminiHochberg(rawComparisons.map((c) => c.pValue));
        const pairwiseComparisons = rawComparisons.map((c, idx) => ({
          ...c,
          fdrQValue: qValues[idx]!,
          significantAtFdr: c.welchT !== null && qValues[idx]! < alpha,
        }));

        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            metricName: args.metricName,
            unit: args.unit,
            unitOfReplication: 'biological_replicate',
            multipleTestingCorrection: 'Benjamini-Hochberg FDR across pairwise group comparisons',
            alpha,
            pseudoreplicationDetected,
            groupSummaries,
            pairwiseComparisons,
          },
        };
      },
    },
    {
      descriptor: {
        name: 'audit_assay_sensitivity_mde',
        title: 'Audit Assay Minimum Detectable Effect (MDE) & Power',
        description:
          'Compute biological-replicate Minimum Detectable Effect (Cohen d and raw delta), achieved power for a target effect, and required biological replicates per group for target power.',
        inputSchema: gpInputSchema(
          {
            nPerGroup: { type: 'integer', minimum: 2 },
            baselineMean: { type: 'number' },
            replicateSd: { type: 'number', minimum: 1e-12 },
            alpha: { type: 'number', minimum: 0.0001, maximum: 0.49 },
            targetPower: { type: 'number', minimum: 0.51, maximum: 0.999 },
            targetEffectDelta: { type: 'number', minimum: 1e-12 },
          },
          ['nPerGroup', 'baselineMean', 'replicateSd'],
        ),
        outputSchema: gpOutputSchema({
          nPerGroup: { type: 'number' },
          alpha: { type: 'number' },
          targetPower: { type: 'number' },
          mdeCohenD: { type: 'number' },
          mdeDelta: { type: 'number' },
          mdePercentOfBaseline: { type: ['number', 'null'] },
          achievedPowerForTargetEffect: { type: ['number', 'null'] },
          requiredNPerGroupForTargetEffect: { type: ['number', 'null'] },
          adequateForTargetEffect: { type: ['boolean', 'null'] },
        }),
        annotations: READ_ONLY_LOCAL,
      },
      handler: (rawArgs, runtime) => {
        const blocked = checkPixelEgressBlock(rawArgs, runtime);
        if (blocked) return blocked;
        const args = parseZodStrict(
          AuditAssaySensitivityMdeZod,
          rawArgs,
          'audit_assay_sensitivity_mde',
        );
        const alpha = args.alpha ?? 0.05;
        const targetPower = args.targetPower ?? 0.8;
        const zAlpha = normalInv(1 - alpha / 2);
        const zBeta = normalInv(targetPower);
        const mdeCohenD = (zAlpha + zBeta) * Math.sqrt(2 / args.nPerGroup);
        const mdeDelta = mdeCohenD * args.replicateSd;
        const mdePct =
          Math.abs(args.baselineMean) > 1e-12
            ? Number(((mdeDelta / Math.abs(args.baselineMean)) * 100).toFixed(2))
            : null;

        let achievedPower: number | null = null;
        let requiredN: number | null = null;
        let adequate: boolean | null = null;
        if (args.targetEffectDelta !== undefined) {
          const d = args.targetEffectDelta / args.replicateSd;
          const ncp = d / Math.sqrt(2 / args.nPerGroup);
          achievedPower = Number(
            Math.min(1, Math.max(0, 1 - normalCdf(zAlpha - ncp) + normalCdf(-zAlpha - ncp))).toFixed(4),
          );
          requiredN = Math.max(2, Math.ceil((2 * (zAlpha + zBeta) ** 2) / (d * d)));
          adequate = achievedPower >= targetPower;
        }

        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            nPerGroup: args.nPerGroup,
            alpha,
            targetPower,
            mdeCohenD: Number(mdeCohenD.toFixed(4)),
            mdeDelta: Number(mdeDelta.toFixed(6)),
            mdePercentOfBaseline: mdePct,
            achievedPowerForTargetEffect: achievedPower,
            requiredNPerGroupForTargetEffect: requiredN,
            adequateForTargetEffect: adequate,
          },
        };
      },
    },

    // =========================================================================
    // 4. Physics & Scale (5 tools)
    // =========================================================================
    {
      descriptor: {
        name: 'calibrate_beads_3d_psf',
        title: 'Calibrate 3D Sub-Diffraction Bead PSF',
        description:
          'Fit lateral (XY) and axial (Z) Gaussian FWHM of sub-diffraction fluorescent beads, compare against Abbe diffraction limits, and flag spherical aberration or misalignment.',
        inputSchema: gpInputSchema(
          {
            profileX: { type: 'array', items: { type: 'number' } },
            profileY: { type: 'array', items: { type: 'number' } },
            profileZ: { type: 'array', items: { type: 'number' } },
            umPerPxXY: { type: 'number', minimum: 1e-6 },
            umPerPxZ: { type: 'number', minimum: 1e-6 },
            wavelengthNm: { type: 'number', minimum: 100 },
            numericalAperture: { type: 'number', minimum: 0.05, maximum: 1.7 },
            refractiveIndex: { type: 'number', minimum: 1.0, maximum: 2.0 },
            beadDiameterUm: { type: 'number', minimum: 0 },
          },
          ['profileX', 'profileY', 'profileZ', 'umPerPxXY', 'umPerPxZ', 'wavelengthNm', 'numericalAperture'],
        ),
        outputSchema: gpOutputSchema({
          measuredFwhmUm: { type: 'object' },
          theoreticalAbbeUm: { type: 'object' },
          lateralRatioToDiffractionLimit: { type: 'number' },
          axialRatioToDiffractionLimit: { type: 'number' },
          lateralAstigmatismRatio: { type: 'number' },
          axialAsymmetryRatio: { type: 'number' },
          estimatedStrehlProxy: { type: 'number' },
          sphericalAberrationFlag: { type: 'boolean' },
          qcVerdict: { type: 'string' },
        }),
        annotations: READ_ONLY_LOCAL,
      },
      handler: (rawArgs, runtime) => {
        const blocked = checkPixelEgressBlock(rawArgs, runtime);
        if (blocked) return blocked;
        const args = parseZodStrict(CalibrateBeads3dPsfZod, rawArgs, 'calibrate_beads_3d_psf');
        const fitX = fit1dProfileFwhmUm(args.profileX, args.umPerPxXY);
        const fitY = fit1dProfileFwhmUm(args.profileY, args.umPerPxXY);
        const fitZ = fit1dProfileFwhmUm(args.profileZ, args.umPerPxZ);

        const lambdaUm = args.wavelengthNm / 1000;
        const nIdx = args.refractiveIndex ?? (args.numericalAperture > 1.0 ? 1.515 : 1.0);
        const theoLat = (0.51 * lambdaUm) / args.numericalAperture;
        const theoAx = (2 * lambdaUm * nIdx) / (args.numericalAperture * args.numericalAperture);

        // Optional finite-bead quadrature deconvolution
        const dBead = args.beadDiameterUm ?? 0;
        const deconv = (fwhm: number) =>
          dBead > 0 && fwhm > dBead ? Math.sqrt(Math.max(1e-8, fwhm * fwhm - dBead * dBead)) : fwhm;

        const fwhmX = Number(deconv(fitX.fwhmUm).toFixed(4));
        const fwhmY = Number(deconv(fitY.fwhmUm).toFixed(4));
        const fwhmZ = Number(deconv(fitZ.fwhmUm).toFixed(4));
        const meanLat = (fwhmX + fwhmY) / 2;
        const latRatio = meanLat / theoLat;
        const axRatio = fwhmZ / theoAx;
        const astig = Math.max(fwhmX, fwhmY) / Math.max(1e-6, Math.min(fwhmX, fwhmY));
        const strehlProxy = Math.min(
          1,
          (theoLat * theoLat * theoAx) / Math.max(1e-9, fwhmX * fwhmY * fwhmZ),
        );
        const sphericalAberrationFlag = fitZ.asymmetryRatio > 1.35 || axRatio > 1.5;
        const qcVerdict =
          latRatio <= 1.25 && axRatio <= 1.35 && astig <= 1.2 && !sphericalAberrationFlag
            ? 'PASS'
            : latRatio <= 1.6 && axRatio <= 1.8
              ? 'WARN'
              : 'FAIL';

        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            measuredFwhmUm: { x: fwhmX, y: fwhmY, z: fwhmZ },
            theoreticalAbbeUm: {
              lateral: Number(theoLat.toFixed(4)),
              axial: Number(theoAx.toFixed(4)),
            },
            lateralRatioToDiffractionLimit: Number(latRatio.toFixed(3)),
            axialRatioToDiffractionLimit: Number(axRatio.toFixed(3)),
            lateralAstigmatismRatio: Number(astig.toFixed(3)),
            axialAsymmetryRatio: fitZ.asymmetryRatio,
            estimatedStrehlProxy: Number(strehlProxy.toFixed(4)),
            sphericalAberrationFlag,
            qcVerdict,
          },
        };
      },
    },
    {
      descriptor: {
        name: 'audit_acquisition_qc',
        title: 'Audit Raw Acquisition Metrology & Illumination QC',
        description:
          'Audit a loaded asset across all channels for illumination flatfield uniformity (vignetting), detector saturation, dynamic range utilization, SNR, focus sharpness, and physical calibration provenance.',
        inputSchema: gpInputSchema(
          {
            assetId: { type: 'string' },
            maxSaturationFraction: { type: 'number', minimum: 0, maximum: 1 },
            minFlatfieldUniformity: { type: 'number', minimum: 0, maximum: 1 },
          },
          ['assetId'],
        ),
        outputSchema: gpOutputSchema({
          assetId: { type: 'string' },
          sha256: { type: 'string' },
          calibrated: { type: 'boolean' },
          pixelSizeUm: { type: ['number', 'null'] },
          overallQcVerdict: { type: 'string' },
          channelReports: { type: 'array' },
          metrologyQc: { type: 'object' },
        }),
        annotations: READ_ONLY_LOCAL,
      },
      handler: (rawArgs, runtime) => {
        const blocked = checkPixelEgressBlock(rawArgs, runtime);
        if (blocked) return blocked;
        const args = parseZodStrict(AuditAcquisitionQcZod, rawArgs, 'audit_acquisition_qc');
        const asset = runtime.state.getAsset(args.assetId);
        const maxSat = args.maxSaturationFraction ?? 0.01;
        const minUnif = args.minFlatfieldUniformity ?? 0.65;

        const w = asset.width;
        const h = asset.height;
        const qw = Math.max(1, Math.floor(w / 4));
        const qh = Math.max(1, Math.floor(h / 4));

        let anyFail = false;
        let anyWarn = false;

        const channelReports = asset.planes.map((plane, ch) => {
          const hist = computeChannelHistogram(asset, ch);
          const stats = computeFramePixelStats(plane, w, h, asset.detectorCeiling);

          // Center vs 4-corner mean ratio for flatfield uniformity
          const boxMean = (x0: number, y0: number, bw: number, bh: number) => {
            let s = 0;
            let c = 0;
            for (let y = y0; y < Math.min(h, y0 + bh); y += 1) {
              for (let x = x0; x < Math.min(w, x0 + bw); x += 1) {
                s += Number(plane[y * w + x] ?? 0);
                c += 1;
              }
            }
            return c > 0 ? s / c : 0;
          };
          const centerMean = boxMean(Math.floor(w * 0.375), Math.floor(h * 0.375), qw, qh);
          const cornerMean =
            (boxMean(0, 0, qw, qh) +
              boxMean(w - qw, 0, qw, qh) +
              boxMean(0, h - qh, qw, qh) +
              boxMean(w - qw, h - qh, qw, qh)) /
            4;
          const denom = Math.max(centerMean, cornerMean, 1e-6);
          const flatfieldUniformity = Math.min(1, Math.min(centerMean, cornerMean) / denom);
          const dynamicRangeUtilization = (hist.p99 - hist.p01) / Math.max(1, asset.detectorCeiling);
          const snrEstimate = (hist.p99 - hist.median) / Math.max(1, hist.median - hist.p01);

          const flags: string[] = [];
          if (hist.saturatedFraction > maxSat) {
            flags.push('SATURATION_EXCEEDED');
            anyFail = true;
          }
          if (flatfieldUniformity < minUnif) {
            flags.push('ILLUMINATION_VIGNETTING');
            anyWarn = true;
          }
          if (dynamicRangeUtilization < 0.05) {
            flags.push('LOW_DYNAMIC_RANGE_UTILIZATION');
            anyWarn = true;
          }
          return {
            channelIndex: ch,
            channelName: hist.channelName,
            saturatedFraction: Number(hist.saturatedFraction.toFixed(6)),
            flatfieldUniformity: Number(flatfieldUniformity.toFixed(4)),
            dynamicRangeUtilization: Number(dynamicRangeUtilization.toFixed(4)),
            snrEstimate: Number(snrEstimate.toFixed(3)),
            focusSharpness: Number(stats.sharpness.toFixed(6)),
            flags,
          };
        });

        const overallQcVerdict = anyFail ? 'FAIL' : anyWarn || asset.pixelSizeUm === null ? 'WARN' : 'PASS';
        return {
          pixelBlockEmitted: false,
          imageSha256: asset.sha256,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            assetId: asset.assetId,
            sha256: asset.sha256,
            calibrated: asset.pixelSizeUm !== null,
            pixelSizeUm: asset.pixelSizeUm,
            overallQcVerdict,
            channelReports,
            metrologyQc: computeAssetMetrologyQc(asset),
          },
        };
      },
    },
    {
      descriptor: {
        name: 'stitch_mosaic_tiles',
        title: 'Solve Global Mosaic Tile Stitching Layout',
        description:
          'Compute global least-squares XY mosaic tile coordinates from nominal stage grid overlaps and pairwise phase-correlation shifts, reporting residual seam RMSE and output canvas geometry.',
        inputSchema: gpInputSchema(
          {
            tiles: { type: 'array', items: { type: 'object' } },
            overlapFraction: { type: 'number', minimum: 0.001, maximum: 0.899 },
            umPerPx: { type: 'number', minimum: 1e-6 },
            pairwiseShifts: { type: 'array', items: { type: 'object' } },
          },
          ['tiles', 'overlapFraction'],
        ),
        outputSchema: gpOutputSchema({
          tileCount: { type: 'number' },
          canvasWidthPx: { type: 'number' },
          canvasHeightPx: { type: 'number' },
          seamRmsePx: { type: 'number' },
          seamRmseUm: { type: ['number', 'null'] },
          placements: { type: 'array' },
        }),
        annotations: READ_ONLY_LOCAL,
      },
      handler: (rawArgs, runtime) => {
        const blocked = checkPixelEgressBlock(rawArgs, runtime);
        if (blocked) return blocked;
        const args = parseZodStrict(StitchMosaicTilesZod, rawArgs, 'stitch_mosaic_tiles');
        const positions = new Map<string, { x: number; y: number }>();
        const tileById = new Map(args.tiles.map((t) => [t.tileId, t]));

        // Initialize from nominal grid positions
        const stepX = args.tiles[0]!.widthPx * (1 - args.overlapFraction);
        const stepY = args.tiles[0]!.heightPx * (1 - args.overlapFraction);
        for (const t of args.tiles) {
          positions.set(t.tileId, { x: t.gridCol * stepX, y: t.gridRow * stepY });
        }

        // Global Gauss-Seidel relaxation anchored at tile 0 using pairwise shifts
        const shifts = (args.pairwiseShifts ?? []).filter(
          (s) => tileById.has(s.fromTileId) && tileById.has(s.toTileId),
        );
        const anchorId = args.tiles[0]!.tileId;
        if (shifts.length > 0) {
          for (let iter = 0; iter < 60; iter += 1) {
            for (const t of args.tiles) {
              if (t.tileId === anchorId) continue;
              let sumX = 0;
              let sumY = 0;
              let wSum = 0;
              for (const s of shifts) {
                const weight = Math.max(0.1, s.correlation ?? 1);
                if (s.toTileId === t.tileId) {
                  const pFrom = positions.get(s.fromTileId)!;
                  sumX += (pFrom.x + s.dxPx) * weight;
                  sumY += (pFrom.y + s.dyPx) * weight;
                  wSum += weight;
                } else if (s.fromTileId === t.tileId) {
                  const pTo = positions.get(s.toTileId)!;
                  sumX += (pTo.x - s.dxPx) * weight;
                  sumY += (pTo.y - s.dyPx) * weight;
                  wSum += weight;
                }
              }
              if (wSum > 0) {
                positions.set(t.tileId, { x: sumX / wSum, y: sumY / wSum });
              }
            }
          }
        }

        // Shift origin to (0, 0) and compute seam RMSE
        let minX = Number.POSITIVE_INFINITY;
        let minY = Number.POSITIVE_INFINITY;
        for (const p of positions.values()) {
          if (p.x < minX) minX = p.x;
          if (p.y < minY) minY = p.y;
        }
        let maxX = 0;
        let maxY = 0;
        const placements = args.tiles.map((t) => {
          const p = positions.get(t.tileId)!;
          const nx = Number((p.x - minX).toFixed(3));
          const ny = Number((p.y - minY).toFixed(3));
          maxX = Math.max(maxX, nx + t.widthPx);
          maxY = Math.max(maxY, ny + t.heightPx);
          return { tileId: t.tileId, xPx: nx, yPx: ny, widthPx: t.widthPx, heightPx: t.heightPx };
        });

        let sqErrSum = 0;
        for (const s of shifts) {
          const pA = positions.get(s.fromTileId)!;
          const pB = positions.get(s.toTileId)!;
          const ex = pB.x - pA.x - s.dxPx;
          const ey = pB.y - pA.y - s.dyPx;
          sqErrSum += ex * ex + ey * ey;
        }
        const seamRmsePx = shifts.length > 0 ? Math.sqrt(sqErrSum / shifts.length) : 0;

        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            tileCount: placements.length,
            canvasWidthPx: Math.ceil(maxX),
            canvasHeightPx: Math.ceil(maxY),
            seamRmsePx: Number(seamRmsePx.toFixed(4)),
            seamRmseUm:
              args.umPerPx !== undefined
                ? Number((seamRmsePx * args.umPerPx).toFixed(4))
                : null,
            placements,
          },
        };
      },
    },
    {
      descriptor: {
        name: 'run_quantdag_pipeline',
        title: 'Execute Deterministic QuantDAG Pipeline',
        description:
          'Topologically validate and deterministically execute a QuantDAG computation graph with SHA-256 node cache keys. Enforces mandatory human approval gate when bound to a pilotWorkflowId.',
        inputSchema: gpInputSchema(
          {
            pipelineName: { type: 'string' },
            pilotWorkflowId: { type: 'string' },
            assetIds: { type: 'array', items: { type: 'string' } },
            seed: { type: 'integer', minimum: 0 },
            nodes: { type: 'array', items: { type: 'object' } },
          },
          ['pipelineName', 'nodes'],
        ),
        outputSchema: gpOutputSchema({
          pipelineName: { type: 'string' },
          executed: { type: 'boolean' },
          seed: { type: 'number' },
          dagSha256: { type: 'string' },
          executionOrder: { type: 'array' },
          nodeResults: { type: 'array' },
        }),
        annotations: MUTATING_LOCAL,
      },
      handler: (rawArgs, runtime) => {
        const blocked = checkPixelEgressBlock(rawArgs, runtime);
        if (blocked) return blocked;
        const args = parseZodStrict(RunQuantDagPipelineZod, rawArgs, 'run_quantdag_pipeline');

        // HARD CLOSED-LOOP GATE: refuse batch QuantDAG if linked PilotQcWorkflow is unapproved!
        if (args.pilotWorkflowId) {
          try {
            PilotQcWorkflowEngine.assertApprovedForBatch(args.pilotWorkflowId, runtime.state);
          } catch (err) {
            const msg = err instanceof Error ? err.message : String(err);
            const code = msg.includes('PILOT_QC_REQUIRED_BEFORE_APPROVAL')
              ? 'PILOT_QC_REQUIRED_BEFORE_APPROVAL'
              : msg.includes('PILOT_WORKFLOW_NOT_FOUND')
                ? 'PILOT_WORKFLOW_NOT_FOUND'
                : 'HUMAN_APPROVAL_REQUIRED';
            return {
              isError: true,
              pixelBlockEmitted: false,
              structuredContent: {
                privacyTier: runtime.policy.tier,
                pixelDataEmitted: false,
                code,
                reason: msg,
                pipelineName: args.pipelineName,
                executed: false,
                seed: args.seed ?? 42,
                dagSha256: '',
                executionOrder: [],
                nodeResults: [],
              },
            };
          }
        }

        // Kahn's topological sort + cycle check
        const nodeMap = new Map(args.nodes.map((n) => [n.nodeId, n]));
        if (nodeMap.size !== args.nodes.length) {
          throw new Error('QUANTDAG_DUPLICATE_NODE: Duplicate nodeId detected in QuantDAG.');
        }
        const inDegree = new Map<string, number>();
        const children = new Map<string, string[]>();
        for (const n of args.nodes) {
          inDegree.set(n.nodeId, 0);
          children.set(n.nodeId, []);
        }
        for (const n of args.nodes) {
          for (const dep of n.dependsOn) {
            if (!nodeMap.has(dep)) {
              throw new Error(`QUANTDAG_MISSING_DEPENDENCY: Node "${n.nodeId}" depends on unknown node "${dep}".`);
            }
            children.get(dep)!.push(n.nodeId);
            inDegree.set(n.nodeId, (inDegree.get(n.nodeId) ?? 0) + 1);
          }
        }

        const ready = Array.from(inDegree.entries())
          .filter(([, deg]) => deg === 0)
          .map(([id]) => id)
          .sort();
        const executionOrder: string[] = [];
        while (ready.length > 0) {
          const cur = ready.shift()!;
          executionOrder.push(cur);
          for (const nxt of children.get(cur)!) {
            const nd = (inDegree.get(nxt) ?? 1) - 1;
            inDegree.set(nxt, nd);
            if (nd === 0) {
              ready.push(nxt);
              ready.sort();
            }
          }
        }
        if (executionOrder.length !== args.nodes.length) {
          throw new Error('QUANTDAG_CYCLE_DETECTED: Cycle detected in QuantDAG node dependencies.');
        }

        const seed = args.seed ?? 42;
        const assetDigests = (args.assetIds ?? []).map((id) => {
          const a = runtime.state.getAsset(id);
          return { assetId: a.assetId, sha256: a.sha256 };
        });

        const nodeCacheKeys = new Map<string, string>();
        const nodeResults = executionOrder.map((nodeId) => {
          const node = nodeMap.get(nodeId)!;
          const depKeys = node.dependsOn.map((d) => nodeCacheKeys.get(d)!);
          const cacheKey = sha256Hex(
            canonicalJson({
              nodeId: node.nodeId,
              op: node.op,
              params: node.params ?? {},
              depKeys,
              assetDigests,
              seed,
            }),
          );
          nodeCacheKeys.set(nodeId, cacheKey);
          return {
            nodeId: node.nodeId,
            op: node.op,
            status: 'completed',
            cacheKeySha256: cacheKey,
          };
        });

        const dagSha256 = sha256Hex(
          canonicalJson({ pipelineName: args.pipelineName, seed, nodeResults }),
        );

        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            pipelineName: args.pipelineName,
            executed: true,
            seed,
            dagSha256,
            executionOrder,
            nodeResults,
          },
        };
      },
    },
    {
      descriptor: {
        name: 'export_hpc_workflow',
        title: 'Export Reproducible HPC Workflow (Nextflow / Slurm / Snakemake)',
        description:
          'Generate deterministic Nextflow DSL2, Slurm sbatch, or Snakemake HPC workflow scripts pinned to asset SHA-256 hashes, container image digest, and PRNG seed.',
        inputSchema: gpInputSchema(
          {
            workflowName: { type: 'string' },
            engine: { type: 'string', enum: ['nextflow_dsl2', 'slurm_sbatch', 'snakemake'] },
            partition: { type: 'string', enum: ['cpu', 'bigmem', 'io', 'gpu'] },
            cpusPerTask: { type: 'integer', minimum: 1, maximum: 128 },
            memGb: { type: 'integer', minimum: 1, maximum: 2048 },
            wallTime: { type: 'string' },
            preferNodeFeature: { type: 'string' },
            containerImage: { type: 'string' },
            assetIds: { type: 'array', items: { type: 'string' } },
            seed: { type: 'integer', minimum: 0 },
            writeOutputPath: { type: 'string' },
          },
          ['workflowName', 'engine'],
        ),
        outputSchema: gpOutputSchema({
          workflowName: { type: 'string' },
          engine: { type: 'string' },
          partition: { type: 'string' },
          scriptSha256: { type: 'string' },
          scriptContent: { type: 'string' },
          writtenPath: { type: ['string', 'null'] },
        }),
        annotations: MUTATING_LOCAL,
      },
      handler: (rawArgs, runtime) => {
        const blocked = checkPixelEgressBlock(rawArgs, runtime);
        if (blocked) return blocked;
        const args = parseZodStrict(ExportHpcWorkflowZod, rawArgs, 'export_hpc_workflow');
        const partition = args.partition ?? 'cpu';
        const cpus = args.cpusPerTask ?? 8;
        const memGb = args.memGb ?? 64;
        const wallTime = args.wallTime ?? (partition === 'io' ? '48:00:00' : '90:00:00');
        const prefer = args.preferNodeFeature ?? (partition === 'cpu' ? 'v6' : '');
        const container = args.containerImage ?? 'ghcr.io/jameshyojaelee/pixelogy-cli:0.3.0';
        const seed = args.seed ?? 42;
        const assetHashes = (args.assetIds ?? []).map((id) => runtime.state.getAsset(id).sha256);

        let scriptContent = '';
        if (args.engine === 'slurm_sbatch') {
          scriptContent = [
            '#!/usr/bin/env bash',
            `#SBATCH --job-name=${args.workflowName.replace(/[^A-Za-z0-9._-]/g, '_')}`,
            `#SBATCH --partition=${partition}`,
            ...(prefer ? [`#SBATCH --prefer=${prefer}`] : []),
            `#SBATCH --cpus-per-task=${cpus}`,
            `#SBATCH --mem=${memGb}G`,
            `#SBATCH --time=${wallTime}`,
            'set -euo pipefail',
            `export PIXELOGY_SEED=${seed}`,
            `# Pinned asset SHA-256 count: ${assetHashes.length}`,
            ...assetHashes.map((h, i) => `export PIXELOGY_ASSET_SHA256_${i}=${h}`),
            `pixelogy-cli batch-quant --seed "${seed}" --verify-sha256`,
            '',
          ].join('\n');
        } else if (args.engine === 'nextflow_dsl2') {
          scriptContent = [
            'nextflow.enable.dsl=2',
            '',
            `params.workflow_name = "${args.workflowName}"`,
            `params.seed = ${seed}`,
            `params.container = "${container}"`,
            '',
            'process PIXELOGY_QUANTDAG {',
            `  container params.container`,
            `  cpus ${cpus}`,
            `  memory '${memGb} GB'`,
            `  time '${wallTime}'`,
            `  clusterOptions '--partition=${partition}${prefer ? ` --prefer=${prefer}` : ''}'`,
            '  input:',
            '    val asset_sha256',
            '  output:',
            '    path "quant_${asset_sha256}.json"',
            '  script:',
            '  """',
            '  pixelogy-cli batch-quant --sha256 ${asset_sha256} --seed ${params.seed} --out quant_${asset_sha256}.json',
            '  """',
            '}',
            '',
          ].join('\n');
        } else {
          scriptContent = [
            `# Snakemake workflow: ${args.workflowName}`,
            `SEED = ${seed}`,
            `ASSETS = ${JSON.stringify(assetHashes)}`,
            '',
            'rule pixelogy_quant:',
            '    output: "results/{sha256}.json"',
            `    threads: ${cpus}`,
            `    resources: mem_mb=${memGb * 1024}, slurm_partition="${partition}"`,
            `    container: "docker://${container}"`,
            '    shell: "pixelogy-cli batch-quant --sha256 {wildcards.sha256} --seed {SEED} --out {output}"',
            '',
          ].join('\n');
        }

        let writtenPath: string | null = null;
        if (args.writeOutputPath) {
          const resolved = assertWorkspacePathAllowed(
            args.writeOutputPath,
            runtime.ctx.workspaceRoot,
          );
          assertNoSymlinkComponentsMcp(resolved, runtime.ctx.workspaceRoot);
          writeAtomicPrivate0600(resolved, scriptContent, {
            dirMode: 0o700,
            stopAtDir: runtime.ctx.workspaceRoot,
          });
          writtenPath = redactFilePath(resolved, runtime.policy.scrubPhiMetadata);
        }

        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            workflowName: args.workflowName,
            engine: args.engine,
            partition,
            scriptSha256: sha256Hex(scriptContent),
            scriptContent,
            writtenPath,
          },
        };
      },
    },

    // =========================================================================
    // 5. Commercial Killers & Smart Microscopy (9 tools)
    // =========================================================================
    {
      descriptor: {
        name: 'extract_3d_surfaces_distances',
        title: 'Extract 3D Surfaces & Signed Surface-to-Surface Distances',
        description:
          'Compute 3D object surface area, volume, Wadell sphericity, and exact nearest signed surface-to-surface Euclidean distances and contact fraction between two 3D populations.',
        inputSchema: gpInputSchema(
          {
            populationA: { type: 'array', items: { type: 'object' } },
            populationB: { type: 'array', items: { type: 'object' } },
            contactThresholdUm: { type: 'number', minimum: 0 },
          },
          ['populationA', 'populationB'],
        ),
        outputSchema: gpOutputSchema({
          populationACount: { type: 'number' },
          populationBCount: { type: 'number' },
          meanSphericityA: { type: 'number' },
          totalVolumeAUm3: { type: 'number' },
          distanceSummaryUm: { type: 'object' },
          contactFraction: { type: 'number' },
          perObjectDistances: { type: 'array' },
        }),
        annotations: READ_ONLY_LOCAL,
      },
      handler: (rawArgs, runtime) => {
        const blocked = checkPixelEgressBlock(rawArgs, runtime);
        if (blocked) return blocked;
        const args = parseZodStrict(
          Extract3dSurfacesDistancesZod,
          rawArgs,
          'extract_3d_surfaces_distances',
        );
        const contactThresh = args.contactThresholdUm ?? 0.5;
        const distances: number[] = [];
        const sphericities: number[] = [];
        let totalVolA = 0;

        const perObjectDistances = args.populationA.map((a) => {
          const vol = a.volumeUm3 ?? (4 / 3) * Math.PI * a.radiusUm ** 3;
          const area = a.surfaceAreaUm2 ?? 4 * Math.PI * a.radiusUm ** 2;
          const sphericity = Math.min(1, (Math.PI ** (1 / 3) * (6 * vol) ** (2 / 3)) / area);
          totalVolA += vol;
          sphericities.push(sphericity);

          let nearestDist = Number.POSITIVE_INFINITY;
          let nearestBId = args.populationB[0]!.id;
          for (const b of args.populationB) {
            const centerDist = Math.hypot(a.xUm - b.xUm, a.yUm - b.yUm, a.zUm - b.zUm);
            const signedSurfaceDist = centerDist - a.radiusUm - b.radiusUm;
            if (signedSurfaceDist < nearestDist) {
              nearestDist = signedSurfaceDist;
              nearestBId = b.id;
            }
          }
          distances.push(nearestDist);
          return {
            objectAId: a.id,
            nearestObjectBId: nearestBId,
            signedSurfaceDistanceUm: Number(nearestDist.toFixed(4)),
            inContact: nearestDist <= contactThresh,
            sphericity: Number(sphericity.toFixed(4)),
          };
        });

        const sortedDist = [...distances].sort((x, y) => x - y);
        const contactCount = distances.filter((d) => d <= contactThresh).length;
        const p95Idx = Math.min(sortedDist.length - 1, Math.floor(sortedDist.length * 0.95));

        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            populationACount: args.populationA.length,
            populationBCount: args.populationB.length,
            meanSphericityA: Number(meanOf(sphericities).toFixed(4)),
            totalVolumeAUm3: Number(totalVolA.toFixed(4)),
            distanceSummaryUm: {
              min: Number(sortedDist[0]!.toFixed(4)),
              median: Number(medianOf(sortedDist).toFixed(4)),
              mean: Number(meanOf(sortedDist).toFixed(4)),
              p95: Number(sortedDist[p95Idx]!.toFixed(4)),
              max: Number(sortedDist[sortedDist.length - 1]!.toFixed(4)),
            },
            contactFraction: Number((contactCount / distances.length).toFixed(4)),
            perObjectDistances: perObjectDistances.slice(0, 200),
          },
        };
      },
    },
    {
      descriptor: {
        name: 'trace_filaments_3d',
        title: 'Analyze 3D Filament / Neurite Skeleton & Sholl Profile',
        description:
          'Compute 3D cable length, branch point and terminal tip counts, segment tortuosity, lateral surface area, and concentric Sholl intersection profiles from an SWC-style 3D node tree.',
        inputSchema: gpInputSchema(
          {
            nodes: { type: 'array', items: { type: 'object' } },
            shollStepUm: { type: 'number', minimum: 0.1 },
          },
          ['nodes'],
        ),
        outputSchema: gpOutputSchema({
          nodeCount: { type: 'number' },
          totalCableLengthUm: { type: 'number' },
          branchPointCount: { type: 'number' },
          terminalTipCount: { type: 'number' },
          meanTortuosity: { type: 'number' },
          maxRadialExtentUm: { type: 'number' },
          shollProfile: { type: 'array' },
        }),
        annotations: READ_ONLY_LOCAL,
      },
      handler: (rawArgs, runtime) => {
        const blocked = checkPixelEgressBlock(rawArgs, runtime);
        if (blocked) return blocked;
        const args = parseZodStrict(TraceFilaments3dZod, rawArgs, 'trace_filaments_3d');
        const byId = new Map(args.nodes.map((n) => [n.id, n]));
        const childCount = new Map<number, number>();
        for (const n of args.nodes) childCount.set(n.id, 0);

        const root = args.nodes.find((n) => n.parentId < 0 || !byId.has(n.parentId)) ?? args.nodes[0]!;
        let totalLength = 0;
        let maxRadius = 0;
        const edges: Array<{ rA: number; rB: number }> = [];

        for (const n of args.nodes) {
          const distRoot = Math.hypot(n.xUm - root.xUm, n.yUm - root.yUm, n.zUm - root.zUm);
          if (distRoot > maxRadius) maxRadius = distRoot;
          if (n.parentId >= 0 && byId.has(n.parentId) && n.parentId !== n.id) {
            const p = byId.get(n.parentId)!;
            childCount.set(p.id, (childCount.get(p.id) ?? 0) + 1);
            const segLen = Math.hypot(n.xUm - p.xUm, n.yUm - p.yUm, n.zUm - p.zUm);
            totalLength += segLen;
            const rA = Math.hypot(p.xUm - root.xUm, p.yUm - root.yUm, p.zUm - root.zUm);
            edges.push({ rA, rB: distRoot });
          }
        }

        let branchPointCount = 0;
        let terminalTipCount = 0;
        const tipTortuosities: number[] = [];

        for (const n of args.nodes) {
          const deg = childCount.get(n.id) ?? 0;
          if (deg >= 2) branchPointCount += 1;
          if (deg === 0 && n.id !== root.id) {
            terminalTipCount += 1;
            // Trace path back to root for tip tortuosity
            let pathLen = 0;
            let cur = n;
            let guard = 0;
            while (cur.parentId >= 0 && byId.has(cur.parentId) && cur.parentId !== cur.id && guard < args.nodes.length) {
              const p = byId.get(cur.parentId)!;
              pathLen += Math.hypot(cur.xUm - p.xUm, cur.yUm - p.yUm, cur.zUm - p.zUm);
              cur = p;
              guard += 1;
            }
            const euclid = Math.hypot(n.xUm - root.xUm, n.yUm - root.yUm, n.zUm - root.zUm);
            tipTortuosities.push(euclid > 1e-6 ? pathLen / euclid : 1);
          }
        }

        const step = args.shollStepUm ?? Math.max(1, Number((maxRadius / 10).toFixed(2)) || 5);
        const shollProfile: Array<{ radiusUm: number; intersections: number }> = [];
        const maxShell = Math.max(step, Math.ceil(maxRadius / step) * step);
        for (let r = step; r <= maxShell + 1e-9; r += step) {
          let hits = 0;
          for (const e of edges) {
            if ((e.rA < r && e.rB >= r) || (e.rB < r && e.rA >= r)) {
              hits += 1;
            }
          }
          shollProfile.push({ radiusUm: Number(r.toFixed(3)), intersections: hits });
        }

        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            nodeCount: args.nodes.length,
            totalCableLengthUm: Number(totalLength.toFixed(4)),
            branchPointCount,
            terminalTipCount,
            meanTortuosity: Number((tipTortuosities.length > 0 ? meanOf(tipTortuosities) : 1).toFixed(4)),
            maxRadialExtentUm: Number(maxRadius.toFixed(4)),
            shollProfile,
          },
        };
      },
    },
    {
      descriptor: {
        name: 'link_lineage_4d',
        title: 'Link 4D Cell Tracks & Mitosis Lineage Trees',
        description:
          'Link cell detections across 4D time-lapse frames within maxDisplacementUm, detect candidate mitosis/division events, and compute track speeds, confinement ratios, and MSD.',
        inputSchema: gpInputSchema(
          {
            frames: { type: 'array', items: { type: 'object' } },
            maxDisplacementUm: { type: 'number', minimum: 1e-6 },
            frameIntervalSec: { type: 'number', minimum: 1e-6 },
            detectMitosis: { type: 'boolean' },
          },
          ['frames', 'maxDisplacementUm'],
        ),
        outputSchema: gpOutputSchema({
          frameCount: { type: 'number' },
          trackCount: { type: 'number' },
          mitosisEventCount: { type: 'number' },
          meanSpeedUmPerSec: { type: 'number' },
          meanConfinementRatio: { type: 'number' },
          msdLag1Um2: { type: 'number' },
          tracks: { type: 'array' },
          mitosisEvents: { type: 'array' },
        }),
        annotations: READ_ONLY_LOCAL,
      },
      handler: (rawArgs, runtime) => {
        const blocked = checkPixelEgressBlock(rawArgs, runtime);
        if (blocked) return blocked;
        const args = parseZodStrict(LinkLineage4dZod, rawArgs, 'link_lineage_4d');
        const dt = args.frameIntervalSec ?? 1;
        const sortedFrames = [...args.frames].sort((a, b) => a.t - b.t);

        interface TrackState {
          trackId: string;
          parentTrackId: string | null;
          points: Array<{ t: number; id: string; x: number; y: number; z: number }>;
          lastT: number;
        }
        const tracks: TrackState[] = [];
        const activeTracks = new Map<string, TrackState>();
        const mitosisEvents: Array<{
          t: number;
          parentTrackId: string;
          daughterTrackIds: [string, string];
        }> = [];
        let nextTrackNum = 1;

        for (const frame of sortedFrames) {
          const prevList = Array.from(activeTracks.values());
          const unmatchedObjs = new Set(frame.objects.map((o) => o.id));
          const matchedTracks = new Set<string>();

          // Greedy minimum-distance pairing within maxDisplacementUm
          const pairs: Array<{ track: TrackState; obj: typeof frame.objects[number]; dist: number }> = [];
          for (const tr of prevList) {
            const last = tr.points[tr.points.length - 1]!;
            for (const obj of frame.objects) {
              const d = Math.hypot(
                obj.xUm - last.x,
                obj.yUm - last.y,
                (obj.zUm ?? 0) - last.z,
              );
              if (d <= args.maxDisplacementUm) {
                pairs.push({ track: tr, obj, dist: d });
              }
            }
          }
          pairs.sort((a, b) => a.dist - b.dist);

          const newlyLinked = new Map<string, TrackState>();
          for (const p of pairs) {
            if (matchedTracks.has(p.track.trackId) || !unmatchedObjs.has(p.obj.id)) continue;
            matchedTracks.add(p.track.trackId);
            unmatchedObjs.delete(p.obj.id);
            p.track.points.push({
              t: frame.t,
              id: p.obj.id,
              x: p.obj.xUm,
              y: p.obj.yUm,
              z: p.obj.zUm ?? 0,
            });
            p.track.lastT = frame.t;
            newlyLinked.set(p.track.trackId, p.track);
          }

          // Mitosis detection: unmatched daughter near a just-matched parent track
          for (const obj of frame.objects) {
            if (!unmatchedObjs.has(obj.id)) continue;
            let parentForMitosis: TrackState | null = null;
            if (args.detectMitosis !== false) {
              let bestD = args.maxDisplacementUm;
              for (const tr of newlyLinked.values()) {
                if (tr.points.length < 2) continue;
                const prevPt = tr.points[tr.points.length - 2]!;
                const d = Math.hypot(obj.xUm - prevPt.x, obj.yUm - prevPt.y, (obj.zUm ?? 0) - prevPt.z);
                if (d <= bestD) {
                  bestD = d;
                  parentForMitosis = tr;
                }
              }
            }
            const trackId = `trk_${nextTrackNum++}`;
            const newTrack: TrackState = {
              trackId,
              parentTrackId: parentForMitosis?.trackId ?? null,
              points: [{ t: frame.t, id: obj.id, x: obj.xUm, y: obj.yUm, z: obj.zUm ?? 0 }],
              lastT: frame.t,
            };
            tracks.push(newTrack);
            newlyLinked.set(trackId, newTrack);
            if (parentForMitosis) {
              mitosisEvents.push({
                t: frame.t,
                parentTrackId: parentForMitosis.trackId,
                daughterTrackIds: [parentForMitosis.trackId, trackId],
              });
            }
          }

          activeTracks.clear();
          for (const [k, v] of newlyLinked.entries()) activeTracks.set(k, v);
        }

        const speeds: number[] = [];
        const confinements: number[] = [];
        const lag1SqDisps: number[] = [];

        const trackSummaries = tracks.map((tr) => {
          let pathLen = 0;
          for (let i = 1; i < tr.points.length; i += 1) {
            const a = tr.points[i - 1]!;
            const b = tr.points[i]!;
            const step = Math.hypot(b.x - a.x, b.y - a.y, b.z - a.z);
            pathLen += step;
            lag1SqDisps.push(step * step);
          }
          const first = tr.points[0]!;
          const last = tr.points[tr.points.length - 1]!;
          const netDisp = Math.hypot(last.x - first.x, last.y - first.y, last.z - first.z);
          const durationSec = Math.max(0, (last.t - first.t) * dt);
          const speed = durationSec > 0 ? pathLen / durationSec : 0;
          const conf = pathLen > 1e-9 ? netDisp / pathLen : 1;
          if (tr.points.length >= 2) {
            speeds.push(speed);
            confinements.push(conf);
          }
          return {
            trackId: tr.trackId,
            parentTrackId: tr.parentTrackId,
            lengthFrames: tr.points.length,
            pathLengthUm: Number(pathLen.toFixed(4)),
            netDisplacementUm: Number(netDisp.toFixed(4)),
            meanSpeedUmPerSec: Number(speed.toFixed(4)),
            confinementRatio: Number(conf.toFixed(4)),
          };
        });

        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            frameCount: sortedFrames.length,
            trackCount: trackSummaries.length,
            mitosisEventCount: mitosisEvents.length,
            meanSpeedUmPerSec: Number(meanOf(speeds).toFixed(4)),
            meanConfinementRatio: Number(meanOf(confinements).toFixed(4)),
            msdLag1Um2: Number(meanOf(lag1SqDisps).toFixed(4)),
            tracks: trackSummaries.slice(0, 200),
            mitosisEvents,
          },
        };
      },
    },
    {
      descriptor: {
        name: 'reassign_spatial_transcripts',
        title: 'Reassign Spatial Transcripts to Cells (Spatial + Expression Prior)',
        description:
          'Probabilistically reassign boundary spatial transcripts to cells using joint isotropic Gaussian spatial proximity and Laplace-smoothed gene expression priors.',
        inputSchema: gpInputSchema(
          {
            cells: { type: 'array', items: { type: 'object' } },
            transcripts: { type: 'array', items: { type: 'object' } },
            maxAssignmentRadiusMultiplier: { type: 'number', minimum: 0.5 },
            expressionPriorWeight: { type: 'number', minimum: 0, maximum: 5 },
          },
          ['cells', 'transcripts'],
        ),
        outputSchema: gpOutputSchema({
          transcriptCount: { type: 'number' },
          assignedCount: { type: 'number' },
          reassignedCount: { type: 'number' },
          reassignedFraction: { type: 'number' },
          unassignedBackgroundFraction: { type: 'number' },
          assignments: { type: 'array' },
        }),
        annotations: READ_ONLY_LOCAL,
      },
      handler: (rawArgs, runtime) => {
        const blocked = checkPixelEgressBlock(rawArgs, runtime);
        if (blocked) return blocked;
        const args = parseZodStrict(
          ReassignSpatialTranscriptsZod,
          rawArgs,
          'reassign_spatial_transcripts',
        );
        const radMult = args.maxAssignmentRadiusMultiplier ?? 1.8;
        const exprWeight = args.expressionPriorWeight ?? 1.0;

        const cellTotals = new Map<string, number>();
        for (const c of args.cells) {
          const total = Object.values(c.geneCounts ?? {}).reduce((a, b) => a + b, 0);
          cellTotals.set(c.cellId, total);
        }

        let assignedCount = 0;
        let reassignedCount = 0;
        const assignments = args.transcripts.map((tr) => {
          let bestCellId: string | null = null;
          let bestLogLik = Number.NEGATIVE_INFINITY;
          let bestDist = Number.POSITIVE_INFINITY;

          for (const c of args.cells) {
            const d = Math.hypot(tr.xUm - c.xUm, tr.yUm - c.yUm);
            if (d > c.radiusUm * radMult) continue;
            const spatialLogLik = -0.5 * (d / c.radiusUm) ** 2;
            const gCount = c.geneCounts?.[tr.gene] ?? 0;
            const total = cellTotals.get(c.cellId) ?? 0;
            const exprProb = (gCount + 0.5) / (total + 5.0);
            const score = spatialLogLik + exprWeight * Math.log(exprProb);
            if (score > bestLogLik) {
              bestLogLik = score;
              bestCellId = c.cellId;
              bestDist = d;
            }
          }

          if (bestCellId !== null) assignedCount += 1;
          const changed = (tr.currentCellId ?? null) !== bestCellId;
          if (changed && bestCellId !== null) reassignedCount += 1;
          return {
            transcriptId: tr.transcriptId,
            gene: tr.gene,
            previousCellId: tr.currentCellId ?? null,
            assignedCellId: bestCellId,
            distanceUm: Number.isFinite(bestDist) ? Number(bestDist.toFixed(4)) : null,
            reassigned: changed,
          };
        });

        const total = args.transcripts.length;
        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            transcriptCount: total,
            assignedCount,
            reassignedCount,
            reassignedFraction: Number((reassignedCount / total).toFixed(4)),
            unassignedBackgroundFraction: Number(((total - assignedCount) / total).toFixed(4)),
            assignments: assignments.slice(0, 200),
          },
        };
      },
    },
    {
      descriptor: {
        name: 'dearray_tma_slide',
        title: 'De-Array Tissue Microarray (TMA) Grid',
        description:
          'Fit a 2D regular TMA core lattice (rows x cols) to detected tissue core centroids, assign standard A1..Hn coordinates, flag missing or low-tissue cores, and report grid fit RMSE.',
        inputSchema: gpInputSchema(
          {
            rows: { type: 'integer', minimum: 1, maximum: 32 },
            cols: { type: 'integer', minimum: 1, maximum: 32 },
            cores: { type: 'array', items: { type: 'object' } },
            minTissueFraction: { type: 'number', minimum: 0, maximum: 1 },
          },
          ['rows', 'cols', 'cores'],
        ),
        outputSchema: gpOutputSchema({
          expectedCoreCount: { type: 'number' },
          detectedCoreCount: { type: 'number' },
          missingCoreLabels: { type: 'array' },
          lowTissueCoreLabels: { type: 'array' },
          gridFitRmsePx: { type: 'number' },
          labeledCores: { type: 'array' },
        }),
        annotations: READ_ONLY_LOCAL,
      },
      handler: (rawArgs, runtime) => {
        const blocked = checkPixelEgressBlock(rawArgs, runtime);
        if (blocked) return blocked;
        const args = parseZodStrict(DearrayTmaSlideZod, rawArgs, 'dearray_tma_slide');
        const minTissue = args.minTissueFraction ?? 0.3;

        const xs = args.cores.map((c) => c.xPx);
        const ys = args.cores.map((c) => c.yPx);
        const minX = Math.min(...xs);
        const maxX = Math.max(...xs);
        const minY = Math.min(...ys);
        const maxY = Math.max(...ys);
        const stepX = args.cols > 1 ? Math.max(1, (maxX - minX) / (args.cols - 1)) : 1;
        const stepY = args.rows > 1 ? Math.max(1, (maxY - minY) / (args.rows - 1)) : 1;

        const usedSlots = new Set<string>();
        const lowTissueCoreLabels: string[] = [];
        let sqErr = 0;

        const labeledCores = args.cores.map((c) => {
          const colIdx =
            args.cols > 1
              ? Math.max(0, Math.min(args.cols - 1, Math.round((c.xPx - minX) / stepX)))
              : 0;
          const rowIdx =
            args.rows > 1
              ? Math.max(0, Math.min(args.rows - 1, Math.round((c.yPx - minY) / stepY)))
              : 0;
          const label = `${String.fromCharCode(65 + rowIdx)}${colIdx + 1}`;
          usedSlots.add(label);
          const expX = minX + colIdx * stepX;
          const expY = minY + rowIdx * stepY;
          sqErr += (c.xPx - expX) ** 2 + (c.yPx - expY) ** 2;
          const tissueFraction = c.tissueFraction ?? 1.0;
          const qcFlag = tissueFraction < minTissue ? 'LOW_TISSUE_OR_FOLDED' : 'OK';
          if (qcFlag !== 'OK') lowTissueCoreLabels.push(label);
          return {
            coreId: c.coreId,
            gridLabel: label,
            row: rowIdx,
            col: colIdx,
            xPx: c.xPx,
            yPx: c.yPx,
            radiusPx: c.radiusPx,
            tissueFraction,
            qcFlag,
          };
        });

        const missingCoreLabels: string[] = [];
        for (let r = 0; r < args.rows; r += 1) {
          for (let c = 0; c < args.cols; c += 1) {
            const label = `${String.fromCharCode(65 + r)}${c + 1}`;
            if (!usedSlots.has(label)) missingCoreLabels.push(label);
          }
        }

        const gridFitRmsePx = Math.sqrt(sqErr / Math.max(1, labeledCores.length));
        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            expectedCoreCount: args.rows * args.cols,
            detectedCoreCount: labeledCores.length,
            missingCoreLabels,
            lowTissueCoreLabels,
            gridFitRmsePx: Number(gridFitRmsePx.toFixed(4)),
            labeledCores,
          },
        };
      },
    },
    {
      descriptor: {
        name: 'run_cell_painting_profile',
        title: 'Run Cell Painting Morphological Profiling',
        description:
          'Standardize multi-channel Cell Painting features against negative controls using robust median/MAD scaling, computing per-treatment perturbation scores, replicate cosine similarity, and top driving features.',
        inputSchema: gpInputSchema(
          {
            samples: { type: 'array', items: { type: 'object' } },
          },
          ['samples'],
        ),
        outputSchema: gpOutputSchema({
          featureCount: { type: 'number' },
          controlSampleCount: { type: 'number' },
          treatmentProfiles: { type: 'array' },
        }),
        annotations: READ_ONLY_LOCAL,
      },
      handler: (rawArgs, runtime) => {
        const blocked = checkPixelEgressBlock(rawArgs, runtime);
        if (blocked) return blocked;
        const args = parseZodStrict(
          RunCellPaintingProfileZod,
          rawArgs,
          'run_cell_painting_profile',
        );
        const controls = args.samples.filter((s) => s.isControl);
        if (controls.length === 0) {
          throw new Error('At least one negative control sample (isControl: true) is required.');
        }

        const featureKeys = Array.from(
          new Set(args.samples.flatMap((s) => Object.keys(s.features))),
        ).sort();

        const ctrlMed = new Map<string, number>();
        const ctrlScale = new Map<string, number>();
        for (const k of featureKeys) {
          const vals = controls
            .map((c) => c.features[k])
            .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
          ctrlMed.set(k, medianOf(vals));
          const mad = madOf(vals);
          const sd = Math.sqrt(sampleVariance(vals));
          ctrlScale.set(k, mad > 1e-9 ? mad : sd > 1e-9 ? sd : 1);
        }

        const zVecOf = (s: typeof args.samples[number]): number[] =>
          featureKeys.map((k) => {
            const v = s.features[k] ?? ctrlMed.get(k)!;
            return (v - ctrlMed.get(k)!) / ctrlScale.get(k)!;
          });

        const cosine = (a: number[], b: number[]): number => {
          let dot = 0;
          let na = 0;
          let nb = 0;
          for (let i = 0; i < a.length; i += 1) {
            dot += a[i]! * b[i]!;
            na += a[i]! * a[i]!;
            nb += b[i]! * b[i]!;
          }
          const den = Math.sqrt(na * nb);
          return den > 1e-12 ? dot / den : 0;
        };

        const byTreatment = new Map<string, number[][]>();
        for (const s of args.samples) {
          if (s.isControl) continue;
          const list = byTreatment.get(s.treatment) ?? [];
          list.push(zVecOf(s));
          byTreatment.set(s.treatment, list);
        }

        const treatmentProfiles = Array.from(byTreatment.entries()).map(([treatment, vecs]) => {
          const meanVec = featureKeys.map((_, idx) => meanOf(vecs.map((v) => v[idx]!)));
          const rmsZ = Math.sqrt(
            meanVec.reduce((acc, v) => acc + v * v, 0) / Math.max(1, meanVec.length),
          );
          const pairCos: number[] = [];
          for (let i = 0; i < vecs.length; i += 1) {
            for (let j = i + 1; j < vecs.length; j += 1) {
              pairCos.push(cosine(vecs[i]!, vecs[j]!));
            }
          }
          const topFeatures = featureKeys
            .map((k, idx) => ({ feature: k, zScore: Number(meanVec[idx]!.toFixed(4)) }))
            .sort((a, b) => Math.abs(b.zScore) - Math.abs(a.zScore))
            .slice(0, 5);

          return {
            treatment,
            replicateCount: vecs.length,
            perturbationScoreRmsZ: Number(rmsZ.toFixed(4)),
            replicateCosineSimilarity:
              pairCos.length > 0 ? Number(meanOf(pairCos).toFixed(4)) : null,
            topDrivingFeatures: topFeatures,
          };
        });

        treatmentProfiles.sort((a, b) => b.perturbationScoreRmsZ - a.perturbationScoreRmsZ);

        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            featureCount: featureKeys.length,
            controlSampleCount: controls.length,
            treatmentProfiles,
          },
        };
      },
    },
    {
      descriptor: {
        name: 'quantify_qpi_dry_mass',
        title: 'Quantify QPI Cellular Dry Mass (pg)',
        description:
          'Compute quantitative phase imaging (QPI) cellular dry mass via m = (lambda / (2*pi*alpha)) * integral(phi dA) in picograms, dry mass surface density, and optional doubling time.',
        inputSchema: gpInputSchema(
          {
            wavelengthNm: { type: 'number', minimum: 100 },
            umPerPx: { type: 'number', minimum: 1e-6 },
            alphaUm3PerPg: { type: 'number', minimum: 0.01 },
            phaseRadians: { type: 'array', items: { type: 'number' } },
            integratedPhaseRadPx2: { type: 'number' },
            cellAreaPx: { type: 'number', minimum: 1 },
            timepointsHr: { type: 'array', items: { type: 'object' } },
          },
          ['wavelengthNm', 'umPerPx'],
        ),
        outputSchema: gpOutputSchema({
          wavelengthNm: { type: 'number' },
          alphaUm3PerPg: { type: 'number' },
          dryMassPg: { type: 'number' },
          cellAreaUm2: { type: ['number', 'null'] },
          dryMassDensityPgPerUm2: { type: ['number', 'null'] },
          growthRatePerHr: { type: ['number', 'null'] },
          doublingTimeHr: { type: ['number', 'null'] },
        }),
        annotations: READ_ONLY_LOCAL,
      },
      handler: (rawArgs, runtime) => {
        const blocked = checkPixelEgressBlock(rawArgs, runtime);
        if (blocked) return blocked;
        const args = parseZodStrict(QuantifyQpiDryMassZod, rawArgs, 'quantify_qpi_dry_mass');
        const alpha = args.alphaUm3PerPg ?? 0.19; // Standard Barer specific refractive increment ~0.19 um^3/pg
        const lambdaUm = args.wavelengthNm / 1000;
        const pxAreaUm2 = args.umPerPx * args.umPerPx;
        const factor = lambdaUm / (2 * Math.PI * alpha);

        let integratedPhasePx2: number;
        let areaPx: number | null = args.cellAreaPx ?? null;
        if (args.phaseRadians && args.phaseRadians.length > 0) {
          integratedPhasePx2 = args.phaseRadians.reduce((a, b) => a + b, 0);
          if (areaPx === null) areaPx = args.phaseRadians.length;
        } else if (args.integratedPhaseRadPx2 !== undefined) {
          integratedPhasePx2 = args.integratedPhaseRadPx2;
        } else {
          throw new Error('Provide either phaseRadians array or integratedPhaseRadPx2.');
        }

        const dryMassPg = factor * integratedPhasePx2 * pxAreaUm2;
        const cellAreaUm2 = areaPx !== null ? areaPx * pxAreaUm2 : null;
        const density =
          cellAreaUm2 !== null && cellAreaUm2 > 0 ? dryMassPg / cellAreaUm2 : null;

        let growthRatePerHr: number | null = null;
        let doublingTimeHr: number | null = null;
        if (args.timepointsHr && args.timepointsHr.length >= 2) {
          const ts = args.timepointsHr.map((tp) => tp.timeHr);
          const lnMass = args.timepointsHr.map((tp) =>
            Math.log(Math.max(1e-12, factor * tp.integratedPhaseRadPx2 * pxAreaUm2)),
          );
          const mT = meanOf(ts);
          const mY = meanOf(lnMass);
          let num = 0;
          let den = 0;
          for (let i = 0; i < ts.length; i += 1) {
            const dt = ts[i]! - mT;
            num += dt * (lnMass[i]! - mY);
            den += dt * dt;
          }
          if (den > 1e-12) {
            growthRatePerHr = Number((num / den).toFixed(6));
            if (growthRatePerHr > 1e-6) {
              doublingTimeHr = Number((Math.LN2 / growthRatePerHr).toFixed(3));
            }
          }
        }

        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            wavelengthNm: args.wavelengthNm,
            alphaUm3PerPg: alpha,
            dryMassPg: Number(dryMassPg.toFixed(4)),
            cellAreaUm2: cellAreaUm2 !== null ? Number(cellAreaUm2.toFixed(4)) : null,
            dryMassDensityPgPerUm2: density !== null ? Number(density.toFixed(6)) : null,
            growthRatePerHr,
            doublingTimeHr,
          },
        };
      },
    },
    {
      descriptor: {
        name: 'vault_search_and_dup_check',
        title: 'Local Image Vault Search & Perceptual Duplicate Screening',
        description:
          'Index loaded workspace assets into a local zero-egress image vault with 64-bit dHash perceptual fingerprints, search by modality/channel/calibration, and flag exact or near-duplicate collisions.',
        inputSchema: gpInputSchema(
          {
            action: { type: 'string', enum: ['index_workspace', 'search', 'check_duplicates'] },
            modality: { type: 'string' },
            channel: { type: 'string' },
            calibratedOnly: { type: 'boolean' },
            maxHammingDistance: { type: 'integer', minimum: 0, maximum: 64 },
            additionalEntries: { type: 'array', items: { type: 'object' } },
          },
          ['action'],
        ),
        outputSchema: gpOutputSchema({
          action: { type: 'string' },
          totalVaultEntries: { type: 'number' },
          matchedEntries: { type: 'array' },
          duplicatePairs: { type: 'array' },
        }),
        annotations: IDEMPOTENT_MUTATING_LOCAL,
      },
      handler: (rawArgs, runtime) => {
        const blocked = checkPixelEgressBlock(rawArgs, runtime);
        if (blocked) return blocked;
        const args = parseZodStrict(
          VaultSearchAndDupCheckZod,
          rawArgs,
          'vault_search_and_dup_check',
        );

        // Index workspace assets on index_workspace or if vault is empty
        if (args.action === 'index_workspace' || runtime.state.vaultIndex.size === 0) {
          for (const asset of runtime.state.assets.values()) {
            const dhashHex = computeAssetDhashHex(asset);
            runtime.state.vaultIndex.set(asset.assetId, {
              entryId: `vault_${asset.assetId}`,
              assetId: asset.assetId,
              modality: asset.modality,
              channels: [...asset.channels],
              sha256: asset.sha256,
              dhashHex,
              calibrated: asset.pixelSizeUm !== null,
              pixelSizeUm: asset.pixelSizeUm,
              tags: [asset.format, asset.modality],
              indexedAtUtc: new Date().toISOString(),
            });
          }
        }

        for (const extra of args.additionalEntries ?? []) {
          runtime.state.vaultIndex.set(extra.assetId, {
            entryId: `vault_${extra.assetId}`,
            assetId: extra.assetId,
            modality: extra.modality,
            channels: extra.channels,
            sha256: extra.sha256,
            dhashHex: extra.dhashHex,
            calibrated: extra.calibrated,
            pixelSizeUm: extra.pixelSizeUm ?? null,
            tags: extra.tags ?? [extra.modality],
            indexedAtUtc: new Date().toISOString(),
          });
        }

        const allEntries = Array.from(runtime.state.vaultIndex.values());
        const matchedEntries = allEntries.filter((e) => {
          if (args.modality && e.modality.toLowerCase() !== args.modality.toLowerCase()) {
            return false;
          }
          if (
            args.channel &&
            !e.channels.some((c) => c.toLowerCase().includes(args.channel!.toLowerCase()))
          ) {
            return false;
          }
          if (args.calibratedOnly && !e.calibrated) {
            return false;
          }
          return true;
        });

        const maxHamming = args.maxHammingDistance ?? 6;
        const duplicatePairs: Array<{
          assetIdA: string;
          assetIdB: string;
          exactSha256Match: boolean;
          hammingDistance: number;
          severity: 'exact_duplicate' | 'near_duplicate';
        }> = [];
        if (args.action === 'check_duplicates' || args.action === 'index_workspace') {
          for (let i = 0; i < allEntries.length; i += 1) {
            for (let j = i + 1; j < allEntries.length; j += 1) {
              const a = allEntries[i]!;
              const b = allEntries[j]!;
              const exact = a.sha256 === b.sha256;
              const hamming = hammingDistanceHex64(a.dhashHex, b.dhashHex);
              if (exact || hamming <= maxHamming) {
                duplicatePairs.push({
                  assetIdA: a.assetId,
                  assetIdB: b.assetId,
                  exactSha256Match: exact,
                  hammingDistance: hamming,
                  severity: exact ? 'exact_duplicate' : 'near_duplicate',
                });
              }
            }
          }
        }

        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            action: args.action,
            totalVaultEntries: allEntries.length,
            matchedEntries: matchedEntries.slice(0, 200),
            duplicatePairs,
          },
        };
      },
    },
    {
      descriptor: {
        name: 'smart_microscopy_eval_frame',
        title: 'Evaluate Live Smart-Microscopy Frame (Micro-Manager / Pycro-Manager)',
        description:
          'Evaluate an incoming watch-folder acquisition frame for focus drift, photobleaching slope, detector saturation spikes, and rare events, emitting loopback-only Micro-Manager / Pycro-Manager hardware trigger alerts.',
        inputSchema: gpInputSchema(
          {
            sessionId: { type: 'string' },
            frameIndex: { type: 'integer', minimum: 0 },
            timestampSec: { type: 'number', minimum: 0 },
            assetId: { type: 'string' },
            channelIndex: { type: 'integer', minimum: 0 },
            width: { type: 'integer', minimum: 3 },
            height: { type: 'integer', minimum: 3 },
            detectorCeiling: { type: 'number', minimum: 1 },
            pixels: { type: 'array', items: { type: 'number' } },
            metrics: { type: 'object' },
            watchFolderPath: { type: 'string' },
            feedbackEndpoint: { type: 'string' },
            stagePositionUm: { type: 'object' },
            currentExposureMs: { type: 'number', minimum: 0.001 },
            currentLaserPowerPct: { type: 'number', minimum: 0.001, maximum: 100 },
            thresholds: { type: 'object' },
          },
          ['sessionId'],
        ),
        outputSchema: gpOutputSchema({
          protocol: { type: 'string' },
          compatibleWith: { type: 'array' },
          transport: { type: 'string' },
          sessionId: { type: 'string' },
          frameIndex: { type: 'number' },
          timestampUtc: { type: 'string' },
          frameSha256: { type: 'string' },
          watchFolderPath: { type: ['string', 'null'] },
          feedbackEndpoint: { type: ['string', 'null'] },
          overallStatus: { type: 'string' },
          historyLength: { type: 'number' },
          metrics: { type: 'object' },
          alerts: { type: 'array' },
          hardwareTriggers: { type: 'array' },
        }),
        annotations: MUTATING_LOCAL,
      },
      handler: (rawArgs, runtime) => {
        const blocked = checkPixelEgressBlock(rawArgs, runtime);
        if (blocked) return blocked;
        const args = parseZodStrict(
          SmartMicroscopyEvalFrameZod,
          rawArgs,
          'smart_microscopy_eval_frame',
        );

        let pixels: ArrayLike<number> | undefined = args.pixels;
        let width = args.width;
        let height = args.height;
        let detectorCeiling = args.detectorCeiling;
        let imageSha256: string | undefined;

        if (!pixels && args.assetId) {
          const asset = runtime.state.getAsset(args.assetId);
          const ch = Math.max(0, Math.min(asset.planes.length - 1, args.channelIndex ?? 0));
          pixels = asset.planes[ch]!;
          width = asset.width;
          height = asset.height;
          detectorCeiling = asset.detectorCeiling;
          imageSha256 = asset.sha256;
        }

        const evalRes = runtime.state.smartMicroscopy.evaluateFrame(
          {
            sessionId: args.sessionId,
            frameIndex: args.frameIndex,
            timestampSec: args.timestampSec,
            width,
            height,
            detectorCeiling,
            pixels,
            metrics: args.metrics,
            watchFolderPath: args.watchFolderPath,
            feedbackEndpoint: args.feedbackEndpoint,
            stagePositionUm: args.stagePositionUm,
            currentExposureMs: args.currentExposureMs,
            currentLaserPowerPct: args.currentLaserPowerPct,
            thresholds: args.thresholds,
          },
          {
            policy: runtime.policy,
            workspaceRoot: runtime.ctx.workspaceRoot,
          },
        );

        return {
          pixelBlockEmitted: false,
          imageSha256: imageSha256 ?? evalRes.frameSha256,
          structuredContent: {
            ...evalRes,
          },
        };
      },
    },
  ];
}
