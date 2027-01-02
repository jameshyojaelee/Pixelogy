/**
 * Closed-Loop Self-Verifying Pilot -> QC -> Approve -> Batch Scientific Agent (`PilotQcWorkflow`).
 *
 * Deterministic Analysis State Machine:
 *   inspect_cohort
 *     -> run_3fov_pilot
 *     -> evaluate_pilot_qc (size/shape outlier rate, blank-well FP, intensity bimodality, focus sharpness, saturation)
 *     -> propose_tuning_or_fewshot
 *     -> await_human_approval  [HARD GATE: explicit HMAC-signed human approval token REQUIRED!]
 *     -> execute_full_quantdag
 *     -> run_forensics_and_reviewer2
 *     -> assemble_verified_package
 *     -> completed (or halted_rejected)
 *
 * Strict Air-Gapped VLM Policy:
 * - Honors `open_local_default`, `metrics_only_redaction`, and `airgapped_local_only`.
 * - Under `airgapped_local_only`: blocks ALL remote (non-loopback) endpoints and pixel egress,
 *   while allowing loopback-only (`127.0.0.1` / `localhost` / `[::1]`) local VLM metadata when configured.
 */

import crypto from 'node:crypto';
import type { JournalPresetId, PrivacyPolicy } from '@pixelogy/data';
import { canonicalJson, sha256Hex } from '@pixelogy/core';
import {
  computeChannelHistogram,
  runReviewer2AuditOnWorkspace,
  type LoadedImageAsset,
  type PixelogyMcpState,
} from './engine.js';
import {
  PRIVACY_AIRGAP_EXTERNAL_URL_BLOCKED,
  PRIVACY_PIXEL_REDACTED,
  evaluatePixelEgress,
  isLoopbackUrl,
} from './privacy.js';
import { computeFramePixelStats } from './smart-microscopy.js';
import type { ToolExecutionContext } from './types.js';

export type PilotWorkflowStage =
  | 'inspect_cohort'
  | 'run_3fov_pilot'
  | 'evaluate_pilot_qc'
  | 'propose_tuning_or_fewshot'
  | 'await_human_approval'
  | 'execute_full_quantdag'
  | 'run_forensics_and_reviewer2'
  | 'assemble_verified_package'
  | 'completed'
  | 'halted_rejected';

export interface PilotQcThresholds {
  maxSizeShapeOutlierRate: number;
  maxBlankWellFpRate: number;
  minIntensityBimodality: number;
  minFocusSharpness: number;
  maxSaturationFraction: number;
}

export const DEFAULT_PILOT_QC_THRESHOLDS: PilotQcThresholds = {
  maxSizeShapeOutlierRate: 0.15,
  maxBlankWellFpRate: 0.05,
  minIntensityBimodality: 0.555,
  minFocusSharpness: 0.005,
  maxSaturationFraction: 0.01,
};

export interface PilotFovMetrics {
  fovId: string;
  assetId?: string;
  sha256: string;
  objectCount: number;
  sizeShapeOutlierRate: number;
  blankWellFpRate: number;
  intensityBimodality: number;
  focusSharpness: number;
  saturationFraction: number;
  meanIntensity: number;
  calibrated: boolean;
}

export interface PilotQcCheckResult {
  axis:
    | 'size_shape_outlier_rate'
    | 'blank_well_fp_rate'
    | 'intensity_bimodality'
    | 'focus_sharpness'
    | 'saturation_fraction';
  status: 'PASS' | 'WARN' | 'FAIL';
  observed: number;
  threshold: number;
  comparator: '<=' | '>=';
  detail: string;
}

export interface PilotTuningProposal {
  proposalId: string;
  targetAxis: PilotQcCheckResult['axis'];
  action: string;
  suggestedParams: Record<string, number | string | boolean>;
  requiresFewShotFeedback: boolean;
  status: 'proposed' | 'applied' | 'dismissed';
}

export interface AirGappedVlmConfig {
  enabled: boolean;
  endpoint?: string;
  modelName?: string;
  includePixels?: boolean;
}

export interface AirGappedVlmResolution {
  enabled: boolean;
  mode: 'disabled' | 'loopback_local_metadata_only' | 'loopback_local_vision' | 'cloud_preview';
  endpoint: string | null;
  modelName: string | null;
  pixelEgressAllowed: boolean;
  policyNote: string;
}

export interface StageTransitionEntry {
  stage: PilotWorkflowStage;
  timestampUtc: string;
  summary: string;
}

export interface VerifiedAnalysisPackage {
  packageId: string;
  workflowId: string;
  cohortName: string;
  assembledAtUtc: string;
  approvedBy: string;
  approvalTimestampUtc: string;
  approvalTokenSha256: string;
  cohortFingerprintSha256: string;
  pilotFovCount: number;
  fullBatchAssetCount: number;
  qcOverallStatus: 'PASS' | 'WARN' | 'FAIL';
  tuningAppliedCount: number;
  quantDagSummary: {
    executedCount: number;
    totalObjectsDetected: number;
    meanIntensityAcrossCohort: number;
    calibratedAssetFraction: number;
    perAssetDigests: Array<{
      assetId: string;
      sha256: string;
      objectCount: number;
      meanIntensity: number;
      saturatedFraction: number;
    }>;
  };
  forensicsAndReviewer2: {
    auditRunId: string;
    journalProfile: JournalPresetId;
    verdictStatus: string;
    errorCount: number;
    warningCount: number;
    duplicateAssetSha256Count: number;
  };
  packageSha256: string;
}

export interface PilotWorkflowState {
  workflowId: string;
  cohortName: string;
  modality: string;
  journalProfile: JournalPresetId;
  createdAtUtc: string;
  updatedAtUtc: string;
  stage: PilotWorkflowStage;
  stageHistory: StageTransitionEntry[];
  assetIds: string[];
  blankWellAssetIds: string[];
  cohortFingerprintSha256: string;
  pilotFovIds: string[];
  pilotFovMetrics: PilotFovMetrics[];
  thresholds: PilotQcThresholds;
  qcChecks: PilotQcCheckResult[];
  qcOverallStatus: 'PENDING' | 'PASS' | 'WARN' | 'FAIL';
  qcDigestSha256: string | null;
  tuningProposals: PilotTuningProposal[];
  vlmResolution: AirGappedVlmResolution;
  humanApproval: {
    required: true;
    approved: boolean;
    rejected: boolean;
    approvalTokenIssued: boolean;
    approvalTokenHint: string | null;
    approvedBy: string | null;
    approvedAtUtc: string | null;
    decisionNotes: string | null;
  };
  verifiedPackage: VerifiedAnalysisPackage | null;
}

const PILOT_APPROVAL_SECRET = crypto.randomBytes(32);

export function computePilotApprovalToken(
  workflowId: string,
  cohortFingerprintSha256: string,
  qcDigestSha256: string,
): string {
  return crypto
    .createHmac('sha256', PILOT_APPROVAL_SECRET)
    .update(`${workflowId}:${cohortFingerprintSha256}:${qcDigestSha256}`)
    .digest('hex')
    .slice(0, 32);
}

function constantTimeTokenEquals(provided: string, expected: string): boolean {
  const a = Buffer.from(provided.trim().toLowerCase(), 'utf8');
  const b = Buffer.from(expected.trim().toLowerCase(), 'utf8');
  if (a.length !== b.length) {
    crypto.timingSafeEqual(b, b);
    return false;
  }
  return crypto.timingSafeEqual(a, b);
}

/**
 * Evaluates air-gapped VLM settings against the active 3-tier privacy policy.
 * - Under `airgapped_local_only`:
 *   - Non-loopback endpoints are HARD-BLOCKED (`PRIVACY_AIRGAP_EXTERNAL_URL_BLOCKED`).
 *   - `includePixels: true` is HARD-BLOCKED (`PRIVACY_PIXEL_REDACTED`) unless the caller is
 *     a verified local loopback vision host with a configured loopback `localVisionEndpoint`.
 *   - Loopback endpoints without pixels are allowed as `loopback_local_metadata_only`.
 */
export function resolveAirGappedVlmPolicy(
  vlm: AirGappedVlmConfig | undefined,
  policy: PrivacyPolicy,
  ctx: ToolExecutionContext,
): AirGappedVlmResolution {
  if (!vlm?.enabled) {
    return {
      enabled: false,
      mode: 'disabled',
      endpoint: null,
      modelName: null,
      pixelEgressAllowed: false,
      policyNote: 'VLM assistance disabled; deterministic numeric pilot QC active.',
    };
  }

  const endpoint = vlm.endpoint?.trim() || policy.localVisionEndpoint || '';
  const modelName = vlm.modelName?.trim() || 'local-vlm';
  const wantsPixels = vlm.includePixels === true;

  if (policy.tier === 'airgapped_local_only') {
    if (endpoint.length > 0 && !isLoopbackUrl(endpoint)) {
      throw new Error(
        `${PRIVACY_AIRGAP_EXTERNAL_URL_BLOCKED}: Air-gapped policy blocks non-loopback VLM endpoint "${endpoint}". Only 127.0.0.1 / localhost / [::1] endpoints are permitted.`,
      );
    }
    if (wantsPixels) {
      const egress = evaluatePixelEgress(policy, {
        isLocalLoopbackVisionCaller: ctx.isLocalLoopbackVisionCaller,
      });
      if (!egress.allowed) {
        throw new Error(`${PRIVACY_PIXEL_REDACTED}: ${egress.reason}`);
      }
      return {
        enabled: true,
        mode: 'loopback_local_vision',
        endpoint: endpoint || policy.localVisionEndpoint || null,
        modelName,
        pixelEgressAllowed: true,
        policyNote:
          'Air-gapped loopback local vision verified; pixels restricted strictly to 127.0.0.1/localhost.',
      };
    }
    return {
      enabled: true,
      mode: 'loopback_local_metadata_only',
      endpoint: endpoint || null,
      modelName,
      pixelEgressAllowed: false,
      policyNote:
        'Air-gapped loopback metadata-only VLM mode active; zero pixel egress permitted.',
    };
  }

  if (wantsPixels) {
    const egress = evaluatePixelEgress(policy, {
      isLocalLoopbackVisionCaller: ctx.isLocalLoopbackVisionCaller,
    });
    if (!egress.allowed) {
      throw new Error(`${PRIVACY_PIXEL_REDACTED}: ${egress.reason}`);
    }
    return {
      enabled: true,
      mode: isLoopbackUrl(endpoint) ? 'loopback_local_vision' : 'cloud_preview',
      endpoint: endpoint || null,
      modelName,
      pixelEgressAllowed: true,
      policyNote: 'Pixel preview permitted by active privacy policy.',
    };
  }

  return {
    enabled: true,
    mode: 'loopback_local_metadata_only',
    endpoint: endpoint || null,
    modelName,
    pixelEgressAllowed: false,
    policyNote: 'Metadata-only VLM mode active (zero pixel egress).',
  };
}

/**
 * Computes Sarle's bimodality coefficient BC = (skewness^2 + 1) / kurtosis on a raw pixel plane.
 * Values > 5/9 (~0.555) indicate bimodal foreground/background separation.
 */
export function computePlaneBimodalityAndObjects(
  asset: LoadedImageAsset,
  channelIndex = 0,
): {
  bimodality: number;
  objectCount: number;
  sizeShapeOutlierRate: number;
  focusSharpness: number;
  saturationFraction: number;
  meanIntensity: number;
} {
  const ch = Math.max(0, Math.min(asset.planes.length - 1, channelIndex));
  const plane = asset.planes[ch]!;
  const n = asset.width * asset.height;
  const hist = computeChannelHistogram(asset, ch);
  const frameStats = computeFramePixelStats(
    plane,
    asset.width,
    asset.height,
    asset.detectorCeiling,
  );

  // Compute central moments (mean, variance, skewness, kurtosis)
  const mean = hist.mean;
  let m2 = 0;
  let m3 = 0;
  let m4 = 0;
  for (let i = 0; i < n; i += 1) {
    const d = Number(plane[i] ?? 0) - mean;
    const d2 = d * d;
    m2 += d2;
    m3 += d2 * d;
    m4 += d2 * d2;
  }
  m2 /= Math.max(1, n);
  m3 /= Math.max(1, n);
  m4 /= Math.max(1, n);

  let bimodality = 0;
  if (m2 > 1e-12) {
    const sd = Math.sqrt(m2);
    const skew = m3 / (sd * sd * sd);
    const kurt = m4 / (m2 * m2);
    if (kurt > 1e-12) {
      bimodality = (skew * skew + 1) / kurt;
    }
  }

  // Deterministic lightweight connected-component object statistics above Otsu-like threshold
  const threshold = hist.median + Math.max(1, (hist.p99 - hist.median) * 0.35);
  const visited = new Uint8Array(n);
  const areas: number[] = [];
  const circularities: number[] = [];
  const w = asset.width;
  const h = asset.height;
  const queue = new Int32Array(n);

  for (let idx = 0; idx < n; idx += 1) {
    if (visited[idx] || Number(plane[idx] ?? 0) <= threshold) continue;
    let head = 0;
    let tail = 0;
    queue[tail++] = idx;
    visited[idx] = 1;
    let area = 0;
    let perimeter = 0;
    while (head < tail) {
      const cur = queue[head++]!;
      area += 1;
      const cx = cur % w;
      const cy = (cur - cx) / w;
      const neighbors = [
        cx > 0 ? cur - 1 : -1,
        cx + 1 < w ? cur + 1 : -1,
        cy > 0 ? cur - w : -1,
        cy + 1 < h ? cur + w : -1,
      ];
      for (const nb of neighbors) {
        if (nb < 0 || Number(plane[nb] ?? 0) <= threshold) {
          perimeter += 1;
        } else if (!visited[nb]) {
          visited[nb] = 1;
          queue[tail++] = nb;
        }
      }
    }
    if (area >= 4) {
      areas.push(area);
      const circ =
        perimeter > 0 ? Math.min(1, (4 * Math.PI * area) / (perimeter * perimeter)) : 0;
      circularities.push(circ);
    }
  }

  let outlierCount = 0;
  if (areas.length >= 4) {
    const sorted = [...areas].sort((a, b) => a - b);
    const q1 = sorted[Math.floor(sorted.length * 0.25)]!;
    const q3 = sorted[Math.floor(sorted.length * 0.75)]!;
    const iqr = Math.max(1, q3 - q1);
    const lo = q1 - 1.5 * iqr;
    const hi = q3 + 1.5 * iqr;
    for (let i = 0; i < areas.length; i += 1) {
      const a = areas[i]!;
      const c = circularities[i]!;
      if (a < lo || a > hi || c < 0.25) {
        outlierCount += 1;
      }
    }
  } else if (areas.length > 0) {
    for (const c of circularities) {
      if (c < 0.2) outlierCount += 1;
    }
  }

  const sizeShapeOutlierRate = areas.length > 0 ? outlierCount / areas.length : 0;

  return {
    bimodality: Number(Math.min(1, Math.max(0, bimodality)).toFixed(4)),
    objectCount: areas.length,
    sizeShapeOutlierRate: Number(sizeShapeOutlierRate.toFixed(4)),
    focusSharpness: Number(frameStats.sharpness.toFixed(6)),
    saturationFraction: Number(hist.saturatedFraction.toFixed(6)),
    meanIntensity: Number(hist.mean.toFixed(4)),
  };
}

function selectDeterministicPilotAssetIds(assetIds: string[]): string[] {
  const sorted = [...new Set(assetIds)].sort();
  if (sorted.length <= 3) return sorted;
  const mid = Math.floor((sorted.length - 1) / 2);
  return [sorted[0]!, sorted[mid]!, sorted[sorted.length - 1]!];
}

export interface StartPilotWorkflowInput {
  cohortName: string;
  assetIds?: string[];
  blankWellAssetIds?: string[];
  modality?: string;
  journalProfile?: JournalPresetId;
  channelIndex?: number;
  thresholds?: Partial<PilotQcThresholds>;
  syntheticPilotFovs?: Array<{
    fovId: string;
    objectCount: number;
    sizeShapeOutlierRate: number;
    blankWellFpRate: number;
    intensityBimodality: number;
    focusSharpness: number;
    saturationFraction: number;
    meanIntensity: number;
    calibrated?: boolean;
  }>;
  vlmAssist?: AirGappedVlmConfig;
}

export class PilotQcWorkflowEngine {
  /**
   * Stage 1 -> 2: `inspect_cohort -> run_3fov_pilot`.
   */
  static startWorkflow(
    input: StartPilotWorkflowInput,
    deps: {
      state: PixelogyMcpState;
      policy: PrivacyPolicy;
      ctx: ToolExecutionContext;
    },
  ): PilotWorkflowState {
    const vlmResolution = resolveAirGappedVlmPolicy(
      input.vlmAssist,
      deps.policy,
      deps.ctx,
    );

    const requestedAssets = input.assetIds ?? [];
    const loadedAssets: LoadedImageAsset[] = [];
    for (const id of requestedAssets) {
      loadedAssets.push(deps.state.getAsset(id));
    }

    const blankWellAssets: LoadedImageAsset[] = [];
    for (const id of input.blankWellAssetIds ?? []) {
      blankWellAssets.push(deps.state.getAsset(id));
    }

    if (loadedAssets.length === 0 && (!input.syntheticPilotFovs || input.syntheticPilotFovs.length === 0)) {
      throw new Error(
        'Provide at least one loaded assetId in assetIds (via load_fixture / inspect_image) or explicit syntheticPilotFovs.',
      );
    }

    const thresholds: PilotQcThresholds = {
      ...DEFAULT_PILOT_QC_THRESHOLDS,
      ...(input.thresholds ?? {}),
    };

    const now = new Date().toISOString();
    const workflowId = `pilot_${crypto.randomBytes(6).toString('hex')}`;
    const channelIndex = input.channelIndex ?? 0;

    // Stage 1: inspect_cohort
    const cohortItems =
      loadedAssets.length > 0
        ? loadedAssets.map((a) => ({ id: a.assetId, sha256: a.sha256 }))
        : (input.syntheticPilotFovs ?? []).map((f) => ({
            id: f.fovId,
            sha256: sha256Hex(canonicalJson(f)),
          }));
    const cohortFingerprintSha256 = sha256Hex(
      canonicalJson({
        cohortName: input.cohortName,
        cohortItems,
        blankWellAssetIds: blankWellAssets.map((a) => a.sha256),
      }),
    );

    const stageHistory: StageTransitionEntry[] = [
      {
        stage: 'inspect_cohort',
        timestampUtc: now,
        summary: `Inspected cohort "${input.cohortName}" (${cohortItems.length} FOV(s), ${blankWellAssets.length} blank well(s)).`,
      },
    ];

    // Measure blank-well FP rate once if blank-well assets exist
    let blankWellFpObjects = 0;
    for (const blank of blankWellAssets) {
      const m = computePlaneBimodalityAndObjects(blank, channelIndex);
      blankWellFpObjects += m.objectCount;
    }

    // Stage 2: run_3fov_pilot
    const pilotFovMetrics: PilotFovMetrics[] = [];
    if (loadedAssets.length > 0) {
      const pilotIds = selectDeterministicPilotAssetIds(loadedAssets.map((a) => a.assetId));
      const rawPerFov = pilotIds.map((pid) => {
        const asset = deps.state.getAsset(pid);
        return { asset, metrics: computePlaneBimodalityAndObjects(asset, channelIndex) };
      });
      const meanSampleObj = Math.max(
        1,
        rawPerFov.reduce((acc, r) => acc + r.metrics.objectCount, 0) / rawPerFov.length,
      );
      const blankFpRate =
        blankWellAssets.length > 0
          ? Number(
              Math.min(1, blankWellFpObjects / (blankWellAssets.length * meanSampleObj)).toFixed(4),
            )
          : 0;

      for (const { asset, metrics } of rawPerFov) {
        pilotFovMetrics.push({
          fovId: asset.assetId,
          assetId: asset.assetId,
          sha256: asset.sha256,
          objectCount: metrics.objectCount,
          sizeShapeOutlierRate: metrics.sizeShapeOutlierRate,
          blankWellFpRate: blankFpRate,
          intensityBimodality: metrics.bimodality,
          focusSharpness: metrics.focusSharpness,
          saturationFraction: metrics.saturationFraction,
          meanIntensity: metrics.meanIntensity,
          calibrated: asset.pixelSizeUm !== null,
        });
      }
    } else {
      const chosen = (input.syntheticPilotFovs ?? []).slice(0, 3);
      for (const fov of chosen) {
        pilotFovMetrics.push({
          fovId: fov.fovId,
          sha256: sha256Hex(canonicalJson(fov)),
          objectCount: fov.objectCount,
          sizeShapeOutlierRate: fov.sizeShapeOutlierRate,
          blankWellFpRate: fov.blankWellFpRate,
          intensityBimodality: fov.intensityBimodality,
          focusSharpness: fov.focusSharpness,
          saturationFraction: fov.saturationFraction,
          meanIntensity: fov.meanIntensity,
          calibrated: fov.calibrated ?? true,
        });
      }
    }

    stageHistory.push({
      stage: 'run_3fov_pilot',
      timestampUtc: new Date().toISOString(),
      summary: `Executed deterministic ${pilotFovMetrics.length}-FOV pilot (${pilotFovMetrics.map((f) => f.fovId).join(', ')}).`,
    });

    const workflow: PilotWorkflowState = {
      workflowId,
      cohortName: input.cohortName,
      modality: input.modality ?? loadedAssets[0]?.modality ?? 'fluorescence_2d',
      journalProfile: input.journalProfile ?? 'nature',
      createdAtUtc: now,
      updatedAtUtc: new Date().toISOString(),
      stage: 'run_3fov_pilot',
      stageHistory,
      assetIds: loadedAssets.map((a) => a.assetId),
      blankWellAssetIds: blankWellAssets.map((a) => a.assetId),
      cohortFingerprintSha256,
      pilotFovIds: pilotFovMetrics.map((f) => f.fovId),
      pilotFovMetrics,
      thresholds,
      qcChecks: [],
      qcOverallStatus: 'PENDING',
      qcDigestSha256: null,
      tuningProposals: [],
      vlmResolution,
      humanApproval: {
        required: true,
        approved: false,
        rejected: false,
        approvalTokenIssued: false,
        approvalTokenHint: null,
        approvedBy: null,
        approvedAtUtc: null,
        decisionNotes: null,
      },
      verifiedPackage: null,
    };

    deps.state.pilotWorkflows.set(workflowId, workflow);
    return workflow;
  }

  /**
   * Stage 3 -> 4 -> 5: `evaluate_pilot_qc -> propose_tuning_or_fewshot -> await_human_approval`.
   * Issues an explicit HMAC-SHA256 approval token that MUST be returned by a human reviewer
   * before full batch execution is allowed.
   */
  static evaluatePilotQc(
    input: {
      workflowId: string;
      thresholds?: Partial<PilotQcThresholds>;
      vlmAssist?: AirGappedVlmConfig;
    },
    deps: {
      state: PixelogyMcpState;
      policy: PrivacyPolicy;
      ctx: ToolExecutionContext;
    },
  ): {
    workflow: PilotWorkflowState;
    issuedApprovalToken: string;
  } {
    const workflow = deps.state.pilotWorkflows.get(input.workflowId);
    if (!workflow) {
      throw new Error(`PILOT_WORKFLOW_NOT_FOUND: Workflow "${input.workflowId}" not found.`);
    }
    if (workflow.stage === 'completed') {
      throw new Error(`Workflow "${input.workflowId}" is already completed.`);
    }

    if (input.vlmAssist) {
      workflow.vlmResolution = resolveAirGappedVlmPolicy(
        input.vlmAssist,
        deps.policy,
        deps.ctx,
      );
    }

    const th: PilotQcThresholds = {
      ...workflow.thresholds,
      ...(input.thresholds ?? {}),
    };
    workflow.thresholds = th;

    const fovs = workflow.pilotFovMetrics;
    const mean = (fn: (f: PilotFovMetrics) => number) =>
      fovs.length > 0 ? fovs.reduce((acc, f) => acc + fn(f), 0) / fovs.length : 0;
    const max = (fn: (f: PilotFovMetrics) => number) =>
      fovs.length > 0 ? Math.max(...fovs.map(fn)) : 0;
    const min = (fn: (f: PilotFovMetrics) => number) =>
      fovs.length > 0 ? Math.min(...fovs.map(fn)) : 0;

    const obsOutlier = Number(mean((f) => f.sizeShapeOutlierRate).toFixed(4));
    const obsBlankFp = Number(max((f) => f.blankWellFpRate).toFixed(4));
    const obsBimodality = Number(mean((f) => f.intensityBimodality).toFixed(4));
    const obsSharpness = Number(min((f) => f.focusSharpness).toFixed(6));
    const obsSat = Number(max((f) => f.saturationFraction).toFixed(6));

    const checks: PilotQcCheckResult[] = [
      {
        axis: 'size_shape_outlier_rate',
        status:
          obsOutlier <= th.maxSizeShapeOutlierRate
            ? 'PASS'
            : obsOutlier <= th.maxSizeShapeOutlierRate * 1.5
              ? 'WARN'
              : 'FAIL',
        observed: obsOutlier,
        threshold: th.maxSizeShapeOutlierRate,
        comparator: '<=',
        detail: `Mean size/shape outlier rate across ${fovs.length} pilot FOV(s) is ${(obsOutlier * 100).toFixed(1)}% (limit <= ${(th.maxSizeShapeOutlierRate * 100).toFixed(1)}%).`,
      },
      {
        axis: 'blank_well_fp_rate',
        status:
          obsBlankFp <= th.maxBlankWellFpRate
            ? 'PASS'
            : obsBlankFp <= th.maxBlankWellFpRate * 2
              ? 'WARN'
              : 'FAIL',
        observed: obsBlankFp,
        threshold: th.maxBlankWellFpRate,
        comparator: '<=',
        detail: `Max blank-well false-positive rate is ${(obsBlankFp * 100).toFixed(2)}% (limit <= ${(th.maxBlankWellFpRate * 100).toFixed(2)}%).`,
      },
      {
        axis: 'intensity_bimodality',
        status:
          obsBimodality >= th.minIntensityBimodality
            ? 'PASS'
            : obsBimodality >= th.minIntensityBimodality * 0.8
              ? 'WARN'
              : 'FAIL',
        observed: obsBimodality,
        threshold: th.minIntensityBimodality,
        comparator: '>=',
        detail: `Mean Sarle bimodality coefficient is ${obsBimodality.toFixed(3)} (target >= ${th.minIntensityBimodality.toFixed(3)}).`,
      },
      {
        axis: 'focus_sharpness',
        status:
          obsSharpness >= th.minFocusSharpness
            ? 'PASS'
            : obsSharpness >= th.minFocusSharpness * 0.6
              ? 'WARN'
              : 'FAIL',
        observed: obsSharpness,
        threshold: th.minFocusSharpness,
        comparator: '>=',
        detail: `Min pilot FOV normalized Laplacian sharpness is ${obsSharpness.toFixed(5)} (target >= ${th.minFocusSharpness.toFixed(5)}).`,
      },
      {
        axis: 'saturation_fraction',
        status:
          obsSat <= th.maxSaturationFraction
            ? 'PASS'
            : obsSat <= th.maxSaturationFraction * 2
              ? 'WARN'
              : 'FAIL',
        observed: obsSat,
        threshold: th.maxSaturationFraction,
        comparator: '<=',
        detail: `Max detector saturation fraction is ${(obsSat * 100).toFixed(3)}% (limit <= ${(th.maxSaturationFraction * 100).toFixed(3)}%).`,
      },
    ];

    const overallStatus: 'PASS' | 'WARN' | 'FAIL' = checks.some((c) => c.status === 'FAIL')
      ? 'FAIL'
      : checks.some((c) => c.status === 'WARN')
        ? 'WARN'
        : 'PASS';

    // Stage 4: propose_tuning_or_fewshot
    const proposals: PilotTuningProposal[] = [];
    for (const chk of checks) {
      if (chk.status === 'PASS') continue;
      if (chk.axis === 'size_shape_outlier_rate') {
        proposals.push({
          proposalId: `tune_${crypto.randomBytes(4).toString('hex')}`,
          targetAxis: chk.axis,
          action:
            'Adjust cell diameter/flow threshold and enqueue top-10 uncertain masks for few-shot human proofreading (`adapt_model_from_mask`).',
          suggestedParams: { flowThreshold: 0.35, minAreaPx: 16, fewShotSamples: 10 },
          requiresFewShotFeedback: true,
          status: 'proposed',
        });
      } else if (chk.axis === 'blank_well_fp_rate') {
        proposals.push({
          proposalId: `tune_${crypto.randomBytes(4).toString('hex')}`,
          targetAxis: chk.axis,
          action:
            'Raise foreground SNR gate and enable rolling-ball background subtraction calibrated against blank wells.',
          suggestedParams: { minSnr: 4.0, backgroundMethod: 'rolling_ball', radiusPx: 25 },
          requiresFewShotFeedback: false,
          status: 'proposed',
        });
      } else if (chk.axis === 'intensity_bimodality') {
        proposals.push({
          proposalId: `tune_${crypto.randomBytes(4).toString('hex')}`,
          targetAxis: chk.axis,
          action:
            'Switch from global Otsu threshold to gradient-flow / adaptive local segmentation (`segment_gradient_flows`).',
          suggestedParams: { method: 'gradient_flows', tileSizePx: 128 },
          requiresFewShotFeedback: true,
          status: 'proposed',
        });
      } else if (chk.axis === 'focus_sharpness') {
        proposals.push({
          proposalId: `tune_${crypto.randomBytes(4).toString('hex')}`,
          targetAxis: chk.axis,
          action:
            'Exclude out-of-focus FOVs below sharpness floor or select optimal Z-plane via sharpness maximization.',
          suggestedParams: { excludeBlurBelow: th.minFocusSharpness, zProjection: 'best_focus_plane' },
          requiresFewShotFeedback: false,
          status: 'proposed',
        });
      } else if (chk.axis === 'saturation_fraction') {
        proposals.push({
          proposalId: `tune_${crypto.randomBytes(4).toString('hex')}`,
          targetAxis: chk.axis,
          action:
            'Quarantine saturated FOVs from quantitative intensity ratios and flag INT-001 clipping in Reviewer #2.',
          suggestedParams: { quarantineSaturatedFovs: true, maxSaturationFraction: th.maxSaturationFraction },
          requiresFewShotFeedback: false,
          status: 'proposed',
        });
      }
    }

    const qcDigestSha256 = sha256Hex(
      canonicalJson({
        workflowId: workflow.workflowId,
        cohortFingerprintSha256: workflow.cohortFingerprintSha256,
        checks,
        proposals: proposals.map((p) => ({ targetAxis: p.targetAxis, action: p.action })),
      }),
    );

    const issuedApprovalToken = computePilotApprovalToken(
      workflow.workflowId,
      workflow.cohortFingerprintSha256,
      qcDigestSha256,
    );

    workflow.qcChecks = checks;
    workflow.qcOverallStatus = overallStatus;
    workflow.qcDigestSha256 = qcDigestSha256;
    workflow.tuningProposals = proposals;
    workflow.stage = 'await_human_approval';
    workflow.updatedAtUtc = new Date().toISOString();
    workflow.humanApproval = {
      required: true,
      approved: false,
      rejected: false,
      approvalTokenIssued: true,
      approvalTokenHint: `${issuedApprovalToken.slice(0, 6)}...${issuedApprovalToken.slice(-4)}`,
      approvedBy: null,
      approvedAtUtc: null,
      decisionNotes: null,
    };

    const ts = new Date().toISOString();
    workflow.stageHistory.push(
      {
        stage: 'evaluate_pilot_qc',
        timestampUtc: ts,
        summary: `Pilot QC verdict: ${overallStatus} (${checks.filter((c) => c.status === 'PASS').length}/5 axes passed).`,
      },
      {
        stage: 'propose_tuning_or_fewshot',
        timestampUtc: ts,
        summary: `Generated ${proposals.length} tuning/few-shot proposal(s).`,
      },
      {
        stage: 'await_human_approval',
        timestampUtc: ts,
        summary:
          'Batch execution LOCKED pending explicit human approval token (`pilot_workflow_approve`).',
      },
    );

    return { workflow, issuedApprovalToken };
  }

  /**
   * Verifies that a workflow has completed Pilot QC AND holds a valid human approval
   * before any batch QuantDAG execution is permitted.
   */
  static assertApprovedForBatch(workflowId: string, state: PixelogyMcpState): PilotWorkflowState {
    const workflow = state.pilotWorkflows.get(workflowId);
    if (!workflow) {
      throw new Error(`PILOT_WORKFLOW_NOT_FOUND: Workflow "${workflowId}" not found.`);
    }
    if (!workflow.qcDigestSha256) {
      throw new Error(
        `PILOT_QC_REQUIRED_BEFORE_APPROVAL: Workflow "${workflowId}" has not completed evaluate_pilot_qc yet; batch execution refused.`,
      );
    }
    if (!workflow.humanApproval.approved || workflow.humanApproval.rejected) {
      throw new Error(
        `HUMAN_APPROVAL_REQUIRED: Full batch QuantDAG execution for workflow "${workflowId}" is blocked until a human reviewer supplies the explicit approvalToken via pilot_workflow_approve.`,
      );
    }
    return workflow;
  }

  /**
   * Stage 5 -> 6 -> 7 -> 8 -> completed:
   * Verifies explicit human approval token (`approvalToken`), then executes:
   * `execute_full_quantdag -> run_forensics_and_reviewer2 -> assemble_verified_package -> completed`.
   */
  static approveAndExecute(
    input: {
      workflowId: string;
      approvalToken?: string;
      approverId: string;
      decision?: 'approve' | 'reject';
      applyTuningProposalIds?: string[];
      notes?: string;
    },
    deps: {
      state: PixelogyMcpState;
      policy: PrivacyPolicy;
    },
  ): {
    approved: boolean;
    executed: boolean;
    code?: string;
    reason?: string;
    workflow: PilotWorkflowState;
  } {
    const workflow = deps.state.pilotWorkflows.get(input.workflowId);
    if (!workflow) {
      throw new Error(`PILOT_WORKFLOW_NOT_FOUND: Workflow "${input.workflowId}" not found.`);
    }

    if (!workflow.qcDigestSha256) {
      return {
        approved: false,
        executed: false,
        code: 'PILOT_QC_REQUIRED_BEFORE_APPROVAL',
        reason:
          'Must run pilot_workflow_qc (evaluate_pilot_qc) before human approval or batch execution.',
        workflow,
      };
    }

    const decision = input.decision ?? 'approve';
    if (decision === 'reject') {
      const ts = new Date().toISOString();
      workflow.stage = 'halted_rejected';
      workflow.updatedAtUtc = ts;
      workflow.humanApproval.approved = false;
      workflow.humanApproval.rejected = true;
      workflow.humanApproval.approvedBy = input.approverId;
      workflow.humanApproval.approvedAtUtc = ts;
      workflow.humanApproval.decisionNotes = input.notes ?? 'Rejected by human reviewer.';
      workflow.stageHistory.push({
        stage: 'halted_rejected',
        timestampUtc: ts,
        summary: `Human reviewer "${input.approverId}" rejected batch execution.`,
      });
      return {
        approved: false,
        executed: false,
        code: 'HUMAN_APPROVAL_REJECTED',
        reason: 'Batch execution halted by human reviewer rejection.',
        workflow,
      };
    }

    // HARD GATE: explicit approvalToken MUST be supplied and match HMAC in constant time
    const expectedToken = computePilotApprovalToken(
      workflow.workflowId,
      workflow.cohortFingerprintSha256,
      workflow.qcDigestSha256,
    );
    if (
      typeof input.approvalToken !== 'string' ||
      input.approvalToken.trim().length < 16 ||
      !constantTimeTokenEquals(input.approvalToken, expectedToken)
    ) {
      return {
        approved: false,
        executed: false,
        code: 'HUMAN_APPROVAL_REQUIRED',
        reason:
          'Valid explicit human approvalToken from pilot_workflow_qc is required before execute_full_quantdag can run. Batch execution refused.',
        workflow,
      };
    }

    // Mark selected tuning proposals as applied
    const applySet = new Set(input.applyTuningProposalIds ?? []);
    let tuningAppliedCount = 0;
    for (const prop of workflow.tuningProposals) {
      if (applySet.has(prop.proposalId)) {
        prop.status = 'applied';
        tuningAppliedCount += 1;
      }
    }

    const approvalTs = new Date().toISOString();
    workflow.humanApproval.approved = true;
    workflow.humanApproval.rejected = false;
    workflow.humanApproval.approvedBy = input.approverId;
    workflow.humanApproval.approvedAtUtc = approvalTs;
    workflow.humanApproval.decisionNotes = input.notes ?? 'Approved for full QuantDAG batch.';

    // Stage 6: execute_full_quantdag
    workflow.stage = 'execute_full_quantdag';
    const perAssetDigests: VerifiedAnalysisPackage['quantDagSummary']['perAssetDigests'] = [];
    let calibratedCount = 0;

    if (workflow.assetIds.length > 0) {
      for (const assetId of workflow.assetIds) {
        const asset = deps.state.getAsset(assetId);
        const m = computePlaneBimodalityAndObjects(asset, 0);
        if (asset.pixelSizeUm !== null) calibratedCount += 1;
        perAssetDigests.push({
          assetId: asset.assetId,
          sha256: asset.sha256,
          objectCount: m.objectCount,
          meanIntensity: m.meanIntensity,
          saturatedFraction: m.saturationFraction,
        });
      }
    } else {
      for (const fov of workflow.pilotFovMetrics) {
        if (fov.calibrated) calibratedCount += 1;
        perAssetDigests.push({
          assetId: fov.fovId,
          sha256: fov.sha256,
          objectCount: fov.objectCount,
          meanIntensity: fov.meanIntensity,
          saturatedFraction: fov.saturationFraction,
        });
      }
    }

    const totalObjectsDetected = perAssetDigests.reduce((acc, d) => acc + d.objectCount, 0);
    const meanIntensityAcrossCohort =
      perAssetDigests.length > 0
        ? Number(
            (
              perAssetDigests.reduce((acc, d) => acc + d.meanIntensity, 0) /
              perAssetDigests.length
            ).toFixed(4),
          )
        : 0;
    const calibratedAssetFraction =
      perAssetDigests.length > 0
        ? Number((calibratedCount / perAssetDigests.length).toFixed(4))
        : 0;

    workflow.stageHistory.push({
      stage: 'execute_full_quantdag',
      timestampUtc: new Date().toISOString(),
      summary: `Executed full QuantDAG across ${perAssetDigests.length} asset(s); detected ${totalObjectsDetected} object(s).`,
    });

    // Stage 7: run_forensics_and_reviewer2
    workflow.stage = 'run_forensics_and_reviewer2';
    const ws = deps.state.buildWorkspaceSnapshot(deps.policy);
    const verdict = runReviewer2AuditOnWorkspace(ws, workflow.journalProfile);
    const auditRunId = `r2_pilot_${crypto.randomBytes(4).toString('hex')}`;
    deps.state.auditReports.set(auditRunId, verdict);
    deps.state.lastAuditRunId = auditRunId;

    // Duplicate SHA-256 check across cohort assets
    const seenHashes = new Set<string>();
    let duplicateAssetSha256Count = 0;
    for (const d of perAssetDigests) {
      if (seenHashes.has(d.sha256)) {
        duplicateAssetSha256Count += 1;
      } else {
        seenHashes.add(d.sha256);
      }
    }

    const verdictStatus = verdict.passed ? 'PASS' : 'FAIL';
    const errorCount = verdict.error_count ?? verdict.errors ?? 0;
    const warningCount = verdict.warning_count ?? verdict.warnings ?? 0;

    workflow.stageHistory.push({
      stage: 'run_forensics_and_reviewer2',
      timestampUtc: new Date().toISOString(),
      summary: `Reviewer #2 (${workflow.journalProfile}) verdict=${verdictStatus} (errors=${errorCount}, warnings=${warningCount}, duplicateHashes=${duplicateAssetSha256Count}).`,
    });

    // Stage 8: assemble_verified_package
    workflow.stage = 'assemble_verified_package';
    const packageId = `pkg_${crypto.randomBytes(6).toString('hex')}`;
    const assembledAtUtc = new Date().toISOString();
    const approvalTokenSha256 = sha256Hex(expectedToken);

    const packageBody = {
      packageId,
      workflowId: workflow.workflowId,
      cohortName: workflow.cohortName,
      assembledAtUtc,
      approvedBy: input.approverId,
      approvalTimestampUtc: approvalTs,
      approvalTokenSha256,
      cohortFingerprintSha256: workflow.cohortFingerprintSha256,
      pilotFovCount: workflow.pilotFovMetrics.length,
      fullBatchAssetCount: perAssetDigests.length,
      qcOverallStatus:
        workflow.qcOverallStatus === 'PENDING' ? ('PASS' as const) : workflow.qcOverallStatus,
      tuningAppliedCount,
      quantDagSummary: {
        executedCount: perAssetDigests.length,
        totalObjectsDetected,
        meanIntensityAcrossCohort,
        calibratedAssetFraction,
        perAssetDigests,
      },
      forensicsAndReviewer2: {
        auditRunId,
        journalProfile: workflow.journalProfile,
        verdictStatus,
        errorCount,
        warningCount,
        duplicateAssetSha256Count,
      },
    };

    const verifiedPackage: VerifiedAnalysisPackage = {
      ...packageBody,
      packageSha256: sha256Hex(canonicalJson(packageBody)),
    };

    workflow.verifiedPackage = verifiedPackage;
    workflow.stageHistory.push({
      stage: 'assemble_verified_package',
      timestampUtc: assembledAtUtc,
      summary: `Assembled verified package ${packageId} (sha256=${verifiedPackage.packageSha256.slice(0, 16)}...).`,
    });

    workflow.stage = 'completed';
    workflow.updatedAtUtc = new Date().toISOString();
    workflow.stageHistory.push({
      stage: 'completed',
      timestampUtc: workflow.updatedAtUtc,
      summary: 'Closed-loop self-verifying workflow completed.',
    });

    return {
      approved: true,
      executed: true,
      workflow,
    };
  }
}
