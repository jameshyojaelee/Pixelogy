/**
 * Smart-Microscopy Live Watch-Folder & Hardware Feedback Bridge
 * (`Micro-Manager` / `Pycro-Manager` compatible).
 *
 * Evaluates incoming acquisition frames for:
 *  1. Focus drift (normalized 2D discrete Laplacian variance / sharpness vs baseline)
 *  2. Photobleaching slope (OLS decay slope & cumulative intensity loss across rolling frames)
 *  3. Detector saturation spikes (saturated fraction & spike delta vs rolling median)
 *  4. Rare-event detection (online z-score & optional classifier event score)
 *
 * Strict privacy & safety invariant:
 * - Hardware trigger feedback NEVER leaves loopback (`127.0.0.1`, `localhost`, `[::1]`).
 * - Any non-loopback `feedbackEndpoint` is unconditionally rejected with
 *   `PRIVACY_AIRGAP_EXTERNAL_URL_BLOCKED`.
 * - Watch-folder paths are checked against `workspaceRoot` + symlink refusal and redacted
 *   under `policy.scrubPhiMetadata`.
 */

import crypto from 'node:crypto';
import type { PrivacyPolicy, TypedPixelArray } from '@pixelogy/data';
import {
  PRIVACY_AIRGAP_EXTERNAL_URL_BLOCKED,
  isLoopbackUrl,
  redactFilePath,
} from './privacy.js';
import { assertNoSymlinkComponentsMcp, assertWorkspacePathAllowed } from './security.js';

export type SmartMicroscopyAlertKind =
  | 'focus_drift'
  | 'photobleaching_slope'
  | 'saturation_spike'
  | 'rare_event_detected';

export type SmartMicroscopyHardwareCommand =
  | 'AUTOFOCUS_REACQUIRE_Z'
  | 'REDUCE_EXCITATION_POWER'
  | 'REDUCE_EXPOSURE_OR_GAIN'
  | 'SWITCH_TO_HIGH_RES_BURST';

export interface SmartMicroscopyAlert {
  kind: SmartMicroscopyAlertKind;
  severity: 'warning' | 'critical';
  metricValue: number;
  threshold: number;
  recommendedAction: string;
  hardwareCommand: SmartMicroscopyHardwareCommand;
  hardwareParams: Record<string, number | string | boolean>;
  rationale: string;
}

export interface SmartMicroscopyThresholds {
  /** Relative sharpness loss from baseline triggering focus drift (default 0.25 = 25% drop). */
  focusDriftFraction: number;
  /** Minimum absolute normalized Laplacian sharpness (default 0.005). */
  minAbsoluteSharpness: number;
  /** Maximum acceptable fractional photobleaching rate per frame (default 0.05 = 5%/frame). */
  maxBleachRatePerFrame: number;
  /** Maximum cumulative photobleaching fraction before alert (default 0.30 = 30%). */
  maxCumulativeBleachFraction: number;
  /** Maximum saturated pixel fraction (default 0.01 = 1%). */
  maxSaturationFraction: number;
  /** Minimum saturation jump above rolling median to classify as spike (default 0.005 = 0.5%). */
  maxSaturationSpikeDelta: number;
  /** Rare-event z-score threshold vs rolling intensity/feature distribution (default 3.5). */
  rareEventZScoreThreshold: number;
  /** Rare-event classifier score threshold in [0, 1] (default 0.8). */
  rareEventScoreThreshold: number;
}

export const DEFAULT_SMART_MICROSCOPY_THRESHOLDS: SmartMicroscopyThresholds = {
  focusDriftFraction: 0.25,
  minAbsoluteSharpness: 0.005,
  maxBleachRatePerFrame: 0.05,
  maxCumulativeBleachFraction: 0.3,
  maxSaturationFraction: 0.01,
  maxSaturationSpikeDelta: 0.005,
  rareEventZScoreThreshold: 3.5,
  rareEventScoreThreshold: 0.8,
};

export interface SmartMicroscopyFrameMetricsInput {
  sharpness?: number;
  meanIntensity?: number;
  maxIntensity?: number;
  saturatedFraction?: number;
  rareEventFeatureValue?: number;
  rareEventScore?: number;
}

export interface SmartMicroscopyEvalInput {
  sessionId: string;
  frameIndex?: number;
  timestampSec?: number;
  width?: number;
  height?: number;
  detectorCeiling?: number;
  pixels?: ArrayLike<number> | TypedPixelArray;
  metrics?: SmartMicroscopyFrameMetricsInput;
  watchFolderPath?: string;
  feedbackEndpoint?: string;
  stagePositionUm?: { x: number; y: number; z?: number };
  currentExposureMs?: number;
  currentLaserPowerPct?: number;
  thresholds?: Partial<SmartMicroscopyThresholds>;
}

export interface SmartMicroscopyFrameRecord {
  frameIndex: number;
  timestampSec: number;
  sharpness: number;
  meanIntensity: number;
  maxIntensity: number;
  saturatedFraction: number;
  rareEventFeatureValue: number;
  rareEventScore: number;
  frameSha256: string;
}

export interface SmartMicroscopyTriggerResult {
  protocol: 'pixelogy-smart-microscopy-v1';
  compatibleWith: ['Micro-Manager', 'Pycro-Manager'];
  transport: 'loopback_only';
  privacyTier: string;
  pixelDataEmitted: false;
  sessionId: string;
  frameIndex: number;
  timestampUtc: string;
  frameSha256: string;
  watchFolderPath: string | null;
  feedbackEndpoint: string | null;
  overallStatus: 'nominal' | 'warning' | 'action_required';
  historyLength: number;
  metrics: {
    sharpness: number;
    baselineSharpness: number;
    focusDriftFraction: number;
    meanIntensity: number;
    baselineMeanIntensity: number;
    photobleachingSlopePerFrame: number;
    cumulativeBleachFraction: number;
    saturatedFraction: number;
    saturationSpikeDelta: number;
    rareEventZScore: number;
    rareEventScore: number;
  };
  alerts: SmartMicroscopyAlert[];
  hardwareTriggers: Array<{
    target: 'Micro-Manager' | 'Pycro-Manager';
    command: SmartMicroscopyHardwareCommand;
    priority: 'high' | 'medium';
    params: Record<string, number | string | boolean>;
  }>;
}

export interface SmartMicroscopyPixelStats {
  sharpness: number;
  meanIntensity: number;
  maxIntensity: number;
  saturatedFraction: number;
  p99Intensity: number;
  frameSha256: string;
}

/**
 * Computes exact raw-sensor sharpness (normalized discrete 2D Laplacian variance),
 * mean/max intensity, and detector saturation fraction directly on raw pixels.
 */
export function computeFramePixelStats(
  pixels: ArrayLike<number>,
  width: number,
  height: number,
  detectorCeiling: number,
): SmartMicroscopyPixelStats {
  const n = width * height;
  if (n <= 0 || pixels.length < n) {
    throw new Error(
      `Invalid frame pixel buffer: expected at least ${n} elements for ${width}x${height}, got ${pixels.length}.`,
    );
  }
  const ceiling = Math.max(1, detectorCeiling);
  let sum = 0;
  let maxVal = Number.NEGATIVE_INFINITY;
  let satCount = 0;

  const hashBuf = Buffer.allocUnsafe(Math.min(n, 4096) * 4);
  const stride = Math.max(1, Math.floor(n / 4096));
  let hashIdx = 0;

  const sampleVals: number[] = [];
  for (let i = 0; i < n; i += 1) {
    const v = Number(pixels[i] ?? 0);
    sum += v;
    if (v > maxVal) maxVal = v;
    if (v >= ceiling) satCount += 1;
    if (i % stride === 0 && hashIdx < 4096) {
      hashBuf.writeFloatLE(Number.isFinite(v) ? v : 0, hashIdx * 4);
      hashIdx += 1;
      sampleVals.push(v);
    }
  }
  const meanIntensity = sum / n;
  if (!Number.isFinite(maxVal)) maxVal = 0;
  sampleVals.sort((a, b) => a - b);
  const p99Intensity =
    sampleVals.length > 0
      ? sampleVals[Math.min(sampleVals.length - 1, Math.floor(sampleVals.length * 0.99))]!
      : maxVal;

  // Discrete 4-neighbor Laplacian variance normalized by detectorCeiling^2.
  // Exclude saturated pixels/neighbors so detector saturation cliffs or hot pixels
  // cannot masquerade as sharp in-focus tissue edges and mask focus drift.
  let lapSum = 0;
  let lapSqSum = 0;
  let lapCount = 0;
  for (let y = 1; y < height - 1; y += 1) {
    const rowOff = y * width;
    for (let x = 1; x < width - 1; x += 1) {
      const idx = rowOff + x;
      const center = Number(pixels[idx] ?? 0);
      const left = Number(pixels[idx - 1] ?? 0);
      const right = Number(pixels[idx + 1] ?? 0);
      const up = Number(pixels[idx - width] ?? 0);
      const down = Number(pixels[idx + width] ?? 0);
      if (
        center >= ceiling ||
        left >= ceiling ||
        right >= ceiling ||
        up >= ceiling ||
        down >= ceiling
      ) {
        continue;
      }
      const lap = left + right + up + down - 4 * center;
      const normLap = lap / ceiling;
      lapSum += normLap;
      lapSqSum += normLap * normLap;
      lapCount += 1;
    }
  }

  let sharpness = 0;
  if (lapCount > 0) {
    const lapMean = lapSum / lapCount;
    const lapVar = Math.max(0, lapSqSum / lapCount - lapMean * lapMean);
    sharpness = Math.sqrt(lapVar);
  }

  const frameSha256 = crypto
    .createHash('sha256')
    .update(hashBuf.subarray(0, hashIdx * 4))
    .update(`${width}x${height}:${ceiling}:${n}`)
    .digest('hex');

  return {
    sharpness,
    meanIntensity,
    maxIntensity: maxVal,
    saturatedFraction: satCount / n,
    p99Intensity,
    frameSha256,
  };
}

function medianOf(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1
    ? sorted[mid]!
    : (sorted[mid - 1]! + sorted[mid]!) / 2;
}

function computeOlsSlope(xs: number[], ys: number[]): number {
  const n = Math.min(xs.length, ys.length);
  if (n < 2) return 0;
  let sumX = 0;
  let sumY = 0;
  for (let i = 0; i < n; i += 1) {
    sumX += xs[i]!;
    sumY += ys[i]!;
  }
  const meanX = sumX / n;
  const meanY = sumY / n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i += 1) {
    const dx = xs[i]! - meanX;
    num += dx * (ys[i]! - meanY);
    den += dx * dx;
  }
  return den > 1e-12 ? num / den : 0;
}

/**
 * Stateful local-loopback smart-microscopy QC monitor.
 * Maintains rolling frame histories per acquisition session without ever emitting
 * raw pixels or non-loopback network traffic.
 */
export class SmartMicroscopyBridge {
  private readonly sessions = new Map<string, SmartMicroscopyFrameRecord[]>();
  private readonly maxHistoryPerSession = 256;

  getSessionHistory(sessionId: string): readonly SmartMicroscopyFrameRecord[] {
    return this.sessions.get(sessionId) ?? [];
  }

  resetSession(sessionId: string): void {
    this.sessions.delete(sessionId);
  }

  evaluateFrame(
    input: SmartMicroscopyEvalInput,
    options: {
      policy: PrivacyPolicy;
      workspaceRoot?: string;
    },
  ): SmartMicroscopyTriggerResult {
    const sessionId = input.sessionId.trim();
    if (!sessionId) {
      throw new Error('sessionId must be a non-empty string.');
    }

    // Strict loopback enforcement: hardware triggers NEVER leave localhost/127.0.0.1/[::1].
    let validatedEndpoint: string | null = null;
    if (input.feedbackEndpoint !== undefined && input.feedbackEndpoint.trim().length > 0) {
      if (!isLoopbackUrl(input.feedbackEndpoint)) {
        throw new Error(
          `${PRIVACY_AIRGAP_EXTERNAL_URL_BLOCKED}: Smart-microscopy feedbackEndpoint must be a loopback URL (127.0.0.1 / localhost / [::1]); external hardware egress is forbidden.`,
        );
      }
      validatedEndpoint = input.feedbackEndpoint.trim();
    }

    let safeWatchFolder: string | null = null;
    if (input.watchFolderPath !== undefined && input.watchFolderPath.trim().length > 0) {
      const resolved = assertWorkspacePathAllowed(input.watchFolderPath, options.workspaceRoot);
      assertNoSymlinkComponentsMcp(resolved, options.workspaceRoot);
      safeWatchFolder = redactFilePath(resolved, options.policy.scrubPhiMetadata);
    }

    const thresholds: SmartMicroscopyThresholds = {
      ...DEFAULT_SMART_MICROSCOPY_THRESHOLDS,
      ...(input.thresholds ?? {}),
    };

    const history = this.sessions.get(sessionId) ?? [];
    const frameIndex =
      typeof input.frameIndex === 'number' && Number.isInteger(input.frameIndex) && input.frameIndex >= 0
        ? input.frameIndex
        : history.length;
    const timestampSec =
      typeof input.timestampSec === 'number' && Number.isFinite(input.timestampSec)
        ? input.timestampSec
        : frameIndex;

    const ceiling =
      typeof input.detectorCeiling === 'number' && input.detectorCeiling > 0
        ? input.detectorCeiling
        : 65535;

    let computedFromPixels: SmartMicroscopyPixelStats | null = null;
    if (input.pixels && input.width && input.height) {
      computedFromPixels = computeFramePixelStats(
        input.pixels,
        input.width,
        input.height,
        ceiling,
      );
    }

    const sharpness = input.metrics?.sharpness ?? computedFromPixels?.sharpness;
    const meanIntensity = input.metrics?.meanIntensity ?? computedFromPixels?.meanIntensity;
    const saturatedFraction =
      input.metrics?.saturatedFraction ?? computedFromPixels?.saturatedFraction;

    if (
      sharpness === undefined ||
      meanIntensity === undefined ||
      saturatedFraction === undefined
    ) {
      throw new Error(
        'Provide either raw frame (pixels + width + height) or metrics (sharpness, meanIntensity, saturatedFraction).',
      );
    }

    const maxIntensity =
      input.metrics?.maxIntensity ??
      computedFromPixels?.maxIntensity ??
      (saturatedFraction > 0 ? ceiling : meanIntensity * 1.5);
    const rareEventFeatureValue =
      input.metrics?.rareEventFeatureValue ??
      computedFromPixels?.p99Intensity ??
      maxIntensity;
    const rareEventScore = input.metrics?.rareEventScore ?? 0;

    const frameSha256 =
      computedFromPixels?.frameSha256 ??
      crypto
        .createHash('sha256')
        .update(
          JSON.stringify({
            sessionId,
            frameIndex,
            sharpness,
            meanIntensity,
            maxIntensity,
            saturatedFraction,
            rareEventFeatureValue,
            rareEventScore,
          }),
        )
        .digest('hex');

    const record: SmartMicroscopyFrameRecord = {
      frameIndex,
      timestampSec,
      sharpness,
      meanIntensity,
      maxIntensity,
      saturatedFraction,
      rareEventFeatureValue,
      rareEventScore,
      frameSha256,
    };

    const baseline = history[0] ?? record;
    const baselineSharpness = Math.max(baseline.sharpness, 1e-9);
    const baselineMeanIntensity = Math.max(baseline.meanIntensity, 1e-9);

    // 1. Focus drift evaluation
    const focusDriftFraction = Math.max(
      0,
      (baselineSharpness - sharpness) / baselineSharpness,
    );

    // 2. Photobleaching slope (normalized intensity vs frame index across rolling window)
    const windowRecords = [...history.slice(-19), record];
    const normIntensities = windowRecords.map((r) => r.meanIntensity / baselineMeanIntensity);
    const frameIndices = windowRecords.map((r) => r.frameIndex);
    const photobleachingSlopePerFrame = computeOlsSlope(frameIndices, normIntensities);
    const cumulativeBleachFraction = Math.max(
      0,
      (baselineMeanIntensity - meanIntensity) / baselineMeanIntensity,
    );

    // 3. Detector saturation spike vs rolling median
    const prevSats = history.slice(-10).map((r) => r.saturatedFraction);
    const baselineSatMedian = prevSats.length > 0 ? medianOf(prevSats) : 0;
    const saturationSpikeDelta = Math.max(0, saturatedFraction - baselineSatMedian);

    // 4. Rare-event online z-score vs previous rolling window
    let rareEventZScore = 0;
    if (history.length >= 3) {
      const prevVals = history.slice(-30).map((r) => r.rareEventFeatureValue);
      const meanPrev = prevVals.reduce((a, b) => a + b, 0) / prevVals.length;
      const varPrev =
        prevVals.reduce((acc, v) => acc + (v - meanPrev) ** 2, 0) /
        Math.max(1, prevVals.length - 1);
      const sdPrev = Math.sqrt(varPrev);
      if (sdPrev > 1e-9) {
        rareEventZScore = (rareEventFeatureValue - meanPrev) / sdPrev;
      } else if (Math.abs(rareEventFeatureValue - meanPrev) > 1e-6) {
        rareEventZScore =
          rareEventFeatureValue > meanPrev ? thresholds.rareEventZScoreThreshold + 1 : 0;
      }
    }

    const alerts: SmartMicroscopyAlert[] = [];

    // Check Focus Drift
    if (
      focusDriftFraction >= thresholds.focusDriftFraction ||
      sharpness < thresholds.minAbsoluteSharpness
    ) {
      const isCritical =
        focusDriftFraction >= thresholds.focusDriftFraction * 1.5 ||
        sharpness < thresholds.minAbsoluteSharpness * 0.5;
      alerts.push({
        kind: 'focus_drift',
        severity: isCritical ? 'critical' : 'warning',
        metricValue: Number(focusDriftFraction.toFixed(6)),
        threshold: thresholds.focusDriftFraction,
        recommendedAction:
          'Trigger hardware autofocus / Z-piezo sweep before acquiring next timepoint.',
        hardwareCommand: 'AUTOFOCUS_REACQUIRE_Z',
        hardwareParams: {
          searchRangeUm: 6.0,
          stepUm: 0.5,
          ...(input.stagePositionUm?.z !== undefined
            ? { currentZUm: input.stagePositionUm.z }
            : {}),
        },
        rationale: `Sharpness dropped from baseline ${baselineSharpness.toFixed(4)} to ${sharpness.toFixed(4)} (${(focusDriftFraction * 100).toFixed(1)}% loss).`,
      });
    }

    // Check Photobleaching Slope
    const bleachRateMagnitude = Math.max(0, -photobleachingSlopePerFrame);
    if (
      windowRecords.length >= 2 &&
      (bleachRateMagnitude >= thresholds.maxBleachRatePerFrame ||
        cumulativeBleachFraction >= thresholds.maxCumulativeBleachFraction)
    ) {
      const currentPower = input.currentLaserPowerPct ?? 50;
      const suggestedPower = Number(Math.max(2, currentPower * 0.65).toFixed(1));
      alerts.push({
        kind: 'photobleaching_slope',
        severity:
          cumulativeBleachFraction >= thresholds.maxCumulativeBleachFraction
            ? 'critical'
            : 'warning',
        metricValue: Number(photobleachingSlopePerFrame.toFixed(6)),
        threshold: -thresholds.maxBleachRatePerFrame,
        recommendedAction:
          'Attenuate excitation illumination power or lengthen time-lapse interval to limit phototoxicity.',
        hardwareCommand: 'REDUCE_EXCITATION_POWER',
        hardwareParams: {
          recommendedPowerPct: suggestedPower,
          attenuationFactor: 0.65,
          cumulativeBleachFraction: Number(cumulativeBleachFraction.toFixed(4)),
        },
        rationale: `Normalized mean intensity declining at ${(bleachRateMagnitude * 100).toFixed(2)}%/frame (cumulative loss ${(cumulativeBleachFraction * 100).toFixed(1)}%).`,
      });
    }

    // Check Detector Saturation Spike
    if (
      saturatedFraction >= thresholds.maxSaturationFraction ||
      (prevSats.length >= 1 && saturationSpikeDelta >= thresholds.maxSaturationSpikeDelta)
    ) {
      const currentExposure = input.currentExposureMs ?? 100;
      const scaleFactor =
        saturatedFraction >= 0.05 ? 0.5 : saturatedFraction >= 0.01 ? 0.7 : 0.8;
      const recommendedExposureMs = Number(
        Math.max(0.5, currentExposure * scaleFactor).toFixed(2),
      );
      alerts.push({
        kind: 'saturation_spike',
        severity:
          saturatedFraction >= thresholds.maxSaturationFraction * 2
            ? 'critical'
            : 'warning',
        metricValue: Number(saturatedFraction.toFixed(6)),
        threshold: thresholds.maxSaturationFraction,
        recommendedAction:
          'Reduce camera exposure time or EM/CMOS gain immediately to preserve linear quantitative dynamic range.',
        hardwareCommand: 'REDUCE_EXPOSURE_OR_GAIN',
        hardwareParams: {
          recommendedExposureMs,
          exposureScaleFactor: scaleFactor,
          detectorCeiling: ceiling,
        },
        rationale: `Detector saturation reached ${(saturatedFraction * 100).toFixed(2)}% (delta +${(saturationSpikeDelta * 100).toFixed(2)}% vs rolling median).`,
      });
    }

    // Check Rare-Event Detection
    if (
      rareEventScore >= thresholds.rareEventScoreThreshold ||
      rareEventZScore >= thresholds.rareEventZScoreThreshold
    ) {
      alerts.push({
        kind: 'rare_event_detected',
        severity: 'warning',
        metricValue: Number(Math.max(rareEventScore, rareEventZScore).toFixed(4)),
        threshold:
          rareEventScore >= thresholds.rareEventScoreThreshold
            ? thresholds.rareEventScoreThreshold
            : thresholds.rareEventZScoreThreshold,
        recommendedAction:
          'Switch acquisition hook to high-resolution / high-FPS burst capture centered on the active FOV.',
        hardwareCommand: 'SWITCH_TO_HIGH_RES_BURST',
        hardwareParams: {
          burstFrames: 25,
          targetFps: 10,
          ...(input.stagePositionUm
            ? {
                stageXUm: input.stagePositionUm.x,
                stageYUm: input.stagePositionUm.y,
              }
            : {}),
        },
        rationale: `Rare biological event detected (classifier score=${rareEventScore.toFixed(3)}, feature z=${rareEventZScore.toFixed(2)}).`,
      });
    }

    history.push(record);
    if (history.length > this.maxHistoryPerSession) {
      history.splice(0, history.length - this.maxHistoryPerSession);
    }
    this.sessions.set(sessionId, history);

    const hasCritical = alerts.some((a) => a.severity === 'critical');
    const overallStatus: 'nominal' | 'warning' | 'action_required' = hasCritical
      ? 'action_required'
      : alerts.length > 0
        ? 'warning'
        : 'nominal';

    const hardwareTriggers = alerts.flatMap((alert) => [
      {
        target: 'Micro-Manager' as const,
        command: alert.hardwareCommand,
        priority: alert.severity === 'critical' ? ('high' as const) : ('medium' as const),
        params: alert.hardwareParams,
      },
      {
        target: 'Pycro-Manager' as const,
        command: alert.hardwareCommand,
        priority: alert.severity === 'critical' ? ('high' as const) : ('medium' as const),
        params: alert.hardwareParams,
      },
    ]);

    return {
      protocol: 'pixelogy-smart-microscopy-v1',
      compatibleWith: ['Micro-Manager', 'Pycro-Manager'],
      transport: 'loopback_only',
      privacyTier: options.policy.tier,
      pixelDataEmitted: false,
      sessionId,
      frameIndex,
      timestampUtc: new Date().toISOString(),
      frameSha256,
      watchFolderPath: safeWatchFolder,
      feedbackEndpoint: validatedEndpoint,
      overallStatus,
      historyLength: history.length,
      metrics: {
        sharpness: Number(sharpness.toFixed(6)),
        baselineSharpness: Number(baselineSharpness.toFixed(6)),
        focusDriftFraction: Number(focusDriftFraction.toFixed(6)),
        meanIntensity: Number(meanIntensity.toFixed(4)),
        baselineMeanIntensity: Number(baselineMeanIntensity.toFixed(4)),
        photobleachingSlopePerFrame: Number(photobleachingSlopePerFrame.toFixed(6)),
        cumulativeBleachFraction: Number(cumulativeBleachFraction.toFixed(6)),
        saturatedFraction: Number(saturatedFraction.toFixed(6)),
        saturationSpikeDelta: Number(saturationSpikeDelta.toFixed(6)),
        rareEventZScore: Number(rareEventZScore.toFixed(4)),
        rareEventScore: Number(rareEventScore.toFixed(4)),
      },
      alerts,
      hardwareTriggers,
    };
  }
}
