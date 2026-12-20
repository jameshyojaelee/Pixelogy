import {
  PStashGelLadderV1,
  PStashGelLadderV1Schema,
  PStashLadder,
  PStashLane,
  decodeZ1Handoff,
} from '@pixelogy/data';

/** Hard ceiling for compressed `z1.` input string length (128 KB) */
export const PSTASH_Z1_MAX_COMPRESSED_CHARS = 131_072;
/** Hard ceiling for inflated `z1.` output bytes (4 MB) to prevent deflate-bomb OOM/hangs */
export const PSTASH_Z1_MAX_DECOMPRESSED_BYTES = 4 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface LadderCalibrationAnchor {
  /** Migration distance along gel (normalized Rf in [0, 1] or pixel coordinate from well) */
  migrationDist: number;
  /** Exact known DNA fragment size in base pairs */
  sizeBp: number;
  /** Optional relative peak intensity / prominence */
  intensity?: number;
  /** Optional diagnostic note when peak count differed from ladder band count */
  diagnosticNote?: string;
}

export interface DetectedGelPeak {
  /** Migration distance from well (same coordinate scale as ladder calibration) */
  migrationDist: number;
  /** Peak signal-to-noise ratio */
  snr: number;
  /** Optional raw or integrated intensity */
  intensity?: number;
}

export interface ObservedGelLane {
  laneIndex: number;
  peaks: DetectedGelPeak[];
}

export interface PchipPrediction {
  sizeBp: number;
  log10Bp: number;
  extrapolated: boolean;
}

export interface PchipLadderCalibration {
  anchors: LadderCalibrationAnchor[];
  minMigration: number;
  maxMigration: number;
  minBp: number;
  maxBp: number;
  /** Goodness-of-fit R^2 vs log-linear reference (high values confirm clean gel migration) */
  rSquaredLogLinear: number;
  isStrictlyMonotonic: boolean;
  predictBp: (migrationDist: number) => PchipPrediction;
  predictMigrationDist: (sizeBp: number) => { migrationDist: number; extrapolated: boolean };
}

export type GelDiagnosticCode =
  | 'MATCH_OK'
  | 'MISSING_BAND'
  | 'PARTIAL_DIGEST'
  | 'UNEXPECTED_BAND'
  | 'SUPERCOILED_SHIFT_EXPECTED'
  | 'NTC_CONTAMINATION'
  | 'LADDER_LANE';

export interface GelDiagnosticFlag {
  code: GelDiagnosticCode;
  /** Human-facing label (e.g. "Likely Partial Digest" for partial digests) */
  label: string;
  severity: 'ok' | 'info' | 'warning' | 'error';
  message: string;
  expectedBp?: number;
  observedBp?: number;
  errorPct?: number;
  constituentFragmentsBp?: number[];
}

export interface MatchedBandAnnotation {
  observedBp: number;
  migrationDist: number;
  snr: number;
  extrapolated: boolean;
  expectedBp?: number;
  errorPct?: number;
  status: 'matched' | 'partial_digest' | 'unexpected' | 'supercoiled' | 'contamination';
  /** Publication-ready callout, e.g. `732 bp [exp 720 bp, +1.7%]` */
  callout: string;
}

export interface LaneMatchResult {
  laneIndex: number;
  role: PStashLane['role'];
  label: string;
  constructName?: string;
  enzymes?: string[];
  topology?: PStashLane['topology'];
  primaryStatus: GelDiagnosticCode;
  flags: GelDiagnosticFlag[];
  bands: MatchedBandAnnotation[];
  missingFragmentsBp: number[];
}

export interface GelMatchingSummary {
  handoffId: string;
  studyTitle: string;
  sizeTolerancePct: number;
  minRelativePeakSnr: number;
  allLanesPassed: boolean;
  hasNtcContamination: boolean;
  hasPartialDigest: boolean;
  hasMissingBands: boolean;
  laneResults: LaneMatchResult[];
}

// ---------------------------------------------------------------------------
// 1. Parser & Smart Clipboard Detection (`pstash-gel-ladder-v1`)
// ---------------------------------------------------------------------------

const PSTASH_Z1_HANDOFF_RE = /(?:^|[#?&]handoff=)(z1\.[A-Za-z0-9_-]+)/;
const STRICT_Z1_BASE64URL_RE = /^z1\.[A-Za-z0-9_-]+$/;

/**
 * Parses a `pstash-gel-ladder-v1` payload from a plain object, JSON string,
 * `z1.<deflate-base64url>` string, or `#handoff=z1...` / `?handoff=z1...` URL.
 */
export function parsePStashGelLadder(input: string | unknown): PStashGelLadderV1 {
  let candidate: unknown = input;
  if (typeof input === 'string') {
    const trimmed = input.trim();
    if (trimmed.startsWith('{')) {
      candidate = JSON.parse(trimmed);
    } else if (trimmed.startsWith('z1.')) {
      if (!STRICT_Z1_BASE64URL_RE.test(trimmed)) {
        throw new Error('Invalid z1 handoff payload: contains non-base64url characters.');
      }
      candidate = decodeZ1Handoff(trimmed, {
        maxEncodedBytes: PSTASH_Z1_MAX_COMPRESSED_CHARS,
        maxDecodedBytes: PSTASH_Z1_MAX_DECOMPRESSED_BYTES,
      });
    } else {
      const z1Match = trimmed.match(PSTASH_Z1_HANDOFF_RE);
      if (z1Match?.[1]) {
        candidate = decodeZ1Handoff(z1Match[1], {
          maxEncodedBytes: PSTASH_Z1_MAX_COMPRESSED_CHARS,
          maxDecodedBytes: PSTASH_Z1_MAX_DECOMPRESSED_BYTES,
        });
      } else {
        candidate = JSON.parse(trimmed);
      }
    }
  }
  return PStashGelLadderV1Schema.parse(candidate);
}

/**
 * Smart clipboard auto-detector for Blot & Gel Mode (`Cmd/Ctrl+V`):
 * returns a validated `PStashGelLadderV1` if clipboard text contains a pStash payload, else `null`.
 */
export function detectPStashClipboardPayload(clipboardText: string): PStashGelLadderV1 | null {
  const trimmed = clipboardText.trim();
  if (!trimmed) return null;
  const hasZ1Handoff = !trimmed.startsWith('{') && PSTASH_Z1_HANDOFF_RE.test(trimmed);
  if (!trimmed.includes('pstash-gel-ladder-v1') && !hasZ1Handoff) {
    return null;
  }
  try {
    return parsePStashGelLadder(trimmed);
  } catch {
    return null;
  }
}

// ---------------------------------------------------------------------------
// 2. Monotonic Cubic PCHIP Migration-Distance Calibration (Fritsch-Carlson)
// ---------------------------------------------------------------------------

function signOf(x: number): number {
  return x > 0 ? 1 : x < 0 ? -1 : 0;
}

/**
 * Fritsch-Carlson / SciPy shape-preserving endpoint slope ensuring zero overshoot.
 */
function computePchipEndpointSlope(h0: number, h1: number, d0: number, d1: number): number {
  let slope = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
  if (signOf(slope) !== signOf(d0)) {
    slope = 0;
  } else if (signOf(d0) !== signOf(d1) && Math.abs(slope) > Math.abs(3 * d0)) {
    slope = 3 * d0;
  }
  return slope;
}

/**
 * Maps detected prominent peaks in the ladder lane to `ladder.bandsBp` using
 * `brightReferenceBandsBp` prominence anchoring + monotone ordering.
 */
export function assignLadderPeaks(
  ladder: PStashLadder,
  detectedPeaks: DetectedGelPeak[],
): LadderCalibrationAnchor[] {
  const sortedBands = [...ladder.bandsBp].sort((a, b) => b - a); // Largest bp migrates least (smallest dist)
  const sortedPeaks = [...detectedPeaks].sort((a, b) => a.migrationDist - b.migrationDist);

  if (sortedPeaks.length === 0 || sortedBands.length === 0) {
    throw new Error('Cannot assign ladder peaks: empty peaks or ladder band list.');
  }

  // Exact count match -> direct monotone 1-to-1 assignment
  if (sortedPeaks.length === sortedBands.length) {
    return sortedBands.map((sizeBp, idx) => ({
      migrationDist: sortedPeaks[idx]!.migrationDist,
      sizeBp,
      intensity: sortedPeaks[idx]!.intensity,
    }));
  }

  // More detected peaks than ladder bands: select top-N peaks prioritizing bright reference bands + SNR
  if (sortedPeaks.length > sortedBands.length) {
    const scored = sortedPeaks
      .map((pk, idx) => ({ pk, idx, score: (pk.intensity ?? 1) * pk.snr }))
      .sort((a, b) => b.score - a.score)
      .slice(0, sortedBands.length)
      .sort((a, b) => a.pk.migrationDist - b.pk.migrationDist);
    const note = `Detected ${sortedPeaks.length} peaks for ${sortedBands.length} ladder bands; retained top ${sortedBands.length} peaks by prominence/SNR.`;

    return sortedBands.map((sizeBp, idx) => ({
      migrationDist: scored[idx]!.pk.migrationDist,
      sizeBp,
      intensity: scored[idx]!.pk.intensity,
      diagnosticNote: note,
    }));
  }

  // Fewer detected peaks than ladder bands:
  // 1. Prefer matching brightReferenceBandsBp directly when counts match exactly.
  const brightSorted = [...ladder.brightReferenceBandsBp].sort((a, b) => b - a);
  if (brightSorted.length >= 2 && sortedPeaks.length === brightSorted.length) {
    const note = `Detected ${sortedPeaks.length} peaks for ${sortedBands.length} ladder bands; matched exact brightReferenceBandsBp (${brightSorted.join(', ')} bp).`;
    return brightSorted.map((sizeBp, idx) => ({
      migrationDist: sortedPeaks[idx]!.migrationDist,
      sizeBp,
      intensity: sortedPeaks[idx]!.intensity,
      diagnosticNote: note,
    }));
  }

  // 2. If brightReferenceBandsBp and intensities are present, check whether anchoring the brightest peak
  //    to a bright reference band aligns with a contiguous prefix/slice of sortedBands.
  const brightSet = new Set(brightSorted);
  const hasIntensities = sortedPeaks.some((pk) => pk.intensity !== undefined);
  if (brightSet.size > 0 && hasIntensities) {
    let bestOffset: number | null = null;
    let bestScore = -Infinity;
    const maxOffset = sortedBands.length - sortedPeaks.length;
    for (let offset = 0; offset <= maxOffset; offset += 1) {
      let brightSum = 0;
      let brightCount = 0;
      let nonBrightSum = 0;
      let nonBrightCount = 0;
      for (let i = 0; i < sortedPeaks.length; i += 1) {
        const bp = sortedBands[offset + i]!;
        const strength = (sortedPeaks[i]!.intensity ?? 1) * sortedPeaks[i]!.snr;
        if (brightSet.has(bp)) {
          brightSum += strength;
          brightCount += 1;
        } else {
          nonBrightSum += strength;
          nonBrightCount += 1;
        }
      }
      if (brightCount > 0) {
        const brightMean = brightSum / brightCount;
        const nonBrightMean = nonBrightCount > 0 ? nonBrightSum / nonBrightCount : 0;
        // Prefer top-aligned offset on ties since smallest fragments typically run off the gel first
        const score = brightMean - nonBrightMean - offset * 1e-6;
        if (score > bestScore && brightMean > nonBrightMean * 1.15) {
          bestScore = score;
          bestOffset = offset;
        }
      }
    }
    if (bestOffset !== null) {
      const note = `Detected ${sortedPeaks.length} peaks for ${sortedBands.length} ladder bands; anchored via brightReferenceBandsBp to contiguous slice [${bestOffset}..${bestOffset + sortedPeaks.length - 1}].`;
      return sortedPeaks.map((pk, idx) => ({
        migrationDist: pk.migrationDist,
        sizeBp: sortedBands[bestOffset! + idx]!,
        intensity: pk.intensity,
        diagnosticNote: note,
      }));
    }
  }

  // 3. Default fallback: top-aligned contiguous prefix (smallest bp bands run off the bottom of gels first)
  const prefixNote = `Detected ${sortedPeaks.length} peaks for ${sortedBands.length} ladder bands; assigned top-aligned contiguous prefix (${sortedBands.slice(0, sortedPeaks.length).join(', ')} bp).`;
  return sortedPeaks.map((pk, idx) => ({
    migrationDist: pk.migrationDist,
    sizeBp: sortedBands[idx]!,
    intensity: pk.intensity,
    diagnosticNote: prefixNote,
  }));
}

/**
 * Fits a shape-preserving, strictly monotonic Piecewise Cubic Hermite Interpolating
 * Polynomial (PCHIP) mapping gel migration distance `x` to `log10(bp)` with
 * log-linear boundary extrapolation warnings.
 */
export function fitPchipLadderCalibration(
  rawAnchors: LadderCalibrationAnchor[],
): PchipLadderCalibration {
  if (rawAnchors.length < 2) {
    throw new Error(`Ladder calibration requires at least 2 anchors; received ${rawAnchors.length}.`);
  }

  const anchors = [...rawAnchors].sort((a, b) => a.migrationDist - b.migrationDist);
  const n = anchors.length;
  const xs = new Float64Array(n);
  const ys = new Float64Array(n);

  for (let i = 0; i < n; i += 1) {
    const a = anchors[i]!;
    if (a.sizeBp <= 0) {
      throw new Error(`Ladder anchor sizeBp must be positive; received ${a.sizeBp}.`);
    }
    xs[i] = a.migrationDist;
    ys[i] = Math.log10(a.sizeBp);
    if (i > 0 && xs[i]! <= xs[i - 1]!) {
      throw new Error(
        `Ladder anchor migration distances must be strictly increasing (duplicate/reversed at ${xs[i]!}).`,
      );
    }
  }

  // Check monotonicity of sizeBp vs migrationDist (larger fragments migrate shorter distances -> decreasing y)
  let isStrictlyMonotonic = true;
  for (let i = 0; i < n - 1; i += 1) {
    if (ys[i + 1]! >= ys[i]!) {
      isStrictlyMonotonic = false;
    }
  }

  const h = new Float64Array(n - 1);
  const d = new Float64Array(n - 1);
  for (let k = 0; k < n - 1; k += 1) {
    h[k] = xs[k + 1]! - xs[k]!;
    d[k] = (ys[k + 1]! - ys[k]!) / h[k]!;
  }

  const m = new Float64Array(n);
  if (n === 2) {
    m[0] = d[0]!;
    m[1] = d[0]!;
  } else {
    m[0] = computePchipEndpointSlope(h[0]!, h[1]!, d[0]!, d[1]!);
    m[n - 1] = computePchipEndpointSlope(h[n - 2]!, h[n - 3]!, d[n - 2]!, d[n - 3]!);

    for (let k = 1; k < n - 1; k += 1) {
      const dkPrev = d[k - 1]!;
      const dk = d[k]!;
      if (dkPrev === 0 || dk === 0 || signOf(dkPrev) !== signOf(dk)) {
        m[k] = 0;
      } else {
        const w1 = 2 * h[k]! + h[k - 1]!;
        const w2 = h[k]! + 2 * h[k - 1]!;
        m[k] = (w1 + w2) / (w1 / dkPrev + w2 / dk);
      }
    }
  }

  // Compute log-linear R^2 diagnostic across anchors
  let meanX = 0;
  let meanY = 0;
  for (let i = 0; i < n; i += 1) {
    meanX += xs[i]!;
    meanY += ys[i]!;
  }
  meanX /= n;
  meanY /= n;
  let sxy = 0;
  let sxx = 0;
  let syy = 0;
  for (let i = 0; i < n; i += 1) {
    const dx = xs[i]! - meanX;
    const dy = ys[i]! - meanY;
    sxy += dx * dy;
    sxx += dx * dx;
    syy += dy * dy;
  }
  const rSquaredLogLinear = sxx > 0 && syy > 0 ? (sxy * sxy) / (sxx * syy) : 1;

  const minMigration = xs[0]!;
  const maxMigration = xs[n - 1]!;
  const maxBp = Math.max(...anchors.map((a) => a.sizeBp));
  const minBp = Math.min(...anchors.map((a) => a.sizeBp));

  const predictBp = (migrationDist: number): PchipPrediction => {
    if (migrationDist < minMigration) {
      const slope = m[0]! !== 0 ? m[0]! : d[0]!;
      const log10Bp = ys[0]! + slope * (migrationDist - xs[0]!);
      return { sizeBp: Math.pow(10, log10Bp), log10Bp, extrapolated: true };
    }
    if (migrationDist > maxMigration) {
      const slope = m[n - 1]! !== 0 ? m[n - 1]! : d[n - 2]!;
      const log10Bp = ys[n - 1]! + slope * (migrationDist - xs[n - 1]!);
      return { sizeBp: Math.pow(10, log10Bp), log10Bp, extrapolated: true };
    }

    // Binary search interval [k, k+1]
    let lo = 0;
    let hi = n - 2;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (migrationDist < xs[mid]!) {
        hi = mid - 1;
      } else if (migrationDist > xs[mid + 1]!) {
        lo = mid + 1;
      } else {
        lo = mid;
        break;
      }
    }
    const k = Math.min(Math.max(lo, 0), n - 2);
    const hk = h[k]!;
    const t = (migrationDist - xs[k]!) / hk;
    const t2 = t * t;
    const t3 = t2 * t;

    const h00 = 2 * t3 - 3 * t2 + 1;
    const h10 = t3 - 2 * t2 + t;
    const h01 = -2 * t3 + 3 * t2;
    const h11 = t3 - t2;

    const log10Bp = h00 * ys[k]! + h10 * hk * m[k]! + h01 * ys[k + 1]! + h11 * hk * m[k + 1]!;
    return { sizeBp: Math.pow(10, log10Bp), log10Bp, extrapolated: false };
  };

  const resolveBoundarySlope = (side: 'start' | 'end'): number | null => {
    const primary = side === 'start' ? m[0]! : m[n - 1]!;
    if (primary !== 0 && Number.isFinite(primary)) return primary;
    if (side === 'start') {
      for (let k = 0; k < n - 1; k += 1) {
        if (d[k]! !== 0 && Number.isFinite(d[k]!)) return d[k]!;
      }
    } else {
      for (let k = n - 2; k >= 0; k -= 1) {
        if (d[k]! !== 0 && Number.isFinite(d[k]!)) return d[k]!;
      }
    }
    return null;
  };

  const bisectInterval = (k: number, targetLog: number): number => {
    let left = xs[k]!;
    let right = xs[k + 1]!;
    const decreasing = ys[k]! > ys[k + 1]!;
    for (let iter = 0; iter < 60; iter += 1) {
      const mid = (left + right) / 2;
      const val = predictBp(mid).log10Bp;
      if (decreasing ? val > targetLog : val < targetLog) {
        left = mid;
      } else {
        right = mid;
      }
    }
    return (left + right) / 2;
  };

  const predictMigrationDist = (sizeBp: number): { migrationDist: number; extrapolated: boolean } => {
    if (sizeBp <= 0 || !Number.isFinite(sizeBp)) {
      throw new RangeError(`sizeBp must be a positive finite number; received ${sizeBp}.`);
    }
    const targetLog = Math.log10(sizeBp);

    if (isStrictlyMonotonic) {
      if (targetLog >= ys[0]!) {
        const slope = resolveBoundarySlope('start');
        const dist = slope !== null ? xs[0]! + (targetLog - ys[0]!) / slope : xs[0]!;
        return { migrationDist: dist, extrapolated: targetLog > ys[0]! };
      }
      if (targetLog <= ys[n - 1]!) {
        const slope = resolveBoundarySlope('end');
        const dist = slope !== null ? xs[n - 1]! + (targetLog - ys[n - 1]!) / slope : xs[n - 1]!;
        return { migrationDist: dist, extrapolated: targetLog < ys[n - 1]! };
      }

      // Bisection on strictly decreasing PCHIP curve
      let left = minMigration;
      let right = maxMigration;
      for (let iter = 0; iter < 60; iter += 1) {
        const mid = (left + right) / 2;
        const val = predictBp(mid).log10Bp;
        if (val > targetLog) {
          left = mid;
        } else {
          right = mid;
        }
      }
      return { migrationDist: (left + right) / 2, extrapolated: false };
    }

    // Non-monotonic or ascending ladder: first check exact anchor hits and interior segments
    for (let i = 0; i < n; i += 1) {
      if (ys[i] === targetLog) {
        return { migrationDist: xs[i]!, extrapolated: false };
      }
    }
    for (let k = 0; k < n - 1; k += 1) {
      const y0 = ys[k]!;
      const y1 = ys[k + 1]!;
      const loY = Math.min(y0, y1);
      const hiY = Math.max(y0, y1);
      if (y0 !== y1 && targetLog >= loY && targetLog <= hiY) {
        return { migrationDist: bisectInterval(k, targetLog), extrapolated: false };
      }
    }

    // Extrapolating outside [min(ys), max(ys)]: pick the boundary closest to targetLog with a finite non-zero slope
    const distToStart = Math.abs(targetLog - ys[0]!);
    const distToEnd = Math.abs(targetLog - ys[n - 1]!);
    if (distToStart <= distToEnd) {
      const slope = resolveBoundarySlope('start');
      const dist = slope !== null ? xs[0]! + (targetLog - ys[0]!) / slope : xs[0]!;
      return { migrationDist: dist, extrapolated: true };
    }
    const slope = resolveBoundarySlope('end');
    const dist = slope !== null ? xs[n - 1]! + (targetLog - ys[n - 1]!) / slope : xs[n - 1]!;
    return { migrationDist: dist, extrapolated: true };
  };

  return {
    anchors,
    minMigration,
    maxMigration,
    minBp,
    maxBp,
    rSquaredLogLinear,
    isStrictlyMonotonic,
    predictBp,
    predictMigrationDist,
  };
}

// ---------------------------------------------------------------------------
// 3. Automatic Digest & PCR Fragment Matching Engine
// ---------------------------------------------------------------------------

function formatCallout(observedBp: number, expectedBp?: number, note?: string): string {
  const obsRound = Math.round(observedBp);
  if (expectedBp !== undefined) {
    const pct = ((observedBp - expectedBp) / expectedBp) * 100;
    const sign = pct >= 0 ? '+' : '';
    return `${obsRound} bp [exp ${Math.round(expectedBp)} bp, ${sign}${pct.toFixed(1)}%]`;
  }
  return note ? `${obsRound} bp [${note}]` : `${obsRound} bp`;
}

/**
 * Checks if an unexpected band matches the sum of 2 or 3 expected restriction fragments
 * (classic incomplete / partial restriction digest, e.g., `5400 bp ≈ 4680 + 720`).
 */
function findPartialDigestConstituents(
  observedBp: number,
  expectedFragmentsBp: number[],
  tolerancePct: number,
  expectedTotalSizeBp?: number,
): number[] | null {
  const n = expectedFragmentsBp.length;
  // Check pairwise sums first
  for (let i = 0; i < n; i += 1) {
    for (let j = i + 1; j < n; j += 1) {
      const sum = expectedFragmentsBp[i]! + expectedFragmentsBp[j]!;
      const relErr = (Math.abs(observedBp - sum) / sum) * 100;
      if (relErr <= tolerancePct) {
        return [expectedFragmentsBp[i]!, expectedFragmentsBp[j]!];
      }
    }
  }
  // Check 3-fragment sums (3-cut partial digest)
  for (let i = 0; i < n; i += 1) {
    for (let j = i + 1; j < n; j += 1) {
      for (let k = j + 1; k < n; k += 1) {
        const sum = expectedFragmentsBp[i]! + expectedFragmentsBp[j]! + expectedFragmentsBp[k]!;
        const relErr = (Math.abs(observedBp - sum) / sum) * 100;
        if (relErr <= tolerancePct) {
          return [expectedFragmentsBp[i]!, expectedFragmentsBp[j]!, expectedFragmentsBp[k]!];
        }
      }
    }
  }
  // Check full linearized plasmid sum only when >= 2 digest fragments are expected
  if (expectedTotalSizeBp && expectedTotalSizeBp > 0 && expectedFragmentsBp.length >= 2) {
    const relErr = (Math.abs(observedBp - expectedTotalSizeBp) / expectedTotalSizeBp) * 100;
    if (relErr <= tolerancePct) {
      return [...expectedFragmentsBp];
    }
  }
  return null;
}

/**
 * Matches all lanes in a `pstash-gel-ladder-v1` handoff against calibrated observed peaks,
 * emitting all 5 diagnostic states:
 * - `MATCH_OK`
 * - `MISSING_BAND`
 * - `PARTIAL_DIGEST` (`Likely Partial Digest`) / `UNEXPECTED_BAND`
 * - `SUPERCOILED_SHIFT_EXPECTED`
 * - `NTC_CONTAMINATION`
 */
export function matchPStashGelLanes(
  rawHandoff: PStashGelLadderV1,
  calibration: PchipLadderCalibration,
  observedLanes: ObservedGelLane[],
): GelMatchingSummary {
  const handoff = PStashGelLadderV1Schema.parse(rawHandoff);
  const tolerancePct = handoff.matchingDefaults.sizeTolerancePct;
  const minSnr = handoff.matchingDefaults.minRelativePeakSnr;
  const observedByLane = new Map<number, DetectedGelPeak[]>(
    observedLanes.map((l) => [l.laneIndex, l.peaks]),
  );

  const laneResults: LaneMatchResult[] = [];
  let hasNtcContamination = false;
  let hasPartialDigest = false;
  let hasMissingBands = false;

  for (const lane of handoff.lanes) {
    const rawPeaks = observedByLane.get(lane.laneIndex) ?? [];
    const significantPeaks = rawPeaks.filter((pk) => pk.snr >= minSnr);

    if (lane.role === 'ladder') {
      laneResults.push({
        laneIndex: lane.laneIndex,
        role: lane.role,
        label: lane.label,
        primaryStatus: 'LADDER_LANE',
        flags: [
          {
            code: 'LADDER_LANE',
            label: 'MW Ladder',
            severity: 'info',
            message: `Calibrated with ${calibration.anchors.length} ladder anchors (${calibration.minBp}–${calibration.maxBp} bp, R²=${calibration.rSquaredLogLinear.toFixed(4)}).`,
          },
        ],
        bands: significantPeaks.map((pk) => {
          const pred = calibration.predictBp(pk.migrationDist);
          return {
            observedBp: pred.sizeBp,
            migrationDist: pk.migrationDist,
            snr: pk.snr,
            extrapolated: pred.extrapolated,
            status: 'matched',
            callout: formatCallout(pred.sizeBp, undefined, 'ladder'),
          };
        }),
        missingFragmentsBp: [],
      });
      continue;
    }

    // Negative Control (NTC): ANY band above SNR is contamination!
    if (lane.role === 'negative_control') {
      if (significantPeaks.length > 0) {
        hasNtcContamination = true;
        const bands: MatchedBandAnnotation[] = significantPeaks.map((pk) => {
          const pred = calibration.predictBp(pk.migrationDist);
          return {
            observedBp: pred.sizeBp,
            migrationDist: pk.migrationDist,
            snr: pk.snr,
            extrapolated: pred.extrapolated,
            status: 'contamination',
            callout: formatCallout(pred.sizeBp, undefined, 'NTC CONTAMINATION'),
          };
        });
        laneResults.push({
          laneIndex: lane.laneIndex,
          role: lane.role,
          label: lane.label,
          primaryStatus: 'NTC_CONTAMINATION',
          flags: [
            {
              code: 'NTC_CONTAMINATION',
              label: 'NTC Contamination',
              severity: 'error',
              message: `Detected ${significantPeaks.length} band(s) above SNR ${minSnr} in negative control lane "${lane.label}" (${bands.map((b) => `${Math.round(b.observedBp)} bp`).join(', ')}).`,
              observedBp: bands[0]?.observedBp,
            },
          ],
          bands,
          missingFragmentsBp: [],
        });
      } else {
        laneResults.push({
          laneIndex: lane.laneIndex,
          role: lane.role,
          label: lane.label,
          primaryStatus: 'MATCH_OK',
          flags: [
            {
              code: 'MATCH_OK',
              label: 'Clean NTC',
              severity: 'ok',
              message: `No bands above SNR ${minSnr} in negative control lane "${lane.label}".`,
            },
          ],
          bands: [],
          missingFragmentsBp: [],
        });
      }
      continue;
    }

    // Supercoiled uncut plasmid control: flag MISSING_BAND if 0 bands detected, otherwise suppress linear size error & annotate shift
    if (lane.role === 'uncut_control' || lane.topology === 'supercoiled_circular') {
      const totalLinear = lane.expectedTotalSizeBp;
      if (significantPeaks.length === 0) {
        hasMissingBands = true;
        laneResults.push({
          laneIndex: lane.laneIndex,
          role: lane.role,
          label: lane.label,
          constructName: lane.constructName,
          topology: lane.topology,
          primaryStatus: 'MISSING_BAND',
          flags: [
            {
              code: 'MISSING_BAND',
              label: 'Missing Band',
              severity: 'error',
              message: `No plasmid band detected above SNR ${minSnr} in uncut control lane "${lane.label}".`,
              expectedBp: totalLinear,
            },
          ],
          bands: [],
          missingFragmentsBp: totalLinear !== undefined ? [totalLinear] : [],
        });
        continue;
      }
      const bands: MatchedBandAnnotation[] = significantPeaks.map((pk) => {
        const pred = calibration.predictBp(pk.migrationDist);
        const ratioText = totalLinear
          ? `supercoiled ~${(pred.sizeBp / totalLinear).toFixed(2)}x of ${totalLinear} bp linear`
          : 'supercoiled mobility shift expected';
        return {
          observedBp: pred.sizeBp,
          migrationDist: pk.migrationDist,
          snr: pk.snr,
          extrapolated: pred.extrapolated,
          status: 'supercoiled',
          callout: formatCallout(pred.sizeBp, undefined, ratioText),
        };
      });
      laneResults.push({
        laneIndex: lane.laneIndex,
        role: lane.role,
        label: lane.label,
        constructName: lane.constructName,
        topology: lane.topology,
        primaryStatus: 'SUPERCOILED_SHIFT_EXPECTED',
        flags: [
          {
            code: 'SUPERCOILED_SHIFT_EXPECTED',
            label: 'Supercoiled Shift Expected',
            severity: 'info',
            message: `Circular supercoiled DNA (${lane.constructName ?? lane.label}) migrates faster than linear ladder (~0.6–0.8× apparent size); linear mismatch suppressed.`,
            expectedBp: totalLinear,
            observedBp: bands[0]?.observedBp,
          },
        ],
        bands,
        missingFragmentsBp: [],
      });
      continue;
    }

    // Linear digest / PCR amplicon / sample matching
    const expected = [...(lane.expectedFragmentsBp ?? [])].sort((a, b) => b - a);
    const evaluatedPeaks = significantPeaks.map((pk, idx) => ({
      idx,
      pk,
      pred: calibration.predictBp(pk.migrationDist),
    }));

    // Build all candidate (expectedIdx, peakIdx, relErrorPct) pairs within tolerance and match best-first
    const pairs: Array<{ expIdx: number; pkIdx: number; relErrPct: number }> = [];
    for (let e = 0; e < expected.length; e += 1) {
      for (let p = 0; p < evaluatedPeaks.length; p += 1) {
        const expBp = expected[e]!;
        const obsBp = evaluatedPeaks[p]!.pred.sizeBp;
        const relErrPct = (Math.abs(obsBp - expBp) / expBp) * 100;
        if (relErrPct <= tolerancePct) {
          pairs.push({ expIdx: e, pkIdx: p, relErrPct });
        }
      }
    }
    pairs.sort((a, b) => a.relErrPct - b.relErrPct);

    const matchedExp = new Map<number, number>();
    const matchedPk = new Map<number, number>();
    for (const pair of pairs) {
      if (!matchedExp.has(pair.expIdx) && !matchedPk.has(pair.pkIdx)) {
        matchedExp.set(pair.expIdx, pair.pkIdx);
        matchedPk.set(pair.pkIdx, pair.expIdx);
      }
    }

    const flags: GelDiagnosticFlag[] = [];
    const bands: MatchedBandAnnotation[] = [];
    const missingFragmentsBp: number[] = [];

    for (let e = 0; e < expected.length; e += 1) {
      if (!matchedExp.has(e)) {
        hasMissingBands = true;
        const expBp = expected[e]!;
        missingFragmentsBp.push(expBp);
        flags.push({
          code: 'MISSING_BAND',
          label: 'Missing Band',
          severity: 'error',
          message: `Expected ${expBp} bp fragment not detected within ±${tolerancePct}% (SNR >= ${minSnr}) in lane "${lane.label}".`,
          expectedBp: expBp,
        });
      }
    }

    for (let p = 0; p < evaluatedPeaks.length; p += 1) {
      const ep = evaluatedPeaks[p]!;
      const expIdx = matchedPk.get(p);
      if (expIdx !== undefined) {
        const expBp = expected[expIdx]!;
        const signedPct = ((ep.pred.sizeBp - expBp) / expBp) * 100;
        bands.push({
          observedBp: ep.pred.sizeBp,
          migrationDist: ep.pk.migrationDist,
          snr: ep.pk.snr,
          extrapolated: ep.pred.extrapolated,
          expectedBp: expBp,
          errorPct: Number(signedPct.toFixed(2)),
          status: 'matched',
          callout: formatCallout(ep.pred.sizeBp, expBp),
        });
      } else {
        const constituents = findPartialDigestConstituents(
          ep.pred.sizeBp,
          expected,
          tolerancePct,
          lane.expectedTotalSizeBp,
        );
        const sumBp = constituents ? constituents.reduce((a, b) => a + b, 0) : 0;
        if (constituents && constituents.length >= 2 && sumBp > 0) {
          hasPartialDigest = true;
          const signedPct = ((ep.pred.sizeBp - sumBp) / sumBp) * 100;
          flags.push({
            code: 'PARTIAL_DIGEST',
            label: 'Likely Partial Digest',
            severity: 'warning',
            message: `Likely Partial Digest in "${lane.label}": ${Math.round(ep.pred.sizeBp)} bp ≈ ${constituents.join(' + ')} bp (${sumBp} bp).`,
            observedBp: ep.pred.sizeBp,
            expectedBp: sumBp,
            errorPct: Number(signedPct.toFixed(2)),
            constituentFragmentsBp: constituents,
          });
          bands.push({
            observedBp: ep.pred.sizeBp,
            migrationDist: ep.pk.migrationDist,
            snr: ep.pk.snr,
            extrapolated: ep.pred.extrapolated,
            expectedBp: sumBp,
            errorPct: Number(signedPct.toFixed(2)),
            status: 'partial_digest',
            callout: formatCallout(ep.pred.sizeBp, undefined, `Likely Partial Digest: ${constituents.join('+')}`),
          });
        } else {
          flags.push({
            code: 'UNEXPECTED_BAND',
            label: 'Unexpected Band',
            severity: 'warning',
            message: `Unexpected ${Math.round(ep.pred.sizeBp)} bp band detected in lane "${lane.label}".`,
            observedBp: ep.pred.sizeBp,
          });
          bands.push({
            observedBp: ep.pred.sizeBp,
            migrationDist: ep.pk.migrationDist,
            snr: ep.pk.snr,
            extrapolated: ep.pred.extrapolated,
            status: 'unexpected',
            callout: formatCallout(ep.pred.sizeBp, undefined, 'unexpected'),
          });
        }
      }
    }

    let primaryStatus: GelDiagnosticCode = 'MATCH_OK';
    if (flags.some((f) => f.code === 'MISSING_BAND')) {
      primaryStatus = 'MISSING_BAND';
    } else if (flags.some((f) => f.code === 'PARTIAL_DIGEST')) {
      primaryStatus = 'PARTIAL_DIGEST';
    } else if (flags.some((f) => f.code === 'UNEXPECTED_BAND')) {
      primaryStatus = 'UNEXPECTED_BAND';
    } else {
      flags.push({
        code: 'MATCH_OK',
        label: 'Match OK',
        severity: 'ok',
        message: `All ${expected.length} expected fragment(s) matched within ±${tolerancePct}% with zero unexpected bands.`,
      });
    }

    laneResults.push({
      laneIndex: lane.laneIndex,
      role: lane.role,
      label: lane.label,
      constructName: lane.constructName,
      enzymes: lane.enzymes,
      topology: lane.topology,
      primaryStatus,
      flags,
      bands,
      missingFragmentsBp,
    });
  }

  const allLanesPassed = laneResults.every(
    (r) =>
      r.primaryStatus === 'MATCH_OK' ||
      r.primaryStatus === 'LADDER_LANE' ||
      r.primaryStatus === 'SUPERCOILED_SHIFT_EXPECTED',
  );

  return {
    handoffId: handoff.handoffId,
    studyTitle: handoff.studyTitle,
    sizeTolerancePct: tolerancePct,
    minRelativePeakSnr: minSnr,
    allLanesPassed,
    hasNtcContamination,
    hasPartialDigest,
    hasMissingBands,
    laneResults,
  };
}
