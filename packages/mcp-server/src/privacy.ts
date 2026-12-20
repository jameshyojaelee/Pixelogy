import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  PrivacyPolicySchema,
  PrivacyTierSchema,
  type PrivacyPolicy,
  type PrivacyTier,
} from '@pixelogy/data';

export const PRIVACY_PIXEL_REDACTED = 'PRIVACY_PIXEL_REDACTED' as const;
export const PRIVACY_AIRGAP_CLOUD_CLI_BLOCKED = 'PRIVACY_AIRGAP_CLOUD_CLI_BLOCKED' as const;
export const PRIVACY_AIRGAP_EXTERNAL_URL_BLOCKED = 'PRIVACY_AIRGAP_EXTERNAL_URL_BLOCKED' as const;

const TIER_STRICTNESS: Record<PrivacyTier, number> = {
  open_local_default: 0,
  metrics_only_redaction: 1,
  airgapped_local_only: 2,
};

const LOOPBACK_URL_RE = /^https?:\/\/(127\.0\.0\.1|localhost|\[::1\])(:\d+)?(\/.*)?$/i;

const PHI_METADATA_KEYS = new Set([
  'patientname',
  'patient_name',
  'patientid',
  'patient_id',
  'patientbirthdate',
  'patient_birth_date',
  'patientsex',
  'patient_sex',
  'mrn',
  'patientmrn',
  'patient_mrn',
  'dob',
  'dateofbirth',
  'date_of_birth',
  'accessionnumber',
  'accession_number',
  'acquisitiondate',
  'acquisition_date',
  'operator',
  'operatorname',
  'operator_name',
  'institutionname',
  'institution_name',
  'referringphysician',
  'referring_physician',
  'studydescription',
  'study_description',
  'email',
  'username',
  'user',
  'owner',
  'hostname',
]);

// Matches file:// URIs, ~/... home paths, known filesystem root prefixes even inside custom URIs,
// arbitrary multi-segment POSIX absolute paths (including /hospital/..., /clinical/...), and
// Windows drive/UNC paths without mangling https:// URLs or already-redacted redacted:// URIs.
const EMBEDDED_POSIX_PATH_RE =
  /(?:file:\/\/\/[^\s'",;)}\]]+|~\/[^\s'",;)}\]]+|(?<!redacted:\/\/[0-9a-f]{12})\/(?:Users|home|Volumes|mnt|data|srv|var|tmp|private|opt|etc|root|scratch|work|projects|gpfs|lustre|nfs|storage|hospital|clinical)\/[^\s'",;)}\]]+|(?<![A-Za-z0-9_.:/-])\/[A-Za-z0-9._-]+\/[^\s'",;)}\]]+)/g;
const EMBEDDED_WIN_PATH_RE = /(?:[A-Za-z]:\\|\\\\[^\s\\]+\\)[^\s'",;)}\]]+/g;

export function resolvePixelogyHomeDir(override?: string, env: NodeJS.ProcessEnv = process.env): string {
  if (override && override.trim().length > 0) {
    return path.resolve(override);
  }
  const envHome =
    env.PIXELOGY_HOME ??
    env.PIXELOGY_HOME_DIR ??
    env.PIXELOLOGY_HOME ??
    env.PIXELOLOGY_HOME_DIR;
  if (envHome && envHome.trim().length > 0) {
    return path.resolve(envHome);
  }
  return path.join(os.homedir(), '.pixelogy');
}

export function normalizePrivacyTierInput(raw?: string | null): PrivacyTier | undefined {
  if (!raw) {
    return undefined;
  }
  const normalized = raw.trim().toLowerCase().replace(/-/g, '_');
  if (normalized === 'open' || normalized === 'open_local' || normalized === 'open_local_default') {
    return 'open_local_default';
  }
  if (
    normalized === 'metrics' ||
    normalized === 'metrics_only' ||
    normalized === 'metrics_only_redaction'
  ) {
    return 'metrics_only_redaction';
  }
  if (
    normalized === 'airgapped' ||
    normalized === 'airgap' ||
    normalized === 'airgapped_local' ||
    normalized === 'airgapped_local_only'
  ) {
    return 'airgapped_local_only';
  }
  const parsed = PrivacyTierSchema.safeParse(normalized);
  return parsed.success ? parsed.data : undefined;
}

/**
 * Returns the stricter of two privacy tiers (monotonically upward enforcement).
 */
export function maxStrictnessTier(a: PrivacyTier, b?: PrivacyTier): PrivacyTier {
  if (!b) {
    return a;
  }
  return TIER_STRICTNESS[b] > TIER_STRICTNESS[a] ? b : a;
}

export function isLoopbackUrl(urlStr?: string): boolean {
  if (!urlStr) {
    return false;
  }
  return LOOPBACK_URL_RE.test(urlStr.trim());
}

function resolveEnvPrivacyTier(env: NodeJS.ProcessEnv): PrivacyTier | undefined {
  const rawVars = [
    env.PIXELOGY_PRIVACY_TIER,
    env.PIXELOGY_PRIVACY_MODE,
    env.PIXELOLOGY_PRIVACY_MODE,
    env.BIOIMG_PRIVACY_MODE,
  ].filter((v): v is string => typeof v === 'string' && v.trim().length > 0);

  if (rawVars.length === 0) {
    return undefined;
  }
  let strictest: PrivacyTier | undefined;
  for (const raw of rawVars) {
    // Fail CLOSED to metrics_only_redaction if a configured privacy env var has an unrecognized value
    const normalized = normalizePrivacyTierInput(raw) ?? 'metrics_only_redaction';
    strictest = strictest ? maxStrictnessTier(strictest, normalized) : normalized;
  }
  return strictest;
}

function readDesktopRuntimePrivacyFloor(homeDir: string): PrivacyTier | undefined {
  const runtimePath = path.join(homeDir, 'desktop-runtime.json');
  try {
    const lstat = fs.lstatSync(runtimePath);
    if (lstat.isSymbolicLink() || !lstat.isFile()) {
      return undefined;
    }
    const raw = JSON.parse(fs.readFileSync(runtimePath, 'utf8')) as unknown;
    if (raw && typeof raw === 'object' && !Array.isArray(raw)) {
      const modeVal = (raw as { privacyMode?: unknown }).privacyMode;
      if (typeof modeVal === 'string' && modeVal.trim().length > 0) {
        return normalizePrivacyTierInput(modeVal) ?? 'metrics_only_redaction';
      }
    }
  } catch {
    // Ignore absent or unreadable desktop-runtime.json
  }
  return undefined;
}

export function loadEffectivePrivacyPolicy(options?: {
  pixelogyHomeDir?: string;
  overrideTier?: PrivacyTier;
  localVisionEndpoint?: string;
  env?: NodeJS.ProcessEnv;
}): PrivacyPolicy {
  const env = options?.env ?? process.env;
  const homeDir = resolvePixelogyHomeDir(options?.pixelogyHomeDir, env);
  const policyPath = path.join(homeDir, 'privacy-policy.json');

  let persisted: Partial<PrivacyPolicy> = {};
  if (fs.existsSync(policyPath)) {
    try {
      const raw = JSON.parse(fs.readFileSync(policyPath, 'utf8')) as unknown;
      const parsed = PrivacyPolicySchema.safeParse(raw);
      if (parsed.success) {
        persisted = parsed.data;
      } else {
        // Fail CLOSED on schema-invalid privacy-policy.json (never fall open to open_local_default).
        // Preserve airgap intent if raw.tier indicates airgapped_local_only.
        const rawTierStr =
          raw && typeof raw === 'object' && !Array.isArray(raw) && typeof (raw as { tier?: unknown }).tier === 'string'
            ? (raw as { tier: string }).tier
            : undefined;
        const normalizedRawTier = normalizePrivacyTierInput(rawTierStr);
        persisted = {
          tier: maxStrictnessTier('metrics_only_redaction', normalizedRawTier),
          scrubPhiMetadata: true,
        };
      }
    } catch {
      // Fail CLOSED on malformed JSON
      persisted = { tier: 'metrics_only_redaction', scrubPhiMetadata: true };
    }
  }

  const envTier = resolveEnvPrivacyTier(env);
  const desktopRuntimeTier = readDesktopRuntimePrivacyFloor(homeDir);
  const baseTier: PrivacyTier = maxStrictnessTier(
    persisted.tier ?? 'open_local_default',
    desktopRuntimeTier,
  );
  const withEnv = maxStrictnessTier(baseTier, envTier);
  const effectiveTier = maxStrictnessTier(withEnv, options?.overrideTier);

  const localVision =
    options?.localVisionEndpoint ??
    env.PIXELOGY_LOCAL_VISION_ENDPOINT ??
    env.PIXELOLOGY_LOCAL_VISION_ENDPOINT ??
    env.BIOIMG_LOCAL_VISION_ENDPOINT ??
    persisted.localVisionEndpoint;

  const validatedLocalVision = isLoopbackUrl(localVision) ? localVision : undefined;

  return PrivacyPolicySchema.parse({
    tier: effectiveTier,
    telemetryEnabled: false,
    scrubPhiMetadata: effectiveTier !== 'open_local_default' || Boolean(persisted.scrubPhiMetadata),
    allowPixelBlocksToCloud: effectiveTier === 'open_local_default',
    allowExternalHandoffUrls: effectiveTier !== 'airgapped_local_only',
    localVisionEndpoint: validatedLocalVision,
    auditLogPath: path.join(homeDir, 'mcp-audit.jsonl'),
  });
}

/**
 * Returns a client-safe copy of the effective privacy policy with local paths
 * redacted whenever PHI/path scrubbing is enabled.
 */
export function sanitizePrivacyPolicyForOutput(policy: PrivacyPolicy): PrivacyPolicy {
  if (!policy.scrubPhiMetadata) {
    return { ...policy };
  }
  return {
    ...policy,
    auditLogPath: policy.auditLogPath
      ? redactFilePath(policy.auditLogPath, true)
      : undefined,
  };
}

export interface PixelEgressDecision {
  allowed: boolean;
  code?: typeof PRIVACY_PIXEL_REDACTED;
  reason?: string;
}

/**
 * Enforces the 3-tier server-side pixel egress policy:
 * - `open_local_default`: downsampled PNG previews allowed.
 * - `metrics_only_redaction`: HARD-BLOCKS any `type: "image"` pixel block (`PRIVACY_PIXEL_REDACTED`).
 * - `airgapped_local_only`: blocks cloud/remote callers; permits pixels ONLY when caller is
 *   explicitly verified as a loopback local vision host (e.g. local Ollama on 127.0.0.1).
 */
export function evaluatePixelEgress(
  policy: PrivacyPolicy,
  options?: { isLocalLoopbackVisionCaller?: boolean },
): PixelEgressDecision {
  if (policy.tier === 'open_local_default') {
    return { allowed: true };
  }
  if (policy.tier === 'metrics_only_redaction') {
    return {
      allowed: false,
      code: PRIVACY_PIXEL_REDACTED,
      reason:
        'Privacy tier metrics_only_redaction blocks all image pixel blocks over MCP; numeric histograms and spatial summaries are returned instead.',
    };
  }
  // airgapped_local_only
  if (options?.isLocalLoopbackVisionCaller && isLoopbackUrl(policy.localVisionEndpoint)) {
    return { allowed: true };
  }
  return {
    allowed: false,
    code: PRIVACY_PIXEL_REDACTED,
    reason:
      'Privacy tier airgapped_local_only blocks image pixel egress unless connected to a verified loopback local vision endpoint (127.0.0.1 / ::1).',
  };
}

/**
 * Scrubs PHI metadata keys and hashes BOTH local filesystem directory prefixes and
 * basenames (preserving only the safe file extension so filenames like
 * `Patient_JaneDoe_MRN123.tif` never leak PHI) when running under
 * `metrics_only_redaction` or `airgapped_local_only`.
 */
export function redactFilePath(filePath: string, scrub: boolean): string {
  if (!scrub) {
    return filePath;
  }
  const stripped = filePath.replace(/^file:\/\//i, '');
  const normalized = stripped.replace(/\\/g, '/');
  const lastSlash = normalized.lastIndexOf('/');
  const base = lastSlash >= 0 ? normalized.slice(lastSlash + 1) : normalized;
  const dir = lastSlash >= 0 ? normalized.slice(0, lastSlash) : '';
  const dirHash = crypto.createHash('sha256').update(dir).digest('hex').slice(0, 12);
  const baseHash = crypto.createHash('sha256').update(base).digest('hex').slice(0, 12);

  let ext = '';
  const lowerBase = base.toLowerCase();
  if (
    lowerBase.endsWith('.ome.tif') ||
    lowerBase.endsWith('.ome.tiff') ||
    lowerBase.endsWith('.nii.gz')
  ) {
    const secondLastDot = lowerBase.lastIndexOf('.', lowerBase.lastIndexOf('.') - 1);
    ext = secondLastDot > 0 ? lowerBase.slice(secondLastDot) : '';
  } else {
    const dotIdx = base.lastIndexOf('.');
    if (dotIdx > 0 && dotIdx < base.length - 1) {
      const candidate = base.slice(dotIdx);
      if (/^\.[A-Za-z0-9]{1,10}$/.test(candidate)) {
        ext = candidate.toLowerCase();
      }
    }
  }

  return `redacted://${dirHash}/file_${baseHash}${ext}`;
}

function looksLikeLocalPath(value: string): boolean {
  return (
    value.startsWith('/') ||
    value.startsWith('~/') ||
    /^[A-Za-z]:\\/.test(value) ||
    value.startsWith('\\\\') ||
    value.startsWith('file://')
  );
}

export function sanitizeErrorMessage(message: string, scrub: boolean): string {
  if (!scrub) {
    return message;
  }
  return message
    .replace(EMBEDDED_POSIX_PATH_RE, (m) => redactFilePath(m, true))
    .replace(EMBEDDED_WIN_PATH_RE, (m) => redactFilePath(m, true));
}

function scrubUnknownValue(value: unknown, parentKey?: string): unknown {
  if (typeof value === 'string') {
    if (
      looksLikeLocalPath(value) &&
      (!parentKey ||
        parentKey.toLowerCase().includes('path') ||
        parentKey.toLowerCase().includes('uri') ||
        parentKey.toLowerCase().includes('file') ||
        parentKey.toLowerCase().includes('dir') ||
        EMBEDDED_POSIX_PATH_RE.test(value) ||
        EMBEDDED_WIN_PATH_RE.test(value))
    ) {
      EMBEDDED_POSIX_PATH_RE.lastIndex = 0;
      EMBEDDED_WIN_PATH_RE.lastIndex = 0;
      return redactFilePath(value, true);
    }
    EMBEDDED_POSIX_PATH_RE.lastIndex = 0;
    EMBEDDED_WIN_PATH_RE.lastIndex = 0;
    return sanitizeErrorMessage(value, true);
  }
  if (Array.isArray(value)) {
    return value.map((item) => scrubUnknownValue(item, parentKey));
  }
  if (value && typeof value === 'object') {
    return scrubMetadataRecord(value as Record<string, unknown>, true);
  }
  return value;
}

export function scrubJsonValue(value: unknown, scrub: boolean): unknown {
  if (!scrub) {
    return value;
  }
  return scrubUnknownValue(value);
}

export function scrubMetadataRecord<T extends Record<string, unknown>>(
  record: T,
  scrub: boolean,
): Record<string, unknown> {
  if (!scrub) {
    return { ...record };
  }
  const out: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(record)) {
    const compactKey = key.toLowerCase().replace(/[^a-z0-9_]/g, '');
    if (PHI_METADATA_KEYS.has(compactKey)) {
      out[key] = '[REDACTED_PHI]';
      continue;
    }
    out[key] = scrubUnknownValue(value, key);
  }
  return out;
}

export function hashArgumentsCanonical(args: unknown): string {
  const canonical = canonicalJsonStringify(args ?? {});
  return crypto.createHash('sha256').update(canonical).digest('hex');
}

function canonicalJsonStringify(value: unknown): string {
  if (value === null || typeof value !== 'object') {
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    return `[${value.map((v) => canonicalJsonStringify(v)).join(',')}]`;
  }
  const entries = Object.entries(value as Record<string, unknown>)
    .filter(
      ([k]) =>
        k !== 'data' &&
        k !== 'base64' &&
        k !== 'pixels' &&
        k !== 'imagePreviewBase64' &&
        k !== 'headerBase64',
    )
    .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));
  return `{${entries.map(([k, v]) => `${JSON.stringify(k)}:${canonicalJsonStringify(v)}`).join(',')}}`;
}
