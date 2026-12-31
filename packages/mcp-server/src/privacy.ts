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
  'imagedescription',
  'image_description',
  'barcode',
  'filename',
  'email',
  'username',
  'user',
  'owner',
  'hostname',
]);

/**
 * Regex catching prefixed or vendor-namespaced PHI / free-text keys (e.g. `aperio.User`,
 * `aperio.Filename`, `aperio.Date`, `aperio.ScanScope ID`, `image_description`, barcodes).
 */
const PHI_KEY_PATTERN =
  /^(?:aperio\.|dicom\.|patient|mrn|dob|birth|accession|operator|institution|physician|study_?desc|image_?desc|barcode|filename|username|user$|owner|hostname|email)/i;

/**
 * Strictly typed technical metadata allowlist for image metadata responses under
 * `Summary-Only` (`metrics_only_redaction`) and `Strict Offline` (`airgapped_local_only`).
 * Every key outside this allowlist (including all `aperio.*` and `image_description` tags)
 * is dropped unconditionally.
 */
const SAFE_SHORT_TOKEN_RE = /^[A-Za-z0-9._:/ -]{1,64}$/;

export const IMAGE_METADATA_ALLOWLIST = new Set<string>([
  'width',
  'height',
  'depth_z',
  'timepoints_t',
  'bit_depth',
  'effective_bit_depth',
  'detector_ceiling',
  'um_per_px',
  'um_per_px_z',
  'pixel_size_um',
  'pixel_size_z_um',
  'physical_size_x',
  'physical_size_y',
  'physical_size_z',
  'calibration_source',
  'objective',
  'app_mag',
  'magnification',
  'numerical_aperture',
  'channel_count',
  'samples_per_pixel',
  'dtype',
  'format',
  'modality',
  'byte_length',
  'compression',
  'excitation_nm',
  'emission_nm',
  'wavelength_nm',
  'svs.compression',
  'svs.ifd_count',
  'svs.decoded_pyramid_level',
  'svs.downsample_factor',
  'svs.downsampled_fallback',
  'svs.full_res_width',
  'svs.full_res_height',
  'svs.full_res_um_per_px',
  'svs.effective_um_per_px',
  'ndpi.compression',
  'ndpi.ifd_count',
  'ndpi.decoded_pyramid_level',
  'ndpi.downsample_factor',
  'ndpi.downsampled_fallback',
  'ndpi.full_res_width',
  'ndpi.full_res_height',
  'ndpi.full_res_um_per_px',
  'ndpi.effective_um_per_px',
  'mrxs.decoded_pyramid_level',
  'mrxs.downsample_factor',
  'mrxs.downsampled_fallback',
  'mrxs.full_res_width',
  'mrxs.full_res_height',
  'mrxs.full_res_um_per_px',
  'mrxs.effective_um_per_px',
]);

const NUMERIC_ALLOWLIST_KEYS = new Set<string>([
  'width',
  'height',
  'depth_z',
  'timepoints_t',
  'bit_depth',
  'effective_bit_depth',
  'detector_ceiling',
  'um_per_px',
  'um_per_px_z',
  'pixel_size_um',
  'pixel_size_z_um',
  'physical_size_x',
  'physical_size_y',
  'physical_size_z',
  'app_mag',
  'magnification',
  'numerical_aperture',
  'channel_count',
  'samples_per_pixel',
  'byte_length',
  'svs.ifd_count',
  'svs.decoded_pyramid_level',
  'svs.downsample_factor',
  'svs.full_res_width',
  'svs.full_res_height',
  'ndpi.ifd_count',
  'ndpi.decoded_pyramid_level',
  'ndpi.downsample_factor',
  'ndpi.full_res_width',
  'ndpi.full_res_height',
  'mrxs.decoded_pyramid_level',
  'mrxs.downsample_factor',
  'mrxs.full_res_width',
  'mrxs.full_res_height',
  'svs.full_res_um_per_px',
  'svs.effective_um_per_px',
]);

const WAVELENGTH_ALLOWLIST_KEYS = new Set<string>([
  'excitation_nm',
  'emission_nm',
  'wavelength_nm',
]);

// Opaque per-session random handle tables (NEVER derived from deterministic SHA-256 of MRNs/paths!)
let sessionDirHandles = new Map<string, string>();
let sessionBaseHandles = new Map<string, string>();
let sessionAssetHandles = new Map<string, string>();

/** Reset all per-session opaque redaction handles (used in tests and session rotation). */
export function resetRedactionSession(): void {
  sessionDirHandles = new Map<string, string>();
  sessionBaseHandles = new Map<string, string>();
  sessionAssetHandles = new Map<string, string>();
}

function getOrAllocateHandle(table: Map<string, string>, key: string): string {
  const existing = table.get(key);
  if (existing) return existing;
  const fresh = crypto.randomBytes(6).toString('hex');
  table.set(key, fresh);
  return fresh;
}

/** Return an opaque per-session random handle (`asset_<12-hex>`) for an internal asset ID. */
export function getOpaqueAssetHandle(assetId: string): string {
  const existing = sessionAssetHandles.get(assetId);
  if (existing) return existing;
  const fresh = `asset_${crypto.randomBytes(6).toString('hex')}`;
  sessionAssetHandles.set(assetId, fresh);
  return fresh;
}

// Matches file:// URIs, ~/... home paths, known filesystem root prefixes even inside custom URIs,
// arbitrary multi-segment POSIX absolute paths (including /hospital/..., /clinical/...), and
// Windows drive/UNC paths without mangling https:// URLs or already-redacted redacted:// URIs.
const EMBEDDED_POSIX_PATH_RE =
  /(?:file:\/\/\/[^\s'",;)}\]]+|~\/[^\s'",;)}\]]+|(?<!redacted:\/\/[0-9a-f]{12})\/(?:Users|home|Volumes|mnt|data|srv|var|tmp|private|opt|etc|root|scratch|work|projects|gpfs|lustre|nfs|storage|hospital|clinical)\/[^\s'",;)}\]]+|(?<![A-Za-z0-9_.:/-])\/[A-Za-z0-9._-]+\/[^\s'",;)}\]]+)/g;
const EMBEDDED_WIN_PATH_RE = /(?:[A-Za-z]:\\|\\\\[^\s\\]+\\)[^\s'",;)}\]]+/g;

const KNOWN_PATH_EXT_RE =
  /\.(?:tif|tiff|btf|svs|nd2|czi|ndpi|mrxs|qptiff|gel|png|jpe?g|gif|webp|bmp|dcm|nii|gz|zarr|h5|hdf5|ome|onnx|jsonl?|csv|tsv|txt|pdf|svg|fcs|pzfx|md|toml|ya?ml|xml|log|py|js|ts|rs|sh|zip|tar|bin|dat|raw|env|key|pem)[:.!?]?$/i;

// Quoted paths with spaces (e.g. "/Users/alice/My Scans/patient 01.tif" or 'C:\Users\Alice Smith\blot.tif')
const QUOTED_PATH_RE =
  /(["'])((?:file:\/\/\/|~\/|[A-Za-z]:\\|\\\\[^"'\\\r\n]+\\|\/(?:Users|home|Volumes|mnt|data|srv|var|tmp|private|opt|etc|root|scratch|work|projects|gpfs|lustre|nfs|storage|hospital|clinical)\/|\/[A-Za-z0-9._-]+\/)[^"'\r\n]+)\1/g;

function scrubUnquotedPathsWithSpaces(message: string): string {
  const len = message.length;
  let out = '';
  let i = 0;

  const isHardDelim = (ch: string): boolean =>
    ch === '\n' ||
    ch === '\r' ||
    ch === '\t' ||
    ch === "'" ||
    ch === '"' ||
    ch === ',' ||
    ch === ';' ||
    ch === ')' ||
    ch === '}' ||
    ch === ']' ||
    ch === '<' ||
    ch === '>';

  const isPrevDelim = (idx: number): boolean => {
    if (idx === 0) return true;
    const prev = message[idx - 1]!;
    return (
      /\s/.test(prev) ||
      isHardDelim(prev) ||
      prev === '(' ||
      prev === '[' ||
      prev === '{' ||
      prev === '=' ||
      prev === ':'
    );
  };

  const advanceWithSpaces = (start: number, initEnd: number, sep: '/' | '\\'): number => {
    let end = initEnd;
    while (end < len && !isHardDelim(message[end]!) && message[end] !== ' ') {
      end += 1;
    }
    while (end < len && message[end] === ' ') {
      const current = message.slice(start, end);
      if (KNOWN_PATH_EXT_RE.test(current)) {
        break;
      }
      const lookLimit = Math.min(len, end + 128);
      let scan = end + 1;
      let nextEnd = -1;
      let words = 0;
      while (scan < lookLimit && !isHardDelim(message[scan]!)) {
        const c = message[scan]!;
        if (c === ' ') {
          const lastSpace = message.lastIndexOf(' ', scan - 1);
          const word = message.slice(Math.max(end + 1, lastSpace + 1), scan);
          if (KNOWN_PATH_EXT_RE.test(word)) {
            nextEnd = scan;
            break;
          }
          words += 1;
          if (words >= 4) break;
          scan += 1;
          continue;
        }
        if (c === sep) {
          let segEnd = scan + 1;
          while (segEnd < len && !isHardDelim(message[segEnd]!) && message[segEnd] !== ' ') {
            segEnd += 1;
          }
          nextEnd = segEnd;
          break;
        }
        scan += 1;
      }
      if (nextEnd === -1 && scan > end + 1) {
        const lastSpace = message.lastIndexOf(' ', scan - 1);
        const word = message.slice(Math.max(end + 1, lastSpace + 1), scan);
        if (KNOWN_PATH_EXT_RE.test(word)) {
          nextEnd = scan;
        }
      }
      if (nextEnd > end) {
        end = nextEnd;
      } else {
        break;
      }
    }
    while (end > start + 1 && (message[end - 1] === ':' || message[end - 1] === '.')) {
      if (message[end - 1] === '.' && KNOWN_PATH_EXT_RE.test(message.slice(start, end))) {
        break;
      }
      end -= 1;
    }
    return end;
  };

  while (i < len) {
    if (isPrevDelim(i)) {
      // Already redacted URI -> copy verbatim
      if (message.startsWith('redacted://', i)) {
        let end = i + 11;
        while (end < len && !isHardDelim(message[end]!) && message[end] !== ' ') end += 1;
        out += message.slice(i, end);
        i = end;
        continue;
      }
      // file:///...
      if (message.slice(i, i + 8).toLowerCase() === 'file:///') {
        const end = advanceWithSpaces(i, i + 8, '/');
        out += redactFilePath(message.slice(i, end), true);
        i = end;
        continue;
      }
      // ~/...
      if (message[i] === '~' && message[i + 1] === '/') {
        const end = advanceWithSpaces(i, i + 2, '/');
        out += redactFilePath(message.slice(i, end), true);
        i = end;
        continue;
      }
      // Windows drive C:\... or UNC \\server\share\...
      if (
        (i + 2 < len &&
          /[A-Za-z]/.test(message[i]!) &&
          message[i + 1] === ':' &&
          message[i + 2] === '\\') ||
        (i + 2 < len && message[i] === '\\' && message[i + 1] === '\\')
      ) {
        const end = advanceWithSpaces(i, i + 2, '\\');
        out += redactFilePath(message.slice(i, end), true);
        i = end;
        continue;
      }
      // POSIX absolute multi-segment path (/seg1/seg2...)
      if (message[i] === '/' && (i === 0 || message[i - 1] !== '/')) {
        const end = advanceWithSpaces(i, i + 1, '/');
        const candidate = message.slice(i, end);
        if (
          !candidate.startsWith('//') &&
          candidate.length > 3 &&
          candidate.indexOf('/', 1) !== -1
        ) {
          out += redactFilePath(candidate, true);
          i = end;
          continue;
        }
      }
    }
    out += message[i]!;
    i += 1;
  }
  return out;
}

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
    normalized === 'summary_only' ||
    normalized === 'summary' ||
    normalized === 'metrics' ||
    normalized === 'metrics_only' ||
    normalized === 'metrics_only_redaction'
  ) {
    return 'metrics_only_redaction';
  }
  if (
    normalized === 'strict_offline' ||
    normalized === 'offline' ||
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
  let lstat: fs.Stats;
  try {
    lstat = fs.lstatSync(runtimePath);
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code === 'ENOENT') {
      return undefined;
    }
    // Fail CLOSED if desktop-runtime.json exists or cannot be lstat'd cleanly
    return 'airgapped_local_only';
  }
  if (lstat.isSymbolicLink() || !lstat.isFile()) {
    // Fail CLOSED on symlinked or special desktop-runtime.json
    return 'airgapped_local_only';
  }
  try {
    const raw = JSON.parse(fs.readFileSync(runtimePath, 'utf8')) as unknown;
    if (raw && typeof raw === 'object' && !Array.isArray(raw)) {
      const modeVal = (raw as { privacyMode?: unknown }).privacyMode;
      if (typeof modeVal === 'string' && modeVal.trim().length > 0) {
        return normalizePrivacyTierInput(modeVal) ?? 'metrics_only_redaction';
      }
    }
    // Malformed or missing privacyMode field in existing runtime file -> fail CLOSED
    return 'airgapped_local_only';
  } catch {
    // Malformed JSON or read error in existing desktop-runtime.json -> fail CLOSED
    return 'airgapped_local_only';
  }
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
  let hasPersistedPolicy = false;
  let policyLstat: fs.Stats | null = null;
  try {
    policyLstat = fs.lstatSync(policyPath);
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code !== 'ENOENT') {
      hasPersistedPolicy = true;
      persisted = { tier: 'airgapped_local_only', scrubPhiMetadata: true };
    }
  }

  if (policyLstat) {
    hasPersistedPolicy = true;
    if (policyLstat.isSymbolicLink() || !policyLstat.isFile()) {
      // Fail CLOSED to strictest airgapped tier when privacy-policy.json is a symlink or FIFO.
      throw new Error(
        `SYMLINK_REFUSED: Refusing symlink or non-regular privacy-policy.json at "${policyPath}".`,
      );
    }
    try {
      const openFlags =
        fs.constants.O_RDONLY |
        (fs.constants.O_NOFOLLOW ?? 0) |
        (fs.constants.O_NONBLOCK ?? 0);
      const fd = fs.openSync(policyPath, openFlags);
      let rawText = '';
      try {
        const fst = fs.fstatSync(fd);
        if (!fst.isFile() || fst.size > 65_536) {
          throw new Error('Oversized or non-regular privacy-policy.json');
        }
        const buf = Buffer.allocUnsafe(fst.size);
        const n = fs.readSync(fd, buf, 0, fst.size, 0);
        rawText = buf.subarray(0, n).toString('utf8');
      } finally {
        fs.closeSync(fd);
      }
      const raw = JSON.parse(rawText) as unknown;
      const parsed = PrivacyPolicySchema.safeParse(raw);
      if (parsed.success) {
        persisted = parsed.data;
      } else {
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

  // OSI v2 default: Summary-Only (`metrics_only_redaction`) when no explicit policy/override is supplied.
  // `desktop-runtime.json` acts strictly as a monotonic upward floor and can NEVER downgrade the default
  // MCP server from `metrics_only_redaction` to `open_local_default`. `open_local_default` is only
  // permitted when explicitly requested via `privacy-policy.json`, env var, or `overrideTier`.
  let baseTier: PrivacyTier;
  if (hasPersistedPolicy || envTier !== undefined || options?.overrideTier !== undefined) {
    let explicit: PrivacyTier | undefined;
    if (hasPersistedPolicy && persisted.tier) {
      explicit = persisted.tier;
    }
    if (envTier !== undefined) {
      explicit = explicit ? maxStrictnessTier(explicit, envTier) : envTier;
    }
    if (options?.overrideTier !== undefined) {
      explicit = explicit
        ? maxStrictnessTier(explicit, options.overrideTier)
        : options.overrideTier;
    }
    baseTier = explicit ?? 'metrics_only_redaction';
  } else {
    baseTier = 'metrics_only_redaction';
  }
  const effectiveTier: PrivacyTier = maxStrictnessTier(baseTier, desktopRuntimeTier);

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
  options?: {
    isLocalLoopbackVisionCaller?: boolean;
    assetSha256?: string;
    approvedThumbnailSha256?: Set<string>;
    requestedMaxDim?: number;
  },
): PixelEgressDecision {
  if (policy.tier === 'open_local_default') {
    return { allowed: true };
  }
  if (policy.tier === 'metrics_only_redaction') {
    // OSI v2 Summary-Only: zero pixels by default; allow ONLY explicit per-image hash-bound
    // approval for stripped <=512px QC thumbnails.
    const maxDim = options?.requestedMaxDim ?? 512;
    if (
      options?.assetSha256 &&
      options?.approvedThumbnailSha256?.has(options.assetSha256) &&
      maxDim <= 512
    ) {
      return { allowed: true };
    }
    return {
      allowed: false,
      code: PRIVACY_PIXEL_REDACTED,
      reason:
        'Privacy tier Summary-Only (metrics_only_redaction) blocks image pixel blocks over MCP by default (zero pixels unless per-image hash-bound <=512px thumbnail approval is present); numeric histograms and spatial summaries are returned instead.',
    };
  }
  // airgapped_local_only (Strict Offline)
  if (options?.isLocalLoopbackVisionCaller && isLoopbackUrl(policy.localVisionEndpoint)) {
    return { allowed: true };
  }
  return {
    allowed: false,
    code: PRIVACY_PIXEL_REDACTED,
    reason:
      'Privacy tier Strict Offline (airgapped_local_only) blocks image pixel egress unless connected to a verified loopback local vision endpoint (127.0.0.1 / ::1).',
  };
}

/**
 * Replaces local filesystem paths with opaque random per-session handles (preserving only
 * the safe file extension). Uses cryptographically random per-session handles rather than
 * deterministic hashes of filenames/MRNs so MRNs cannot be reversed via offline brute force.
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
  const dirHandle = getOrAllocateHandle(sessionDirHandles, dir);
  const baseHandle = getOrAllocateHandle(sessionBaseHandles, base);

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

  return `redacted://${dirHandle}/file_${baseHandle}${ext}`;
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
  const quotedScrubbed = message.replace(
    QUOTED_PATH_RE,
    (_m, quote: string, inner: string) => {
      if (inner.startsWith('redacted://')) {
        return `${quote}${inner}${quote}`;
      }
      return `${quote}${redactFilePath(inner, true)}${quote}`;
    },
  );
  const spaceAware = scrubUnquotedPathsWithSpaces(quotedScrubbed);
  return spaceAware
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

function normalizeAllowlistKey(rawKey: string): string {
  const lower = rawKey.trim().toLowerCase();
  if (lower.startsWith('svs.') || lower.startsWith('ndpi.') || lower.startsWith('mrxs.')) {
    return lower;
  }
  return rawKey
    .replace(/([a-z0-9])([A-Z])/g, '$1_$2')
    .toLowerCase()
    .replace(/[^a-z0-9_.]/g, '_');
}

/**
 * Strictly typed metadata allowlist scrubber for image/asset metadata.
 * Drops ALL keys outside `IMAGE_METADATA_ALLOWLIST` (including `aperio.*`, `image_description`,
 * `PatientName`, `Operator`, `Filename`, `User`, barcodes, and free-text tags) and validates
 * allowed technical values against strict numeric/wavelength/token types.
 */
export function scrubImageMetadataAllowlist<T extends Record<string, unknown>>(
  record: T,
  scrub: boolean,
): Record<string, unknown> {
  if (!scrub) {
    return { ...record };
  }
  const out: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(record)) {
    const lowerKey = key.trim().toLowerCase();
    // Unconditionally drop aperio.* and image_description tags regardless of casing
    if (
      lowerKey.startsWith('aperio.') ||
      lowerKey === 'image_description' ||
      lowerKey === 'imagedescription'
    ) {
      continue;
    }
    const normKey = normalizeAllowlistKey(key);
    if (!IMAGE_METADATA_ALLOWLIST.has(normKey)) {
      continue;
    }
    if (WAVELENGTH_ALLOWLIST_KEYS.has(normKey)) {
      const num = typeof value === 'number' ? value : typeof value === 'string' ? Number(value) : Number.NaN;
      if (Number.isFinite(num) && num >= 200 && num <= 2500) {
        out[normKey] = num;
      }
      continue;
    }
    if (NUMERIC_ALLOWLIST_KEYS.has(normKey)) {
      if (value === null) {
        out[normKey] = null;
      } else {
        const num = typeof value === 'number' ? value : typeof value === 'string' ? Number(value) : Number.NaN;
        if (Number.isFinite(num) && num >= 0) {
          out[normKey] = num;
        }
      }
      continue;
    }
    if (
      normKey === 'svs.downsampled_fallback' ||
      normKey === 'ndpi.downsampled_fallback' ||
      normKey === 'mrxs.downsampled_fallback'
    ) {
      if (typeof value === 'boolean') {
        out[normKey] = value;
      } else if (value === 'true' || value === 'false') {
        out[normKey] = value === 'true';
      }
      continue;
    }
    if (typeof value === 'string' && !looksLikeLocalPath(value) && SAFE_SHORT_TOKEN_RE.test(value.trim())) {
      out[normKey] = value.trim();
    } else if (typeof value === 'number' && Number.isFinite(value)) {
      out[normKey] = value;
    } else if (typeof value === 'boolean') {
      out[normKey] = value;
    }
  }
  return out;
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
    const lowerKey = key.trim().toLowerCase();
    const compactKey = lowerKey.replace(/[^a-z0-9_]/g, '');
    // Always drop vendor aperio.* and free-text image_description keys completely
    if (
      lowerKey.startsWith('aperio.') ||
      compactKey === 'imagedescription' ||
      compactKey === 'image_description'
    ) {
      continue;
    }
    if (PHI_METADATA_KEYS.has(compactKey) || PHI_KEY_PATTERN.test(lowerKey)) {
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
