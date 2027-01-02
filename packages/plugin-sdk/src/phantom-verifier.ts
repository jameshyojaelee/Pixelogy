import { z } from 'zod';
import {
  DTYPE_DEFAULT_BIT_DEPTH,
  LOCAL_COPY_MUTATED_WARNING,
  computeRawPlaneSha256Async,
  createTypedArrayForDType,
  type PixelogyPluginDefinition,
  type PixelogyPluginManifest,
  type PixelogyPluginManifestInput,
  type PluginResult,
  type RawPlaneDType,
  type RawPlaneView,
} from './schema.js';
import {
  assertValidPluginManifest,
  runSandboxedPlugin,
  type PluginSourceBundle,
  type SandboxExecutionOptions,
} from './sandbox.js';
import {
  computeWasmSha256,
  executeWasmPlugin,
  type WasmSandboxLimits,
} from './wasm-sandbox.js';

export const PHANTOM_CERTIFICATE_SCHEMA_VERSION = 'pixelogy.phantom-cert.v1' as const;

export interface WasmPluginBundle {
  readonly wasmBytes: Uint8Array | ArrayBuffer;
  readonly manifest: PixelogyPluginManifestInput;
  readonly limits?: WasmSandboxLimits;
}

export type VerifiablePluginInput =
  | PixelogyPluginDefinition
  | PluginSourceBundle
  | WasmPluginBundle
  | string;

export const PHANTOM_CHECK_IDS = [
  'finite-guard',
  'blank-field-zero-fp',
  'raw-buffer-immutability',
  'determinism-zero-drift',
  'monotonicity-and-scale-calibration',
] as const;

export type PhantomCheckId = (typeof PHANTOM_CHECK_IDS)[number];

export const PhantomCheckIdSchema = z.enum(PHANTOM_CHECK_IDS);

export const PhantomCheckResultSchema = z
  .object({
    id: PhantomCheckIdSchema,
    name: z.string().min(1),
    passed: z.boolean(),
    details: z.string().min(1),
    diagnostics: z.record(z.string(), z.unknown()).optional(),
  })
  .strict();

export type PhantomCheckResult = z.infer<typeof PhantomCheckResultSchema>;

export const PluginVerificationCertificateSchema = z
  .object({
    schemaVersion: z.literal(PHANTOM_CERTIFICATE_SCHEMA_VERSION),
    passed: z.boolean(),
    certifiedForQuantDag: z.boolean(),
    pluginSha256: z.string().regex(/^[0-9a-f]{64}$/),
    pluginId: z.string().min(1).optional(),
    pluginVersion: z.string().min(1).optional(),
    runtimeKind: z.enum(['wasm-sandbox', 'node-worker-vm', 'in-process-builtin']),
    verifiedAt: z.string().datetime(),
    params: z.record(z.string(), z.unknown()),
    checks: z.array(PhantomCheckResultSchema).length(5),
    signature: z.string().regex(/^(?:sha256|hmac-sha256):[0-9a-f]{64}$/),
  })
  .strict();

export type PluginVerificationCertificate = z.infer<typeof PluginVerificationCertificateSchema>;

export interface PhantomVerificationOptions {
  /** Override phantom plane dtype (defaults to highest-precision dtype in manifest.inputContract). */
  dtype?: RawPlaneDType;
  /** Standard square phantom side length in pixels (default: 48, clamped to manifest contract). */
  phantomSize?: number;
  /** Lower physical calibration in um/px for Check 5 scale-calibration test (default: 0.5). */
  calibrationLowUmPerPx?: number;
  /** Higher physical calibration in um/px for Check 5 scale-calibration test (default: 1.0). */
  calibrationHighUmPerPx?: number;
  /** Explicit primary metric key to verify strict sparse < dense monotonicity. */
  monotonicityMetricKey?: string;
  /** Explicit metric keys that must remain 0 on uniform zero/constant-background fields. */
  falsePositiveMetricKeys?: readonly string[];
  /** Optional HMAC-SHA256 key to sign the certificate (defaults to deterministic SHA-256 seal). */
  signingKey?: string;
  /** Optional sandbox limits forwarded to JS or WASM sandbox execution. */
  sandboxLimits?: WasmSandboxLimits & Omit<SandboxExecutionOptions, 'params' | 'manifest'>;
}

export interface SyntheticPhantomSuite {
  readonly dtype: RawPlaneDType;
  readonly blankZero: RawPlaneView;
  readonly constantBackground: RawPlaneView;
  readonly noisy: RawPlaneView;
  readonly saturated: RawPlaneView;
  readonly tiny: RawPlaneView;
  readonly sparseCircular: RawPlaneView;
  readonly denseCircularCalLow: RawPlaneView;
  readonly denseCircularCalHigh: RawPlaneView;
}

function isWasmPluginBundle(input: VerifiablePluginInput): input is WasmPluginBundle {
  return (
    typeof input === 'object' &&
    input !== null &&
    'wasmBytes' in input &&
    'manifest' in input &&
    (input.wasmBytes instanceof Uint8Array || input.wasmBytes instanceof ArrayBuffer)
  );
}

function isPluginDefinition(input: VerifiablePluginInput): input is PixelogyPluginDefinition {
  return (
    typeof input === 'object' &&
    input !== null &&
    'manifest' in input &&
    'execute' in input &&
    typeof (input as PixelogyPluginDefinition).execute === 'function'
  );
}

function isPluginSourceBundle(input: VerifiablePluginInput): input is PluginSourceBundle {
  return (
    typeof input === 'object' &&
    input !== null &&
    'source' in input &&
    typeof (input as PluginSourceBundle).source === 'string'
  );
}

/**
 * Deterministic canonical JSON serialization with recursively sorted object keys.
 */
function canonicalJsonStringify(value: unknown): string {
  if (value === null) return 'null';
  const t = typeof value;
  if (t === 'boolean' || t === 'string') {
    return JSON.stringify(value);
  }
  if (t === 'number') {
    if (!Number.isFinite(value as number)) {
      return JSON.stringify(String(value));
    }
    return Object.is(value, -0) ? '0' : JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    return '[' + value.map((item) => canonicalJsonStringify(item)).join(',') + ']';
  }
  if (t === 'object') {
    const obj = value as Record<string, unknown>;
    const keys = Object.keys(obj)
      .filter((k) => obj[k] !== undefined)
      .sort();
    return (
      '{' +
      keys.map((k) => `${JSON.stringify(k)}:${canonicalJsonStringify(obj[k])}`).join(',') +
      '}'
    );
  }
  return 'null';
}

async function sha256HexUtf8(text: string): Promise<string> {
  const bytes = new TextEncoder().encode(text);
  const digest = await globalThis.crypto.subtle.digest('SHA-256', bytes.buffer as ArrayBuffer);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

async function hmacSha256HexUtf8(key: string, text: string): Promise<string> {
  const enc = new TextEncoder();
  const keyBytes = enc.encode(key);
  const dataBytes = enc.encode(text);
  const cryptoKey = await globalThis.crypto.subtle.importKey(
    'raw',
    keyBytes.buffer as ArrayBuffer,
    { name: 'HMAC', hash: 'SHA-256' },
    false,
    ['sign'],
  );
  const sig = await globalThis.crypto.subtle.sign('HMAC', cryptoKey, dataBytes.buffer as ArrayBuffer);
  return Array.from(new Uint8Array(sig))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

async function computeCertificateSignature(
  unsignedCert: Omit<PluginVerificationCertificate, 'signature'>,
  signingKey?: string,
): Promise<string> {
  const payload = canonicalJsonStringify(unsignedCert);
  if (signingKey !== undefined && signingKey.length > 0) {
    const mac = await hmacSha256HexUtf8(signingKey, payload);
    return `hmac-sha256:${mac}`;
  }
  const digest = await sha256HexUtf8(payload);
  return `sha256:${digest}`;
}

function constantTimeEquals(a: string, b: string): boolean {
  if (a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i++) {
    diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
  }
  return diff === 0;
}

/**
 * Re-computes and validates the tamper-evident signature on a `PluginVerificationCertificate`.
 */
export async function verifyPluginCertificateSignature(
  certificate: PluginVerificationCertificate,
  signingKey?: string,
): Promise<boolean> {
  const parsed = PluginVerificationCertificateSchema.safeParse(certificate);
  if (!parsed.success) return false;
  const { signature, ...unsigned } = parsed.data;
  if (signature.startsWith('hmac-sha256:') && (!signingKey || signingKey.length === 0)) {
    return false;
  }
  const expected = await computeCertificateSignature(unsigned, signingKey);
  return constantTimeEquals(signature, expected);
}

async function computePluginInputSha256(pluginOrWasm: VerifiablePluginInput): Promise<string> {
  if (isWasmPluginBundle(pluginOrWasm)) {
    return computeWasmSha256(pluginOrWasm.wasmBytes);
  }
  if (typeof pluginOrWasm === 'string') {
    return sha256HexUtf8(pluginOrWasm);
  }
  if (isPluginSourceBundle(pluginOrWasm)) {
    return sha256HexUtf8(
      canonicalJsonStringify({
        manifest: pluginOrWasm.manifest ?? null,
        source: pluginOrWasm.source,
      }),
    );
  }
  return sha256HexUtf8(
    canonicalJsonStringify({
      manifest: pluginOrWasm.manifest,
      execute: pluginOrWasm.execute.toString(),
    }),
  );
}

/**
 * Deterministic Mulberry32 PRNG (zero Math.random() nondeterminism).
 */
function createMulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function getDtypeScales(dtype: RawPlaneDType): {
  saturated: number;
  constantBg: number;
  noiseBaseline: number;
  noiseSpan: number;
  sparseAmp: number;
  denseAmp: number;
  bgBase: number;
} {
  switch (dtype) {
    case 'uint8':
      return {
        saturated: 255,
        constantBg: 40,
        noiseBaseline: 30,
        noiseSpan: 40,
        sparseAmp: 100,
        denseAmp: 200,
        bgBase: 10,
      };
    case 'int16':
      return {
        saturated: 32_767,
        constantBg: 100,
        noiseBaseline: 100,
        noiseSpan: 80,
        sparseAmp: 600,
        denseAmp: 1200,
        bgBase: 20,
      };
    case 'uint16':
    case 'uint32':
    case 'int32':
    case 'float32':
    case 'float64':
      return {
        saturated: 65_535,
        constantBg: 100,
        noiseBaseline: 100,
        noiseSpan: 80,
        sparseAmp: 600,
        denseAmp: 1200,
        bgBase: 20,
      };
  }
}

function clampToDtype(dtype: RawPlaneDType, value: number): number {
  switch (dtype) {
    case 'uint8':
      return Math.max(0, Math.min(255, Math.round(value)));
    case 'uint16':
      return Math.max(0, Math.min(65_535, Math.round(value)));
    case 'uint32':
      return Math.max(0, Math.min(4_294_967_295, Math.round(value)));
    case 'int16':
      return Math.max(-32_768, Math.min(32_767, Math.round(value)));
    case 'int32':
      return Math.max(-2_147_483_648, Math.min(2_147_483_647, Math.round(value)));
    case 'float32':
    case 'float64':
      return value;
  }
}

function buildPlane(
  width: number,
  height: number,
  dtype: RawPlaneDType,
  pixelSizeUm: number,
  fill: (x: number, y: number, idx: number) => number,
  channelName = 'PHANTOM',
): RawPlaneView {
  const values = new Array<number>(width * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      values[idx] = clampToDtype(dtype, fill(x, y, idx));
    }
  }
  const data = createTypedArrayForDType(dtype, values);
  return {
    width,
    height,
    dtype,
    bitDepth: DTYPE_DEFAULT_BIT_DEPTH[dtype],
    pixelSizeUm,
    channelName,
    metadata: { syntheticPhantom: true },
    data,
    get(x: number, y: number): number {
      if (x < 0 || y < 0 || x >= width || y >= height) return Number.NaN;
      const v = data[y * width + x];
      return v === undefined ? Number.NaN : v;
    },
  };
}

function choosePreferredDtype(
  manifest: PixelogyPluginManifest | undefined,
  override?: RawPlaneDType,
): RawPlaneDType {
  if (override !== undefined) return override;
  const preferredOrder: readonly RawPlaneDType[] = [
    'float32',
    'float64',
    'uint16',
    'uint8',
    'uint32',
    'int32',
    'int16',
  ];
  if (!manifest) return 'float32';
  for (const dt of preferredOrder) {
    if (manifest.inputContract.dtypes.includes(dt)) {
      return dt;
    }
  }
  return manifest.inputContract.dtypes[0] ?? 'float32';
}

function clampDim(target: number, minDim: number, maxDim?: number): number {
  let d = Math.max(minDim, target);
  if (maxDim !== undefined) {
    d = Math.min(maxDim, d);
  }
  return d;
}

/**
 * Generates the deterministic synthetic phantom battery used by `verifyPluginOnPhantoms`.
 */
export function createSyntheticPhantomPlanes(opts: {
  dtype?: RawPlaneDType;
  size?: number;
  minWidth?: number;
  minHeight?: number;
  maxWidth?: number;
  maxHeight?: number;
  calibrationLowUmPerPx?: number;
  calibrationHighUmPerPx?: number;
} = {}): SyntheticPhantomSuite {
  const dtype = opts.dtype ?? 'float32';
  const minW = opts.minWidth ?? 4;
  const minH = opts.minHeight ?? 4;
  const width = clampDim(opts.size ?? 48, minW, opts.maxWidth);
  const height = clampDim(opts.size ?? 48, minH, opts.maxHeight);
  const tinyW = clampDim(minW, minW, opts.maxWidth);
  const tinyH = clampDim(minH, minH, opts.maxHeight);
  const calLow = opts.calibrationLowUmPerPx ?? 0.5;
  const calHigh = opts.calibrationHighUmPerPx ?? 1.0;

  const scales = getDtypeScales(dtype);

  const blankZero = buildPlane(width, height, dtype, calLow, () => 0, 'BLANK_ZERO');
  const constantBackground = buildPlane(
    width,
    height,
    dtype,
    calLow,
    () => scales.constantBg,
    'CONSTANT_BG',
  );

  const rng = createMulberry32(0x50495845); // "PIXE" fixed seed
  const noisy = buildPlane(
    width,
    height,
    dtype,
    calLow,
    () => scales.noiseBaseline + (rng() - 0.5) * scales.noiseSpan,
    'NOISY',
  );

  const saturated = buildPlane(width, height, dtype, calLow, () => scales.saturated, 'SATURATED');
  const tiny = buildPlane(
    tinyW,
    tinyH,
    dtype,
    calLow,
    (x, y) => scales.bgBase + ((x + y) % 5) * (scales.sparseAmp / 10),
    'TINY_EDGE',
  );

  // Symmetric synthetic circular phantoms:
  // Sparse: 1 crisp Gaussian-edged circular disk at center (cx, cy).
  // Dense:  1 larger & brighter central circular disk + 4 symmetric quadrant disks (5 circles total).
  const cx = (width - 1) / 2;
  const cy = (height - 1) / 2;
  const minSide = Math.min(width, height);
  const sparseRadius = Math.max(1.5, minSide * 0.08);
  const denseCenterRadius = Math.max(3, minSide * 0.16);
  const satelliteRadius = Math.max(2, minSide * 0.09);
  const satOffsetX = width * 0.28;
  const satOffsetY = height * 0.28;

  const diskProfile = (dx: number, dy: number, radius: number, amp: number): number => {
    const r = Math.hypot(dx, dy);
    if (r <= radius * 0.5) return amp;
    const sigma = Math.max(0.75, radius * 0.55);
    const excess = r - radius * 0.5;
    return amp * Math.exp(-(excess * excess) / (2 * sigma * sigma));
  };

  const sparseCircular = buildPlane(
    width,
    height,
    dtype,
    calLow,
    (x, y) => scales.bgBase + diskProfile(x - cx, y - cy, sparseRadius, scales.sparseAmp),
    'SPARSE_CIRCULAR',
  );

  const denseFill = (x: number, y: number): number => {
    let val = scales.bgBase;
    val += diskProfile(x - cx, y - cy, denseCenterRadius, scales.denseAmp);
    val += diskProfile(x - (cx - satOffsetX), y - (cy - satOffsetY), satelliteRadius, scales.denseAmp * 0.85);
    val += diskProfile(x - (cx + satOffsetX), y - (cy - satOffsetY), satelliteRadius, scales.denseAmp * 0.85);
    val += diskProfile(x - (cx - satOffsetX), y - (cy + satOffsetY), satelliteRadius, scales.denseAmp * 0.85);
    val += diskProfile(x - (cx + satOffsetX), y - (cy + satOffsetY), satelliteRadius, scales.denseAmp * 0.85);
    return val;
  };

  const denseCircularCalLow = buildPlane(width, height, dtype, calLow, denseFill, 'DENSE_CAL_LOW');
  const denseCircularCalHigh = buildPlane(
    width,
    height,
    dtype,
    calHigh,
    denseFill,
    'DENSE_CAL_HIGH',
  );

  return {
    dtype,
    blankZero,
    constantBackground,
    noisy,
    saturated,
    tiny,
    sparseCircular,
    denseCircularCalLow,
    denseCircularCalHigh,
  };
}

function collectNonFinitePaths(value: unknown, prefix = '', out: string[] = []): string[] {
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) {
      out.push(`${prefix || '<root>'}=${String(value)}`);
    }
    return out;
  }
  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i++) {
      collectNonFinitePaths(value[i], `${prefix}[${i}]`, out);
    }
    return out;
  }
  if (value !== null && typeof value === 'object') {
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      collectNonFinitePaths(v, prefix ? `${prefix}.${k}` : k, out);
    }
  }
  return out;
}

const STRUCTURAL_COUNT_KEY_RE =
  /^(?:samples?|num_?rings?|ring_?count|pixel_?count|total_?pixels?|bin_?count|width|height|channels?|channel_?count|z_?slices?|frames?)$/i;

const DETECTION_COUNT_KEY_RE =
  /(?:(?:^|_)(?:count|counts|detected|detections|objects?|spots?|cells?|nuclei|foci|peaks?|lesions?|puncta|rois?|positives?|blobs?|features?|hits?|signal_?pixels?|foreground_?pixels?)(?:$|_)|(?:Count|Counts|Detected|Detections|Objects?|Spots?|Cells?|Nuclei|Foci|Peaks?|Lesions?|Puncta|Rois?|Positives?|Blobs?|Features?|Hits?|SignalPixels|ForegroundPixels)$)/;

const ZERO_ON_UNIFORM_KEY_RE =
  /(?:contrast|gradient|sd|std|stddev|variance|excess|snr|signal_?fraction|positive_?fraction|foreground_?fraction|area_?fraction|signal_?area|positive_?area|equiv_?radius|fwhm|half_?max)/i;

const ZERO_ON_ALL_ZERO_KEY_RE =
  /(?:intensity|mean|sum|total|integrated|area|signal|flux|mass|luminance|brightness|amplitude|energy|peak_?(?:intensity|mean|value|signal|amp|amplitude|height))/i;

const GEOMETRIC_LOCATION_KEY_RE =
  /(?:ring_?radius|distance|index|idx|coord|position|center|centroid)/i;

const DETECTION_TABLE_ID_RE =
  /(?:detect|object|spot|cell|nuclei|foci|roi|feature|blob|puncta|hit|lesion|positive)/i;

const NON_EXTENSIVE_POSITION_OR_CONFIG_RE =
  /(?:center|centroid|index|idx|ratio|decay|distance|line_?length|samples?|num_?rings?|max_?radius|baseline|min_?intensity|background|width|height|pixel_?count|total_?pixels?|x$|y$)/i;

const EXTENSIVE_SIGNAL_METRIC_RE =
  /(?:count|objects?|spots?|cells?|nuclei|foci|peaks?|blobs?|features?|signal|foreground|area|sum|total|integrated|mean|peak|intensity|excess|flux|mass|fraction|density|contrast|gradient|fwhm|half_?max|radius|score|energy)/i;

type CalibrationDimension = 'area_um2' | 'inv_area_um2' | 'inv_length_um' | 'length_um' | 'invariant';

function classifyCalibrationDimension(key: string): CalibrationDimension {
  if (/(?:per_?um2|per_?sq_?um|\/um2|\/um\^2)$/i.test(key) || /PerUm2$/i.test(key)) {
    return 'inv_area_um2';
  }
  if (/(?:per_?um|\/um)$/i.test(key) || /PerUm$/i.test(key)) {
    return 'inv_length_um';
  }
  if (/(?:_?um2|_?sq_?um|area_?um)$/i.test(key) || /(?:Um2|SqUm|AreaUm)$/i.test(key)) {
    return 'area_um2';
  }
  if (/(?:_um|microns?|micrometers?)$/i.test(key) || /Um$/.test(key)) {
    return 'length_um';
  }
  return 'invariant';
}

function approxEqual(actual: number, expected: number, relTol = 0.02, absTol = 1e-4): boolean {
  return Math.abs(actual - expected) <= absTol + relTol * Math.abs(expected);
}

function serializePurePluginOutput(result: PluginResult): string {
  return canonicalJsonStringify({
    metrics: result.metrics,
    tables: result.tables,
    overlays: result.overlays,
    warnings: result.warnings,
  });
}

function formatError(err: unknown): string {
  if (err instanceof Error) {
    return `${err.name}: ${err.message}`;
  }
  return String(err);
}

/**
 * Automated 5-Check Phantom Self-Verification & AI-Assay Certification Harness.
 *
 * Stress-tests custom JS or WASM assays before allowing registration into `QuantDag`:
 * 1. Zero-NaN / Zero-Inf Finite Guard across blank, noisy, saturated, and tiny edge-case planes.
 * 2. Blank-Field Zero-False-Positive Guard on uniform zero and constant-background phantoms.
 * 3. Raw Buffer Immutability (`Display != Quant`) Guard verifying SHA-256 pre==post and rejecting mutation attempts.
 * 4. Determinism (0-Bit Drift) Guard requiring byte-identical serialized `PluginOutput` across repeat runs.
 * 5. Monotonicity / Scale-Calibration Sanity Check comparing sparse vs dense circular phantoms and `umPerPx` scaling.
 *
 * Emits a signed `PluginVerificationCertificate { passed, pluginSha256, checks, certifiedForQuantDag }`.
 */
export async function verifyPluginOnPhantoms(
  pluginOrWasm: VerifiablePluginInput,
  params: Record<string, unknown> = {},
  options: PhantomVerificationOptions = {},
): Promise<PluginVerificationCertificate> {
  const pluginSha256 = await computePluginInputSha256(pluginOrWasm);
  const runtimeKind: PluginVerificationCertificate['runtimeKind'] = isWasmPluginBundle(pluginOrWasm)
    ? 'wasm-sandbox'
    : isPluginDefinition(pluginOrWasm)
      ? 'in-process-builtin'
      : 'node-worker-vm';

  const calLow = options.calibrationLowUmPerPx ?? 0.5;
  const calHigh = options.calibrationHighUmPerPx ?? 1.0;
  if (!Number.isFinite(calLow) || calLow <= 0 || !Number.isFinite(calHigh) || calHigh <= calLow) {
    throw new Error('calibrationHighUmPerPx must be a finite number strictly greater than calibrationLowUmPerPx > 0');
  }

  // Resolve known manifest (if provided externally or on definition/WASM bundle)
  let knownManifest: PixelogyPluginManifest | undefined;
  let manifestError: string | undefined;

  if (isWasmPluginBundle(pluginOrWasm)) {
    try {
      knownManifest = assertValidPluginManifest(pluginOrWasm.manifest);
    } catch (err) {
      manifestError = formatError(err);
    }
  } else if (isPluginDefinition(pluginOrWasm)) {
    try {
      knownManifest = assertValidPluginManifest(pluginOrWasm.manifest);
    } catch (err) {
      manifestError = formatError(err);
    }
  } else if (isPluginSourceBundle(pluginOrWasm) && pluginOrWasm.manifest !== undefined) {
    try {
      knownManifest = assertValidPluginManifest(pluginOrWasm.manifest);
    } catch (err) {
      manifestError = formatError(err);
    }
  }

  const dtype = choosePreferredDtype(knownManifest, options.dtype);
  const phantoms = createSyntheticPhantomPlanes({
    dtype,
    size: options.phantomSize ?? 48,
    minWidth: knownManifest?.inputContract.minWidth ?? 4,
    minHeight: knownManifest?.inputContract.minHeight ?? 4,
    maxWidth: knownManifest?.inputContract.maxWidth,
    maxHeight: knownManifest?.inputContract.maxHeight,
    calibrationLowUmPerPx: calLow,
    calibrationHighUmPerPx: calHigh,
  });

  let observedPluginId = knownManifest?.id;
  let observedPluginVersion = knownManifest?.version;

  const invoke = async (plane: RawPlaneView, overrideParams?: Record<string, unknown>): Promise<PluginResult> => {
    const effectiveParams = overrideParams ?? params;
    let res: PluginResult;
    if (isWasmPluginBundle(pluginOrWasm)) {
      res = await executeWasmPlugin(
        pluginOrWasm.wasmBytes,
        pluginOrWasm.manifest,
        plane,
        effectiveParams,
        { ...pluginOrWasm.limits, ...options.sandboxLimits },
      );
    } else {
      res = await runSandboxedPlugin(pluginOrWasm, plane, effectiveParams, options.sandboxLimits);
    }
    observedPluginId ??= res.provenance.pluginId;
    observedPluginVersion ??= res.provenance.pluginVersion;
    return res;
  };

  // Early fail-safe if manifest itself is invalid (e.g., GPL license or forbidden permissions)
  if (manifestError !== undefined) {
    const checks: PhantomCheckResult[] = [
      {
        id: 'finite-guard',
        name: 'Zero-NaN / Zero-Inf Finite Guard',
        passed: false,
        details: `Manifest validation failed before execution: ${manifestError}`,
      },
      {
        id: 'blank-field-zero-fp',
        name: 'Blank-Field Zero-False-Positive Guard',
        passed: false,
        details: `Skipped due to manifest validation failure: ${manifestError}`,
      },
      {
        id: 'raw-buffer-immutability',
        name: 'Raw Buffer Immutability (Display != Quant) Guard',
        passed: false,
        details: `Skipped due to manifest validation failure: ${manifestError}`,
      },
      {
        id: 'determinism-zero-drift',
        name: 'Determinism (0-Bit Drift) Guard',
        passed: false,
        details: `Skipped due to manifest validation failure: ${manifestError}`,
      },
      {
        id: 'monotonicity-and-scale-calibration',
        name: 'Monotonicity & Scale-Calibration Sanity Check',
        passed: false,
        details: `Skipped due to manifest validation failure: ${manifestError}`,
      },
    ];
    const unsignedCert = {
      schemaVersion: PHANTOM_CERTIFICATE_SCHEMA_VERSION,
      passed: false,
      certifiedForQuantDag: false,
      pluginSha256,
      runtimeKind,
      verifiedAt: new Date().toISOString(),
      params: { ...params },
      checks,
    };
    const signature = await computeCertificateSignature(unsignedCert, options.signingKey);
    return PluginVerificationCertificateSchema.parse({ ...unsignedCert, signature });
  }

  // -------------------------------------------------------------------------
  // Check 1: Zero-NaN / Zero-Inf Finite Guard across blank, noisy, saturated, tiny
  // -------------------------------------------------------------------------
  let blankZeroResult: PluginResult | undefined;
  const check1Failures: string[] = [];
  const check1Planes: ReadonlyArray<readonly [string, RawPlaneView]> = [
    ['blankZero', phantoms.blankZero],
    ['noisy', phantoms.noisy],
    ['saturated', phantoms.saturated],
    ['tiny', phantoms.tiny],
  ];

  for (const [label, plane] of check1Planes) {
    try {
      const res = await invoke(plane);
      if (label === 'blankZero') {
        blankZeroResult = res;
      }
      const badPaths = collectNonFinitePaths({
        metrics: res.metrics,
        tables: res.tables,
        overlays: res.overlays,
      });
      if (badPaths.length > 0) {
        check1Failures.push(`${label}: non-finite values detected [${badPaths.join(', ')}]`);
      }
    } catch (err) {
      check1Failures.push(`${label}: ${formatError(err)}`);
    }
  }

  const check1: PhantomCheckResult = {
    id: 'finite-guard',
    name: 'Zero-NaN / Zero-Inf Finite Guard',
    passed: check1Failures.length === 0,
    details:
      check1Failures.length === 0
        ? `All 4 edge-case phantoms (blank, noisy, saturated, tiny ${phantoms.tiny.width}x${phantoms.tiny.height}) produced strictly finite outputs.`
        : `Finite guard failed: ${check1Failures.join(' | ')}`,
    diagnostics: {
      dtype,
      testedPlanes: check1Planes.map(([label, p]) => `${label}(${p.width}x${p.height})`),
      failures: check1Failures,
    },
  };

  // -------------------------------------------------------------------------
  // Check 2: Blank-Field Zero-False-Positive Guard (uniform zero & constant background)
  // -------------------------------------------------------------------------
  const check2Failures: string[] = [];
  let constantBgResult: PluginResult | undefined;
  try {
    blankZeroResult ??= await invoke(phantoms.blankZero);
  } catch (err) {
    check2Failures.push(`blankZero execution failed: ${formatError(err)}`);
  }
  try {
    constantBgResult = await invoke(phantoms.constantBackground);
  } catch (err) {
    check2Failures.push(`constantBackground execution failed: ${formatError(err)}`);
  }

  const explicitFpKeys = new Set(options.falsePositiveMetricKeys ?? []);

  const auditBlankResult = (res: PluginResult, isAllZero: boolean, label: string): void => {
    for (const [key, val] of Object.entries(res.metrics)) {
      if (typeof val !== 'number') continue;
      if (!Number.isFinite(val)) {
        check2Failures.push(`${label}.metrics.${key} is non-finite (${val})`);
        continue;
      }

      if (explicitFpKeys.has(key) && Math.abs(val) > 1e-6) {
        check2Failures.push(`${label}.metrics.${key}=${val} (expected 0 on uniform field)`);
        continue;
      }

      if (!STRUCTURAL_COUNT_KEY_RE.test(key) && DETECTION_COUNT_KEY_RE.test(key)) {
        if (val > 0) {
          check2Failures.push(
            `${label}.metrics.${key}=${val} (false-positive detection on uniform field)`,
          );
        }
        continue;
      }

      if (ZERO_ON_UNIFORM_KEY_RE.test(key) && Math.abs(val) > 1e-6) {
        check2Failures.push(
          `${label}.metrics.${key}=${val} (expected ~0 signal/contrast/variance on uniform field)`,
        );
        continue;
      }

      if (
        isAllZero &&
        !GEOMETRIC_LOCATION_KEY_RE.test(key) &&
        ZERO_ON_ALL_ZERO_KEY_RE.test(key) &&
        Math.abs(val) > 1e-6
      ) {
        check2Failures.push(
          `${label}.metrics.${key}=${val} (expected 0 intensity/signal on all-zero blank plane)`,
        );
      }
    }

    for (const table of res.tables) {
      if (DETECTION_TABLE_ID_RE.test(table.id) && table.rows.length > 0) {
        check2Failures.push(
          `${label}.tables[${table.id}] reported ${table.rows.length} false-positive rows on uniform field`,
        );
      }
    }
  };

  if (blankZeroResult) {
    auditBlankResult(blankZeroResult, true, 'blankZero');
  }
  if (constantBgResult) {
    auditBlankResult(constantBgResult, false, 'constantBackground');
  }

  const check2: PhantomCheckResult = {
    id: 'blank-field-zero-fp',
    name: 'Blank-Field Zero-False-Positive Guard',
    passed: check2Failures.length === 0,
    details:
      check2Failures.length === 0
        ? 'Zero false-positive detections or spurious signal on uniform zero and constant-background phantoms.'
        : `False positives detected on blank/uniform phantoms: ${check2Failures.join(' | ')}`,
    diagnostics: {
      failures: check2Failures,
    },
  };

  // -------------------------------------------------------------------------
  // Check 3: Raw Buffer Immutability (Display != Quant) Guard
  // -------------------------------------------------------------------------
  const check3Failures: string[] = [];
  let immPreSha = '';
  let immPostSha = '';
  let localMutationAttempted = false;

  try {
    const immPlane = phantoms.sparseCircular;
    const rawView = new Uint8Array(
      immPlane.data.buffer,
      immPlane.data.byteOffset,
      immPlane.data.byteLength,
    );
    const snapshot = new Uint8Array(rawView.byteLength);
    snapshot.set(rawView);

    immPreSha = await computeRawPlaneSha256Async(immPlane);
    const immResult = await invoke(immPlane);
    immPostSha = await computeRawPlaneSha256Async(immPlane);

    if (immPreSha !== immPostSha) {
      check3Failures.push(`Host raw pixel buffer SHA-256 changed (${immPreSha} -> ${immPostSha})`);
    }
    for (let i = 0; i < snapshot.byteLength; i++) {
      if (rawView[i] !== snapshot[i]) {
        check3Failures.push(`Host raw pixel byte offset ${i} mutated (${snapshot[i]} -> ${rawView[i]})`);
        break;
      }
    }
    if (immResult.provenance.inputSha256 !== immPreSha) {
      check3Failures.push(
        `Provenance inputSha256 (${immResult.provenance.inputSha256}) does not match raw plane SHA-256 (${immPreSha})`,
      );
    }
    if (immResult.provenance.inputUnmodified !== true) {
      check3Failures.push('Provenance inputUnmodified is not true');
    }
    if (immResult.warnings.includes(LOCAL_COPY_MUTATED_WARNING)) {
      localMutationAttempted = true;
      check3Failures.push(
        'Plugin attempted to mutate its raw pixel buffer copy (Display != Quant violation rejected)',
      );
    }
  } catch (err) {
    check3Failures.push(`Immutability check execution failed: ${formatError(err)}`);
  }

  const check3: PhantomCheckResult = {
    id: 'raw-buffer-immutability',
    name: 'Raw Buffer Immutability (Display != Quant) Guard',
    passed: check3Failures.length === 0,
    details:
      check3Failures.length === 0
        ? `Raw input SHA-256 (${immPreSha.slice(0, 16)}...) verified identical before & after with zero mutation attempts.`
        : `Immutability violation: ${check3Failures.join(' | ')}`,
    diagnostics: {
      preSha256: immPreSha,
      postSha256: immPostSha,
      localMutationAttempted,
      failures: check3Failures,
    },
  };

  // -------------------------------------------------------------------------
  // Check 4: Determinism (0-Bit Drift) Guard
  // -------------------------------------------------------------------------
  const check4Failures: string[] = [];
  let run1Sha = '';
  let run2Sha = '';
  let denseCalLowResult: PluginResult | undefined;

  try {
    const run1 = await invoke(phantoms.denseCircularCalLow);
    const run2 = await invoke(phantoms.denseCircularCalLow);
    denseCalLowResult = run1;

    const s1 = serializePurePluginOutput(run1);
    const s2 = serializePurePluginOutput(run2);
    run1Sha = await sha256HexUtf8(s1);
    run2Sha = await sha256HexUtf8(s2);

    if (s1 !== s2 || run1Sha !== run2Sha) {
      const differingMetrics: string[] = [];
      const allKeys = new Set([...Object.keys(run1.metrics), ...Object.keys(run2.metrics)]);
      for (const k of allKeys) {
        if (canonicalJsonStringify(run1.metrics[k]) !== canonicalJsonStringify(run2.metrics[k])) {
          differingMetrics.push(
            `${k}: ${String(run1.metrics[k])} !== ${String(run2.metrics[k])}`,
          );
        }
      }
      check4Failures.push(
        differingMetrics.length > 0
          ? `Non-deterministic metrics across identical runs [${differingMetrics.join(', ')}]`
          : `Serialized PluginOutput differed across identical runs (${run1Sha.slice(0, 12)} !== ${run2Sha.slice(0, 12)})`,
      );
    }
  } catch (err) {
    check4Failures.push(`Determinism check execution failed: ${formatError(err)}`);
  }

  const check4: PhantomCheckResult = {
    id: 'determinism-zero-drift',
    name: 'Determinism (0-Bit Drift) Guard',
    passed: check4Failures.length === 0,
    details:
      check4Failures.length === 0
        ? `Repeat runs produced byte-identical PluginOutput (SHA-256 ${run1Sha.slice(0, 16)}..., 0-bit drift).`
        : `Determinism guard failed: ${check4Failures.join(' | ')}`,
    diagnostics: {
      run1OutputSha256: run1Sha,
      run2OutputSha256: run2Sha,
      failures: check4Failures,
    },
  };

  // -------------------------------------------------------------------------
  // Check 5: Monotonicity (Sparse vs Dense Circular Phantoms) & Scale Calibration (umPerPx)
  // -------------------------------------------------------------------------
  const check5Failures: string[] = [];
  const monotonicIncreasedKeys: string[] = [];
  const calibratedMetricsVerified: string[] = [];

  try {
    const sparseRes = await invoke(phantoms.sparseCircular);
    const denseLowRes = denseCalLowResult ?? (await invoke(phantoms.denseCircularCalLow));
    const denseHighRes = await invoke(phantoms.denseCircularCalHigh);

    // 5A. Monotonicity on Sparse (1 circle) vs Dense (5 circles, brighter & larger)
    if (options.monotonicityMetricKey !== undefined) {
      const key = options.monotonicityMetricKey;
      const sv = sparseRes.metrics[key];
      const dv = denseLowRes.metrics[key];
      if (typeof sv !== 'number' || typeof dv !== 'number') {
        check5Failures.push(
          `Requested monotonicityMetricKey "${key}" did not yield numeric values (sparse=${String(sv)}, dense=${String(dv)})`,
        );
      } else if (!(dv > sv)) {
        check5Failures.push(
          `Monotonicity violation on "${key}": dense (${dv}) is not strictly greater than sparse (${sv})`,
        );
      } else {
        monotonicIncreasedKeys.push(`${key}: ${sv} -> ${dv}`);
      }
    } else {
      const sharedNumericKeys = Object.keys(sparseRes.metrics).filter(
        (k) =>
          typeof sparseRes.metrics[k] === 'number' && typeof denseLowRes.metrics[k] === 'number',
      );

      const extensiveKeys = sharedNumericKeys.filter(
        (k) => !NON_EXTENSIVE_POSITION_OR_CONFIG_RE.test(k) && EXTENSIVE_SIGNAL_METRIC_RE.test(k),
      );
      const candidateKeys =
        extensiveKeys.length > 0
          ? extensiveKeys
          : sharedNumericKeys.filter((k) => !NON_EXTENSIVE_POSITION_OR_CONFIG_RE.test(k));

      let strictlyIncreased = 0;
      const invertedKeys: string[] = [];

      for (const k of candidateKeys) {
        const sv = sparseRes.metrics[k] as number;
        const dv = denseLowRes.metrics[k] as number;
        if (dv > sv + 1e-9) {
          strictlyIncreased += 1;
          monotonicIncreasedKeys.push(`${k}: ${sv} -> ${dv}`);
        } else if (dv < sv - 1e-6) {
          invertedKeys.push(`${k}: ${sv} -> ${dv}`);
        }
      }

      if (invertedKeys.length > 0) {
        check5Failures.push(
          `Monotonicity inversion on sparse->dense circular phantoms [${invertedKeys.join(', ')}]`,
        );
      }
      if (strictlyIncreased === 0) {
        check5Failures.push(
          'No signal/count/intensity/size metric increased from sparse (1-circle) to dense (5-circle) synthetic phantom',
        );
      }
    }

    // 5B. Physical Calibration Scaling (calLow -> calHigh um/px)
    const scaleRatio = calHigh / calLow;
    const calSharedKeys = Object.keys(denseLowRes.metrics).filter(
      (k) =>
        typeof denseLowRes.metrics[k] === 'number' && typeof denseHighRes.metrics[k] === 'number',
    );

    for (const k of calSharedKeys) {
      const vLow = denseLowRes.metrics[k] as number;
      const vHigh = denseHighRes.metrics[k] as number;
      const dim = classifyCalibrationDimension(k);

      if (dim === 'invariant') {
        if (!approxEqual(vHigh, vLow, 1e-5, 1e-6)) {
          check5Failures.push(
            `Scale-calibration corruption on pixel/intensity metric "${k}": ${vLow} (${calLow} um/px) -> ${vHigh} (${calHigh} um/px), expected invariant`,
          );
        }
        continue;
      }

      if (Math.abs(vLow) <= 1e-12 && Math.abs(vHigh) <= 1e-12) {
        continue;
      }

      let expectedFactor: number;
      let dimLabel: string;
      if (dim === 'length_um') {
        expectedFactor = scaleRatio;
        dimLabel = `${scaleRatio}x linear`;
      } else if (dim === 'area_um2') {
        expectedFactor = scaleRatio * scaleRatio;
        dimLabel = `${scaleRatio * scaleRatio}x areal`;
      } else if (dim === 'inv_length_um') {
        expectedFactor = 1 / scaleRatio;
        dimLabel = `${(1 / scaleRatio).toFixed(4)}x inverse-linear`;
      } else {
        expectedFactor = 1 / (scaleRatio * scaleRatio);
        dimLabel = `${(1 / (scaleRatio * scaleRatio)).toFixed(4)}x inverse-areal`;
      }

      const expectedHigh = vLow * expectedFactor;
      if (!approxEqual(vHigh, expectedHigh, 0.02, 1e-4)) {
        check5Failures.push(
          `Physical calibration scaling error on "${k}" (${dimLabel}): got ${vHigh} at ${calHigh} um/px, expected ~${expectedHigh.toFixed(6)} from ${vLow} at ${calLow} um/px`,
        );
      } else {
        calibratedMetricsVerified.push(`${k}(${dim}): ${vLow} -> ${vHigh}`);
      }
    }

    if (
      knownManifest?.inputContract.requiresCalibration === true &&
      calibratedMetricsVerified.length === 0
    ) {
      check5Failures.push(
        'Manifest declares requiresCalibration=true, but no physical-unit metric scaled with pixelSizeUm',
      );
    }
  } catch (err) {
    check5Failures.push(`Monotonicity/calibration check execution failed: ${formatError(err)}`);
  }

  const check5: PhantomCheckResult = {
    id: 'monotonicity-and-scale-calibration',
    name: 'Monotonicity & Scale-Calibration Sanity Check',
    passed: check5Failures.length === 0,
    details:
      check5Failures.length === 0
        ? `Sparse->dense monotonicity passed (${monotonicIncreasedKeys.length} increasing metric(s)) and physical scale calibration (${calLow} -> ${calHigh} um/px) verified (${calibratedMetricsVerified.length} physical metric(s)).`
        : `Monotonicity/calibration check failed: ${check5Failures.join(' | ')}`,
    diagnostics: {
      monotonicIncreasedKeys,
      calibratedMetricsVerified,
      calibrationLowUmPerPx: calLow,
      calibrationHighUmPerPx: calHigh,
      failures: check5Failures,
    },
  };

  const checks: PhantomCheckResult[] = [check1, check2, check3, check4, check5];
  const passed = checks.every((c) => c.passed);

  const unsignedCert = {
    schemaVersion: PHANTOM_CERTIFICATE_SCHEMA_VERSION,
    passed,
    certifiedForQuantDag: passed,
    pluginSha256,
    ...(observedPluginId !== undefined ? { pluginId: observedPluginId } : {}),
    ...(observedPluginVersion !== undefined ? { pluginVersion: observedPluginVersion } : {}),
    runtimeKind,
    verifiedAt: new Date().toISOString(),
    params: { ...params },
    checks,
  };

  const signature = await computeCertificateSignature(unsignedCert, options.signingKey);

  return PluginVerificationCertificateSchema.parse({
    ...unsignedCert,
    signature,
  });
}
