import { createHash } from 'node:crypto';
import { z } from 'zod';

/**
 * Strict permissive-only SPDX license allowlist for Pixelogy plugins.
 * Rejects copyleft (GPL/LGPL/AGPL) and non-commercial / source-available
 * licenses (CC-BY-NC, Commons Clause, etc.).
 */
export const PERMISSIVE_SPDX_ALLOWLIST = [
  'MIT',
  'Apache-2.0',
  'BSD-2-Clause',
  'BSD-3-Clause',
  'ISC',
  'Unlicense',
  'CC0-1.0',
  '0BSD',
  'Zlib',
] as const;

export type PermissiveSpdxLicense = (typeof PERMISSIVE_SPDX_ALLOWLIST)[number];

export const PermissiveSpdxLicenseSchema = z.enum(PERMISSIVE_SPDX_ALLOWLIST, {
  errorMap: (issue, ctx) => {
    if (issue.code === z.ZodIssueCode.invalid_enum_value) {
      return {
        message:
          `Unsupported or disallowed SPDX license "${String(issue.received)}". ` +
          `Only permissive licenses [${PERMISSIVE_SPDX_ALLOWLIST.join(', ')}] are allowed ` +
          `(GPL/LGPL/AGPL/CC-BY-NC/Commons Clause are rejected).`,
      };
    }
    return { message: ctx.defaultError };
  },
});

/**
 * Structurally read-only plugin permission set.
 * ZERO filesystem, network, subprocess, or raw-pixel-mutation permissions exist.
 */
export const PLUGIN_PERMISSIONS = ['read_raw_plane', 'read_metadata'] as const;

export type PluginPermission = (typeof PLUGIN_PERMISSIONS)[number];

export const PluginPermissionSchema = z.enum(PLUGIN_PERMISSIONS, {
  errorMap: (issue, ctx) => {
    if (issue.code === z.ZodIssueCode.invalid_enum_value) {
      return {
        message:
          `Forbidden or unknown plugin permission "${String(issue.received)}". ` +
          `Only [${PLUGIN_PERMISSIONS.join(', ')}] are permitted (fs, network, and pixel mutation are structurally forbidden).`,
      };
    }
    return { message: ctx.defaultError };
  },
});

export const RAW_PLANE_DTYPES = [
  'uint8',
  'uint16',
  'uint32',
  'int16',
  'int32',
  'float32',
  'float64',
] as const;

export type RawPlaneDType = (typeof RAW_PLANE_DTYPES)[number];

export const RawPlaneDTypeSchema = z.enum(RAW_PLANE_DTYPES);

export type RawPixelTypedArray =
  | Uint8Array
  | Uint16Array
  | Uint32Array
  | Int16Array
  | Int32Array
  | Float32Array
  | Float64Array;

export const DTYPE_DEFAULT_BIT_DEPTH: Record<RawPlaneDType, number> = {
  uint8: 8,
  uint16: 16,
  uint32: 32,
  int16: 16,
  int32: 32,
  float32: 32,
  float64: 64,
};

export function isTypedArrayMatchingDType(
  dtype: RawPlaneDType,
  value: unknown,
): value is RawPixelTypedArray {
  switch (dtype) {
    case 'uint8':
      return value instanceof Uint8Array;
    case 'uint16':
      return value instanceof Uint16Array;
    case 'uint32':
      return value instanceof Uint32Array;
    case 'int16':
      return value instanceof Int16Array;
    case 'int32':
      return value instanceof Int32Array;
    case 'float32':
      return value instanceof Float32Array;
    case 'float64':
      return value instanceof Float64Array;
    default:
      return false;
  }
}

export function createTypedArrayForDType(
  dtype: RawPlaneDType,
  values: ArrayLike<number> | ArrayBufferLike,
): RawPixelTypedArray {
  switch (dtype) {
    case 'uint8':
      return values instanceof ArrayBuffer ? new Uint8Array(values) : new Uint8Array(values as ArrayLike<number>);
    case 'uint16':
      return values instanceof ArrayBuffer ? new Uint16Array(values) : new Uint16Array(values as ArrayLike<number>);
    case 'uint32':
      return values instanceof ArrayBuffer ? new Uint32Array(values) : new Uint32Array(values as ArrayLike<number>);
    case 'int16':
      return values instanceof ArrayBuffer ? new Int16Array(values) : new Int16Array(values as ArrayLike<number>);
    case 'int32':
      return values instanceof ArrayBuffer ? new Int32Array(values) : new Int32Array(values as ArrayLike<number>);
    case 'float32':
      return values instanceof ArrayBuffer ? new Float32Array(values) : new Float32Array(values as ArrayLike<number>);
    case 'float64':
      return values instanceof ArrayBuffer ? new Float64Array(values) : new Float64Array(values as ArrayLike<number>);
  }
}

export function cloneRawPixelTypedArray(
  dtype: RawPlaneDType,
  data: RawPixelTypedArray,
): RawPixelTypedArray {
  const byteCopy = new Uint8Array(data.byteLength);
  byteCopy.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
  return createTypedArrayForDType(dtype, byteCopy.buffer);
}

/**
 * Typed parameter specifications for JSON-serializable plugin manifests.
 */
const BaseParameterSpecSchema = z.object({
  label: z.string().min(1).max(120).optional(),
  description: z.string().min(1).max(500).optional(),
  unit: z.string().min(1).max(32).optional(),
  required: z.boolean().optional(),
});

export const NumberParameterSpecSchema = BaseParameterSpecSchema.extend({
  type: z.literal('number'),
  default: z.number().finite().optional(),
  min: z.number().finite().optional(),
  max: z.number().finite().optional(),
  step: z.number().finite().positive().optional(),
}).strict();

export const IntegerParameterSpecSchema = BaseParameterSpecSchema.extend({
  type: z.literal('integer'),
  default: z.number().int().optional(),
  min: z.number().int().optional(),
  max: z.number().int().optional(),
  step: z.number().int().positive().optional(),
}).strict();

export const BooleanParameterSpecSchema = BaseParameterSpecSchema.extend({
  type: z.literal('boolean'),
  default: z.boolean().optional(),
}).strict();

export const StringParameterSpecSchema = BaseParameterSpecSchema.extend({
  type: z.literal('string'),
  default: z.string().optional(),
  minLength: z.number().int().nonnegative().optional(),
  maxLength: z.number().int().positive().optional(),
}).strict();

export const EnumParameterSpecSchema = BaseParameterSpecSchema.extend({
  type: z.literal('enum'),
  options: z.array(z.string().min(1)).min(1),
  default: z.string().optional(),
}).strict();

export const PluginParameterSpecSchema = z.discriminatedUnion('type', [
  NumberParameterSpecSchema,
  IntegerParameterSpecSchema,
  BooleanParameterSpecSchema,
  StringParameterSpecSchema,
  EnumParameterSpecSchema,
]);

export type PluginParameterSpec = z.infer<typeof PluginParameterSpecSchema>;

export const PluginParametersSchema = z.record(
  z.string().regex(/^[a-zA-Z_][a-zA-Z0-9_-]{0,63}$/, 'Invalid parameter key'),
  PluginParameterSpecSchema,
);

export type PluginParametersMap = z.infer<typeof PluginParametersSchema>;

export const PluginInputContractSchema = z
  .object({
    dtypes: z.array(RawPlaneDTypeSchema).min(1),
    minWidth: z.number().int().positive().default(1),
    minHeight: z.number().int().positive().default(1),
    maxWidth: z.number().int().positive().optional(),
    maxHeight: z.number().int().positive().optional(),
    requiresCalibration: z.boolean().default(false),
    maxChannels: z.number().int().positive().optional(),
  })
  .strict()
  .superRefine((val, ctx) => {
    if (val.maxWidth !== undefined && val.maxWidth < val.minWidth) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['maxWidth'],
        message: 'maxWidth must be >= minWidth',
      });
    }
    if (val.maxHeight !== undefined && val.maxHeight < val.minHeight) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['maxHeight'],
        message: 'maxHeight must be >= minHeight',
      });
    }
  });

export type PluginInputContract = z.infer<typeof PluginInputContractSchema>;

/**
 * Strict manifest schema for every Pixelogy plugin.
 */
export const PixelogyPluginManifestSchema = z
  .object({
    id: z
      .string()
      .regex(
        /^[a-z0-9][a-z0-9-]{1,62}[a-z0-9]$/,
        'Plugin id must be lowercase kebab-case (3-64 chars, e.g. "radial-intensity-profile")',
      ),
    name: z.string().min(1).max(120),
    version: z
      .string()
      .regex(
        /^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$/,
        'Plugin version must follow semantic versioning (e.g. "0.1.0")',
      ),
    author: z.string().min(1).max(120),
    spdxLicense: PermissiveSpdxLicenseSchema,
    description: z.string().min(1).max(1000),
    entry: z
      .string()
      .min(1)
      .max(260)
      .refine(
        (val) => {
          const trimmed = val.trim();
          if (trimmed.length === 0 || trimmed.startsWith('/') || trimmed.startsWith('\\')) {
            return false;
          }
          if (/^[A-Za-z]:/.test(trimmed)) {
            return false;
          }
          return !trimmed.split(/[\\/]/).includes('..');
        },
        { message: 'entry must be a safe relative path inside the plugin directory' },
      )
      .optional(),
    ruoNotice: z.string().min(1).max(500).optional(),
    permissions: z
      .array(PluginPermissionSchema)
      .min(1, 'At least one read-only permission is required')
      .refine((perms) => new Set(perms).size === perms.length, {
        message: 'Duplicate permissions are not allowed',
      }),
    inputContract: PluginInputContractSchema,
    parametersSchema: PluginParametersSchema.default({}),
  })
  .strict();

export type PixelogyPluginManifest = z.infer<typeof PixelogyPluginManifestSchema>;
export type PixelogyPluginManifestInput = z.input<typeof PixelogyPluginManifestSchema>;

export const RawPlaneMetadataSchema = z.record(
  z.string(),
  z.union([z.string(), z.number().finite(), z.boolean(), z.null()]),
);

export type RawPlaneMetadata = z.infer<typeof RawPlaneMetadataSchema>;

/**
 * Immutable read-only view of a raw 2D quantitative image plane.
 * Enforces Display != Quantification & raw-buffer immutability firewall.
 */
export interface RawPlaneView {
  readonly width: number;
  readonly height: number;
  readonly dtype: RawPlaneDType;
  readonly bitDepth: number;
  readonly pixelSizeUm?: number;
  readonly channelName?: string;
  readonly channelIndex?: number;
  readonly zIndex?: number;
  readonly tIndex?: number;
  readonly metadata?: Readonly<RawPlaneMetadata>;
  readonly data: RawPixelTypedArray;
  readonly get?: (x: number, y: number) => number;
}

export const RawPlaneViewSchema = z
  .object({
    width: z.number().int().positive().max(65_536),
    height: z.number().int().positive().max(65_536),
    dtype: RawPlaneDTypeSchema,
    bitDepth: z.number().int().min(1).max(64),
    pixelSizeUm: z.number().finite().positive().optional(),
    channelName: z.string().min(1).max(120).optional(),
    channelIndex: z.number().int().nonnegative().optional(),
    zIndex: z.number().int().nonnegative().optional(),
    tIndex: z.number().int().nonnegative().optional(),
    metadata: RawPlaneMetadataSchema.optional(),
    data: z.custom<RawPixelTypedArray>(
      (val) =>
        val instanceof Uint8Array ||
        val instanceof Uint16Array ||
        val instanceof Uint32Array ||
        val instanceof Int16Array ||
        val instanceof Int32Array ||
        val instanceof Float32Array ||
        val instanceof Float64Array,
      { message: 'RawPlaneView.data must be a supported numeric TypedArray' },
    ),
    get: z.function().optional(),
  })
  .strict()
  .superRefine((plane, ctx) => {
    if (!isTypedArrayMatchingDType(plane.dtype, plane.data)) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['data'],
        message: `RawPlaneView.data TypedArray type does not match dtype "${plane.dtype}"`,
      });
    }
    const expectedLength = plane.width * plane.height;
    if (plane.data.length !== expectedLength) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['data'],
        message: `RawPlaneView.data length (${plane.data.length}) does not match width*height (${expectedLength})`,
      });
    }
  });

/**
 * JSON-serializable plane input schema (used by CLI `--input <json>`).
 */
export const SerializedRawPlaneSchema = z
  .object({
    width: z.number().int().positive().max(65_536),
    height: z.number().int().positive().max(65_536),
    dtype: RawPlaneDTypeSchema.default('float32'),
    bitDepth: z.number().int().min(1).max(64).optional(),
    pixelSizeUm: z.number().finite().positive().optional(),
    channelName: z.string().min(1).max(120).optional(),
    channelIndex: z.number().int().nonnegative().optional(),
    zIndex: z.number().int().nonnegative().optional(),
    tIndex: z.number().int().nonnegative().optional(),
    metadata: RawPlaneMetadataSchema.optional(),
    data: z.array(z.number().finite()),
  })
  .strict()
  .superRefine((plane, ctx) => {
    const expected = plane.width * plane.height;
    if (plane.data.length !== expected) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['data'],
        message: `SerializedRawPlane.data length (${plane.data.length}) does not match width*height (${expected})`,
      });
    }
  });

export type SerializedRawPlane = z.infer<typeof SerializedRawPlaneSchema>;

export function deserializeRawPlane(input: unknown): RawPlaneView {
  const parsed = SerializedRawPlaneSchema.parse(input);
  const data = createTypedArrayForDType(parsed.dtype, parsed.data);
  return createImmutableRawPlaneView({
    width: parsed.width,
    height: parsed.height,
    dtype: parsed.dtype,
    bitDepth: parsed.bitDepth ?? DTYPE_DEFAULT_BIT_DEPTH[parsed.dtype],
    pixelSizeUm: parsed.pixelSizeUm,
    channelName: parsed.channelName,
    channelIndex: parsed.channelIndex,
    zIndex: parsed.zIndex,
    tIndex: parsed.tIndex,
    metadata: parsed.metadata,
    data,
  });
}

/**
 * Creates an isolated, frozen RawPlaneView backed by a freshly cloned TypedArray
 * so plugin execution can never mutate the host's raw pixel buffer.
 */
export function createImmutableRawPlaneView(plane: RawPlaneView): RawPlaneView {
  RawPlaneViewSchema.parse(plane);
  const clonedData = cloneRawPixelTypedArray(plane.dtype, plane.data);
  const frozenMeta = plane.metadata
    ? Object.freeze({ ...plane.metadata })
    : undefined;
  const width = plane.width;
  const height = plane.height;

  const view: RawPlaneView = {
    width,
    height,
    dtype: plane.dtype,
    bitDepth: plane.bitDepth,
    ...(plane.pixelSizeUm !== undefined ? { pixelSizeUm: plane.pixelSizeUm } : {}),
    ...(plane.channelName !== undefined ? { channelName: plane.channelName } : {}),
    ...(plane.channelIndex !== undefined ? { channelIndex: plane.channelIndex } : {}),
    ...(plane.zIndex !== undefined ? { zIndex: plane.zIndex } : {}),
    ...(plane.tIndex !== undefined ? { tIndex: plane.tIndex } : {}),
    ...(frozenMeta !== undefined ? { metadata: frozenMeta } : {}),
    data: clonedData,
    get(x: number, y: number): number {
      if (x < 0 || y < 0 || x >= width || y >= height) {
        return Number.NaN;
      }
      const value = clonedData[y * width + x];
      return value === undefined ? Number.NaN : value;
    },
  };

  return Object.freeze(view);
}

/**
 * Computes a deterministic SHA-256 hex digest over the raw byte slice of a RawPlaneView.
 */
export function computeRawPlaneSha256(plane: Pick<RawPlaneView, 'data'>): string {
  const bytes = new Uint8Array(
    plane.data.buffer,
    plane.data.byteOffset,
    plane.data.byteLength,
  );
  return createHash('sha256').update(bytes).digest('hex');
}

/**
 * Portable Web Crypto SHA-256 hex digest (works in both browsers and Node >=20).
 */
export async function computeRawPlaneSha256Async(
  plane: Pick<RawPlaneView, 'data'>,
): Promise<string> {
  const bytes = new Uint8Array(
    plane.data.buffer,
    plane.data.byteOffset,
    plane.data.byteLength,
  );
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const digest = await globalThis.crypto.subtle.digest('SHA-256', copy.buffer);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

/**
 * Non-destructive vector overlay primitives returned by plugins.
 */
const OverlayStyleSchema = z.object({
  id: z.string().min(1).max(120).optional(),
  label: z.string().max(200).optional(),
  color: z.string().regex(/^#[0-9a-fA-F]{3,8}$|^[a-zA-Z0-9(),.\s%/-]{1,40}$/).optional(),
  strokeWidth: z.number().finite().positive().max(32).optional(),
  dashed: z.boolean().optional(),
  group: z.string().min(1).max(80).optional(),
});

export const CircleOverlaySchema = OverlayStyleSchema.extend({
  kind: z.literal('circle'),
  cx: z.number().finite(),
  cy: z.number().finite(),
  r: z.number().finite().nonnegative(),
}).strict();

export const RingOverlaySchema = OverlayStyleSchema.extend({
  kind: z.literal('ring'),
  cx: z.number().finite(),
  cy: z.number().finite(),
  innerRadius: z.number().finite().nonnegative(),
  outerRadius: z.number().finite().positive(),
}).strict();

export const LineOverlaySchema = OverlayStyleSchema.extend({
  kind: z.literal('line'),
  x1: z.number().finite(),
  y1: z.number().finite(),
  x2: z.number().finite(),
  y2: z.number().finite(),
}).strict();

export const PolylineOverlaySchema = OverlayStyleSchema.extend({
  kind: z.literal('polyline'),
  points: z
    .array(
      z
        .object({
          x: z.number().finite(),
          y: z.number().finite(),
        })
        .strict(),
    )
    .min(2),
  closed: z.boolean().optional(),
}).strict();

export const PointOverlaySchema = OverlayStyleSchema.extend({
  kind: z.literal('point'),
  x: z.number().finite(),
  y: z.number().finite(),
  radius: z.number().finite().positive().max(64).optional(),
  symbol: z.enum(['cross', 'circle', 'diamond', 'square']).optional(),
}).strict();

export const RectOverlaySchema = OverlayStyleSchema.extend({
  kind: z.literal('rect'),
  x: z.number().finite(),
  y: z.number().finite(),
  width: z.number().finite().nonnegative(),
  height: z.number().finite().nonnegative(),
}).strict();

export const TextOverlaySchema = OverlayStyleSchema.extend({
  kind: z.literal('text'),
  x: z.number().finite(),
  y: z.number().finite(),
  text: z.string().min(1).max(300),
}).strict();

export const PluginOverlaySchema = z.discriminatedUnion('kind', [
  CircleOverlaySchema,
  RingOverlaySchema,
  LineOverlaySchema,
  PolylineOverlaySchema,
  PointOverlaySchema,
  RectOverlaySchema,
  TextOverlaySchema,
]);

export type PluginOverlay = z.infer<typeof PluginOverlaySchema>;

export const PluginTableCellSchema = z.union([
  z.number().finite(),
  z.string(),
  z.boolean(),
  z.null(),
]);

export type PluginTableCell = z.infer<typeof PluginTableCellSchema>;

export const PluginTableColumnSchema = z
  .object({
    key: z.string().min(1).max(80),
    label: z.string().min(1).max(120),
    unit: z.string().min(1).max(32).optional(),
    dtype: z.enum(['number', 'string', 'boolean']).optional(),
  })
  .strict();

export type PluginTableColumn = z.infer<typeof PluginTableColumnSchema>;

export const PluginTableSchema = z
  .object({
    id: z.string().min(1).max(80),
    title: z.string().min(1).max(200),
    columns: z.array(PluginTableColumnSchema).min(1),
    rows: z.array(z.record(z.string(), PluginTableCellSchema)),
  })
  .strict();

export type PluginTable = z.infer<typeof PluginTableSchema>;

export const PluginMetricValueSchema = z.union([
  z.number().finite(),
  z.string(),
  z.boolean(),
  z.null(),
]);

export type PluginMetricValue = z.infer<typeof PluginMetricValueSchema>;

/**
 * Unsealed output returned directly by a plugin's `execute(plane, params)` function.
 * The host sandbox attaches authoritative `provenance` after validating output & SHA-256 immutability.
 */
export const PluginOutputSchema = z
  .object({
    metrics: z.record(z.string().min(1).max(120), PluginMetricValueSchema),
    tables: z.array(PluginTableSchema).default([]),
    overlays: z.array(PluginOverlaySchema).default([]),
    warnings: z.array(z.string().max(500)).default([]),
  })
  .strict();

export type PluginOutput = z.input<typeof PluginOutputSchema>;
export type NormalizedPluginOutput = z.infer<typeof PluginOutputSchema>;

export const LOCAL_COPY_MUTATED_WARNING =
  'Plugin modified its isolated local copy of raw plane data; host raw pixel buffer remained unmodified.' as const;

export const PluginRuntimeKindSchema = z.enum([
  'node-worker-vm',
  'browser-worker',
  'in-process-builtin',
  'wasm-sandbox',
]);

export type PluginRuntimeKind = z.infer<typeof PluginRuntimeKindSchema>;

export const PluginProvenanceSchema = z
  .object({
    pluginId: z.string().min(1),
    pluginVersion: z.string().min(1),
    spdxLicense: PermissiveSpdxLicenseSchema,
    executedAt: z.string().datetime(),
    runtime: PluginRuntimeKindSchema,
    durationMs: z.number().finite().nonnegative(),
    inputSha256: z.string().regex(/^[0-9a-f]{64}$/),
    inputUnmodified: z.literal(true),
    parameters: z.record(z.string(), z.unknown()),
    ruoNotice: z.string().min(1).max(500).optional(),
    wasmSha256: z.string().regex(/^[0-9a-f]{64}$/).optional(),
    abiVersion: z.literal('pixelogy_plugin_abi_v1').optional(),
  })
  .strict();

export type PluginProvenance = z.infer<typeof PluginProvenanceSchema>;

export const PluginResultSchema = z
  .object({
    metrics: z.record(z.string().min(1).max(120), PluginMetricValueSchema),
    tables: z.array(PluginTableSchema),
    overlays: z.array(PluginOverlaySchema),
    warnings: z.array(z.string().max(500)),
    provenance: PluginProvenanceSchema,
  })
  .strict();

export type PluginResult = z.infer<typeof PluginResultSchema>;

export type PluginExecuteFn<TParams extends Record<string, unknown> = Record<string, unknown>> = (
  plane: RawPlaneView,
  params: Readonly<TParams>,
) => PluginOutput;

export interface PixelogyPluginDefinition<
  TParams extends Record<string, unknown> = Record<string, unknown>,
> {
  readonly manifest: PixelogyPluginManifest;
  readonly execute: PluginExecuteFn<TParams>;
}

/**
 * Defines a validated, immutable Pixelogy plugin.
 * Immediately enforces strict SPDX allowlist and read-only permission contracts.
 */
export function definePixelogyPlugin<
  TParams extends Record<string, unknown> = Record<string, unknown>,
>(definition: {
  manifest: PixelogyPluginManifestInput;
  execute: PluginExecuteFn<TParams>;
}): PixelogyPluginDefinition<TParams> {
  const parsedManifest = PixelogyPluginManifestSchema.parse(definition.manifest);
  if (typeof definition.execute !== 'function') {
    throw new TypeError('definePixelogyPlugin requires an execute(plane, params) function');
  }
  return Object.freeze({
    manifest: Object.freeze(parsedManifest),
    execute: definition.execute,
  });
}
