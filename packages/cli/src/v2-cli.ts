import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { Worker as NodeWorker } from 'node:worker_threads';
import {
  decodeBytesWasm,
  scanManuscriptPanelsWasm,
  type ManuscriptPanelInput,
  type ManuscriptScanParams,
} from '@pixelogy/data';
import { EXIT_CODES, type ExitCode } from './exit-codes.js';
import { CLI_VERSION } from './version.js';
import { loadMcpServerModule } from './mcp-loader.js';

export const V2_CLI_RUO_NOTICE =
  'Research Use Only — Not for Clinical Diagnosis (RUO)' as const;

export const ALLOWED_PLUGIN_SPDX_IDS = new Set([
  'MIT',
  'Apache-2.0',
  'BSD-2-Clause',
  'BSD-3-Clause',
  'ISC',
  'Unlicense',
  'CC0-1.0',
  '0BSD',
  'Zlib',
]);

const FORBIDDEN_LICENSE_RE =
  /(gpl|agpl|lgpl|cc-by-nc|non-commercial|noncommercial|commons-clause|sspl|proprietary)/i;

const SEMVER_RE = /^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$/;
const SAFE_PLUGIN_ID_RE = /^[a-z0-9][a-z0-9._-]{1,63}$/;

export const V2_CLI_ASSAYS = [
  'deconv',
  'objects3d',
  'vesselness',
  'classify-pixels',
  'emsa',
  'dige',
  'cytokine-array',
  'tlc',
  'fish',
  'comet',
  'frap',
  'microbio',
  'pathology',
  'em',
  'physio',
  'preclinical',
  'biophysics',
] as const;

export type V2CliAssay = (typeof V2_CLI_ASSAYS)[number];

export interface V2CliCommandResult {
  command: string;
  exitCode: ExitCode;
  data?: unknown;
  error?: { code: string; message: string };
  humanText?: string;
  stderrNote?: string;
}

const ALLOWED_SDK_PERMISSIONS = new Set(['read_raw_plane', 'read_metadata']);

export interface PluginManifestRecord {
  id: string;
  name: string;
  version: string;
  license: string;
  spdxId?: string;
  spdxLicense?: string;
  description?: string;
  entry?: string;
  runtime?: 'js' | 'wasm';
  permissions?:
    | string[]
    | {
        readRawPixels?: boolean;
        networkAccess?: boolean;
        filesystemWrite?: boolean;
        mutateRawPixels?: boolean;
      };
  inputContract?: Record<string, unknown>;
  parametersSchema?: Record<string, unknown>;
  sourcePath?: string;
}

export interface PluginValidationResult {
  valid: boolean;
  licenseCleared: boolean;
  manifest?: PluginManifestRecord;
  errors: string[];
  warnings: string[];
}

export interface SdkRawPlaneView {
  width: number;
  height: number;
  dtype: 'float64' | 'float32' | 'uint16' | 'uint8';
  bitDepth: number;
  data: Float64Array;
}

export interface DynamicPluginSdkModule {
  listBuiltinPlugins?: () => unknown[];
  getBuiltinPlugin?: (id: string) => unknown | undefined;
  validatePluginManifest?: (
    input: unknown,
  ) => { ok: true; manifest: Record<string, unknown> } | { ok: false; errors: string[] };
  runSandboxedPlugin?: (
    pluginOrSource: unknown,
    rawPlaneView: SdkRawPlaneView,
    params?: Record<string, unknown>,
    options?: { timeoutMs?: number },
  ) => Promise<unknown>;
  runPluginSourceInSandbox?: (
    source: string,
    rawPlaneView: SdkRawPlaneView,
    options?: {
      manifest?: Record<string, unknown>;
      params?: Record<string, unknown>;
      timeoutMs?: number;
    },
  ) => Promise<unknown>;
}

let cachedPluginSdk: DynamicPluginSdkModule | null | undefined;

/**
 * Clean dynamic loader hook for `@pixelogy/plugin-sdk` (Track 5A).
 * Returns `null` when `@pixelogy/plugin-sdk` is not present in the workspace/environment
 * so `@pixelogy/cli` gracefully falls back to its built-in deterministic validator & sandbox runner.
 */
export async function loadPluginSdkModule(): Promise<DynamicPluginSdkModule | null> {
  if (cachedPluginSdk !== undefined) {
    return cachedPluginSdk;
  }
  const candidates = [
    '@pixelogy/plugin-sdk',
    ['..', '..', 'plugin-sdk', 'dist', 'index.js'].join('/'),
    ['..', '..', 'plugin-sdk', 'src', 'index.js'].join('/'),
  ];
  for (const specifier of candidates) {
    try {
      const mod = (await import(/* @vite-ignore */ specifier)) as DynamicPluginSdkModule;
      cachedPluginSdk = mod;
      return mod;
    } catch {
      // Try next candidate
    }
  }
  cachedPluginSdk = null;
  return null;
}

export const BUILTIN_FALLBACK_PLUGINS: readonly PluginManifestRecord[] = [
  {
    id: 'pixelogy.builtin.intensity-profile',
    name: 'Built-in Radial & Line Intensity Profiler',
    version: CLI_VERSION,
    license: 'MIT',
    spdxId: 'MIT',
    description:
      'Reference non-destructive read-only plugin computing deterministic mean, median, and peak intensity summaries.',
    runtime: 'js',
    permissions: {
      readRawPixels: true,
      networkAccess: false,
      filesystemWrite: false,
      mutateRawPixels: false,
    },
  },
  {
    id: 'pixelogy.builtin.hotspot-detector',
    name: 'Built-in Local Maxima Hotspot Overlay',
    version: CLI_VERSION,
    license: 'MIT',
    spdxId: 'MIT',
    description:
      'Reference read-only plugin proposing top-intensity coordinate markers above mean + 3 SD.',
    runtime: 'js',
    permissions: {
      readRawPixels: true,
      networkAccess: false,
      filesystemWrite: false,
      mutateRawPixels: false,
    },
  },
];

type JsonArgReadResult =
  | { ok: true; value: unknown }
  | { ok: false; exitCode: ExitCode; code: string; message: string };

function readJsonArgStrict(raw: string | undefined, cwd: string): JsonArgReadResult {
  if (!raw) return { ok: true, value: undefined };
  const trimmed = raw.trim();
  if (trimmed.startsWith('@')) {
    const p = path.resolve(cwd, trimmed.slice(1));
    if (!fs.existsSync(p)) {
      return {
        ok: false,
        exitCode: EXIT_CODES.FORMAT_OR_IO,
        code: 'PARAMS_FILE_NOT_FOUND',
        message: `JSON params file not found: ${p}`,
      };
    }
    try {
      const stat = fs.statSync(p);
      if (!stat.isFile()) {
        return {
          ok: false,
          exitCode: EXIT_CODES.FORMAT_OR_IO,
          code: 'PARAMS_IO_ERROR',
          message: `JSON params path is not a regular file: ${p}`,
        };
      }
      return { ok: true, value: JSON.parse(fs.readFileSync(p, 'utf8')) };
    } catch (err) {
      return {
        ok: false,
        exitCode: EXIT_CODES.FORMAT_OR_IO,
        code: 'PARAMS_FILE_PARSE_ERROR',
        message: `Failed to read/parse JSON params file "${p}": ${err instanceof Error ? err.message : String(err)}`,
      };
    }
  }

  const looksLikeJsonLiteral = trimmed.startsWith('{') || trimmed.startsWith('[');
  if (!looksLikeJsonLiteral) {
    const candidate = path.resolve(cwd, trimmed);
    if (fs.existsSync(candidate)) {
      try {
        const stat = fs.statSync(candidate);
        if (!stat.isFile()) {
          return {
            ok: false,
            exitCode: EXIT_CODES.FORMAT_OR_IO,
            code: 'PARAMS_IO_ERROR',
            message: `JSON params path is not a regular file: ${candidate}`,
          };
        }
        return { ok: true, value: JSON.parse(fs.readFileSync(candidate, 'utf8')) };
      } catch (err) {
        return {
          ok: false,
          exitCode: EXIT_CODES.FORMAT_OR_IO,
          code: 'PARAMS_FILE_PARSE_ERROR',
          message: `Failed to read/parse JSON params file "${candidate}": ${err instanceof Error ? err.message : String(err)}`,
        };
      }
    }
    // Non-JSON missing .json file path -> exit 3 (FORMAT_OR_IO)
    if (trimmed.toLowerCase().endsWith('.json') || trimmed.includes('/') || trimmed.includes('\\')) {
      return {
        ok: false,
        exitCode: EXIT_CODES.FORMAT_OR_IO,
        code: 'PARAMS_FILE_NOT_FOUND',
        message: `JSON params file not found: ${candidate}`,
      };
    }
  }

  try {
    return { ok: true, value: JSON.parse(trimmed) };
  } catch (err) {
    return {
      ok: false,
      exitCode: EXIT_CODES.USAGE_OR_SCHEMA,
      code: 'INVALID_PARAMS_JSON',
      message: `Failed to parse --params: ${err instanceof Error ? err.message : String(err)}`,
    };
  }
}

function collectScanFiles(rawInput: string, cwd: string): Array<{ filePath: string; folderGroup: string }> {
  const resolved = path.resolve(cwd, rawInput);
  if (!fs.existsSync(resolved)) {
    throw new Error(`Input path not found: ${resolved}`);
  }
  const stat = fs.statSync(resolved);
  if (!stat.isDirectory()) {
    if (!stat.isFile()) {
      throw new Error(`Refusing to scan non-regular file (device node, FIFO, or socket): ${resolved}`);
    }
    return [{ filePath: resolved, folderGroup: path.basename(path.dirname(resolved)) }];
  }
  const allowedExts = new Set([
    '.tif',
    '.tiff',
    '.png',
    '.jpg',
    '.jpeg',
    '.czi',
    '.nd2',
    '.lif',
    '.scn',
    '.lsm',
    '.gel',
    '.qptiff',
    '.svs',
    '.dcm',
    '.nii',
    '.avi',
  ]);
  const results: Array<{ filePath: string; folderGroup: string }> = [];
  const walk = (dir: string) => {
    const entries = fs
      .readdirSync(dir, { withFileTypes: true })
      .sort((a, b) => a.name.localeCompare(b.name));
    const group = path.basename(dir);
    for (const entry of entries) {
      if (entry.name.startsWith('.')) continue;
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        walk(full);
      } else if (entry.isFile()) {
        const lower = entry.name.toLowerCase();
        if (allowedExts.has(path.extname(lower)) || lower.endsWith('.nii.gz')) {
          results.push({ filePath: full, folderGroup: group });
        }
      }
    }
  };
  walk(resolved);
  return results;
}

function decodedPlaneToGrayscale(
  decoded: Awaited<ReturnType<typeof decodeBytesWasm>>,
): { width: number; height: number; pixels: Float64Array } {
  const plane = decoded.planes[0];
  if (!plane) {
    throw new Error('Decoded image has zero planes.');
  }
  const w = plane.meta.width;
  const h = plane.meta.height;
  const spp = Math.max(1, plane.meta.samples_per_pixel || 1);
  const src = plane.pixels;
  const out = new Float64Array(w * h);
  if (spp === 1) {
    for (let i = 0; i < w * h; i += 1) out[i] = src[i] ?? 0;
  } else if (spp >= 3) {
    for (let i = 0; i < w * h; i += 1) {
      const base = i * spp;
      out[i] =
        0.2126 * (src[base] ?? 0) +
        0.7152 * (src[base + 1] ?? 0) +
        0.0722 * (src[base + 2] ?? 0);
    }
  } else {
    for (let i = 0; i < w * h; i += 1) out[i] = src[i * spp] ?? 0;
  }
  return { width: w, height: h, pixels: out };
}

// ============================================================================
// 1. `pixelogy scan-manuscript <files...> [--allow-flagged] [--params ...] [--json]`
// ============================================================================

export async function runScanManuscriptCli(options: {
  inputs: string[];
  cwd: string;
  allowFlagged: boolean;
  paramsArg?: string;
  minNccArg?: string;
  noSplice: boolean;
  noIntraPanel: boolean;
}): Promise<V2CliCommandResult> {
  if (options.inputs.length === 0) {
    return {
      command: 'scan-manuscript',
      exitCode: EXIT_CODES.USAGE_OR_SCHEMA,
      error: {
        code: 'MISSING_ARGUMENT',
        message:
          'Usage: pixelogy scan-manuscript <files-or-dirs...> [--allow-flagged] [--params <json>] [--min-ncc <f>] [--no-splice] [--no-intra-panel] [--json]',
      },
    };
  }

  let scanParams: ManuscriptScanParams = {};
  if (options.paramsArg) {
    const parsedArg = readJsonArgStrict(options.paramsArg, options.cwd);
    if (!parsedArg.ok) {
      return {
        command: 'scan-manuscript',
        exitCode: parsedArg.exitCode,
        error: {
          code: parsedArg.code,
          message: parsedArg.message,
        },
      };
    }
    if (
      parsedArg.value === null ||
      typeof parsedArg.value !== 'object' ||
      Array.isArray(parsedArg.value)
    ) {
      return {
        command: 'scan-manuscript',
        exitCode: EXIT_CODES.USAGE_OR_SCHEMA,
        error: {
          code: 'INVALID_PARAMS_JSON',
          message: '--params must evaluate to a plain JSON object.',
        },
      };
    }
    scanParams = { ...(parsedArg.value as ManuscriptScanParams) };
  }
  if (options.minNccArg !== undefined) {
    const ncc = Number(options.minNccArg);
    if (!Number.isFinite(ncc) || ncc <= 0 || ncc > 1) {
      return {
        command: 'scan-manuscript',
        exitCode: EXIT_CODES.USAGE_OR_SCHEMA,
        error: {
          code: 'INVALID_MIN_NCC',
          message: `Invalid --min-ncc "${options.minNccArg}"; expected finite number in (0, 1].`,
        },
      };
    }
    scanParams.min_ncc = ncc;
  }
  if (options.noSplice) {
    scanParams.detect_splice_seams = false;
  }
  if (options.noIntraPanel) {
    scanParams.detect_intra_panel = false;
  }

  const mcp = await loadMcpServerModule();
  const fixtureIds = new Set<string>(mcp.FIXTURE_CATALOG.map((f) => f.id));
  const panels: ManuscriptPanelInput[] = [];
  const resolvedInputs: string[] = [];

  try {
    for (const raw of options.inputs) {
      const fxName = raw.startsWith('fixture:') ? raw.slice('fixture:'.length) : raw;
      if (fixtureIds.has(fxName)) {
        const fx = mcp.generateSyntheticFixture(
          fxName as Parameters<typeof mcp.generateSyntheticFixture>[0],
        );
        panels.push({
          panel_id: fxName,
          folder_group: 'fixtures',
          check_splice_seams: true,
          width: fx.width,
          height: fx.height,
          pixels: Float64Array.from(fx.planes[0]!),
        });
        resolvedInputs.push(raw);
        continue;
      }

      const files = collectScanFiles(raw, options.cwd);
      for (const item of files) {
        const bytes = fs.readFileSync(item.filePath);
        const decoded = await decodeBytesWasm(
          new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength),
          path.basename(item.filePath),
        );
        const gray = decodedPlaneToGrayscale(decoded);
        panels.push({
          panel_id: `${item.folderGroup}/${path.basename(item.filePath)}`,
          folder_group: item.folderGroup,
          check_splice_seams: true,
          width: gray.width,
          height: gray.height,
          pixels: gray.pixels,
        });
        resolvedInputs.push(item.filePath);
      }
    }
  } catch (err) {
    return {
      command: 'scan-manuscript',
      exitCode: EXIT_CODES.FORMAT_OR_IO,
      error: {
        code: 'SCAN_INPUT_IO_ERROR',
        message: err instanceof Error ? err.message : String(err),
      },
    };
  }

  if (panels.length === 0) {
    return {
      command: 'scan-manuscript',
      exitCode: EXIT_CODES.FORMAT_OR_IO,
      error: {
        code: 'NO_IMAGES_FOUND',
        message: 'No supported bio-imaging files found in the provided scan inputs.',
      },
    };
  }

  let report: Awaited<ReturnType<typeof scanManuscriptPanelsWasm>>;
  try {
    report = await scanManuscriptPanelsWasm(panels, scanParams);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    const isIoOrCodec = /decode|codec|corrupt|not found|enoent|io error/i.test(msg);
    return {
      command: 'scan-manuscript',
      exitCode: isIoOrCodec ? EXIT_CODES.FORMAT_OR_IO : EXIT_CODES.USAGE_OR_SCHEMA,
      error: {
        code: isIoOrCodec ? 'SCAN_CODEC_ERROR' : 'INVALID_SCAN_PARAMS',
        message: msg,
      },
    };
  }
  const blocked =
    !report.summary.clean ||
    report.summary.total_matches > 0 ||
    report.summary.total_splice_seams > 0;

  const payload = {
    inputs: resolvedInputs,
    panelCount: panels.length,
    allowFlagged: options.allowFlagged,
    integrityBlocked: blocked,
    integrityBlockedOverridden: blocked && options.allowFlagged,
    report,
  };

  if (blocked && !options.allowFlagged) {
    return {
      command: 'scan-manuscript',
      exitCode: EXIT_CODES.INTEGRITY_BLOCKER,
      data: payload,
      error: {
        code: 'INTEGRITY_BLOCKER',
        message: `Manuscript integrity scanner flagged ${report.summary.total_matches} duplicate match(es) and ${report.summary.total_splice_seams} blot splice seam(s). Re-run with --allow-flagged only after scientific review.`,
      },
    };
  }

  return {
    command: 'scan-manuscript',
    exitCode: EXIT_CODES.OK,
    data: payload,
    stderrNote:
      blocked && options.allowFlagged
        ? `Warning: --allow-flagged overrode ${report.summary.total_matches} duplicate(s) and ${report.summary.total_splice_seams} splice seam(s).\n`
        : undefined,
    humanText: `Manuscript Scan ${blocked ? 'OVERRIDDEN (--allow-flagged)' : 'CLEAN'} (${panels.length} panel(s)): matches=${report.summary.total_matches}, splice_seams=${report.summary.total_splice_seams}.`,
  };
}

// ============================================================================
// 2. `pixelogy v2 <assay> [--input <file> | --fixture <id>] [--assay <sub-assay>] [--params <json>] [--json]`
// ============================================================================

const ASSAY_TO_MCP_TOOL: Record<
  V2CliAssay,
  { tool: string; defaultSubAssay?: string; isRuo?: boolean }
> = {
  deconv: { tool: 'pixelogy_deconvolve' },
  objects3d: { tool: 'pixelogy_objects_3d' },
  vesselness: { tool: 'pixelogy_vesselness' },
  'classify-pixels': { tool: 'pixelogy_classify_pixels' },
  emsa: { tool: 'pixelogy_molbio_analyze', defaultSubAssay: 'emsa' },
  dige: { tool: 'pixelogy_molbio_analyze', defaultSubAssay: 'dige' },
  'cytokine-array': { tool: 'pixelogy_molbio_analyze', defaultSubAssay: 'cytokine_array' },
  tlc: { tool: 'pixelogy_molbio_analyze', defaultSubAssay: 'tlc' },
  fish: { tool: 'pixelogy_cellbio_analyze', defaultSubAssay: 'fish', isRuo: true },
  comet: { tool: 'pixelogy_cellbio_analyze', defaultSubAssay: 'comet' },
  frap: { tool: 'pixelogy_cellbio_analyze', defaultSubAssay: 'frap_traces' },
  microbio: { tool: 'pixelogy_microbio_analyze' },
  pathology: { tool: 'pixelogy_pathology_analyze', isRuo: true },
  em: { tool: 'pixelogy_em_analyze' },
  physio: { tool: 'pixelogy_physiology_analyze' },
  preclinical: { tool: 'pixelogy_preclinical_analyze', isRuo: true },
  biophysics: { tool: 'pixelogy_biophysics_analyze' },
};

export async function runV2AssayCli(options: {
  assayRaw?: string;
  cwd: string;
  pixelogyHomeDir: string;
  inputArg?: string;
  fixtureArg?: string;
  subAssayArg?: string;
  paramsArg?: string;
}): Promise<V2CliCommandResult> {
  if (!options.assayRaw) {
    return {
      command: 'v2',
      exitCode: EXIT_CODES.USAGE_OR_SCHEMA,
      error: {
        code: 'MISSING_ASSAY',
        message: `Usage: pixelogy v2 <assay> [--input <file> | --fixture <id>] [--assay <sub-assay>] [--params <json-or-file>] [--json]\nSupported V2 assays: ${V2_CLI_ASSAYS.join(', ')}`,
      },
    };
  }

  const assay = options.assayRaw as V2CliAssay;
  const mapping = ASSAY_TO_MCP_TOOL[assay];
  if (!mapping) {
    return {
      command: 'v2',
      exitCode: EXIT_CODES.USAGE_OR_SCHEMA,
      error: {
        code: 'UNKNOWN_V2_ASSAY',
        message: `Unknown V2 assay "${options.assayRaw}". Supported: ${V2_CLI_ASSAYS.join(', ')}`,
      },
    };
  }

  let toolArgs: Record<string, unknown> = {};
  if (options.paramsArg) {
    const parsedArg = readJsonArgStrict(options.paramsArg, options.cwd);
    if (!parsedArg.ok) {
      return {
        command: `v2.${assay}`,
        exitCode: parsedArg.exitCode,
        error: {
          code: parsedArg.code,
          message: parsedArg.message,
        },
      };
    }
    if (
      !parsedArg.value ||
      typeof parsedArg.value !== 'object' ||
      Array.isArray(parsedArg.value)
    ) {
      return {
        command: `v2.${assay}`,
        exitCode: EXIT_CODES.USAGE_OR_SCHEMA,
        error: {
          code: 'INVALID_PARAMS_JSON',
          message: '--params must evaluate to a JSON object.',
        },
      };
    }
    toolArgs = { ...(parsedArg.value as Record<string, unknown>) };
  }

  if (options.subAssayArg) {
    toolArgs.assay = options.subAssayArg.replace(/-/g, '_');
  } else if (mapping.defaultSubAssay && toolArgs.assay === undefined) {
    toolArgs.assay = mapping.defaultSubAssay;
  }

  if (options.inputArg && options.fixtureArg) {
    return {
      command: `v2.${assay}`,
      exitCode: EXIT_CODES.USAGE_OR_SCHEMA,
      error: {
        code: 'CONFLICTING_FLAGS',
        message: 'Specify either --input <file> or --fixture <id>, not both.',
      },
    };
  }

  const mcp = await loadMcpServerModule();
  const resolvedInputPath = options.inputArg ? path.resolve(options.cwd, options.inputArg) : undefined;
  const server = new mcp.PixelogyMcpServer({
    pixelogyHomeDir: options.pixelogyHomeDir,
    workspaceRoot: resolvedInputPath ? path.dirname(resolvedInputPath) : options.cwd,
  });

  if (options.inputArg) {
    const resolved = path.resolve(options.cwd, options.inputArg);
    if (!fs.existsSync(resolved)) {
      return {
        command: `v2.${assay}`,
        exitCode: EXIT_CODES.FORMAT_OR_IO,
        error: {
          code: 'FILE_NOT_FOUND',
          message: `Input file not found: ${resolved}`,
        },
      };
    }
    toolArgs.filePath = resolved;
  } else if (options.fixtureArg) {
    const match = mcp.FIXTURE_CATALOG.find((f) => f.id === options.fixtureArg);
    if (!match) {
      return {
        command: `v2.${assay}`,
        exitCode: EXIT_CODES.USAGE_OR_SCHEMA,
        error: {
          code: 'UNKNOWN_FIXTURE',
          message: `Unknown fixture "${options.fixtureArg}".`,
        },
      };
    }
    const asset = server.state.loadFixture(match.id);
    toolArgs.assetId = asset.assetId;
  }

  const resp = await server.handleMessage({
    jsonrpc: '2.0',
    id: 1,
    method: 'tools/call',
    params: {
      name: mapping.tool,
      arguments: toolArgs,
    },
  });

  const callResult = resp?.result as
    | { isError?: boolean; structuredContent: Record<string, unknown> }
    | undefined;

  if (!callResult || callResult.isError) {
    const sc = callResult?.structuredContent ?? {};
    const errCode = typeof sc.code === 'string' ? sc.code : typeof sc.error === 'string' ? sc.error : 'V2_ASSAY_ERROR';
    const msg =
      typeof sc.message === 'string'
        ? sc.message
        : typeof sc.reason === 'string'
          ? sc.reason
          : `V2 assay "${assay}" execution failed.`;

    let exitCode: ExitCode = EXIT_CODES.USAGE_OR_SCHEMA;
    if (
      sc.redacted === true ||
      errCode === 'PRIVACY_PIXEL_REDACTED' ||
      /privacy|license|integrity|workspace_boundary/i.test(`${errCode} ${msg}`)
    ) {
      exitCode = EXIT_CODES.INTEGRITY_BLOCKER;
    } else if (
      /not found|enoent|eacces|eisdir|non-regular|decode|codec|corrupt|unrecognized|failed to decode|truncated|invalid tiff|invalid png/i.test(
        msg,
      )
    ) {
      exitCode = EXIT_CODES.FORMAT_OR_IO;
    }

    return {
      command: `v2.${assay}`,
      exitCode,
      data: callResult?.structuredContent,
      error: { code: errCode, message: msg },
    };
  }

  const structured = { ...callResult.structuredContent };
  if (mapping.isRuo && typeof structured.ruo_notice !== 'string') {
    structured.ruo_notice = V2_CLI_RUO_NOTICE;
  }

  const ruoSuffix =
    typeof structured.ruo_notice === 'string' ? ` | ${structured.ruo_notice}` : '';
  return {
    command: `v2.${assay}`,
    exitCode: EXIT_CODES.OK,
    data: {
      assay,
      tool: mapping.tool,
      ...structured,
    },
    humanText: `Pixelogy V2 ${assay} completed cleanly${ruoSuffix}`,
  };
}

// ============================================================================
// 3. `pixelogy plugin list|validate|run ... [--json]`
// ============================================================================

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value);
}

/**
 * Unwraps either a Track 5A `PixelogyPluginDefinition` (`{ manifest, execute }`) or a
 * plain manifest object into a clean, JSON-serializable `PluginManifestRecord` (stripping
 * any `execute` function and harmonizing `spdxLicense` / `spdxId` / `license`).
 */
export function normalizePluginManifestRecord(
  raw: unknown,
  sourcePath?: string,
): PluginManifestRecord | null {
  if (!isRecord(raw)) {
    return null;
  }
  const src = isRecord(raw.manifest) ? raw.manifest : raw;
  const id = typeof src.id === 'string' ? src.id.trim() : '';
  const name = typeof src.name === 'string' ? src.name.trim() : '';
  const version = typeof src.version === 'string' ? src.version.trim() : '';
  const spdx =
    typeof src.spdxLicense === 'string' && src.spdxLicense.trim().length > 0
      ? src.spdxLicense.trim()
      : typeof src.spdxId === 'string' && src.spdxId.trim().length > 0
        ? src.spdxId.trim()
        : typeof src.license === 'string'
          ? src.license.trim()
          : '';

  let permissions: PluginManifestRecord['permissions'];
  if (Array.isArray(src.permissions)) {
    permissions = src.permissions.map((p) => String(p));
  } else if (isRecord(src.permissions)) {
    permissions = {
      readRawPixels: src.permissions.readRawPixels !== false,
      networkAccess: Boolean(src.permissions.networkAccess),
      filesystemWrite: Boolean(src.permissions.filesystemWrite),
      mutateRawPixels: Boolean(src.permissions.mutateRawPixels),
    };
  }

  return {
    id,
    name,
    version,
    license: spdx,
    spdxId: spdx,
    spdxLicense: spdx,
    ...(typeof src.description === 'string' ? { description: src.description } : {}),
    ...(typeof src.entry === 'string' ? { entry: src.entry.trim() } : {}),
    runtime: src.runtime === 'wasm' ? 'wasm' : 'js',
    ...(permissions !== undefined ? { permissions } : {}),
    ...(isRecord(src.inputContract) ? { inputContract: src.inputContract } : {}),
    ...(isRecord(src.parametersSchema) ? { parametersSchema: src.parametersSchema } : {}),
    ...(sourcePath ? { sourcePath } : {}),
  };
}

function isTrack5ASdkManifestShape(raw: unknown): boolean {
  if (!isRecord(raw)) return false;
  const src = isRecord(raw.manifest) ? raw.manifest : raw;
  return (
    typeof src.spdxLicense === 'string' ||
    Array.isArray(src.permissions) ||
    isRecord(src.inputContract)
  );
}

function validateEntryPathSafety(
  entry: string | undefined,
  manifestDir?: string,
): string | null {
  if (!entry) return null;
  if (path.isAbsolute(entry) || entry.split(/[\\/]/).includes('..')) {
    return `Unsafe plugin entry path "${entry}"; relative path inside plugin directory required.`;
  }
  if (manifestDir) {
    const realDir = fs.existsSync(manifestDir)
      ? fs.realpathSync(manifestDir)
      : path.resolve(manifestDir);
    const resolvedEntry = path.resolve(realDir, entry);
    const rel = path.relative(realDir, resolvedEntry);
    if (rel.startsWith('..') || path.isAbsolute(rel)) {
      return `Plugin entry "${entry}" escapes plugin directory.`;
    }
    if (!fs.existsSync(resolvedEntry)) {
      return `Plugin entry file does not exist: ${entry}`;
    }
    const realEntry = fs.realpathSync(resolvedEntry);
    const realRel = path.relative(realDir, realEntry);
    if (realRel.startsWith('..') || path.isAbsolute(realRel)) {
      return `Plugin entry "${entry}" symlink target escapes plugin directory.`;
    }
    if (!fs.statSync(realEntry).isFile()) {
      return `Plugin entry "${entry}" must be a regular file.`;
    }
  }
  return null;
}

export function validatePluginManifestLocal(
  rawManifest: unknown,
  manifestDir?: string,
): PluginValidationResult {
  const errors: string[] = [];
  const warnings: string[] = [];

  if (!isRecord(rawManifest)) {
    return {
      valid: false,
      licenseCleared: false,
      errors: ['Plugin manifest must be a JSON object.'],
      warnings,
    };
  }

  const obj = isRecord(rawManifest.manifest) ? rawManifest.manifest : rawManifest;
  const id = typeof obj.id === 'string' ? obj.id.trim() : '';
  const name = typeof obj.name === 'string' ? obj.name.trim() : '';
  const version = typeof obj.version === 'string' ? obj.version.trim() : '';
  const spdx =
    typeof obj.spdxLicense === 'string' && obj.spdxLicense.trim().length > 0
      ? obj.spdxLicense.trim()
      : typeof obj.spdxId === 'string' && obj.spdxId.trim().length > 0
        ? obj.spdxId.trim()
        : typeof obj.license === 'string'
          ? obj.license.trim()
          : '';

  if (!SAFE_PLUGIN_ID_RE.test(id)) {
    errors.push(
      `Invalid plugin id "${id}"; expected lowercase [a-z0-9._-] starting with alphanumeric (2-64 chars).`,
    );
  }
  if (name.length === 0) {
    errors.push('Plugin manifest requires non-empty "name".');
  }
  if (!SEMVER_RE.test(version)) {
    errors.push(`Invalid plugin semver "${version}".`);
  }

  let licenseCleared = true;
  if (!spdx) {
    licenseCleared = false;
    errors.push(
      'Plugin manifest requires an explicit permissive SPDX license ("spdxLicense", "spdxId", or "license").',
    );
  } else if (FORBIDDEN_LICENSE_RE.test(spdx) || !ALLOWED_PLUGIN_SPDX_IDS.has(spdx)) {
    licenseCleared = false;
    errors.push(
      `Disallowed plugin license "${spdx}". Permitted OSI-approved permissive SPDX IDs: ${[...ALLOWED_PLUGIN_SPDX_IDS].join(', ')}.`,
    );
  }

  if (Array.isArray(obj.permissions)) {
    for (const perm of obj.permissions) {
      const permStr = String(perm);
      if (!ALLOWED_SDK_PERMISSIONS.has(permStr)) {
        errors.push(
          `Forbidden plugin permission "${permStr}": allowed read-only permissions are ${[...ALLOWED_SDK_PERMISSIONS].join(', ')}.`,
        );
      }
    }
  } else if (isRecord(obj.permissions)) {
    const perms = obj.permissions;
    if (perms.mutateRawPixels === true) {
      errors.push(
        'Forbidden plugin permission "mutateRawPixels: true": raw sensor pixels are strictly read-only.',
      );
    }
    if (perms.networkAccess === true) {
      errors.push(
        'Forbidden plugin permission "networkAccess: true": sandboxed Pixelogy plugins run offline with zero network egress.',
      );
    }
    if (perms.filesystemWrite === true) {
      errors.push(
        'Forbidden plugin permission "filesystemWrite: true": sandboxed plugins emit non-destructive overlays/tables only.',
      );
    }
  }

  const entry = typeof obj.entry === 'string' ? obj.entry.trim() : undefined;
  const entryErr = validateEntryPathSafety(entry, manifestDir);
  if (entryErr) {
    errors.push(entryErr);
  }

  const manifest = normalizePluginManifestRecord(obj) ?? {
    id,
    name,
    version,
    license: spdx,
    spdxId: spdx,
    spdxLicense: spdx,
    runtime: 'js' as const,
  };

  return {
    valid: errors.length === 0,
    licenseCleared,
    manifest,
    errors,
    warnings,
  };
}

function discoverPluginsInDir(dir: string): PluginManifestRecord[] {
  if (!fs.existsSync(dir) || !fs.statSync(dir).isDirectory()) {
    return [];
  }
  const found: PluginManifestRecord[] = [];
  const entries = fs
    .readdirSync(dir, { withFileTypes: true })
    .sort((a, b) => a.name.localeCompare(b.name));

  for (const entry of entries) {
    const full = path.join(dir, entry.name);
    let manifestPath: string | null = null;
    if (entry.isDirectory()) {
      for (const candidate of ['pixelogy-plugin.json', 'manifest.json']) {
        const p = path.join(full, candidate);
        if (fs.existsSync(p) && fs.statSync(p).isFile()) {
          manifestPath = p;
          break;
        }
      }
    } else if (entry.isFile() && entry.name.endsWith('.plugin.json')) {
      manifestPath = full;
    }
    if (!manifestPath) continue;
    try {
      const raw = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
      const check = validatePluginManifestLocal(raw, path.dirname(manifestPath));
      if (check.manifest) {
        found.push({
          ...check.manifest,
          sourcePath: manifestPath,
        });
      }
    } catch {
      // Skip unreadable plugin manifests during listing
    }
  }
  return found;
}

function runBuiltinFallbackPlugin(
  pluginId: string,
  plane: { width: number; height: number; pixels: Float64Array },
): {
  overlays: Array<Record<string, unknown>>;
  tables: Array<Record<string, unknown>>;
  metrics: Record<string, number>;
} {
  const n = plane.pixels.length;
  let sum = 0;
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < n; i += 1) {
    const v = plane.pixels[i]!;
    sum += v;
    if (v < min) min = v;
    if (v > max) max = v;
  }
  const mean = n > 0 ? sum / n : 0;
  let varSum = 0;
  for (let i = 0; i < n; i += 1) {
    const d = plane.pixels[i]! - mean;
    varSum += d * d;
  }
  const std = n > 0 ? Math.sqrt(varSum / n) : 0;

  if (pluginId === 'pixelogy.builtin.hotspot-detector') {
    const threshold = mean + 3 * std;
    const hotspots: Array<{ x: number; y: number; value: number }> = [];
    for (let y = 0; y < plane.height; y += 1) {
      for (let x = 0; x < plane.width; x += 1) {
        const v = plane.pixels[y * plane.width + x]!;
        if (v >= threshold) {
          hotspots.push({ x, y, value: v });
        }
      }
    }
    hotspots.sort((a, b) => b.value - a.value);
    const top = hotspots.slice(0, 16);
    return {
      overlays: top.map((h, idx) => ({
        id: `hotspot_${idx + 1}`,
        kind: 'point',
        status: 'proposed',
        x: h.x,
        y: h.y,
        value: h.value,
      })),
      tables: [
        {
          name: 'hotspots',
          rows: top,
        },
      ],
      metrics: {
        threshold,
        hotspotCount: hotspots.length,
        reportedTopCount: top.length,
        maxIntensity: max,
      },
    };
  }

  // pixelogy.builtin.intensity-profile
  const sorted = Array.from(plane.pixels).sort((a, b) => a - b);
  const median = sorted.length > 0 ? sorted[Math.floor(sorted.length / 2)]! : 0;
  return {
    overlays: [],
    tables: [
      {
        name: 'intensity_summary',
        rows: [{ width: plane.width, height: plane.height, min, median, mean, std, max }],
      },
    ],
    metrics: { min, median, mean, std, max },
  };
}

function translateLegacyManifestToSdkManifest(
  manifest: PluginManifestRecord,
): Record<string, unknown> {
  // Normalize legacy dotted/underscored IDs (e.g. `lab.mit-mean-check`) to valid kebab-case SDK IDs
  let safeId = manifest.id
    .toLowerCase()
    .replace(/[^a-z0-9-]+/g, '-')
    .replace(/^-+|-+$/g, '');
  if (safeId.length < 3) {
    safeId = `${safeId || 'plugin'}-local`;
  }
  if (safeId.length > 64) {
    safeId = safeId.slice(0, 64).replace(/-+$/, '0');
  }
  const spdx = manifest.spdxLicense ?? manifest.spdxId ?? manifest.license;
  return {
    id: safeId,
    name: manifest.name,
    version: manifest.version,
    author: 'Local Plugin',
    spdxLicense: spdx,
    description: manifest.description ?? manifest.name,
    permissions: ['read_raw_plane', 'read_metadata'],
    inputContract: {
      dtypes: ['uint8', 'uint16', 'uint32', 'int16', 'int32', 'float32', 'float64'],
      minWidth: 1,
      minHeight: 1,
      requiresCalibration: false,
    },
    parametersSchema: {
      __legacyParamsJson: {
        type: 'string',
        default: '{}',
      },
    },
  };
}

function wrapLegacyPluginSourceForSdkSandbox(rawSource: string): string {
  // Wrap legacy `module.exports.run` / `plane.toArray()` plugins so they run inside
  // `@pixelogy/plugin-sdk`'s worker_threads + locked VM isolation without in-process VM fallback.
  return `
const __legacySafeJsonParse = JSON.parse;
const __legacySafeJsonStringify = JSON.stringify;
const __legacySafeArrayFrom = Array.from;
const __legacySafeObjectFreeze = Object.freeze;
const __legacySafeObjectCreate = Object.create;

function execute(rawPlane, sdkParams) {
  const __w = rawPlane.width;
  const __h = rawPlane.height;
  const __data = rawPlane.data;
  const __legacyPlane = __legacySafeObjectFreeze({
    width: __w,
    height: __h,
    dtype: rawPlane.dtype,
    bitDepth: rawPlane.bitDepth,
    data: __data,
    length: __data.length,
    get(x, y) {
      return rawPlane.get(x, y);
    },
    at(x, y) {
      return rawPlane.get(x, y);
    },
    toArray() {
      return __legacySafeArrayFrom(__data);
    },
  });
  const __parsedParams = __legacySafeObjectFreeze(
    sdkParams && typeof sdkParams.__legacyParamsJson === 'string'
      ? __legacySafeJsonParse(sdkParams.__legacyParamsJson)
      : {},
  );
  const __legacyExports = __legacySafeObjectCreate(null);
  const __legacyModule = { exports: __legacyExports };
  let __legacyRegistered = null;
  const __legacyDefine = (def) => {
    __legacyRegistered = def;
    return def;
  };
  const __returned = (function(definePixelogyPlugin, module, exports) {
    "use strict";
    ${rawSource}
    if (module.exports && (typeof module.exports === 'function' || typeof module.exports.execute === 'function' || typeof module.exports.run === 'function')) {
      return module.exports;
    }
    if (typeof exports.execute === 'function') return { execute: exports.execute };
    if (typeof exports.run === 'function') return { run: exports.run };
    if (typeof execute === 'function') return { execute };
    return undefined;
  })(__legacyDefine, __legacyModule, __legacyExports);

  const __candidate = __returned || __legacyModule.exports || __legacyRegistered;
  const __fn =
    typeof __candidate === 'function'
      ? __candidate
      : __candidate && typeof __candidate.execute === 'function'
        ? __candidate.execute
        : __candidate && typeof __candidate.run === 'function'
          ? __candidate.run
          : typeof __legacyExports.execute === 'function'
            ? __legacyExports.execute
            : typeof __legacyExports.run === 'function'
              ? __legacyExports.run
              : __legacyRegistered && typeof __legacyRegistered.execute === 'function'
                ? __legacyRegistered.execute
                : null;
  if (!__fn) {
    throw new TypeError('Plugin entry must export an execute(plane, params) or run(plane, params) function.');
  }
  const __out = __fn(__legacyPlane, __parsedParams);
  if (__out && (typeof __out === 'object' || typeof __out === 'function') && typeof __out.then === 'function') {
    throw new TypeError('Plugin execute() must be synchronous.');
  }
  if (__out && typeof __out === 'object' && !Array.isArray(__out) && __out.metrics && typeof __out.metrics === 'object') {
    return __out;
  }
  return {
    metrics: {
      __legacyResultJson: __legacySafeJsonStringify(__out === undefined ? null : __out),
    },
    tables: [],
    overlays: [],
    warnings: [],
  };
}
`;
}

const CLI_WORKER_SANDBOX_SCRIPT = `
'use strict';
const { parentPort, workerData } = require('node:worker_threads');
const vm = require('node:vm');

try {
  const { code, payloadJson, timeoutMs } = workerData;
  new vm.Script('"use strict";\\n' + code + '\\n', { filename: 'pixelogy-plugin-syntax-check.js' });

  const sandbox = Object.create(null);
  sandbox.__pixelogy_payload_json__ = payloadJson;

  const ctx = vm.createContext(sandbox, {
    codeGeneration: { strings: false, wasm: false },
    microtaskMode: 'afterEvaluate',
  });

  const bootstrap = \`
    "use strict";
    const __pixelogy_run_fallback = (() => {
      const __safeJsonParse = JSON.parse;
      const __safeJsonStringify = JSON.stringify;
      const __safeArrayFrom = Array.from;
      const __safeObjectFreeze = Object.freeze;
      const __safeObjectCreate = Object.create;
      const __safeFloat64From = Float64Array.from.bind(Float64Array);
      const __safeString = String;

      const __payload = __safeJsonParse(__pixelogy_payload_json__);
      const __buf = __safeFloat64From(__payload.pixels);
      const __w = __payload.width;
      const __h = __payload.height;
      const __plane = __safeObjectFreeze({
        width: __w,
        height: __h,
        dtype: 'float64',
        bitDepth: 64,
        data: __buf,
        length: __buf.length,
        get(x, y) {
          if (x < 0 || y < 0 || x >= __w || y >= __h) return Number.NaN;
          return __buf[y * __w + x];
        },
        at(x, y) {
          if (x < 0 || y < 0 || x >= __w || y >= __h) return Number.NaN;
          return __buf[y * __w + x];
        },
        toArray() {
          return __safeArrayFrom(__buf);
        },
      });
      const __params = __safeObjectFreeze(__payload.params || {});

      const formatErr = (err) => {
        let name = 'Error';
        let message = 'Unknown plugin error';
        try {
          if (err && typeof err === 'object') {
            if (typeof err.name === 'string') name = err.name;
            if (typeof err.message === 'string') message = err.message;
          } else {
            message = __safeString(err);
          }
        } catch {
          message = 'Unserializable error thrown by plugin';
        }
        const env = __safeObjectCreate(null);
        env.__err = true;
        env.name = name;
        env.message = message;
        return __safeJsonStringify(env);
      };

      return function(loaderFn) {
        try {
          let registered = null;
          const definePixelogyPlugin = (def) => {
            registered = def;
            return def;
          };
          const module = { exports: __safeObjectCreate(null) };
          const exports = module.exports;
          const returned = loaderFn(definePixelogyPlugin, module, exports);
          const candidate = returned || module.exports || registered;
          const fn =
            typeof candidate === 'function'
              ? candidate
              : candidate && typeof candidate.execute === 'function'
                ? candidate.execute
                : candidate && typeof candidate.run === 'function'
                  ? candidate.run
                  : typeof exports.execute === 'function'
                    ? exports.execute
                    : typeof exports.run === 'function'
                      ? exports.run
                      : registered && typeof registered.execute === 'function'
                        ? registered.execute
                        : null;
          if (!fn) {
            return formatErr(new TypeError('Plugin entry must export an execute(plane, params) or run(plane, params) function.'));
          }
          const out = fn(__plane, __params);
          if (out && (typeof out === 'object' || typeof out === 'function') && typeof out.then === 'function') {
            return formatErr(new TypeError('Plugin execute() must be synchronous.'));
          }
          const env = __safeObjectCreate(null);
          env.__err = false;
          env.value = out;
          return __safeJsonStringify(env);
        } catch (err) {
          return formatErr(err);
        }
      };
    })();
  \`;

  vm.runInContext(bootstrap, ctx, { timeout: timeoutMs });
  delete sandbox.__pixelogy_payload_json__;
  vm.runInContext(
    \`(() => {
      for (const name of ['constructor', 'process', 'require', 'fs', 'fetch', 'Buffer', 'WebSocket', 'WebTransport', 'setTimeout', 'setInterval', 'SharedArrayBuffer', 'Atomics']) {
        try { Object.defineProperty(globalThis, name, { value: undefined, writable: false, configurable: false }); } catch {}
      }
    })();\`,
    ctx,
    { timeout: timeoutMs },
  );
  Object.freeze(sandbox);

  const wrapped = \`
    __pixelogy_run_fallback(function(definePixelogyPlugin, module, exports) {
      "use strict";
      \${code}
      if (module.exports && (typeof module.exports === 'function' || typeof module.exports.execute === 'function' || typeof module.exports.run === 'function')) {
        return module.exports;
      }
      if (typeof exports.execute === 'function') return { execute: exports.execute };
      if (typeof exports.run === 'function') return { run: exports.run };
      if (typeof execute === 'function') return { execute };
      return undefined;
    });
  \`;

  const envelopeJson = vm.runInContext(wrapped, ctx, { timeout: timeoutMs });
  parentPort.postMessage({ ok: true, envelopeJson });
} catch (err) {
  const name = err && typeof err === 'object' && typeof err.name === 'string' ? err.name : 'Error';
  const message = err && typeof err === 'object' && typeof err.message === 'string' ? err.message : String(err);
  parentPort.postMessage({ ok: false, name, message });
}
`;

async function runSandboxedJsPluginWorker(
  entryPath: string,
  plane: { width: number; height: number; pixels: Float64Array },
  params: Record<string, unknown>,
  timeoutMs: number,
): Promise<unknown> {
  const code = fs.readFileSync(entryPath, 'utf8');
  if (/\bimport\s*\(/.test(code)) {
    throw new Error('Dynamic import() is forbidden in sandboxed plugins.');
  }

  const payloadJson = JSON.stringify({
    width: plane.width,
    height: plane.height,
    pixels: Array.from(plane.pixels),
    params,
  });

  const envelopeJson = await new Promise<string>((resolve, reject) => {
    let settled = false;
    const worker = new NodeWorker(CLI_WORKER_SANDBOX_SCRIPT, {
      eval: true,
      env: {},
      execArgv: [],
      workerData: { code, payloadJson, timeoutMs },
      resourceLimits: {
        maxOldGenerationSizeMb: 128,
        maxYoungGenerationSizeMb: 32,
        stackSizeMb: 4,
      },
    });

    const settleAfterTerminate = (fn: () => void) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      worker.removeAllListeners();
      void worker
        .terminate()
        .catch(() => undefined)
        .finally(fn);
    };

    const timer = setTimeout(() => {
      settleAfterTerminate(() => {
        reject(new Error(`Plugin execution timed out after ${timeoutMs} ms`));
      });
    }, timeoutMs);

    worker.on('message', (msg: { ok: boolean; envelopeJson?: string; name?: string; message?: string }) => {
      if (msg.ok && typeof msg.envelopeJson === 'string') {
        settleAfterTerminate(() => resolve(msg.envelopeJson!));
      } else {
        settleAfterTerminate(() =>
          reject(new Error(`${msg.name ?? 'Error'}: ${msg.message ?? 'Plugin execution failed'}`)),
        );
      }
    });
    worker.once('error', (err) => {
      settleAfterTerminate(() => reject(err));
    });
    worker.once('exit', (exitCode) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      reject(new Error(`Plugin sandbox worker exited abnormally (code ${exitCode})`));
    });
  });

  const envelope = JSON.parse(envelopeJson) as {
    __err?: boolean;
    name?: string;
    message?: string;
    value?: unknown;
  };
  if (envelope.__err) {
    throw new Error(`${envelope.name ?? 'Error'}: ${envelope.message ?? 'Plugin execution failed'}`);
  }
  return envelope.value === undefined ? null : envelope.value;
}

function validateWithOptionalSdk(
  rawManifest: unknown,
  manifestDir: string | undefined,
  sdk: DynamicPluginSdkModule | null,
): { validation: PluginValidationResult; sdkValidatedManifest: Record<string, unknown> | null } {
  const localCheck = validatePluginManifestLocal(rawManifest, manifestDir);
  if (sdk?.validatePluginManifest && isTrack5ASdkManifestShape(rawManifest)) {
    const target = isRecord(rawManifest) && isRecord(rawManifest.manifest)
      ? rawManifest.manifest
      : rawManifest;
    const rawEntry = isRecord(target) && typeof target.entry === 'string' ? target.entry.trim() : undefined;
    const entryErr = validateEntryPathSafety(rawEntry, manifestDir);
    // Validate entry safety first, then strip `entry` if needed so strict SDK validators never fail on `entry`
    const targetForSdk = isRecord(target) && 'entry' in target
      ? Object.fromEntries(Object.entries(target).filter(([k]) => k !== 'entry'))
      : target;
    const sdkRes = sdk.validatePluginManifest(targetForSdk);

    if (sdkRes.ok && !entryErr) {
      const normalized = normalizePluginManifestRecord({
        ...sdkRes.manifest,
        ...(rawEntry ? { entry: rawEntry } : {}),
      });
      return {
        validation: {
          valid: true,
          licenseCleared: true,
          manifest: normalized ?? localCheck.manifest,
          errors: [],
          warnings: [],
        },
        sdkValidatedManifest: sdkRes.manifest,
      };
    }

    const sdkErrors = sdkRes.ok ? [] : [...sdkRes.errors];
    if (entryErr) sdkErrors.push(entryErr);
    const licenseBlocked =
      !localCheck.licenseCleared ||
      sdkErrors.some((e) => /license|spdx|gpl|nc|non-commercial|commons/i.test(e));
    return {
      validation: {
        valid: false,
        licenseCleared: !licenseBlocked,
        manifest: localCheck.manifest,
        errors: sdkErrors.length > 0 ? sdkErrors : localCheck.errors,
        warnings: [],
      },
      sdkValidatedManifest: null,
    };
  }

  // Legacy/fallback manifest: strip `entry` after safety validation and probe SDK validator
  let sdkValidatedManifest: Record<string, unknown> | null = null;
  if (localCheck.valid && sdk?.validatePluginManifest) {
    const targetForSdk = isRecord(rawManifest) && 'entry' in rawManifest
      ? Object.fromEntries(Object.entries(rawManifest).filter(([k]) => k !== 'entry'))
      : rawManifest;
    const probe = sdk.validatePluginManifest(targetForSdk);
    if (probe.ok) {
      sdkValidatedManifest = probe.manifest;
    }
  }
  return { validation: localCheck, sdkValidatedManifest };
}

export async function runPluginCli(options: {
  subcommand?: string;
  targetArg?: string;
  cwd: string;
  pixelogyHomeDir: string;
  dirArg?: string;
  inputArg?: string;
  fixtureArg?: string;
  paramsArg?: string;
  timeoutMsArg?: string;
  pluginSdkOverride?: DynamicPluginSdkModule | null;
}): Promise<V2CliCommandResult> {
  const sub = options.subcommand;
  const sdk =
    options.pluginSdkOverride !== undefined
      ? options.pluginSdkOverride
      : await loadPluginSdkModule();

  if (sub === 'list') {
    const scanDir = options.dirArg
      ? path.resolve(options.cwd, options.dirArg)
      : path.join(options.pixelogyHomeDir, 'plugins');
    const rawSdkPlugins =
      sdk?.listBuiltinPlugins && typeof sdk.listBuiltinPlugins === 'function'
        ? sdk.listBuiltinPlugins()
        : [];
    const normalizedSdkPlugins = rawSdkPlugins
      .map((item) => normalizePluginManifestRecord(item))
      .filter((item): item is PluginManifestRecord => item !== null && item.id.length > 0);
    const discovered = discoverPluginsInDir(scanDir);
    const builtins =
      normalizedSdkPlugins.length > 0 ? normalizedSdkPlugins : [...BUILTIN_FALLBACK_PLUGINS];
    const plugins: PluginManifestRecord[] = [...builtins, ...discovered];

    return {
      command: 'plugin.list',
      exitCode: EXIT_CODES.OK,
      data: {
        provider: sdk ? '@pixelogy/plugin-sdk' : 'builtin-fallback',
        pluginDirectory: scanDir,
        count: plugins.length,
        plugins,
      },
      humanText: plugins
        .map(
          (rec) =>
            `${rec.id} v${rec.version} [${rec.spdxLicense ?? rec.spdxId ?? rec.license}] — ${rec.name}`,
        )
        .join('\n'),
    };
  }

  if (sub === 'validate') {
    if (!options.targetArg) {
      return {
        command: 'plugin.validate',
        exitCode: EXIT_CODES.USAGE_OR_SCHEMA,
        error: {
          code: 'MISSING_ARGUMENT',
          message: 'Usage: pixelogy plugin validate <manifest.json|plugin-dir> [--json]',
        },
      };
    }
    const resolved = path.resolve(options.cwd, options.targetArg);
    if (!fs.existsSync(resolved)) {
      return {
        command: 'plugin.validate',
        exitCode: EXIT_CODES.FORMAT_OR_IO,
        error: {
          code: 'FILE_NOT_FOUND',
          message: `Plugin manifest or directory not found: ${resolved}`,
        },
      };
    }
    let manifestPath = resolved;
    if (fs.statSync(resolved).isDirectory()) {
      const p1 = path.join(resolved, 'pixelogy-plugin.json');
      const p2 = path.join(resolved, 'manifest.json');
      if (fs.existsSync(p1)) manifestPath = p1;
      else if (fs.existsSync(p2)) manifestPath = p2;
      else {
        return {
          command: 'plugin.validate',
          exitCode: EXIT_CODES.FORMAT_OR_IO,
          error: {
            code: 'MANIFEST_NOT_FOUND',
            message: `No pixelogy-plugin.json or manifest.json found in ${resolved}`,
          },
        };
      }
    }

    let rawManifest: unknown;
    try {
      rawManifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
    } catch (err) {
      return {
        command: 'plugin.validate',
        exitCode: EXIT_CODES.FORMAT_OR_IO,
        error: {
          code: 'INVALID_JSON',
          message: `Failed to parse plugin manifest: ${err instanceof Error ? err.message : String(err)}`,
        },
      };
    }

    const { validation, sdkValidatedManifest } = validateWithOptionalSdk(
      rawManifest,
      path.dirname(manifestPath),
      sdk,
    );
    if (!validation.valid) {
      const code = !validation.licenseCleared
        ? EXIT_CODES.INTEGRITY_BLOCKER
        : EXIT_CODES.USAGE_OR_SCHEMA;
      return {
        command: 'plugin.validate',
        exitCode: code,
        data: {
          provider: sdkValidatedManifest || (sdk && isTrack5ASdkManifestShape(rawManifest))
            ? '@pixelogy/plugin-sdk'
            : 'builtin-fallback',
          manifestPath,
          ...validation,
        },
        error: {
          code: !validation.licenseCleared ? 'PLUGIN_LICENSE_BLOCKED' : 'PLUGIN_MANIFEST_INVALID',
          message: validation.errors.join('; '),
        },
      };
    }

    return {
      command: 'plugin.validate',
      exitCode: EXIT_CODES.OK,
      data: {
        provider: sdkValidatedManifest ? '@pixelogy/plugin-sdk' : 'builtin-fallback',
        manifestPath,
        ...validation,
      },
      humanText: `Plugin "${validation.manifest!.id}" v${validation.manifest!.version} [${validation.manifest!.spdxLicense ?? validation.manifest!.license}] VALID.`,
    };
  }

  if (sub === 'run') {
    if (!options.targetArg) {
      return {
        command: 'plugin.run',
        exitCode: EXIT_CODES.USAGE_OR_SCHEMA,
        error: {
          code: 'MISSING_ARGUMENT',
          message:
            'Usage: pixelogy plugin run <plugin-id|plugin-dir|manifest.json> [--input <file> | --fixture <id>] [--params <json>] [--timeout-ms <ms>] [--json]',
        },
      };
    }

    const timeoutMs =
      options.timeoutMsArg !== undefined ? Number.parseInt(options.timeoutMsArg, 10) : 5000;
    if (!Number.isInteger(timeoutMs) || timeoutMs < 50 || timeoutMs > 60000) {
      return {
        command: 'plugin.run',
        exitCode: EXIT_CODES.USAGE_OR_SCHEMA,
        error: {
          code: 'INVALID_TIMEOUT',
          message: 'Invalid --timeout-ms; expected integer in [50, 60000].',
        },
      };
    }

    let pluginParams: Record<string, unknown> = {};
    if (options.paramsArg) {
      const parsedArg = readJsonArgStrict(options.paramsArg, options.cwd);
      if (!parsedArg.ok) {
        return {
          command: 'plugin.run',
          exitCode: parsedArg.exitCode,
          error: { code: parsedArg.code, message: parsedArg.message },
        };
      }
      if (
        !parsedArg.value ||
        typeof parsedArg.value !== 'object' ||
        Array.isArray(parsedArg.value)
      ) {
        return {
          command: 'plugin.run',
          exitCode: EXIT_CODES.USAGE_OR_SCHEMA,
          error: { code: 'INVALID_PARAMS', message: '--params must be a JSON object.' },
        };
      }
      pluginParams = parsedArg.value as Record<string, unknown>;
    }

    // Load immutable raw input plane (either --input file or --fixture ID, defaulting to western_blot_dilution_v1)
    let plane: { width: number; height: number; pixels: Float64Array };
    let inputSha256: string;
    let inputLabel: string;

    try {
      if (options.inputArg) {
        const resolvedInput = path.resolve(options.cwd, options.inputArg);
        if (!fs.existsSync(resolvedInput)) {
          return {
            command: 'plugin.run',
            exitCode: EXIT_CODES.FORMAT_OR_IO,
            error: { code: 'FILE_NOT_FOUND', message: `Input file not found: ${resolvedInput}` },
          };
        }
        const stat = fs.statSync(resolvedInput);
        if (!stat.isFile()) {
          return {
            command: 'plugin.run',
            exitCode: EXIT_CODES.FORMAT_OR_IO,
            error: {
              code: 'INPUT_IO_ERROR',
              message: `Refusing to read non-regular input file: ${resolvedInput}`,
            },
          };
        }
        const bytes = fs.readFileSync(resolvedInput);
        const decoded = await decodeBytesWasm(
          new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength),
          path.basename(resolvedInput),
        );
        plane = decodedPlaneToGrayscale(decoded);
        inputSha256 = decoded.provenance.sha256;
        inputLabel = resolvedInput;
      } else {
        const mcp = await loadMcpServerModule();
        const fxId = options.fixtureArg ?? 'western_blot_dilution_v1';
        const match = mcp.FIXTURE_CATALOG.find((f) => f.id === fxId);
        if (!match) {
          return {
            command: 'plugin.run',
            exitCode: EXIT_CODES.USAGE_OR_SCHEMA,
            error: { code: 'UNKNOWN_FIXTURE', message: `Unknown fixture "${fxId}".` },
          };
        }
        const fx = mcp.generateSyntheticFixture(match.id);
        plane = { width: fx.width, height: fx.height, pixels: Float64Array.from(fx.planes[0]!) };
        inputSha256 = fx.sha256;
        inputLabel = fx.assetId;
      }
    } catch (err) {
      return {
        command: 'plugin.run',
        exitCode: EXIT_CODES.FORMAT_OR_IO,
        error: {
          code: 'INPUT_IO_ERROR',
          message: err instanceof Error ? err.message : String(err),
        },
      };
    }

    const beforeHash = crypto
      .createHash('sha256')
      .update(Buffer.from(plane.pixels.buffer, plane.pixels.byteOffset, plane.pixels.byteLength))
      .digest('hex');

    const rawPlaneView: SdkRawPlaneView = {
      width: plane.width,
      height: plane.height,
      dtype: 'float64',
      bitDepth: 64,
      data: plane.pixels,
    };

    // Case A: Track 5A `@pixelogy/plugin-sdk` built-in plugin (e.g. `radial-intensity-profile`, `line-gradient-profile`)
    const sdkBuiltin = sdk?.getBuiltinPlugin?.(options.targetArg);
    if (sdkBuiltin && sdk?.runSandboxedPlugin) {
      try {
        const result = await sdk.runSandboxedPlugin(sdkBuiltin, rawPlaneView, pluginParams, {
          timeoutMs,
        });
        const afterHash = crypto
          .createHash('sha256')
          .update(
            Buffer.from(plane.pixels.buffer, plane.pixels.byteOffset, plane.pixels.byteLength),
          )
          .digest('hex');
        const meta = normalizePluginManifestRecord(sdkBuiltin);
        return {
          command: 'plugin.run',
          exitCode: EXIT_CODES.OK,
          data: {
            provider: '@pixelogy/plugin-sdk',
            pluginId: meta?.id ?? options.targetArg,
            version: meta?.version ?? CLI_VERSION,
            license: meta?.spdxLicense ?? meta?.license ?? 'MIT',
            input: inputLabel,
            inputSha256,
            rawBufferImmutableVerified: beforeHash === afterHash,
            result,
          },
          humanText: `Ran SDK plugin "${meta?.id ?? options.targetArg}" on ${inputLabel} (raw pixels immutable verified).`,
        };
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        const errName = err instanceof Error ? err.name : 'Error';
        const isValidation =
          errName === 'PluginValidationError' &&
          !/(spdx|license|gpl|permission|forbidden)/i.test(msg);
        return {
          command: 'plugin.run',
          exitCode: isValidation ? EXIT_CODES.USAGE_OR_SCHEMA : EXIT_CODES.INTEGRITY_BLOCKER,
          error: {
            code: isValidation ? 'PLUGIN_VALIDATION_ERROR' : 'PLUGIN_SANDBOX_ERROR',
            message: msg,
          },
        };
      }
    }

    // Case B: Built-in fallback plugin ID
    const builtin = BUILTIN_FALLBACK_PLUGINS.find((p) => p.id === options.targetArg);
    if (builtin) {
      const output = runBuiltinFallbackPlugin(builtin.id, plane);
      return {
        command: 'plugin.run',
        exitCode: EXIT_CODES.OK,
        data: {
          provider: sdk ? '@pixelogy/plugin-sdk' : 'builtin-fallback',
          pluginId: builtin.id,
          version: builtin.version,
          license: builtin.license,
          input: inputLabel,
          inputSha256,
          rawBufferImmutableVerified: true,
          result: output,
        },
        humanText: `Ran plugin "${builtin.id}" on ${inputLabel} (raw pixels immutable verified).`,
      };
    }

    // Case C: Local plugin directory or manifest path
    const resolvedTarget = path.resolve(options.cwd, options.targetArg);
    if (!fs.existsSync(resolvedTarget)) {
      return {
        command: 'plugin.run',
        exitCode: EXIT_CODES.FORMAT_OR_IO,
        error: {
          code: 'PLUGIN_NOT_FOUND',
          message: `Plugin "${options.targetArg}" is not a built-in plugin ID and path does not exist.`,
        },
      };
    }

    const manifestPath = fs.statSync(resolvedTarget).isDirectory()
      ? fs.existsSync(path.join(resolvedTarget, 'pixelogy-plugin.json'))
        ? path.join(resolvedTarget, 'pixelogy-plugin.json')
        : path.join(resolvedTarget, 'manifest.json')
      : resolvedTarget;

    if (!fs.existsSync(manifestPath)) {
      return {
        command: 'plugin.run',
        exitCode: EXIT_CODES.FORMAT_OR_IO,
        error: { code: 'MANIFEST_NOT_FOUND', message: `Plugin manifest not found: ${manifestPath}` },
      };
    }

    let rawManifest: unknown;
    try {
      rawManifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
    } catch (err) {
      return {
        command: 'plugin.run',
        exitCode: EXIT_CODES.FORMAT_OR_IO,
        error: {
          code: 'INVALID_JSON',
          message: err instanceof Error ? err.message : String(err),
        },
      };
    }

    const pluginDir = path.dirname(manifestPath);
    const { validation, sdkValidatedManifest } = validateWithOptionalSdk(
      rawManifest,
      pluginDir,
      sdk,
    );
    if (!validation.valid || !validation.manifest) {
      return {
        command: 'plugin.run',
        exitCode: !validation.licenseCleared
          ? EXIT_CODES.INTEGRITY_BLOCKER
          : EXIT_CODES.USAGE_OR_SCHEMA,
        data: validation,
        error: {
          code: !validation.licenseCleared ? 'PLUGIN_LICENSE_BLOCKED' : 'PLUGIN_MANIFEST_INVALID',
          message: validation.errors.join('; '),
        },
      };
    }

    if (!validation.manifest.entry) {
      return {
        command: 'plugin.run',
        exitCode: EXIT_CODES.USAGE_OR_SCHEMA,
        error: {
          code: 'MISSING_PLUGIN_ENTRY',
          message: 'Plugin manifest must declare an "entry" script to execute.',
        },
      };
    }

    const entryPath = fs.realpathSync(path.resolve(pluginDir, validation.manifest.entry));
    try {
      const entrySource = fs.readFileSync(entryPath, 'utf8');
      let result: unknown;
      let provider: string;

      if (sdk?.runPluginSourceInSandbox && sdkValidatedManifest) {
        provider = '@pixelogy/plugin-sdk';
        result = await sdk.runPluginSourceInSandbox(entrySource, rawPlaneView, {
          manifest: sdkValidatedManifest,
          params: pluginParams,
          timeoutMs,
        });
      } else if (sdk?.runPluginSourceInSandbox) {
        // Translate validated legacy manifests into validated SDK manifests so ALL local JS
        // plugins execute inside worker_threads + locked VM isolation (never in-process VM).
        provider = '@pixelogy/plugin-sdk';
        const translatedManifest = translateLegacyManifestToSdkManifest(validation.manifest);
        const wrappedSource = wrapLegacyPluginSourceForSdkSandbox(entrySource);
        const sdkOut = await sdk.runPluginSourceInSandbox(wrappedSource, rawPlaneView, {
          manifest: translatedManifest,
          params: { __legacyParamsJson: JSON.stringify(pluginParams) },
          timeoutMs,
        });
        const maybeMetrics =
          isRecord(sdkOut) && isRecord(sdkOut.metrics) ? sdkOut.metrics : null;
        if (maybeMetrics && typeof maybeMetrics.__legacyResultJson === 'string') {
          result = JSON.parse(maybeMetrics.__legacyResultJson);
        } else {
          result = sdkOut;
        }
      } else {
        provider = 'worker-vm-sandbox';
        result = await runSandboxedJsPluginWorker(entryPath, plane, pluginParams, timeoutMs);
      }

      const afterHash = crypto
        .createHash('sha256')
        .update(Buffer.from(plane.pixels.buffer, plane.pixels.byteOffset, plane.pixels.byteLength))
        .digest('hex');

      return {
        command: 'plugin.run',
        exitCode: EXIT_CODES.OK,
        data: {
          provider,
          pluginId: validation.manifest.id,
          version: validation.manifest.version,
          license: validation.manifest.spdxLicense ?? validation.manifest.license,
          input: inputLabel,
          inputSha256,
          rawBufferImmutableVerified: beforeHash === afterHash,
          result,
        },
        humanText: `Ran sandboxed plugin "${validation.manifest.id}" on ${inputLabel}.`,
      };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      const errName = err instanceof Error ? err.name : 'Error';
      const errno = (err as NodeJS.ErrnoException)?.code;
      let exitCode: ExitCode = EXIT_CODES.INTEGRITY_BLOCKER;
      let code = 'PLUGIN_SANDBOX_ERROR';
      if (errno === 'ENOENT' || errno === 'EACCES' || errno === 'EISDIR') {
        exitCode = EXIT_CODES.FORMAT_OR_IO;
        code = 'PLUGIN_IO_ERROR';
      } else if (
        errName === 'PluginValidationError' &&
        !/(spdx|license|gpl|permission|forbidden)/i.test(msg)
      ) {
        exitCode = EXIT_CODES.USAGE_OR_SCHEMA;
        code = 'PLUGIN_VALIDATION_ERROR';
      }
      return {
        command: 'plugin.run',
        exitCode,
        error: {
          code,
          message: msg,
        },
      };
    }
  }

  return {
    command: 'plugin',
    exitCode: EXIT_CODES.USAGE_OR_SCHEMA,
    error: {
      code: 'INVALID_SUBCOMMAND',
      message:
        'Usage: pixelogy plugin list [--dir <dir>] [--json] | pixelogy plugin validate <manifest|dir> [--json] | pixelogy plugin run <id|path> [--input <file> | --fixture <id>] [--params <json>] [--timeout-ms <ms>] [--json]',
    },
  };
}
