import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import {
  decodeBytesWasm,
  describePixelClassifierFeaturesWasm,
  detectBlotSpliceSeamsWasm,
  predictPixelClassifierWasm,
  runAnalyze2dPageDigeWasm,
  runAnalyzeCytokineArrayWasm,
  runAnalyzeEmsaWasm,
  runAnalyzeTlcPlateWasm,
  runArenaBehaviorWasm,
  runBeatKineticsWasm,
  runBrightfieldStainWasm,
  runCasaMotilityStackWasm,
  runCasaMotilityWasm,
  runColonyScreeningGfpWasm,
  runColonyScreeningXGalWasm,
  runCometAssayWasm,
  runContactAngleWasm,
  runDeconv2dWasm,
  runDeconv3dWasm,
  runDeconvCustomPsfWasm,
  runDendriticSpinesWasm,
  runEliSpotWasm,
  runEmMitochondriaWasm,
  runFftDSpacingWasm,
  runFishDotsWasm,
  runFitHillIsothermWasm,
  runFlimDecayWasm,
  runFlimPhasorWasm,
  runFrangiVesselness2dWasm,
  runFrangiVesselness3dWasm,
  runFrapStackWasm,
  runFrapTracesWasm,
  runHemocytometerWasm,
  runIhcScoringWasm,
  runIvisFluxWasm,
  runKirbyBauerWasm,
  runMeasureObjects3dWasm,
  runMicroCtBoneWasm,
  runMicrofluidicDropletsWasm,
  runMiniscopeCnmfWasm,
  runMyelinGRatioWasm,
  runOrganoidViabilityWasm,
  runPlantMorphologyWasm,
  runSegmentObjects3dWasm,
  runSmlmDbscanWasm,
  runSmlmFrcWasm,
  runStereologyCavalieriCountsWasm,
  runStereologyCavalieriMasksWasm,
  runStereologyFractionatorWasm,
  runTranswellInvasionWasm,
  runTumorVolume3dWasm,
  runVesiclesNanoparticlesWasm,
  runViralPlaqueWasm,
  scanManuscriptPanelsWasm,
  trainAndPredictPixelClassifierSamplesWasm,
  trainAndPredictPixelClassifierWasm,
  trainPixelClassifierFromMaskWasm,
  trainPixelClassifierFromSamplesWasm,
  type ArenaBehaviorParams,
  type ArenaZone,
  type BeatKineticsParams,
  type BrightfieldStainParams,
  type BrushSample,
  type CasaParams,
  type CasaStackParams,
  type CasaTrackInput,
  type CavalieriParams,
  type CavalieriSectionInput,
  type ColonyScreeningParams,
  type CometAssayParams,
  type ContactAngleParams,
  type CytokineArrayParams,
  type DecodedImageResult,
  type DeconvParams,
  type DendriticSpineParams,
  type DigeParams,
  type EliSpotParams,
  type EmMitoParams,
  type EmsaParams,
  type FftDSpacingParams,
  type FishDotsParams,
  type FlimDecayParams,
  type FlimPhasorParams,
  type FractionatorParams,
  type FractionatorSectionInput,
  type FrangiParams,
  type FrapParams,
  type HemocytometerParams,
  type IhcScoringParams,
  type IvisFluxParams,
  type KirbyBauerParams,
  type ManuscriptPanelInput,
  type ManuscriptScanParams,
  type MicroCtBoneParams,
  type MicrofluidicDropletParams,
  type MiniscopeCnmfParams,
  type MyelinGRatioParams,
  type Objects3dParams,
  type OrganoidViabilityParams,
  type PixelClassifierFeatureConfig,
  type PixelClassifierParams,
  type PlantMorphologyParams,
  type PrivacyPolicy,
  type PsfSpec,
  type SmlmDbscanParams,
  type SmlmFrcParams,
  type SpliceSeamParams,
  type TlcParams,
  type TranswellInvasionParams,
  type TumorVolume3dParams,
  type VesicleNanoparticleParams,
  type ViralPlaqueParams,
} from '@pixelogy/data';
import type { LoadedImageAsset, PixelogyMcpState } from './engine.js';
import {
  loadMcpModelCatalogModule,
  type McpModelCatalogModule,
  type McpModelTier,
  type McpOnnxModelEntry,
} from './models-loader.js';
import {
  PRIVACY_PIXEL_REDACTED,
  evaluatePixelEgress,
  redactFilePath,
  scrubMetadataRecord,
} from './privacy.js';
import { assertWorkspacePathAllowed } from './security.js';
import type { RegisteredTool, ToolHandlerRuntime } from './tools.js';
import type { JsonSchemaObject } from './types.js';

export const V2_RUO_NOTICE = 'Research Use Only — Not for Clinical Diagnosis (RUO)' as const;

export const V2_MCP_TOOL_NAMES = [
  'pixelogy_scan_manuscript',
  'pixelogy_deconvolve',
  'pixelogy_objects_3d',
  'pixelogy_vesselness',
  'pixelogy_classify_pixels',
  'pixelogy_molbio_analyze',
  'pixelogy_cellbio_analyze',
  'pixelogy_microbio_analyze',
  'pixelogy_pathology_analyze',
  'pixelogy_em_analyze',
  'pixelogy_physiology_analyze',
  'pixelogy_preclinical_analyze',
  'pixelogy_biophysics_analyze',
  'pixelogy_models_list',
  'pixelogy_models_inspect',
] as const;

export type V2McpToolName = (typeof V2_MCP_TOOL_NAMES)[number];

const SCHEMA_2020_12 = 'https://json-schema.org/draft/2020-12/schema';

function objSchema(
  properties: Record<string, unknown>,
  required?: string[],
): JsonSchemaObject {
  return {
    $schema: SCHEMA_2020_12,
    type: 'object',
    properties,
    ...(required && required.length > 0 ? { required } : {}),
    additionalProperties: false,
  };
}

function v2InputSchema(
  properties: Record<string, unknown>,
  required?: string[],
): JsonSchemaObject {
  return objSchema(
    {
      ...properties,
      includePreviewPng: {
        type: 'boolean',
        description:
          'Optional pixel preview flag (HARD-BLOCKED under metrics_only_redaction & non-loopback airgapped_local_only).',
      },
      includeRawPixels: {
        type: 'boolean',
        description:
          'Optional raw pixel output flag (HARD-BLOCKED under metrics_only_redaction & non-loopback airgapped_local_only).',
      },
    },
    required,
  );
}

const READ_ONLY_LOCAL_ANNOTATIONS = {
  readOnlyHint: true,
  idempotentHint: true,
  destructiveHint: false,
  openWorldHint: false,
} as const;

/**
 * Guard any explicit request for raw pixel/preview egress against the 3-tier Privacy Shield.
 * By default, all V2 tools return only structured numeric metrics, bounding boxes, and SHA-256
 * digests (zero raw pixel egress), so they work seamlessly in air-gapped & metrics-only modes.
 */
function checkExplicitPixelRequest(
  args: Record<string, unknown>,
  runtime: ToolHandlerRuntime,
): {
  blocked: boolean;
  outcome?: {
    isError: true;
    pixelBlockEmitted: false;
    auditOutcome: 'privacy_pixel_redacted';
    structuredContent: Record<string, unknown>;
  };
} {
  const wantsPixels = Boolean(args.includePreviewPng) || Boolean(args.includeRawPixels);
  if (!wantsPixels) {
    return { blocked: false };
  }
  const decision = evaluatePixelEgress(runtime.policy, {
    isLocalLoopbackVisionCaller: runtime.ctx.isLocalLoopbackVisionCaller,
  });
  if (!decision.allowed) {
    return {
      blocked: true,
      outcome: {
        isError: true,
        pixelBlockEmitted: false,
        auditOutcome: 'privacy_pixel_redacted',
        structuredContent: {
          redacted: true,
          code: PRIVACY_PIXEL_REDACTED,
          privacyTier: runtime.policy.tier,
          reason: decision.reason,
        },
      },
    };
  }
  return { blocked: false };
}

function asNumberArray(value: unknown, label: string): number[] {
  if (Array.isArray(value)) {
    return value.map((v) => Number(v));
  }
  if (ArrayBuffer.isView(value)) {
    return Array.from(value as unknown as ArrayLike<number>, Number);
  }
  throw new Error(`Expected numeric array for "${label}".`);
}

function asOptionalNumberArray(value: unknown): number[] | undefined {
  if (value === undefined || value === null) return undefined;
  return asNumberArray(value, 'array');
}

function asPositiveInt(value: unknown, label: string): number {
  const n = typeof value === 'number' ? Math.floor(value) : Number.NaN;
  if (!Number.isInteger(n) || n <= 0) {
    throw new Error(`Expected positive integer for "${label}".`);
  }
  return n;
}

function decodedPlaneToGrayscaleF64(decoded: DecodedImageResult, planeIndex = 0): {
  width: number;
  height: number;
  pixels: Float64Array;
} {
  const plane = decoded.planes[Math.min(decoded.planes.length - 1, Math.max(0, planeIndex))];
  if (!plane) {
    throw new Error('Decoded image has zero planes.');
  }
  const w = plane.meta.width;
  const h = plane.meta.height;
  const spp = Math.max(1, plane.meta.samples_per_pixel || 1);
  const src = plane.pixels;
  const out = new Float64Array(w * h);
  if (spp === 1) {
    for (let i = 0; i < w * h; i += 1) {
      out[i] = src[i] ?? 0;
    }
  } else if (spp >= 3) {
    for (let i = 0; i < w * h; i += 1) {
      const base = i * spp;
      out[i] = 0.2126 * (src[base] ?? 0) + 0.7152 * (src[base + 1] ?? 0) + 0.0722 * (src[base + 2] ?? 0);
    }
  } else {
    for (let i = 0; i < w * h; i += 1) {
      out[i] = src[i * spp] ?? 0;
    }
  }
  return { width: w, height: h, pixels: out };
}

function decodedImageToRgbF32(decoded: DecodedImageResult): {
  width: number;
  height: number;
  r: Float32Array;
  g: Float32Array;
  b: Float32Array;
} {
  const p0 = decoded.planes[0];
  if (!p0) {
    throw new Error('Decoded image has zero planes.');
  }
  const w = p0.meta.width;
  const h = p0.meta.height;
  const spp = Math.max(1, p0.meta.samples_per_pixel || 1);
  const n = w * h;
  const r = new Float32Array(n);
  const g = new Float32Array(n);
  const b = new Float32Array(n);
  if (spp >= 3) {
    const src = p0.pixels;
    for (let i = 0; i < n; i += 1) {
      const base = i * spp;
      r[i] = src[base] ?? 0;
      g[i] = src[base + 1] ?? 0;
      b[i] = src[base + 2] ?? 0;
    }
    return { width: w, height: h, r, g, b };
  }
  if (decoded.planes.length >= 3) {
    const pr = decoded.planes[0]!.pixels;
    const pg = decoded.planes[1]!.pixels;
    const pb = decoded.planes[2]!.pixels;
    for (let i = 0; i < n; i += 1) {
      r[i] = pr[i] ?? 0;
      g[i] = pg[i] ?? 0;
      b[i] = pb[i] ?? 0;
    }
    return { width: w, height: h, r, g, b };
  }
  throw new Error('RGB analysis requires an interleaved 3-sample or 3-channel image.');
}

const MAX_WASM_FILE_BYTES = 512 * 1024 * 1024; // 512 MiB cap before reading into Node/WASM memory

async function decodeLocalFileWasm(
  filePath: string,
  workspaceRoot?: string,
): Promise<DecodedImageResult> {
  const resolved = assertWorkspacePathAllowed(filePath, workspaceRoot);
  if (!fs.existsSync(resolved)) {
    throw new Error(`Image file not found: ${resolved}`);
  }
  const stat = fs.statSync(resolved);
  if (!stat.isFile()) {
    throw new Error(
      `Refusing to decode non-regular file (device node, FIFO, directory, or socket): ${resolved}`,
    );
  }
  if (stat.size > MAX_WASM_FILE_BYTES) {
    throw new Error(
      `Image file size (${stat.size} bytes) exceeds 512 MiB WASM decode safety limit: ${resolved}`,
    );
  }
  const bytes = fs.readFileSync(resolved);
  return decodeBytesWasm(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength), path.basename(resolved));
}

function assetPlaneToFloat64(asset: LoadedImageAsset, channelIndex = 0): Float64Array {
  const idx = Math.min(asset.planes.length - 1, Math.max(0, Math.floor(channelIndex)));
  const plane = asset.planes[idx]!;
  const out = new Float64Array(plane.length);
  for (let i = 0; i < plane.length; i += 1) {
    out[i] = plane[i]!;
  }
  return out;
}

async function resolveMultiPlane2d(
  args: Record<string, unknown>,
  state: PixelogyMcpState,
  workspaceRoot?: string,
): Promise<{ width: number; height: number; planes: Float64Array[]; sha256?: string }> {
  if (typeof args.filePath === 'string') {
    const decoded = await decodeLocalFileWasm(args.filePath, workspaceRoot);
    if (decoded.planes.length === 0) {
      throw new Error('Decoded image has zero planes.');
    }
    const p0 = decoded.planes[0]!;
    const width = p0.meta.width;
    const height = p0.meta.height;
    if (decoded.planes.length === 1 && p0.meta.samples_per_pixel >= 3) {
      const spp = p0.meta.samples_per_pixel;
      const n = width * height;
      const planes: Float64Array[] = [];
      for (let c = 0; c < spp; c += 1) {
        const ch = new Float64Array(n);
        for (let i = 0; i < n; i += 1) ch[i] = p0.pixels[i * spp + c] ?? 0;
        planes.push(ch);
      }
      return { width, height, planes, sha256: decoded.provenance.sha256 };
    }
    const planes = decoded.planes.map((_, idx) => decodedPlaneToGrayscaleF64(decoded, idx).pixels);
    return { width, height, planes, sha256: decoded.provenance.sha256 };
  }
  const asset = state.getAsset(typeof args.assetId === 'string' ? args.assetId : undefined);
  const planes = asset.planes.map((_, idx) => assetPlaneToFloat64(asset, idx));
  return { width: asset.width, height: asset.height, planes, sha256: asset.sha256 };
}

/**
 * Derives a deterministic 4-connected integer instance mask (0 = background, 1..N = objects)
 * from a single intensity plane using a mean + k*std foreground threshold.
 */
function deriveConnectedLabelMask(
  pixels: ArrayLike<number>,
  width: number,
  height: number,
  stdFactor = 0.5,
): number[] {
  const n = width * height;
  let sum = 0;
  for (let i = 0; i < n; i += 1) sum += pixels[i] ?? 0;
  const mean = sum / Math.max(1, n);
  let varAcc = 0;
  for (let i = 0; i < n; i += 1) {
    const d = (pixels[i] ?? 0) - mean;
    varAcc += d * d;
  }
  const std = Math.sqrt(varAcc / Math.max(1, n));
  const threshold = mean + stdFactor * std;

  const labels = new Array<number>(n).fill(0);
  const queue = new Int32Array(n);
  let nextLabel = 0;

  for (let i = 0; i < n; i += 1) {
    if (labels[i] !== 0 || (pixels[i] ?? 0) <= threshold) continue;
    nextLabel += 1;
    let head = 0;
    let tail = 0;
    labels[i] = nextLabel;
    queue[tail++] = i;
    while (head < tail) {
      const idx = queue[head++]!;
      const x = idx % width;
      const y = Math.floor(idx / width);
      if (x > 0 && labels[idx - 1] === 0 && (pixels[idx - 1] ?? 0) > threshold) {
        labels[idx - 1] = nextLabel;
        queue[tail++] = idx - 1;
      }
      if (x + 1 < width && labels[idx + 1] === 0 && (pixels[idx + 1] ?? 0) > threshold) {
        labels[idx + 1] = nextLabel;
        queue[tail++] = idx + 1;
      }
      if (y > 0 && labels[idx - width] === 0 && (pixels[idx - width] ?? 0) > threshold) {
        labels[idx - width] = nextLabel;
        queue[tail++] = idx - width;
      }
      if (y + 1 < height && labels[idx + width] === 0 && (pixels[idx + width] ?? 0) > threshold) {
        labels[idx + width] = nextLabel;
        queue[tail++] = idx + width;
      }
    }
  }
  return labels;
}

async function resolveSinglePlane2d(
  args: Record<string, unknown>,
  state: PixelogyMcpState,
  arrayKey = 'image',
  workspaceRoot?: string,
): Promise<{ width: number; height: number; pixels: Float64Array; sha256?: string }> {
  if (args[arrayKey] !== undefined) {
    const width = asPositiveInt(args.width, 'width');
    const height = asPositiveInt(args.height, 'height');
    const pixels = Float64Array.from(asNumberArray(args[arrayKey], arrayKey));
    return { width, height, pixels };
  }
  if (typeof args.filePath === 'string') {
    const decoded = await decodeLocalFileWasm(args.filePath, workspaceRoot);
    const ch = typeof args.channelIndex === 'number' ? Math.floor(args.channelIndex) : 0;
    const plane = decodedPlaneToGrayscaleF64(decoded, ch);
    return { ...plane, sha256: decoded.provenance.sha256 };
  }
  const asset = state.getAsset(typeof args.assetId === 'string' ? args.assetId : undefined);
  const ch = typeof args.channelIndex === 'number' ? Math.floor(args.channelIndex) : 0;
  return {
    width: asset.width,
    height: asset.height,
    pixels: assetPlaneToFloat64(asset, ch),
    sha256: asset.sha256,
  };
}

async function resolveVolume3d(
  args: Record<string, unknown>,
  state: PixelogyMcpState,
  arrayKey = 'volume',
  workspaceRoot?: string,
): Promise<{ width: number; height: number; depth: number; volume: Float64Array; sha256?: string }> {
  if (args[arrayKey] !== undefined) {
    const width = asPositiveInt(args.width, 'width');
    const height = asPositiveInt(args.height, 'height');
    const depth = typeof args.depth === 'number' ? Math.floor(args.depth) : 1;
    const volume = Float64Array.from(asNumberArray(args[arrayKey], arrayKey));
    return { width, height, depth: Math.max(1, depth), volume };
  }
  if (typeof args.filePath === 'string') {
    const decoded = await decodeLocalFileWasm(args.filePath, workspaceRoot);
    const ch = typeof args.channelIndex === 'number' ? Math.floor(args.channelIndex) : 0;
    let slices = decoded.planes.filter((p) => p.meta.c === ch && p.meta.t === 0);
    if (slices.length === 0) slices = decoded.planes;
    slices.sort((a, b) => a.meta.z - b.meta.z);
    const width = slices[0]!.meta.width;
    const height = slices[0]!.meta.height;
    const depth = slices.length;
    const volume = new Float64Array(width * height * depth);
    for (let z = 0; z < depth; z += 1) {
      const g = decodedPlaneToGrayscaleF64({ ...decoded, planes: [slices[z]!] }, 0);
      volume.set(g.pixels, z * width * height);
    }
    return { width, height, depth, volume, sha256: decoded.provenance.sha256 };
  }
  const asset = state.getAsset(typeof args.assetId === 'string' ? args.assetId : undefined);
  const ch = typeof args.channelIndex === 'number' ? Math.floor(args.channelIndex) : 0;
  return {
    width: asset.width,
    height: asset.height,
    depth: 1,
    volume: assetPlaneToFloat64(asset, ch),
    sha256: asset.sha256,
  };
}

async function resolveRgbPlanes(
  args: Record<string, unknown>,
  state: PixelogyMcpState,
  workspaceRoot?: string,
): Promise<{ width: number; height: number; r: Float32Array; g: Float32Array; b: Float32Array; sha256?: string }> {
  if (args.r !== undefined && args.g !== undefined && args.b !== undefined) {
    const width = asPositiveInt(args.width, 'width');
    const height = asPositiveInt(args.height, 'height');
    return {
      width,
      height,
      r: Float32Array.from(asNumberArray(args.r, 'r')),
      g: Float32Array.from(asNumberArray(args.g, 'g')),
      b: Float32Array.from(asNumberArray(args.b, 'b')),
    };
  }
  if (typeof args.filePath === 'string') {
    const decoded = await decodeLocalFileWasm(args.filePath, workspaceRoot);
    const rgb = decodedImageToRgbF32(decoded);
    return { ...rgb, sha256: decoded.provenance.sha256 };
  }
  const asset = state.getAsset(typeof args.assetId === 'string' ? args.assetId : undefined);
  if (asset.planes.length < 3) {
    throw new Error('RGB analysis requires explicit r/g/b arrays, an RGB filePath, or a >=3-channel loaded asset.');
  }
  const n = asset.width * asset.height;
  const r = new Float32Array(n);
  const g = new Float32Array(n);
  const b = new Float32Array(n);
  const p0 = asset.planes[0]!;
  const p1 = asset.planes[1]!;
  const p2 = asset.planes[2]!;
  for (let i = 0; i < n; i += 1) {
    r[i] = p0[i]!;
    g[i] = p1[i]!;
    b[i] = p2[i]!;
  }
  return { width: asset.width, height: asset.height, r, g, b, sha256: asset.sha256 };
}

function sanitizePanelIdForPrivacy(panelId: string, policy: PrivacyPolicy): string {
  if (!policy.scrubPhiMetadata) {
    return panelId;
  }
  if (
    panelId.startsWith('/') ||
    panelId.startsWith('~/') ||
    panelId.startsWith('file://') ||
    /^[A-Za-z]:\\/.test(panelId) ||
    /\/(?:Users|home|scratch|work|projects|gpfs|lustre|nfs|storage)\//.test(panelId)
  ) {
    return redactFilePath(panelId, true);
  }
  return panelId;
}

function sanitizeFolderGroupForPrivacy(
  folderGroup: string | null | undefined,
  policy: PrivacyPolicy,
): string | null {
  if (!folderGroup) return null;
  if (!policy.scrubPhiMetadata) return folderGroup;
  const digest = crypto.createHash('sha256').update(folderGroup).digest('hex').slice(0, 10);
  return `folder_${digest}`;
}

function collectCandidateImageFiles(
  targetPath: string,
  workspaceRoot?: string,
): Array<{ filePath: string; folderGroup: string }> {
  const resolved = assertWorkspacePathAllowed(targetPath, workspaceRoot);
  if (!fs.existsSync(resolved)) {
    throw new Error(`Input path not found: ${resolved}`);
  }
  const stat = fs.statSync(resolved);
  if (!stat.isDirectory()) {
    if (!stat.isFile()) {
      throw new Error(`Refusing to scan non-regular file: ${resolved}`);
    }
    return [{ filePath: resolved, folderGroup: path.basename(path.dirname(resolved)) }];
  }
  const exts = new Set([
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
  const out: Array<{ filePath: string; folderGroup: string }> = [];
  const visitedDirs = new Set<string>();
  const walk = (dir: string) => {
    const canonDir = fs.realpathSync(dir);
    if (visitedDirs.has(canonDir)) {
      return;
    }
    visitedDirs.add(canonDir);
    const entries = fs.readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name));
    const group = path.basename(dir);
    for (const entry of entries) {
      if (entry.name.startsWith('.')) continue;
      const full = path.join(dir, entry.name);
      const checkedFull = assertWorkspacePathAllowed(full, workspaceRoot);
      const entryStat = fs.statSync(checkedFull);
      if (entryStat.isDirectory()) {
        walk(checkedFull);
      } else if (entryStat.isFile()) {
        const lower = entry.name.toLowerCase();
        const ext = path.extname(lower);
        if (exts.has(ext) || lower.endsWith('.nii.gz')) {
          out.push({ filePath: checkedFull, folderGroup: group });
        }
      }
    }
  };
  walk(resolved);
  return out;
}

export function createV2Tools(): RegisteredTool[] {
  return [
    // =========================================================================
    // 1. pixelogy_scan_manuscript — Local Proofig-style Integrity Scanner
    // =========================================================================
    {
      descriptor: {
        name: 'pixelogy_scan_manuscript',
        title: 'Scan Manuscript Panels for Duplications & Blot Splices (Local / Air-Gapped)',
        description:
          'Local Proofig-style cross-panel, cross-folder, and intra-panel image duplication (8-dihedral rotation/flip/crop) and Western blot splice-seam detector backed by deterministic Rust WASM. Works 100% air-gapped and returns ONLY structured match bounding boxes, NCC scores, and seam coordinates (never leaks pixel blocks in metrics_only_redaction or airgapped_local_only).',
        inputSchema: v2InputSchema({
          panels: {
            type: 'array',
            description:
              'Array of panels (`{ panel_id, folder_group?, inset_parent_id?, check_splice_seams?, width, height, pixels }` or `{ panel_id, assetId }` or `{ panel_id, filePath }`).',
          },
          filePaths: {
            type: 'array',
            items: { type: 'string' },
            description: 'Local image file paths or directories to scan across folders.',
          },
          assetIds: {
            type: 'array',
            items: { type: 'string' },
            description: 'Loaded MCP workspace asset IDs to compare.',
          },
          spliceOnly: {
            type: 'boolean',
            description: 'When true and a single panel is supplied, run only 1D blot-splice seam detection.',
          },
          params: {
            type: 'object',
            description: 'Optional ManuscriptScanParams (`min_ncc`, `tile_sizes`, `detect_intra_panel`, `detect_splice_seams`, `splice_params`, `known_inset_links`).',
          },
          spliceParams: {
            type: 'object',
            description: 'Optional SpliceSeamParams when `spliceOnly: true`.',
          },
        }),
        outputSchema: objSchema({
          privacyTier: { type: 'string' },
          airgappedCompatible: { type: 'boolean' },
          pixelDataEmitted: { type: 'boolean' },
          panelCount: { type: 'number' },
          integrityBlocked: { type: 'boolean' },
          report: { type: 'object' },
        }),
        annotations: READ_ONLY_LOCAL_ANNOTATIONS,
      },
      handler: async (args, runtime) => {
        const egress = checkExplicitPixelRequest(args, runtime);
        if (egress.blocked) return egress.outcome!;

        const { state, policy } = runtime;
        const panels: ManuscriptPanelInput[] = [];

        if (Array.isArray(args.panels)) {
          for (let i = 0; i < args.panels.length; i += 1) {
            const raw = args.panels[i] as Record<string, unknown>;
            const rawId = typeof raw.panel_id === 'string' ? raw.panel_id : `panel_${i}`;
            const panelId = sanitizePanelIdForPrivacy(rawId, policy);
            const folderGroup = sanitizeFolderGroupForPrivacy(
              typeof raw.folder_group === 'string' ? raw.folder_group : null,
              policy,
            );
            const insetParentId =
              typeof raw.inset_parent_id === 'string'
                ? sanitizePanelIdForPrivacy(raw.inset_parent_id, policy)
                : null;
            const checkSplice =
              typeof raw.check_splice_seams === 'boolean' ? raw.check_splice_seams : true;

            if (raw.pixels !== undefined) {
              panels.push({
                panel_id: panelId,
                folder_group: folderGroup,
                inset_parent_id: insetParentId,
                check_splice_seams: checkSplice,
                width: asPositiveInt(raw.width, `panels[${i}].width`),
                height: asPositiveInt(raw.height, `panels[${i}].height`),
                pixels: Float64Array.from(asNumberArray(raw.pixels, `panels[${i}].pixels`)),
              });
            } else if (typeof raw.filePath === 'string') {
              const decoded = await decodeLocalFileWasm(raw.filePath, runtime.ctx.workspaceRoot);
              const ch = typeof raw.channelIndex === 'number' ? Math.floor(raw.channelIndex) : 0;
              const plane = decodedPlaneToGrayscaleF64(decoded, ch);
              panels.push({
                panel_id: panelId,
                folder_group:
                  folderGroup ??
                  sanitizeFolderGroupForPrivacy(path.basename(path.dirname(raw.filePath)), policy),
                inset_parent_id: insetParentId,
                check_splice_seams: checkSplice,
                width: plane.width,
                height: plane.height,
                pixels: plane.pixels,
              });
            } else if (typeof raw.assetId === 'string') {
              const asset = state.getAsset(raw.assetId);
              const ch = typeof raw.channelIndex === 'number' ? Math.floor(raw.channelIndex) : 0;
              panels.push({
                panel_id: panelId,
                folder_group: folderGroup,
                inset_parent_id: insetParentId,
                check_splice_seams: checkSplice,
                width: asset.width,
                height: asset.height,
                pixels: assetPlaneToFloat64(asset, ch),
              });
            } else {
              throw new Error(`panels[${i}] must specify pixels+width+height, filePath, or assetId.`);
            }
          }
        }

        if (Array.isArray(args.filePaths)) {
          for (const rawPath of args.filePaths) {
            if (typeof rawPath !== 'string') continue;
            const expanded = collectCandidateImageFiles(rawPath, runtime.ctx.workspaceRoot);
            for (const item of expanded) {
              const decoded = await decodeLocalFileWasm(item.filePath, runtime.ctx.workspaceRoot);
              const plane = decodedPlaneToGrayscaleF64(decoded, 0);
              const safeId = policy.scrubPhiMetadata
                ? redactFilePath(item.filePath, true)
                : `${item.folderGroup}/${path.basename(item.filePath)}`;
              panels.push({
                panel_id: safeId,
                folder_group: sanitizeFolderGroupForPrivacy(item.folderGroup, policy),
                check_splice_seams: true,
                width: plane.width,
                height: plane.height,
                pixels: plane.pixels,
              });
            }
          }
        }

        if (Array.isArray(args.assetIds)) {
          for (const rawAssetId of args.assetIds) {
            if (typeof rawAssetId !== 'string') continue;
            const asset = state.getAsset(rawAssetId);
            panels.push({
              panel_id: asset.assetId,
              folder_group: 'workspace',
              check_splice_seams: true,
              width: asset.width,
              height: asset.height,
              pixels: assetPlaneToFloat64(asset, 0),
            });
          }
        }

        if (panels.length === 0) {
          throw new Error('Provide at least one panel via panels, filePaths, or assetIds.');
        }

        if (args.spliceOnly === true && panels.length === 1) {
          const p = panels[0]!;
          const spliceSeams = await detectBlotSpliceSeamsWasm(
            p.pixels,
            p.width,
            p.height,
            p.panel_id,
            args.spliceParams as SpliceSeamParams | undefined,
          );
          const integrityBlocked = spliceSeams.length > 0;
          return {
            pixelBlockEmitted: false,
            structuredContent: {
              privacyTier: policy.tier,
              airgappedCompatible: true,
              pixelDataEmitted: false,
              panelCount: 1,
              integrityBlocked,
              report: scrubMetadataRecord(
                {
                  scanner_version: '2.0.0',
                  summary: {
                    panel_count: 1,
                    total_matches: 0,
                    total_splice_seams: spliceSeams.length,
                    clean: !integrityBlocked,
                  },
                  matches: [],
                  splice_seams: spliceSeams,
                },
                policy.scrubPhiMetadata,
              ),
            },
          };
        }

        const report = await scanManuscriptPanelsWasm(
          panels,
          args.params as ManuscriptScanParams | undefined,
        );
        const integrityBlocked =
          !report.summary.clean ||
          report.summary.total_matches > 0 ||
          report.summary.total_splice_seams > 0;

        return {
          pixelBlockEmitted: false,
          imageSha256: report.provenance_sha256,
          structuredContent: {
            privacyTier: policy.tier,
            airgappedCompatible: true,
            pixelDataEmitted: false,
            panelCount: panels.length,
            integrityBlocked,
            report: scrubMetadataRecord(
              report as unknown as Record<string, unknown>,
              policy.scrubPhiMetadata,
            ),
          },
        };
      },
    },

    // =========================================================================
    // 2. pixelogy_deconvolve — Richardson–Lucy 2D/3D Deconvolution
    // =========================================================================
    {
      descriptor: {
        name: 'pixelogy_deconvolve',
        title: 'Richardson–Lucy 2D/3D Deconvolution (Gaussian / Gibson–Lanni PSF)',
        description:
          'Run deterministic pure-Rust WASM 2D or 3D Richardson–Lucy deconvolution with Gaussian, Gibson–Lanni, or custom PSF and optional TV regularization. Returns sharpening ratio, flux conservation metrics, convergence history, and restored SHA-256.',
        inputSchema: v2InputSchema({
          assetId: { type: 'string' },
          filePath: { type: 'string' },
          channelIndex: { type: 'integer', minimum: 0 },
          image: { type: 'array', items: { type: 'number' } },
          volume: { type: 'array', items: { type: 'number' } },
          width: { type: 'integer', minimum: 1 },
          height: { type: 'integer', minimum: 1 },
          depth: { type: 'integer', minimum: 1 },
          psfSpec: { type: 'object' },
          customPsf: {
            type: 'object',
            properties: {
              data: { type: 'array', items: { type: 'number' } },
              width: { type: 'integer' },
              height: { type: 'integer' },
              depth: { type: 'integer' },
            },
          },
          params: { type: 'object' },
        }),
        outputSchema: objSchema({
          privacyTier: { type: 'string' },
          mode: { type: 'string' },
          report: { type: 'object' },
        }),
        annotations: READ_ONLY_LOCAL_ANNOTATIONS,
      },
      handler: async (args, runtime) => {
        const egress = checkExplicitPixelRequest(args, runtime);
        if (egress.blocked) return egress.outcome!;

        const deconvParams = args.params as DeconvParams | undefined;
        if (args.customPsf && typeof args.customPsf === 'object') {
          const cpsf = args.customPsf as Record<string, unknown>;
          const vol = await resolveVolume3d(
            args,
            runtime.state,
            args.volume !== undefined ? 'volume' : 'image',
            runtime.ctx.workspaceRoot,
          );
          const res = await runDeconvCustomPsfWasm(
            vol.volume,
            vol.width,
            vol.height,
            vol.depth,
            asNumberArray(cpsf.data, 'customPsf.data'),
            asPositiveInt(cpsf.width, 'customPsf.width'),
            asPositiveInt(cpsf.height, 'customPsf.height'),
            typeof cpsf.depth === 'number' ? Math.max(1, Math.floor(cpsf.depth)) : 1,
            deconvParams,
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: vol.sha256 ?? res.report.restored_sha256,
            structuredContent: {
              privacyTier: runtime.policy.tier,
              mode: 'custom_psf',
              report: res.report,
            },
          };
        }

        const is3d =
          (typeof args.depth === 'number' && args.depth > 1) ||
          (args.psfSpec &&
            typeof args.psfSpec === 'object' &&
            ((args.psfSpec as { kind?: string }).kind === 'gaussian3d' ||
              (args.psfSpec as { kind?: string }).kind === 'gibson_lanni3d'));

        if (is3d) {
          const vol = await resolveVolume3d(args, runtime.state, 'volume', runtime.ctx.workspaceRoot);
          const psfSpec: PsfSpec = (args.psfSpec as PsfSpec | undefined) ?? {
            kind: 'gaussian3d',
            size_x: 9,
            size_y: 9,
            size_z: Math.min(9, vol.depth | 1),
            sigma_x: 1.5,
            sigma_y: 1.5,
            sigma_z: 1.2,
          };
          const res = await runDeconv3dWasm(
            vol.volume,
            vol.width,
            vol.height,
            vol.depth,
            psfSpec,
            deconvParams,
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: vol.sha256 ?? res.report.restored_sha256,
            structuredContent: {
              privacyTier: runtime.policy.tier,
              mode: '3d',
              report: res.report,
            },
          };
        }

        const plane = await resolveSinglePlane2d(args, runtime.state, 'image', runtime.ctx.workspaceRoot);
        const psfSpec: PsfSpec = (args.psfSpec as PsfSpec | undefined) ?? {
          kind: 'gaussian2d',
          size_x: 9,
          size_y: 9,
          sigma_x: 1.5,
          sigma_y: 1.5,
        };
        const res = await runDeconv2dWasm(
          plane.pixels,
          plane.width,
          plane.height,
          psfSpec,
          deconvParams,
        );
        return {
          pixelBlockEmitted: false,
          imageSha256: plane.sha256 ?? res.report.restored_sha256,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            mode: '2d',
            report: res.report,
          },
        };
      },
    },

    // =========================================================================
    // 3. pixelogy_objects_3d — 3D Segmentation & MorphoLibJ 3D Metrics
    // =========================================================================
    {
      descriptor: {
        name: 'pixelogy_objects_3d',
        title: '3D Object Segmentation & MorphoLibJ-Style 3D Morphometry',
        description:
          'Segment 3D volumes via watershed/connected-components and compute physical volume (µm³), Crofton 13-direction surface area (µm²), sphericity, elongation, and intensity metrics in Rust WASM.',
        inputSchema: v2InputSchema({
          mode: { type: 'string', enum: ['segment', 'measure'], default: 'segment' },
          assetId: { type: 'string' },
          filePath: { type: 'string' },
          volume: { type: 'array', items: { type: 'number' } },
          labels: { type: 'array', items: { type: 'integer' } },
          intensity: { type: 'array', items: { type: 'number' } },
          width: { type: 'integer', minimum: 1 },
          height: { type: 'integer', minimum: 1 },
          depth: { type: 'integer', minimum: 1 },
          voxelSizeUm: { type: 'array', items: { type: 'number' } },
          params: { type: 'object' },
        }),
        outputSchema: objSchema({
          privacyTier: { type: 'string' },
          mode: { type: 'string' },
          objectCount: { type: 'number' },
          report: { type: 'object' },
        }),
        annotations: READ_ONLY_LOCAL_ANNOTATIONS,
      },
      handler: async (args, runtime) => {
        const egress = checkExplicitPixelRequest(args, runtime);
        if (egress.blocked) return egress.outcome!;

        const mode = args.mode === 'measure' ? 'measure' : 'segment';
        if (mode === 'measure') {
          const width = asPositiveInt(args.width, 'width');
          const height = asPositiveInt(args.height, 'height');
          const depth = asPositiveInt(args.depth, 'depth');
          const labels = asNumberArray(args.labels, 'labels');
          const voxelSizeUm: [number, number, number] =
            Array.isArray(args.voxelSizeUm) && args.voxelSizeUm.length === 3
              ? [Number(args.voxelSizeUm[0]), Number(args.voxelSizeUm[1]), Number(args.voxelSizeUm[2])]
              : [1.0, 1.0, 1.0];
          const objects = await runMeasureObjects3dWasm(
            labels,
            width,
            height,
            depth,
            voxelSizeUm,
            asOptionalNumberArray(args.intensity),
          );
          return {
            pixelBlockEmitted: false,
            structuredContent: {
              privacyTier: runtime.policy.tier,
              mode: 'measure',
              objectCount: objects.length,
              report: { width, height, depth, voxel_size_um: voxelSizeUm, object_count: objects.length, objects },
            },
          };
        }

        const vol = await resolveVolume3d(args, runtime.state, 'volume', runtime.ctx.workspaceRoot);
        const res = await runSegmentObjects3dWasm(
          vol.volume,
          vol.width,
          vol.height,
          vol.depth,
          args.params as Objects3dParams | undefined,
        );
        return {
          pixelBlockEmitted: false,
          imageSha256: vol.sha256 ?? res.report.labels_sha256,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            mode: 'segment',
            objectCount: res.report.object_count,
            report: res.report,
          },
        };
      },
    },

    // =========================================================================
    // 4. pixelogy_vesselness — Multi-Scale 2D/3D Frangi Vesselness
    // =========================================================================
    {
      descriptor: {
        name: 'pixelogy_vesselness',
        title: 'Multi-Scale 2D/3D Frangi Vesselness / Tubeness Filter',
        description:
          'Compute multi-scale Hessian-based Frangi vesselness / tubeness filter in 2D or 3D using deterministic Rust WASM.',
        inputSchema: v2InputSchema({
          assetId: { type: 'string' },
          filePath: { type: 'string' },
          channelIndex: { type: 'integer', minimum: 0 },
          image: { type: 'array', items: { type: 'number' } },
          volume: { type: 'array', items: { type: 'number' } },
          width: { type: 'integer', minimum: 1 },
          height: { type: 'integer', minimum: 1 },
          depth: { type: 'integer', minimum: 1 },
          use3d: { type: 'boolean' },
          params: { type: 'object' },
        }),
        outputSchema: objSchema({
          privacyTier: { type: 'string' },
          mode: { type: 'string' },
          report: { type: 'object' },
        }),
        annotations: READ_ONLY_LOCAL_ANNOTATIONS,
      },
      handler: async (args, runtime) => {
        const egress = checkExplicitPixelRequest(args, runtime);
        if (egress.blocked) return egress.outcome!;

        const params = args.params as FrangiParams | undefined;
        const is3d = Boolean(args.use3d) || (typeof args.depth === 'number' && args.depth > 1);
        if (is3d) {
          const vol = await resolveVolume3d(args, runtime.state, 'volume', runtime.ctx.workspaceRoot);
          const res = await runFrangiVesselness3dWasm(
            vol.volume,
            vol.width,
            vol.height,
            vol.depth,
            params,
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: vol.sha256 ?? res.report.vesselness_sha256,
            structuredContent: {
              privacyTier: runtime.policy.tier,
              mode: '3d',
              report: res.report,
            },
          };
        }

        const plane = await resolveSinglePlane2d(args, runtime.state, 'image', runtime.ctx.workspaceRoot);
        const res = await runFrangiVesselness2dWasm(plane.pixels, plane.width, plane.height, params);
        return {
          pixelBlockEmitted: false,
          imageSha256: plane.sha256 ?? res.report.vesselness_sha256,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            mode: '2d',
            report: res.report,
          },
        };
      },
    },

    // =========================================================================
    // 5. pixelogy_classify_pixels — Interactive Random Forest Pixel Classifier
    // =========================================================================
    {
      descriptor: {
        name: 'pixelogy_classify_pixels',
        title: 'Brush-to-Train Random Forest Pixel Classifier (Multi-Scale Features)',
        description:
          'Train and/or run the deterministic ChaCha8 Random Forest pixel classifier with multi-scale Gaussian, Sobel, LoG, Hessian, and local-std features. Returns OOB accuracy, feature importances, class pixel counts, and class-map SHA-256 (zero raw pixel egress).',
        inputSchema: v2InputSchema({
          action: {
            type: 'string',
            enum: ['train_and_predict', 'train', 'predict', 'describe_features'],
            default: 'train_and_predict',
          },
          assetId: { type: 'string' },
          filePath: { type: 'string' },
          channels: {
            type: 'array',
            description: 'Array of flat numeric channel planes (`width * height` each).',
          },
          numChannels: { type: 'integer', minimum: 1 },
          width: { type: 'integer', minimum: 1 },
          height: { type: 'integer', minimum: 1 },
          brushMask: { type: 'array', items: { type: 'integer' } },
          samples: { type: 'array' },
          modelJson: { type: 'string' },
          params: { type: 'object' },
          featureConfig: { type: 'object' },
          includeModelJson: { type: 'boolean' },
        }),
        outputSchema: objSchema({
          privacyTier: { type: 'string' },
          action: { type: 'string' },
        }),
        annotations: READ_ONLY_LOCAL_ANNOTATIONS,
      },
      handler: async (args, runtime) => {
        const egress = checkExplicitPixelRequest(args, runtime);
        if (egress.blocked) return egress.outcome!;

        const action =
          typeof args.action === 'string' ? args.action : 'train_and_predict';

        if (action === 'describe_features') {
          const numChannels =
            typeof args.numChannels === 'number' ? Math.max(1, Math.floor(args.numChannels)) : 1;
          const features = await describePixelClassifierFeaturesWasm(
            numChannels,
            args.featureConfig as PixelClassifierFeatureConfig | undefined,
          );
          return {
            pixelBlockEmitted: false,
            structuredContent: {
              privacyTier: runtime.policy.tier,
              action,
              featureCount: features.length,
              features,
            },
          };
        }

        // Resolve multi-channel planes
        let width: number;
        let height: number;
        let channels: Float64Array[];
        let sha256: string | undefined;

        if (Array.isArray(args.channels) && args.channels.length > 0) {
          width = asPositiveInt(args.width, 'width');
          height = asPositiveInt(args.height, 'height');
          channels = args.channels.map((ch, idx) =>
            Float64Array.from(asNumberArray(ch, `channels[${idx}]`)),
          );
        } else if (typeof args.filePath === 'string') {
          const decoded = await decodeLocalFileWasm(args.filePath, runtime.ctx.workspaceRoot);
          const plane = decodedPlaneToGrayscaleF64(decoded, 0);
          width = plane.width;
          height = plane.height;
          channels = [plane.pixels];
          sha256 = decoded.provenance.sha256;
        } else {
          const asset = runtime.state.getAsset(
            typeof args.assetId === 'string' ? args.assetId : undefined,
          );
          width = asset.width;
          height = asset.height;
          channels = asset.planes.map((_, idx) => assetPlaneToFloat64(asset, idx));
          sha256 = asset.sha256;
        }

        if (action === 'predict') {
          if (typeof args.modelJson !== 'string' || args.modelJson.trim().length === 0) {
            throw new Error('action="predict" requires modelJson.');
          }
          const pred = await predictPixelClassifierWasm(args.modelJson, channels, width, height);
          return {
            pixelBlockEmitted: false,
            imageSha256: sha256 ?? pred.summary.class_map_sha256,
            structuredContent: {
              privacyTier: runtime.policy.tier,
              action,
              predictionSummary: pred.summary,
            },
          };
        }

        const params = args.params as PixelClassifierParams | undefined;
        const hasMask = args.brushMask !== undefined;
        const hasSamples = Array.isArray(args.samples) && args.samples.length > 0;
        if (!hasMask && !hasSamples) {
          throw new Error('Provide brushMask (0=unlabeled, 1..255=class) or samples ([{x,y,class_id}]).');
        }

        if (action === 'train') {
          const res = hasMask
            ? await trainPixelClassifierFromMaskWasm(
                channels,
                width,
                height,
                asNumberArray(args.brushMask, 'brushMask'),
                params,
              )
            : await trainPixelClassifierFromSamplesWasm(
                channels,
                width,
                height,
                args.samples as BrushSample[],
                params,
              );
          return {
            pixelBlockEmitted: false,
            imageSha256: sha256,
            structuredContent: {
              privacyTier: runtime.policy.tier,
              action,
              diagnostics: res.diagnostics,
              modelJson: res.modelJson,
            },
          };
        }

        // train_and_predict
        const run = hasMask
          ? await trainAndPredictPixelClassifierWasm(
              channels,
              width,
              height,
              asNumberArray(args.brushMask, 'brushMask'),
              params,
            )
          : await trainAndPredictPixelClassifierSamplesWasm(
              channels,
              width,
              height,
              args.samples as BrushSample[],
              params,
            );

        return {
          pixelBlockEmitted: false,
          imageSha256: sha256 ?? run.prediction.summary.class_map_sha256,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            action: 'train_and_predict',
            diagnostics: run.diagnostics,
            predictionSummary: run.prediction.summary,
            ...(args.includeModelJson === true ? { modelJson: run.modelJson } : {}),
          },
        };
      },
    },

    // =========================================================================
    // 6. pixelogy_molbio_analyze — EMSA / 2D-PAGE DIGE / Cytokine Array / TLC
    // =========================================================================
    {
      descriptor: {
        name: 'pixelogy_molbio_analyze',
        title: 'Molecular Biology Assay Suite (EMSA, 2D-PAGE DIGE, Cytokine Array, TLC)',
        description:
          'Run deterministic pure-Rust WASM molecular biology quantification: EMSA gel-shift + Hill Kd binding fit, 2D-PAGE/DIGE cross-gel spot matching, Cytokine/Proteome array profiler, or TLC plate Rf & densitometry.',
        inputSchema: v2InputSchema(
          {
            assay: {
              type: 'string',
              enum: ['emsa', 'hill_fit', 'dige', 'cytokine_array', 'tlc'],
            },
            assetId: { type: 'string' },
            filePath: { type: 'string' },
            image: { type: 'array', items: { type: 'number' } },
            refGel: { type: 'array', items: { type: 'number' } },
            testGel: { type: 'array', items: { type: 'number' } },
            cy2Ref: { type: 'array', items: { type: 'number' } },
            cy2Test: { type: 'array', items: { type: 'number' } },
            controlMembrane: { type: 'array', items: { type: 'number' } },
            concentrationsNm: { type: 'array', items: { type: 'number' } },
            boundFractions: { type: 'array', items: { type: 'number' } },
            constrainBounds: { type: 'boolean' },
            width: { type: 'integer', minimum: 1 },
            height: { type: 'integer', minimum: 1 },
            params: { type: 'object' },
          },
          ['assay'],
        ),
        outputSchema: objSchema({
          privacyTier: { type: 'string' },
          assay: { type: 'string' },
          report: { type: 'object' },
        }),
        annotations: READ_ONLY_LOCAL_ANNOTATIONS,
      },
      handler: async (args, runtime) => {
        const egress = checkExplicitPixelRequest(args, runtime);
        if (egress.blocked) return egress.outcome!;

        const assay = String(args.assay);
        if (assay === 'hill_fit') {
          const report = await runFitHillIsothermWasm(
            asNumberArray(args.concentrationsNm, 'concentrationsNm'),
            asNumberArray(args.boundFractions, 'boundFractions'),
            args.constrainBounds !== false,
          );
          return {
            pixelBlockEmitted: false,
            structuredContent: { privacyTier: runtime.policy.tier, assay, report },
          };
        }
        if (assay === 'emsa') {
          const plane = await resolveSinglePlane2d(args, runtime.state, 'image', runtime.ctx.workspaceRoot);
          const params = args.params as EmsaParams | undefined;
          if (!params || !Array.isArray(params.concentrations_nm)) {
            throw new Error('assay="emsa" requires params.concentrations_nm.');
          }
          const report = await runAnalyzeEmsaWasm(plane.pixels, plane.width, plane.height, params);
          return {
            pixelBlockEmitted: false,
            imageSha256: plane.sha256 ?? report.result_sha256,
            structuredContent: { privacyTier: runtime.policy.tier, assay, report },
          };
        }
        if (assay === 'dige') {
          let width: number;
          let height: number;
          let refGel: number[] | Float64Array;
          let testGel: number[] | Float64Array;
          let cy2Ref = asOptionalNumberArray(args.cy2Ref);
          let cy2Test = asOptionalNumberArray(args.cy2Test);
          let sha256: string | undefined;

          if (args.refGel !== undefined && args.testGel !== undefined) {
            width = asPositiveInt(args.width, 'width');
            height = asPositiveInt(args.height, 'height');
            refGel = asNumberArray(args.refGel, 'refGel');
            testGel = asNumberArray(args.testGel, 'testGel');
          } else {
            const mp = await resolveMultiPlane2d(args, runtime.state, runtime.ctx.workspaceRoot);
            width = mp.width;
            height = mp.height;
            refGel = args.refGel !== undefined ? asNumberArray(args.refGel, 'refGel') : mp.planes[0]!;
            testGel =
              args.testGel !== undefined
                ? asNumberArray(args.testGel, 'testGel')
                : (mp.planes[1] ?? mp.planes[0]!);
            if (!cy2Ref && mp.planes[2]) cy2Ref = Array.from(mp.planes[2]!);
            if (!cy2Test && mp.planes[3]) cy2Test = Array.from(mp.planes[3]!);
            sha256 = mp.sha256;
          }

          const report = await runAnalyze2dPageDigeWasm(
            refGel,
            testGel,
            width,
            height,
            {
              cy2Ref,
              cy2Test,
              params: args.params as DigeParams | undefined,
            },
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: sha256 ?? report.result_sha256,
            structuredContent: { privacyTier: runtime.policy.tier, assay, report },
          };
        }
        if (assay === 'cytokine_array') {
          const plane = await resolveSinglePlane2d(args, runtime.state, 'image', runtime.ctx.workspaceRoot);
          const params = args.params as CytokineArrayParams | undefined;
          if (!params || typeof params.rows !== 'number' || typeof params.cols !== 'number') {
            throw new Error('assay="cytokine_array" requires params.rows, params.cols, and params.spot_radius_px.');
          }
          const report = await runAnalyzeCytokineArrayWasm(
            plane.pixels,
            plane.width,
            plane.height,
            params,
            asOptionalNumberArray(args.controlMembrane),
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: plane.sha256 ?? report.result_sha256,
            structuredContent: { privacyTier: runtime.policy.tier, assay, report },
          };
        }
        if (assay === 'tlc') {
          const plane = await resolveSinglePlane2d(args, runtime.state, 'image', runtime.ctx.workspaceRoot);
          const report = await runAnalyzeTlcPlateWasm(
            plane.pixels,
            plane.width,
            plane.height,
            args.params as TlcParams | undefined,
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: plane.sha256 ?? report.result_sha256,
            structuredContent: { privacyTier: runtime.policy.tier, assay, report },
          };
        }
        throw new Error(`Unsupported molbio assay "${assay}".`);
      },
    },

    // =========================================================================
    // 7. pixelogy_cellbio_analyze — RNAscope / DNA-FISH [RUO] / Comet / FRAP
    // =========================================================================
    {
      descriptor: {
        name: 'pixelogy_cellbio_analyze',
        title: 'Cell Biology & Cytogenetics Suite (RNAscope / DNA-FISH [RUO], Comet, FRAP)',
        description:
          'Run deterministic pure-Rust WASM cell biology engines: RNAscope/smFISH/DNA-FISH dots-per-cell & HER2/CEP17 ratio (permanently carries Research Use Only notice), Comet assay (% Tail DNA, Olive Tail Moment), or FRAP recovery fitting (Mf, t1/2).',
        inputSchema: v2InputSchema(
          {
            assay: {
              type: 'string',
              enum: ['fish', 'rnascope', 'comet', 'frap_traces', 'frap_stack'],
            },
            assetId: { type: 'string' },
            filePath: { type: 'string' },
            labelMask: { type: 'array', items: { type: 'integer' } },
            primaryProbe: { type: 'array', items: { type: 'number' } },
            secondaryProbe: { type: 'array', items: { type: 'number' } },
            image: { type: 'array', items: { type: 'number' } },
            frames: { type: 'array', items: { type: 'number' } },
            frameCount: { type: 'integer', minimum: 1 },
            timeS: { type: 'array', items: { type: 'number' } },
            bleach: { type: 'array', items: { type: 'number' } },
            reference: { type: 'array', items: { type: 'number' } },
            background: { type: 'array', items: { type: 'number' } },
            bleachMask: { type: 'array' },
            referenceMask: { type: 'array' },
            backgroundMask: { type: 'array' },
            width: { type: 'integer', minimum: 1 },
            height: { type: 'integer', minimum: 1 },
            params: { type: 'object' },
          },
          ['assay'],
        ),
        outputSchema: objSchema({
          privacyTier: { type: 'string' },
          assay: { type: 'string' },
          ruo_notice: { type: 'string' },
          report: { type: 'object' },
        }),
        annotations: READ_ONLY_LOCAL_ANNOTATIONS,
      },
      handler: async (args, runtime) => {
        const egress = checkExplicitPixelRequest(args, runtime);
        if (egress.blocked) return egress.outcome!;

        const assay = String(args.assay);
        if (assay === 'fish' || assay === 'rnascope') {
          let width: number;
          let height: number;
          let labelMask: number[];
          let primaryProbe: number[] | Float64Array;
          let secondaryProbe = asOptionalNumberArray(args.secondaryProbe);
          let sha256: string | undefined;

          if (args.labelMask !== undefined && args.primaryProbe !== undefined) {
            width = asPositiveInt(args.width, 'width');
            height = asPositiveInt(args.height, 'height');
            labelMask = asNumberArray(args.labelMask, 'labelMask');
            primaryProbe = asNumberArray(args.primaryProbe, 'primaryProbe');
          } else {
            const mp = await resolveMultiPlane2d(args, runtime.state, runtime.ctx.workspaceRoot);
            width = mp.width;
            height = mp.height;
            sha256 = mp.sha256;
            const nuclearPlane = mp.planes[0]!;
            const derivedMask = deriveConnectedLabelMask(nuclearPlane, width, height, 0.5);
            // If no bright component exceeded threshold, treat whole interior ROI as single cell 1
            if (!derivedMask.some((v) => v > 0)) {
              for (let y = 1; y < height - 1; y += 1) {
                for (let x = 1; x < width - 1; x += 1) derivedMask[y * width + x] = 1;
              }
            }
            labelMask =
              args.labelMask !== undefined
                ? asNumberArray(args.labelMask, 'labelMask')
                : derivedMask;
            primaryProbe =
              args.primaryProbe !== undefined
                ? asNumberArray(args.primaryProbe, 'primaryProbe')
                : (mp.planes[1] ?? mp.planes[0]!);
            if (!secondaryProbe && mp.planes[2]) {
              secondaryProbe = Array.from(mp.planes[2]!);
            }
          }

          const report = await runFishDotsWasm(labelMask, primaryProbe, width, height, {
            secondaryProbe,
            params: args.params as FishDotsParams | undefined,
          });
          return {
            pixelBlockEmitted: false,
            imageSha256: sha256 ?? report.report_sha256,
            structuredContent: {
              privacyTier: runtime.policy.tier,
              assay,
              ruo_notice: report.ruo_notice || V2_RUO_NOTICE,
              report,
            },
          };
        }
        if (assay === 'comet') {
          const plane = await resolveSinglePlane2d(args, runtime.state, 'image', runtime.ctx.workspaceRoot);
          const res = await runCometAssayWasm(
            plane.pixels,
            plane.width,
            plane.height,
            args.params as CometAssayParams | undefined,
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: plane.sha256 ?? res.report.report_sha256,
            structuredContent: {
              privacyTier: runtime.policy.tier,
              assay,
              report: res.report,
            },
          };
        }
        if (assay === 'frap_traces') {
          let timeS: number[];
          let bleach: number[];
          let sha256: string | undefined;

          if (args.timeS !== undefined && args.bleach !== undefined) {
            timeS = asNumberArray(args.timeS, 'timeS');
            bleach = asNumberArray(args.bleach, 'bleach');
          } else {
            const mp = await resolveMultiPlane2d(args, runtime.state, runtime.ctx.workspaceRoot);
            sha256 = mp.sha256;
            if (mp.planes.length < 4) {
              throw new Error(
                `assay="frap_traces" requires explicit timeS/bleach arrays or a time-series input with >= 4 frames (loaded image has ${mp.planes.length} plane(s)).`,
              );
            }
            timeS = mp.planes.map((_, i) => i);
            bleach = mp.planes.map((p) => {
              let sum = 0;
              for (let i = 0; i < p.length; i += 1) sum += p[i]!;
              return sum / Math.max(1, p.length);
            });
          }

          const report = await runFrapTracesWasm(timeS, bleach, {
            reference: asOptionalNumberArray(args.reference),
            background: asOptionalNumberArray(args.background),
            params: args.params as FrapParams | undefined,
          });
          return {
            pixelBlockEmitted: false,
            imageSha256: sha256 ?? report.report_sha256,
            structuredContent: {
              privacyTier: runtime.policy.tier,
              assay,
              report,
            },
          };
        }
        if (assay === 'frap_stack') {
          let frameCount: number;
          let width: number;
          let height: number;
          let frames: number[] | Float64Array;
          let timeS: number[];
          let bleachMask: number[];
          let sha256: string | undefined;

          if (args.frames !== undefined) {
            frameCount = asPositiveInt(args.frameCount, 'frameCount');
            width = asPositiveInt(args.width, 'width');
            height = asPositiveInt(args.height, 'height');
            frames = asNumberArray(args.frames, 'frames');
            timeS = asNumberArray(args.timeS, 'timeS');
            bleachMask = asNumberArray(args.bleachMask, 'bleachMask');
          } else {
            const mp = await resolveMultiPlane2d(args, runtime.state, runtime.ctx.workspaceRoot);
            sha256 = mp.sha256;
            frameCount = mp.planes.length;
            width = mp.width;
            height = mp.height;
            if (frameCount < 4) {
              throw new Error(
                `assay="frap_stack" requires >= 4 time frames (loaded image has ${frameCount} plane(s)).`,
              );
            }
            const flat = new Float64Array(frameCount * width * height);
            for (let f = 0; f < frameCount; f += 1) {
              flat.set(mp.planes[f]!, f * width * height);
            }
            frames = flat;
            timeS =
              args.timeS !== undefined
                ? asNumberArray(args.timeS, 'timeS')
                : Array.from({ length: frameCount }, (_, i) => i);
            bleachMask =
              args.bleachMask !== undefined
                ? asNumberArray(args.bleachMask, 'bleachMask')
                : deriveConnectedLabelMask(mp.planes[0]!, width, height, 0.5).map((v) =>
                    v > 0 ? 1 : 0,
                  );
          }

          const report = await runFrapStackWasm(
            frames,
            frameCount,
            width,
            height,
            timeS,
            bleachMask,
            {
              referenceMask: asOptionalNumberArray(args.referenceMask),
              backgroundMask: asOptionalNumberArray(args.backgroundMask),
              params: args.params as FrapParams | undefined,
            },
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: sha256 ?? report.report_sha256,
            structuredContent: {
              privacyTier: runtime.policy.tier,
              assay,
              report,
            },
          };
        }
        throw new Error(`Unsupported cellbio assay "${assay}".`);
      },
    },

    // =========================================================================
    // 8. pixelogy_microbio_analyze — Microbiology & Plates Suite (8 assays)
    // =========================================================================
    {
      descriptor: {
        name: 'pixelogy_microbio_analyze',
        title: 'Microbiology & Plates Suite (Kirby–Bauer, Plaque, X-Gal/GFP, ELISPOT, Hemocytometer, Transwell, Organoid)',
        description:
          'Run deterministic pure-Rust WASM microbiology & plate assays: Kirby–Bauer disk diffusion, viral plaque/FFU titer, blue-white X-Gal & GFP colony screening, ELISPOT/FluoroSpot, Neubauer hemocytometer viability, Transwell invasion, and organoid core-shell viability.',
        inputSchema: v2InputSchema(
          {
            assay: {
              type: 'string',
              enum: [
                'kirby_bauer',
                'viral_plaque',
                'colony_xgal',
                'colony_gfp',
                'elispot',
                'hemocytometer',
                'transwell',
                'organoid',
              ],
            },
            assetId: { type: 'string' },
            filePath: { type: 'string' },
            image: { type: 'array', items: { type: 'number' } },
            r: { type: 'array', items: { type: 'number' } },
            g: { type: 'array', items: { type: 'number' } },
            b: { type: 'array', items: { type: 'number' } },
            totalChannel: { type: 'array', items: { type: 'number' } },
            gfpChannel: { type: 'array', items: { type: 'number' } },
            channels: { type: 'array' },
            calcein: { type: 'array', items: { type: 'number' } },
            pi: { type: 'array', items: { type: 'number' } },
            organoidMask: { type: 'array' },
            width: { type: 'integer', minimum: 1 },
            height: { type: 'integer', minimum: 1 },
            params: { type: 'object' },
          },
          ['assay'],
        ),
        outputSchema: objSchema({
          privacyTier: { type: 'string' },
          assay: { type: 'string' },
          report: { type: 'object' },
        }),
        annotations: READ_ONLY_LOCAL_ANNOTATIONS,
      },
      handler: async (args, runtime) => {
        const egress = checkExplicitPixelRequest(args, runtime);
        if (egress.blocked) return egress.outcome!;

        const assay = String(args.assay);
        if (assay === 'kirby_bauer') {
          const plane = await resolveSinglePlane2d(args, runtime.state, 'image', runtime.ctx.workspaceRoot);
          const report = await runKirbyBauerWasm(
            plane.pixels,
            plane.width,
            plane.height,
            args.params as KirbyBauerParams | undefined,
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: plane.sha256 ?? report.report_sha256,
            structuredContent: { privacyTier: runtime.policy.tier, assay, report },
          };
        }
        if (assay === 'viral_plaque') {
          const plane = await resolveSinglePlane2d(args, runtime.state, 'image', runtime.ctx.workspaceRoot);
          const report = await runViralPlaqueWasm(
            plane.pixels,
            plane.width,
            plane.height,
            args.params as ViralPlaqueParams | undefined,
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: plane.sha256 ?? report.report_sha256,
            structuredContent: { privacyTier: runtime.policy.tier, assay, report },
          };
        }
        if (assay === 'colony_xgal') {
          const rgb = await resolveRgbPlanes(args, runtime.state, runtime.ctx.workspaceRoot);
          const report = await runColonyScreeningXGalWasm(
            rgb.r,
            rgb.g,
            rgb.b,
            rgb.width,
            rgb.height,
            args.params as ColonyScreeningParams | undefined,
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: rgb.sha256 ?? report.report_sha256,
            structuredContent: { privacyTier: runtime.policy.tier, assay, report },
          };
        }
        if (assay === 'colony_gfp') {
          let width: number;
          let height: number;
          let totalChannel: number[] | Float64Array;
          let gfpChannel: number[] | Float64Array;
          let sha256: string | undefined;

          if (args.totalChannel !== undefined && args.gfpChannel !== undefined) {
            width = asPositiveInt(args.width, 'width');
            height = asPositiveInt(args.height, 'height');
            totalChannel = asNumberArray(args.totalChannel, 'totalChannel');
            gfpChannel = asNumberArray(args.gfpChannel, 'gfpChannel');
          } else {
            const mp = await resolveMultiPlane2d(args, runtime.state, runtime.ctx.workspaceRoot);
            width = mp.width;
            height = mp.height;
            sha256 = mp.sha256;
            totalChannel =
              args.totalChannel !== undefined
                ? asNumberArray(args.totalChannel, 'totalChannel')
                : mp.planes[0]!;
            gfpChannel =
              args.gfpChannel !== undefined
                ? asNumberArray(args.gfpChannel, 'gfpChannel')
                : (mp.planes[1] ?? mp.planes[0]!);
          }

          const report = await runColonyScreeningGfpWasm(
            totalChannel,
            gfpChannel,
            width,
            height,
            args.params as ColonyScreeningParams | undefined,
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: sha256 ?? report.report_sha256,
            structuredContent: { privacyTier: runtime.policy.tier, assay, report },
          };
        }
        if (assay === 'elispot') {
          let width: number;
          let height: number;
          let rawChs: Array<number[] | Float64Array>;
          let sha256: string | undefined;

          if (Array.isArray(args.channels) || args.image !== undefined) {
            width = asPositiveInt(args.width, 'width');
            height = asPositiveInt(args.height, 'height');
            rawChs = Array.isArray(args.channels)
              ? args.channels.map((c, i) => asNumberArray(c, `channels[${i}]`))
              : [asNumberArray(args.image, 'image')];
          } else {
            const mp = await resolveMultiPlane2d(args, runtime.state, runtime.ctx.workspaceRoot);
            width = mp.width;
            height = mp.height;
            // FluoroSpot / ELISPOT supports 1..=3 channels
            rawChs = mp.planes.slice(0, 3);
            sha256 = mp.sha256;
          }

          const report = await runEliSpotWasm(
            rawChs,
            width,
            height,
            args.params as EliSpotParams | undefined,
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: sha256 ?? report.report_sha256,
            structuredContent: { privacyTier: runtime.policy.tier, assay, report },
          };
        }
        if (assay === 'hemocytometer') {
          const rgb = await resolveRgbPlanes(args, runtime.state, runtime.ctx.workspaceRoot);
          const report = await runHemocytometerWasm(
            rgb.r,
            rgb.g,
            rgb.b,
            rgb.width,
            rgb.height,
            args.params as HemocytometerParams | undefined,
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: rgb.sha256 ?? report.report_sha256,
            structuredContent: { privacyTier: runtime.policy.tier, assay, report },
          };
        }
        if (assay === 'transwell') {
          const plane = await resolveSinglePlane2d(args, runtime.state, 'image', runtime.ctx.workspaceRoot);
          const report = await runTranswellInvasionWasm(
            plane.pixels,
            plane.width,
            plane.height,
            args.params as TranswellInvasionParams | undefined,
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: plane.sha256 ?? report.report_sha256,
            structuredContent: { privacyTier: runtime.policy.tier, assay, report },
          };
        }
        if (assay === 'organoid') {
          let width: number;
          let height: number;
          let calcein: number[] | Float64Array;
          let pi: number[] | Float64Array;
          let sha256: string | undefined;

          if (args.calcein !== undefined && args.pi !== undefined) {
            width = asPositiveInt(args.width, 'width');
            height = asPositiveInt(args.height, 'height');
            calcein = asNumberArray(args.calcein, 'calcein');
            pi = asNumberArray(args.pi, 'pi');
          } else {
            const mp = await resolveMultiPlane2d(args, runtime.state, runtime.ctx.workspaceRoot);
            width = mp.width;
            height = mp.height;
            sha256 = mp.sha256;
            calcein =
              args.calcein !== undefined ? asNumberArray(args.calcein, 'calcein') : mp.planes[0]!;
            pi =
              args.pi !== undefined
                ? asNumberArray(args.pi, 'pi')
                : (mp.planes[1] ?? mp.planes[0]!);
          }

          const report = await runOrganoidViabilityWasm(calcein, pi, width, height, {
            organoidMask: asOptionalNumberArray(args.organoidMask),
            params: args.params as OrganoidViabilityParams | undefined,
          });
          return {
            pixelBlockEmitted: false,
            imageSha256: sha256 ?? report.report_sha256,
            structuredContent: { privacyTier: runtime.policy.tier, assay, report },
          };
        }
        throw new Error(`Unsupported microbio assay "${assay}".`);
      },
    },

    // =========================================================================
    // 9. pixelogy_pathology_analyze — IHC, 5 Brightfield Stains, Stereology [RUO]
    // =========================================================================
    {
      descriptor: {
        name: 'pixelogy_pathology_analyze',
        title: 'Pathology, Quantitative IHC & Unbiased Stereology Suite (RUO)',
        description:
          'Research Use Only — Not for Clinical Diagnosis (RUO). Run deterministic Rust WASM quantitative IHC scoring (Ki-67, HER2 0-3+, ER/PR Allred, PD-L1 TPS/CPS), 5 brightfield special stains (Masson Trichrome, Picrosirius Red, Oil Red O, Alizarin Red, SA-beta-gal), and design-based stereology (Cavalieri volume + Gundersen CE, Optical Fractionator).',
        inputSchema: v2InputSchema(
          {
            assay: {
              type: 'string',
              enum: [
                'ihc',
                'brightfield_stain',
                'stereology_cavalieri_counts',
                'stereology_cavalieri_masks',
                'stereology_fractionator',
              ],
            },
            assetId: { type: 'string' },
            filePath: { type: 'string' },
            r: { type: 'array', items: { type: 'number' } },
            g: { type: 'array', items: { type: 'number' } },
            b: { type: 'array', items: { type: 'number' } },
            nucleiLabels: { type: 'array', items: { type: 'integer' } },
            cellClassMask: { type: 'array', items: { type: 'integer' } },
            sections: { type: 'array' },
            masksFlat: { type: 'array' },
            sectionCount: { type: 'integer', minimum: 1 },
            width: { type: 'integer', minimum: 1 },
            height: { type: 'integer', minimum: 1 },
            params: { type: 'object' },
          },
          ['assay'],
        ),
        outputSchema: objSchema({
          privacyTier: { type: 'string' },
          assay: { type: 'string' },
          ruo_notice: { type: 'string' },
          report: { type: 'object' },
        }),
        annotations: READ_ONLY_LOCAL_ANNOTATIONS,
      },
      handler: async (args, runtime) => {
        const egress = checkExplicitPixelRequest(args, runtime);
        if (egress.blocked) return egress.outcome!;

        const assay = String(args.assay);
        if (assay === 'ihc') {
          const rgb = await resolveRgbPlanes(args, runtime.state, runtime.ctx.workspaceRoot);
          const report = await runIhcScoringWasm(rgb.r, rgb.g, rgb.b, rgb.width, rgb.height, {
            nucleiLabels: asOptionalNumberArray(args.nucleiLabels),
            cellClassMask: asOptionalNumberArray(args.cellClassMask),
            params: args.params as IhcScoringParams | undefined,
          });
          return {
            pixelBlockEmitted: false,
            imageSha256: rgb.sha256 ?? report.report_sha256,
            structuredContent: {
              privacyTier: runtime.policy.tier,
              assay,
              ruo_notice: report.ruo_notice || V2_RUO_NOTICE,
              report,
            },
          };
        }
        if (assay === 'brightfield_stain') {
          const rgb = await resolveRgbPlanes(args, runtime.state, runtime.ctx.workspaceRoot);
          const report = await runBrightfieldStainWasm(
            rgb.r,
            rgb.g,
            rgb.b,
            rgb.width,
            rgb.height,
            args.params as BrightfieldStainParams | undefined,
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: rgb.sha256 ?? report.report_sha256,
            structuredContent: {
              privacyTier: runtime.policy.tier,
              assay,
              ruo_notice: report.ruo_notice || V2_RUO_NOTICE,
              report,
            },
          };
        }
        if (assay === 'stereology_cavalieri_counts') {
          if (!Array.isArray(args.sections)) {
            throw new Error('assay="stereology_cavalieri_counts" requires sections array.');
          }
          const report = await runStereologyCavalieriCountsWasm(
            args.sections as CavalieriSectionInput[],
            args.params as CavalieriParams | undefined,
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: report.report_sha256,
            structuredContent: {
              privacyTier: runtime.policy.tier,
              assay,
              ruo_notice: report.ruo_notice || V2_RUO_NOTICE,
              report,
            },
          };
        }
        if (assay === 'stereology_cavalieri_masks') {
          const sectionCount = asPositiveInt(args.sectionCount, 'sectionCount');
          const width = asPositiveInt(args.width, 'width');
          const height = asPositiveInt(args.height, 'height');
          const report = await runStereologyCavalieriMasksWasm(
            asNumberArray(args.masksFlat, 'masksFlat'),
            sectionCount,
            width,
            height,
            args.params as CavalieriParams | undefined,
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: report.report_sha256,
            structuredContent: {
              privacyTier: runtime.policy.tier,
              assay,
              ruo_notice: report.ruo_notice || V2_RUO_NOTICE,
              report,
            },
          };
        }
        if (assay === 'stereology_fractionator') {
          if (!Array.isArray(args.sections)) {
            throw new Error('assay="stereology_fractionator" requires sections array.');
          }
          const report = await runStereologyFractionatorWasm(
            args.sections as FractionatorSectionInput[],
            args.params as FractionatorParams | undefined,
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: report.report_sha256,
            structuredContent: {
              privacyTier: runtime.policy.tier,
              assay,
              ruo_notice: report.ruo_notice || V2_RUO_NOTICE,
              report,
            },
          };
        }
        throw new Error(`Unsupported pathology assay "${assay}".`);
      },
    },

    // =========================================================================
    // 10. pixelogy_em_analyze — Electron Microscopy Suite
    // =========================================================================
    {
      descriptor: {
        name: 'pixelogy_em_analyze',
        title: 'TEM/SEM Electron Microscopy Suite (Mitochondria/ER-Mito, Myelin g-Ratio, Vesicles/NP, FFT d-Spacing)',
        description:
          'Run deterministic pure-Rust WASM electron microscopy engines: mitochondria morphology & ER-mito contact distance, myelin g-ratio, vesicle/nanoparticle size distribution (D10/D50/D90, PDI), and 2D FFT crystallographic lattice d-spacing.',
        inputSchema: v2InputSchema(
          {
            assay: {
              type: 'string',
              enum: ['mitochondria', 'myelin_gratio', 'vesicles', 'fft_dspacing'],
            },
            assetId: { type: 'string' },
            filePath: { type: 'string' },
            image: { type: 'array', items: { type: 'number' } },
            mitoMask: { type: 'array', items: { type: 'integer' } },
            erMask: { type: 'array' },
            axonMask: { type: 'array', items: { type: 'integer' } },
            myelinMask: { type: 'array', items: { type: 'integer' } },
            width: { type: 'integer', minimum: 1 },
            height: { type: 'integer', minimum: 1 },
            params: { type: 'object' },
          },
          ['assay'],
        ),
        outputSchema: objSchema({
          privacyTier: { type: 'string' },
          assay: { type: 'string' },
          report: { type: 'object' },
        }),
        annotations: READ_ONLY_LOCAL_ANNOTATIONS,
      },
      handler: async (args, runtime) => {
        const egress = checkExplicitPixelRequest(args, runtime);
        if (egress.blocked) return egress.outcome!;

        const assay = String(args.assay);
        if (assay === 'mitochondria') {
          let width: number;
          let height: number;
          let mitoMask: number[];
          let erMask = asOptionalNumberArray(args.erMask);
          let sha256: string | undefined;

          if (args.mitoMask !== undefined) {
            width = asPositiveInt(args.width, 'width');
            height = asPositiveInt(args.height, 'height');
            mitoMask = asNumberArray(args.mitoMask, 'mitoMask');
          } else {
            const mp = await resolveMultiPlane2d(args, runtime.state, runtime.ctx.workspaceRoot);
            width = mp.width;
            height = mp.height;
            sha256 = mp.sha256;
            mitoMask = deriveConnectedLabelMask(mp.planes[0]!, width, height, 0.5);
            if (!erMask && mp.planes[1]) {
              erMask = deriveConnectedLabelMask(mp.planes[1]!, width, height, 0.5).map((v) =>
                v > 0 ? 1 : 0,
              );
            }
          }

          const report = await runEmMitochondriaWasm(mitoMask, width, height, {
            erMask,
            params: args.params as EmMitoParams | undefined,
          });
          return {
            pixelBlockEmitted: false,
            imageSha256: sha256 ?? report.report_sha256,
            structuredContent: { privacyTier: runtime.policy.tier, assay, report },
          };
        }
        if (assay === 'myelin_gratio') {
          let width: number;
          let height: number;
          let axonMask: number[];
          let myelinMask: number[];
          let sha256: string | undefined;

          if (args.axonMask !== undefined && args.myelinMask !== undefined) {
            width = asPositiveInt(args.width, 'width');
            height = asPositiveInt(args.height, 'height');
            axonMask = asNumberArray(args.axonMask, 'axonMask');
            myelinMask = asNumberArray(args.myelinMask, 'myelinMask');
          } else {
            const mp = await resolveMultiPlane2d(args, runtime.state, runtime.ctx.workspaceRoot);
            width = mp.width;
            height = mp.height;
            sha256 = mp.sha256;
            const p0 = mp.planes[0]!;
            const p1 = mp.planes[1];
            axonMask =
              args.axonMask !== undefined
                ? asNumberArray(args.axonMask, 'axonMask')
                : deriveConnectedLabelMask(p0, width, height, 1.0);
            myelinMask =
              args.myelinMask !== undefined
                ? asNumberArray(args.myelinMask, 'myelinMask')
                : p1
                  ? deriveConnectedLabelMask(p1, width, height, 0.5)
                  : deriveConnectedLabelMask(p0, width, height, 0.25);
          }

          const report = await runMyelinGRatioWasm(
            axonMask,
            myelinMask,
            width,
            height,
            args.params as MyelinGRatioParams | undefined,
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: sha256 ?? report.report_sha256,
            structuredContent: { privacyTier: runtime.policy.tier, assay, report },
          };
        }
        if (assay === 'vesicles') {
          const plane = await resolveSinglePlane2d(args, runtime.state, 'image', runtime.ctx.workspaceRoot);
          const res = await runVesiclesNanoparticlesWasm(
            plane.pixels,
            plane.width,
            plane.height,
            args.params as VesicleNanoparticleParams | undefined,
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: plane.sha256 ?? res.report.report_sha256,
            structuredContent: { privacyTier: runtime.policy.tier, assay, report: res.report },
          };
        }
        if (assay === 'fft_dspacing') {
          const plane = await resolveSinglePlane2d(args, runtime.state, 'image', runtime.ctx.workspaceRoot);
          const res = await runFftDSpacingWasm(
            plane.pixels,
            plane.width,
            plane.height,
            args.params as FftDSpacingParams | undefined,
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: plane.sha256 ?? res.report.report_sha256,
            structuredContent: { privacyTier: runtime.policy.tier, assay, report: res.report },
          };
        }
        throw new Error(`Unsupported em assay "${assay}".`);
      },
    },

    // =========================================================================
    // 11. pixelogy_physiology_analyze — Beat, Arena, CASA, Spines, Miniscope, Plant, Microfluidics
    // =========================================================================
    {
      descriptor: {
        name: 'pixelogy_physiology_analyze',
        title: 'Physiology, Behavior, Neuro, Miniscope, Plant & Microfluidics Suite',
        description:
          'Run deterministic pure-Rust WASM physiology & bioengineering engines: cardiomyocyte/cilia beat kinetics, overhead arena behavior tracking, CASA motility (VCL/VSL/VAP), dendritic spine typing, miniscope CNMF-lite footprints, plant root/leaf morphology, microfluidic droplet CV%, and sessile-drop contact angle.',
        inputSchema: v2InputSchema(
          {
            assay: {
              type: 'string',
              enum: [
                'beat_kinetics',
                'arena_behavior',
                'casa_tracks',
                'casa_stack',
                'dendritic_spines',
                'miniscope_cnmf',
                'plant_morphology',
                'microfluidic_droplets',
                'contact_angle',
              ],
            },
            assetId: { type: 'string' },
            filePath: { type: 'string' },
            frames: { type: 'array', items: { type: 'number' } },
            frameCount: { type: 'integer', minimum: 1 },
            image: { type: 'array', items: { type: 'number' } },
            dropletImage: { type: 'array', items: { type: 'number' } },
            cellChannel: { type: 'array', items: { type: 'number' } },
            dendriteMask: { type: 'array' },
            shaftMask: { type: 'array' },
            rootImage: { type: 'array', items: { type: 'number' } },
            rootWidth: { type: 'integer' },
            rootHeight: { type: 'integer' },
            leafRgb: { type: 'array', items: { type: 'integer' } },
            leafWidth: { type: 'integer' },
            leafHeight: { type: 'integer' },
            tracks: { type: 'array' },
            zones: { type: 'array' },
            width: { type: 'integer', minimum: 1 },
            height: { type: 'integer', minimum: 1 },
            params: { type: 'object' },
          },
          ['assay'],
        ),
        outputSchema: objSchema({
          privacyTier: { type: 'string' },
          assay: { type: 'string' },
          report: { type: 'object' },
        }),
        annotations: READ_ONLY_LOCAL_ANNOTATIONS,
      },
      handler: async (args, runtime) => {
        const egress = checkExplicitPixelRequest(args, runtime);
        if (egress.blocked) return egress.outcome!;

        const assay = String(args.assay);
        if (assay === 'beat_kinetics') {
          let frames: number[] | Float64Array;
          let frameCount: number;
          let width: number;
          let height: number;
          let sha256: string | undefined;

          if (args.frames !== undefined) {
            frames = asNumberArray(args.frames, 'frames');
            frameCount = asPositiveInt(args.frameCount, 'frameCount');
            width = asPositiveInt(args.width, 'width');
            height = asPositiveInt(args.height, 'height');
          } else {
            const mp = await resolveMultiPlane2d(args, runtime.state, runtime.ctx.workspaceRoot);
            sha256 = mp.sha256;
            frameCount = mp.planes.length;
            width = mp.width;
            height = mp.height;
            if (frameCount < 3) {
              throw new Error(
                `assay="beat_kinetics" requires a multi-frame time-series stack (>= 3 frames; loaded image has ${frameCount} plane(s)).`,
              );
            }
            const flat = new Float64Array(frameCount * width * height);
            for (let f = 0; f < frameCount; f += 1) {
              flat.set(mp.planes[f]!, f * width * height);
            }
            frames = flat;
          }

          const report = await runBeatKineticsWasm(
            frames,
            frameCount,
            width,
            height,
            args.params as BeatKineticsParams | undefined,
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: sha256 ?? report.report_sha256,
            structuredContent: { privacyTier: runtime.policy.tier, assay, report },
          };
        }
        if (assay === 'arena_behavior') {
          const res = await runArenaBehaviorWasm(
            asNumberArray(args.frames, 'frames'),
            asPositiveInt(args.frameCount, 'frameCount'),
            asPositiveInt(args.width, 'width'),
            asPositiveInt(args.height, 'height'),
            {
              zones: Array.isArray(args.zones) ? (args.zones as ArenaZone[]) : undefined,
              params: args.params as ArenaBehaviorParams | undefined,
            },
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: res.report.report_sha256,
            structuredContent: { privacyTier: runtime.policy.tier, assay, report: res.report },
          };
        }
        if (assay === 'casa_tracks') {
          if (!Array.isArray(args.tracks)) {
            throw new Error('assay="casa_tracks" requires tracks array.');
          }
          const report = await runCasaMotilityWasm(
            args.tracks as CasaTrackInput[],
            args.params as CasaParams | undefined,
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: report.report_sha256,
            structuredContent: { privacyTier: runtime.policy.tier, assay, report },
          };
        }
        if (assay === 'casa_stack') {
          const report = await runCasaMotilityStackWasm(
            asNumberArray(args.frames, 'frames'),
            asPositiveInt(args.frameCount, 'frameCount'),
            asPositiveInt(args.width, 'width'),
            asPositiveInt(args.height, 'height'),
            args.params as CasaStackParams | undefined,
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: report.report_sha256,
            structuredContent: { privacyTier: runtime.policy.tier, assay, report },
          };
        }
        if (assay === 'dendritic_spines') {
          const report = await runDendriticSpinesWasm(
            asNumberArray(args.dendriteMask, 'dendriteMask'),
            asPositiveInt(args.width, 'width'),
            asPositiveInt(args.height, 'height'),
            {
              shaftMask: asOptionalNumberArray(args.shaftMask),
              params: args.params as DendriticSpineParams | undefined,
            },
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: report.report_sha256,
            structuredContent: { privacyTier: runtime.policy.tier, assay, report },
          };
        }
        if (assay === 'miniscope_cnmf') {
          const res = await runMiniscopeCnmfWasm(
            asNumberArray(args.frames, 'frames'),
            asPositiveInt(args.frameCount, 'frameCount'),
            asPositiveInt(args.width, 'width'),
            asPositiveInt(args.height, 'height'),
            args.params as MiniscopeCnmfParams | undefined,
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: res.report.report_sha256,
            structuredContent: { privacyTier: runtime.policy.tier, assay, report: res.report },
          };
        }
        if (assay === 'plant_morphology') {
          const res = await runPlantMorphologyWasm({
            rootImage: asOptionalNumberArray(args.rootImage),
            rootWidth: typeof args.rootWidth === 'number' ? Math.floor(args.rootWidth) : undefined,
            rootHeight: typeof args.rootHeight === 'number' ? Math.floor(args.rootHeight) : undefined,
            leafRgb: asOptionalNumberArray(args.leafRgb),
            leafWidth: typeof args.leafWidth === 'number' ? Math.floor(args.leafWidth) : undefined,
            leafHeight: typeof args.leafHeight === 'number' ? Math.floor(args.leafHeight) : undefined,
            params: args.params as PlantMorphologyParams | undefined,
          });
          return {
            pixelBlockEmitted: false,
            imageSha256: res.report.report_sha256,
            structuredContent: { privacyTier: runtime.policy.tier, assay, report: res.report },
          };
        }
        if (assay === 'microfluidic_droplets') {
          const plane = await resolveSinglePlane2d(
            args,
            runtime.state,
            args.dropletImage !== undefined ? 'dropletImage' : 'image',
            runtime.ctx.workspaceRoot,
          );
          const res = await runMicrofluidicDropletsWasm(
            plane.pixels,
            plane.width,
            plane.height,
            {
              cellChannel: asOptionalNumberArray(args.cellChannel),
              params: args.params as MicrofluidicDropletParams | undefined,
            },
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: plane.sha256 ?? res.report.report_sha256,
            structuredContent: { privacyTier: runtime.policy.tier, assay, report: res.report },
          };
        }
        if (assay === 'contact_angle') {
          const plane = await resolveSinglePlane2d(args, runtime.state, 'image', runtime.ctx.workspaceRoot);
          const report = await runContactAngleWasm(
            plane.pixels,
            plane.width,
            plane.height,
            args.params as ContactAngleParams | undefined,
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: plane.sha256 ?? report.report_sha256,
            structuredContent: { privacyTier: runtime.policy.tier, assay, report },
          };
        }
        throw new Error(`Unsupported physiology assay "${assay}".`);
      },
    },

    // =========================================================================
    // 12. pixelogy_preclinical_analyze — IVIS Flux, Micro-CT Bone, 3D Tumor [RUO]
    // =========================================================================
    {
      descriptor: {
        name: 'pixelogy_preclinical_analyze',
        title: 'Preclinical 3D & In Vivo Suite (IVIS Flux, Micro-CT Bone, 3D Tumor Volume — RUO)',
        description:
          'Research Use Only — Not for Clinical Diagnosis (RUO). Run deterministic pure-Rust WASM preclinical imaging quantification: IVIS bioluminescence/fluorescence photon flux, Micro-CT bone morphometry (BV/TV, Tb.Th, Tb.Sp, Tb.N, BMD), and 3D DICOM/NIfTI tumor volume + RECIST 3D.',
        inputSchema: v2InputSchema(
          {
            assay: {
              type: 'string',
              enum: ['ivis_flux', 'micro_ct_bone', 'tumor_volume_3d'],
            },
            assetId: { type: 'string' },
            filePath: { type: 'string' },
            image: { type: 'array', items: { type: 'number' } },
            volumeHu: { type: 'array', items: { type: 'number' } },
            volume: { type: 'array', items: { type: 'number' } },
            voiMask: { type: 'array' },
            tumorMask: { type: 'array' },
            width: { type: 'integer', minimum: 1 },
            height: { type: 'integer', minimum: 1 },
            depth: { type: 'integer', minimum: 1 },
            params: { type: 'object' },
          },
          ['assay'],
        ),
        outputSchema: objSchema({
          privacyTier: { type: 'string' },
          assay: { type: 'string' },
          ruo_notice: { type: 'string' },
          report: { type: 'object' },
        }),
        annotations: READ_ONLY_LOCAL_ANNOTATIONS,
      },
      handler: async (args, runtime) => {
        const egress = checkExplicitPixelRequest(args, runtime);
        if (egress.blocked) return egress.outcome!;

        const assay = String(args.assay);
        if (assay === 'ivis_flux') {
          const plane = await resolveSinglePlane2d(args, runtime.state, 'image', runtime.ctx.workspaceRoot);
          const params = args.params as IvisFluxParams | undefined;
          if (!params || !Array.isArray(params.rois)) {
            throw new Error('assay="ivis_flux" requires params.rois array.');
          }
          const report = await runIvisFluxWasm(plane.pixels, plane.width, plane.height, params);
          return {
            pixelBlockEmitted: false,
            imageSha256: plane.sha256 ?? report.report_sha256,
            structuredContent: {
              privacyTier: runtime.policy.tier,
              assay,
              ruo_notice: report.ruo_notice || V2_RUO_NOTICE,
              report,
            },
          };
        }
        if (assay === 'micro_ct_bone') {
          const vol = await resolveVolume3d(
            args,
            runtime.state,
            args.volumeHu !== undefined ? 'volumeHu' : 'volume',
            runtime.ctx.workspaceRoot,
          );
          const report = await runMicroCtBoneWasm(vol.volume, vol.width, vol.height, vol.depth, {
            voiMask: asOptionalNumberArray(args.voiMask),
            params: args.params as MicroCtBoneParams | undefined,
          });
          return {
            pixelBlockEmitted: false,
            imageSha256: vol.sha256 ?? report.report_sha256,
            structuredContent: {
              privacyTier: runtime.policy.tier,
              assay,
              ruo_notice: report.ruo_notice || V2_RUO_NOTICE,
              report,
            },
          };
        }
        if (assay === 'tumor_volume_3d') {
          const vol = await resolveVolume3d(args, runtime.state, 'volume', runtime.ctx.workspaceRoot);
          const report = await runTumorVolume3dWasm(
            vol.volume,
            asNumberArray(args.tumorMask, 'tumorMask'),
            vol.width,
            vol.height,
            vol.depth,
            args.params as TumorVolume3dParams | undefined,
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: vol.sha256 ?? report.report_sha256,
            structuredContent: {
              privacyTier: runtime.policy.tier,
              assay,
              ruo_notice: report.ruo_notice || V2_RUO_NOTICE,
              report,
            },
          };
        }
        throw new Error(`Unsupported preclinical assay "${assay}".`);
      },
    },

    // =========================================================================
    // 13. pixelogy_biophysics_analyze — FLIM Phasor/Decay & SMLM DBSCAN/FRC
    // =========================================================================
    {
      descriptor: {
        name: 'pixelogy_biophysics_analyze',
        title: 'Biophysics Suite (FLIM Phasor & Lifetime Decay, SMLM DBSCAN & FRC Resolution)',
        description:
          'Run deterministic pure-Rust WASM biophysics engines: FLIM (g,s) phasor & 2-component tie-line unmixing, FLIM TCSPC single/bi-exponential decay fitting, SMLM 2D/3D DBSCAN clustering, and SMLM Fourier Ring Correlation (FRC) resolution.',
        inputSchema: v2InputSchema(
          {
            assay: {
              type: 'string',
              enum: ['flim_phasor', 'flim_decay', 'smlm_dbscan', 'smlm_frc'],
            },
            assetId: { type: 'string' },
            filePath: { type: 'string' },
            decayStack: { type: 'array', items: { type: 'number' } },
            timeBins: { type: 'integer', minimum: 1 },
            referenceDecay: { type: 'array', items: { type: 'number' } },
            width: { type: 'integer', minimum: 1 },
            height: { type: 'integer', minimum: 1 },
            timeNs: { type: 'array', items: { type: 'number' } },
            counts: { type: 'array', items: { type: 'number' } },
            xNm: { type: 'array', items: { type: 'number' } },
            yNm: { type: 'array', items: { type: 'number' } },
            zNm: { type: 'array', items: { type: 'number' } },
            params: { type: 'object' },
          },
          ['assay'],
        ),
        outputSchema: objSchema({
          privacyTier: { type: 'string' },
          assay: { type: 'string' },
          report: { type: 'object' },
        }),
        annotations: READ_ONLY_LOCAL_ANNOTATIONS,
      },
      handler: async (args, runtime) => {
        const egress = checkExplicitPixelRequest(args, runtime);
        if (egress.blocked) return egress.outcome!;

        const assay = String(args.assay);
        if (assay === 'flim_phasor') {
          let decayStack: number[] | Float64Array;
          let timeBins: number;
          let width: number;
          let height: number;
          let sha256: string | undefined;

          if (args.decayStack !== undefined) {
            decayStack = asNumberArray(args.decayStack, 'decayStack');
            timeBins = asPositiveInt(args.timeBins, 'timeBins');
            width = asPositiveInt(args.width, 'width');
            height = asPositiveInt(args.height, 'height');
          } else {
            const mp = await resolveMultiPlane2d(args, runtime.state, runtime.ctx.workspaceRoot);
            sha256 = mp.sha256;
            timeBins = mp.planes.length;
            width = mp.width;
            height = mp.height;
            if (timeBins < 4) {
              throw new Error(
                `assay="flim_phasor" requires >= 4 time-bin planes (loaded image has ${timeBins} plane(s)).`,
              );
            }
            const flat = new Float64Array(timeBins * width * height);
            for (let b = 0; b < timeBins; b += 1) {
              flat.set(mp.planes[b]!, b * width * height);
            }
            decayStack = flat;
          }

          const res = await runFlimPhasorWasm(decayStack, timeBins, width, height, {
            referenceDecay: asOptionalNumberArray(args.referenceDecay),
            params: args.params as FlimPhasorParams | undefined,
          });
          return {
            pixelBlockEmitted: false,
            imageSha256: sha256 ?? res.report.report_sha256,
            structuredContent: { privacyTier: runtime.policy.tier, assay, report: res.report },
          };
        }
        if (assay === 'flim_decay') {
          const report = await runFlimDecayWasm(
            asNumberArray(args.timeNs, 'timeNs'),
            asNumberArray(args.counts, 'counts'),
            args.params as FlimDecayParams | undefined,
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: report.report_sha256,
            structuredContent: { privacyTier: runtime.policy.tier, assay, report },
          };
        }
        if (assay === 'smlm_dbscan') {
          const res = await runSmlmDbscanWasm(
            asNumberArray(args.xNm, 'xNm'),
            asNumberArray(args.yNm, 'yNm'),
            {
              zNm: asOptionalNumberArray(args.zNm),
              params: args.params as SmlmDbscanParams | undefined,
            },
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: res.report.report_sha256,
            structuredContent: { privacyTier: runtime.policy.tier, assay, report: res.report },
          };
        }
        if (assay === 'smlm_frc') {
          const report = await runSmlmFrcWasm(
            asNumberArray(args.xNm, 'xNm'),
            asNumberArray(args.yNm, 'yNm'),
            args.params as SmlmFrcParams | undefined,
          );
          return {
            pixelBlockEmitted: false,
            imageSha256: report.report_sha256,
            structuredContent: { privacyTier: runtime.policy.tier, assay, report },
          };
        }
        throw new Error(`Unsupported biophysics assay "${assay}".`);
      },
    },
    // =========================================================================
    // 14. pixelogy_models_list (BYO-ONNX catalog + runtime readiness)
    // =========================================================================
    {
      descriptor: {
        name: 'pixelogy_models_list',
        title: 'List Cleared BYO-ONNX Models & Runtimes',
        description:
          'List all commercial-safe, permissive-SPDX BYO-ONNX model templates (0 bundled weights) with Tier A/B badges, runtime backend, decoder task, verified datasets, export recipes, and runtime readiness.',
        inputSchema: v2InputSchema({
          tier: {
            type: 'string',
            enum: ['tier_a', 'tier_b', 'tier_a_tract', 'tier_b_gpu_ort'],
            description: 'Optional filter for Tier A (built-in tract-onnx) or Tier B (opt-in GPU/ORT) templates.',
          },
          task: {
            type: 'string',
            description: 'Optional filter matching a ModelTask or decoderTask (e.g. spotiflow_2d, instanseg_2d, stardist_2d).',
          },
          includeRuntimeReadiness: {
            type: 'boolean',
            description: 'Include Tier A/B runtime readiness summary (default true).',
          },
        }),
        outputSchema: objSchema({
          privacyTier: { type: 'string' },
          pixelDataEmitted: { type: 'boolean' },
          count: { type: 'number' },
          tierFilter: { type: ['string', 'null'] },
          allLicenseCleared: { type: 'boolean' },
          zeroBundledWeights: { type: 'boolean' },
          models: { type: 'array' },
          runtimeReadiness: { type: 'object' },
        }),
        annotations: READ_ONLY_LOCAL_ANNOTATIONS,
      },
      handler: async (args, runtime) => {
        const pxCheck = checkExplicitPixelRequest(args, runtime);
        if (pxCheck.blocked && pxCheck.outcome) {
          return pxCheck.outcome;
        }
        const catalogMod = await loadMcpModelCatalogModule();
        let tierFilter: McpModelTier | null = null;
        if (typeof args.tier === 'string' && args.tier.trim().length > 0) {
          const norm = args.tier.trim().toLowerCase().replace(/-/g, '_');
          if (norm === 'tier_a' || norm === 'tier_a_tract') {
            tierFilter = 'tier_a_tract';
          } else if (norm === 'tier_b' || norm === 'tier_b_gpu_ort') {
            tierFilter = 'tier_b_gpu_ort';
          } else {
            throw new Error(`Invalid tier filter "${args.tier}". Expected tier_a or tier_b.`);
          }
        }

        const taskFilter =
          typeof args.task === 'string' && args.task.trim().length > 0
            ? args.task.trim().toLowerCase()
            : null;

        const filtered = catalogMod.MODEL_CATALOG.filter((entry) => {
          if (tierFilter && entry.tier !== tierFilter) return false;
          if (taskFilter) {
            const matchesTask = entry.tasks.some((t) => t.toLowerCase() === taskFilter);
            const matchesDecoder = (entry.decoderTask ?? '').toLowerCase() === taskFilter;
            if (!matchesTask && !matchesDecoder) return false;
          }
          return true;
        });

        const models = filtered.map((entry) => ({
          ...entry,
          licenseValidation: catalogMod.validateModelLicense(entry, { allowTemplateDigest: true }),
        }));
        const allLicenseCleared = models.every((m) => m.licenseValidation.valid);

        const includeReadiness = args.includeRuntimeReadiness !== false;
        const runtimeReadiness = includeReadiness
          ? await buildMcpOnnxRuntimeReadiness(catalogMod, undefined, runtime.ctx.pixelogyHomeDir, runtime.policy.scrubPhiMetadata)
          : undefined;

        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            count: models.length,
            tierFilter,
            taskFilter,
            allLicenseCleared,
            zeroBundledWeights: true,
            models,
            ...(runtimeReadiness ? { runtimeReadiness } : {}),
          },
        };
      },
    },
    // =========================================================================
    // 15. pixelogy_models_inspect (Inspect template or audit BYO-ONNX manifest)
    // =========================================================================
    {
      descriptor: {
        name: 'pixelogy_models_inspect',
        title: 'Inspect BYO-ONNX Model & Enforce License Firewall',
        description:
          'Inspect a catalog BYO-ONNX template (resolving legacy aliases) or audit a user-supplied ONNX manifest against Pixelogy hardened permissive-SPDX and provenance firewall, returning tier, runtime, decoderTask, exportRecipe, and runtime readiness.',
        inputSchema: v2InputSchema({
          modelId: {
            type: 'string',
            description: 'Catalog model ID (or legacy alias such as microsam-vit-b-encoder-onnx).',
          },
          manifest: {
            type: 'object',
            description: 'Optional user-supplied BYO-ONNX manifest object to validate against the hardened firewall.',
          },
          allowTemplateDigest: {
            type: 'boolean',
            description: 'Permit expectedSha256=null on catalog templates with requiresUserWeights=true (default true for catalog lookup, false for user manifest audit).',
          },
        }),
        outputSchema: objSchema({
          privacyTier: { type: 'string' },
          pixelDataEmitted: { type: 'boolean' },
          model: { type: 'object' },
          licenseValidation: { type: 'object' },
          runtimeReadiness: { type: 'object' },
        }),
        annotations: READ_ONLY_LOCAL_ANNOTATIONS,
      },
      handler: async (args, runtime) => {
        const pxCheck = checkExplicitPixelRequest(args, runtime);
        if (pxCheck.blocked && pxCheck.outcome) {
          return pxCheck.outcome;
        }
        const catalogMod = await loadMcpModelCatalogModule();
        const hasManifest = args.manifest !== undefined && args.manifest !== null && typeof args.manifest === 'object';
        const rawModelId = typeof args.modelId === 'string' ? args.modelId.trim() : '';

        if (!hasManifest && !rawModelId) {
          throw new Error('Provide either "modelId" or "manifest" to pixelogy_models_inspect.');
        }

        let entry: McpOnnxModelEntry | undefined;
        let resolvedFromAlias: string | undefined;
        let allowTemplateDigest: boolean;

        if (hasManifest) {
          const raw = args.manifest as Record<string, unknown>;
          entry = {
            id: String(raw['id'] ?? ''),
            name: String(raw['name'] ?? ''),
            version: String(raw['version'] ?? '1.0.0'),
            license: String(raw['license'] ?? ''),
            spdxId: String(raw['spdxId'] ?? raw['spdx_id'] ?? ''),
            commercialSafe: Boolean(raw['commercialSafe'] ?? raw['commercial_safe'] ?? false),
            expectedSha256:
              typeof (raw['expectedSha256'] ?? raw['expected_sha256']) === 'string'
                ? String(raw['expectedSha256'] ?? raw['expected_sha256'])
                : null,
            ...(raw['requiresUserWeights'] !== undefined || raw['requires_user_weights'] !== undefined
              ? {
                  requiresUserWeights: Boolean(
                    raw['requiresUserWeights'] ?? raw['requires_user_weights'],
                  ),
                }
              : {}),
            sizeMb: Number(raw['sizeMb'] ?? raw['size_mb'] ?? 0),
            ...(raw['tier'] === 'tier_a_tract' || raw['tier'] === 'tier_b_gpu_ort'
              ? { tier: raw['tier'] }
              : {}),
            ...(raw['runtime'] === 'tract_onnx_cpu' ||
            raw['runtime'] === 'webgpu_ort' ||
            raw['runtime'] === 'ort_dynamic_gpu'
              ? { runtime: raw['runtime'] }
              : {}),
            ...(typeof (raw['decoderTask'] ?? raw['decoder_task']) === 'string'
              ? { decoderTask: String(raw['decoderTask'] ?? raw['decoder_task']) }
              : {}),
            ...(typeof (raw['exportRecipe'] ?? raw['export_recipe']) === 'string'
              ? { exportRecipe: String(raw['exportRecipe'] ?? raw['export_recipe']) }
              : {}),
            tasks: Array.isArray(raw['tasks']) ? raw['tasks'].map(String) : [],
            trainingDatasets: Array.isArray(raw['trainingDatasets'] ?? raw['training_datasets'])
              ? ((raw['trainingDatasets'] ?? raw['training_datasets']) as unknown[]).map(String)
              : [],
            citation: String(raw['citation'] ?? ''),
            sourceUrl: String(raw['sourceUrl'] ?? raw['source_url'] ?? ''),
            ...(typeof raw['notes'] === 'string' ? { notes: raw['notes'] } : {}),
          };
          allowTemplateDigest =
            typeof args.allowTemplateDigest === 'boolean' ? args.allowTemplateDigest : false;
        } else {
          const lookup = catalogMod.findCatalogModel ?? catalogMod.getModelCatalogEntry;
          entry = lookup(rawModelId);
          if (!entry) {
            return {
              isError: true,
              pixelBlockEmitted: false,
              structuredContent: {
                privacyTier: runtime.policy.tier,
                pixelDataEmitted: false,
                code: 'MODEL_NOT_FOUND',
                message: `Unknown BYO-ONNX catalog model ID "${rawModelId}".`,
              },
            };
          }
          if (entry.id !== rawModelId) {
            resolvedFromAlias = rawModelId;
          }
          allowTemplateDigest =
            typeof args.allowTemplateDigest === 'boolean' ? args.allowTemplateDigest : true;
        }

        const licenseValidation = catalogMod.validateModelLicense(entry, { allowTemplateDigest });
        const runtimeReadiness = await buildMcpOnnxRuntimeReadiness(
          catalogMod,
          entry,
          runtime.ctx.pixelogyHomeDir,
          runtime.policy.scrubPhiMetadata,
        );

        if (!licenseValidation.valid) {
          return {
            isError: true,
            pixelBlockEmitted: false,
            structuredContent: {
              privacyTier: runtime.policy.tier,
              pixelDataEmitted: false,
              code: 'MODEL_LICENSE_BLOCKED',
              model: entry,
              licenseValidation,
              runtimeReadiness,
            },
          };
        }

        return {
          pixelBlockEmitted: false,
          structuredContent: {
            privacyTier: runtime.policy.tier,
            pixelDataEmitted: false,
            model: entry,
            ...(resolvedFromAlias ? { resolvedFromAlias } : {}),
            licenseValidation,
            runtimeReadiness,
          },
        };
      },
    },
  ];
}

function inspectLocalOrtRuntimeStaging(
  pixelogyHomeDir?: string,
  scrubPaths = false,
): {
  stagedLibraryFound: boolean;
  sha256SidecarPresent: boolean;
  libraryPath: string | null;
  statusNote: string;
} {
  if (!pixelogyHomeDir) {
    return {
      stagedLibraryFound: false,
      sha256SidecarPresent: false,
      libraryPath: null,
      statusNote:
        'Opt-in native dynamic ONNX Runtime GPU backend (CUDA/CoreML/DirectML) is planned for native execution (dylib verification staging only).',
    };
  }
  const runtimesDir = path.join(pixelogyHomeDir, 'runtimes');
  const candidates =
    process.platform === 'darwin'
      ? ['libonnxruntime.dylib']
      : process.platform === 'win32'
        ? ['onnxruntime.dll', 'libonnxruntime.dll']
        : ['libonnxruntime.so'];

  try {
    const dirStat = fs.lstatSync(runtimesDir);
    if (dirStat.isSymbolicLink() || !dirStat.isDirectory()) {
      return {
        stagedLibraryFound: false,
        sha256SidecarPresent: false,
        libraryPath: null,
        statusNote:
          'Blocked ~/.pixelogy/runtimes (must be a non-symlink directory). Dynamic native GPU execution is planned (dylib verification staging only).',
      };
    }
    if (process.platform !== 'win32' && (dirStat.mode & 0o022) !== 0) {
      return {
        stagedLibraryFound: false,
        sha256SidecarPresent: false,
        libraryPath: null,
        statusNote:
          'Blocked ~/.pixelogy/runtimes due to group/world-writable permissions. Dynamic native GPU execution is planned (dylib verification staging only).',
      };
    }

    for (const name of candidates) {
      const libPath = path.join(runtimesDir, name);
      try {
        const libStat = fs.lstatSync(libPath);
        if (libStat.isSymbolicLink() || !libStat.isFile()) continue;
        const sidecar = [
          path.join(runtimesDir, `${name}.sha256`),
          path.join(runtimesDir, 'onnxruntime.sha256'),
        ].find((p) => {
          try {
            const s = fs.lstatSync(p);
            return !s.isSymbolicLink() && s.isFile();
          } catch {
            return false;
          }
        });
        return {
          stagedLibraryFound: true,
          sha256SidecarPresent: Boolean(sidecar),
          libraryPath: redactFilePath(libPath, scrubPaths),
          statusNote: sidecar
            ? `Detected staged ${name} with .sha256 sidecar in ~/.pixelogy/runtimes (dylib verification staging only; dynamic native GPU execution is planned).`
            : `Detected staged ${name} in ~/.pixelogy/runtimes without .sha256 sidecar (dylib verification staging only; dynamic native GPU execution is planned).`,
        };
      } catch {
        // Candidate not present
      }
    }
  } catch {
    // ~/.pixelogy/runtimes not created yet
  }

  return {
    stagedLibraryFound: false,
    sha256SidecarPresent: false,
    libraryPath: null,
    statusNote:
      'No external ONNX Runtime shared library staged in ~/.pixelogy/runtimes. Dynamic native GPU execution is planned (dylib verification staging only).',
  };
}

async function buildMcpOnnxRuntimeReadiness(
  catalogMod: McpModelCatalogModule,
  entry?: McpOnnxModelEntry,
  pixelogyHomeDir?: string,
  scrubPaths = false,
): Promise<Record<string, unknown>> {
  const webgpuProbe = catalogMod.probeWebGpuOrtSupport
    ? await catalogMod.probeWebGpuOrtSupport()
    : {
        webgpuAvailable: false,
        ortWebLoaded: false,
        optInRequired: true as const,
        recommendedExecutionProviders: ['wasm'] as const,
        reason: 'WebGPU probe unavailable in current MCP host runtime.',
      };

  const ortStaging = inspectLocalOrtRuntimeStaging(pixelogyHomeDir, scrubPaths);

  const runtimes = [
    {
      id: 'tract_onnx_cpu',
      tier: 'tier_a_tract',
      builtIn: true,
      optIn: false,
      readyInDesktopAndHpc: true,
      description: 'Built-in pure-Rust tract-onnx CPU execution engine (zero installer bloat).',
    },
    {
      id: 'webgpu_ort',
      tier: 'tier_b_gpu_ort',
      builtIn: false,
      optIn: true,
      webgpuAvailable: webgpuProbe.webgpuAvailable,
      ortWebLoaded: webgpuProbe.ortWebLoaded,
      recommendedExecutionProviders: webgpuProbe.recommendedExecutionProviders,
      description: webgpuProbe.reason,
    },
    {
      id: 'ort_dynamic_gpu',
      tier: 'tier_b_gpu_ort',
      builtIn: false,
      optIn: true,
      planned: true,
      readyInDesktopAndHpc: false,
      stagedLibraryFound: ortStaging.stagedLibraryFound,
      sha256SidecarPresent: ortStaging.sha256SidecarPresent,
      libraryPath: ortStaging.libraryPath,
      description: ortStaging.statusNote,
    },
  ];

  const selectedRuntime = entry?.runtime
    ? runtimes.find((r) => r.id === entry.runtime)
    : undefined;

  return {
    zeroBundledWeights: true,
    defaultTierARuntime: 'tract_onnx_cpu',
    runtimes,
    ...(entry
      ? {
          modelTier: entry.tier ?? 'tier_a_tract',
          modelRuntime: entry.runtime ?? 'tract_onnx_cpu',
          modelDecoderTask: entry.decoderTask ?? null,
          requiresOptInTierB: entry.tier === 'tier_b_gpu_ort',
          selectedRuntimeStatus: selectedRuntime ?? null,
        }
      : {}),
  };
}
