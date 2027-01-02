import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  BIOSUITE_PORTS,
  CvdSimulationModeSchema,
  JOURNAL_PRESETS,
  JournalPresetIdSchema,
  OverlayItemSchema,
  type CvdSimulationMode,
  type JournalPresetId,
  type PrivacyPolicy,
} from '@pixelogy/data';
import type { McpAuditLogger } from './audit.js';
import {
  FIXTURE_CATALOG,
  PixelogyMcpState,
  applyPreprocessingStepToAsset,
  calibrateMolecularWeight,
  computeAssetMetrologyQc,
  computeChannelHistogram,
  computeColocalizationMetricsWasm,
  computeSpatialRipleyMetrics,
  detectBlotLanesWasm,
  detectPunctaInPlaneWasm,
  extractWsiDownsampleInfo,
  matchPStashGelDigest,
  normalizeBlotSignals,
  quantifyBioAssay,
  quantifyBlotBandsWasm,
  runReviewer2AuditOnWorkspace,
  segmentCellsInPlaneWasm,
  sniffFormatBytes,
  sniffFormatPath,
  transpileRecipeToCode,
  validateRecipeStrict,
  type BlotBackgroundMethod,
  type BlotBandRoiSpec,
  type BlotQuantifyOptions,
  type FixtureId,
} from './engine.js';
import { OsiHandoffError } from '@pixelogy/core';
import { renderAnnotatedPreviewPng, type PreviewLutName } from './png.js';
import {
  PRIVACY_PIXEL_REDACTED,
  evaluatePixelEgress,
  redactFilePath,
  sanitizeErrorMessage,
  sanitizePrivacyPolicyForOutput,
  scrubImageMetadataAllowlist,
  scrubMetadataRecord,
} from './privacy.js';
import {
  assertNoSymlinkComponentsMcp,
  assertWorkspacePathAllowed,
  writeAtomicPrivate0600,
} from './security.js';
import {
  MCP_SERVER_VERSION,
  type McpContentBlock,
  type McpToolCallResult,
  type McpToolDescriptor,
  type ToolExecutionContext,
} from './types.js';
import { createV2Tools } from './v2-tools.js';
import { createGrandPlanTools } from './grandplan-tools.js';

export interface RegisteredTool {
  descriptor: McpToolDescriptor;
  handler: (
    args: Record<string, unknown>,
    runtime: ToolHandlerRuntime,
  ) => Promise<ToolExecutionOutcome> | ToolExecutionOutcome;
}

export interface ToolHandlerRuntime {
  state: PixelogyMcpState;
  policy: PrivacyPolicy;
  ctx: ToolExecutionContext;
  audit: McpAuditLogger;
}

interface ToolExecutionOutcome {
  structuredContent: Record<string, unknown>;
  extraContent?: McpContentBlock[];
  isError?: boolean;
  pixelBlockEmitted?: boolean;
  imageSha256?: string;
  auditOutcome?: 'ok' | 'privacy_pixel_redacted' | 'error';
}

const SCHEMA_2020_12 = 'https://json-schema.org/draft/2020-12/schema';

const ALLOWED_PREVIEW_LUTS = new Set<PreviewLutName>([
  'grayscale',
  'grays_inverted',
  'viridis',
  'magma',
  'cyan',
  'magenta',
  'yellow',
]);

function assertAllowedLut(raw: unknown): PreviewLutName {
  if (typeof raw !== 'string' || !ALLOWED_PREVIEW_LUTS.has(raw as PreviewLutName)) {
    throw new Error(
      `Invalid or disallowed LUT "${String(raw)}". Allowed perceptually uniform / CVD-safe LUTs: ${Array.from(ALLOWED_PREVIEW_LUTS).join(', ')} (rainbow/jet LUTs are blocked).`,
    );
  }
  return raw as PreviewLutName;
}

function objSchema(
  properties: Record<string, unknown>,
  required?: string[],
): {
  $schema: string;
  type: 'object';
  properties: Record<string, unknown>;
  required?: string[];
  additionalProperties: boolean;
} {
  return {
    $schema: SCHEMA_2020_12,
    type: 'object',
    properties,
    ...(required && required.length > 0 ? { required } : {}),
    additionalProperties: false,
  };
}

const MAX_INLINE_RECORDS = 200;

const CLOSED_RECIPE_SCHEMA = {
  type: 'object',
  additionalProperties: false,
  properties: {
    $schema: { type: 'string' },
    schemaVersion: { type: 'string', enum: ['bioimg-recipe-v1'] },
    recipeId: { type: 'string' },
    name: { type: 'string' },
    description: { type: 'string' },
    createdAt: { type: 'string' },
    engineVersion: { type: 'string' },
    determinism: {
      type: 'object',
      additionalProperties: false,
      properties: {
        prng: { type: 'string', enum: ['chacha8', 'pcg32'] },
        seed: { type: 'integer', minimum: 0 },
        floatPolicy: {
          type: 'string',
          enum: ['ieee754-f64-accumulators', 'exact-u64-i128-and-neumaier-f64'],
        },
        rawInputHashRequired: { type: 'boolean' },
      },
    },
    inputContract: {
      type: 'object',
      additionalProperties: false,
      properties: {
        modality: { type: 'string' },
        requiredChannels: { type: 'array', items: { type: 'string' } },
        expectedBitDepth: { type: 'array', items: { type: 'integer' } },
        rejectSaturatedFractionAbove: { type: 'number', minimum: 0, maximum: 1 },
      },
    },
    steps: {
      type: 'array',
      items: {
        type: 'object',
        additionalProperties: false,
        properties: {
          stepId: { type: 'string' },
          op: { type: 'string' },
          inputs: { type: 'array', items: { type: 'string' } },
          params: { type: 'object', additionalProperties: true },
          expectedParity: {
            type: 'string',
            enum: ['EXACT', 'APPROXIMATE', 'EXTERNAL_MODEL_REQUIRED'],
          },
          notes: { type: 'string' },
        },
        required: ['stepId', 'op'],
      },
    },
    exportTargets: {
      type: 'object',
      additionalProperties: false,
      properties: {
        python: {
          type: 'object',
          additionalProperties: false,
          properties: {
            includeNapariViewer: { type: 'boolean' },
            targetPythonVersion: { type: 'string' },
          },
        },
        ijm: {
          type: 'object',
          additionalProperties: false,
          properties: {
            batchMode: { type: 'boolean' },
          },
        },
        sigcurve: {
          type: 'object',
          additionalProperties: false,
          properties: {
            yTitle: { type: 'string' },
            yUnits: { type: 'string' },
          },
        },
        flowcyto: {
          type: 'object',
          additionalProperties: false,
          properties: {
            fcsVersion: { type: 'string', enum: ['3.1', '3.2'] },
            enableSpatialBackSync: { type: 'boolean' },
          },
        },
      },
    },
  },
  required: ['schemaVersion', 'recipeId', 'name', 'createdAt', 'engineVersion', 'steps'],
};

function writeLargeTableArtifact(
  ctx: ToolExecutionContext,
  tableId: string,
  payload: Record<string, unknown>,
): string | undefined {
  if (!ctx.workspaceRoot) {
    return undefined;
  }
  const safeName = tableId.replace(/[^A-Za-z0-9._-]/g, '_');
  const outDir = path.join(ctx.workspaceRoot, '.pixelogy-artifacts');
  const artifactPath = path.join(outDir, `${safeName}.json`);
  // Propagate symlink refusals explicitly (never silently swallow symlink escape attempts).
  assertWorkspacePathAllowed(artifactPath, ctx.workspaceRoot);
  assertNoSymlinkComponentsMcp(artifactPath, ctx.workspaceRoot);
  writeAtomicPrivate0600(artifactPath, JSON.stringify(payload, null, 2), {
    dirMode: 0o700,
    stopAtDir: ctx.workspaceRoot,
  });
  return artifactPath;
}

function checkRuntimeBridgeAlive(runtimeFilePath: string): {
  available: boolean;
  pid?: number;
  wsUrl?: string;
} {
  if (!fs.existsSync(runtimeFilePath)) {
    return { available: false };
  }
  try {
    const data = JSON.parse(fs.readFileSync(runtimeFilePath, 'utf8')) as {
      pid?: number;
      wsUrl?: string;
    };
    if (typeof data.pid === 'number') {
      try {
        process.kill(data.pid, 0);
        return { available: true, pid: data.pid, wsUrl: data.wsUrl };
      } catch {
        return { available: false, pid: data.pid, wsUrl: data.wsUrl };
      }
    }
    return { available: false };
  } catch {
    return { available: false };
  }
}

export function createToolRegistry(): Map<string, RegisteredTool> {
  const tools: RegisteredTool[] = [
    // =========================================================================
    // 1. Inspection (4 tools)
    // =========================================================================
    {
      descriptor: {
        name: 'sniff_format',
        title: 'Sniff Bio-Image Format',
        description:
          'Inspect magic bytes of a file path or base64 header to classify TIFF/BigTIFF, OME-TIFF, OME-Zarr, Cytiva .gel, LI-COR, QPTIFF, SVS, CZI, or Bio-Rad .scn vs Leica .scn.',
        inputSchema: objSchema({
          filePath: { type: 'string', description: 'Local path to image or workspace file.' },
          headerBase64: { type: 'string', description: 'Optional base64 bytes if inspecting in-memory.' },
          filenameHint: { type: 'string', description: 'Optional filename for extension hints.' },
        }),
        outputSchema: objSchema({
          format: { type: 'string' },
          recognized: { type: 'boolean' },
          tier: { type: 'string' },
          requiresExternalBridge: { type: 'boolean' },
          bridgeHint: { type: 'string' },
          byteLength: { type: 'number' },
          sha256: { type: 'string' },
          dimensions: { type: 'object' },
          details: { type: 'object' },
          filePath: { type: 'string' },
        }),
        annotations: {
          readOnlyHint: true,
          idempotentHint: true,
          destructiveHint: false,
          openWorldHint: false,
        },
      },
      handler: (args, { policy, ctx }) => {
        const filePath = typeof args.filePath === 'string' ? args.filePath : undefined;
        const headerBase64 = typeof args.headerBase64 === 'string' ? args.headerBase64 : undefined;
        const filenameHint = typeof args.filenameHint === 'string' ? args.filenameHint : undefined;
        if (!filePath && !headerBase64) {
          throw new Error('Provide either filePath or headerBase64.');
        }
        const report = filePath
          ? sniffFormatPath(filePath, ctx.workspaceRoot)
          : sniffFormatBytes(Buffer.from(headerBase64!, 'base64'), filenameHint);
        const sanitizedDetails = scrubMetadataRecord(report.details, policy.scrubPhiMetadata);
        if (
          policy.scrubPhiMetadata &&
          typeof sanitizedDetails.filenameHint === 'string' &&
          sanitizedDetails.filenameHint.length > 0
        ) {
          sanitizedDetails.filenameHint = redactFilePath(sanitizedDetails.filenameHint, true);
        }
        return {
          structuredContent: {
            ...report,
            details: sanitizedDetails,
            filePath: filePath ? redactFilePath(filePath, policy.scrubPhiMetadata) : undefined,
          },
          imageSha256: report.sha256,
        };
      },
    },
    {
      descriptor: {
        name: 'inspect_image',
        title: 'Inspect Image Metadata & Histograms',
        description:
          'Inspect an already-loaded asset or local file path returning OME calibration, dimensions, bit depth, raw SHA-256, and per-channel histograms (0 vision tokens).',
        inputSchema: objSchema({
          assetId: { type: 'string', description: 'Loaded asset ID (defaults to active asset).' },
          filePath: { type: 'string', description: 'Optional local image file path to inspect.' },
        }),
        outputSchema: objSchema({
          assetId: { type: 'string' },
          uri: { type: 'string' },
          format: { type: 'string' },
          modality: { type: 'string' },
          sha256: { type: 'string' },
          dimensions: { type: 'object' },
          bitDepth: { type: 'number' },
          dtype: { type: 'string' },
          detectorCeiling: { type: 'number' },
          um_per_px: { type: ['number', 'null'] },
          pixelSizeUm: { type: ['number', 'null'] },
          calibrationSource: { type: 'string' },
          metrologyQc: { type: 'object' },
          channels: { type: 'array' },
          metadata: { type: 'object' },
          histograms: { type: 'array' },
        }),
        annotations: {
          readOnlyHint: true,
          idempotentHint: true,
          destructiveHint: false,
          openWorldHint: false,
        },
      },
      handler: async (args, { state, policy, ctx }) => {
        const filePath = typeof args.filePath === 'string' ? args.filePath : undefined;
        const asset = filePath
          ? (await state.registerImageFromFile(filePath, ctx.workspaceRoot)).asset
          : state.getAsset(typeof args.assetId === 'string' ? args.assetId : undefined);
        const histograms = asset.planes.map((_, idx) => computeChannelHistogram(asset, idx));
        const metrologyQc = computeAssetMetrologyQc(asset);
        return {
          structuredContent: {
            assetId: asset.assetId,
            uri: redactFilePath(asset.uri, policy.scrubPhiMetadata),
            format: asset.format,
            modality: asset.modality,
            sha256: asset.sha256,
            dimensions: {
              T: asset.timepointsT,
              C: asset.channels.length,
              Z: asset.depthZ,
              Y: asset.height,
              X: asset.width,
            },
            bitDepth: asset.bitDepth,
            dtype: asset.dtype,
            detectorCeiling: asset.detectorCeiling,
            um_per_px: asset.pixelSizeUm,
            pixelSizeUm: asset.pixelSizeUm,
            calibrationSource: asset.calibrationSource,
            metrologyQc,
            channels: asset.channels,
            metadata: scrubImageMetadataAllowlist(asset.metadata, policy.scrubPhiMetadata),
            histograms: histograms.map(({ bins: _bins, ...summary }) => summary),
          },
          imageSha256: asset.sha256,
        };
      },
    },
    {
      descriptor: {
        name: 'list_fixtures',
        title: 'List Synthetic Bio-Imaging Fixtures',
        description:
          'List all 5 deterministic procedural synthetic bio-imaging fixtures bundled for instant testing and regression checks.',
        inputSchema: objSchema({}),
        outputSchema: objSchema({
          count: { type: 'number' },
          fixtures: { type: 'array' },
        }),
        annotations: {
          readOnlyHint: true,
          idempotentHint: true,
          destructiveHint: false,
          openWorldHint: false,
        },
      },
      handler: () => ({
        structuredContent: {
          count: FIXTURE_CATALOG.length,
          fixtures: FIXTURE_CATALOG,
        },
      }),
    },
    {
      descriptor: {
        name: 'load_fixture',
        title: 'Load Synthetic Fixture',
        description:
          'Generate and load one of the 5 deterministic 16-bit synthetic fixtures into the active workspace.',
        inputSchema: objSchema(
          {
            fixtureId: {
              type: 'string',
              enum: FIXTURE_CATALOG.map((f) => f.id),
            },
          },
          ['fixtureId'],
        ),
        outputSchema: objSchema({
          assetId: { type: 'string' },
          fixtureId: { type: 'string' },
          sha256: { type: 'string' },
          modality: { type: 'string' },
          dimensions: { type: 'object' },
          channels: { type: 'array' },
          groundTruth: { type: 'object' },
        }),
        annotations: {
          readOnlyHint: false,
          idempotentHint: true,
          destructiveHint: false,
          openWorldHint: false,
        },
      },
      handler: (args, { state }) => {
        const fixtureId = String(args.fixtureId) as FixtureId;
        const asset = state.loadFixture(fixtureId);
        return {
          structuredContent: {
            assetId: asset.assetId,
            fixtureId: asset.fixtureId,
            sha256: asset.sha256,
            modality: asset.modality,
            dimensions: {
              T: asset.timepointsT,
              C: asset.channels.length,
              Z: asset.depthZ,
              Y: asset.height,
              X: asset.width,
            },
            channels: asset.channels,
            groundTruth: asset.groundTruth,
          },
          imageSha256: asset.sha256,
        };
      },
    },

    // =========================================================================
    // 2. Provenance & Privacy (3 tools)
    // =========================================================================
    {
      descriptor: {
        name: 'get_provenance',
        title: 'Get Cryptographic Raw Provenance',
        description:
          'Return immutable raw SHA-256 provenance, calibration, and audit log metadata for the active workspace or asset.',
        inputSchema: objSchema({
          assetId: { type: 'string' },
        }),
        outputSchema: objSchema({
          assetId: { type: 'string' },
          uri: { type: 'string' },
          sha256: { type: 'string' },
          bitDepth: { type: 'number' },
          dtype: { type: 'string' },
          detectorCeiling: { type: 'number' },
          um_per_px: { type: ['number', 'null'] },
          pixelSizeUm: { type: ['number', 'null'] },
          calibrationSource: { type: 'string' },
          rawPixelsImmutable: { type: 'boolean' },
          privacyTier: { type: 'string' },
          auditEntriesCount: { type: 'number' },
          metadata: { type: 'object' },
        }),
        annotations: {
          readOnlyHint: true,
          idempotentHint: true,
          destructiveHint: false,
          openWorldHint: false,
        },
      },
      handler: (args, { state, policy, audit }) => {
        const asset = state.getAsset(typeof args.assetId === 'string' ? args.assetId : undefined);
        return {
          structuredContent: {
            assetId: asset.assetId,
            uri: redactFilePath(asset.uri, policy.scrubPhiMetadata),
            sha256: asset.sha256,
            bitDepth: asset.bitDepth,
            dtype: asset.dtype,
            detectorCeiling: asset.detectorCeiling,
            um_per_px: asset.pixelSizeUm,
            pixelSizeUm: asset.pixelSizeUm,
            calibrationSource: asset.calibrationSource,
            rawPixelsImmutable: true,
            privacyTier: policy.tier,
            auditEntriesCount: audit.readAll().length,
            metadata: scrubImageMetadataAllowlist(asset.metadata, policy.scrubPhiMetadata),
          },
          imageSha256: asset.sha256,
        };
      },
    },
    {
      descriptor: {
        name: 'get_privacy_policy',
        title: 'Get Effective 3-Tier Privacy Policy',
        description:
          'Inspect the active server-enforced 3-tier privacy policy (open_local_default, metrics_only_redaction, airgapped_local_only).',
        inputSchema: objSchema({}),
        outputSchema: objSchema({
          tier: { type: 'string' },
          telemetryEnabled: { type: 'boolean' },
          scrubPhiMetadata: { type: 'boolean' },
          allowPixelBlocksToCloud: { type: 'boolean' },
          allowExternalHandoffUrls: { type: 'boolean' },
          localVisionEndpoint: { type: 'string' },
          auditLogPath: { type: 'string' },
        }),
        annotations: {
          readOnlyHint: true,
          idempotentHint: true,
          destructiveHint: false,
          openWorldHint: false,
        },
      },
      handler: (_args, { policy }) => ({
        structuredContent: { ...sanitizePrivacyPolicyForOutput(policy) },
      }),
    },
    {
      descriptor: {
        name: 'get_biosuite_status',
        title: 'Get Open BioSuite Loopback Bridge Status',
        description:
          'Probe local Open BioSuite loopback bridge status across Pixelogy (:47851), SigCurve (:47841), and FlowCyto (:47831).',
        inputSchema: objSchema({}),
        outputSchema: objSchema({
          ports: { type: 'object' },
          bridges: { type: 'object' },
          privacyTier: { type: 'string' },
        }),
        annotations: {
          readOnlyHint: true,
          idempotentHint: true,
          destructiveHint: false,
          openWorldHint: false,
        },
      },
      handler: (_args, { policy, ctx }) => {
        const home = os.homedir();
        const pixelogyStatus = checkRuntimeBridgeAlive(
          path.join(ctx.pixelogyHomeDir, 'desktop-runtime.json'),
        );
        const sigcurveStatus = checkRuntimeBridgeAlive(
          path.join(home, '.sigcurve', 'desktop-runtime.json'),
        );
        const flowcytoStatus = checkRuntimeBridgeAlive(
          path.join(home, '.flowcyto', 'desktop-runtime.json'),
        );
        return {
          structuredContent: {
            ports: BIOSUITE_PORTS,
            privacyTier: policy.tier,
            bridges: {
              pixelogy: { port: BIOSUITE_PORTS.pixelogy, ...pixelogyStatus },
              sigcurve: { port: BIOSUITE_PORTS.sigcurve, ...sigcurveStatus },
              flowcyto: { port: BIOSUITE_PORTS.flowcyto, ...flowcytoStatus },
            },
          },
        };
      },
    },

    // =========================================================================
    // 3. Visualization & Token-Budgeted Preview (4 tools)
    // =========================================================================
    {
      descriptor: {
        name: 'render_preview_png',
        title: 'Render Token-Budgeted Annotated PNG Preview',
        description:
          'Render a 512/768/1024px annotated PNG preview with LUT ramp, scale bar, and HiLo clipping overlay. HARD-BLOCKED with PRIVACY_PIXEL_REDACTED under metrics_only_redaction or non-loopback airgapped_local_only.',
        inputSchema: objSchema({
          assetId: { type: 'string' },
          channelIndex: { type: 'integer', minimum: 0, default: 0 },
          maxDim: { type: 'integer', enum: [512, 768, 1024], default: 512 },
          lut: {
            type: 'string',
            enum: ['grayscale', 'grays_inverted', 'viridis', 'magma', 'cyan', 'magenta', 'yellow'],
          },
          hiloEnabled: { type: 'boolean' },
          cvdMode: {
            type: 'string',
            enum: ['normal', 'deuteranopia', 'protanopia', 'tritanopia', 'grayscale_luminance'],
          },
        }),
        outputSchema: objSchema({
          redacted: { type: 'boolean' },
          code: { type: 'string' },
          privacyTier: { type: 'string' },
          reason: { type: 'string' },
          assetId: { type: 'string' },
          channelIndex: { type: 'number' },
          channelName: { type: 'string' },
          width: { type: 'number' },
          height: { type: 'number' },
          scaleFactor: { type: 'number' },
          um_per_px: { type: ['number', 'null'] },
          umPerExportedPx: { type: ['number', 'null'] },
          calibrationSource: { type: 'string' },
          contentRect: { type: 'object' },
          scaleBar: { type: ['object', 'null'] },
          lut: { type: 'string' },
          hiloEnabled: { type: 'boolean' },
          cvdMode: { type: 'string' },
          estimatedVisionTokens: { type: 'number' },
          histogramSummary: { type: 'object' },
        }),
        annotations: {
          readOnlyHint: true,
          idempotentHint: true,
          destructiveHint: false,
          openWorldHint: false,
        },
      },
      handler: (args, { state, policy, ctx }) => {
        const asset = state.getAsset(typeof args.assetId === 'string' ? args.assetId : undefined);
        const channelIndex = typeof args.channelIndex === 'number' ? Math.floor(args.channelIndex) : 0;
        const hist = computeChannelHistogram(asset, channelIndex);
        const { bins: _bins, ...histSummary } = hist;

        const rawMaxDim = typeof args.maxDim === 'number' ? args.maxDim : 512;
        const maxDim: 512 | 768 | 1024 = rawMaxDim === 1024 ? 1024 : rawMaxDim === 768 ? 768 : 512;

        const decision = evaluatePixelEgress(policy, {
          isLocalLoopbackVisionCaller: ctx.isLocalLoopbackVisionCaller,
          assetSha256: asset.sha256,
          approvedThumbnailSha256: ctx.approvedThumbnailSha256,
          requestedMaxDim: maxDim,
        });
        if (!decision.allowed) {
          return {
            isError: true,
            pixelBlockEmitted: false,
            imageSha256: asset.sha256,
            auditOutcome: 'privacy_pixel_redacted',
            structuredContent: {
              redacted: true,
              code: PRIVACY_PIXEL_REDACTED,
              privacyTier: policy.tier,
              reason: decision.reason,
              assetId: asset.assetId,
              width: asset.width,
              height: asset.height,
              um_per_px: asset.pixelSizeUm,
              calibrationSource: asset.calibrationSource,
              histogramSummary: histSummary,
            },
          };
        }

        const lut = args.lut !== undefined ? assertAllowedLut(args.lut) : state.activeLut;
        const hilo = typeof args.hiloEnabled === 'boolean' ? args.hiloEnabled : state.hiloEnabled;
        const cvd = (typeof args.cvdMode === 'string' ? args.cvdMode : state.cvdMode) as CvdSimulationMode;

        const rendered = renderAnnotatedPreviewPng({
          width: asset.width,
          height: asset.height,
          pixels: asset.planes[Math.min(asset.planes.length - 1, Math.max(0, channelIndex))]!,
          detectorCeiling: asset.detectorCeiling,
          maxDim,
          lut,
          hiloEnabled: hilo,
          cvdMode: cvd,
          umPerPx: asset.pixelSizeUm,
        });

        return {
          pixelBlockEmitted: true,
          imageSha256: asset.sha256,
          structuredContent: {
            redacted: false,
            assetId: asset.assetId,
            channelIndex: hist.channelIndex,
            channelName: hist.channelName,
            width: rendered.outWidth,
            height: rendered.outHeight,
            scaleFactor: rendered.scaleFactor,
            um_per_px: rendered.umPerPx,
            umPerExportedPx: rendered.umPerExportedPx,
            contentRect: rendered.contentRect,
            scaleBar: rendered.scaleBar,
            lut,
            hiloEnabled: hilo,
            cvdMode: cvd,
            estimatedVisionTokens: rendered.estimatedVisionTokens,
            histogramSummary: histSummary,
          },
          extraContent: [
            {
              type: 'image',
              data: rendered.base64,
              mimeType: 'image/png',
              annotations: { audience: ['assistant', 'user'], priority: 0.9 },
            },
          ],
        };
      },
    },
    {
      descriptor: {
        name: 'set_display_lut',
        title: 'Set Display LUT / Contrast Proposal',
        description:
          'Update display LUT (and optional min/max contrast). When targeting a locked DisplayGroup, AI CANNOT mutate locked contrast directly — returns status: "proposed" requiring human GUI sign-off.',
        inputSchema: objSchema(
          {
            lut: {
              type: 'string',
              enum: ['grayscale', 'grays_inverted', 'viridis', 'magma', 'cyan', 'magenta', 'yellow'],
            },
            displayGroupId: { type: 'string', default: 'default_comparison_group' },
            channelName: { type: 'string' },
            min: { type: 'number' },
            max: { type: 'number' },
            gamma: { type: 'number' },
          },
          ['lut'],
        ),
        outputSchema: objSchema({
          status: { type: 'string' },
          requiresHumanSignOff: { type: 'boolean' },
          proposalId: { type: 'string' },
          displayGroupId: { type: 'string' },
          lockedContrastPreserved: { type: 'boolean' },
          lut: { type: 'string' },
          reason: { type: 'string' },
          rawPixelsUntouched: { type: 'boolean' },
        }),
        annotations: {
          readOnlyHint: false,
          idempotentHint: true,
          destructiveHint: false,
          openWorldHint: false,
        },
      },
      handler: (args, { state }) => {
        const lut = assertAllowedLut(args.lut);
        const groupId =
          typeof args.displayGroupId === 'string'
            ? args.displayGroupId
            : 'default_comparison_group';
        const group = state.displayGroups.get(groupId);

        // Hard scientific safeguard: AI cannot mutate ANY locked DisplayGroup without human sign-off!
        if (group?.locked_contrast) {
          const proposalId = `prop_disp_${crypto.randomBytes(4).toString('hex')}`;
          const proposal = {
            proposalId,
            status: 'proposed' as const,
            targetGroupId: groupId,
            requestedAction: 'set_display_lut',
            requestedParams: {
              lut,
              channelName: args.channelName,
              min: args.min,
              max: args.max,
              gamma: args.gamma,
            },
            reason:
              'DisplayGroup has locked_contrast=true. AI agents cannot mutate locked comparison contrast or LUT without human GUI sign-off.',
            createdUtc: new Date().toISOString(),
          };
          state.pendingDisplayProposals.push(proposal);
          return {
            structuredContent: {
              status: 'proposed',
              requiresHumanSignOff: true,
              proposalId,
              displayGroupId: groupId,
              lockedContrastPreserved: true,
              lut,
              reason: proposal.reason,
            },
          };
        }

        state.activeLut = lut;
        if (group && !group.locked_contrast) {
          const chName =
            typeof args.channelName === 'string'
              ? args.channelName
              : Object.keys(group.channel_settings)[0] ?? 'Channel_0';
          const prev = group.channel_settings[chName] ?? {
            min: 0,
            max: 65535,
            gamma: 1.0,
            invert: false,
            lut: 'grayscale',
            visible: true,
          };
          group.channel_settings[chName] = {
            ...prev,
            lut,
            min: typeof args.min === 'number' ? args.min : prev.min,
            max: typeof args.max === 'number' ? args.max : prev.max,
            gamma: typeof args.gamma === 'number' ? args.gamma : prev.gamma,
          };
        }
        return {
          structuredContent: {
            status: 'applied_to_unlocked_preview',
            requiresHumanSignOff: false,
            displayGroupId: groupId,
            lut,
            rawPixelsUntouched: true,
          },
        };
      },
    },
    {
      descriptor: {
        name: 'toggle_hilo',
        title: 'Toggle HiLo Saturation Clipping Overlay',
        description:
          'Enable or disable pre-interpolation HiLo saturation clipping overlay (cyan floor / magenta ceiling) in preview rendering.',
        inputSchema: objSchema({
          enabled: { type: 'boolean' },
        }),
        outputSchema: objSchema({
          hiloEnabled: { type: 'boolean' },
          rawPixelsUntouched: { type: 'boolean' },
        }),
        annotations: {
          readOnlyHint: false,
          idempotentHint: true,
          destructiveHint: false,
          openWorldHint: false,
        },
      },
      handler: (args, { state }) => {
        state.hiloEnabled = typeof args.enabled === 'boolean' ? args.enabled : !state.hiloEnabled;
        return {
          structuredContent: {
            hiloEnabled: state.hiloEnabled,
            rawPixelsUntouched: true,
          },
        };
      },
    },
    {
      descriptor: {
        name: 'set_cvd_mode',
        title: 'Set Color Vision Deficiency (CVD) Simulation Mode',
        description:
          'Set linear-RGB Vienot/Brettel color vision deficiency simulation mode for accessibility verification.',
        inputSchema: objSchema(
          {
            mode: {
              type: 'string',
              enum: ['normal', 'deuteranopia', 'protanopia', 'tritanopia', 'grayscale_luminance'],
            },
          },
          ['mode'],
        ),
        outputSchema: objSchema({
          cvdMode: { type: 'string' },
          rawPixelsUntouched: { type: 'boolean' },
        }),
        annotations: {
          readOnlyHint: false,
          idempotentHint: true,
          destructiveHint: false,
          openWorldHint: false,
        },
      },
      handler: (args, { state }) => {
        const mode = CvdSimulationModeSchema.parse(args.mode);
        state.cvdMode = mode;
        return {
          structuredContent: {
            cvdMode: mode,
            rawPixelsUntouched: true,
          },
        };
      },
    },

    // =========================================================================
    // 4. Blot Densitometry (4 tools)
    // =========================================================================
    {
      descriptor: {
        name: 'detect_lanes',
        title: 'Detect Western Blot / Gel Lanes',
        description:
          'Detect vertical lanes on raw unmodified 16-bit blot or gel images and report per-lane intensity & saturation fraction.',
        inputSchema: objSchema({
          assetId: { type: 'string' },
          channelIndex: { type: 'integer', minimum: 0, default: 0 },
          expectedLaneCount: { type: 'integer', minimum: 1, maximum: 24 },
          allowDownsampledWsi: { type: 'boolean' },
        }),
        outputSchema: objSchema({
          assetId: { type: 'string' },
          engine: { type: 'string' },
          channel: { type: 'string' },
          laneCount: { type: 'number' },
          lanes: { type: 'array' },
          metrologyQc: { type: 'object' },
        }),
        annotations: {
          readOnlyHint: true,
          idempotentHint: true,
          destructiveHint: false,
          openWorldHint: false,
        },
      },
      handler: async (args, { state }) => {
        const asset = state.getAsset(typeof args.assetId === 'string' ? args.assetId : undefined);
        const ch = typeof args.channelIndex === 'number' ? Math.floor(args.channelIndex) : 0;
        const expected =
          typeof args.expectedLaneCount === 'number' ? Math.floor(args.expectedLaneCount) : undefined;
        const lanes = await detectBlotLanesWasm(asset, ch, expected, args.allowDownsampledWsi === true);
        return {
          imageSha256: asset.sha256,
          structuredContent: {
            assetId: asset.assetId,
            engine: 'pixelogy_wasm',
            channel: asset.channels[ch] ?? `Ch_${ch}`,
            laneCount: lanes.length,
            lanes,
            metrologyQc: computeAssetMetrologyQc(asset),
          },
        };
      },
    },
    {
      descriptor: {
        name: 'quantify_bands',
        title: 'Quantify Western Blot / Gel Bands',
        description:
          'Detect and integrate band densities across lanes on immutable raw pixel arrays with per-band local background noise SD, SNR (flagging LOW_BAND_SNR < 3.0), and background-oversubtraction underflow guardrails.',
        inputSchema: objSchema({
          assetId: { type: 'string' },
          channelIndex: { type: 'integer', minimum: 0, default: 0 },
          expectedLaneCount: { type: 'integer', minimum: 1, maximum: 24 },
          allowDownsampledWsi: { type: 'boolean' },
          backgroundMethod: {
            type: 'string',
            enum: ['rolling_ball', 'lane_median', 'roi', 'local_flanking'],
            default: 'rolling_ball',
          },
          backgroundRadiusPx: { type: 'number', minimum: 0.5, maximum: 512 },
          backgroundRoi: {
            type: 'object',
            additionalProperties: false,
            required: ['x', 'y', 'width', 'height'],
            properties: {
              x: { type: 'integer', minimum: 0 },
              y: { type: 'integer', minimum: 0 },
              width: { type: 'integer', minimum: 1 },
              height: { type: 'integer', minimum: 1 },
            },
          },
          roiStatistic: { type: 'string', enum: ['mean', 'median'], default: 'mean' },
          bandRois: {
            type: 'array',
            minItems: 1,
            items: {
              type: 'object',
              additionalProperties: false,
              required: ['laneIndex', 'yStartPx', 'yEndPx'],
              properties: {
                laneIndex: { type: 'integer', minimum: 1 },
                yStartPx: { type: 'number', minimum: 0 },
                yEndPx: { type: 'number', minimum: 0 },
                xStartPx: { type: 'number', minimum: 0 },
                xEndPx: { type: 'number', minimum: 1 },
              },
            },
          },
          minSnrThreshold: { type: 'number', minimum: 0, default: 3.0 },
        }),
        outputSchema: objSchema({
          assetId: { type: 'string' },
          engine: { type: 'string' },
          tableId: { type: 'string' },
          bandCount: { type: 'number' },
          anySaturated: { type: 'boolean' },
          backgroundMethod: { type: 'string' },
          minSnrThreshold: { type: 'number' },
          anyLowSnr: { type: 'boolean' },
          lowSnrBandCount: { type: 'number' },
          backgroundClippedPixels: { type: 'number' },
          backgroundClippedFraction: { type: 'number' },
          maxBandBackgroundClippedFraction: { type: 'number' },
          anyBackgroundOversubtracted: { type: 'boolean' },
          qcFlags: { type: 'array' },
          warnings: { type: 'array' },
          lanes: { type: 'array' },
          bands: { type: 'array' },
          metrologyQc: { type: 'object' },
        }),
        annotations: {
          readOnlyHint: true,
          idempotentHint: true,
          destructiveHint: false,
          openWorldHint: false,
        },
      },
      handler: async (args, { state }) => {
        const asset = state.getAsset(typeof args.assetId === 'string' ? args.assetId : undefined);
        const ch = typeof args.channelIndex === 'number' ? Math.floor(args.channelIndex) : 0;
        const expected =
          typeof args.expectedLaneCount === 'number' ? Math.floor(args.expectedLaneCount) : undefined;
        const blotOptions: BlotQuantifyOptions = {
          ...(typeof args.backgroundMethod === 'string'
            ? { backgroundMethod: args.backgroundMethod as BlotBackgroundMethod }
            : {}),
          ...(typeof args.backgroundRadiusPx === 'number'
            ? { backgroundRadiusPx: args.backgroundRadiusPx }
            : {}),
          ...(args.backgroundRoi && typeof args.backgroundRoi === 'object'
            ? {
                backgroundRoi: args.backgroundRoi as {
                  x: number;
                  y: number;
                  width: number;
                  height: number;
                },
              }
            : {}),
          ...(args.roiStatistic === 'median' || args.roiStatistic === 'mean'
            ? { roiStatistic: args.roiStatistic }
            : {}),
          ...(Array.isArray(args.bandRois)
            ? { bandRois: args.bandRois as BlotBandRoiSpec[] }
            : {}),
          ...(typeof args.minSnrThreshold === 'number'
            ? { minSnrThreshold: args.minSnrThreshold }
            : {}),
          ...(args.polarity === 'auto' ||
          args.polarity === 'dark_on_light' ||
          args.polarity === 'light_on_dark'
            ? { polarity: args.polarity }
            : {}),
        };
        const res = await quantifyBlotBandsWasm(
          asset,
          ch,
          expected,
          args.allowDownsampledWsi === true,
          blotOptions,
        );
        const tableId = `blot_bands_${asset.assetId}`;
        state.tables.set(tableId, {
          tableId,
          assetId: asset.assetId,
          bands: res.bands,
          lanes: res.lanes,
          qcFlags: res.qcFlags,
          warnings: res.warnings,
        });
        return {
          imageSha256: asset.sha256,
          structuredContent: {
            assetId: asset.assetId,
            engine: res.engine,
            tableId,
            bandCount: res.bands.length,
            anySaturated: res.bands.some((b) => b.saturatedPixels > 0),
            backgroundMethod: res.backgroundMethod,
            minSnrThreshold: res.minSnrThreshold,
            anyLowSnr: res.anyLowSnr,
            lowSnrBandCount: res.lowSnrBandCount,
            backgroundClippedPixels: res.backgroundClippedPixels,
            backgroundClippedFraction: res.backgroundClippedFraction,
            maxBandBackgroundClippedFraction: res.maxBandBackgroundClippedFraction,
            anyBackgroundOversubtracted: res.anyBackgroundOversubtracted,
            qcFlags: res.qcFlags,
            warnings: res.warnings,
            lanes: res.lanes,
            bands: res.bands,
            metrologyQc: computeAssetMetrologyQc(asset),
          },
        };
      },
    },
    {
      descriptor: {
        name: 'calibrate_mw',
        title: 'Calibrate Molecular Weight / Fragment Ladder',
        description:
          'Fit a log-linear calibration curve from ladder migration positions (px) to molecular weight (kDa or bp) with R^2 goodness-of-fit.',
        inputSchema: objSchema(
          {
            ladderPositionsPx: { type: 'array', items: { type: 'number' }, minItems: 2 },
            ladderValues: { type: 'array', items: { type: 'number' }, minItems: 2 },
            unit: { type: 'string', enum: ['kDa', 'bp'], default: 'kDa' },
            queryPositionsPx: { type: 'array', items: { type: 'number' } },
          },
          ['ladderPositionsPx', 'ladderValues'],
        ),
        outputSchema: objSchema({
          unit: { type: 'string' },
          method: { type: 'string' },
          slope: { type: 'number' },
          intercept: { type: 'number' },
          rSquared: { type: 'number' },
          predictions: { type: 'array' },
        }),
        annotations: {
          readOnlyHint: true,
          idempotentHint: true,
          destructiveHint: false,
          openWorldHint: false,
        },
      },
      handler: (args) => {
        const res = calibrateMolecularWeight({
          ladderPositionsPx: (args.ladderPositionsPx as number[]) ?? [],
          ladderValues: (args.ladderValues as number[]) ?? [],
          unit: args.unit === 'bp' ? 'bp' : 'kDa',
          queryPositionsPx: Array.isArray(args.queryPositionsPx)
            ? (args.queryPositionsPx as number[])
            : undefined,
        });
        return { structuredContent: res };
      },
    },
    {
      descriptor: {
        name: 'normalize_blot',
        title: 'Normalize Blot Densitometry (TPN / HKP)',
        description:
          'Normalize target band densities against Total Protein Normalization (TPN, JBC default) or housekeeping control with CV audit.',
        inputSchema: objSchema(
          {
            targetSignals: { type: 'array', items: { type: 'number' }, minItems: 1 },
            normalizerSignals: { type: 'array', items: { type: 'number' }, minItems: 1 },
            method: { type: 'string', enum: ['total_protein', 'housekeeping'], default: 'total_protein' },
            referenceLaneIndex: { type: 'integer', minimum: 1, default: 1 },
            laneLabels: { type: 'array', items: { type: 'string' } },
          },
          ['targetSignals', 'normalizerSignals'],
        ),
        outputSchema: objSchema({
          method: { type: 'string' },
          referenceLaneIndex: { type: 'number' },
          normalizerCvPct: { type: 'number' },
          jbcRecommendation: { type: 'string' },
          warning: { type: 'string' },
          normalizedLanes: { type: 'array' },
        }),
        annotations: {
          readOnlyHint: true,
          idempotentHint: true,
          destructiveHint: false,
          openWorldHint: false,
        },
      },
      handler: (args) => {
        const res = normalizeBlotSignals({
          targetSignals: args.targetSignals as number[],
          normalizerSignals: args.normalizerSignals as number[],
          method: args.method === 'housekeeping' ? 'housekeeping' : 'total_protein',
          referenceLaneIndex:
            typeof args.referenceLaneIndex === 'number' ? args.referenceLaneIndex : 1,
          laneLabels: Array.isArray(args.laneLabels) ? (args.laneLabels as string[]) : undefined,
        });
        return { structuredContent: res };
      },
    },

    // =========================================================================
    // 5. Microscopy & Spatial (5 tools)
    // =========================================================================
    {
      descriptor: {
        name: 'compute_colocalization',
        title: 'Compute Dual-Channel Colocalization',
        description:
          'Compute Pearson r, Manders tM1/tM2, seeded Costes PSF-block randomization p-value, and Li ICQ on unmodified raw arrays.',
        inputSchema: objSchema({
          assetId: { type: 'string' },
          channelAIndex: { type: 'integer', minimum: 0, default: 1 },
          channelBIndex: { type: 'integer', minimum: 0, default: 2 },
          seed: { type: 'integer', minimum: 0, default: 42 },
          allowDownsampledWsi: { type: 'boolean' },
        }),
        outputSchema: objSchema({
          assetId: { type: 'string' },
          channelA: { type: 'string' },
          channelB: { type: 'string' },
          pearsonR: { type: 'number' },
          mandersM1: { type: 'number' },
          mandersM2: { type: 'number' },
          costesThresholdA: { type: 'number' },
          costesThresholdB: { type: 'number' },
          costesPValue: { type: 'number' },
          costesStatus: { type: 'string' },
          liIcq: { type: 'number' },
          pixelCount: { type: 'number' },
          engine: { type: 'string' },
          metrologyQc: { type: 'object' },
        }),
        annotations: {
          readOnlyHint: true,
          idempotentHint: true,
          destructiveHint: false,
          openWorldHint: false,
        },
      },
      handler: async (args, { state }) => {
        const asset = state.getAsset(typeof args.assetId === 'string' ? args.assetId : undefined);
        const chA = typeof args.channelAIndex === 'number' ? Math.floor(args.channelAIndex) : 1;
        const chB = typeof args.channelBIndex === 'number' ? Math.floor(args.channelBIndex) : 2;
        const seed = typeof args.seed === 'number' ? Math.floor(args.seed) : 42;
        const metrics = await computeColocalizationMetricsWasm(
          asset,
          chA,
          chB,
          seed,
          args.allowDownsampledWsi === true,
        );
        return {
          imageSha256: asset.sha256,
          structuredContent: {
            assetId: asset.assetId,
            ...metrics,
            metrologyQc: computeAssetMetrologyQc(asset),
          },
        };
      },
    },
    {
      descriptor: {
        name: 'detect_puncta',
        title: 'Detect Fluorescent Puncta / Foci',
        description:
          'Detect diffraction-limited spots/puncta above SNR threshold with calibrated µm coordinates.',
        inputSchema: objSchema({
          assetId: { type: 'string' },
          channelIndex: { type: 'integer', minimum: 0, default: 1 },
          snrThreshold: { type: 'number', minimum: 1.0, default: 3.0 },
          allowDownsampledWsi: { type: 'boolean' },
        }),
        outputSchema: objSchema({
          assetId: { type: 'string' },
          tableId: { type: 'string' },
          channel: { type: 'string' },
          um_per_px: { type: ['number', 'null'] },
          calibrationSource: { type: 'string' },
          punctaCount: { type: 'number' },
          backgroundMean: { type: 'number' },
          backgroundStd: { type: 'number' },
          physicalMetrics: { type: 'object' },
          puncta: { type: 'array' },
          engine: { type: 'string' },
          truncated: { type: 'boolean' },
          metrologyQc: { type: 'object' },
          artifactPath: { type: 'string' },
        }),
        annotations: {
          readOnlyHint: true,
          idempotentHint: true,
          destructiveHint: false,
          openWorldHint: false,
        },
      },
      handler: async (args, { state, policy, ctx }) => {
        const asset = state.getAsset(typeof args.assetId === 'string' ? args.assetId : undefined);
        const ch = typeof args.channelIndex === 'number' ? Math.floor(args.channelIndex) : 1;
        const snr = typeof args.snrThreshold === 'number' ? args.snrThreshold : 3.0;
        const res = await detectPunctaInPlaneWasm(
          asset,
          ch,
          snr,
          args.allowDownsampledWsi === true,
        );
        const tableId = `puncta_${asset.assetId}`;
        state.tables.set(tableId, { tableId, assetId: asset.assetId, punctaCount: res.punctaCount, puncta: res.puncta });
        const truncated = res.puncta.length > MAX_INLINE_RECORDS;
        const artifactPath = truncated
          ? writeLargeTableArtifact(ctx, tableId, { tableId, assetId: asset.assetId, puncta: res.puncta })
          : undefined;
        return {
          imageSha256: asset.sha256,
          structuredContent: {
            assetId: asset.assetId,
            tableId,
            ...res,
            puncta: truncated ? res.puncta.slice(0, MAX_INLINE_RECORDS) : res.puncta,
            truncated,
            metrologyQc: computeAssetMetrologyQc(asset),
            ...(artifactPath ? { artifactPath: redactFilePath(artifactPath, policy.scrubPhiMetadata) } : {}),
          },
        };
      },
    },
    {
      descriptor: {
        name: 'segment_cells',
        title: 'Segment Cells / Nuclei & Extract Single-Cell Features',
        description:
          'Deterministic WASM Otsu + H-maxima watershed segmentation extracting calibrated cell coordinates, area (µm^2), mean intensity, and phenotype.',
        inputSchema: objSchema({
          assetId: { type: 'string' },
          nuclearChannelIndex: { type: 'integer', minimum: 0, default: 0 },
          minAreaPx: { type: 'integer', minimum: 1, default: 8 },
        }),
        outputSchema: objSchema({
          assetId: { type: 'string' },
          tableId: { type: 'string' },
          method: { type: 'string' },
          engine: { type: 'string' },
          um_per_px: { type: ['number', 'null'] },
          calibrationSource: { type: 'string' },
          thresholdValue: { type: 'number' },
          cellCount: { type: 'number' },
          labelsSha256: { type: 'string' },
          physicalMetrics: { type: 'object' },
          cells: { type: 'array' },
          truncated: { type: 'boolean' },
          metrologyQc: { type: 'object' },
          artifactPath: { type: 'string' },
        }),
        annotations: {
          readOnlyHint: true,
          idempotentHint: true,
          destructiveHint: false,
          openWorldHint: false,
        },
      },
      handler: async (args, { state, policy, ctx }) => {
        const asset = state.getAsset(typeof args.assetId === 'string' ? args.assetId : undefined);
        const ch =
          typeof args.nuclearChannelIndex === 'number' ? Math.floor(args.nuclearChannelIndex) : 0;
        const minArea = typeof args.minAreaPx === 'number' ? Math.floor(args.minAreaPx) : 8;
        const res = await segmentCellsInPlaneWasm(asset, ch, minArea);
        const tableId = `cells_${asset.assetId}`;
        state.tables.set(tableId, { tableId, assetId: asset.assetId, cellCount: res.cellCount, cells: res.cells });
        const truncated = res.cells.length > MAX_INLINE_RECORDS;
        const artifactPath = truncated
          ? writeLargeTableArtifact(ctx, tableId, { tableId, assetId: asset.assetId, cells: res.cells })
          : undefined;
        return {
          imageSha256: asset.sha256,
          structuredContent: {
            assetId: asset.assetId,
            tableId,
            ...res,
            cells: truncated ? res.cells.slice(0, MAX_INLINE_RECORDS) : res.cells,
            truncated,
            metrologyQc: computeAssetMetrologyQc(asset),
            ...(artifactPath ? { artifactPath: redactFilePath(artifactPath, policy.scrubPhiMetadata) } : {}),
          },
        };
      },
    },
    {
      descriptor: {
        name: 'compute_spatial_metrics',
        title: 'Compute Spatial Point-Pattern Metrics (NND & Ripley K/L)',
        description:
          'Compute nearest-neighbor distances and translation-edge-corrected Ripley K(r) / Besag L(r)-r clustering statistics.',
        inputSchema: objSchema({
          assetId: { type: 'string' },
          radiiUm: { type: 'array', items: { type: 'number' } },
          phenotypeFilter: { type: 'string' },
        }),
        outputSchema: objSchema({
          assetId: { type: 'string' },
          um_per_px: { type: ['number', 'null'] },
          calibrationSource: { type: 'string' },
          cellCount: { type: 'number' },
          areaUm2: { type: 'number' },
          physicalMetrics: { type: 'object' },
          meanNearestNeighborUm: { type: ['number', 'null'] },
          spatialPattern: { type: 'string' },
          ripleySeries: { type: 'array' },
          metrologyQc: { type: 'object' },
        }),
        annotations: {
          readOnlyHint: true,
          idempotentHint: true,
          destructiveHint: false,
          openWorldHint: false,
        },
      },
      handler: async (args, { state }) => {
        const asset = state.getAsset(typeof args.assetId === 'string' ? args.assetId : undefined);
        const seg = await segmentCellsInPlaneWasm(asset, 0, 6);
        const filter = typeof args.phenotypeFilter === 'string' ? args.phenotypeFilter : undefined;
        const filtered = filter ? seg.cells.filter((c) => c.phenotype === filter) : seg.cells;
        const metrologyQc = computeAssetMetrologyQc(asset);
        if (asset.pixelSizeUm === null) {
          return {
            imageSha256: asset.sha256,
            structuredContent: {
              assetId: asset.assetId,
              um_per_px: null,
              calibrationSource: 'uncalibrated',
              cellCount: filtered.length,
              physicalMetrics: { status: 'refused', reason: 'uncalibrated_image', um2: null, mm2: null },
              meanNearestNeighborUm: null,
              spatialPattern: 'refused_uncalibrated',
              ripleySeries: [],
              metrologyQc: { ...metrologyQc, calibrationStatus: 'refused' },
            },
          };
        }
        const cells = filtered.map((c) => ({
          xUm: c.xUm ?? c.xPx * asset.pixelSizeUm!,
          yUm: c.yUm ?? c.yPx * asset.pixelSizeUm!,
          phenotype: c.phenotype,
        }));
        const radii = Array.isArray(args.radiiUm)
          ? (args.radiiUm as number[])
          : [5, 10, 15, 25];
        const res = computeSpatialRipleyMetrics(
          cells,
          asset.width * asset.pixelSizeUm,
          asset.height * asset.pixelSizeUm,
          radii,
        );
        return {
          imageSha256: asset.sha256,
          structuredContent: {
            assetId: asset.assetId,
            um_per_px: asset.pixelSizeUm,
            calibrationSource: asset.calibrationSource,
            ...res,
            metrologyQc,
          },
        };
      },
    },
    {
      descriptor: {
        name: 'quantify_assay',
        title: 'Quantify Bio-Assay (Colony / Spheroid / Wound Healing)',
        description:
          'Run quantitative clonogenic colony survival, spheroid diameter/necrotic core, or scratch-wound closure kinetics.',
        inputSchema: objSchema(
          {
            assetId: { type: 'string' },
            assayType: { type: 'string', enum: ['colony', 'spheroid', 'wound_healing'] },
            seededCells: { type: 'integer', minimum: 1 },
            untreatedControlColonies: { type: 'number', minimum: 0.0001 },
          },
          ['assayType'],
        ),
        outputSchema: objSchema({
          assetId: { type: 'string' },
          assayType: { type: 'string' },
          status: { type: 'string' },
          code: { type: 'string' },
          executed: { type: 'boolean' },
          reason: { type: 'string' },
          timepointsT: { type: 'number' },
          um_per_px: { type: ['number', 'null'] },
          calibrationSource: { type: 'string' },
          physicalMetrics: { type: 'object' },
          colonyCount: { type: 'number' },
          seededCells: { type: ['number', 'null'] },
          platingEfficiencyPct: { type: ['number', 'null'] },
          survivingFractionVsUntreated: { type: ['number', 'null'] },
          survivingFractionStatus: { type: 'string' },
          survivingFractionRefusalReason: { type: 'string' },
          meanColonyAreaPx: { type: 'number' },
          meanColonyAreaUm2: { type: ['number', 'null'] },
          areaCoveragePct: { type: 'number' },
          spheroidCount: { type: 'number' },
          largestSpheroidAreaPx: { type: 'number' },
          equivalentDiameterPx: { type: 'number' },
          largestSpheroidAreaUm2: { type: ['number', 'null'] },
          equivalentDiameterUm: { type: ['number', 'null'] },
          circularity: { type: 'number' },
          necroticCoreRatio: { type: 'number' },
          frameCount: { type: 'number' },
          timepointsHr: { type: 'array' },
          woundClosurePct: { type: 'array' },
          woundAreaPx: { type: 'number' },
          woundAreaUm2: { type: ['number', 'null'] },
          meanWoundWidthPx: { type: 'number' },
          meanWoundWidthUm: { type: ['number', 'null'] },
          cellCoveredPct: { type: 'number' },
          migrationVelocityUmPerHr: { type: ['number', 'null'] },
          rSquaredLinear: { type: 'number' },
          frames: { type: 'array' },
          metrologyQc: { type: 'object' },
        }),
        annotations: {
          readOnlyHint: true,
          idempotentHint: true,
          destructiveHint: false,
          openWorldHint: false,
        },
      },
      handler: (args, { state }) => {
        const asset = state.getAsset(typeof args.assetId === 'string' ? args.assetId : undefined);
        const rawAssay = args.assayType;
        if (
          rawAssay !== 'colony' &&
          rawAssay !== 'spheroid' &&
          rawAssay !== 'wound_healing'
        ) {
          throw new Error(
            `Invalid or missing assayType "${String(rawAssay)}". Expected one of: colony, spheroid, wound_healing.`,
          );
        }
        const seeded = typeof args.seededCells === 'number' ? args.seededCells : undefined;
        const controlColonies =
          typeof args.untreatedControlColonies === 'number'
            ? args.untreatedControlColonies
            : undefined;
        const res = quantifyBioAssay(asset, rawAssay, seeded, controlColonies);
        const isRefused = res.status === 'refused';
        return {
          isError: isRefused ? true : undefined,
          imageSha256: asset.sha256,
          structuredContent: {
            assetId: asset.assetId,
            ...res,
            metrologyQc: computeAssetMetrologyQc(asset),
          },
        };
      },
    },

    // =========================================================================
    // 6. Integrity & Figures (4 tools)
    // =========================================================================
    {
      descriptor: {
        name: 'run_reviewer2_audit',
        title: 'Run 11-Rule Reviewer #2 Publication Integrity Audit',
        description:
          'Run deterministic Reviewer #2 audit (INT-001..INT-011: saturation, gamma, locked contrast, splice markers, scale bars, CVD, duplication, pseudoreplication). AI CANNOT silently waive ERROR/WARNING flags.',
        inputSchema: objSchema({
          journalProfile: {
            type: 'string',
            enum: ['nature', 'cell', 'science', 'jbc', 'embo', 'elife', 'plos'],
            default: 'nature',
          },
          waiveRuleIds: {
            type: 'array',
            items: { type: 'string' },
            description: 'Attempted waiver requests are rejected by HITL guardrail (human GUI sign-off required).',
          },
        }),
        outputSchema: objSchema({
          runId: { type: 'string' },
          auditor_version: { type: 'string' },
          journal_profile: { type: 'string' },
          passed: { type: 'boolean' },
          errors: { type: 'number' },
          warnings: { type: 'number' },
          infos: { type: 'number' },
          findings: { type: 'array' },
          checked_utc: { type: 'string' },
          error: { type: 'string' },
          status: { type: 'string' },
          message: { type: 'string' },
          rejectedWaiverRuleIds: { type: 'array' },
        }),
        annotations: {
          readOnlyHint: true,
          idempotentHint: true,
          destructiveHint: false,
          openWorldHint: false,
        },
      },
      handler: (args, { state, policy }) => {
        // Hard integrity guardrail: AI tools CANNOT silently waive Reviewer #2 ERROR/WARNING flags!
        if (Array.isArray(args.waiveRuleIds) && args.waiveRuleIds.length > 0) {
          return {
            isError: true,
            auditOutcome: 'error',
            structuredContent: {
              error: 'HUMAN_SIGNOFF_REQUIRED',
              status: 'proposed',
              message:
                'AI tools cannot silently waive or acknowledge Reviewer #2 ERROR/WARNING integrity flags. Human GUI review and signed justification are required.',
              rejectedWaiverRuleIds: args.waiveRuleIds,
            },
          };
        }

        const journal = JournalPresetIdSchema.parse(args.journalProfile ?? 'nature');
        const ws = state.buildWorkspaceSnapshot(policy);
        const verdict = runReviewer2AuditOnWorkspace(ws, journal);
        const runId = `audit_${crypto.randomBytes(4).toString('hex')}`;
        state.recordReviewer2Audit(runId, journal, verdict);
        return {
          structuredContent: {
            runId,
            ...verdict,
          },
        };
      },
    },
    {
      descriptor: {
        name: 'generate_methods_text',
        title: 'Generate Publication Methods Boilerplate',
        description:
          'Generate deterministic Nature Reporting Summary / Cell STAR Methods / QUAREP-LiMi compliant Methods text from workspace provenance.',
        inputSchema: objSchema({
          journalProfile: {
            type: 'string',
            enum: ['nature', 'cell', 'science', 'jbc', 'embo', 'elife', 'plos'],
            default: 'nature',
          },
          figureId: {
            type: 'string',
            description: 'Optional target figureId to verify figure-level Reviewer #2 audit provenance.',
          },
        }),
        outputSchema: objSchema({
          journalProfile: { type: 'string' },
          figureId: { type: 'string' },
          methodsText: { type: 'string' },
          assetHashes: { type: 'array' },
          executedOperationsCount: { type: 'number' },
          executedTools: { type: 'array' },
          reviewer2AuditExecuted: { type: 'boolean' },
          reviewer2AuditStale: { type: 'boolean' },
          activeAuditRunId: { type: ['string', 'null'] },
          auditRunCount: { type: 'number' },
        }),
        annotations: {
          readOnlyHint: true,
          idempotentHint: true,
          destructiveHint: false,
          openWorldHint: false,
        },
      },
      handler: (args, { state, policy }) => {
        // Build Methods text STRICTLY from actual executed session ledger events AND
        // state-fingerprint-bound Reviewer #2 audit records. NEVER claim 11-rule Reviewer #2
        // screening ran when run_reviewer2_audit was not executed on the active workspace/figure!
        const journal = JournalPresetIdSchema.parse(args.journalProfile ?? 'nature');
        const preset = JOURNAL_PRESETS[journal];
        const targetFigureId = typeof args.figureId === 'string' ? args.figureId : undefined;
        if (targetFigureId !== undefined && !state.figures.has(targetFigureId)) {
          throw new Error(
            `FIGURE_NOT_FOUND: Figure "${targetFigureId}" not found in workspace.`,
          );
        }

        const assets = Array.from(state.assets.values());
        const hashes = assets.map((a) => ({ assetId: a.assetId, sha256: a.sha256 }));
        const executedOps = state.executedOperations.filter(
          (op) =>
            op.tool !== 'generate_methods_text' &&
            op.tool !== 'get_privacy_policy' &&
            op.tool !== 'list_fixtures',
        );
        const totalAuditRuns = state.auditRecords.size;
        const matchingAudit = state.findCurrentReviewer2Audit(journal, targetFigureId);
        const reviewer2AuditExecuted = matchingAudit !== undefined;
        const reviewer2AuditStale = !reviewer2AuditExecuted && totalAuditRuns > 0;
        const figureCount = state.figures.size;

        const sentences: string[] = [];
        if (assets.length === 0 && figureCount === 0) {
          sentences.push(
            `No bio-imaging assets have been loaded and no quantitative operations have been executed in this Pixelogy v${MCP_SERVER_VERSION} session (${preset.displayName} target preset, privacy tier: ${policy.tier}).`,
          );
          sentences.push(
            `No Reviewer #2 integrity audit has been executed on active image data in this session.`,
          );
          if (executedOps.length === 0) {
            sentences[1] = 'No Reviewer #2 integrity audit has been executed in this session.';
          }
        } else {
          const modalities = Array.from(new Set(assets.map((a) => a.modality))).join(', ');
          sentences.push(
            `Quantitative bio-image analysis was performed in Pixelogy v${MCP_SERVER_VERSION} (${preset.displayName} preset, privacy tier: ${policy.tier}) on ${assets.length} loaded asset(s) (${modalities || 'unspecified modality'}).`,
          );
          const hasLossyOrDownsampled = assets.some(
            (a) =>
              a.format === 'jpeg' || extractWsiDownsampleInfo(a.metadata, a.format).isDownsampled,
          );
          sentences.push(
            hasLossyOrDownsampled
              ? `Loaded image pixel arrays were verified by SHA-256 cryptographic hashing and kept immutable throughout analysis (note: one or more loaded assets originated from lossy JPEG or downsampled whole-slide overview tiers rather than uncompressed raw sensor planes).`
              : `Raw sensor pixel arrays were verified by SHA-256 cryptographic hashing and kept immutable throughout analysis.`,
          );
          const nonAuditOps = executedOps.filter((o) => o.tool !== 'run_reviewer2_audit');
          if (nonAuditOps.length > 0) {
            const toolList = Array.from(new Set(nonAuditOps.map((o) => o.tool))).join(', ');
            sentences.push(
              `Executed session operations (${nonAuditOps.length}): ${toolList}.`,
            );
          } else {
            sentences.push(`No quantitative analysis operations have been executed yet.`);
          }
          if (reviewer2AuditExecuted && matchingAudit) {
            const lastVerdict = matchingAudit.verdict;
            const figScope = targetFigureId
              ? `, covering figure "${targetFigureId}"`
              : matchingAudit.auditedFigureIds.length > 0
                ? `, covering ${matchingAudit.auditedFigureIds.length} figure(s)`
                : '';
            sentences.push(
              `Automated 11-rule Reviewer #2 integrity screening (INT-001 through INT-011) was executed on the active workspace (${preset.displayName} profile, run ${matchingAudit.runId}${figScope}; verdict passed=${String(lastVerdict.passed)}, errors=${lastVerdict.errors}, warnings=${lastVerdict.warnings}).`,
            );
          } else if (reviewer2AuditStale) {
            sentences.push(
              `Reviewer #2 automated integrity screening has NOT been executed on the current active workspace/figure state for ${preset.displayName} (prior audit run is stale relative to subsequent asset, figure, or profile changes; re-run run_reviewer2_audit).`,
            );
          } else {
            sentences.push(
              `Reviewer #2 automated integrity screening has NOT been executed in this session.`,
            );
          }
          if (figureCount > 0) {
            sentences.push(
              `${figureCount} publication figure scene(s) were composed targeting lossless ${preset.minDpi} DPI packaging.`,
            );
          }
        }

        return {
          structuredContent: {
            journalProfile: journal,
            ...(targetFigureId ? { figureId: targetFigureId } : {}),
            methodsText: sentences.join(' '),
            assetHashes: hashes,
            executedOperationsCount: executedOps.length,
            executedTools: Array.from(new Set(executedOps.map((o) => o.tool))),
            reviewer2AuditExecuted,
            reviewer2AuditStale,
            activeAuditRunId: matchingAudit?.runId ?? null,
            auditRunCount: totalAuditRuns,
          },
        };
      },
    },
    {
      descriptor: {
        name: 'compose_figure',
        title: 'Compose Journal-Compliant FigureSceneIR',
        description:
          'Compose a physical millimeter/point FigureSceneIR using verified presets for Nature, Cell, Science, JBC, EMBO, eLife, or PLOS.',
        inputSchema: objSchema(
          {
            title: { type: 'string' },
            journalPreset: {
              type: 'string',
              enum: ['nature', 'cell', 'science', 'jbc', 'embo', 'elife', 'plos'],
              default: 'nature',
            },
            columnSpan: { type: 'string', enum: ['single', 'oneAndHalf', 'double'], default: 'single' },
            assetIds: { type: 'array', items: { type: 'string' } },
            splicedAfterLanes: { type: 'array', items: { type: 'integer' } },
            excludedLaneIndices: { type: 'array', items: { type: 'integer' } },
          },
          ['title'],
        ),
        outputSchema: objSchema({
          schemaVersion: { type: 'string' },
          figureId: { type: 'string' },
          title: { type: 'string' },
          journalPreset: { type: 'string' },
          widthMm: { type: 'number' },
          heightMm: { type: 'number' },
          targetDpi: { type: 'number' },
          backgroundColorHex: { type: 'string' },
          colorProfile: { type: 'string' },
          editableText: { type: 'boolean' },
          losslessOnly: { type: 'boolean' },
          panels: { type: 'array' },
          annotations: { type: 'array' },
          legendDraft: { type: 'string' },
        }),
        annotations: {
          readOnlyHint: false,
          idempotentHint: true,
          destructiveHint: false,
          openWorldHint: false,
        },
      },
      handler: (args, { state }) => {
        const journalPreset = JournalPresetIdSchema.parse(args.journalPreset ?? 'nature');
        const figure = state.composeFigureScene({
          title: String(args.title),
          journalPreset,
          columnSpan:
            args.columnSpan === 'double' || args.columnSpan === 'oneAndHalf'
              ? args.columnSpan
              : 'single',
          assetIds: Array.isArray(args.assetIds) ? (args.assetIds as string[]) : undefined,
          splicedAfterLanes: Array.isArray(args.splicedAfterLanes)
            ? (args.splicedAfterLanes as number[])
            : undefined,
          excludedLaneIndices: Array.isArray(args.excludedLaneIndices)
            ? (args.excludedLaneIndices as number[])
            : undefined,
        });
        return {
          structuredContent: { ...figure },
        };
      },
    },
    {
      descriptor: {
        name: 'export_figure_package',
        title: 'Export Publication Figure, Uncropped Source Data & osi.panel.svg/1 Handoff',
        description:
          'Assemble a lossless journal submission manifest (main vector figure + uncropped raw source data manifest + PLOS S1 excluded-lane X markers + linear adjustment log) or a spec-locked osi.panel.svg/1 + osi-handoff-v2 vector bundle.',
        inputSchema: objSchema({
          figureId: { type: 'string' },
          format: {
            type: 'string',
            enum: ['svg', 'pdf', 'tiff_lzw_8bit', 'tiff_lzw_16bit', 'osi_panel_svg_v1'],
            default: 'svg',
          },
          handoffMode: {
            type: 'string',
            enum: ['figure_scene', 'lane_profile'],
          },
          assetId: { type: 'string' },
          channelIndex: { type: 'integer', minimum: 0, default: 0 },
          expectedLaneCount: { type: 'integer', minimum: 1, maximum: 24 },
          journalPreset: {
            type: 'string',
            enum: ['nature', 'cell', 'science', 'jbc', 'embo', 'elife', 'plos'],
          },
          toApp: { type: 'string', default: 'figsmith' },
          label: { type: 'string' },
          fileName: { type: 'string' },
          outDir: {
            type: 'string',
            description: 'Optional workspace-contained directory to publish <handoffId>/{envelope.json,payload/<fileName>,receipts/}.',
          },
        }),
        outputSchema: objSchema({
          figureId: { type: 'string' },
          journalPreset: { type: 'string' },
          losslessOnly: { type: 'boolean' },
          editableText: { type: 'boolean' },
          packageFiles: { type: 'array' },
          osiHandoffV2: { type: 'object' },
        }),
        annotations: {
          readOnlyHint: false,
          idempotentHint: true,
          destructiveHint: false,
          openWorldHint: false,
        },
      },
      handler: async (args, { state, policy, ctx }) => {
        const format = typeof args.format === 'string' ? args.format : 'svg';
        const wantsOsiSvgHandoff =
          format === 'osi_panel_svg_v1' || typeof args.handoffMode === 'string';

        if (wantsOsiSvgHandoff) {
          const journalPreset =
            typeof args.journalPreset === 'string'
              ? JournalPresetIdSchema.parse(args.journalPreset)
              : undefined;
          const handoff = await state.exportOsiPanelSvgHandoff({
            mode:
              args.handoffMode === 'lane_profile' || args.handoffMode === 'figure_scene'
                ? args.handoffMode
                : typeof args.assetId === 'string' && typeof args.figureId !== 'string'
                  ? 'lane_profile'
                  : 'figure_scene',
            assetId: typeof args.assetId === 'string' ? args.assetId : undefined,
            figureId: typeof args.figureId === 'string' ? args.figureId : undefined,
            channelIndex: typeof args.channelIndex === 'number' ? Math.floor(args.channelIndex) : 0,
            expectedLaneCount:
              typeof args.expectedLaneCount === 'number'
                ? Math.floor(args.expectedLaneCount)
                : undefined,
            journalPreset,
            toApp: typeof args.toApp === 'string' ? args.toApp : 'figsmith',
            label: typeof args.label === 'string' ? args.label : undefined,
            fileName: typeof args.fileName === 'string' ? args.fileName : undefined,
          });

          let publishedHandoffDir: string | undefined;
          if (typeof args.outDir === 'string') {
            const baseOutDir = assertWorkspacePathAllowed(args.outDir, ctx.workspaceRoot);
            assertNoSymlinkComponentsMcp(baseOutDir, ctx.workspaceRoot);
            const handoffDir = path.join(baseOutDir, handoff.envelope.handoffId);
            const payloadDir = path.join(handoffDir, 'payload');
            const receiptsDir = path.join(handoffDir, 'receipts');
            assertNoSymlinkComponentsMcp(payloadDir, ctx.workspaceRoot);
            assertNoSymlinkComponentsMcp(receiptsDir, ctx.workspaceRoot);
            writeAtomicPrivate0600(
              path.join(payloadDir, handoff.envelope.fileName),
              handoff.svg,
              { stopAtDir: ctx.workspaceRoot },
            );
            writeAtomicPrivate0600(
              path.join(handoffDir, 'envelope.json'),
              handoff.envelopeCanonicalJson,
              { stopAtDir: ctx.workspaceRoot },
            );
            assertNoSymlinkComponentsMcp(receiptsDir, ctx.workspaceRoot);
            if (!fs.existsSync(receiptsDir)) {
              fs.mkdirSync(receiptsDir, { mode: 0o700 });
            }
            publishedHandoffDir = redactFilePath(handoffDir, policy.scrubPhiMetadata);
          }

          const effectivePreset =
            (handoff.envelope.styleContract?.journalPreset as JournalPresetId | undefined) ??
            journalPreset ??
            'nature';
          const effectiveFigureId =
            typeof args.figureId === 'string'
              ? args.figureId
              : handoff.mode === 'lane_profile'
                ? `lane_profile_${typeof args.assetId === 'string' ? args.assetId : 'panel'}`
                : 'osi_panel_svg';

          return {
            imageSha256: handoff.envelope.provenance.sourceSha256,
            structuredContent: {
              figureId: effectiveFigureId,
              journalPreset: effectivePreset,
              losslessOnly: true,
              editableText: true,
              packageFiles: [
                {
                  role: 'osi_handoff_v2_envelope',
                  filename: 'envelope.json',
                  lossless: true,
                },
                {
                  role: 'osi_panel_svg_v1_payload',
                  filename: `payload/${handoff.envelope.fileName}`,
                  lossless: true,
                },
              ],
              osiHandoffV2: {
                mode: handoff.mode,
                envelope: handoff.envelope,
                envelopeCanonicalJson: handoff.envelopeCanonicalJson,
                envelopeSha256: handoff.envelopeSha256,
                svg: handoff.svg,
                cleanSvg: handoff.cleanSvg,
                rawSha256: handoff.rawSha256,
                cleanSha256: handoff.cleanSha256,
                sizeBytes: handoff.sizeBytes,
                ...(publishedHandoffDir ? { handoffDir: publishedHandoffDir } : {}),
              },
            },
          };
        }

        let fig;
        if (typeof args.figureId === 'string') {
          fig = state.figures.get(args.figureId);
          if (!fig) {
            throw new Error(
              `FIGURE_NOT_FOUND: Figure "${args.figureId}" not found in workspace (silent fallback to previous figure is disabled).`,
            );
          }
        } else {
          fig =
            Array.from(state.figures.values()).at(-1) ??
            state.composeFigureScene({ title: 'Figure 1', journalPreset: 'nature' });
        }
        const preset = JOURNAL_PRESETS[fig.journalPreset];
        const packageFiles = [
          { role: 'main_figure', filename: `${fig.figureId}.${format === 'pdf' ? 'pdf' : format.startsWith('tiff') ? 'tif' : 'svg'}`, dpi: fig.targetDpi, lossless: true },
          { role: 'scene_ir', filename: `${fig.figureId}.scene.json`, lossless: true },
          {
            role: 'uncropped_source_data',
            filename: preset.requiresExcludedLaneXMarker ? 'S1_raw_images.pdf' : `${fig.figureId}_source_data.pdf`,
            includesExcludedLaneXMarkers: preset.requiresExcludedLaneXMarker,
            lossless: true,
          },
          { role: 'linear_adjustment_log', filename: `${fig.figureId}_provenance.json`, lossless: true },
        ];
        return {
          structuredContent: {
            figureId: fig.figureId,
            journalPreset: fig.journalPreset,
            losslessOnly: true,
            editableText: fig.editableText,
            packageFiles,
          },
        };
      },
    },

    // =========================================================================
    // 7. Recipe & Interop (6 tools)
    // =========================================================================
    {
      descriptor: {
        name: 'apply_recipe',
        title: 'Validate & Apply Deterministic RecipeV1',
        description:
          'Validate a RecipeV1 JSON (enforcing Display/Quant firewall and blocking forbidden pixel-retouch ops) and execute steps deterministically.',
        inputSchema: objSchema(
          {
            recipe: { ...CLOSED_RECIPE_SCHEMA, description: 'RecipeV1 JSON object.' },
            assetId: { type: 'string' },
          },
          ['recipe'],
        ),
        outputSchema: objSchema({
          recipeId: { type: 'string' },
          assetId: { type: 'string' },
          seed: { type: 'number' },
          stepCount: { type: 'number' },
          executedSteps: { type: 'array' },
          metrologyQc: { type: 'object' },
        }),
        annotations: {
          readOnlyHint: false,
          idempotentHint: true,
          destructiveHint: false,
          openWorldHint: false,
        },
      },
      handler: async (args, { state }) => {
        const recipe = validateRecipeStrict(args.recipe);
        const rawAsset = state.getAsset(typeof args.assetId === 'string' ? args.assetId : undefined);
        let workingAsset = rawAsset;
        state.recipes.set(recipe.recipeId, recipe);
        const executedSteps: Array<Record<string, unknown>> = [];
        for (const step of recipe.steps) {
          if (step.op === 'audit.checkSaturation') {
            const h = computeChannelHistogram(workingAsset, 0);
            executedSteps.push({
              stepId: step.stepId,
              op: step.op,
              ok: true,
              saturatedFraction: h.saturatedFraction,
            });
          } else if (step.op === 'blot.detectLanes') {
            const exp =
              typeof step.params.expectedLanes === 'number'
                ? Math.floor(step.params.expectedLanes)
                : typeof step.params.expectedLaneCount === 'number'
                  ? Math.floor(step.params.expectedLaneCount)
                  : undefined;
            const lanes = await detectBlotLanesWasm(workingAsset, 0, exp);
            executedSteps.push({ stepId: step.stepId, op: step.op, ok: true, laneCount: lanes.length });
          } else if (step.op === 'blot.quantifyBands') {
            const exp =
              typeof step.params.expectedLanes === 'number'
                ? Math.floor(step.params.expectedLanes)
                : undefined;
            const quantRes = await quantifyBlotBandsWasm(workingAsset, 0, exp);
            const { bands } = quantRes;
            const totalIntegratedDensity = bands.reduce((acc, b) => acc + b.integratedDensity, 0);
            const totalBackgroundSubtractedDensity = bands.reduce(
              (acc, b) => acc + b.backgroundSubtractedDensity,
              0,
            );
            executedSteps.push({
              stepId: step.stepId,
              op: step.op,
              ok: true,
              bandCount: bands.length,
              totalIntegratedDensity,
              totalBackgroundSubtractedDensity,
              anyLowSnr: quantRes.anyLowSnr,
              lowSnrBandCount: quantRes.lowSnrBandCount,
              backgroundClippedFraction: quantRes.backgroundClippedFraction,
              anyBackgroundOversubtracted: quantRes.anyBackgroundOversubtracted,
              qcFlags: quantRes.qcFlags,
              warnings: quantRes.warnings,
              bands,
            });
          } else if (step.op === 'segment.watershed') {
            const minA =
              typeof step.params.minAreaPx === 'number' ? Math.floor(step.params.minAreaPx) : 8;
            const seg = await segmentCellsInPlaneWasm(workingAsset, 0, minA);
            executedSteps.push({
              stepId: step.stepId,
              op: step.op,
              ok: true,
              cellCount: seg.cellCount,
              labelsSha256: seg.labelsSha256,
            });
          } else if (step.op === 'quant.colocalization') {
            const chA = typeof step.params.channelAIndex === 'number' ? Math.floor(step.params.channelAIndex) : 0;
            const chB = typeof step.params.channelBIndex === 'number' ? Math.floor(step.params.channelBIndex) : Math.min(1, workingAsset.planes.length - 1);
            const coloc = await computeColocalizationMetricsWasm(workingAsset, chA, chB, recipe.determinism.seed);
            executedSteps.push({ stepId: step.stepId, op: step.op, ok: true, pearsonR: coloc.pearsonR });
          } else if (
            step.op === 'preprocess.subtractBackground' ||
            step.op === 'preprocess.gaussian' ||
            step.op === 'preprocess.flatfield'
          ) {
            const pre = applyPreprocessingStepToAsset(
              workingAsset,
              step.op,
              (step.params ?? {}) as Record<string, unknown>,
            );
            workingAsset = pre.derivedAsset;
            executedSteps.push({
              stepId: step.stepId,
              op: step.op,
              ok: true,
              executedOnDerivedPlane: true,
              rawPixelsImmutable: true,
              meanIntensityBefore: pre.meanIntensityBefore,
              meanIntensityAfter: pre.meanIntensityAfter,
              workingPlanesSha256: pre.workingPlanesSha256,
              ...(step.op === 'preprocess.subtractBackground'
                ? {
                    backgroundClippedPixels: pre.backgroundClippedPixels,
                    backgroundClippedFraction: pre.backgroundClippedFraction,
                    backgroundOversubtracted: pre.backgroundOversubtracted,
                  }
                : {}),
            });
          } else {
            throw new Error(
              `UNSUPPORTED_RECIPE_STEP: Recipe step "${step.stepId}" op "${step.op}" is not supported for execution.`,
            );
          }
        }
        return {
          imageSha256: rawAsset.sha256,
          structuredContent: {
            recipeId: recipe.recipeId,
            assetId: rawAsset.assetId,
            seed: recipe.determinism.seed,
            stepCount: executedSteps.length,
            executedSteps,
            metrologyQc: computeAssetMetrologyQc(rawAsset),
          },
        };
      },
    },
    {
      descriptor: {
        name: 'transpile_recipe',
        title: 'Transpile RecipeV1 to Standalone Python or ImageJ Macro (.ijm)',
        description:
          'Zero-lock-in transpiler exporting any RecipeV1 to standalone Python (scikit-image/tifffile/napari) or hardened headless ImageJ Macro (.ijm) with per-step parity badges.',
        inputSchema: objSchema(
          {
            recipe: CLOSED_RECIPE_SCHEMA,
            target: { type: 'string', enum: ['python', 'ijm'] },
          },
          ['recipe', 'target'],
        ),
        outputSchema: objSchema({
          target: { type: 'string' },
          recipeId: { type: 'string' },
          code: { type: 'string' },
          parityReport: { type: 'array' },
        }),
        annotations: {
          readOnlyHint: true,
          idempotentHint: true,
          destructiveHint: false,
          openWorldHint: false,
        },
      },
      handler: (args) => {
        const recipe = validateRecipeStrict(args.recipe);
        const target = args.target === 'ijm' ? 'ijm' : 'python';
        const res = transpileRecipeToCode(recipe, target);
        return { structuredContent: res };
      },
    },
    {
      descriptor: {
        name: 'push_proposed_overlay',
        title: 'Push Proposed Editable Overlay (HITL Sign-Off Required)',
        description:
          'Stage an AI-proposed overlay (ROI, blot lane, band box, cell mask, spatial gate) onto the workspace/canvas strictly in status: "proposed" awaiting human scientist approval.',
        inputSchema: objSchema(
          {
            assetId: { type: 'string' },
            kind: {
              type: 'string',
              enum: [
                'roi_rect',
                'roi_polygon',
                'roi_line',
                'blot_lane',
                'blot_band',
                'cell_mask',
                'puncta',
                'spatial_gate',
              ],
            },
            label: { type: 'string' },
            geometryPx: {
              type: 'object',
              additionalProperties: false,
              properties: {
                x: { type: 'number' },
                y: { type: 'number' },
                width: { type: 'number' },
                height: { type: 'number' },
                x1: { type: 'number' },
                y1: { type: 'number' },
                x2: { type: 'number' },
                y2: { type: 'number' },
                radius: { type: 'number' },
                laneIndex: { type: 'integer' },
                bandIndex: { type: 'integer' },
                points: {
                  type: 'array',
                  items: {
                    type: 'array',
                    items: { type: 'number' },
                  },
                },
              },
            },
            colorHex: { type: 'string', default: '#56B4E9' },
            status: {
              type: 'string',
              description: 'Always coerced/enforced to "proposed" for AI agents.',
            },
          },
          ['kind', 'label', 'geometryPx'],
        ),
        outputSchema: objSchema({
          overlayId: { type: 'string' },
          proposalId: { type: 'string' },
          status: { type: 'string', enum: ['proposed'] },
          requiresHumanSignOff: { type: 'boolean' },
          overlay: { type: 'object' },
        }),
        annotations: {
          readOnlyHint: false,
          idempotentHint: true,
          destructiveHint: false,
          openWorldHint: false,
        },
      },
      handler: (args, { state }) => {
        const asset = state.getAsset(typeof args.assetId === 'string' ? args.assetId : undefined);
        const overlayId = `ovl_${crypto.randomBytes(4).toString('hex')}`;
        const proposalId = `prop_${crypto.randomBytes(4).toString('hex')}`;

        // Enforce HITL invariant: AI overlays MUST ALWAYS start as "proposed", never "accepted"
        const item = OverlayItemSchema.parse({
          overlay_id: overlayId,
          asset_id: asset.assetId,
          kind: args.kind,
          label: String(args.label),
          status: 'proposed',
          actor: 'mcp_ai_agent',
          proposal_id: proposalId,
          color_hex: typeof args.colorHex === 'string' ? args.colorHex : '#56B4E9',
          geometry_px: (args.geometryPx as Record<string, unknown>) ?? {},
          created_utc: new Date().toISOString(),
        });
        state.overlays.push(item);

        return {
          imageSha256: asset.sha256,
          structuredContent: {
            overlayId,
            proposalId,
            status: 'proposed',
            requiresHumanSignOff: true,
            overlay: item,
          },
        };
      },
    },
    {
      descriptor: {
        name: 'handoff_sigcurve',
        title: 'Build Replicate-Safe SigCurve Handoff Payload',
        description:
          'Assemble a biological-replicate-first SuperPlot sigcurve-handoff-v1 payload (blocking pseudoreplication and external URL fallback in air-gapped mode).',
        inputSchema: objSchema(
          {
            studyTitle: { type: 'string' },
            yTitle: { type: 'string' },
            yUnits: { type: 'string' },
            replicates: {
              type: 'array',
              items: {
                type: 'object',
                additionalProperties: false,
                properties: {
                  donor: { type: 'string' },
                  condition: { type: 'string' },
                  value: { type: 'number' },
                  biologicalReplicateId: { type: 'string' },
                  sampleName: { type: 'string' },
                },
                required: ['donor', 'condition', 'value'],
              },
              minItems: 2,
            },
          },
          ['studyTitle', 'yTitle', 'replicates'],
        ),
        outputSchema: objSchema({
          handoff: { type: 'object' },
          transportPlan: { type: 'array' },
          z1UrlHash: { type: 'string' },
          airgappedUrlBlocked: { type: 'boolean' },
        }),
        annotations: {
          readOnlyHint: false,
          idempotentHint: false,
          destructiveHint: false,
          openWorldHint: true,
        },
      },
      handler: (args, { state, policy }) => {
        const res = state.buildSigCurveHandoff({
          studyTitle: String(args.studyTitle),
          yTitle: String(args.yTitle),
          yUnits: typeof args.yUnits === 'string' ? args.yUnits : undefined,
          replicates: args.replicates as Array<{ donor: string; condition: string; value: number }>,
          policy,
        });
        return { structuredContent: res };
      },
    },
    {
      descriptor: {
        name: 'handoff_flowcyto',
        title: 'Build Lossless FCS 3.1 FlowCyto Handoff Payload',
        description:
          'Generate a flowcyto-handoff-v1 payload and ISAC FCS 3.1 float32 schema with :47851 spatial gate back-sync registration.',
        inputSchema: objSchema(
          {
            studyTitle: { type: 'string' },
            assetId: { type: 'string' },
            fcsPath: { type: 'string' },
          },
          ['studyTitle'],
        ),
        outputSchema: objSchema({
          handoff: { type: 'object' },
          fcsParameters: { type: 'array' },
          okabeItoPalette: { type: ['object', 'array'] },
        }),
        annotations: {
          readOnlyHint: false,
          idempotentHint: false,
          destructiveHint: false,
          openWorldHint: true,
        },
      },
      handler: (args, { state, policy }) => {
        const res = state.buildFlowCytoHandoff({
          studyTitle: String(args.studyTitle),
          assetId: typeof args.assetId === 'string' ? args.assetId : undefined,
          fcsPath: typeof args.fcsPath === 'string' ? args.fcsPath : undefined,
        });
        const sanitizedHandoff = policy.scrubPhiMetadata
          ? {
              ...res.handoff,
              fcsPath: redactFilePath(res.handoff.fcsPath, true),
              ...(res.handoff.backsync
                ? {
                    backsync: {
                      ...res.handoff.backsync,
                      targetRuntimePath: redactFilePath(
                        res.handoff.backsync.targetRuntimePath,
                        true,
                      ),
                    },
                  }
                : {}),
            }
          : res.handoff;
        return {
          imageSha256: res.handoff.imageSha256,
          structuredContent: { ...res, handoff: sanitizedHandoff },
        };
      },
    },
    {
      descriptor: {
        name: 'match_pstash_gel',
        title: 'Match Agarose Gel Bands Against pStash Ladder Spec',
        description:
          'Match observed agarose gel bands against a pstash-gel-ladder-v1 digest/PCR plan emitting MATCH_OK, MISSING_BAND, Likely Partial Digest, SUPERCOILED_SHIFT_EXPECTED, or NTC_CONTAMINATION.',
        inputSchema: objSchema(
          {
            handoff: {
              type: 'object',
              additionalProperties: false,
              description: 'pstash-gel-ladder-v1 JSON object.',
              properties: {
                protocol: { type: 'string' },
                sourceApp: { type: 'string' },
                sourceVersion: { type: 'string' },
                handoffId: { type: 'string' },
                sentAt: { type: 'string' },
                studyTitle: { type: 'string' },
                gelConditions: {
                  type: 'object',
                  additionalProperties: false,
                  properties: {
                    matrix: { type: 'string' },
                    percentage: { type: 'number' },
                    buffer: { type: 'string' },
                    stain: { type: 'string' },
                  },
                },
                ladder: {
                  type: 'object',
                  additionalProperties: false,
                  properties: {
                    presetId: { type: 'string' },
                    name: { type: 'string' },
                    laneIndex: { type: 'integer' },
                    bandsBp: { type: 'array', items: { type: 'number' } },
                    brightReferenceBandsBp: { type: 'array', items: { type: 'number' } },
                  },
                },
                matchingDefaults: {
                  type: 'object',
                  additionalProperties: false,
                  properties: {
                    sizeTolerancePct: { type: 'number' },
                    minRelativePeakSnr: { type: 'number' },
                  },
                },
                lanes: {
                  type: 'array',
                  items: {
                    type: 'object',
                    additionalProperties: false,
                    properties: {
                      laneIndex: { type: 'integer' },
                      role: { type: 'string' },
                      label: { type: 'string' },
                      plasmidId: { type: 'string' },
                      constructName: { type: 'string' },
                      enzymes: { type: 'array', items: { type: 'string' } },
                      primers: { type: 'array', items: { type: 'string' } },
                      topology: { type: 'string' },
                      expectedFragmentsBp: { type: 'array', items: { type: 'number' } },
                      expectedTotalSizeBp: { type: 'number' },
                    },
                  },
                },
              },
            },
            observedBandBpByLane: {
              type: 'object',
              additionalProperties: {
                type: 'array',
                items: { type: 'number' },
              },
              description: 'Map of laneIndex string -> array of observed band sizes in bp.',
            },
          },
          ['handoff', 'observedBandBpByLane'],
        ),
        outputSchema: objSchema({
          studyTitle: { type: 'string' },
          tolerancePct: { type: 'number' },
          laneVerdicts: { type: 'array' },
        }),
        annotations: {
          readOnlyHint: true,
          idempotentHint: true,
          destructiveHint: false,
          openWorldHint: false,
        },
      },
      handler: (args) => {
        const res = matchPStashGelDigest(
          args.handoff as Parameters<typeof matchPStashGelDigest>[0],
          (args.observedBandBpByLane as Record<string, number[]>) ?? {},
        );
        return { structuredContent: res };
      },
    },
  ];

  const map = new Map<string, RegisteredTool>();
  for (const tool of [...tools, ...createV2Tools(), ...createGrandPlanTools()]) {
    if (map.has(tool.descriptor.name)) {
      throw new Error(`DUPLICATE_MCP_TOOL_NAME: Tool "${tool.descriptor.name}" is registered more than once.`);
    }
    map.set(tool.descriptor.name, tool);
  }
  return map;
}

const MAX_VALIDATED_ARRAY_ITEMS = 50_000_000;

function validateValueAgainstPropSchema(
  keyPath: string,
  value: unknown,
  prop: Record<string, unknown>,
  errors: string[],
  unknownKeys: string[],
  suggestions: Array<{ key: string; did_you_mean?: string }>,
): void {
  const expectedType = prop.type;

  if (Array.isArray(prop.enum) && !prop.enum.includes(value)) {
    errors.push(
      `"${keyPath}" must be one of [${prop.enum.map((v) => JSON.stringify(v)).join(', ')}] (got ${JSON.stringify(value)})`,
    );
    return;
  }

  if (Array.isArray(expectedType)) {
    if (value === null && expectedType.includes('null')) {
      return;
    }
    const nonNull = expectedType.find((t) => t !== 'null');
    if (typeof nonNull === 'string') {
      validateValueAgainstPropSchema(
        keyPath,
        value,
        { ...prop, type: nonNull },
        errors,
        unknownKeys,
        suggestions,
      );
    }
    return;
  }

  if (expectedType === 'string') {
    if (typeof value !== 'string') {
      errors.push(`"${keyPath}" must be a string`);
    }
    return;
  }

  if (expectedType === 'boolean') {
    if (typeof value !== 'boolean') {
      errors.push(`"${keyPath}" must be a boolean`);
    }
    return;
  }

  if (expectedType === 'number' || expectedType === 'integer') {
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      errors.push(`"${keyPath}" must be a finite ${expectedType}`);
      return;
    }
    if (expectedType === 'integer' && !Number.isInteger(value)) {
      errors.push(`"${keyPath}" must be an integer`);
      return;
    }
    if (typeof prop.minimum === 'number' && value < prop.minimum) {
      errors.push(`"${keyPath}" (${value}) must be >= ${prop.minimum}`);
    }
    if (typeof prop.maximum === 'number' && value > prop.maximum) {
      errors.push(`"${keyPath}" (${value}) must be <= ${prop.maximum}`);
    }
    return;
  }

  if (expectedType === 'object') {
    if (value === null || typeof value !== 'object' || Array.isArray(value)) {
      errors.push(`"${keyPath}" must be a plain object`);
      return;
    }
    const objVal = value as Record<string, unknown>;
    const hasProps =
      prop.properties !== undefined &&
      prop.properties !== null &&
      typeof prop.properties === 'object' &&
      !Array.isArray(prop.properties);
    const subProps = hasProps
      ? (prop.properties as Record<string, Record<string, unknown>>)
      : {};

    // Recursive closed-schema unknown-key check: enforce whenever `additionalProperties === false`
    // OR whenever `properties` is declared and `additionalProperties !== true` and not a map schema.
    const isClosedObject =
      prop.additionalProperties === false ||
      (hasProps &&
        prop.additionalProperties !== true &&
        typeof prop.additionalProperties !== 'object');
    if (isClosedObject) {
      const allowedKeys = Object.keys(subProps);
      const allowedSet = new Set(allowedKeys);
      for (const k of Object.keys(objVal)) {
        if (!allowedSet.has(k)) {
          const fullKey = `${keyPath}.${k}`;
          unknownKeys.push(fullKey);
          const didYouMean = suggestClosestKey(k, allowedKeys);
          suggestions.push({ key: fullKey, ...(didYouMean ? { did_you_mean: didYouMean } : {}) });
          errors.push(
            didYouMean
              ? `Unknown argument "${fullKey}". Did you mean "${didYouMean}"?`
              : `Unknown argument "${fullKey}" (allowed: ${allowedKeys.join(', ') || 'none'}).`,
          );
        }
      }
    }

    if (Array.isArray(prop.required)) {
      for (const reqKey of prop.required) {
        if (
          typeof reqKey === 'string' &&
          (!Object.hasOwn(objVal, reqKey) || objVal[reqKey] === undefined || objVal[reqKey] === null)
        ) {
          errors.push(`"${keyPath}.${reqKey}" is required`);
        }
      }
    }

    if (hasProps) {
      for (const [subKey, subSchema] of Object.entries(subProps)) {
        if (
          Object.hasOwn(objVal, subKey) &&
          objVal[subKey] !== undefined &&
          subSchema &&
          typeof subSchema === 'object'
        ) {
          validateValueAgainstPropSchema(
            `${keyPath}.${subKey}`,
            objVal[subKey],
            subSchema,
            errors,
            unknownKeys,
            suggestions,
          );
        }
      }
    }

    if (
      prop.additionalProperties &&
      typeof prop.additionalProperties === 'object' &&
      !Array.isArray(prop.additionalProperties)
    ) {
      const valSchema = prop.additionalProperties as Record<string, unknown>;
      for (const k of Object.keys(objVal)) {
        if (!Object.hasOwn(subProps, k) && objVal[k] !== undefined) {
          validateValueAgainstPropSchema(
            `${keyPath}.${k}`,
            objVal[k],
            valSchema,
            errors,
            unknownKeys,
            suggestions,
          );
        }
      }
    }
    return;
  }

  if (expectedType === 'array') {
    const isArrayLike = Array.isArray(value) || ArrayBuffer.isView(value);
    if (!isArrayLike) {
      errors.push(`"${keyPath}" must be an array`);
      return;
    }
    const len = Array.isArray(value)
      ? value.length
      : (value as unknown as ArrayLike<number>).length;
    if (len > MAX_VALIDATED_ARRAY_ITEMS) {
      errors.push(
        `"${keyPath}" length (${len}) exceeds maximum allowed array length (${MAX_VALIDATED_ARRAY_ITEMS})`,
      );
      return;
    }
    if (typeof prop.minItems === 'number' && len < prop.minItems) {
      errors.push(`"${keyPath}" must contain at least ${prop.minItems} item(s)`);
      return;
    }
    if (typeof prop.maxItems === 'number' && len > prop.maxItems) {
      errors.push(`"${keyPath}" must contain at most ${prop.maxItems} item(s)`);
      return;
    }
    if (prop.items && typeof prop.items === 'object' && !Array.isArray(prop.items)) {
      const itemSchema = prop.items as Record<string, unknown>;
      // Fast-path typed primitive arrays (so large image/volume arrays validate every element without
      // allocating millions of keyPath strings), while NEVER truncating at 64 items!
      if (
        (itemSchema.type === 'number' || itemSchema.type === 'integer') &&
        itemSchema.enum === undefined
      ) {
        const mustInt = itemSchema.type === 'integer';
        const minVal = typeof itemSchema.minimum === 'number' ? itemSchema.minimum : undefined;
        const maxVal = typeof itemSchema.maximum === 'number' ? itemSchema.maximum : undefined;
        const arrRef = value as ArrayLike<unknown>;
        for (let i = 0; i < len; i += 1) {
          const elem = arrRef[i];
          if (
            typeof elem !== 'number' ||
            !Number.isFinite(elem) ||
            (mustInt && !Number.isInteger(elem)) ||
            (minVal !== undefined && elem < minVal) ||
            (maxVal !== undefined && elem > maxVal)
          ) {
            validateValueAgainstPropSchema(
              `${keyPath}[${i}]`,
              elem,
              itemSchema,
              errors,
              unknownKeys,
              suggestions,
            );
            if (errors.length >= 16) break;
          }
        }
        return;
      }

      const itemsList: unknown[] = Array.isArray(value)
        ? value
        : Array.from(value as unknown as ArrayLike<number>);
      for (let i = 0; i < itemsList.length; i += 1) {
        validateValueAgainstPropSchema(
          `${keyPath}[${i}]`,
          itemsList[i],
          itemSchema,
          errors,
          unknownKeys,
          suggestions,
        );
        if (errors.length >= 16) break;
      }
    }
  }
}

function damerauLevenshtein(a: string, b: string): number {
  const s = a.toLowerCase();
  const t = b.toLowerCase();
  const m = s.length;
  const n = t.length;
  if (m === 0) return n;
  if (n === 0) return m;
  const dp: number[][] = Array.from({ length: m + 1 }, () => new Array<number>(n + 1).fill(0));
  for (let i = 0; i <= m; i += 1) dp[i]![0] = i;
  for (let j = 0; j <= n; j += 1) dp[0]![j] = j;
  for (let i = 1; i <= m; i += 1) {
    for (let j = 1; j <= n; j += 1) {
      const cost = s[i - 1] === t[j - 1] ? 0 : 1;
      let best = Math.min(dp[i - 1]![j]! + 1, dp[i]![j - 1]! + 1, dp[i - 1]![j - 1]! + cost);
      if (i > 1 && j > 1 && s[i - 1] === t[j - 2] && s[i - 2] === t[j - 1]) {
        best = Math.min(best, dp[i - 2]![j - 2]! + cost);
      }
      dp[i]![j] = best;
    }
  }
  return dp[m]![n]!;
}

function suggestClosestKey(unknownKey: string, allowedKeys: string[]): string | undefined {
  let bestKey: string | undefined;
  let bestDist = Number.POSITIVE_INFINITY;
  for (const candidate of allowedKeys) {
    if (candidate.toLowerCase() === unknownKey.toLowerCase()) {
      return candidate;
    }
    const dist = damerauLevenshtein(unknownKey, candidate);
    if (dist < bestDist && dist <= Math.max(3, Math.floor(candidate.length / 2))) {
      bestDist = dist;
      bestKey = candidate;
    }
  }
  return bestKey;
}

interface ValidationOutcome {
  errors: string[];
  unknownKeys: string[];
  suggestions: Array<{ key: string; did_you_mean?: string }>;
}

function validateToolArguments(
  rawArgs: unknown,
  inputSchema: {
    required?: string[];
    properties?: Record<string, unknown>;
    additionalProperties?: boolean;
  },
): ValidationOutcome {
  const errors: string[] = [];
  const unknownKeys: string[] = [];
  const suggestions: Array<{ key: string; did_you_mean?: string }> = [];

  if (rawArgs === null || typeof rawArgs !== 'object' || Array.isArray(rawArgs)) {
    return { errors: ['Tool arguments must be a JSON object'], unknownKeys, suggestions };
  }
  const args = rawArgs as Record<string, unknown>;

  // OSI v2 Universal MCP Safety: Closed-schema unknown-argument rejection (`UNKNOWN_ARGUMENT` + `did_you_mean`)
  // Uses `Object.hasOwn` exclusively so prototype keys (`toString`, `constructor`) never bypass checks.
  if (inputSchema.additionalProperties === false) {
    const allowedKeys = Object.keys(inputSchema.properties ?? {});
    const allowedSet = new Set(allowedKeys);
    for (const key of Object.keys(args)) {
      if (!allowedSet.has(key)) {
        unknownKeys.push(key);
        const didYouMean = suggestClosestKey(key, allowedKeys);
        suggestions.push({ key, ...(didYouMean ? { did_you_mean: didYouMean } : {}) });
        errors.push(
          didYouMean
            ? `Unknown argument "${key}". Did you mean "${didYouMean}"?`
            : `Unknown argument "${key}" (allowed: ${allowedKeys.join(', ') || 'none'}).`,
        );
      }
    }
  }

  if (Array.isArray(inputSchema.required)) {
    for (const reqKey of inputSchema.required) {
      if (!Object.hasOwn(args, reqKey) || args[reqKey] === undefined || args[reqKey] === null) {
        errors.push(`Missing required argument "${reqKey}"`);
      }
    }
  }
  if (inputSchema.properties) {
    for (const [key, rawProp] of Object.entries(inputSchema.properties)) {
      if (Object.hasOwn(args, key) && args[key] !== undefined && rawProp && typeof rawProp === 'object') {
        validateValueAgainstPropSchema(
          key,
          args[key],
          rawProp as Record<string, unknown>,
          errors,
          unknownKeys,
          suggestions,
        );
      }
    }
  }
  return { errors, unknownKeys, suggestions };
}

export function validateStructuredOutputAgainstSchema(
  structuredContent: unknown,
  outputSchema: Record<string, unknown>,
): string[] {
  const errors: string[] = [];
  const unknownKeys: string[] = [];
  const suggestions: Array<{ key: string; did_you_mean?: string }> = [];
  validateValueAgainstPropSchema(
    'structuredContent',
    structuredContent,
    outputSchema,
    errors,
    unknownKeys,
    suggestions,
  );
  return errors;
}

export async function executeRegisteredTool(
  registry: Map<string, RegisteredTool>,
  toolName: string,
  rawArgs: Record<string, unknown>,
  runtime: ToolHandlerRuntime,
): Promise<McpToolCallResult> {
  const registered = registry.get(toolName);
  if (!registered) {
    runtime.audit.record({
      tool: toolName,
      args: rawArgs,
      privacyTier: runtime.policy.tier,
      pixelBlockEmitted: false,
      outcome: 'error',
    });
    return {
      isError: true,
      structuredContent: { error: 'TOOL_NOT_FOUND', executed: false, tool: toolName },
      content: [
        { type: 'text', text: JSON.stringify({ error: 'TOOL_NOT_FOUND', executed: false, tool: toolName }) },
      ],
    };
  }

  const validation = validateToolArguments(rawArgs, registered.descriptor.inputSchema);
  if (validation.errors.length > 0) {
    const sanitizedIssues = validation.errors.map((issue) =>
      sanitizeErrorMessage(issue, runtime.policy.scrubPhiMetadata),
    );
    const hasUnknown = validation.unknownKeys.length > 0;
    const primarySuggestion = validation.suggestions.find((s) => s.did_you_mean)?.did_you_mean;
    const message = sanitizeErrorMessage(
      `Invalid arguments for tool "${toolName}": ${sanitizedIssues.join('; ')}`,
      runtime.policy.scrubPhiMetadata,
    );
    runtime.audit.record({
      tool: toolName,
      args: rawArgs,
      privacyTier: runtime.policy.tier,
      pixelBlockEmitted: false,
      outcome: 'error',
    });
    const structuredContent: Record<string, unknown> = {
      error: hasUnknown ? 'UNKNOWN_ARGUMENT' : 'INVALID_TOOL_ARGUMENTS',
      code: hasUnknown ? 'UNKNOWN_ARGUMENT' : 'INVALID_TOOL_ARGUMENTS',
      executed: false,
      tool: toolName,
      message,
      issues: sanitizedIssues,
      ...(hasUnknown
        ? {
            unknownKeys: validation.unknownKeys,
            suggestions: validation.suggestions,
            ...(primarySuggestion ? { did_you_mean: primarySuggestion } : {}),
          }
        : {}),
    };
    return {
      isError: true,
      structuredContent,
      content: [{ type: 'text', text: JSON.stringify(structuredContent) }],
    };
  }

  try {
    const outcome = await registered.handler(rawArgs, runtime);
    const pixelEmitted = Boolean(outcome.pixelBlockEmitted);
    const auditOutcome =
      outcome.auditOutcome ?? (outcome.isError ? 'error' : 'ok');

    if (!outcome.isError) {
      const assetId =
        typeof outcome.structuredContent.assetId === 'string'
          ? outcome.structuredContent.assetId
          : typeof rawArgs.assetId === 'string'
            ? rawArgs.assetId
            : undefined;
      runtime.state.recordOperation(toolName, assetId);
    }

    runtime.audit.record({
      tool: toolName,
      args: rawArgs,
      imageSha256: outcome.imageSha256,
      privacyTier: runtime.policy.tier,
      pixelBlockEmitted: pixelEmitted,
      outcome: auditOutcome,
    });

    const content: McpContentBlock[] = [
      { type: 'text', text: JSON.stringify(outcome.structuredContent) },
      ...(outcome.extraContent ?? []),
    ];

    return {
      content,
      structuredContent: outcome.structuredContent,
      ...(outcome.isError ? { isError: true } : {}),
    };
  } catch (err) {
    const rawMessage = err instanceof Error ? err.message : String(err);
    const message = sanitizeErrorMessage(rawMessage, runtime.policy.scrubPhiMetadata);
    runtime.audit.record({
      tool: toolName,
      args: rawArgs,
      privacyTier: runtime.policy.tier,
      pixelBlockEmitted: false,
      outcome: 'error',
    });
    const code =
      err instanceof OsiHandoffError
        ? err.code
        : rawMessage.startsWith('MISSING_ASSET_ID:')
          ? 'MISSING_ASSET_ID'
          : rawMessage.startsWith('ASSET_NOT_FOUND:')
            ? 'ASSET_NOT_FOUND'
            : rawMessage.startsWith('FIGURE_NOT_FOUND:')
              ? 'FIGURE_NOT_FOUND'
              : rawMessage.startsWith('INVALID_LADDER:')
                ? 'INVALID_LADDER'
                : rawMessage.startsWith('INVALID_NORMALIZER_SIGNAL:')
                  ? 'INVALID_NORMALIZER_SIGNAL'
                  : rawMessage.startsWith('INVALID_REFERENCE_SIGNAL:')
                    ? 'INVALID_REFERENCE_SIGNAL'
                    : rawMessage.startsWith('INVALID_BACKGROUND_ROI:')
                      ? 'INVALID_BACKGROUND_ROI'
                      : rawMessage.startsWith('INVALID_BACKGROUND_RADIUS:')
                        ? 'INVALID_BACKGROUND_RADIUS'
                        : rawMessage.startsWith('INVALID_BAND_ROI:')
                          ? 'INVALID_BAND_ROI'
                          : rawMessage.startsWith('INVALID_SNR_THRESHOLD:')
                            ? 'INVALID_SNR_THRESHOLD'
                            : rawMessage.startsWith('INVALID_PIXEL_DATA:')
                              ? 'INVALID_PIXEL_DATA'
                              : rawMessage.startsWith('UNSUPPORTED_RECIPE_STEP:')
                                ? 'UNSUPPORTED_RECIPE_STEP'
                                : rawMessage.startsWith('SYMLINK_REFUSED:')
                                  ? 'SYMLINK_REFUSED'
                                  : rawMessage.startsWith('WORKSPACE_ROOT_REQUIRED:')
                                    ? 'WORKSPACE_ROOT_REQUIRED'
                                    : rawMessage.startsWith('WORKSPACE_BOUNDARY_VIOLATION:')
                                      ? 'WORKSPACE_BOUNDARY_VIOLATION'
                                      : rawMessage.startsWith('WSI_DOWNSAMPLE_REFUSED:')
                                        ? 'WSI_DOWNSAMPLE_REFUSED'
                                        : rawMessage.startsWith('PRIVACY_AIRGAP_EXTERNAL_URL_BLOCKED:')
                                          ? 'PRIVACY_AIRGAP_EXTERNAL_URL_BLOCKED'
                                          : rawMessage.startsWith('PRIVACY_PIXEL_REDACTED:')
                                            ? 'PRIVACY_PIXEL_REDACTED'
                                            : rawMessage.startsWith('HUMAN_APPROVAL_REQUIRED:')
                                              ? 'HUMAN_APPROVAL_REQUIRED'
                                              : rawMessage.startsWith('PILOT_WORKFLOW_NOT_FOUND:')
                                                ? 'PILOT_WORKFLOW_NOT_FOUND'
                                                : rawMessage.startsWith('PILOT_QC_REQUIRED_BEFORE_APPROVAL:')
                                                  ? 'PILOT_QC_REQUIRED_BEFORE_APPROVAL'
                                                  : rawMessage.startsWith('ZOD_VALIDATION_ERROR')
                                                    ? 'INVALID_TOOL_ARGUMENTS'
                                                    : 'TOOL_EXECUTION_ERROR';
    const structuredContent = {
      error: code,
      code,
      executed: false,
      tool: toolName,
      message,
    };
    return {
      isError: true,
      structuredContent,
      content: [{ type: 'text', text: JSON.stringify(structuredContent) }],
    };
  }
}
