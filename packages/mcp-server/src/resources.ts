import type { PrivacyPolicy } from '@pixelogy/data';
import type { McpAuditLogger } from './audit.js';
import {
  FIXTURE_CATALOG,
  PixelogyMcpState,
  computeChannelHistogram,
} from './engine.js';
import { renderAnnotatedPreviewPng } from './png.js';
import {
  PRIVACY_PIXEL_REDACTED,
  evaluatePixelEgress,
  redactFilePath,
  sanitizePrivacyPolicyForOutput,
  scrubImageMetadataAllowlist,
  scrubJsonValue,
} from './privacy.js';
import type {
  McpResourceDescriptor,
  McpResourceReadContent,
  McpResourceTemplateDescriptor,
  ToolExecutionContext,
} from './types.js';

export const STATIC_BIOIMG_RESOURCES: McpResourceDescriptor[] = [
  {
    uri: 'bioimg://workspace/active',
    name: 'Active Workspace State',
    description:
      'Active Pixelogy document summary, loaded raw assets, locked display groups, proposed overlays, and privacy policy.',
    mimeType: 'application/json',
  },
  {
    uri: 'bioimg://privacy/policy',
    name: 'Active Privacy Policy',
    description: 'Effective server-enforced 3-tier privacy policy.',
    mimeType: 'application/json',
  },
  {
    uri: 'bioimg://fixtures/catalog',
    name: 'Synthetic Fixtures Catalog',
    description: 'Catalog of all 5 deterministic procedural bio-imaging starter fixtures.',
    mimeType: 'application/json',
  },
];

export const BIOIMG_RESOURCE_TEMPLATES: McpResourceTemplateDescriptor[] = [
  {
    uriTemplate: 'bioimg://image/{imageId}/metadata',
    name: 'Image Calibration & Scrubbed Metadata',
    description: 'OME calibration, bit depth, SHA-256 hash, and PHI-scrubbed metadata.',
    mimeType: 'application/json',
  },
  {
    uriTemplate: 'bioimg://image/{imageId}/histogram/{channel}',
    name: 'Channel Raw Intensity Histogram',
    description: '256-bin raw sensor intensity histogram and saturation fraction.',
    mimeType: 'application/json',
  },
  {
    uriTemplate: 'bioimg://image/{imageId}/preview/{channel}/{maxDim}',
    name: 'Token-Budgeted Annotated PNG Preview',
    description:
      'Downsampled calibrated PNG preview (gated by 3-tier privacy policy; blocked under metrics_only_redaction).',
    mimeType: 'image/png',
  },
  {
    uriTemplate: 'bioimg://recipe/{recipeId}',
    name: 'Canonical RecipeV1 JSON',
    description: 'Saved deterministic RecipeV1 JSON pipeline.',
    mimeType: 'application/json',
  },
  {
    uriTemplate: 'bioimg://audit/{runId}/report',
    name: 'Reviewer #2 Audit Report',
    description: 'Full 11-rule publication integrity ledger for an audit run.',
    mimeType: 'application/json',
  },
  {
    uriTemplate: 'bioimg://table/{tableId}/summary',
    name: 'Quantitative Measurement Table Summary',
    description: 'Replicate-grouped summary statistics or quantified band/cell table.',
    mimeType: 'application/json',
  },
];

export function readBioimgResource(
  uri: string,
  deps: {
    state: PixelogyMcpState;
    policy: PrivacyPolicy;
    ctx: ToolExecutionContext;
    audit: McpAuditLogger;
  },
): McpResourceReadContent[] {
  const { state, policy, ctx, audit } = deps;

  if (uri === 'bioimg://workspace/active') {
    const ws = scrubJsonValue(state.buildWorkspaceSnapshot(policy), policy.scrubPhiMetadata);
    audit.record({
      tool: 'resources/read:workspace/active',
      args: { uri },
      privacyTier: policy.tier,
      pixelBlockEmitted: false,
      outcome: 'ok',
    });
    return [{ uri, mimeType: 'application/json', text: JSON.stringify(ws, null, 2) }];
  }

  if (uri === 'bioimg://privacy/policy') {
    const safePolicy = scrubJsonValue(
      sanitizePrivacyPolicyForOutput(policy),
      policy.scrubPhiMetadata,
    );
    audit.record({
      tool: 'resources/read:privacy/policy',
      args: { uri },
      privacyTier: policy.tier,
      pixelBlockEmitted: false,
      outcome: 'ok',
    });
    return [{ uri, mimeType: 'application/json', text: JSON.stringify(safePolicy, null, 2) }];
  }

  if (uri === 'bioimg://fixtures/catalog') {
    const safeCatalog = scrubJsonValue(FIXTURE_CATALOG, policy.scrubPhiMetadata);
    audit.record({
      tool: 'resources/read:fixtures/catalog',
      args: { uri },
      privacyTier: policy.tier,
      pixelBlockEmitted: false,
      outcome: 'ok',
    });
    return [{ uri, mimeType: 'application/json', text: JSON.stringify(safeCatalog, null, 2) }];
  }

  // bioimg://image/{imageId}/metadata
  const metaMatch = /^bioimg:\/\/image\/([^/]+)\/metadata$/.exec(uri);
  if (metaMatch?.[1]) {
    const asset = state.getAsset(decodeURIComponent(metaMatch[1]));
    const payload = scrubJsonValue(
      {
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
        detectorCeiling: asset.detectorCeiling,
        um_per_px: asset.pixelSizeUm,
        pixelSizeUm: asset.pixelSizeUm,
        calibrationSource: asset.calibrationSource,
        channels: asset.channels,
        metadata: scrubImageMetadataAllowlist(asset.metadata, policy.scrubPhiMetadata),
      },
      policy.scrubPhiMetadata,
    );
    audit.record({
      tool: 'resources/read:image/metadata',
      args: { uri },
      imageSha256: asset.sha256,
      privacyTier: policy.tier,
      pixelBlockEmitted: false,
      outcome: 'ok',
    });
    return [{ uri, mimeType: 'application/json', text: JSON.stringify(payload, null, 2) }];
  }

  // bioimg://image/{imageId}/histogram/{channel}
  const histMatch = /^bioimg:\/\/image\/([^/]+)\/histogram\/(\d+)$/.exec(uri);
  if (histMatch?.[1] && histMatch[2]) {
    const asset = state.getAsset(decodeURIComponent(histMatch[1]));
    const ch = Number.parseInt(histMatch[2], 10);
    const hist = scrubJsonValue(computeChannelHistogram(asset, ch), policy.scrubPhiMetadata);
    audit.record({
      tool: 'resources/read:image/histogram',
      args: { uri },
      imageSha256: asset.sha256,
      privacyTier: policy.tier,
      pixelBlockEmitted: false,
      outcome: 'ok',
    });
    return [{ uri, mimeType: 'application/json', text: JSON.stringify(hist, null, 2) }];
  }

  // bioimg://image/{imageId}/preview/{channel}/{maxDim}
  const prevMatch = /^bioimg:\/\/image\/([^/]+)\/preview\/(\d+)\/(\d+)$/.exec(uri);
  if (prevMatch?.[1] && prevMatch[2] && prevMatch[3]) {
    const asset = state.getAsset(decodeURIComponent(prevMatch[1]));
    const ch = Number.parseInt(prevMatch[2], 10);
    const reqDim = Number.parseInt(prevMatch[3], 10);
    const decision = evaluatePixelEgress(policy, {
      isLocalLoopbackVisionCaller: ctx.isLocalLoopbackVisionCaller,
      assetSha256: asset.sha256,
      approvedThumbnailSha256: ctx.approvedThumbnailSha256,
      requestedMaxDim: reqDim,
    });
    if (!decision.allowed) {
      audit.record({
        tool: 'resources/read:image/preview',
        args: { uri },
        imageSha256: asset.sha256,
        privacyTier: policy.tier,
        pixelBlockEmitted: false,
        outcome: 'privacy_pixel_redacted',
      });
      throw new Error(`${PRIVACY_PIXEL_REDACTED}: ${decision.reason}`);
    }
    const maxDim: 512 | 768 | 1024 = reqDim >= 1024 ? 1024 : reqDim >= 768 ? 768 : 512;
    const rendered = renderAnnotatedPreviewPng({
      width: asset.width,
      height: asset.height,
      pixels: asset.planes[Math.min(asset.planes.length - 1, Math.max(0, ch))]!,
      detectorCeiling: asset.detectorCeiling,
      maxDim,
      lut: state.activeLut,
      hiloEnabled: state.hiloEnabled,
      cvdMode: state.cvdMode,
      pixelSizeUm: asset.pixelSizeUm,
    });
    audit.record({
      tool: 'resources/read:image/preview',
      args: { uri },
      imageSha256: asset.sha256,
      privacyTier: policy.tier,
      pixelBlockEmitted: true,
      outcome: 'ok',
    });
    return [{ uri, mimeType: 'image/png', blob: rendered.base64 }];
  }

  // bioimg://recipe/{recipeId}
  const rcpMatch = /^bioimg:\/\/recipe\/([^/]+)$/.exec(uri);
  if (rcpMatch?.[1]) {
    const recipe = state.recipes.get(decodeURIComponent(rcpMatch[1]));
    if (!recipe) {
      throw new Error(`Recipe "${rcpMatch[1]}" not found.`);
    }
    const safeRecipe = scrubJsonValue(recipe, policy.scrubPhiMetadata);
    audit.record({
      tool: 'resources/read:recipe',
      args: { uri },
      privacyTier: policy.tier,
      pixelBlockEmitted: false,
      outcome: 'ok',
    });
    return [{ uri, mimeType: 'application/json', text: JSON.stringify(safeRecipe, null, 2) }];
  }

  // bioimg://audit/{runId}/report
  const auditMatch = /^bioimg:\/\/audit\/([^/]+)\/report$/.exec(uri);
  if (auditMatch?.[1]) {
    const report = state.auditReports.get(decodeURIComponent(auditMatch[1]));
    if (!report) {
      throw new Error(`Audit run "${auditMatch[1]}" not found.`);
    }
    const safeReport = scrubJsonValue(report, policy.scrubPhiMetadata);
    audit.record({
      tool: 'resources/read:audit/report',
      args: { uri },
      privacyTier: policy.tier,
      pixelBlockEmitted: false,
      outcome: 'ok',
    });
    return [{ uri, mimeType: 'application/json', text: JSON.stringify(safeReport, null, 2) }];
  }

  // bioimg://table/{tableId}/summary
  const tblMatch = /^bioimg:\/\/table\/([^/]+)\/summary$/.exec(uri);
  if (tblMatch?.[1]) {
    const tbl = state.tables.get(decodeURIComponent(tblMatch[1]));
    if (!tbl) {
      throw new Error(`Table "${tblMatch[1]}" not found.`);
    }
    const safeTbl = scrubJsonValue(tbl, policy.scrubPhiMetadata);
    audit.record({
      tool: 'resources/read:table/summary',
      args: { uri },
      privacyTier: policy.tier,
      pixelBlockEmitted: false,
      outcome: 'ok',
    });
    return [{ uri, mimeType: 'application/json', text: JSON.stringify(safeTbl, null, 2) }];
  }

  throw new Error(`Unknown bioimg:// resource URI "${uri}".`);
}
