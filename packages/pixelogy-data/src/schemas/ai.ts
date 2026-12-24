import { z } from 'zod';
import { RecipeStepSchema } from './recipe.js';

/**
 * AI-native privacy tiers, provider/subscription configurations, and
 * human-in-the-loop (HITL) Copilot proposal schemas.
 */

export const PrivacyTierSchema = z.enum([
  'open_local_default',
  'metrics_only_redaction',
  'airgapped_local_only',
]);
export type PrivacyTier = z.infer<typeof PrivacyTierSchema>;

export const AiEffortLevelSchema = z.enum([
  'default',
  'minimal',
  'low',
  'medium',
  'high',
  'xhigh',
  'max',
]);
export type AiEffortLevel = z.infer<typeof AiEffortLevelSchema>;

/**
 * Option-injection-safe AI model identifier regex:
 * must begin with an ASCII letter or digit and contain only [A-Za-z0-9._:/@-] (1..=128 chars).
 */
export const SAFE_AI_MODEL_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._:/@-]{0,127}$/;

export function isSafeAiModelId(model: string): boolean {
  return SAFE_AI_MODEL_ID_RE.test(model.trim());
}

function hasValidOptionalPort(parsed: URL, rawUrl: string): boolean {
  // Reject explicit ':0' (which URL() may normalize to '' or '0' depending on scheme)
  const authority = rawUrl.replace(/^[a-zA-Z][a-zA-Z0-9+.-]*:\/\//, '').split(/[/?#]/)[0] ?? '';
  const portMatch = authority.match(/:(\d+)$/);
  if (portMatch) {
    const portNum = Number(portMatch[1]);
    if (!Number.isInteger(portNum) || portNum < 1 || portNum > 65535) {
      return false;
    }
  }
  if (parsed.port !== '') {
    const portNum = Number(parsed.port);
    if (!Number.isInteger(portNum) || portNum < 1 || portNum > 65535) {
      return false;
    }
  }
  return true;
}

export function isLoopbackHttpUrl(url: string): boolean {
  try {
    const parsed = new URL(url);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return false;
    }
    if (!hasValidOptionalPort(parsed, url)) {
      return false;
    }
    const host = parsed.hostname.toLowerCase();
    return host === '127.0.0.1' || host === 'localhost' || host === '::1' || host === '[::1]';
  } catch {
    return false;
  }
}

export function isHttpsOrLoopbackHttpUrl(url: string): boolean {
  try {
    const parsed = new URL(url);
    if (!hasValidOptionalPort(parsed, url)) {
      return false;
    }
    if (parsed.protocol === 'https:') {
      return true;
    }
    if (parsed.protocol === 'http:') {
      const host = parsed.hostname.toLowerCase();
      return host === '127.0.0.1' || host === 'localhost' || host === '::1' || host === '[::1]';
    }
    return false;
  } catch {
    return false;
  }
}

const LoopbackHttpUrlSchema = z.string().refine(isLoopbackHttpUrl, {
  message: 'URL must be a loopback http(s) endpoint (127.0.0.1, localhost, [::1]) with port 1..=65535',
});

const HttpsOrLoopbackHttpUrlSchema = z.string().refine(isHttpsOrLoopbackHttpUrl, {
  message: 'URL must use https:// (or loopback http://) with port 1..=65535',
});

export const PrivacyPolicySchema = z
  .object({
    tier: PrivacyTierSchema.default('open_local_default'),
    telemetryEnabled: z.literal(false).default(false),
    scrubPhiMetadata: z.boolean().optional(),
    allowPixelBlocksToCloud: z.boolean().optional(),
    allowExternalHandoffUrls: z.boolean().optional(),
    localVisionEndpoint: LoopbackHttpUrlSchema.optional(),
    auditLogPath: z.string().optional(),
  })
  .superRefine((policy, ctx) => {
    if (policy.tier === 'metrics_only_redaction' && policy.allowPixelBlocksToCloud === true) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['allowPixelBlocksToCloud'],
        message: 'metrics_only_redaction cannot enable allowPixelBlocksToCloud',
      });
    }
    if (policy.tier === 'airgapped_local_only') {
      if (policy.allowPixelBlocksToCloud === true) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['allowPixelBlocksToCloud'],
          message: 'airgapped_local_only cannot enable allowPixelBlocksToCloud',
        });
      }
      if (policy.allowExternalHandoffUrls === true) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['allowExternalHandoffUrls'],
          message: 'airgapped_local_only cannot enable allowExternalHandoffUrls',
        });
      }
    }
  })
  .transform((policy) => ({
    ...policy,
    scrubPhiMetadata: policy.scrubPhiMetadata ?? policy.tier !== 'open_local_default',
    allowPixelBlocksToCloud: policy.allowPixelBlocksToCloud ?? policy.tier === 'open_local_default',
    allowExternalHandoffUrls: policy.allowExternalHandoffUrls ?? policy.tier !== 'airgapped_local_only',
  }));
export type PrivacyPolicy = z.infer<typeof PrivacyPolicySchema>;

/**
 * Supports all 4 user AI connection paths:
 * 1. Personal AI subscriptions via MCP host connectors (Claude Desktop/Code, Codex, Antigravity, ChatGPT Connectors)
 * 2. Local CLI subscription bridges (`claude`, `codex`, `gemini`)
 * 3. Direct provider APIs (`anthropic`, `openai`, `gemini`, `openrouter`)
 * 4. Local inference servers (`ollama`, `lm_studio`, `vllm`) — 100% air-gapped compatible
 */
export const AiProviderConfigSchema = z
  .discriminatedUnion('mode', [
    z.object({
      mode: z.literal('mcp_host_connector'),
      host: z.enum([
        'claude_code',
        'claude_desktop',
        'codex_cli',
        'antigravity',
        'chatgpt_connector',
        'generic_mcp',
      ]),
      transport: z.enum(['stdio', 'streamable_http']),
      endpointUrl: HttpsOrLoopbackHttpUrlSchema.optional(),
      privacyTier: PrivacyTierSchema.default('open_local_default'),
    }),
    z.object({
      mode: z.literal('cli_subscription_bridge'),
      cli: z.enum(['claude', 'codex', 'gemini', 'ollama']),
      binaryPath: z.string().min(1).optional(),
      model: z.string().min(1).optional(),
      effort: AiEffortLevelSchema.optional(),
      privacyTier: PrivacyTierSchema.default('open_local_default'),
    }),
    z.object({
      mode: z.literal('direct_api'),
      provider: z.enum(['anthropic', 'openai', 'gemini', 'openrouter']),
      model: z.string().min(1),
      effort: AiEffortLevelSchema.optional(),
      baseUrl: HttpsOrLoopbackHttpUrlSchema.optional(),
      apiKeyEnvVar: z.string().min(1).optional(),
      maxVisionDimPx: z.union([z.literal(512), z.literal(768), z.literal(1024)]).default(768),
      privacyTier: PrivacyTierSchema.default('metrics_only_redaction'),
    }),
    z.object({
      mode: z.literal('local_endpoint'),
      runtime: z.enum(['ollama', 'lm_studio', 'vllm']),
      baseUrl: LoopbackHttpUrlSchema.default('http://127.0.0.1:11434'),
      model: z.string().min(1),
      numCtx: z.number().int().min(4096).default(16384),
      visionCapable: z.boolean().default(true),
      privacyTier: PrivacyTierSchema.default('airgapped_local_only'),
    }),
  ])
  .superRefine((cfg, ctx) => {
    if (cfg.mode === 'direct_api' && cfg.privacyTier === 'airgapped_local_only') {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['privacyTier'],
        message: 'direct_api cannot use privacyTier="airgapped_local_only"; use local_endpoint instead',
      });
    }
  });
export type AiProviderConfig = z.infer<typeof AiProviderConfigSchema>;

export const ProposalGeometrySchema = z.discriminatedUnion('shape', [
  z.object({
    shape: z.literal('rect'),
    label: z.string().min(1),
    xPx: z.number(),
    yPx: z.number(),
    widthPx: z.number().positive(),
    heightPx: z.number().positive(),
  }),
  z.object({
    shape: z.literal('polygon'),
    label: z.string().min(1),
    pointsPx: z.array(z.tuple([z.number(), z.number()])).min(3),
  }),
  z.object({
    shape: z.literal('polyline'),
    label: z.string().min(1),
    pointsPx: z.array(z.tuple([z.number(), z.number()])).min(2),
  }),
  z.object({
    shape: z.literal('lane_spine'),
    laneIndex: z.number().int().positive(),
    label: z.string().min(1),
    widthPx: z.number().positive(),
    spinePointsPx: z.array(z.tuple([z.number(), z.number()])).min(2),
  }),
]);
export type ProposalGeometry = z.infer<typeof ProposalGeometrySchema>;

export const AiCopilotProposalStatusSchema = z.enum([
  'proposed',
  'accepted',
  'accepted_with_edits',
  'rejected',
]);
export type AiCopilotProposalStatus = z.infer<typeof AiCopilotProposalStatusSchema>;

export const AiCopilotProposalSchema = z
  .object({
    proposalId: z.string().min(1),
    status: AiCopilotProposalStatusSchema.default('proposed'),
    targetAssetId: z.string().min(1),
    targetDomain: z.enum(['overlay', 'blot_lanes', 'segmentation_mask', 'roi', 'recipe_step']),
    actor: z.object({
      agentId: z.string().min(1),
      model: z.string().min(1).optional(),
      toolCallId: z.string().min(1).optional(),
    }),
    summary: z.string().min(1),
    rationale: z.string().min(1),
    confidence: z.number().min(0).max(1).optional(),
    geometries: z.array(ProposalGeometrySchema).default([]),
    proposedRecipeStep: RecipeStepSchema.optional(),
    visionTokensUsed: z.number().int().nonnegative().default(0),
    createdAt: z.string().datetime({ offset: true }),
    reviewedAt: z.string().datetime({ offset: true }).optional(),
    reviewedBy: z.string().optional(),
    humanEditNote: z.string().optional(),
  })
  .superRefine((proposal, ctx) => {
    if (proposal.status !== 'proposed') {
      if (!proposal.reviewedAt) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['reviewedAt'],
          message: `Proposal in status "${proposal.status}" requires reviewedAt timestamp`,
        });
      }
      if (!proposal.reviewedBy || proposal.reviewedBy.trim().length === 0) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['reviewedBy'],
          message: `Proposal in status "${proposal.status}" requires non-empty reviewedBy`,
        });
      }
    }
    if (
      proposal.proposedRecipeStep &&
      (proposal.proposedRecipeStep.op === 'overlay.accept' ||
        proposal.proposedRecipeStep.op === 'overlay.reject')
    ) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['proposedRecipeStep', 'op'],
        message: `AI proposal cannot propose "${proposal.proposedRecipeStep.op}"; overlay review transitions require human GUI sign-off`,
      });
    }
  });
export type AiCopilotProposal = z.infer<typeof AiCopilotProposalSchema>;

export const McpAuditEntrySchema = z.object({
  timestamp: z.string().datetime({ offset: true }),
  tool: z.string().min(1),
  argsHash: z.string().min(1),
  imageSha256: z.string().regex(/^[0-9a-fA-F]{64}$/).optional(),
  privacyTier: PrivacyTierSchema,
  pixelBlockEmitted: z.boolean(),
  outcome: z.enum(['ok', 'privacy_pixel_redacted', 'error']),
});
export type McpAuditEntry = z.infer<typeof McpAuditEntrySchema>;

/**
 * Server-side privacy guard helper: determines whether an MCP `type: "image"` block
 * may be emitted to the given provider under the active privacy tier.
 */
export function isPixelEgressAllowed(tier: PrivacyTier, provider: AiProviderConfig): boolean {
  if (tier === 'open_local_default') {
    return true;
  }
  // Both metrics_only_redaction and airgapped_local_only strictly require a
  // vision-capable local_endpoint verified to target loopback only.
  return (
    provider.mode === 'local_endpoint' &&
    provider.visionCapable === true &&
    isLoopbackHttpUrl(provider.baseUrl)
  );
}
