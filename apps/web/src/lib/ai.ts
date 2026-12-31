import type { AiEffortLevel, AiProviderConfig, PrivacyTier } from '@pixelogy/data'
import {
  CLI_EFFORT_OPTIONS,
  DIRECT_API_EFFORT_OPTIONS,
  PixelogyAiClient,
  buildAnalysisCoachPrompt,
  buildAnnotatedPreviewMeta,
  buildDiagnoseImagePrompt,
  buildDraftMethodsPrompt,
  buildExplainRoiPrompt,
  buildNlRecipePrompt,
  buildResolveFindingPrompt,
  enforcePrivacyShield,
  isLoopbackUrl,
  isSafeAiModelId,
  normalizeEffortForOptions,
  parseCopilotTurnResponse,
  probeLocalModels,
  probePersonalCliBridge,
  sanitizeCopilotContext,
  scrubPhiMetadata,
  type AnnotatedPreviewMeta,
  type CopilotAuditFindingSummary,
  type CopilotContextPack,
  type CopilotDraftMethodsOptions,
  type CopilotPromptBundle,
  type CopilotProposedAction,
  type CopilotTurnResponseV1,
  type CopilotWorkflowMode,
  type FetchLike,
  type PersonalCliBridgeStatus,
} from '@pixelogy/core'
import { invokeRunPersonalAiCli, isTauriDesktop } from './desktop-bridge'
import { lightBackground, modes, type Dataset, type Privacy, type Stage } from './model'
import { mergedMeasures } from './results'
import type { quantify } from './measure'
import type { Session } from '../studio'

export {
  buildAnalysisCoachPrompt,
  buildDiagnoseImagePrompt,
  buildDraftMethodsPrompt,
  buildExplainRoiPrompt,
  buildNlRecipePrompt,
  buildResolveFindingPrompt,
  parseCopilotTurnResponse,
  type CopilotAuditFindingSummary,
  type CopilotContextPack,
  type CopilotDraftMethodsOptions,
  type CopilotPromptBundle,
  type CopilotProposedAction,
  type CopilotTurnResponseV1,
  type CopilotWorkflowMode,
}

export const local: Record<string, string> = {
  Ollama: isTauriDesktop() ? 'http://127.0.0.1:11434' : 'http://localhost:11434',
  'LM Studio': 'http://localhost:1234',
  vLLM: 'http://localhost:8000',
}

export const cloud: Record<string, string> = {
  Anthropic: 'https://api.anthropic.com/v1/messages',
  OpenAI: 'https://api.openai.com/v1/chat/completions',
  'Google Gemini': 'https://generativelanguage.googleapis.com',
  OpenRouter: 'https://openrouter.ai/api/v1/chat/completions',
}

export const personalClis: Record<string, 'claude' | 'codex' | 'gemini'> = {
  'Claude CLI (Sub)': 'claude',
  'Codex CLI (Sub)': 'codex',
  'Gemini CLI (Sub)': 'gemini',
}

export function cliToolLabel(cli: 'claude' | 'codex' | 'gemini') {
  return cli === 'claude' ? 'Claude CLI (Sub)' : cli === 'codex' ? 'Codex CLI (Sub)' : 'Gemini CLI (Sub)'
}

export function toPrivacyTier(privacy: Privacy): PrivacyTier {
  if (privacy === 'Air-gapped') return 'airgapped_local_only'
  if (privacy === 'Metrics only') return 'metrics_only_redaction'
  return 'open_local_default'
}

export function activeProvider(name: string, privacy: Privacy) {
  if (privacy === 'Air-gapped' && (Object.hasOwn(cloud, name) || Object.hasOwn(personalClis, name))) {
    return 'Guided'
  }
  return name
}

function browserFetchWithSignal(signal: AbortSignal): FetchLike {
  return (input, init) =>
    fetch(input, {
      ...init,
      signal,
      redirect: 'error',
      credentials: 'omit',
      referrerPolicy: 'no-referrer',
    })
}

export async function probe(name: string, signal: AbortSignal): Promise<string[]> {
  const runtime = name === 'Ollama' ? 'ollama' : name === 'LM Studio' ? 'lm_studio' : 'vllm'
  const result = await probeLocalModels({
    runtime,
    baseUrl: local[name],
    fetchImpl: browserFetchWithSignal(signal),
  })
  if (!result.reachable) {
    throw Error(result.error || 'Server unavailable')
  }
  const vision = /qwen2\.5-vl|qwen2\.5vl|qwen3-vl|gemma3|gemma-3|llama3\.2-vision/i
  return result.models.map((m) => m.name).sort((a, b) => Number(vision.test(b)) - Number(vision.test(a)))
}

export async function probeCliBridge(token: string, signal: AbortSignal): Promise<PersonalCliBridgeStatus> {
  return probePersonalCliBridge({
    bridgeBaseUrl: 'http://127.0.0.1:47851',
    bearerToken: token || undefined,
    fetchImpl: browserFetchWithSignal(signal),
  })
}

export function previewBudgetMeta(
  d: Dataset,
  s: Stage,
  ch: number,
  saturatedFraction: number,
): AnnotatedPreviewMeta {
  const cfg = s.channels[ch] ?? s.channels[0]
  const rawBit = Number.isFinite(d.ceiling) ? Math.round(Math.log2(d.ceiling + 1)) : 32
  const bitDepth: 8 | 12 | 14 | 16 | 32 =
    rawBit <= 8 ? 8 : rawBit <= 12 ? 12 : rawBit <= 14 ? 14 : rawBit <= 16 ? 16 : 32
  return buildAnnotatedPreviewMeta({
    rawWidthPx: d.width,
    rawHeightPx: d.height,
    maxDimPx: 512,
    bitDepth,
    displayMinAdu: cfg.min,
    displayMaxAdu: cfg.max,
    lutName: cfg.lut,
    saturatedFraction,
    physicalSizeUmPerPx: d.pixelSize,
    channelName: d.names[ch],
  })
}

export function buildSessionCopilotContext(
  v: Session,
  q: ReturnType<typeof quantify>,
  auditRules: [string, string, string][],
  journalPreset = 'nature',
): CopilotContextPack {
  const { d, s, ch, wasmSnap } = v
  const cfg = s.channels[ch] ?? s.channels[0]
  const hist = wasmSnap?.histogram
  const sat = wasmSnap?.saturation
  const declaredBit = Number.isFinite(d.ceiling) ? Math.round(Math.log2(d.ceiling + 1)) : 32
  const privacyTier = toPrivacyTier(v.u.privacy)
  const isLight = lightBackground(d, s.z, s.polarity, ch)
  const quant: NonNullable<CopilotContextPack['quantSnapshot']> = {}
  const measures = mergedMeasures(v, q, true)

  if (d.mode === modes[0]) {
    quant.blot = {
      ...measures,
      polarity: s.polarity,
      background: s.background,
      normalizer: d.fixture === 0 ? s.norm : 'unassigned',
      lanesDetected: wasmSnap?.blot?.lane_count ?? s.rois.filter((r) => r.kind === 'Lane').length,
    }
  } else if (d.mode === modes[1]) {
    quant.fluorescence = {
      ...measures,
      pair: d.names.length >= 2 ? `C${s.channelA + 1} × C${s.channelB + 1}` : undefined,
      roiPixels: wasmSnap?.colocalization?.roi_pixel_count,
      scopedToRoi: Boolean(v.scope),
      costesStatus: wasmSnap?.colocalization?.costes_status,
      punctaCount: wasmSnap?.punctaCount,
    }
  } else if (d.mode === modes[2]) {
    quant.spatial = {
      ...measures,
      nuclearChannel: `C${s.nuclear + 1}`,
      thresholdMethod: s.segmentation,
      cellTableCount: wasmSnap?.cellTable?.length,
      ripleyAuc: wasmSnap?.ripley?.auc_l_centered,
    }
  } else if (d.mode === modes[3]) {
    quant.histology = {
      ...measures,
      stain: s.stain,
      scoring: s.scoring,
      allredScore: measures.Allred ? wasmSnap?.histology?.report.allred_score : undefined,
      tissueFraction: wasmSnap?.histology?.report.tissue_fraction,
    }
  } else {
    quant.assay = {
      ...measures,
      layout: s.layout,
      spheroid: s.spheroid,
      rimPct: s.rim,
      woundVelocityUmPerH:
        d.wound?.pixelSize && (d.fixtureId || s.dtHours)
          ? wasmSnap?.wound?.front_velocity_um_per_h
          : undefined,
      woundR2: wasmSnap?.wound?.linear_fit_r_squared,
    }
  }

  const findings: CopilotAuditFindingSummary[] = auditRules.map(([title, status, message], idx) => ({
    ruleId: `INT-${String(idx + 1).padStart(3, '0')}`,
    severity: status === 'error' ? 'error' : status === 'warn' ? 'warning' : 'pass',
    title,
    message,
  }))

  const roiMeanValues = q.rows.map((r) => r.mean).filter(Number.isFinite)
  const globalRoiMean = roiMeanValues.length
    ? roiMeanValues.reduce((a, b) => a + b, 0) / roiMeanValues.length
    : NaN
  const globalRoiSd =
    roiMeanValues.length > 1
      ? Math.sqrt(
          roiMeanValues.reduce((a, b) => a + (b - globalRoiMean) ** 2, 0) / (roiMeanValues.length - 1),
        )
      : NaN

  const context: CopilotContextPack = {
    modality: d.mode,
    journalPreset,
    asset: {
      assetId: d.fixtureId ?? 'active_asset',
      filename: undefined,
      dimensions: {
        x: d.width,
        y: d.height,
        z: d.planes.length,
        c: d.names.length,
        t: d.timepoints?.length ?? 1,
      },
      declaredBitDepth: declaredBit,
      detectorCeiling: Number.isFinite(d.ceiling) ? d.ceiling : undefined,
      pixelSizeUm: d.pixelSize ?? null,
      sha256: d.sha256,
      activeChannel: `C${ch + 1}`,
      activeChannelIndex: ch,
      activeZ: s.z + 1,
      projection: s.projection,
      displayOnly: {
        min: cfg.min,
        max: cfg.max,
        gamma: cfg.gamma,
        lut: cfg.lut,
        invert: cfg.lut.toLowerCase().includes('invert'),
        hiloEnabled: s.hilo,
      },
    },
    histogram: {
      min: hist?.min ?? q.summary.low,
      max: hist?.max ?? q.summary.high,
      mean: hist?.mean ?? (q.summary.count ? q.summary.sum / q.summary.count : 0),
      std: hist?.std_dev,
      p01: hist?.p01,
      p05: hist?.p05,
      p50: hist?.median,
      p95: hist?.p95,
      p99: hist?.p99,
      p999: hist?.p99_9,
      saturatedPixelCount: sat?.saturated_pixel_count ?? q.summary.clipped,
      saturatedFraction: sat?.saturated_fraction ?? q.summary.frac,
      polarityHint: isLight ? 'dark_on_light' : 'bright_on_dark',
    },
    quantSnapshot: quant,
    rois: s.rois.map((r, idx) => {
      const row = q.rows[idx]
      const zScore =
        row && Number.isFinite(globalRoiSd) && globalRoiSd > 0
          ? Number(((row.mean - globalRoiMean) / globalRoiSd).toFixed(2))
          : undefined
      return {
        id: `roi_${idx + 1}`,
        kind: r.kind,
        label: `${r.kind} ${idx + 1}`,
        x: r.x,
        y: r.y,
        w: r.w,
        h: r.h,
        mean: row?.mean,
        sd: row?.sd,
        pixels: row?.n,
        background: r.background,
        correctedIntDen: row?.corrected,
        peak: row?.peak ?? 0,
        sum: row?.sum,
        isSaturated: Number.isFinite(d.ceiling) && (row?.peak ?? 0) >= d.ceiling,
        zScore,
      }
    }),
    selectedRoiIndex: v.selected >= 0 ? v.selected : undefined,
    audit: {
      journalPreset,
      passed: !findings.some((f) => f.severity === 'error'),
      errors: findings.filter((f) => f.severity === 'error').length,
      warnings: findings.filter((f) => f.severity === 'warning').length,
      findings,
    },
    recipeSteps: v.recipe().steps.map((st) => ({
      stepId: st.stepId,
      op: st.op,
      params: st.stepId === 'analysis' || st.stepId === 'qc' || st.stepId === 'bg' ? st.params : {},
    })),
  }

  return sanitizeCopilotContext(context, privacyTier)
}

function buildProviderConfig(
  provider: string,
  model: string,
  privacyTier: PrivacyTier,
  effort?: AiEffortLevel,
): AiProviderConfig {
  const trimmedModel = model.trim()
  if (Object.hasOwn(personalClis, provider)) {
    const cli = personalClis[provider]!
    const normalizedEffort = normalizeEffortForOptions(CLI_EFFORT_OPTIONS[cli], effort)
    return {
      mode: 'cli_subscription_bridge',
      cli,
      model: trimmedModel || undefined,
      effort: normalizedEffort !== 'default' ? normalizedEffort : undefined,
      privacyTier,
    }
  }
  if (Object.hasOwn(local, provider)) {
    return {
      mode: 'local_endpoint',
      runtime: provider === 'Ollama' ? 'ollama' : provider === 'vLLM' ? 'vllm' : 'lm_studio',
      baseUrl: local[provider]!,
      model: trimmedModel,
      numCtx: 16384,
      visionCapable: true,
      privacyTier,
    }
  }
  const directProvider =
    provider === 'Anthropic'
      ? 'anthropic'
      : provider === 'OpenAI'
        ? 'openai'
        : provider === 'Google Gemini'
          ? 'gemini'
          : 'openrouter'
  const normalizedEffort = normalizeEffortForOptions(DIRECT_API_EFFORT_OPTIONS[directProvider], effort)
  return {
    mode: 'direct_api',
    provider: directProvider,
    model: trimmedModel,
    effort: normalizedEffort !== 'default' ? normalizedEffort : undefined,
    baseUrl: undefined,
    maxVisionDimPx: 512,
    privacyTier,
  }
}

export function isLoopbackOllamaProvider(provider: string, baseUrl = local[provider]): boolean {
  return provider === 'Ollama' && Boolean(baseUrl) && isLoopbackUrl(baseUrl!)
}

const KNOWN_POSIX_ROOT_DIR =
  '(?:Users|home|var|tmp|private|Volumes|opt|etc|mnt|media|srv|run|root|scratch|gpfs|nfs|lustre|data|work|projects|storage|shared|groups|Library|Applications|System|proc|sys|dev|usr|bin|sbin|lib|lib64)'

const PATH_FILE_EXT =
  '\\.(?:ome\\.tiff?|nii\\.gz|tif|tiff|png|jpe?g|bmp|gif|webp|svs|ndpi|mrxs|scn|bif|vms|vmu|czi|lif|nd2|oir|ims|lsm|stk|dv|mrc|map|rec|dm[34]|dcm|dicom|nii|nrrd|mha|mhd|zarr|h5|hdf5|mat|npy|npz|csv|tsv|txt|json|xml|pzfx|fcs|pdf|svg|md|log)'

// Quoted local/network paths (preserving surrounding quotes while redacting embedded spaces).
const QUOTED_LOCAL_PATH_RE = new RegExp(
  `(["'])(?:file:\\/\\/[^"'\\r\\n]+|~[\\\\/][^"'\\r\\n]+|[a-z]:[\\\\/][^"'\\r\\n]+|\\\\\\\\[a-z0-9_.-]+[\\\\/][^"'\\r\\n]+|\\/${KNOWN_POSIX_ROOT_DIR}(?:\\/[^"'\\r\\n]*)?|\\/[a-z0-9_.-]{2,}\\/[a-z0-9_. -]*${PATH_FILE_EXT})\\1`,
  'gi',
)

// Unquoted local/network paths:
// - Never matches single-slash scientific unit denominators such as "(/µm)", "(/mm²)", "ΔF /F0", "1 / 2"
//   or parenthesized compound units such as "(/s/cm²/sr)".
// - Allows space-separated path segments only when followed by another path separator or a known file extension.
const UNQUOTED_SPACE_CONTINUATION = `(?:[ \\t]+[A-Za-z0-9_.-]+(?:[\\\\/][^\\s"'<>|;\`)\\],]+)+|[ \\t]+[A-Za-z0-9_.-]+${PATH_FILE_EXT}\\b)*`
const UNQUOTED_LOCAL_PATH_RE = new RegExp(
  `(?<![\\w/\\\\])(?:` +
    `file:\\/\\/[^\\s"'<>|;\`)\\],]+${UNQUOTED_SPACE_CONTINUATION}` +
    `|~[\\\\/][^\\s"'<>|;\`)\\],]+${UNQUOTED_SPACE_CONTINUATION}` +
    `|[a-z]:[\\\\/][^\\s"'<>|;\`)\\],]+${UNQUOTED_SPACE_CONTINUATION}` +
    `|\\\\\\\\[a-z0-9_.-]+[\\\\/][^\\s"'<>|;\`)\\],]+${UNQUOTED_SPACE_CONTINUATION}` +
    `|\\/${KNOWN_POSIX_ROOT_DIR}\\/[^\\s"'<>|;\`)\\],]+${UNQUOTED_SPACE_CONTINUATION}` +
    `|(?<!\\()\\/[A-Za-z0-9_.-]{2,}\\/[A-Za-z0-9_.-]+(?:\\/[^\\s"'<>|;\`)\\],]+)*${UNQUOTED_SPACE_CONTINUATION}` +
    `|\\/[A-Za-z0-9_.-]{2,}(?:\\/[^\\s"'<>|;\`)\\],]+)+${PATH_FILE_EXT}\\b` +
    `)`,
  'gi',
)

// Treat prior turns exactly like the new prompt. Redact whole path values,
// including basenames and embedded spaces, and labeled clinical identifiers,
// while preserving scientific units ("(/µm)", "ΔF /F0") and skipping redaction
// when targeting a local loopback Ollama runtime.
export function scrubPrompt(
  text: string,
  options?: { provider?: string; baseUrl?: string },
): string {
  if (options?.provider && isLoopbackOllamaProvider(options.provider, options.baseUrl)) {
    return text
  }
  const field =
    /\b(?:patient|subject|participant|medical[ _-]*record|birth|date[ _-]*of[ _-]*birth|dob|mrn|ssn|operator|acquisition[ _-]*date|institution|hospital|physician|clinician|accession)(?:[ _-]*(?:name|id|date|no|number))?["']?(?:\s*[:=#_-]\s*|\s+)["']?[^\r\n;"<>|`]+/gi
  const identifier =
    /\b(?:mrn|ssn|dob|patient|subject)\d[\w-]*\b|\b\d{3}-\d{2}-\d{4}\b|[\w.+-]+@[\w.-]+\.[a-z]{2,}/gi
  return text
    .replace(QUOTED_LOCAL_PATH_RE, '$1[REDACTED_PATH]$1')
    .replace(UNQUOTED_LOCAL_PATH_RE, '[REDACTED_PATH]')
    .replace(field, '[REDACTED_PHI]')
    .replace(identifier, '[REDACTED_PHI]')
}

export async function chat(
  provider: string,
  model: string,
  privacy: Privacy,
  prompt: string,
  png: string | undefined,
  signal: AbortSignal,
  metadataContext?: Record<string, unknown>,
  options?: { systemPrompt?: string; maxTokens?: number; effort?: AiEffortLevel; requestId?: string },
) {
  const privacyTier = toPrivacyTier(privacy)
  const isLocal = Object.hasOwn(local, provider)
  const isCli = Object.hasOwn(personalClis, provider)
  const isCloud = Object.hasOwn(cloud, provider)
  const trimmedModel = model.trim()

  if (!isLocal && !isCli && !isCloud) {
    throw Error('Provider blocked by privacy setting.')
  }
  if (privacy === 'Air-gapped' && !isLocal) throw Error('Cloud providers are disabled.')
  if (isCli && png) throw Error('Subscription CLIs accept text only.')
  if (privacy === 'Metrics only' && png) {
    throw Error('PRIVACY_PIXEL_REDACTED: Image pixels blocked under Metrics-Only Redaction.')
  }
  if (trimmedModel && !isSafeAiModelId(trimmedModel)) {
    throw Error(
      'Invalid model ID. Start with a letter or digit and use only letters, digits, or . _ : / @ -',
    )
  }

  const providerConfig = buildProviderConfig(provider, trimmedModel, privacyTier, options?.effort)
  const base64Only = png ? (png.includes(',') ? png.split(',')[1] : png) : undefined

  // Enforce @pixelogy/core 3-Tier Privacy Shield before any network request or CLI spawn
  enforcePrivacyShield({
    privacyTier,
    provider: providerConfig,
    hasPixelAttachment: Boolean(base64Only),
  })

  const skipLocalOllamaRedaction = isLoopbackOllamaProvider(provider)
  const scrubbedPrompt = skipLocalOllamaRedaction ? prompt : scrubPrompt(prompt)
  const scrubbedSystem = options?.systemPrompt
    ? skipLocalOllamaRedaction
      ? options.systemPrompt
      : scrubPrompt(options.systemPrompt)
    : undefined
  const safeMeta = metadataContext
    ? skipLocalOllamaRedaction && privacy !== 'Metrics only'
      ? metadataContext
      : scrubPhiMetadata(metadataContext)
    : undefined
  if (isCli && isTauriDesktop()) {
    signal.throwIfAborted()
    const cli = personalClis[provider]!
    const normalizedEffort = normalizeEffortForOptions(CLI_EFFORT_OPTIONS[cli], options?.effort)
    const reply = await invokeRunPersonalAiCli(
      {
        tool: cli,
        prompt: scrubbedPrompt + (safeMeta ? '\n[Metadata Context]\n' + JSON.stringify(safeMeta) : ''),
        system_prompt: scrubbedSystem,
        privacy_tier: privacyTier,
        model: trimmedModel || undefined,
        effort: normalizedEffort !== 'default' ? normalizedEffort : undefined,
      },
      options?.requestId,
    )
    signal.throwIfAborted()
    if (!reply?.executed || reply.exit_code !== 0 || !reply.stdout.trim()) {
      throw Error('Desktop CLI failed. Check that you are signed in and retry.')
    }
    return reply.stdout.trim()
  }

  const apiKey = isCloud ? (sessionStorage.getItem('key-' + provider) ?? undefined) : undefined
  if (isCloud && !apiKey) {
    throw Error('Connect a provider in AI Studio first.')
  }

  // Anthropic direct browser access requires anthropic-dangerous-direct-browser-access header
  const fetchImpl: FetchLike = (input, init) => {
    const headers = new Headers(init?.headers)
    if (provider === 'Anthropic') {
      headers.set('anthropic-dangerous-direct-browser-access', 'true')
    }
    return fetch(input, {
      ...init,
      headers,
      signal,
      redirect: 'error',
      credentials: 'omit',
      referrerPolicy: 'no-referrer',
    })
  }

  const client = new PixelogyAiClient({
    provider: providerConfig,
    privacyTier,
    cliBridgeBaseUrl: 'http://127.0.0.1:47851',
    cliBridgeToken: sessionStorage.mcp || undefined,
    apiKey,
    fetchImpl,
  })

  const response = await client.complete({
    prompt: scrubbedPrompt,
    systemPrompt: scrubbedSystem,
    metadataContext: safeMeta,
    imagePreviewBase64: isCli ? undefined : base64Only,
    imagePreviewMimeType: 'image/png',
    maxTokens: options?.maxTokens ?? 650,
  })

  if (!response.text) throw Error('No text returned.')
  return response.text
}
