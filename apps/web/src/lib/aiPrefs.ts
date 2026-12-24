import {
  CLI_EFFORT_OPTIONS,
  DIRECT_API_DEFAULT_MODELS,
  DIRECT_API_EFFORT_OPTIONS,
  normalizeEffortForOptions,
  type AiEffortLevel,
  type DirectApiProviderId,
  type PersonalAiCliId,
} from '@pixelogy/core'

export type LocalRuntimeLabel = 'Ollama' | 'LM Studio' | 'vLLM'
export type CloudProviderLabel = 'Anthropic' | 'OpenAI' | 'Google Gemini' | 'OpenRouter'
export type PersonalCliLabel = 'Claude CLI (Sub)' | 'Codex CLI (Sub)' | 'Gemini CLI (Sub)'

export interface StoredAiPrefs {
  cliModels: Record<PersonalAiCliId, string>
  cliEfforts: Record<PersonalAiCliId, AiEffortLevel>
  cloudModels: Record<DirectApiProviderId, string>
  cloudEfforts: Record<DirectApiProviderId, AiEffortLevel>
  localModels: Record<LocalRuntimeLabel, string>
}

export const AI_PREFS_STORAGE_KEY = 'pixelogy:ai-prefs:v1'

const VALID_EFFORTS = new Set<string>([
  'default',
  'minimal',
  'low',
  'medium',
  'high',
  'xhigh',
  'max',
])

export function cloudLabelToProviderId(label: string): DirectApiProviderId | null {
  switch (label) {
    case 'Anthropic':
      return 'anthropic'
    case 'OpenAI':
      return 'openai'
    case 'Google Gemini':
      return 'gemini'
    case 'OpenRouter':
      return 'openrouter'
    default:
      return null
  }
}

export function cliLabelToId(label: string): PersonalAiCliId | null {
  switch (label) {
    case 'Claude CLI (Sub)':
      return 'claude'
    case 'Codex CLI (Sub)':
      return 'codex'
    case 'Gemini CLI (Sub)':
      return 'gemini'
    default:
      return null
  }
}

export function isLocalRuntimeLabel(label: string): label is LocalRuntimeLabel {
  return label === 'Ollama' || label === 'LM Studio' || label === 'vLLM'
}

export function defaultStoredAiPrefs(): StoredAiPrefs {
  return {
    cliModels: {
      claude: '',
      codex: '',
      gemini: '',
    },
    cliEfforts: {
      claude: 'default',
      codex: 'default',
      gemini: 'default',
    },
    cloudModels: { ...DIRECT_API_DEFAULT_MODELS },
    cloudEfforts: {
      anthropic: 'default',
      openai: 'default',
      gemini: 'default',
      openrouter: 'default',
    },
    localModels: {
      Ollama: '',
      'LM Studio': '',
      vLLM: '',
    },
  }
}

function readEffort(
  raw: unknown,
  allowed: ReadonlyArray<{ value: AiEffortLevel; label: string }>,
): AiEffortLevel {
  if (typeof raw !== 'string' || !VALID_EFFORTS.has(raw)) return 'default'
  return normalizeEffortForOptions(allowed, raw as AiEffortLevel)
}

function readString(raw: unknown, fallback: string, requireNonEmpty = false): string {
  if (typeof raw !== 'string') return fallback
  if (requireNonEmpty && raw.trim().length === 0) return fallback
  return raw
}

export function loadStoredAiPrefs(): StoredAiPrefs {
  const defaults = defaultStoredAiPrefs()
  if (typeof localStorage === 'undefined') return defaults
  try {
    const raw = localStorage.getItem(AI_PREFS_STORAGE_KEY)
    if (!raw) return defaults
    const parsed = JSON.parse(raw) as Partial<StoredAiPrefs>
    return {
      cliModels: {
        claude: readString(parsed.cliModels?.claude, defaults.cliModels.claude),
        codex: readString(parsed.cliModels?.codex, defaults.cliModels.codex),
        gemini: readString(parsed.cliModels?.gemini, defaults.cliModels.gemini),
      },
      cliEfforts: {
        claude: readEffort(parsed.cliEfforts?.claude, CLI_EFFORT_OPTIONS.claude),
        codex: readEffort(parsed.cliEfforts?.codex, CLI_EFFORT_OPTIONS.codex),
        gemini: 'default',
      },
      cloudModels: {
        anthropic: readString(parsed.cloudModels?.anthropic, defaults.cloudModels.anthropic, true),
        openai: readString(parsed.cloudModels?.openai, defaults.cloudModels.openai, true),
        gemini: readString(parsed.cloudModels?.gemini, defaults.cloudModels.gemini, true),
        openrouter: readString(parsed.cloudModels?.openrouter, defaults.cloudModels.openrouter, true),
      },
      cloudEfforts: {
        anthropic: readEffort(parsed.cloudEfforts?.anthropic, DIRECT_API_EFFORT_OPTIONS.anthropic),
        openai: readEffort(parsed.cloudEfforts?.openai, DIRECT_API_EFFORT_OPTIONS.openai),
        gemini: readEffort(parsed.cloudEfforts?.gemini, DIRECT_API_EFFORT_OPTIONS.gemini),
        openrouter: 'default',
      },
      localModels: {
        Ollama: readString(parsed.localModels?.Ollama, defaults.localModels.Ollama),
        'LM Studio': readString(parsed.localModels?.['LM Studio'], defaults.localModels['LM Studio']),
        vLLM: readString(parsed.localModels?.vLLM, defaults.localModels.vLLM),
      },
    }
  } catch {
    return defaults
  }
}

export function saveStoredAiPrefs(prefs: StoredAiPrefs): void {
  if (typeof localStorage === 'undefined') return
  try {
    // Only non-secret model and effort preferences are persisted; API keys remain strictly session-only.
    localStorage.setItem(AI_PREFS_STORAGE_KEY, JSON.stringify(prefs))
  } catch {
    // Ignore storage quota or private browsing errors
  }
}

export function getSavedModelForProvider(prefs: StoredAiPrefs, provider: string): string {
  const cliId = cliLabelToId(provider)
  if (cliId) return prefs.cliModels[cliId]
  const cloudId = cloudLabelToProviderId(provider)
  if (cloudId) return prefs.cloudModels[cloudId]
  if (isLocalRuntimeLabel(provider)) return prefs.localModels[provider]
  return ''
}

export function getSavedEffortForProvider(prefs: StoredAiPrefs, provider: string): AiEffortLevel {
  const cliId = cliLabelToId(provider)
  if (cliId) return prefs.cliEfforts[cliId]
  const cloudId = cloudLabelToProviderId(provider)
  if (cloudId) return prefs.cloudEfforts[cloudId]
  return 'default'
}

export function updateSavedModelForProvider(
  prefs: StoredAiPrefs,
  provider: string,
  model: string,
): StoredAiPrefs {
  const cliId = cliLabelToId(provider)
  if (cliId) {
    return { ...prefs, cliModels: { ...prefs.cliModels, [cliId]: model } }
  }
  const cloudId = cloudLabelToProviderId(provider)
  if (cloudId) {
    return { ...prefs, cloudModels: { ...prefs.cloudModels, [cloudId]: model } }
  }
  if (isLocalRuntimeLabel(provider)) {
    return { ...prefs, localModels: { ...prefs.localModels, [provider]: model } }
  }
  return prefs
}

export function updateSavedEffortForProvider(
  prefs: StoredAiPrefs,
  provider: string,
  effort: AiEffortLevel,
): StoredAiPrefs {
  const cliId = cliLabelToId(provider)
  if (cliId) {
    const normalized = normalizeEffortForOptions(CLI_EFFORT_OPTIONS[cliId], effort)
    return { ...prefs, cliEfforts: { ...prefs.cliEfforts, [cliId]: normalized } }
  }
  const cloudId = cloudLabelToProviderId(provider)
  if (cloudId) {
    const normalized = normalizeEffortForOptions(DIRECT_API_EFFORT_OPTIONS[cloudId], effort)
    return { ...prefs, cloudEfforts: { ...prefs.cloudEfforts, [cloudId]: normalized } }
  }
  return prefs
}
