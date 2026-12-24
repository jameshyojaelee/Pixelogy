import { isSafeAiModelId, SAFE_AI_MODEL_ID_RE, type AiEffortLevel } from '@pixelogy/data';

export { isSafeAiModelId, SAFE_AI_MODEL_ID_RE, type AiEffortLevel };

export type PersonalAiCliId = 'claude' | 'codex' | 'gemini';
export type DirectApiProviderId = 'anthropic' | 'openai' | 'gemini' | 'openrouter';

export const CUSTOM_MODEL_SENTINEL = '__custom__';

export interface AiModelPreset {
  value: string;
  label: string;
  group?: string;
  note?: string;
}

export interface AiEffortOption {
  value: AiEffortLevel;
  label: string;
}

/**
 * Curated Claude model presets shared across Anthropic API and Claude CLI.
 * Puts Claude 5.5 and Claude 5 series first so bio-imaging & wet-lab users avoid
 * over-eager science safety warnings reported on newer Claude 5.6 models.
 */
export const CLAUDE_VERSIONED_MODEL_PRESETS: ReadonlyArray<AiModelPreset> = [
  // Claude 5.5 Series (Recommended for science)
  {
    value: 'claude-sonnet-5-5',
    label: 'Claude Sonnet 5.5 (Recommended for science)',
    group: 'Claude 5.5 Series',
    note: 'Balanced speed & scientific reasoning without 5.6 bio/science warning noise',
  },
  {
    value: 'claude-opus-5-5',
    label: 'Claude Opus 5.5 (Deep scientific reasoning)',
    group: 'Claude 5.5 Series',
    note: 'Highest reasoning depth without 5.6 bio/science warning noise',
  },
  {
    value: 'claude-haiku-5-5',
    label: 'Claude Haiku 5.5 (Fast)',
    group: 'Claude 5.5 Series',
  },
  // Claude 5 Series
  {
    value: 'claude-opus-5',
    label: 'Claude Opus 5',
    group: 'Claude 5 Series',
  },
  {
    value: 'claude-sonnet-5',
    label: 'Claude Sonnet 5',
    group: 'Claude 5 Series',
  },
  {
    value: 'claude-haiku-5',
    label: 'Claude Haiku 5',
    group: 'Claude 5 Series',
  },
  {
    value: 'claude-fable-5-2',
    label: 'Claude Fable 5.2',
    group: 'Claude 5 Series',
  },
  // Claude 4.5 / 4.6 Series
  {
    value: 'claude-opus-4-6',
    label: 'Claude Opus 4.6',
    group: 'Claude 4 Series',
  },
  {
    value: 'claude-sonnet-4-6',
    label: 'Claude Sonnet 4.6',
    group: 'Claude 4 Series',
  },
  {
    value: 'claude-opus-4-5',
    label: 'Claude Opus 4.5',
    group: 'Claude 4 Series',
  },
  {
    value: 'claude-sonnet-4-5',
    label: 'Claude Sonnet 4.5',
    group: 'Claude 4 Series',
  },
  {
    value: 'claude-haiku-4-5',
    label: 'Claude Haiku 4.5',
    group: 'Claude 4 Series',
  },
  {
    value: 'claude-sonnet-4-20250514',
    label: 'Claude Sonnet 4 (2025-05-14)',
    group: 'Claude 4 Series',
  },
  // Claude 5.6 Series
  {
    value: 'claude-opus-5-6',
    label: 'Claude Opus 5.6 (stricter science filters)',
    group: 'Claude 5.6 Series',
  },
  {
    value: 'claude-sonnet-5-6',
    label: 'Claude Sonnet 5.6 (stricter science filters)',
    group: 'Claude 5.6 Series',
  },
];

export const CLAUDE_SCIENCE_QUICK_PICKS: ReadonlyArray<{ value: string; shortLabel: string }> = [
  { value: 'claude-sonnet-5-5', shortLabel: 'Sonnet 5.5' },
  { value: 'claude-opus-5-5', shortLabel: 'Opus 5.5' },
  { value: 'claude-sonnet-5', shortLabel: 'Sonnet 5' },
  { value: 'claude-opus-5', shortLabel: 'Opus 5' },
];

export const OPENROUTER_CLAUDE_SCIENCE_QUICK_PICKS: ReadonlyArray<{
  value: string;
  shortLabel: string;
}> = [
  { value: 'anthropic/claude-sonnet-5-5', shortLabel: 'Sonnet 5.5' },
  { value: 'anthropic/claude-opus-5-5', shortLabel: 'Opus 5.5' },
  { value: 'anthropic/claude-sonnet-5', shortLabel: 'Sonnet 5' },
  { value: 'anthropic/claude-opus-5', shortLabel: 'Opus 5' },
];

export const CLI_MODEL_PRESETS: Record<PersonalAiCliId, ReadonlyArray<AiModelPreset>> = {
  claude: [
    { value: '', label: 'CLI Default (uses ~/.claude config)', group: 'Default' },
    ...CLAUDE_VERSIONED_MODEL_PRESETS,
    { value: 'opus', label: 'Claude Opus (latest CLI alias)', group: 'CLI Latest Aliases' },
    { value: 'sonnet', label: 'Claude Sonnet (latest CLI alias)', group: 'CLI Latest Aliases' },
    { value: 'haiku', label: 'Claude Haiku (latest CLI alias)', group: 'CLI Latest Aliases' },
    { value: 'fable', label: 'Claude Fable (latest CLI alias)', group: 'CLI Latest Aliases' },
  ],
  codex: [
    { value: '', label: 'CLI Default', group: 'Default' },
    { value: 'gpt-5.4', label: 'GPT-5.4', group: 'GPT-5 Series' },
    { value: 'gpt-5.4-mini', label: 'GPT-5.4 Mini', group: 'GPT-5 Series' },
    { value: 'gpt-5.3-codex', label: 'GPT-5.3 Codex', group: 'GPT-5 Series' },
    { value: 'gpt-5.2-codex', label: 'GPT-5.2 Codex', group: 'GPT-5 Series' },
    { value: 'o4-mini', label: 'o4-mini', group: 'Reasoning' },
  ],
  gemini: [
    { value: '', label: 'CLI Default', group: 'Default' },
    { value: 'gemini-4-neon', label: 'Gemini 4 Neon', group: 'Gemini 4' },
    { value: 'gemini-4-carbon', label: 'Gemini 4 Carbon', group: 'Gemini 4' },
    { value: 'gemini-3.8-flash', label: 'Gemini 3.8 Flash', group: 'Gemini 3' },
    { value: 'gemini-3.1-pro-preview', label: 'Gemini 3.1 Pro Preview', group: 'Gemini 3' },
    { value: 'gemini-3.5-flash-lite', label: 'Gemini 3.5 Flash-Lite', group: 'Gemini 3' },
    { value: 'gemini-2.5-pro', label: 'Gemini 2.5 Pro', group: 'Gemini 2.5' },
  ],
};

export const DIRECT_API_DEFAULT_MODELS: Record<DirectApiProviderId, string> = {
  anthropic: 'claude-sonnet-5-5',
  openai: 'gpt-5.4',
  gemini: 'gemini-3.8-flash',
  openrouter: 'anthropic/claude-sonnet-5-5',
};

export const DIRECT_API_MODEL_PRESETS: Record<DirectApiProviderId, ReadonlyArray<AiModelPreset>> = {
  anthropic: CLAUDE_VERSIONED_MODEL_PRESETS,
  openai: [
    { value: 'gpt-5.4', label: 'GPT-5.4', group: 'GPT-5 Series' },
    { value: 'gpt-5.4-pro', label: 'GPT-5.4 Pro', group: 'GPT-5 Series' },
    { value: 'gpt-5.4-mini', label: 'GPT-5.4 Mini', group: 'GPT-5 Series' },
    { value: 'gpt-5.3-codex', label: 'GPT-5.3 Codex', group: 'GPT-5 Series' },
    { value: 'gpt-4.1', label: 'GPT-4.1', group: 'GPT-4 Series' },
    { value: 'gpt-4.1-mini', label: 'GPT-4.1 Mini', group: 'GPT-4 Series' },
    { value: 'o4-mini', label: 'o4-mini', group: 'Reasoning' },
  ],
  gemini: [
    { value: 'gemini-4-neon', label: 'Gemini 4 Neon', group: 'Gemini 4' },
    { value: 'gemini-4-carbon', label: 'Gemini 4 Carbon', group: 'Gemini 4' },
    { value: 'gemini-3.8-flash', label: 'Gemini 3.8 Flash', group: 'Gemini 3' },
    { value: 'gemini-3.1-pro-preview', label: 'Gemini 3.1 Pro Preview', group: 'Gemini 3' },
    { value: 'gemini-3.5-flash-lite', label: 'Gemini 3.5 Flash-Lite', group: 'Gemini 3' },
    { value: 'gemini-2.5-pro', label: 'Gemini 2.5 Pro', group: 'Gemini 2.5' },
    { value: 'gemini-2.5-flash', label: 'Gemini 2.5 Flash', group: 'Gemini 2.5' },
  ],
  openrouter: [
    {
      value: 'anthropic/claude-sonnet-5-5',
      label: 'Claude Sonnet 5.5 (Recommended for science)',
      group: 'Claude 5.5 Series',
    },
    {
      value: 'anthropic/claude-opus-5-5',
      label: 'Claude Opus 5.5 (Deep scientific reasoning)',
      group: 'Claude 5.5 Series',
    },
    {
      value: 'anthropic/claude-haiku-5-5',
      label: 'Claude Haiku 5.5',
      group: 'Claude 5.5 Series',
    },
    {
      value: 'anthropic/claude-opus-5',
      label: 'Claude Opus 5',
      group: 'Claude 5 Series',
    },
    {
      value: 'anthropic/claude-sonnet-5',
      label: 'Claude Sonnet 5',
      group: 'Claude 5 Series',
    },
    {
      value: 'anthropic/claude-opus-4-6',
      label: 'Claude Opus 4.6',
      group: 'Claude 4 Series',
    },
    {
      value: 'anthropic/claude-sonnet-4-6',
      label: 'Claude Sonnet 4.6',
      group: 'Claude 4 Series',
    },
    {
      value: 'anthropic/claude-sonnet-4-5',
      label: 'Claude Sonnet 4.5',
      group: 'Claude 4 Series',
    },
    {
      value: 'anthropic/claude-opus-5-6',
      label: 'Claude Opus 5.6 (stricter science filters)',
      group: 'Claude 5.6 Series',
    },
    {
      value: 'anthropic/claude-sonnet-5-6',
      label: 'Claude Sonnet 5.6 (stricter science filters)',
      group: 'Claude 5.6 Series',
    },
    { value: 'openai/gpt-5.4', label: 'OpenAI GPT-5.4', group: 'OpenAI' },
    { value: 'google/gemini-3.8-flash', label: 'Google Gemini 3.8 Flash', group: 'Google Gemini' },
  ],
};

export const LOCAL_VISION_MODEL_PRESETS: ReadonlyArray<AiModelPreset> = [
  { value: 'qwen2.5vl:7b', label: 'Qwen 2.5 VL 7B (Recommended local vision)', group: 'Local Vision' },
  { value: 'qwen3-vl:8b', label: 'Qwen 3 VL 8B', group: 'Local Vision' },
  { value: 'gemma3:12b', label: 'Gemma 3 12B', group: 'Local Vision' },
  { value: 'llama3.2-vision:11b', label: 'Llama 3.2 Vision 11B', group: 'Local Vision' },
];

export const CLI_EFFORT_OPTIONS: Record<PersonalAiCliId, ReadonlyArray<AiEffortOption>> = {
  claude: [
    { value: 'default', label: 'CLI Default' },
    { value: 'low', label: 'Low' },
    { value: 'medium', label: 'Medium' },
    { value: 'high', label: 'High' },
    { value: 'xhigh', label: 'Extra High (xhigh)' },
    { value: 'max', label: 'Max' },
  ],
  codex: [
    { value: 'default', label: 'CLI Default' },
    { value: 'minimal', label: 'Minimal' },
    { value: 'low', label: 'Low' },
    { value: 'medium', label: 'Medium' },
    { value: 'high', label: 'High' },
    { value: 'xhigh', label: 'Extra High (xhigh)' },
    { value: 'max', label: 'Max' },
  ],
  gemini: [],
};

export const DIRECT_API_EFFORT_OPTIONS: Record<DirectApiProviderId, ReadonlyArray<AiEffortOption>> = {
  anthropic: [
    { value: 'default', label: 'Model Default' },
    { value: 'low', label: 'Low' },
    { value: 'medium', label: 'Medium' },
    { value: 'high', label: 'High' },
    { value: 'xhigh', label: 'Extra High (xhigh)' },
    { value: 'max', label: 'Max' },
  ],
  openai: [
    { value: 'default', label: 'Model Default' },
    { value: 'minimal', label: 'Minimal' },
    { value: 'low', label: 'Low' },
    { value: 'medium', label: 'Medium' },
    { value: 'high', label: 'High' },
    { value: 'xhigh', label: 'Extra High (xhigh)' },
    { value: 'max', label: 'Max' },
  ],
  gemini: [
    { value: 'default', label: 'Model Default' },
    { value: 'minimal', label: 'Minimal' },
    { value: 'low', label: 'Low' },
    { value: 'medium', label: 'Medium' },
    { value: 'high', label: 'High' },
    { value: 'xhigh', label: 'Extra High (xhigh)' },
  ],
  openrouter: [],
};

export function isPresetModel(
  presets: ReadonlyArray<AiModelPreset>,
  modelValue: string,
): boolean {
  return presets.some((p) => p.value === modelValue);
}

export function normalizeEffortForOptions(
  options: ReadonlyArray<AiEffortOption>,
  effort: AiEffortLevel | undefined,
): AiEffortLevel {
  if (!effort) return 'default';
  return options.some((o) => o.value === effort) ? effort : 'default';
}

export interface ClaudeScienceNotice {
  severity: 'warn' | 'info';
  message: string;
}

const CLAUDE_56_MODEL_RE = /(?:^|\/)claude-(?:opus|sonnet|haiku)-5[.-]6(?:$|[-:])/i;
const CLAUDE_LATEST_ALIAS_RE = /^(?:opus|sonnet|fable)$/i;

/**
 * Returns an actionable notice when a Claude 5.6 model or unpinned Claude CLI alias is selected,
 * helping bio-imaging users quickly pin Claude 5.5 or Claude 5 series to avoid false-positive
 * science safety warnings.
 */
export function getClaudeScienceNotice(
  providerOrCli: 'claude' | 'anthropic' | 'openrouter' | string,
  model: string,
): ClaudeScienceNotice | null {
  const normProvider = providerOrCli.trim().toLowerCase();
  const normModel = model.trim();
  const isClaudeTarget =
    normProvider === 'claude' ||
    normProvider === 'claude cli (sub)' ||
    normProvider === 'anthropic' ||
    normProvider === 'openrouter';
  if (!isClaudeTarget) return null;

  if (CLAUDE_56_MODEL_RE.test(normModel)) {
    return {
      severity: 'warn',
      message:
        'Claude 5.6 models can trigger unnecessary safety warnings on biology and wet-lab prompts. Pin Claude 5.5 or Claude 5 series if you hit false-positive warnings.',
    };
  }

  if (
    (normProvider === 'claude' || normProvider === 'claude cli (sub)') &&
    (normModel === '' || CLAUDE_LATEST_ALIAS_RE.test(normModel))
  ) {
    return {
      severity: 'info',
      message:
        'CLI default and latest aliases may resolve to Claude 5.6. Pin Claude Sonnet 5.5, Opus 5.5, or a Claude 5 model to avoid science-prompt warnings.',
    };
  }

  return null;
}
