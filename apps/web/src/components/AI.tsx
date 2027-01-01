import { Proposal } from './Proposal'
import { isTauriDesktop, listenPersonalAiStream } from '../lib/desktop-bridge'
import { mergedMeasures } from '../lib/results'
import { useEffect, useMemo, useRef, useState } from 'react'
import { motion } from 'framer-motion'
import {
  Check,
  ChevronRight,
  CodeXml,
  Copy,
  Eye,
  KeyRound,
  Lock,
  Monitor,
  Cpu,
  RotateCw,
  Send,
  ShieldCheck,
  ShieldHalf,
  LockKeyhole,
  Plug,
  MessageSquare,
  Terminal,
  X,
} from 'lucide-react'
import {
  activeProvider,
  buildAnalysisCoachPrompt,
  buildDiagnoseImagePrompt,
  buildDraftMethodsPrompt,
  buildExplainRoiPrompt,
  buildNlRecipePrompt,
  buildResolveFindingPrompt,
  buildSessionCopilotContext,
  chat,
  cliToolLabel,
  cloud,
  local,
  parseCopilotTurnResponse,
  personalClis,
  previewBudgetMeta,
  probe,
  probeCliBridge,
  toPrivacyTier,
  type CopilotAuditFindingSummary,
  type CopilotProposedAction,
  type CopilotTurnResponseV1,
} from '../lib/ai'
import { clamp, copy, lightBackground, modes, pct, privacyOptions, type Roi } from '../lib/model'
import { audit, quantify } from '../lib/measure'
import { detectLanesWasm } from '../lib/data'
import type { Session, Studio } from '../studio'
import { IconButton, spring, Toggle } from './Shell'
import { preview, stainPlane } from './Viewport'
import {
  CLI_EFFORT_OPTIONS,
  CLI_MODEL_PRESETS,
  CLAUDE_SCIENCE_QUICK_PICKS,
  CUSTOM_MODEL_SENTINEL,
  DIRECT_API_EFFORT_OPTIONS,
  DIRECT_API_MODEL_PRESETS,
  LOCAL_VISION_MODEL_PRESETS,
  OPENROUTER_CLAUDE_SCIENCE_QUICK_PICKS,
  PIXELOGY_VERSION,
  getClaudeScienceNotice,
  isPresetModel,
  isSafeAiModelId,
  type AiEffortLevel,
  type AiEffortOption,
  type AiModelPreset,
  type PersonalAiCliId,
  type PersonalCliBridgeStatus,
} from '@pixelogy/core'
import { cliLabelToId, cloudLabelToProviderId } from '../lib/aiPrefs'

function GroupedModelSelect({
  presets,
  value,
  customActive,
  ariaLabel,
  onSelect,
}: {
  presets: ReadonlyArray<AiModelPreset>
  value: string
  customActive: boolean
  ariaLabel: string
  onSelect: (nextValue: string, nextCustom: boolean) => void
}) {
  const isCustom = customActive || (value !== '' && !isPresetModel(presets, value))
  const selectValue = isCustom ? CUSTOM_MODEL_SENTINEL : value

  const groups = useMemo(() => {
    const ordered: Array<{ label: string | null; items: AiModelPreset[] }> = []
    const byName = new Map<string, AiModelPreset[]>()
    for (const preset of presets) {
      const key = preset.group ?? ''
      if (!byName.has(key)) {
        const items: AiModelPreset[] = []
        byName.set(key, items)
        ordered.push({ label: preset.group ?? null, items })
      }
      byName.get(key)!.push(preset)
    }
    return ordered
  }, [presets])

  return (
    <select
      aria-label={ariaLabel}
      value={selectValue}
      onChange={(e) => {
        const next = e.target.value
        if (next === CUSTOM_MODEL_SENTINEL) {
          onSelect(value, true)
        } else {
          onSelect(next, false)
        }
      }}
    >
      {groups.map((grp, idx) =>
        grp.label ? (
          <optgroup key={`${grp.label}-${idx}`} label={grp.label}>
            {grp.items.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </optgroup>
        ) : (
          grp.items.map((opt) => (
            <option key={opt.value} value={opt.value}>
              {opt.label}
            </option>
          ))
        ),
      )}
      <option value={CUSTOM_MODEL_SENTINEL}>Custom model ID…</option>
    </select>
  )
}

function EffortSelect({
  options,
  value,
  ariaLabel,
  emptyLabel,
  onChange,
}: {
  options: ReadonlyArray<AiEffortOption>
  value: AiEffortLevel
  ariaLabel: string
  emptyLabel: string
  onChange: (next: AiEffortLevel) => void
}) {
  if (options.length === 0) {
    return (
      <select aria-label={ariaLabel} value="default" disabled>
        <option value="default">{emptyLabel}</option>
      </select>
    )
  }
  return (
    <select
      aria-label={ariaLabel}
      value={value}
      onChange={(e) => onChange(e.target.value as AiEffortLevel)}
    >
      {options.map((opt) => (
        <option key={opt.value} value={opt.value}>
          {opt.label}
        </option>
      ))}
    </select>
  )
}

function ClaudeScienceBanner({
  provider,
  model,
  onPickModel,
  alwaysShowQuickPicks = false,
}: {
  provider: string
  model: string
  onPickModel: (nextModel: string) => void
  alwaysShowQuickPicks?: boolean
}) {
  const notice = getClaudeScienceNotice(provider, model)
  const isOpenRouter = provider.trim().toLowerCase() === 'openrouter'
  const isClaudeProvider =
    provider === 'claude' ||
    provider === 'Claude CLI (Sub)' ||
    provider === 'Anthropic' ||
    provider === 'OpenRouter'
  if (!isClaudeProvider || (!notice && !alwaysShowQuickPicks)) return null

  const picks = isOpenRouter ? OPENROUTER_CLAUDE_SCIENCE_QUICK_PICKS : CLAUDE_SCIENCE_QUICK_PICKS

  return (
    <div className={'ai-science-notice ' + (notice?.severity === 'warn' ? 'warn' : '')}>
      <small>
        {notice
          ? notice.message
          : 'Science quick picks: Claude 5.5 and Claude 5 series avoid extra bio/science safety warnings seen on 5.6 models.'}
      </small>
      <div className="ai-chip-row">
        {picks.map((pick) => (
          <button
            key={pick.value}
            type="button"
            className={model === pick.value ? 'active' : ''}
            onClick={() => onPickModel(pick.value)}
          >
            {pick.shortLabel}
          </button>
        ))}
      </div>
    </div>
  )
}

export function Privacy({ u }: { u: Studio }) {
  return (
    <div className="stack">
      <h3>Privacy Shield</h3>
      {privacyOptions.map((p, i) => (
        <button
          className={'option ' + (u.privacy === p ? 'active' : '')}
          aria-pressed={u.privacy === p}
          key={p}
          disabled={u.privacyBusy}
          onClick={() => u.setPrivacy(p)}
        >
          {[<ShieldCheck key="open" />, <ShieldHalf key="metrics" />, <LockKeyhole key="closed" />][i]}
          <div>
            <strong>{['Open Local Default', 'Metrics-Only Redaction', 'Air-Gapped Local-Only'][i]}</strong>
            <small>
              {
                [
                  'Send text and metrics to the selected provider. Image previews up to 512 px are optional.',
                  'Send text and metrics without image previews. Filters paths and labeled identifiers. Check free text before sending.',
                  'Use local actions or loopback models only. Cloud providers and subscription CLIs are disabled.',
                ][i]
              }
            </small>
          </div>
          {p === u.privacy && <Check />}
        </button>
      ))}
      <small>
        {isTauriDesktop() ? 'Desktop privacy settings apply here.' : 'Applies to this browser session.'}{' '}
        Configure external hosts separately.
      </small>
    </div>
  )
}

const hosts = [
  ['Claude', 'Pro / Max', 'claude-desktop', 'claude-code'],
  ['ChatGPT / Codex', 'Plus / Pro', 'codex', 'chatgpt'],
  ['Gemini', 'Google', 'antigravity', 'gemini'],
  ['Cursor', 'MCP', 'cursor'],
]
const endpoint = 'http://127.0.0.1:47851/mcp'

function isLocalOrigin(): boolean {
  if (isTauriDesktop()) return true
  if (typeof window === 'undefined') return false
  const h = window.location.hostname
  return h === 'localhost' || h === '127.0.0.1' || h === '[::1]'
}

function Subscriptions({ u, openLocal }: { u: Studio; openLocal: () => void }) {
  const localOrigin = isLocalOrigin()
  const [host, choose] = useState('claude-desktop')
  const [token, setToken] = useState(() => (localOrigin ? (sessionStorage.mcp ?? '') : ''))
  const [show, reveal] = useState(false)
  const [status, setStatus] = useState('Checking…')
  const [cliStatus, setCliStatus] = useState<PersonalCliBridgeStatus | null>(null)
  const [configCli, setConfigCli] = useState<PersonalAiCliId>('claude')
  const [customCliMode, setCustomCliMode] = useState<Record<PersonalAiCliId, boolean>>({
    claude: false,
    codex: false,
    gemini: false,
  })
  const privacy =
    u.privacy === 'Air-gapped' ? 'airgapped' : u.privacy === 'Metrics only' ? 'metrics_only' : 'open'
  function setup(id: string) {
    // The CLI does not register Cursor or Gemini CLI as installer hosts.
    if (id === 'cursor' || id === 'gemini')
      return JSON.stringify(
        {
          mcpServers: { pixelogy: { command: 'pixelogy', args: ['mcp', 'stdio', '--privacy', privacy] } },
        },
        null,
        2,
      )
    return (
      'pixelogy install-agent --host ' + id + (privacy === 'open' ? '' : ' --privacy ' + privacy)
    )
  }
  const manual = host === 'cursor' || host === 'gemini'
  const command = setup(host)
  useEffect(() => {
    if (!localOrigin) return
    const controller = new AbortController()
    async function ping() {
      try {
        const res = await fetch(endpoint, {
          method: 'POST',
          headers: {
            Accept: 'application/json, text/event-stream',
            'Content-Type': 'application/json',
            ...(token ? { Authorization: 'Bearer ' + token } : {}),
          },
          body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'ping' }),
          credentials: 'omit',
          redirect: 'error',
          signal: AbortSignal.any([controller.signal, AbortSignal.timeout(2500)]),
        })
        const text = await res.text()
        if (!controller.signal.aborted) {
          setStatus(
            res.ok && /"result"\s*:/.test(text)
              ? 'Connected'
              : res.status === 401
                ? 'Token required'
                : 'Unverified · ' + res.status,
          )
        }
      } catch {
        if (!controller.signal.aborted) setStatus('Offline')
      }

      if (isTauriDesktop()) return
      // Probe Personal Subscription Local CLI Bridge (:47851/api/ai-cli/status)
      try {
        const bridgeRes = await probeCliBridge(
          token,
          AbortSignal.any([controller.signal, AbortSignal.timeout(2000)]),
        )
        if (!controller.signal.aborted) setCliStatus(bridgeRes)
      } catch {
        if (!controller.signal.aborted) setCliStatus(null)
      }
    }
    const timer = setTimeout(ping, 350),
      loop = setInterval(ping, 15000)
    return () => {
      clearTimeout(timer)
      clearInterval(loop)
      controller.abort()
    }
  }, [token, localOrigin])

  function update(t: string) {
    sessionStorage.mcp = t
    setToken(t)
    setStatus('Checking…')
  }

  return (
    <div className="stack">
      <div className="row">
        <h3>Personal subscriptions</h3>
        {localOrigin && (
          <span className="endpoint mono" title={endpoint}>
            <i className={'led ' + (status === 'Connected' ? 'on' : '')} /> :47851/mcp · {status}
          </span>
        )}
      </div>
      <div className="hosts">
        {hosts.map(([title, desc, ...ids]) => (
          <div className={'card ' + (ids.includes(host) ? 'selected' : '')} key={title}>
            <div className="row">
              <strong>{title}</strong>
              <small>{desc}</small>
            </div>
            <div className="flex gap-1 flex-wrap">
              {ids.map((id) => (
                <button
                  className={host === id ? 'active' : ''}
                  key={id}
                  onClick={() => {
                    choose(id)
                    copy(setup(id), u.notify)
                  }}
                >
                  {id}
                </button>
              ))}
            </div>
          </div>
        ))}
        <button className="option local-host" onClick={openLocal}>
          <Cpu /> <strong>Ollama / Local</strong>
          <small>LM Studio · vLLM</small>
          <ChevronRight />
        </button>
      </div>
      {(u.detected.length > 0 || u.ollama.length > 0) && (
        <div className="card stack">
          <div className="row">
            <strong className="flex items-center gap-1.5">
              <Terminal size={14} />
              Local tools · use your existing sign-in
            </strong>
            <span className="tag green">Desktop IPC</span>
          </div>
          <div className="flex gap-1 flex-wrap">
            {u.detected
              .filter(
                (c): c is 'claude' | 'codex' | 'gemini' => c === 'claude' || c === 'codex' || c === 'gemini',
              )
              .map((cli) => (
                <button
                  key={cli}
                  className="secondary"
                  disabled={u.privacy === 'Air-gapped'}
                  onClick={() => {
                    u.connectAiProvider(cliToolLabel(cli))
                    u.setPanel('Copilot')
                  }}
                >
                  Use {cli} CLI
                </button>
              ))}
            {u.ollama.slice(0, 2).map((m) => (
              <button
                key={m}
                className="secondary"
                onClick={() => {
                  u.connectAiProvider('Ollama', m)
                  u.setPanel('Copilot')
                }}
              >
                Ollama · {m}
              </button>
            ))}
          </div>
        </div>
      )}
      {localOrigin && cliStatus?.reachable && cliStatus.detectedClis.some((c) => c.installed) && (
        <div className="card stack">
          <div className="row">
            <strong className="flex items-center gap-1.5">
              <Terminal size={14} />
              Local CLI Bridge detected (:47851)
            </strong>
            <span className="tag green">Local CLI</span>
          </div>
          <div className="flex gap-1 flex-wrap">
            {cliStatus.detectedClis
              .filter((c) => c.installed && c.cli !== 'ollama')
              .map((c) => {
                const label =
                  c.cli === 'claude'
                    ? 'Claude CLI (Sub)'
                    : c.cli === 'codex'
                      ? 'Codex CLI (Sub)'
                      : 'Gemini CLI (Sub)'
                return (
                  <button
                    key={c.cli}
                    className="secondary"
                    disabled={u.privacy === 'Air-gapped'}
                    onClick={() => {
                      u.connectAiProvider(label)
                      u.setPanel('Copilot')
                    }}
                  >
                    Use {c.cli} CLI
                  </button>
                )
              })}
          </div>
        </div>
      )}
      {(localOrigin || isTauriDesktop()) && (
        <div className="card stack">
          <div className="row">
            <strong>Personal CLI model &amp; effort</strong>
            <div className="segment">
              {(['claude', 'codex', 'gemini'] as const).map((cli) => (
                <button
                  key={cli}
                  type="button"
                  className={configCli === cli ? 'active' : ''}
                  onClick={() => setConfigCli(cli)}
                >
                  {cli === 'claude' ? 'Claude' : cli === 'codex' ? 'Codex' : 'Gemini'}
                </button>
              ))}
            </div>
          </div>
          {(() => {
            const selectedModel = u.aiPrefs.cliModels[configCli]
            const selectedEffort = u.aiPrefs.cliEfforts[configCli]
            const presets = CLI_MODEL_PRESETS[configCli]
            const showCustomInput =
              customCliMode[configCli] || (selectedModel !== '' && !isPresetModel(presets, selectedModel))
            const invalidModel = selectedModel.trim() !== '' && !isSafeAiModelId(selectedModel.trim())
            return (
              <>
                <div className="model-picker-grid">
                  <label className="model-picker-field">
                    <span>Model</span>
                    <GroupedModelSelect
                      presets={presets}
                      value={selectedModel}
                      customActive={customCliMode[configCli]}
                      ariaLabel="Subscription CLI model"
                      onSelect={(nextVal, nextCustom) => {
                        setCustomCliMode((prev) => ({ ...prev, [configCli]: nextCustom }))
                        if (!nextCustom) u.setCliModel(configCli, nextVal)
                      }}
                    />
                  </label>
                  <label className="model-picker-field">
                    <span>Effort</span>
                    <EffortSelect
                      options={CLI_EFFORT_OPTIONS[configCli]}
                      value={selectedEffort}
                      ariaLabel="Subscription CLI effort"
                      emptyLabel="Default (CLI N/A)"
                      onChange={(nextEffort) => u.setCliEffort(configCli, nextEffort)}
                    />
                  </label>
                </div>
                {showCustomInput && (
                  <input
                    className="mono"
                    aria-label="Custom CLI model ID"
                    placeholder={
                      configCli === 'claude'
                        ? 'e.g. claude-sonnet-5-5, claude-opus-5, claude-sonnet-4-5-20250929'
                        : configCli === 'codex'
                          ? 'e.g. gpt-5.4, gpt-5.3-codex'
                          : 'e.g. gemini-2.5-pro, gemini-2.5-flash'
                    }
                    value={selectedModel}
                    onChange={(e) => u.setCliModel(configCli, e.target.value)}
                  />
                )}
                {invalidModel && (
                  <small className="danger">
                    Invalid model ID. Start with a letter or digit and use only letters, digits, or . _ : / @ -
                  </small>
                )}
                {configCli === 'claude' && (
                  <ClaudeScienceBanner
                    provider="claude"
                    model={selectedModel}
                    alwaysShowQuickPicks
                    onPickModel={(nextModel) => {
                      setCustomCliMode((prev) => ({ ...prev, claude: false }))
                      u.setCliModel('claude', nextModel)
                    }}
                  />
                )}
              </>
            )
          })()}
        </div>
      )}
      <div className="steps">
        <div className="row">
          <strong>
            {manual ? 'MCP configuration' : 'Terminal'} · {host}
          </strong>
          <div className="flex gap-1">
            {!manual && (
              <button
                className="secondary"
                onClick={() =>
                  copy(
                    JSON.stringify(
                      {
                        mcpServers: {
                          pixelogy: { command: 'pixelogy', args: ['mcp', 'stdio', '--privacy', privacy] },
                        },
                      },
                      null,
                      2,
                    ),
                    u.notify,
                  )
                }
              >
                <Copy />
                MCP JSON
              </button>
            )}
            <button onClick={() => copy(command, u.notify)}>
              <Copy />
              Copy
            </button>
          </div>
        </div>
        <pre>{command}</pre>
        <small>
          {manual
            ? 'Merge this entry into your MCP configuration with pixelogy on PATH. Restart the host.'
            : host === 'chatgpt'
              ? 'Use a host-reachable endpoint for Streamable HTTP. Loopback is local only.'
              : 'Run this command locally, restart ' + host + ' and approve the Pixelogy tools.'}
        </small>
      </div>
      {localOrigin ? (
        <>
          <div className="row">
            <strong>Local MCP server</strong>
            <code>{endpoint}</code>
          </div>
          <div className="row">
            <input
              className="grow"
              placeholder="Local MCP bearer token (~/.pixelogy/mcp-token)"
              type={show ? 'text' : 'password'}
              value={token}
              onChange={(e) => update(e.target.value.trim())}
            />
            <IconButton icon={Eye} label="Reveal token" click={() => reveal(!show)} />
            <IconButton icon={Copy} label="Copy token" click={() => copy(token, u.notify)} disabled={!token} />
            <IconButton
              icon={RotateCw}
              label="Rotate browser token"
              click={() => {
                update(
                  Array.from(crypto.getRandomValues(new Uint8Array(32)), (n) =>
                    n.toString(16).padStart(2, '0'),
                  ).join(''),
                )
                u.notify('New browser token. Configure the server with this value separately.')
              }}
            />
          </div>
          <small>Token stored for this browser session. Rotate the server credential separately.</small>
        </>
      ) : (
        <small>
          Localhost CLI bridge and MCP bearer tokens are available only in Pixelogy Desktop or on
          localhost, so local credentials never touch a hosted webpage.
        </small>
      )}
    </div>
  )
}

function Direct({ u }: { u: Studio }) {
  const [runtime, setRuntime] = useState('Ollama'),
    [provider, setProvider] = useState('OpenAI')
  const [models, setModels] = useState<string[]>([]),
    [status, setStatus] = useState('')
  const [model, setModel] = useState(() => u.aiPrefs.cloudModels.openai),
    [effort, setEffort] = useState<AiEffortLevel>(() => u.aiPrefs.cloudEfforts.openai),
    [customCloudMode, setCustomCloudMode] = useState(false),
    [key, setKey] = useState('')
  const [retry, refresh] = useState(0)

  const cloudId = cloudLabelToProviderId(provider) ?? 'openai'
  const cloudPresets = DIRECT_API_MODEL_PRESETS[cloudId]
  const cloudEffortOpts = DIRECT_API_EFFORT_OPTIONS[cloudId]
  const invalidCloudModel = model.trim() !== '' && !isSafeAiModelId(model.trim())

  useEffect(() => {
    const stop = new AbortController()
    setModels([])
    setStatus('Probing loopback endpoint…')
    probe(runtime, AbortSignal.any([stop.signal, AbortSignal.timeout(3000)]))
      .then((ids) => {
        setModels(ids)
        setStatus(
          !ids.length
            ? 'No models installed'
            : runtime === 'Ollama'
              ? 'Choose a model · num_ctx ≥ 16384'
              : 'Choose an installed model',
        )
      })
      .catch(() => {
        if (!stop.signal.aborted) setStatus('Unavailable. Start ' + runtime + ' locally and click Probe.')
      })
    return () => stop.abort()
  }, [runtime, retry])

  function connect(nextProvider: string, nextModel: string, nextEffort?: AiEffortLevel) {
    u.connectAiProvider(nextProvider, nextModel, nextEffort)
    u.setPanel('Copilot')
  }

  return (
    <div className="stack">
      <h3 className="flex gap-2 items-center">
        <Monitor />
        Local inference · Air-gapped compatible
      </h3>
      <div className="segment">
        {Object.keys(local).map((p) => (
          <button key={p} className={runtime === p ? 'active' : ''} onClick={() => setRuntime(p)}>
            {p}
          </button>
        ))}
      </div>
      <div className="row">
        <code>{local[runtime]}</code>
        <button onClick={() => refresh(retry + 1)}>
          <RotateCw />
          Probe
        </button>
      </div>
      <small>{status}</small>
      {models.map((m) => (
        <button className="option" key={m} onClick={() => connect(runtime, m)}>
          {m}
          <ChevronRight />
        </button>
      ))}
      <small>Recommended local vision · qwen2.5-vl, qwen3-vl, gemma3, llama3.2-vision</small>
      <h3 className="flex gap-2 items-center mt-2">
        <KeyRound />
        Direct provider API keys
      </h3>
      <select
        aria-label="Cloud provider"
        value={provider}
        onChange={(e) => {
          const nextProvider = e.target.value
          const nextId = cloudLabelToProviderId(nextProvider) ?? 'openai'
          const savedModel = u.aiPrefs.cloudModels[nextId]
          const savedEffort = u.aiPrefs.cloudEfforts[nextId]
          setProvider(nextProvider)
          setKey('')
          setModel(savedModel)
          setEffort(savedEffort)
          setCustomCloudMode(savedModel !== '' && !isPresetModel(DIRECT_API_MODEL_PRESETS[nextId], savedModel))
        }}
      >
        {Object.keys(cloud).map((p) => (
          <option key={p}>{p}</option>
        ))}
      </select>
      <input
        autoComplete="off"
        placeholder="API key"
        type="password"
        value={key}
        onChange={(e) => setKey(e.target.value)}
      />
      <div className="model-picker-grid">
        <label className="model-picker-field">
          <span>Model preset</span>
          <GroupedModelSelect
            presets={cloudPresets}
            value={model}
            customActive={customCloudMode}
            ariaLabel="Cloud model preset"
            onSelect={(nextVal, nextCustom) => {
              setCustomCloudMode(nextCustom)
              if (!nextCustom) {
                setModel(nextVal)
                u.setCloudModel(cloudId, nextVal)
              }
            }}
          />
        </label>
        <label className="model-picker-field">
          <span>Effort</span>
          <EffortSelect
            options={cloudEffortOpts}
            value={effort}
            ariaLabel="Cloud reasoning effort"
            emptyLabel="Model Default"
            onChange={(nextEffort) => {
              setEffort(nextEffort)
              u.setCloudEffort(cloudId, nextEffort)
            }}
          />
        </label>
      </div>
      <input
        className="mono"
        placeholder="Model ID"
        value={model}
        onChange={(e) => {
          const nextVal = e.target.value
          setModel(nextVal)
          setCustomCloudMode(nextVal !== '' && !isPresetModel(cloudPresets, nextVal))
          if (nextVal.trim()) u.setCloudModel(cloudId, nextVal.trim())
        }}
      />
      {invalidCloudModel && (
        <small className="danger">
          Invalid model ID. Start with a letter or digit and use only letters, digits, or . _ : / @ -
        </small>
      )}
      {(provider === 'Anthropic' || provider === 'OpenRouter') && (
        <ClaudeScienceBanner
          provider={provider}
          model={model}
          alwaysShowQuickPicks
          onPickModel={(nextModel) => {
            setCustomCloudMode(false)
            setModel(nextModel)
            u.setCloudModel(cloudId, nextModel)
          }}
        />
      )}
      <p className="small-note">
        <Lock />
        Stored in browser session storage. Requests send the key to {provider} for authentication. API charges
        may apply.
      </p>
      <div className="row">
        <button
          className="primary"
          disabled={u.privacy === 'Air-gapped' || !key.trim() || !model.trim() || invalidCloudModel}
          onClick={() => {
            const trimmed = model.trim()
            sessionStorage.setItem('key-' + provider, key.trim())
            u.setCloudModel(cloudId, trimmed)
            u.setCloudEffort(cloudId, effort)
            connect(provider, trimmed, effort)
          }}
        >
          Use {provider}
        </button>
        <button
          onClick={() => {
            sessionStorage.removeItem('key-' + provider)
            setKey('')
            if (u.provider === provider) u.setProvider('Guided')
            u.notify('Session key cleared')
          }}
        >
          Forget key
        </button>
      </div>
      <button className="secondary" onClick={() => connect('Guided', '')}>
        Use guided local actions
      </button>
    </div>
  )
}

export function Hub({ u }: { u: Studio }) {
  const [tab, set] = useState(0)
  return (
    <div className="stack">
      <div className="segment">
        {['Subscription', 'Local & API keys', 'Privacy Shield'].map((t, i) => (
          <button
            key={i}
            aria-pressed={i === tab}
            className={i === tab ? 'active' : ''}
            onClick={() => set(i)}
          >
            {t}
          </button>
        ))}
      </div>
      {tab === 0 ? (
        <Subscriptions u={u} openLocal={() => set(1)} />
      ) : tab === 1 ? (
        <Direct u={u} />
      ) : (
        <Privacy u={u} />
      )}
      {tab !== 2 && (
        <div className="privacy-strip">
          <strong>
            <ShieldCheck /> Privacy Shield
          </strong>
          <div className="segment">
            {privacyOptions.map((p) => (
              <button
                key={p}
                aria-pressed={u.privacy === p}
                className={u.privacy === p ? 'active' : ''}
                disabled={u.privacyBusy}
                onClick={() => u.setPrivacy(p)}
              >
                {p}
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

const prompts = [
  'Auto-detect lanes & check saturation',
  'Run Reviewer #2 Nature Audit',
  'Quantify colocalization & send to SigCurve',
]

type CopilotTurn = {
  role: 'user' | 'assistant'
  text: string
  parsed?: CopilotTurnResponseV1
}

function guidedWorkflowResponse(
  v: Session,
  q: ReturnType<typeof quantify>,
  auditRules: [string, string, string][],
  kind: 'diagnose' | 'resolve_finding' | 'draft_methods' | 'analysis_coach' | 'explain_roi' | 'nl_recipe',
  extra?: {
    journal?: string
    rules?: [string, string, string][]
    finding?: CopilotAuditFindingSummary
    roiIdx?: number
    instruction?: string
  },
): CopilotTurnResponseV1 {
  const { d, s, ch, wasmSnap } = v
  const sat = wasmSnap?.saturation
  const hist = wasmSnap?.histogram
  const peak = hist?.max ?? q.summary.high
  const satPx = sat?.saturated_pixel_count ?? q.summary.clipped
  const satFrac = sat?.saturated_fraction ?? q.summary.frac
  const measures = mergedMeasures(v, q)

  if (kind === 'diagnose') {
    const actions: CopilotProposedAction[] = []
    const notes: string[] = [
      `Dimensions ${d.width}×${d.height} (${d.sourceDtype}), peak ${peak}, saturated ${satPx} px (${pct(satFrac)}).`,
    ]
    notes.push(d.pixelSize ? 'Scale ' + d.pixelSize + ' µm/px.' : 'Physical calibration missing.')
    const bg = q.rows.find((r, i) => s.rois[i].background && r.sd > 0)
    const signal = q.rows[v.selected]
    notes.push(
      bg && signal && !s.rois[v.selected].background
        ? 'ROI SNR (mean difference / background SD) ' + ((signal.mean - bg.mean) / bg.sd).toFixed(2) + '.'
        : 'Select a signal ROI and mark a background ROI to estimate SNR.',
    )
    notes.push('Biological N unknown. Cells, fields and lanes may share a replicate.')
    if ([4095, 16383].includes(peak) && peak < s.detector) {
      notes.push(
        `Possible ${peak === 4095 ? '12' : '14'}-bit clipping. Verify acquisition settings before changing the ceiling.`,
      )
      actions.push({
        actionId: 'act_ceiling',
        kind: 'set_detector_ceiling',
        title: `Set detector ceiling to ${peak}`,
        rationale: `Matches peak ADU (${peak}) to catch hidden ${peak === 4095 ? '12' : '14'}-bit saturation.`,
        riskLevel: 'quant_param',
        status: 'proposed',
        payload: { ceiling: peak },
      })
    }
    if (d.mode === modes[0]) {
      const isLight = lightBackground(d, s.z, s.polarity, ch)
      notes.push(
        `Band polarity is ${isLight ? 'dark bands on light background' : 'bright bands on dark background'}.`,
      )
      actions.push({
        actionId: 'act_lanes',
        kind: 'run_blot_lanes',
        title: 'Detect blot lanes & bands',
        rationale: 'Runs Viterbi curved-lane tracking on unmodified raw intensities.',
        riskLevel: 'hitl_overlay',
        status: 'proposed',
        payload: {},
      })
    }
    actions.push({
      actionId: 'act_audit',
      kind: 'run_reviewer2_audit',
      title: 'Open Reviewer #2 preflight',
      rationale: 'Verify all 11 integrity checks (INT-001..INT-011) before figure export.',
      riskLevel: 'safe_display',
      status: 'proposed',
      payload: {},
    })
    return {
      schemaVersion: 'copilot-turn-v1',
      summary: notes.join(' '),
      severity: satPx > 0 && d.mode !== modes[3] ? 'warn' : 'info',
      followUps: ['What should I run next?', 'Draft Nature Methods paragraph'],
      toolRequests: [],
      proposedActions: actions,
      parsedFrom: 'structured_json',
    }
  }

  if (kind === 'resolve_finding' && extra?.finding) {
    const f = extra.finding
    const actions: CopilotProposedAction[] = []
    if (f.ruleId === 'INT-007') {
      actions.push({
        actionId: 'act_cvd_lut',
        kind: 'apply_lut',
        title: 'Preview a magenta channel',
        rationale: 'Check the merged palette again after changing this channel.',
        riskLevel: 'safe_display',
        status: 'proposed',
        payload: { lut: 'magenta' },
      })
    }
    if (f.ruleId === 'INT-001' && [4095, 16383].includes(peak) && peak < s.detector) {
      actions.push({
        actionId: 'act_fix_ceiling',
        kind: 'set_detector_ceiling',
        title: `Calibrate ceiling to ${peak}`,
        rationale: 'Aligns detector ceiling with effective acquisition bit depth.',
        riskLevel: 'quant_param',
        status: 'proposed',
        payload: { ceiling: peak },
      })
    }
    actions.push({
      actionId: 'act_recheck',
      kind: 'run_reviewer2_audit',
      title: 'Re-run Reviewer #2 audit',
      rationale: 'Confirm finding status after remediation.',
      riskLevel: 'safe_display',
      status: 'proposed',
      payload: {},
    })
    return {
      schemaVersion: 'copilot-turn-v1',
      summary: [
        f.ruleId,
        extra.journal,
        f.title,
        f.message,
        f.remediation || 'Review the original measurements and document any unresolved limitation.',
      ]
        .filter(Boolean)
        .join(' · '),
      severity: f.severity === 'error' ? 'critical' : 'warn',
      followUps: ['Draft rebuttal/legend disclosure for this finding'],
      toolRequests: [],
      proposedActions: actions,
      parsedFrom: 'structured_json',
    }
  }

  if (kind === 'draft_methods') {
    const c = s.channels[ch] ?? s.channels[0]
    const metricsSummary = Object.entries(measures)
      .map(([k, val]) => `${k} = ${val}`)
      .join(', ')
    const draft = [
      'Methods',
      (d.fixture != null ? 'Synthetic fixture. ' : '') +
        'Pixelogy ' +
        PIXELOGY_VERSION +
        ' recorded ' +
        d.width +
        ' × ' +
        d.height +
        ' px (' +
        d.sourceDtype +
        '), T ' +
        (s.t + 1) +
        ', Z ' +
        (s.z + 1) +
        ', channel ' +
        (ch + 1) +
        '. ' +
        (d.pixelSize ? d.pixelSize + ' µm/px.' : '[Physical calibration = ?]'),
      d.mode === modes[3]
        ? s.stain +
          ' optical density deconvolution, P99 white point, tissue norm ≥0.08, tiers 0.10 / 0.30 / 0.60.'
        : d.mode === modes[1] && wasmSnap?.colocalization
          ? 'Channels ' +
            (s.channelA + 1) +
            ' and ' +
            (s.channelB + 1) +
            ', ' +
            wasmSnap.colocalization.roi_pixel_count +
            ' pixels, 40 Costes permutations, seed ' +
            (d.seed ?? 42) +
            '.'
          : d.mode === modes[2]
            ? 'Nuclear channel ' + (s.nuclear + 1) + ', ' + s.segmentation + ' threshold.'
            : d.mode === modes[0]
              ? s.polarity + ' polarity, ' + s.background + ' background.'
              : s.spheroid
                ? 'Spheroid morphometry.'
                : s.layout + '.',
      'Source SHA-256 ' + (d.sha256 ?? '[unavailable]'),
      'Figure legend',
      (metricsSummary || '[Measurements pending]') +
        '. Display only, ' +
        s.projection +
        ', ' +
        c.lut +
        ', window ' +
        c.min +
        '–' +
        c.max +
        ', gamma ' +
        c.gamma +
        '.',
      '[N = ? biological replicates]',
    ].join('\n')
    return {
      schemaVersion: 'copilot-turn-v1',
      summary: 'Grounded Methods draft ready (fill bracketed placeholders before submission).',
      severity: 'info',
      followUps: ['Export reproducible Python script'],
      toolRequests: [],
      proposedActions: [
        {
          actionId: 'act_py',
          kind: 'export_python',
          title: 'Export standalone Python script',
          rationale: 'Generates zero-lock-in scikit-image/tifffile script matching this session.',
          riskLevel: 'export_handoff',
          status: 'proposed',
          payload: {},
        },
      ],
      draftText: {
        kind: 'methods',
        journalPreset: 'nature',
        text: draft,
        unverifiedPlaceholders: ['[N = ? biological replicates]'],
      },
      parsedFrom: 'structured_json',
    }
  }

  if (kind === 'explain_roi') {
    const idx = extra?.roiIdx ?? v.selected
    const r = s.rois[idx]
    const row = q.rows[idx]
    if (!r || !row) {
      return {
        schemaVersion: 'copilot-turn-v1',
        summary:
          'Select an ROI on the image (or run lane detection) to inspect per-region statistics and outlier checks.',
        severity: 'info',
        followUps: [],
        toolRequests: [],
        proposedActions: [],
        parsedFrom: 'structured_json',
      }
    }
    const clipped = Number.isFinite(d.ceiling) && row.peak >= d.ceiling
    return {
      schemaVersion: 'copilot-turn-v1',
      summary: `${row.label} (${r.w}×${r.h} px, ${row.n} px²): mean = ${row.mean.toFixed(2)}, peak = ${row.peak}, IntDen = ${row.sum.toFixed(0)}${Number.isFinite(row.corrected) ? `, BG-subtracted = ${row.corrected.toFixed(0)}` : ''}. ${clipped ? `Warning: peak hits detector ceiling (${d.ceiling}), which can compress fold-change ratios.` : 'No ceiling hit identified. Linearity requires an independent control.'}`,
      severity: clipped ? 'warn' : 'info',
      followUps: ['Check Reviewer #2 saturation audit'],
      toolRequests: [],
      proposedActions: clipped
        ? [
            {
              actionId: 'act_audit_roi',
              kind: 'run_reviewer2_audit',
              title: 'Inspect INT-001 saturation',
              rationale: 'Verify whether clipped pixels affect quantitative lanes/ROIs.',
              riskLevel: 'safe_display',
              status: 'proposed',
              payload: {},
            },
          ]
        : [],
      parsedFrom: 'structured_json',
    }
  }

  if (kind === 'nl_recipe') {
    const rec = v.recipe()
    return {
      schemaVersion: 'copilot-turn-v1',
      summary: `Compiled current session into RecipeV1 "${rec.name}" (${rec.steps.length} firewall-validated steps). Connect a personal CLI or local Ollama model for custom natural-language recipe editing.`,
      severity: 'info',
      followUps: ['Export Python', 'Export ImageJ Macro'],
      toolRequests: [],
      proposedActions: [
        {
          actionId: 'act_export_py',
          kind: 'export_python',
          title: 'Download Python (.py)',
          rationale: 'Transpiles RecipeV1 to standalone scikit-image/tifffile code.',
          riskLevel: 'export_handoff',
          status: 'proposed',
          payload: {},
        },
        {
          actionId: 'act_export_ijm',
          kind: 'export_ijm',
          title: 'Download ImageJ Macro (.ijm)',
          rationale: 'Transpiles RecipeV1 to hardened headless Fiji macro.',
          riskLevel: 'export_handoff',
          status: 'proposed',
          payload: {},
        },
      ],
      recipeProposal: rec,
      parsedFrom: 'structured_json',
    }
  }

  // analysis_coach
  const nextActions: CopilotProposedAction[] = []
  let coachText = ''
  if (d.mode === modes[0]) {
    coachText =
      'Blot & Gel coach: 1) Auto-detect Viterbi lanes, 2) confirm polarity & sliding-paraboloid BG subtraction, 3) normalize to TPN (JBC preferred over HKP), 4) run Reviewer #2 preflight, 5) hand off biological replicates to SigCurve SuperPlot.'
    nextActions.push(
      {
        actionId: 'coach_lanes',
        kind: 'run_blot_lanes',
        title: 'Run Viterbi lane detection',
        rationale: 'Proposes lane & band overlays for HITL review.',
        riskLevel: 'hitl_overlay',
        status: 'proposed',
        payload: {},
      },
      {
        actionId: 'coach_sigcurve',
        kind: 'handoff_sigcurve',
        title: 'Open SigCurve SuperPlot handoff',
        rationale: 'Aggregate by biological replicate (never cell-pooled p-values).',
        riskLevel: 'export_handoff',
        status: 'proposed',
        payload: {},
      },
    )
  } else if (d.mode === modes[1]) {
    coachText =
      'Fluorescence coach: 1) Choose non-nuclear channel pair (Ch A × Ch B), 2) verify Costes PSF-block p-value & cytofluorogram, 3) scope to an ROI to exclude empty background, 4) send biological replicates to SigCurve.'
    if (d.names.length >= 2)
      nextActions.push({
        actionId: 'coach_coloc',
        kind: 'run_coloc',
        title: 'Run Coloc2',
        rationale: 'Use the selected pair on the raw slice.',
        riskLevel: 'quant_param',
        status: 'proposed',
        payload: { channelA: s.channelA, channelB: s.channelB },
      })
    nextActions.push({
      actionId: 'coach_sig',
      kind: 'handoff_sigcurve',
      title: 'Review the Coloc2 summary in SigCurve',
      rationale: 'Transfers Pearson r / Manders tM1 with biological replicate guard.',
      riskLevel: 'export_handoff',
      status: 'proposed',
      payload: {},
    })
  } else if (d.mode === modes[2]) {
    coachText =
      'Spatial IF coach: 1) Verify nuclear channel segmentation & cell table, 2) inspect Ripley L(r)−r against the pointwise 95% CSR envelope, 3) export lossless FCS 3.1 to FlowCyto for interactive spatial gating.'
    nextActions.push({
      actionId: 'coach_flow',
      kind: 'handoff_flowcyto',
      title: 'Export spatial FCS 3.1 to FlowCyto',
      rationale: 'Preserves CellID, X/Y µm, and per-channel MFI for gate back-sync.',
      riskLevel: 'export_handoff',
      status: 'proposed',
      payload: {},
    })
  } else if (d.mode === modes[3]) {
    coachText =
      'Histology coach: 1) Confirm stain preset (H&E vs H-DAB), 2) inspect Hematoxylin & DAB optical density separation, 3) compare Pixel vs Nuclear H-score (0–300) and Allred (0–8) on the tissue mask.'
    nextActions.push({
      actionId: 'coach_histo',
      kind: 'run_histology',
      title: 'Run H-DAB nuclear scoring',
      rationale: 'Segments Hematoxylin nuclei on the tissue mask for nuclear H-score & Allred.',
      riskLevel: 'quant_param',
      status: 'proposed',
      payload: { stain: 'H-DAB', scoring: 'Nuclear' },
    })
  } else {
    coachText =
      'Colony & Wound coach: 1) Select plate layout (Single Dish vs 6-Well), 2) tune Rim % (8–12%) to exclude meniscus glare, 3) inspect wound closure velocity & R², 4) transfer replicate summaries to SigCurve.'
    nextActions.push({
      actionId: 'coach_assay_sig',
      kind: 'handoff_sigcurve',
      title: 'Send assay metrics to SigCurve',
      rationale: 'Prepares SuperPlot / 4PL dose-response handoff.',
      riskLevel: 'export_handoff',
      status: 'proposed',
      payload: {},
    })
  }
  const openFlags = auditRules.filter(([, st]) => st !== 'pass').length
  return {
    schemaVersion: 'copilot-turn-v1',
    summary: `${coachText} (${openFlags} open preflight item${openFlags === 1 ? '' : 's'}).`,
    severity: 'info',
    followUps: ['Diagnose image quality', 'Draft Methods paragraph'],
    toolRequests: [],
    proposedActions: nextActions,
    parsedFrom: 'structured_json',
  }
}

export function Copilot({ u, v }: { u: Studio; v?: Session }) {
  const provider = activeProvider(u.provider, u.privacy)
  const guided = provider === 'Guided'
  const isPersonalCli = Object.hasOwn(personalClis, provider)
  const [turns, setTurns] = useState<CopilotTurn[]>([]),
    [text, write] = useState('')
  const [png, setPng] = useState(''),
    [vision, setVision] = useState(false),
    [busy, setBusy] = useState(false),
    [streamPhase, setStreamPhase] = useState('Thinking…'),
    [streamText, setStreamText] = useState(''),
    [elapsedMs, setElapsedMs] = useState(0),
    [customCopilotModel, setCustomCopilotModel] = useState(false)
  const activeReqIdRef = useRef<string | null>(null)
  const streamReplyRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    setCustomCopilotModel(false)
  }, [provider])

  useEffect(() => {
    if (!isTauriDesktop()) return
    let disposed = false
    let unlisten: (() => void) | null = null
    void listenPersonalAiStream((ev) => {
      if (disposed || !activeReqIdRef.current || ev.requestId !== activeReqIdRef.current) return
      if (ev.kind === 'status' && ev.phase) {
        setStreamPhase(ev.phase)
      } else if (ev.kind === 'tool_start') {
        setStreamPhase(ev.tool ? `Running ${ev.tool}…` : (ev.phase ?? 'Running tool…'))
      } else if (ev.kind === 'delta' && ev.text) {
        setStreamPhase('Responding…')
        setStreamText((prev) => prev + ev.text)
      }
    }).then((fn) => {
      if (disposed) fn()
      else unlisten = fn
    })
    return () => {
      disposed = true
      unlisten?.()
    }
  }, [])

  useEffect(() => {
    if (!busy) {
      setElapsedMs(0)
      return
    }
    const started = performance.now()
    setElapsedMs(0)
    const id = window.setInterval(() => {
      setElapsedMs(Math.max(0, performance.now() - started))
    }, 100)
    return () => window.clearInterval(id)
  }, [busy])

  const latestAnswer = useRef<HTMLDivElement>(null)
  useEffect(() => {
    latestAnswer.current?.scrollIntoView({ block: 'nearest' })
  }, [turns])
  useEffect(() => {
    if (busy && streamText) {
      streamReplyRef.current?.scrollIntoView({ block: 'nearest' })
    }
  }, [busy, streamText])
  const allow = u.privacy !== 'Metrics only' && !isPersonalCli && !guided && !u.privacyBusy
  const request = useRef<AbortController | null>(null)
  const handledQuestion = useRef<Studio['question']>(undefined)

  useEffect(() => () => request.current?.abort(), [u.privacy])

  useEffect(() => {
    let live = true
    setPng('')
    if (v && vision && allow) {
      void preview(v.d, v.s, 512, true, [], stainPlane(v))
        .then((image) => {
          if (live) setPng(image)
        })
        .catch(() => {
          if (live) setPng('')
        })
    }
    return () => {
      live = false
    }
  }, [v?.s, v?.d, v?.wasmSnap, v?.split, vision, allow])

  const tokenBudget = useMemo(() => {
    if (!v) return null
    const satFrac = v.wasmSnap?.saturation?.saturated_fraction ?? 0
    return previewBudgetMeta(v.d, v.s, v.ch, satFrac)
  }, [v?.d, v?.s, v?.ch, v?.wasmSnap?.saturation?.saturated_fraction])

  async function runWorkflow(
    kind: 'diagnose' | 'resolve_finding' | 'draft_methods' | 'analysis_coach' | 'explain_roi' | 'nl_recipe',
    displayLabel: string,
    extra?: {
      journal?: string
      rules?: [string, string, string][]
      finding?: CopilotAuditFindingSummary
      roiIdx?: number
      instruction?: string
    },
  ) {
    if (!v || busy || u.privacyBusy) return
    setTurns((prev) => [...prev, { role: 'user', text: displayLabel }])
    const q = quantify(v.d, v.s, v.ch, v.scope)
    const auditRules = extra?.rules ?? audit(v.d, v.s)

    if (guided) {
      const parsed = guidedWorkflowResponse(v, q, auditRules, kind, extra)
      setTurns((prev) => [...prev, { role: 'assistant', text: parsed.summary, parsed }])
      return
    }

    const privacyTier = toPrivacyTier(u.privacy)
    const ctx = buildSessionCopilotContext(v, q, auditRules, extra?.journal)
    const bundle =
      kind === 'diagnose'
        ? buildDiagnoseImagePrompt(ctx, privacyTier)
        : kind === 'resolve_finding' && extra?.finding
          ? buildResolveFindingPrompt(ctx, extra.finding, privacyTier)
          : kind === 'draft_methods'
            ? buildDraftMethodsPrompt(ctx, { kind: 'methods' }, privacyTier)
            : kind === 'explain_roi'
              ? buildExplainRoiPrompt(ctx, extra?.roiIdx ?? v.selected, privacyTier)
              : kind === 'nl_recipe'
                ? buildNlRecipePrompt(ctx, extra?.instruction ?? displayLabel, privacyTier)
                : buildAnalysisCoachPrompt(ctx, privacyTier)

    const reqId = `px-wf-${Date.now().toString(36)}`
    activeReqIdRef.current = reqId
    setStreamText('')
    setStreamPhase('Thinking…')
    setBusy(true)
    const controller = new AbortController()
    request.current = controller
    try {
      const raw = await chat(
        provider,
        u.model,
        u.privacy,
        bundle.userPrompt +
          (kind === 'draft_methods'
            ? ' Include both Methods and a Figure Legend, the complete source SHA-256 if available and [N = ? biological replicates]. Treat scores as exploratory.'
            : kind === 'resolve_finding'
              ? ' Distinguish local audit findings from journal requirements. Cite a verifiable policy source or mark the policy unverified.'
              : kind === 'nl_recipe'
                ? ' Use only active-source edits. Supported step parameters include audit.checkSaturation (ceiling), quant.colocalization (zero-based channel1, channel2), segment.threshold (stain, scoring), quant.colony (rim), quant.spheroid.'
                : ' '),
        vision && allow ? png : undefined,
        controller.signal,
        undefined,
        { systemPrompt: bundle.systemPrompt, maxTokens: 1600, effort: u.effort, requestId: reqId },
      )
      const parsed = parseCopilotTurnResponse(raw)
      if (parsed.draftText && !parsed.draftText.text.includes('[N = ? biological replicates]')) {
        parsed.draftText.text += '\n[N = ? biological replicates]'
        parsed.draftText.unverifiedPlaceholders.push('[N = ? biological replicates]')
      }
      setTurns((prev) => [...prev, { role: 'assistant', text: parsed.summary, parsed }])
    } catch (e) {
      const fallback = e instanceof Error ? e.message : 'Request failed.'
      setTurns((prev) => [...prev, { role: 'assistant', text: fallback }])
    } finally {
      activeReqIdRef.current = null
      setStreamText('')
      setBusy(false)
    }
  }

  async function run(prompt: string, localAction = false) {
    if (!v || !prompt || busy || u.privacyBusy) return
    write('')
    setTurns((m) => [...m, { role: 'user', text: prompt }])
    const q = quantify(v.d, v.s, v.ch, v.scope)
    const rustSat = v.wasmSnap?.saturation
    const facts = {
      ...mergedMeasures(v, q),
      slice: v.s.z + 1,
      timepoint: v.s.t + 1,
      peak: v.wasmSnap?.histogram?.max ?? q.summary.high,
      clipped: rustSat
        ? `${rustSat.saturated_pixel_count} px (${pct(rustSat.saturated_fraction)})`
        : Number.isFinite(v.d.ceiling)
          ? pct(q.summary.frac)
          : 'unknown',
    }
    const dispatch = guided || localAction
    let answer = ''
    let parsed: CopilotTurnResponseV1 | undefined
    if (dispatch && /lane|band/i.test(prompt)) {
      if (v.d.mode !== modes[0]) {
        answer = 'Choose a blot or gel for lane detection.'
      } else {
        try {
          const regions = await detectLanesWasm(v.d, v.s.z, v.s, v.ch)
          v.propose(regions)
          answer =
            regions.filter((r) => r.kind === 'Lane').length +
            ' candidate lanes (' +
            (v.d.groundTruth?.lane_centers_x ? 'fixture centers supplied' : 'review geometry') +
            '). ' +
            facts.clipped +
            ' at the detector ceiling across this channel.'
        } catch (e) {
          answer = 'Lane detection failed: ' + (e instanceof Error ? e.message : String(e))
        }
      }
    } else if (dispatch && /audit|reviewer/i.test(prompt)) {
      const findings = audit(v.d, v.s).filter(([, status]) => status !== 'pass')
      answer = 'Preflight flags · ' + findings.map(([title]) => title).join(', ') + '. Review before export.'
    } else if (dispatch && /coloc/i.test(prompt)) {
      const rustColoc = v.wasmSnap?.colocalization
      answer = rustColoc
        ? `Rust WASM Coloc2 · Pearson r = ${rustColoc.pearson_r.toFixed(4)}, Manders tM1 = ${rustColoc.manders_tm1.toFixed(3)}, Costes p = ${rustColoc.costes_p_value.toFixed(4)}. Confirm biological replicate in SigCurve before transfer.`
        : Number.isFinite(q.r)
          ? 'Pearson r = ' +
            q.r.toFixed(4) +
            ' across the first two raw channels. Confirm the replicate in SigCurve before transfer.'
          : 'Two varying channels are required.'
    } else if (guided) {
      answer =
        'Guided mode · ' +
        Object.entries(facts)
          .map(([k, value]) => k + ' ' + value)
          .join(' · ')
    } else {
      const reqId = `px-chat-${Date.now().toString(36)}`
      activeReqIdRef.current = reqId
      setStreamText('')
      setStreamPhase('Thinking…')
      setBusy(true)
      const controller = new AbortController()
      request.current = controller
      try {
        const historyText = turns
          .slice(-4)
          .map((t) => t.text)
          .concat(prompt)
          .join('\n')
        const raw = await chat(
          provider,
          u.model,
          u.privacy,
          historyText,
          vision && allow ? png : undefined,
          controller.signal,
          facts,
          { effort: u.effort, requestId: reqId },
        )
        const parsedTurn = parseCopilotTurnResponse(raw)
        answer = parsedTurn.summary
        if (parsedTurn.parsedFrom === 'structured_json') {
          parsed = parsedTurn
        }
      } catch (e) {
        answer = e instanceof Error ? e.message : 'Request failed.'
      } finally {
        activeReqIdRef.current = null
        setStreamText('')
        setBusy(false)
      }
    }
    setTurns((m) => [...m, { role: 'assistant', text: answer, parsed }])
  }

  // Handle contextual deep-links from Reports.tsx ("Ask AI" on INT-001..INT-011) and ROI Manager
  useEffect(() => {
    if (!v || u.privacyBusy || !u.question || u.question === handledQuestion.current) return
    handledQuestion.current = u.question
    const q = u.question
    if (q.kind === 'finding') {
      const [title, status, message] = q.rules[q.index]
      const ruleId = 'INT-' + String(q.index + 1).padStart(3, '0')
      void runWorkflow('resolve_finding', 'Resolve ' + ruleId + ' · ' + title, {
        journal: q.journal,
        rules: q.rules,
        finding: {
          ruleId,
          title,
          severity: status === 'error' ? 'error' : 'warning',
          message,
          remediation: q.remediation,
        },
      })
    } else void runWorkflow('explain_roi', 'Explain ROI ' + (q.index + 1), { roiIdx: q.index })
  }, [u.question, v, u.privacyBusy])

  const pending = v?.pending ?? []
  const proposal = {
    stepId: 'candidate',
    op: 'overlay.propose',
    inputs: ['source'],
    params: { status: 'proposed', regions: pending },
  }
  const availableDesktopClis =
    u.privacy === 'Air-gapped'
      ? []
      : u.detected.filter(
          (c): c is 'claude' | 'codex' | 'gemini' => c === 'claude' || c === 'codex' || c === 'gemini',
        )

  const activeCliId = cliLabelToId(provider)
  const activeCloudId = cloudLabelToProviderId(provider)
  const activeIsLocal = Object.hasOwn(local, provider)
  const copilotModelPresets: ReadonlyArray<AiModelPreset> = useMemo(() => {
    if (activeCliId) return CLI_MODEL_PRESETS[activeCliId]
    if (activeCloudId) return DIRECT_API_MODEL_PRESETS[activeCloudId]
    if (activeIsLocal) {
      const detectedOpts: AiModelPreset[] = (provider === 'Ollama' ? u.ollama : []).map((name) => ({
        value: name,
        label: name,
        group: 'Installed locally',
      }))
      const seen = new Set(detectedOpts.map((o) => o.value))
      const extras = LOCAL_VISION_MODEL_PRESETS.filter((p) => !seen.has(p.value))
      return [...detectedOpts, ...extras]
    }
    return []
  }, [activeCliId, activeCloudId, activeIsLocal, provider, u.ollama])

  const copilotEffortOptions: ReadonlyArray<AiEffortOption> = activeCliId
    ? CLI_EFFORT_OPTIONS[activeCliId]
    : activeCloudId
      ? DIRECT_API_EFFORT_OPTIONS[activeCloudId]
      : []

  const showCopilotCustomInput =
    !guided &&
    (customCopilotModel ||
      (u.model !== '' && !isPresetModel(copilotModelPresets, u.model)))
  const invalidCopilotModel = !guided && u.model.trim() !== '' && !isSafeAiModelId(u.model.trim())
  const missingRequiredModel = !guided && !activeCliId && u.model.trim() === ''
  const modelReady = !invalidCopilotModel && !missingRequiredModel

  const activeModelSummary = guided
    ? 'Guided local actions · no model'
    : (u.model.trim() || 'CLI Default') +
      (u.effort !== 'default' ? ` · effort: ${u.effort}` : activeCliId ? ' · Personal CLI' : '')

  return (
    <div className="stack">
      <button className="option" onClick={() => u.setPanel('AI Studio')}>
        <Plug />
        <div>
          <strong>{guided ? 'Connect your AI' : provider}</strong>
          <small>{activeModelSummary}</small>
        </div>
        <ChevronRight />
      </button>
      {!guided && (
        <div className="card stack">
          <div className="model-picker-grid">
            <label className="model-picker-field">
              <span>Model</span>
              <GroupedModelSelect
                presets={copilotModelPresets}
                value={u.model}
                customActive={customCopilotModel}
                ariaLabel="Copilot model"
                onSelect={(nextVal, nextCustom) => {
                  setCustomCopilotModel(nextCustom)
                  if (!nextCustom) u.setModel(nextVal)
                }}
              />
            </label>
            <label className="model-picker-field">
              <span>Effort</span>
              <EffortSelect
                options={copilotEffortOptions}
                value={u.effort}
                ariaLabel="Copilot reasoning effort"
                emptyLabel={activeCliId === 'gemini' ? 'Default (CLI N/A)' : 'Model Default'}
                onChange={(nextEffort) => u.setEffort(nextEffort)}
              />
            </label>
          </div>
          {showCopilotCustomInput && (
            <input
              className="mono"
              aria-label="Custom Copilot model ID"
              placeholder={
                activeCliId === 'claude' || activeCloudId === 'anthropic'
                  ? 'Custom model ID (e.g. claude-sonnet-5-5, claude-opus-5)'
                  : 'Custom model ID'
              }
              value={u.model}
              onChange={(e) => u.setModel(e.target.value)}
            />
          )}
          {invalidCopilotModel && (
            <small className="danger">
              Invalid model ID. Start with a letter or digit and use only letters, digits, or . _ : / @ -
            </small>
          )}
          <ClaudeScienceBanner
            provider={provider}
            model={u.model}
            onPickModel={(nextModel) => {
              setCustomCopilotModel(false)
              u.setModel(nextModel)
            }}
          />
        </div>
      )}
      {guided && (availableDesktopClis.length > 0 || u.ollama.length > 0) && (
        <div className="card stack">
          <div className="row">
            <strong className="flex items-center gap-1">
              <Terminal size={13} />
              Local tools · use your existing sign-in
            </strong>
          </div>
          <div className="flex gap-1 flex-wrap">
            {availableDesktopClis.map((cli) => (
              <button
                key={cli}
                className="secondary"
                onClick={() => {
                  u.connectAiProvider(cliToolLabel(cli))
                }}
              >
                Activate {cli}
              </button>
            ))}
            {u.ollama.slice(0, 2).map((m) => (
              <button
                key={m}
                className="secondary"
                onClick={() => {
                  u.connectAiProvider('Ollama', m)
                }}
              >
                Ollama · {m}
              </button>
            ))}
          </div>
        </div>
      )}
      {!v ? (
        <>
          <p>Open an image to inspect measurements and review overlay proposals.</p>
          <button className="primary" onClick={() => u.load(0)}>
            Try Western Blot Dilution
          </button>
        </>
      ) : (
        <>
          <div className="row">
            <h4>Scientific help</h4>
            <button onClick={() => u.setPanel('Figure composer')}>Figure composer</button>
          </div>
          <div className="flex gap-1 flex-wrap">
            <button
              className="secondary"
              disabled={busy || u.privacyBusy || !modelReady || (vision && allow && !png)}
              onClick={() => void runWorkflow('diagnose', 'Diagnose image quality & ceilings')}
            >
              <MessageSquare size={12} />
              Diagnose image
            </button>
            <button className="secondary" onClick={() => u.setPanel('Reviewer #2')}>
              Resolve Reviewer #2
            </button>
            <button
              className="secondary"
              disabled={busy || u.privacyBusy || !modelReady || (vision && allow && !png)}
              onClick={() => void runWorkflow('analysis_coach', 'What should I run next?')}
            >
              Analysis coach
            </button>
            <button
              className="secondary"
              disabled={busy || u.privacyBusy || !modelReady || (vision && allow && !png)}
              aria-label="Draft Methods"
              onClick={() => void runWorkflow('draft_methods', 'Draft Methods & Legend')}
            >
              <span>Draft Methods</span> &amp; Legend
            </button>
            {v.selected >= 0 && v.s.rois[v.selected] && (
              <button
                className="secondary"
                disabled={busy || u.privacyBusy || !modelReady || (vision && allow && !png)}
                onClick={() =>
                  void runWorkflow('explain_roi', `Explain selected ROI ${v.selected + 1}`, {
                    roiIdx: v.selected,
                  })
                }
              >
                Explain ROI
              </button>
            )}
            <button
              className="secondary"
              disabled={busy || u.privacyBusy || !modelReady || (vision && allow && !png)}
              onClick={() =>
                void runWorkflow('nl_recipe', text.trim() || 'Compile session RecipeV1 & code', {
                  instruction: text.trim() || undefined,
                })
              }
            >
              <CodeXml size={12} />
              NL → Recipe
            </button>
          </div>
          <h4>Local analysis actions</h4>
          {prompts
            .filter(
              (_, index) =>
                index === 1 ||
                (index === 0 && v.d.mode === modes[0]) ||
                (index === 2 && v.d.mode === modes[1]),
            )
            .map((p) => (
              <motion.button
                key={p}
                className="option"
                initial={{ opacity: 0, x: 8 }}
                animate={{ opacity: 1, x: 0 }}
                transition={spring}
                onClick={() => run(p, true)}
              >
                {p}
                <ChevronRight />
              </motion.button>
            ))}
          <Toggle on={vision && allow} disabled={!allow} change={setVision}>
            Annotated preview · 512 px
          </Toggle>
          {tokenBudget && (
            <small className="mono">
              {guided
                ? 'Connect a provider to send text and measurements.'
                : isPersonalCli
                  ? 'Numeric context pack active (personal CLI stdin mode)'
                  : allow
                    ? `Budget · ${tokenBudget.previewWidthPx}×${tokenBudget.previewHeightPx}px (~${tokenBudget.estimatedVisionTokens.openaiHighDetail} OAI / ~${tokenBudget.estimatedVisionTokens.anthropicClaude} Claude / ${tokenBudget.estimatedVisionTokens.googleGemini} Gemini tok)`
                    : 'PRIVACY_PIXEL_REDACTED · pixel previews disabled under Metrics-Only'}
            </small>
          )}
          {allow && vision && png && <img className="rounded-lg" src={png} alt="Annotated preview" />}
          {turns.map((turn, i) => (
            <div key={i} className={turn.role === 'user' ? 'message' : 'stack'}>
              {turn.role === 'user' ? (
                turn.text
              ) : (
                <>
                  <div ref={i === turns.length - 1 ? latestAnswer : null} className="reply">
                    {turn.text}
                  </div>
                  {turn.parsed?.proposedActions.map((act, j) =>
                    turn.parsed?.recipeProposal &&
                    ['apply_recipe', 'export_python', 'export_ijm'].includes(act.kind) ? null : (
                      <Proposal key={j} v={v} action={act} />
                    ),
                  )}
                  {turn.parsed?.draftText && (
                    <div className="card stack">
                      <div className="row">
                        <strong>Draft · {turn.parsed.draftText.kind.replace('_', ' ')}</strong>
                        <button
                          className="secondary"
                          onClick={() => copy(turn.parsed!.draftText!.text, u.notify)}
                        >
                          <Copy size={12} />
                          Copy
                        </button>
                      </div>
                      <pre>{turn.parsed.draftText.text}</pre>
                      {turn.parsed.draftText.unverifiedPlaceholders.length > 0 && (
                        <small className="amber">
                          Fill before submission: {turn.parsed.draftText.unverifiedPlaceholders.join(', ')}
                        </small>
                      )}
                    </div>
                  )}
                  {turn.parsed?.recipeProposal && <Proposal recipe={turn.parsed.recipeProposal} v={v} />}
                </>
              )}
            </div>
          ))}
          {!!pending.length && (
            <motion.div
              className="card stack"
              initial={{ scale: 0.99 }}
              animate={{ scale: 1 }}
              transition={spring}
            >
              <strong className="amber">
                <Plug /> Proposed · {pending.length} regions
              </strong>
              <details>
                <summary>RecipeV1 · preview step</summary>
                <pre>{JSON.stringify(proposal, null, 2)}</pre>
              </details>
              <div className="row">
                <button
                  className="primary"
                  onClick={() => {
                    v.review(true)
                    u.notify('Overlay accepted')
                  }}
                >
                  <Check />
                  Accept
                </button>
                <button
                  onClick={() =>
                    v.propose(
                      pending.map((r: Roi) => ({ ...r, x: clamp(r.x + 2, 0, v.d.width - r.w) })),
                      true,
                    )
                  }
                >
                  Nudge +2
                </button>
                <button onClick={() => v.review(false)}>
                  <X />
                  Reject
                </button>
              </div>
            </motion.div>
          )}
          {turns.some((m) => m.role === 'assistant' && m.text.includes('Preflight flags')) && (
            <button className="secondary" onClick={() => u.setPanel('Reviewer #2')}>
              See audit
            </button>
          )}
          {turns.some((m) => m.role === 'assistant' && m.text.includes('Pearson r =')) && (
            <button className="secondary" onClick={() => u.handoff(0)}>
              Review SigCurve handoff
            </button>
          )}
          {busy && (() => {
            const trimmedStream = streamText.trimStart()
            const isStructuredStream = trimmedStream.startsWith('{') || trimmedStream.startsWith('```')
            const phaseLabel =
              isStructuredStream && streamText.length > 0
                ? `Formatting structured response (${streamText.length} chars)…`
                : streamPhase
            return (
              <div className="stack" style={{ gap: 8 }}>
                <div className="ai-thinking-bar" role="status" aria-live="polite">
                  <span className="ai-thinking-dots" aria-hidden="true">
                    <span />
                    <span />
                    <span />
                  </span>
                  <span className="ai-thinking-phase">
                    <strong>{provider}</strong> · {phaseLabel}
                  </span>
                  <span className="ai-thinking-timer mono">{(elapsedMs / 1000).toFixed(1)}s</span>
                </div>
                {streamText && !isStructuredStream && (
                  <div ref={streamReplyRef} className="reply ai-reply-streaming">
                    {streamText}
                    <span className="ai-stream-cursor" aria-hidden="true" />
                  </div>
                )}
              </div>
            )
          })()}
          <small>
            {u.privacy} ·{' '}
            {guided
              ? 'Built-in deterministic actions only'
              : 'Your text, recent chat and numeric summary go to ' +
                provider +
                (vision && allow ? ' with 512 px preview' : '')}
          </small>
          <form
            className="row"
            onSubmit={(e) => {
              e.preventDefault()
              void run(text.trim())
            }}
          >
            <input
              placeholder={guided ? 'Ask for an audit or metrics' : 'Ask ' + provider}
              className="grow"
              value={text}
              onChange={(e) => write(e.target.value)}
            />
            <button
              className="primary"
              disabled={!text.trim() || busy || !modelReady || (vision && allow && !png)}
              aria-label="Send prompt"
            >
              <Send />
            </button>
          </form>
        </>
      )}
    </div>
  )
}
