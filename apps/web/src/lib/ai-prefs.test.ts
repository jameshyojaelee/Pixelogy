import { beforeEach, describe, expect, it } from 'vitest'
import {
  AI_PREFS_STORAGE_KEY,
  defaultStoredAiPrefs,
  getSavedEffortForProvider,
  getSavedModelForProvider,
  loadStoredAiPrefs,
  saveStoredAiPrefs,
  updateSavedEffortForProvider,
  updateSavedModelForProvider,
} from './aiPrefs'
import { getClaudeScienceNotice } from '@pixelogy/core'

class MemoryStorage implements Storage {
  private map = new Map<string, string>()
  get length() {
    return this.map.size
  }
  clear() {
    this.map.clear()
  }
  getItem(key: string) {
    return this.map.get(key) ?? null
  }
  key(index: number) {
    return Array.from(this.map.keys())[index] ?? null
  }
  removeItem(key: string) {
    this.map.delete(key)
  }
  setItem(key: string, value: string) {
    this.map.set(key, value)
  }
}

describe('AI model & effort preferences persistence', () => {
  beforeEach(() => {
    Object.defineProperty(globalThis, 'localStorage', {
      value: new MemoryStorage(),
      configurable: true,
      writable: true,
    })
  })

  it('defaults Anthropic and OpenRouter to Claude Sonnet 5.5 while leaving CLI defaults empty until pinned', () => {
    const prefs = loadStoredAiPrefs()
    expect(prefs.cloudModels.anthropic).toBe('claude-sonnet-5-5')
    expect(prefs.cloudModels.openrouter).toBe('anthropic/claude-sonnet-5-5')
    expect(prefs.cloudModels.openai).toBe('gpt-5.4')
    expect(prefs.cloudModels.gemini).toBe('gemini-3.8-flash')
    expect(prefs.cliModels.claude).toBe('')
    expect(prefs.cliEfforts.claude).toBe('default')
  })

  it('persists Claude 5.5 / 5 model and effort selections across reload and normalizes unsupported efforts', () => {
    let prefs = defaultStoredAiPrefs()
    prefs = updateSavedModelForProvider(prefs, 'Claude CLI (Sub)', 'claude-opus-5-5')
    prefs = updateSavedEffortForProvider(prefs, 'Claude CLI (Sub)', 'high')
    prefs = updateSavedModelForProvider(prefs, 'Anthropic', 'claude-sonnet-5')
    prefs = updateSavedEffortForProvider(prefs, 'Anthropic', 'minimal') // unsupported for Anthropic -> normalizes to default
    prefs = updateSavedModelForProvider(prefs, 'Ollama', 'qwen2.5vl:7b')
    saveStoredAiPrefs(prefs)

    const reloaded = loadStoredAiPrefs()
    expect(getSavedModelForProvider(reloaded, 'Claude CLI (Sub)')).toBe('claude-opus-5-5')
    expect(getSavedEffortForProvider(reloaded, 'Claude CLI (Sub)')).toBe('high')
    expect(getSavedModelForProvider(reloaded, 'Anthropic')).toBe('claude-sonnet-5')
    expect(getSavedEffortForProvider(reloaded, 'Anthropic')).toBe('default')
    expect(getSavedModelForProvider(reloaded, 'Ollama')).toBe('qwen2.5vl:7b')

    expect(getClaudeScienceNotice('Claude CLI (Sub)', 'claude-opus-5-5')).toBeNull()
    expect(getClaudeScienceNotice('Anthropic', 'claude-sonnet-5')).toBeNull()
    expect(getClaudeScienceNotice('Anthropic', 'claude-opus-5-6')?.severity).toBe('warn')
  })

  it('recovers cleanly from corrupted localStorage entries', () => {
    localStorage.setItem(AI_PREFS_STORAGE_KEY, '{not-valid-json')
    const recovered = loadStoredAiPrefs()
    expect(recovered).toEqual(defaultStoredAiPrefs())
  })
})
