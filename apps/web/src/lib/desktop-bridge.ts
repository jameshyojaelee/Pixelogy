import type { PrivacyTier } from '@pixelogy/data'

type Invoke = <T>(command: string, args?: Record<string, unknown>) => Promise<T>
type Host = Window & {
  __TAURI__?: { core?: { invoke?: Invoke } }
  __TAURI_INTERNALS__?: { invoke?: Invoke }
}
function transport() {
  if (typeof window === 'undefined') return
  const host = window as Host
  return host.__TAURI__?.core?.invoke ?? host.__TAURI_INTERNALS__?.invoke
}
export function isTauriDesktop() {
  return !!transport()
}
async function invoke<T>(command: string, args?: Record<string, unknown>): Promise<T | null> {
  const send = transport()
  return send ? send<T>(command, args) : null
}

type Tool = 'claude' | 'codex' | 'gemini' | 'ollama'
type Tools = { personal_ai_clis: { tool: Tool; available: boolean }[] }
type Request = {
  system_prompt?: string
  tool: Tool
  prompt: string
  privacy_tier: PrivacyTier
  model?: string
}
type Reply = { executed: boolean; exit_code: number | null; stdout: string; stderr: string }

export const invokeDetectExternalTools = () => invoke<Tools>('detect_external_tools')
export const invokeRunPersonalAiCli = (request: Request) =>
  invoke<Reply>('run_personal_ai_cli', {
    request: { ...request, has_image_attachment: false, image_path: null },
  })
export const invokeGetPrivacyTier = () => invoke<PrivacyTier>('get_privacy_tier')
export const invokeSetPrivacyTier = (tier: PrivacyTier) => invoke<PrivacyTier>('set_privacy_tier', { tier })
export const invokeGetDesktopRuntimeInfo = () =>
  invoke<{ version: string; mcp_url: string; ws_url: string }>('get_desktop_runtime_info')
export const invokeOpenGuideWindow = (chapter?: string) =>
  invoke<void>('open_guide_window', { chapter: chapter ?? null })
export async function invokeSaveExportFile(
  name: string,
  bytes: Uint8Array,
): Promise<{ path: string; byte_len: number; sha256: string } | 'cancelled' | null> {
  if (!isTauriDesktop()) return null
  // Encode in multiples of three to avoid padding inside the payload.
  const encoded: string[] = []
  for (let i = 0; i < bytes.length; i += 24576)
    encoded.push(btoa(String.fromCharCode(...bytes.subarray(i, i + 24576))))
  const result = await invoke<{ path: string; byte_len: number; sha256: string } | null>('save_export_file', {
    suggestedName: name,
    bytesBase64: encoded.join(''),
    destinationPath: null,
  })
  return result ?? 'cancelled'
}
