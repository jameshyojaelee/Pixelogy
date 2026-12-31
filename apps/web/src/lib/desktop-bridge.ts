import type { DecodedImageSummary, PrivacyTier, RawProvenance } from '@pixelogy/data'

type Invoke = <T>(command: string, args?: Record<string, unknown>) => Promise<T>
type Listen = <T = unknown>(
  event: string,
  handler: (ev: { payload: T }) => void,
) => Promise<() => void>

export interface SafeAreaInsets {
  top: number
  right: number
  bottom: number
  left: number
}

export interface OsiHostContext {
  readonly schemaVersion: 1
  readonly hostVersion: string
  readonly platform: 'macos' | 'windows' | 'linux' | 'ios' | 'ipados'
  readonly studioSlug: string
  readonly vaultRoot: string
  readonly safeAreaInsets: SafeAreaInsets
  readonly applePencilConnected: boolean
  readonly pendingOpenFile?: string | null
  readonly pendingHandoffId?: string | null
  readonly returnToHub: () => void
  readonly openStudio: (
    slug: string,
    options?: { handoffId?: string; filePath?: string },
  ) => Promise<void>
}

export interface PickedFile {
  path: string
  name: string
  extension: string
  sizeBytes: number
}

export interface LabImageCaptureOptions {
  format?: 'dng' | 'tiff' | 'png'
  lockExposure?: boolean
  showAlignmentGrid?: boolean
  label?: string
}

export interface LabImageCaptureResult {
  path: string
  name: string
  width: number
  height: number
  bitDepth: number
  format: string
  sha256: string
}

export interface HandoffPayload {
  handoffId: string
  fromStudio: string
  toStudio: string
  mimeType: string
  label: string
  fileName: string
  filePath: string
  createdAtIso: string
  metadata?: Record<string, unknown>
}

export type HapticStyle = 'light' | 'medium' | 'heavy' | 'selection' | 'success' | 'warning'

export interface LoadedAssetResponse {
  asset_id: string
  source_path: string | null
  fixture_id: string | null
  summary: DecodedImageSummary
  provenance: RawProvenance
  plane_url_template: string
  tile_url_template: string
  companion_asset_ids: string[]
  ground_truth: Record<string, unknown> | null
}

export interface FlushCachesReport {
  evicted_assets: number
  freed_bytes: number
}

export interface PluginRuntimeInfo {
  plugin_name: string
  version: string
  os: string
  arch: string
  bioimg_scheme: string
  bioimg_base_url: string
  max_concurrent_bioimg_workers: number
  max_concurrent_bioimg_planes: number
  max_cache_bytes: number
  cached_assets: number
  cached_bytes: number
  privacy_tier: PrivacyTier
  ios_mobile_budget: boolean
}

export interface PyramidLevelInfo {
  level: number
  width: number
  height: number
  downsample: number
  tile_width: number
  tile_height: number
  tile_size: number
  samples_per_pixel: number
  effective_bit_depth: number
}

type HostWindow = Window & {
  __OSI_HOST__?: OsiHostContext
  __TAURI__?: { core?: { invoke?: Invoke }; event?: { listen?: Listen } }
  __TAURI_INTERNALS__?: { invoke?: Invoke }
}

const PIXELOGY_PLUGIN_PREFIX = 'plugin:pixelogy|'
const OSI_PLATFORM_PREFIX = 'plugin:osi-platform|'

export const PIXELOGY_PICK_EXTENSIONS = [
  'tif',
  'tiff',
  'btf',
  'ome',
  'czi',
  'nd2',
  'lif',
  'scn',
  'lsm',
  'oir',
  'vsi',
  'oib',
  'svs',
  'ndpi',
  'mrxs',
  'qptiff',
  'gel',
  'dcm',
  'nii',
  'dng',
  'png',
  'jpg',
  'jpeg',
  'gif',
  'bmp',
  'avi',
  'mp4',
  'webm',
  'mov',
  'roi',
]

function transport(): Invoke | undefined {
  if (typeof window === 'undefined') return undefined
  const host = window as HostWindow
  return host.__TAURI__?.core?.invoke ?? host.__TAURI_INTERNALS__?.invoke
}

export function getOsiHost(): OsiHostContext | null {
  if (typeof window === 'undefined') return null
  return (window as HostWindow).__OSI_HOST__ ?? null
}

export function isOsiMobileHost(): boolean {
  return getOsiHost() !== null
}

/**
 * True when running inside any Tauri v2 WebView (standalone desktop OR OpenScienceInfra-iOS).
 */
export function isTauriRuntime(): boolean {
  return !!transport()
}

/**
 * True ONLY when running inside the standalone Pixelogy desktop app (not OSI mobile host).
 * Keeps desktop-only features (local CLI probes, localhost MCP bridge, popout guide window,
 * desktop ONNX runtime) isolated from iOS/iPadOS.
 */
export function isTauriDesktop(): boolean {
  return !!transport() && !isOsiMobileHost()
}

export function initOsiMobileDocument(slug = 'pixelogy'): OsiHostContext | null {
  const host = getOsiHost()
  if (host && typeof document !== 'undefined') {
    document.documentElement.classList.add('osi-mobile-host')
    document.body.classList.add('osi-mobile-host')
    document.documentElement.dataset.osiStudio = slug
  }
  return host
}

/**
 * Invoke a Pixelogy backend command.
 * Automatically prefixes `plugin:pixelogy|` under `window.__OSI_HOST__` while preserving
 * unprefixed command names on standalone Pixelogy Desktop.
 */
async function invoke<T>(command: string, args?: Record<string, unknown>): Promise<T | null> {
  const send = transport()
  if (!send) return null
  const qualified =
    isOsiMobileHost() && !command.startsWith('plugin:') ? `${PIXELOGY_PLUGIN_PREFIX}${command}` : command
  return send<T>(qualified, args)
}

/**
 * Invoke a shared OpenScienceInfra-iOS platform capability (`plugin:osi-platform|<cmd>`).
 */
export async function invokeOsiPlatform<T>(
  command: string,
  args?: Record<string, unknown>,
): Promise<T | null> {
  const send = transport()
  if (!send) return null
  return send<T>(`${OSI_PLATFORM_PREFIX}${command}`, args)
}

export async function listenOsiEvent<T = unknown>(
  eventName: string,
  handler: (payload: T) => void,
): Promise<() => void> {
  if (typeof window === 'undefined') return () => {}
  const listen = (window as HostWindow).__TAURI__?.event?.listen
  if (listen) {
    return listen<T>(eventName, (ev) => handler(ev.payload))
  }
  const domHandler = (ev: Event) => {
    handler((ev as CustomEvent<T>).detail)
  }
  window.addEventListener(eventName, domHandler)
  return () => window.removeEventListener(eventName, domHandler)
}

export function bytesToBase64(bytes: Uint8Array): string {
  // Encode in multiples of three bytes to avoid internal '=' padding between chunks.
  const chunks: string[] = []
  for (let i = 0; i < bytes.length; i += 24576) {
    const slice = bytes.subarray(i, i + 24576)
    let bin = ''
    for (let j = 0; j < slice.length; j++) bin += String.fromCharCode(slice[j]!)
    chunks.push(btoa(bin))
  }
  return chunks.join('')
}

export function base64ToBytes(b64: string): Uint8Array {
  const clean = b64.includes(',') ? b64.slice(b64.indexOf(',') + 1) : b64
  const binary = atob(clean)
  const out = new Uint8Array(binary.length)
  for (let i = 0; i < binary.length; i++) out[i] = binary.charCodeAt(i)
  return out
}

export function mimeTypeForFilename(name: string): string {
  const lower = name.toLowerCase()
  if (lower.endsWith('.png')) return 'image/png'
  if (lower.endsWith('.tif') || lower.endsWith('.tiff')) return 'image/tiff'
  if (lower.endsWith('.svg')) return 'image/svg+xml'
  if (lower.endsWith('.pdf')) return 'application/pdf'
  if (lower.endsWith('.csv')) return 'text/csv'
  if (lower.endsWith('.tsv')) return 'text/tab-separated-values'
  if (lower.endsWith('.json')) return 'application/json'
  if (lower.endsWith('.pzfx')) return 'application/x-prism-pzfx'
  if (lower.endsWith('.py')) return 'text/x-python'
  if (lower.endsWith('.ijm') || lower.endsWith('.md') || lower.endsWith('.txt')) return 'text/plain'
  if (lower.endsWith('.fcs')) return 'application/octet-stream'
  return 'application/octet-stream'
}

type Tool = 'claude' | 'codex' | 'gemini' | 'ollama'
type Tools = { personal_ai_clis: { tool: Tool; available: boolean }[] }
type Request = {
  system_prompt?: string
  tool: Tool
  prompt: string
  privacy_tier: PrivacyTier
  model?: string
  effort?: string
}
type Reply = { executed: boolean; exit_code: number | null; stdout: string; stderr: string }

export interface PersonalAiStreamEvent {
  requestId: string
  kind: 'status' | 'tool_start' | 'delta' | 'done' | 'error'
  phase?: string | null
  tool?: string | null
  text?: string | null
}

export const listenPersonalAiStream = (handler: (ev: PersonalAiStreamEvent) => void) =>
  isOsiMobileHost()
    ? Promise.resolve(() => {})
    : listenOsiEvent<PersonalAiStreamEvent>('pixelogy://ai-stream', handler)

export const invokeDetectExternalTools = () =>
  isOsiMobileHost() ? Promise.resolve(null) : invoke<Tools>('detect_external_tools')
export const invokeRunPersonalAiCli = (request: Request, requestId?: string) =>
  isOsiMobileHost()
    ? Promise.resolve(null)
    : invoke<Reply>('run_personal_ai_cli', {
        request: { ...request, has_image_attachment: false, image_path: null },
        ...(requestId ? { requestId } : {}),
      })
export const invokeGetPrivacyTier = () => invoke<PrivacyTier>('get_privacy_tier')
export const invokeSetPrivacyTier = (tier: PrivacyTier) => invoke<PrivacyTier>('set_privacy_tier', { tier })
export const invokeGetDesktopRuntimeInfo = () =>
  isOsiMobileHost()
    ? Promise.resolve(null)
    : invoke<{ version: string; mcp_url: string; ws_url: string }>('get_desktop_runtime_info')
export const invokeOpenGuideWindow = (chapter?: string) =>
  isOsiMobileHost() ? Promise.resolve(null) : invoke<void>('open_guide_window', { chapter: chapter ?? null })

export interface DesktopReleasePayload {
  tag_name: string
  html_url?: string | null
  published_at?: string | null
  body?: string | null
}

export const invokeCheckLatestRelease = () =>
  isOsiMobileHost() ? Promise.resolve(null) : invoke<DesktopReleasePayload>('check_latest_release')

export const invokeInstallOnnxModelFromUrl = (url: string, manifest: Record<string, unknown>) =>
  isOsiMobileHost()
    ? Promise.resolve(null)
    : invoke<Record<string, unknown>>('install_onnx_model_from_url', { url, manifest })

export const invokeListInstalledOnnxModels = () =>
  isOsiMobileHost() ? Promise.resolve(null) : invoke<Array<Record<string, unknown>>>('list_installed_onnx_models')

export interface OnnxDownloadProgressEvent {
  download_id: string
  phase: string
  downloaded_bytes: number
  total_bytes?: number | null
  message?: string | null
}

export const listenOnnxDownloadProgress = (handler: (ev: OnnxDownloadProgressEvent) => void) =>
  isOsiMobileHost()
    ? Promise.resolve(() => {})
    : listenOsiEvent<OnnxDownloadProgressEvent>('onnx-download-progress', handler)

export const invokeInstallCatalogModel = (params: {
  modelId: string
  url: string
  expectedSha256: string
  manifestJson: string
}) =>
  isOsiMobileHost()
    ? Promise.resolve(null)
    : invoke<Record<string, unknown>>('install_catalog_model', params)

export const invokeRemoveInstalledModel = (modelId: string) =>
  isOsiMobileHost() ? Promise.resolve(null) : invoke<boolean>('remove_installed_model', { modelId })

export const invokeCancelOnnxDownload = (downloadId: string) =>
  isOsiMobileHost() ? Promise.resolve(null) : invoke<boolean>('cancel_onnx_download', { downloadId })

export const invokeInstallOrtRuntime = (url: string, expectedSha256: string) =>
  isOsiMobileHost()
    ? Promise.resolve(null)
    : invoke<Record<string, unknown>>('install_ort_runtime', { url, expectedSha256 })

export interface Sam2EncodeReply {
  embedding_handle: string
  model_id: string
  height: number
  width: number
  backend: string
}

export interface Sam2PromptPointInput {
  x: number
  y: number
  positive: boolean
}

export interface Sam2PromptBoxInput {
  x0: number
  y0: number
  x1: number
  y1: number
}

export const invokeEncodeSam2Plane = (params: {
  modelId: string
  planeF32: number[]
  height: number
  width: number
}) =>
  isOsiMobileHost()
    ? Promise.resolve(null)
    : invoke<Sam2EncodeReply>('encode_sam2_plane', params)

export const invokePredictSam2Prompt = (params: {
  modelId: string
  embeddingHandle: string
  points: Sam2PromptPointInput[]
  boxPrompt?: Sam2PromptBoxInput | null
  targetHeight: number
  targetWidth: number
}) =>
  isOsiMobileHost()
    ? Promise.resolve(null)
    : invoke<Record<string, unknown>>('predict_sam2_prompt', {
        ...params,
        boxPrompt: params.boxPrompt ?? null,
      })

export const invokeRunOnnx3dVolume = (params: {
  modelId: string
  task: string
  volumeF32: number[]
  depth: number
  height: number
  width: number
  voxelSizeUm: [number, number, number]
  paramsJson?: string | null
}) =>
  isOsiMobileHost()
    ? Promise.resolve(null)
    : invoke<Record<string, unknown>>('run_onnx_3d_volume', {
        ...params,
        paramsJson: params.paramsJson ?? null,
      })

export const invokeImportBioimageioPackage = (path: string, allowResearchOnly = false) =>
  isOsiMobileHost()
    ? Promise.resolve(null)
    : invoke<Record<string, unknown>>('import_bioimageio_package', { path, allowResearchOnly })

export const invokeSavePixelogyStudy = (dirPath: string, studyPayloadJson: string) =>
  isOsiMobileHost()
    ? Promise.resolve(null)
    : invoke<Record<string, unknown>>('save_pixelogy_study', { dirPath, studyPayloadJson })

export const invokeOpenPixelogyStudy = (dirPath: string) =>
  isOsiMobileHost()
    ? Promise.resolve(null)
    : invoke<Record<string, unknown>>('open_pixelogy_study', { dirPath })

export const invokeInspectSpatialOmics = (path: string) =>
  isOsiMobileHost()
    ? Promise.resolve(null)
    : invoke<Record<string, unknown>>('inspect_spatial_omics', { path })

export const invokeQuerySpatialOmicsGene = (path: string, gene: string, layer?: string | null) =>
  isOsiMobileHost()
    ? Promise.resolve(null)
    : invoke<Record<string, unknown>>('query_spatial_omics_gene', {
        path,
        gene,
        layer: layer ?? null,
      })

// Shared desktop + mobile studio plugin commands (`plugin:pixelogy|*` under OSI host)
export const invokeOpenImagePath = (path: string) =>
  invoke<LoadedAssetResponse>('open_image_path', { path })
export const invokeUnloadAsset = (assetId: string) =>
  invoke<boolean>('unload_asset', { assetId })
export const invokeGetPyramidLevels = (assetId: string) =>
  invoke<PyramidLevelInfo[]>('get_pyramid_levels', { assetId })
export const invokeSniffImagePath = (path: string) =>
  invoke<Record<string, unknown>>('sniff_image_path', { path })
export const invokeFlushCaches = () => invoke<FlushCachesReport>('flush_caches')
export const invokeGetPluginRuntimeInfo = () => invoke<PluginRuntimeInfo>('get_runtime_info')

// OpenScienceInfra-iOS platform commands (`plugin:osi-platform|*`)
export const osiPickFiles = (extensions: string[] = PIXELOGY_PICK_EXTENSIONS, multiple = false) =>
  invokeOsiPlatform<PickedFile[]>('pick_files', { extensions, multiple })

export const osiPickFolder = (purpose = 'Open OME-Zarr store folder') =>
  invokeOsiPlatform<PickedFile | null>('pick_folder', { purpose })

export const osiVaultReadBytes = (path: string) =>
  invokeOsiPlatform<{ bytesBase64: string; sizeBytes: number }>('vault_read_bytes', { path })

export const osiCaptureLabImage = (
  options: LabImageCaptureOptions = {
    format: 'tiff',
    lockExposure: true,
    showAlignmentGrid: true,
  },
) => invokeOsiPlatform<LabImageCaptureResult | null>('capture_lab_image', { options })

export interface OsiHandoffV2CalibrationInput {
  status: 'measured' | 'bound' | 'refused'
  umPerPx: number | null
  renderedWidthPx?: number
  renderedHeightPx?: number
  umPerExportedPx?: number
}

export interface OsiHandoffV2StyleContractInput {
  paletteId: string
  fontFloorPt: number
  journalPreset?: string
}

export interface OsiHandoffV2ProvenanceInput {
  sourceSha256: string | null
  rawInputSha256s: string[]
  reproScriptSha256?: string
}

export const osiCreateHandoff = (input: {
  protocol?: 'osi-handoff-v2'
  schemaVersion?: 'osi-handoff-v2'
  payloadContract?:
    | 'osi.panel.svg/1'
    | 'osi.panel.svg-raster/1'
    | 'osi.panel.png/1'
    | 'osi.table/1'
    | 'osi.plate/1'
    | 'osi.roi/1'
    | 'osi.design/1'
  fromStudio: string
  toStudio: string
  mimeType: string
  label: string
  fileName: string
  bytesBase64: string
  calibration?: OsiHandoffV2CalibrationInput
  styleContract?: OsiHandoffV2StyleContractInput
  provenance?: OsiHandoffV2ProvenanceInput
  metadata?: Record<string, unknown>
}) => invokeOsiPlatform<HandoffPayload>('create_handoff', { input })

export const osiConsumeHandoff = (handoffId: string) =>
  invokeOsiPlatform<{ payload: HandoffPayload; bytesBase64: string }>('consume_handoff', { handoffId })

export const osiTriggerHaptic = (style: HapticStyle = 'light') =>
  invokeOsiPlatform<void>('trigger_haptic', { style }).catch(() => null)

export async function osiSaveOrShareFile(
  suggestedName: string,
  bytes: Uint8Array,
  mimeType = mimeTypeForFilename(suggestedName),
): Promise<{ path: string; shared: boolean } | null> {
  return invokeOsiPlatform<{ path: string; shared: boolean }>('save_or_share_file', {
    suggestedName,
    bytesBase64: bytesToBase64(bytes),
    mimeType,
    anchorRect: null,
  })
}

export async function invokeSaveExportFile(
  name: string,
  bytes: Uint8Array,
): Promise<{ path: string; byte_len: number; sha256: string } | 'cancelled' | null> {
  if (!isTauriRuntime()) return null
  if (isOsiMobileHost()) {
    const shared = await osiSaveOrShareFile(name, bytes)
    if (!shared) return 'cancelled'
    return {
      path: shared.path,
      byte_len: bytes.byteLength,
      sha256: '',
    }
  }
  const result = await invoke<{ path: string; byte_len: number; sha256: string } | null>('save_export_file', {
    suggestedName: name,
    bytesBase64: bytesToBase64(bytes),
    destinationPath: null,
  })
  return result ?? 'cancelled'
}
