import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import {
  base64ToBytes,
  bytesToBase64,
  getOsiHost,
  invokeDetectExternalTools,
  invokeFlushCaches,
  invokeGetPluginRuntimeInfo,
  invokeGetPrivacyTier,
  invokeOpenImagePath,
  invokeSaveExportFile,
  invokeSetPrivacyTier,
  isOsiMobileHost,
  isTauriDesktop,
  isTauriRuntime,
  mimeTypeForFilename,
  osiCaptureLabImage,
  osiCreateHandoff,
  osiPickFiles,
  osiPickFolder,
  osiSaveOrShareFile,
  type OsiHostContext,
} from './desktop-bridge'

type MockWindow = {
  __OSI_HOST__?: OsiHostContext
  __TAURI__?: { core?: { invoke?: ReturnType<typeof vi.fn> } }
  __TAURI_INTERNALS__?: { invoke?: ReturnType<typeof vi.fn> }
}

const originalWindow = (globalThis as { window?: unknown }).window

function setMockWindow(win: MockWindow) {
  ;(globalThis as { window?: unknown }).window = win
}

function makeHost(): OsiHostContext {
  return {
    schemaVersion: 1,
    hostVersion: '0.1.0',
    platform: 'ipados',
    studioSlug: 'pixelogy',
    vaultRoot: 'OSI-Vault',
    safeAreaInsets: { top: 24, right: 0, bottom: 20, left: 0 },
    applePencilConnected: true,
    returnToHub: vi.fn(),
    openStudio: vi.fn(async () => {}),
  }
}

describe('OSI mobile host desktop-bridge routing', () => {
  beforeEach(() => {
    setMockWindow({})
  })

  afterEach(() => {
    if (originalWindow === undefined) {
      delete (globalThis as { window?: unknown }).window
    } else {
      ;(globalThis as { window?: unknown }).window = originalWindow
    }
  })

  it('prefixes Pixelogy commands with plugin:pixelogy| when window.__OSI_HOST__ is present', async () => {
    const invoke = vi.fn(async () => ({ ok: true }))
    const host = makeHost()
    setMockWindow({
      __OSI_HOST__: host,
      __TAURI__: { core: { invoke } },
    })

    expect(isOsiMobileHost()).toBe(true)
    expect(isTauriRuntime()).toBe(true)
    expect(isTauriDesktop()).toBe(false)
    expect(getOsiHost()).toBe(host)

    await invokeOpenImagePath('/var/mobile/OSI-Vault/blot.tiff')
    await invokeGetPrivacyTier()
    await invokeSetPrivacyTier('airgapped_local_only')
    await invokeFlushCaches()
    await invokeGetPluginRuntimeInfo()

    expect(invoke).toHaveBeenNthCalledWith(1, 'plugin:pixelogy|open_image_path', {
      path: '/var/mobile/OSI-Vault/blot.tiff',
    })
    expect(invoke).toHaveBeenNthCalledWith(2, 'plugin:pixelogy|get_privacy_tier', undefined)
    expect(invoke).toHaveBeenNthCalledWith(3, 'plugin:pixelogy|set_privacy_tier', {
      tier: 'airgapped_local_only',
    })
    expect(invoke).toHaveBeenNthCalledWith(4, 'plugin:pixelogy|flush_caches', undefined)
    expect(invoke).toHaveBeenNthCalledWith(5, 'plugin:pixelogy|get_runtime_info', undefined)

    // Desktop-only probes are suppressed on OSI iOS/iPadOS
    expect(await invokeDetectExternalTools()).toBeNull()
    expect(invoke).toHaveBeenCalledTimes(5)
  })

  it('preserves unprefixed commands on standalone Pixelogy Desktop', async () => {
    const invoke = vi.fn(async () => 'airgapped_local_only')
    setMockWindow({
      __TAURI_INTERNALS__: { invoke },
    })

    expect(isOsiMobileHost()).toBe(false)
    expect(isTauriRuntime()).toBe(true)
    expect(isTauriDesktop()).toBe(true)

    await invokeGetPrivacyTier()
    await invokeOpenImagePath('/Users/lab/sample.tif')
    await invokeDetectExternalTools()

    expect(invoke).toHaveBeenNthCalledWith(1, 'get_privacy_tier', undefined)
    expect(invoke).toHaveBeenNthCalledWith(2, 'open_image_path', { path: '/Users/lab/sample.tif' })
    expect(invoke).toHaveBeenNthCalledWith(3, 'detect_external_tools', undefined)
  })

  it('routes file picker, OME-Zarr folder picker, camera capture, handoff, and Share Sheet to plugin:osi-platform|*', async () => {
    const invoke = vi.fn(async (cmd: string) => {
      if (cmd === 'plugin:osi-platform|save_or_share_file') {
        return { path: '/var/mobile/OSI-Vault/out.csv', shared: true }
      }
      return { ok: true }
    })
    setMockWindow({
      __OSI_HOST__: makeHost(),
      __TAURI__: { core: { invoke } },
    })

    await osiPickFiles(['tif', 'czi'], false)
    await osiPickFolder('Select OME-Zarr folder')
    await osiCaptureLabImage({ format: 'tiff', lockExposure: true, showAlignmentGrid: true })
    await osiCreateHandoff({
      fromStudio: 'pixelogy',
      toStudio: 'sigcurve',
      mimeType: 'text/csv',
      label: 'Blot quant',
      fileName: 'blot.csv',
      bytesBase64: bytesToBase64(new TextEncoder().encode('lane,area\n1,42\n')),
    })
    await osiSaveOrShareFile('blot.png', new Uint8Array([1, 2, 3, 4]))

    const exportRes = await invokeSaveExportFile('quant.csv', new TextEncoder().encode('a,b\n1,2\n'))
    expect(exportRes).toEqual({
      path: '/var/mobile/OSI-Vault/out.csv',
      byte_len: 8,
      sha256: '',
    })

    expect(invoke).toHaveBeenCalledWith('plugin:osi-platform|pick_files', {
      extensions: ['tif', 'czi'],
      multiple: false,
    })
    expect(invoke).toHaveBeenCalledWith('plugin:osi-platform|pick_folder', {
      purpose: 'Select OME-Zarr folder',
    })
    expect(invoke).toHaveBeenCalledWith('plugin:osi-platform|capture_lab_image', {
      options: { format: 'tiff', lockExposure: true, showAlignmentGrid: true },
    })
    expect(invoke).toHaveBeenCalledWith(
      'plugin:osi-platform|create_handoff',
      expect.objectContaining({
        input: expect.objectContaining({
          fromStudio: 'pixelogy',
          toStudio: 'sigcurve',
          mimeType: 'text/csv',
        }),
      }),
    )
    expect(invoke).toHaveBeenCalledWith('plugin:osi-platform|save_or_share_file', {
      suggestedName: 'quant.csv',
      bytesBase64: bytesToBase64(new TextEncoder().encode('a,b\n1,2\n')),
      mimeType: 'text/csv',
      anchorRect: null,
    })
  })

  it('round-trips base64 payloads and resolves scientific MIME types accurately', () => {
    const sample = new Uint8Array([0, 1, 2, 127, 128, 254, 255, 42, 99])
    const b64 = bytesToBase64(sample)
    expect(Array.from(base64ToBytes(b64))).toEqual(Array.from(sample))
    expect(Array.from(base64ToBytes(`data:image/png;base64,${b64}`))).toEqual(Array.from(sample))

    expect(mimeTypeForFilename('blot.csv')).toBe('text/csv')
    expect(mimeTypeForFilename('figure.png')).toBe('image/png')
    expect(mimeTypeForFilename('stack.tiff')).toBe('image/tiff')
    expect(mimeTypeForFilename('dose.pzfx')).toBe('application/x-prism-pzfx')
  })
})
