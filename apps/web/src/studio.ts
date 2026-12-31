import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  base64ToBytes,
  getOsiHost,
  invokeCheckLatestRelease,
  invokeDetectExternalTools,
  invokeFlushCaches,
  invokeGetPrivacyTier,
  invokeSetPrivacyTier,
  isOsiMobileHost,
  isTauriDesktop,
  isTauriRuntime,
  listenOsiEvent,
  osiCaptureLabImage,
  osiConsumeHandoff,
  osiPickFiles,
  osiPickFolder,
  osiTriggerHaptic,
  osiVaultReadBytes,
  PIXELOGY_PICK_EXTENSIONS,
} from './lib/desktop-bridge'
import { contrastWindow } from './lib/scientific'
import { toPrivacyTier } from './lib/ai'
import {
  getSavedEffortForProvider,
  getSavedModelForProvider,
  loadStoredAiPrefs,
  saveStoredAiPrefs,
  updateSavedEffortForProvider,
  updateSavedModelForProvider,
  type StoredAiPrefs,
} from './lib/aiPrefs'
import {
  PIXELOGY_VERSION,
  type AiEffortLevel,
  type DirectApiProviderId,
  type PersonalAiCliId,
} from '@pixelogy/core'
import {
  checkForUpdates,
  readCheckUpdatesOnStartup,
  readDismissedUpdateVersion,
  recordUpdateCheckTimestamp,
  shouldRunScheduledUpdateCheck,
  writeCheckUpdatesOnStartup,
  writeDismissedUpdateVersion,
  type ReleaseInfo,
  type UpdateCheckStatus,
} from './lib/updateChecker'
import { useGates } from './lib/gates'
import { laneSelection } from './lib/measure'
import {
  RecipeV1Schema,
  runExtractCellTableWasm,
  type ArenaFramePoint,
  type ArenaZone,
  type GundersenCountingFrame,
  type MiniscopeComponent,
  type PixelClassifierPrediction,
  type SkeletonAnalysisResult,
  type StereologyObject,
  type TrackReport,
} from '@pixelogy/data'
import {
  clamp,
  download,
  effectivePixelSize,
  extraModes,
  initial,
  lightBackground,
  privacyOptions,
  modes,
  type AnyMode,
  type Dataset,
  type ExtraMode,
  type Mode,
  type Panel,
  type Privacy,
  type Roi,
  type Samples,
  type Stage,
} from './lib/model'
import {
  analyzeDocumentWasm,
  clearDataCaches,
  detectLanesWasm,
  ensureWasmReady,
  openExtraModeSample,
  openFixture,
  openPathFromPlugin,
  openRealSample,
  openSource,
  readRoiFile,
  type WasmAnalysisSnapshot,
} from './lib/data'
import {
  exportRoisToFiji,
  exportRoisToQuPathGeoJson,
  roiFileKind,
  type InteropRoi,
} from './lib/roi-interop'

export type Tool = Roi['kind'] | 'Select' | 'Pan' | 'Brush'
export type Tab = 'Display' | 'Analysis' | 'ROIs'
export type Studio = ReturnType<typeof useStudio>
export type Session = ReturnType<typeof useSession>

export interface AdvancedOverlayState {
  tracks?: TrackReport
  skeleton?: SkeletonAnalysisResult
  pixelClassifier?: {
    prediction?: PixelClassifierPrediction
    showOverlay: boolean
    viewMode: 'class' | 'prob'
    probClassIdx: number
    opacity: number
  }
  stereology?: {
    mode: 'cavalieri' | 'fractionator'
    gridSpacingPx: number
    offsetX: number
    offsetY: number
    tissueMask?: Uint8Array
    width: number
    height: number
    frames?: GundersenCountingFrame[]
    objects?: StereologyObject[]
  }
  arena?: {
    zones: ArenaZone[]
    heatmap?: Float32Array
    width: number
    height: number
    trajectory?: ArenaFramePoint[]
    showHeatmap: boolean
  }
  miniscope?: {
    components: MiniscopeComponent[]
    width: number
    height: number
  }
  onnxMask?: {
    labels: Uint32Array
    width: number
    height: number
    modelName: string
    objectCount: number
    opacity: number
  }
  onnxSpots?: {
    spots: Array<{ y: number; x: number; probability: number }>
    width: number
    height: number
    modelName: string
  }
  onnxRestored?: {
    plane: Float32Array
    width: number
    height: number
    modelName: string
    snrDeltaDb?: number
    opacity: number
  }
}

function editingText(e: KeyboardEvent) {
  return (
    e.target instanceof HTMLElement &&
    (e.target.isContentEditable || e.target.matches('input:not([type=range]),textarea,select'))
  )
}

export function useStudio() {
  const [recent, setRecent] = useState<Dataset[]>([])
  const [data, setData] = useState<Dataset>()
  const [autoTheme, setAutoTheme] = useState(!localStorage.theme)
  const [light, setLight] = useState(localStorage.theme === 'light')
  const [compact, setCompact] = useState(innerWidth < 1380)
  const [quant, setQuant] = useState(innerWidth >= 1380)
  const [panel, setPanel] = useState<Panel>()
  const [privacy, updateTier] = useState<Privacy>(isTauriRuntime() ? 'Air-gapped' : 'Open local')
  const [privacyBusy, syncing] = useState(isTauriRuntime)
  const [detected, setDetected] = useState<string[]>([])
  const [ollama, setOllama] = useState<string[]>([])
  type Question =
    | {
        kind: 'finding'
        index: number
        journal: string
        rules: [string, string, string][]
        remediation: string
      }
    | { kind: 'roi'; index: number }
  const [question, setQuestion] = useState<Question>()
  function ask(prompt: Question) {
    setQuestion(prompt)
    setPanel('Copilot')
  }
  const [fiji, setFiji] = useState(localStorage.keymap === 'fiji')
  const [guide, setGuide] = useState(0)
  const [toast, notify] = useState('')
  const [busy, setBusy] = useState(false)
  const [wasmReady, setWasmReady] = useState<boolean>()
  const [provider, setProviderState] = useState('Guided')
  const [aiPrefs, setAiPrefsState] = useState<StoredAiPrefs>(() => loadStoredAiPrefs())
  const [model, setModelState] = useState('')
  const [effort, setEffortState] = useState<AiEffortLevel>('default')

  const updateAiPrefs = useCallback((updater: (prev: StoredAiPrefs) => StoredAiPrefs) => {
    setAiPrefsState((prev) => {
      const next = updater(prev)
      saveStoredAiPrefs(next)
      return next
    })
  }, [])

  const setProvider = useCallback(
    (nextProvider: string) => {
      setProviderState(nextProvider)
      setModelState(getSavedModelForProvider(aiPrefs, nextProvider))
      setEffortState(getSavedEffortForProvider(aiPrefs, nextProvider))
    },
    [aiPrefs],
  )

  const setModel = useCallback(
    (nextModel: string) => {
      setModelState(nextModel)
      updateAiPrefs((prev) => updateSavedModelForProvider(prev, provider, nextModel))
    },
    [provider, updateAiPrefs],
  )

  const setEffort = useCallback(
    (nextEffort: AiEffortLevel) => {
      setEffortState(nextEffort)
      updateAiPrefs((prev) => updateSavedEffortForProvider(prev, provider, nextEffort))
    },
    [provider, updateAiPrefs],
  )

  const setCliModel = useCallback(
    (cli: PersonalAiCliId, nextModel: string) => {
      updateAiPrefs((prev) => ({
        ...prev,
        cliModels: { ...prev.cliModels, [cli]: nextModel },
      }))
      const expectedLabel =
        cli === 'claude' ? 'Claude CLI (Sub)' : cli === 'codex' ? 'Codex CLI (Sub)' : 'Gemini CLI (Sub)'
      if (provider === expectedLabel) setModelState(nextModel)
    },
    [provider, updateAiPrefs],
  )

  const setCliEffort = useCallback(
    (cli: PersonalAiCliId, nextEffort: AiEffortLevel) => {
      updateAiPrefs((prev) => ({
        ...prev,
        cliEfforts: { ...prev.cliEfforts, [cli]: nextEffort },
      }))
      const expectedLabel =
        cli === 'claude' ? 'Claude CLI (Sub)' : cli === 'codex' ? 'Codex CLI (Sub)' : 'Gemini CLI (Sub)'
      if (provider === expectedLabel) setEffortState(nextEffort)
    },
    [provider, updateAiPrefs],
  )

  const setCloudModel = useCallback(
    (cloudProvider: DirectApiProviderId, nextModel: string) => {
      updateAiPrefs((prev) => ({
        ...prev,
        cloudModels: { ...prev.cloudModels, [cloudProvider]: nextModel },
      }))
      const expectedLabel =
        cloudProvider === 'anthropic'
          ? 'Anthropic'
          : cloudProvider === 'openai'
            ? 'OpenAI'
            : cloudProvider === 'gemini'
              ? 'Google Gemini'
              : 'OpenRouter'
      if (provider === expectedLabel) setModelState(nextModel)
    },
    [provider, updateAiPrefs],
  )

  const setCloudEffort = useCallback(
    (cloudProvider: DirectApiProviderId, nextEffort: AiEffortLevel) => {
      updateAiPrefs((prev) => ({
        ...prev,
        cloudEfforts: { ...prev.cloudEfforts, [cloudProvider]: nextEffort },
      }))
      const expectedLabel =
        cloudProvider === 'anthropic'
          ? 'Anthropic'
          : cloudProvider === 'openai'
            ? 'OpenAI'
            : cloudProvider === 'gemini'
              ? 'Google Gemini'
              : 'OpenRouter'
      if (provider === expectedLabel) setEffortState(nextEffort)
    },
    [provider, updateAiPrefs],
  )

  const connectAiProvider = useCallback(
    (nextProvider: string, nextModel?: string, nextEffort?: AiEffortLevel) => {
      setProviderState(nextProvider)
      setAiPrefsState((prev) => {
        let next = prev
        const resolvedModel = nextModel ?? getSavedModelForProvider(prev, nextProvider)
        const resolvedEffort = nextEffort ?? getSavedEffortForProvider(prev, nextProvider)
        if (nextModel !== undefined) {
          next = updateSavedModelForProvider(next, nextProvider, resolvedModel)
        }
        if (nextEffort !== undefined) {
          next = updateSavedEffortForProvider(next, nextProvider, resolvedEffort)
        }
        if (next !== prev) saveStoredAiPrefs(next)
        setModelState(resolvedModel)
        setEffortState(resolvedEffort)
        return next
      })
    },
    [],
  )
  const [bridge, setBridge] = useState(0)
  const [imported, setImported] = useState<InteropRoi[]>()
  const [pendingAssay, setPendingAssay] = useState<{ mode: AnyMode; subMode: string } | null>(null)
  const [checkUpdatesOnStartup, setCheckUpdatesOnStartupState] = useState<boolean>(() =>
    readCheckUpdatesOnStartup(undefined, isTauriDesktop()),
  )
  const [dismissedUpdateVersion, setDismissedUpdateVersionState] = useState<string | null>(() =>
    readDismissedUpdateVersion(),
  )
  const [updateStatus, setUpdateStatus] = useState<UpdateCheckStatus>(() =>
    isTauriRuntime() ? 'offline' : 'idle',
  )
  const [updateRelease, setUpdateRelease] = useState<ReleaseInfo | null>(null)
  const [updateError, setUpdateError] = useState('')
  const updateReqRef = useRef(0)
  const startupUpdateCheckedRef = useRef(false)
  const input = useRef<HTMLInputElement>(null)
  const loadId = useRef(0)

  const setCheckUpdatesOnStartup = useCallback((enabled: boolean) => {
    setCheckUpdatesOnStartupState(enabled)
    writeCheckUpdatesOnStartup(enabled)
  }, [])

  const dismissUpdate = useCallback((version: string) => {
    writeDismissedUpdateVersion(version)
    setDismissedUpdateVersionState(version.replace(/^[vV]/, ''))
  }, [])

  const checkUpdatesNow = useCallback(async () => {
    const tier = toPrivacyTier(privacy)
    if (tier === 'airgapped_local_only') {
      updateReqRef.current++
      setUpdateStatus('offline')
      setUpdateError('')
      return
    }
    const ticket = ++updateReqRef.current
    setUpdateStatus('checking')
    setUpdateError('')
    const res = await checkForUpdates({
      privacyTier: tier,
      invokeDesktopCheck: isTauriDesktop() ? invokeCheckLatestRelease : undefined,
    })
    if (updateReqRef.current !== ticket) return
    if (res.status === 'up-to-date' || res.status === 'update-available') {
      recordUpdateCheckTimestamp()
    }
    setUpdateStatus(res.status)
    setUpdateRelease(res.release ?? null)
    setUpdateError(res.error ?? '')
  }, [privacy])

  // Immediately enforce Air-Gapped mode on update checker state (zero network calls)
  useEffect(() => {
    if (privacy === 'Air-gapped') {
      updateReqRef.current++
      setUpdateStatus('offline')
      setUpdateError('')
    } else if (updateStatus === 'offline') {
      setUpdateStatus('idle')
    }
  }, [privacy])

  // Quiet daily startup update check (enabled by default on Desktop, opt-in on Web; strictly never fires in Air-Gapped mode or OSI iOS host)
  useEffect(() => {
    if (isOsiMobileHost() || startupUpdateCheckedRef.current) return
    if (!checkUpdatesOnStartup || privacyBusy || privacy === 'Air-gapped') return
    if (!shouldRunScheduledUpdateCheck()) {
      startupUpdateCheckedRef.current = true
      return
    }
    startupUpdateCheckedRef.current = true
    const timer = window.setTimeout(() => {
      void checkUpdatesNow()
    }, 3500)
    return () => window.clearTimeout(timer)
  }, [checkUpdatesOnStartup, privacyBusy, privacy, checkUpdatesNow])

  async function syncTier(next?: Privacy) {
    syncing(true)
    try {
      const tier = next ? await invokeSetPrivacyTier(toPrivacyTier(next)) : await invokeGetPrivacyTier()
      const confirmed = privacyOptions.find((p) => toPrivacyTier(p) === tier)
      if (!confirmed) throw Error()
      updateTier(confirmed)
    } catch {
      updateTier('Air-gapped')
      notify('Local privacy sync unavailable. Cloud access blocked.')
    } finally {
      syncing(false)
    }
  }
  function setPrivacy(next: Privacy) {
    if (privacyBusy) return
    if (isTauriRuntime()) void syncTier(next)
    else updateTier(next)
  }
  useEffect(() => {
    if (!isTauriRuntime()) return
    void syncTier()
    if (!isTauriDesktop()) return
    void invokeDetectExternalTools()
      .then((report) =>
        setDetected(report?.personal_ai_clis.filter((c) => c.available).map((c) => c.tool) ?? []),
      )
      .catch(() => {})
    void fetch('http://127.0.0.1:11434/api/tags', {
      credentials: 'omit',
      redirect: 'error',
      signal: AbortSignal.timeout(2500),
    })
      .then((r) => r.json())
      .then(({ models }) => setOllama(models.map((m: { name: string }) => m.name).filter(Boolean)))
      .catch(() => {})
  }, [])
  useEffect(() => {
    if (panel !== 'Copilot') setQuestion(undefined)
  }, [panel])
  useEffect(() => {
    const exported = (e: Event) => notify((e as CustomEvent<string>).detail)
    window.addEventListener('pixelogy-export', exported)
    return () => window.removeEventListener('pixelogy-export', exported)
  }, [])
  // Pre-warm Rust WASM module in the background at startup so clicking a fixture is instant
  useEffect(() => {
    void ensureWasmReady().then(setWasmReady)
  }, [])

  useEffect(() => {
    const resize = () => {
      setCompact(innerWidth < 1380)
      setQuant(innerWidth >= 1380)
    }
    const mq = matchMedia('(min-width:1380px)')
    mq.addEventListener('change', resize)
    resize()
    return () => mq.removeEventListener('change', resize)
  }, [])

  useEffect(() => {
    localStorage.keymap = fiji ? 'fiji' : 'unified'
  }, [fiji])

  useEffect(() => {
    const t = setTimeout(() => notify(''), 4600)
    return () => clearTimeout(t)
  }, [toast])

  function theme() {
    setAutoTheme(false)
    setLight(!light)
    localStorage.theme = light ? 'dark' : 'light'
  }

  const show = useCallback((d?: Dataset, preservePendingAssay = false) => {
    loadId.current++
    if (!preservePendingAssay) setPendingAssay(null)
    setPanel((prev) =>
      !d || prev === 'Samples' || prev === 'Recent files' || prev === 'Commands' ? undefined : prev,
    )
    setData(d)
    setBusy(false)
    setImported(undefined)
    if (d) {
      setLight(
        localStorage.theme
          ? localStorage.theme === 'light'
          : [modes[0], modes[3], modes[4]].some((m) => m === d.mode) && !d.dna,
      )
      setGuide([modes[1], modes[2]].some((m) => m === d.mode) ? 3 : 0)
      setRecent((prev) => [d, ...prev.filter((p) => p !== d && p.name !== d.name)].slice(0, 5))
    } else setLight(localStorage.theme === 'light')
  }, [])

  const load = useCallback(
    async (source: File | number) => {
      const ticket = ++loadId.current
      setPendingAssay(null)
      setPanel(undefined)
      setBusy(true)
      try {
        if (source instanceof File) {
          let cachedBytes: Uint8Array | undefined
          const getBytes = async () => (cachedBytes ??= new Uint8Array(await source.arrayBuffer()))
          const kind = await roiFileKind(source.name, getBytes)
          if (kind) {
            if (!data) throw Error('Open the matching image before importing regions.')
            const result = await readRoiFile(await getBytes(), kind, data)
            if (ticket === loadId.current) {
              setImported(result.rois)
              notify(result.message)
            }
            return
          }
        }
        const d = typeof source === 'number' ? await openFixture(source) : await openSource(source)
        if (ticket === loadId.current) show(d)
      } catch (e) {
        if (ticket === loadId.current) notify(e instanceof Error ? e.message : String(e))
      } finally {
        if (ticket === loadId.current) setBusy(false)
      }
    },
    [data, show],
  )

  const loadSample = useCallback(
    async (index: number, preservePendingAssay = false) => {
      const ticket = ++loadId.current
      if (!preservePendingAssay) setPendingAssay(null)
      setPanel(undefined)
      setBusy(true)
      try {
        const d = await openRealSample(index)
        if (ticket === loadId.current) show(d, preservePendingAssay)
      } catch (e) {
        if (ticket === loadId.current) {
          setPendingAssay(null)
          notify(e instanceof Error ? e.message : String(e))
        }
      } finally {
        if (ticket === loadId.current) setBusy(false)
      }
    },
    [show],
  )

  const loadExtra = useCallback(
    async (m: ExtraMode, preservePendingAssay = false) => {
      const ticket = ++loadId.current
      if (!preservePendingAssay) setPendingAssay(null)
      setPanel(undefined)
      setBusy(true)
      try {
        const d = await openExtraModeSample(m)
        if (ticket === loadId.current) show(d, preservePendingAssay)
      } catch (e) {
        if (ticket === loadId.current) {
          setPendingAssay(null)
          notify(e instanceof Error ? e.message : String(e))
        }
      } finally {
        if (ticket === loadId.current) setBusy(false)
      }
    },
    [show],
  )

  function mode(m: AnyMode, preservePendingAssay = false) {
    if (!preservePendingAssay) setPendingAssay(null)
    if (data?.mode === m) return
    if (data && data.fixture === undefined && data.sampleId === undefined) {
      const changed = { ...data, mode: m }
      const previous = documents.get(data)
      if (previous) {
        const defaults = initial(changed)
        const state = previous.history[previous.index]
        documents.set(changed, {
          history: [
            {
              ...defaults,
              z: state.z,
              t: state.t,
              projection: state.projection,
              hilo: state.hilo,
              cvd: state.cvd,
              detector: state.detector,
              pixelSizeOverride: state.pixelSizeOverride,
              rois: state.rois,
              reviews: state.reviews,
              channels:
                m === modes[0] || data.mode === modes[0] || m === modes[3]
                  ? defaults.channels
                  : state.channels,
            },
          ],
          index: 0,
        })
      }
      show(changed, preservePendingAssay)
    } else if (data?.mode !== m) {
      if ((extraModes as readonly string[]).includes(m)) {
        void loadExtra(m as ExtraMode, preservePendingAssay)
      } else {
        const idx = modes.indexOf(m as Mode)
        void loadSample(idx >= 0 ? idx : 0, preservePendingAssay)
      }
    }
  }

  function openAssay(targetMode: AnyMode, subMode: string) {
    setPendingAssay({ mode: targetMode, subMode })
    if (data?.mode !== targetMode) {
      mode(targetMode, true)
    }
  }

  function handoff(index: number) {
    setBridge(index)
    setPanel('Open BioSuite')
  }

  function guides(i: number) {
    setGuide(i)
    setPanel('Workflow guides')
  }

  const openPath = useCallback(
    async (filePath: string, displayName?: string, preferredMode?: AnyMode) => {
      const ticket = ++loadId.current
      setPendingAssay(null)
      setPanel(undefined)
      setBusy(true)
      try {
        const targetName = displayName || filePath
        if (/\.(roi|zip|geojson)$/i.test(targetName)) {
          const raw = await osiVaultReadBytes(filePath)
          if (raw) {
            const bytes = base64ToBytes(raw.bytesBase64)
            const kind = await roiFileKind(targetName, async () => bytes)
            if (kind) {
              if (!data) throw Error('Open the matching image before importing regions.')
              const result = await readRoiFile(bytes, kind, data)
              if (ticket === loadId.current) {
                setImported(result.rois)
                notify(result.message)
              }
              return
            }
          } else if (/\.(roi|geojson)$/i.test(targetName)) {
            throw Error('Unable to read ROI file from vault.')
          }
        }
        const loaded = await openPathFromPlugin(filePath, displayName)
        const finalDoc = preferredMode ? { ...loaded, mode: preferredMode } : loaded
        if (ticket === loadId.current) show(finalDoc)
      } catch (e) {
        if (ticket === loadId.current) notify(e instanceof Error ? e.message : String(e))
      } finally {
        if (ticket === loadId.current) setBusy(false)
      }
    },
    [data, show],
  )

  const openZarrFolder = useCallback(async () => {
    setPanel(undefined)
    if (!isOsiMobileHost()) {
      notify('OME-Zarr folder picker is enabled inside Open Science Infra iOS/iPadOS.')
      return
    }
    try {
      const picked = await osiPickFolder('Select OME-Zarr (.zarr) store folder')
      if (!picked) return
      void osiTriggerHaptic('light')
      await openPath(picked.path, picked.name)
    } catch (e) {
      notify(e instanceof Error ? e.message : String(e))
    }
  }, [openPath])

  const captureGelBlotCamera = useCallback(async () => {
    setPanel(undefined)
    try {
      const captured = await osiCaptureLabImage({
        format: 'tiff',
        lockExposure: true,
        showAlignmentGrid: true,
        label: 'Gel / Blot Raw Capture',
      })
      if (!captured) return
      void osiTriggerHaptic('success')
      await openPath(captured.path, captured.name || 'gel-blot-capture.tiff', modes[0])
      notify(
        `Captured ${captured.bitDepth}-bit raw ${captured.format.toUpperCase()} (${captured.width}x${captured.height}) · Display != Quantification preserved`,
      )
    } catch (e) {
      notify(e instanceof Error ? e.message : 'Camera capture failed.')
    }
  }, [openPath])

  function open() {
    setPanel(undefined)
    if (isOsiMobileHost()) {
      void osiPickFiles(PIXELOGY_PICK_EXTENSIONS, false)
        .then((files) => {
          const picked = files?.[0]
          if (!picked) return
          void osiTriggerHaptic('light')
          return openPath(picked.path, picked.name)
        })
        .catch((e) => notify(e instanceof Error ? e.message : String(e)))
      return
    }
    input.current?.click()
  }

  // Subscribe to OpenScienceInfra-iOS host lifecycle events (memory warning, file open, handoffs)
  const pendingHandledRef = useRef(false)
  useEffect(() => {
    if (!isOsiMobileHost()) return
    let active = true
    const cleanups: Array<() => void> = []

    const consumeIncomingHandoff = async (handoffId: string) => {
      try {
        const res = await osiConsumeHandoff(handoffId)
        if (!active || !res) return
        const bytes = base64ToBytes(res.bytesBase64)
        const fileName = res.payload.fileName || 'handoff.tif'
        const file = new File([bytes.slice().buffer], fileName, {
          type: res.payload.mimeType || 'application/octet-stream',
        })
        await load(file)
        notify(`Loaded handoff from ${res.payload.fromStudio}: ${fileName}`)
      } catch (e) {
        if (active) notify(e instanceof Error ? e.message : 'Failed to open incoming handoff.')
      }
    }

    void listenOsiEvent('osi:memory-warning', () => {
      if (!active) return
      clearDataCaches()
      setRecent((prev) => (prev.length > 1 ? prev.slice(0, 1) : prev))
      window.dispatchEvent(new CustomEvent('pixelogy-memory-warning'))
      void invokeFlushCaches()
        .then((report) => {
          if (active && report && report.evicted_assets > 0) {
            notify(`Released ${report.evicted_assets} cached tile asset(s) under iOS memory pressure.`)
          }
        })
        .catch(() => {})
    }).then((unsub) => {
      if (active) cleanups.push(unsub)
      else unsub()
    })

    void listenOsiEvent<{ path?: string; targetStudio?: string }>('osi:open-file', (payload) => {
      if (!active || !payload?.path) return
      if (payload.targetStudio && payload.targetStudio !== 'pixelogy') return
      void openPath(payload.path)
    }).then((unsub) => {
      if (active) cleanups.push(unsub)
      else unsub()
    })

    void listenOsiEvent<{ handoffId?: string; toStudio?: string }>('osi:handoff-received', (payload) => {
      if (!active || !payload?.handoffId) return
      if (payload.toStudio && payload.toStudio !== 'pixelogy') return
      void consumeIncomingHandoff(payload.handoffId)
    }).then((unsub) => {
      if (active) cleanups.push(unsub)
      else unsub()
    })

    if (!pendingHandledRef.current) {
      pendingHandledRef.current = true
      const host = getOsiHost()
      if (host?.pendingHandoffId) {
        void consumeIncomingHandoff(host.pendingHandoffId)
      } else if (host?.pendingOpenFile) {
        void openPath(host.pendingOpenFile)
      }
    }

    return () => {
      active = false
      cleanups.forEach((fn) => fn())
    }
  }, [load, openPath])

  useEffect(() => {
    function hot(e: KeyboardEvent) {
      if (e.key === 'Escape') {
        setPanel(undefined)
        return
      }
      if (editingText(e)) return
      const key = e.key.toLowerCase(),
        cmd = e.ctrlKey || e.metaKey
      if (key === '?' || (cmd && key === '/')) setPanel('Workflow guides')
      else if ((cmd && key === 'k' && !fiji && !e.shiftKey) || (cmd && e.shiftKey && key === 'p'))
        setPanel('Commands')
      else if (cmd && key === 'j') setPanel((p) => (p === 'Copilot' ? undefined : 'Copilot'))
      else if (cmd && key === 'o') open()
      else return
      e.preventDefault()
    }
    window.addEventListener('keydown', hot)
    return () => window.removeEventListener('keydown', hot)
  }, [fiji])

  return {
    data,
    show,
    recent,
    light,
    theme,
    autoTheme,
    toggleAutoTheme: (enabled: boolean) => {
      setAutoTheme(enabled)
      if (enabled) {
        localStorage.removeItem('theme')
        setLight(!!data && [modes[0], modes[3], modes[4]].some((m) => m === data.mode) && !data.dna)
      } else localStorage.theme = light ? 'light' : 'dark'
    },
    compact,
    setCompact,
    quant,
    setQuant,
    panel,
    setPanel,
    privacy,
    setPrivacy,
    privacyBusy,
    detected,
    ollama,
    ask,
    question,
    fiji,
    setFiji,
    guide,
    guides,
    input,
    load,
    loadSample,
    mode,
    openAssay,
    pendingAssay,
    clearPendingAssay: () => setPendingAssay(null),
    toast,
    notify,
    busy,
    wasmReady,
    open,
    openPath,
    openZarrFolder,
    captureGelBlotCamera,
    provider,
    setProvider,
    model,
    setModel,
    effort,
    setEffort,
    aiPrefs,
    setCliModel,
    setCliEffort,
    setCloudModel,
    setCloudEffort,
    connectAiProvider,
    bridge,
    handoff,
    imported,
    setImported,
    updateStatus,
    updateRelease,
    updateError,
    checkUpdatesOnStartup,
    setCheckUpdatesOnStartup,
    dismissedUpdateVersion,
    dismissUpdate,
    checkUpdatesNow,
  }
}

type Timeline = { history: Stage[]; index: number; gesture?: symbol }
const documents = new WeakMap<Dataset, Timeline>()
const historyLimit = 100

export function useSession(u: Studio, source: Dataset) {
  const [{ history, index }, setTimeline] = useState<Timeline>(
    () => documents.get(source) ?? { history: [initial(source)], index: 0 },
  )
  const editId = useRef(0)
  useEffect(
    () => () => {
      editId.current++
    },
    [],
  )
  useEffect(() => {
    documents.set(source, { history, index })
  }, [source, history, index])
  const s = history[index]

  const [tool, setTool] = useState<Tool>('Select')
  const [tab, setTab] = useState<Tab>('Display')
  const [ch, setCh] = useState(0)
  const [preprocessed, setPreprocessed] = useState<{
    label: string
    planes: Samples[][]
    timepoints?: Samples[][][]
  } | null>(null)
  const [advancedOverlay, setAdvancedOverlay] = useState<AdvancedOverlayState>({})
  const [brushClass, setBrushClass] = useState<0 | 1 | 2 | 3 | 4>(1)
  const [brushRadius, setBrushRadius] = useState(6)
  const brushMaskRef = useRef<Uint8Array>(new Uint8Array(source.width * source.height))
  const [brushVersion, setBrushVersion] = useState(0)

  useEffect(() => {
    setPreprocessed(null)
    setAdvancedOverlay({})
    brushMaskRef.current = new Uint8Array(source.width * source.height)
    setBrushVersion((v) => v + 1)
  }, [source])

  useEffect(() => {
    if (u.pendingAssay && u.pendingAssay.mode === source.mode) {
      const subMode = u.pendingAssay.subMode
      u.clearPendingAssay()
      setTab('Analysis')
      change({ subMode })
    }
  }, [u.pendingAssay, source.mode])

  const paintBrushSegment = useCallback(
    (x0: number, y0: number, x1: number, y1: number, cls = brushClass, rad = brushRadius) => {
      const w = source.width
      const h = source.height
      if (brushMaskRef.current.length !== w * h) {
        brushMaskRef.current = new Uint8Array(w * h)
      }
      const mask = brushMaskRef.current
      const dist = Math.hypot(x1 - x0, y1 - y0)
      const steps = Math.max(1, Math.ceil(dist / Math.max(1, rad * 0.35)))
      const r2 = rad * rad
      for (let st = 0; st <= steps; st++) {
        const cx = x0 + ((x1 - x0) * st) / steps
        const cy = y0 + ((y1 - y0) * st) / steps
        const minX = Math.max(0, Math.floor(cx - rad))
        const maxX = Math.min(w - 1, Math.ceil(cx + rad))
        const minY = Math.max(0, Math.floor(cy - rad))
        const maxY = Math.min(h - 1, Math.ceil(cy + rad))
        for (let py = minY; py <= maxY; py++) {
          const dy2 = (py - cy) * (py - cy)
          const rowOff = py * w
          for (let px = minX; px <= maxX; px++) {
            const dx = px - cx
            if (dx * dx + dy2 <= r2) {
              mask[rowOff + px] = cls
            }
          }
        }
      }
      setBrushVersion((v) => v + 1)
    },
    [source.width, source.height, brushClass, brushRadius],
  )

  const clearBrush = useCallback(() => {
    brushMaskRef.current = new Uint8Array(source.width * source.height)
    setBrushVersion((v) => v + 1)
  }, [source.width, source.height])

  const autoSeedBrush = useCallback(() => {
    const w = source.width
    const h = source.height
    const plane = source.planes[clamp(s.z, 0, source.planes.length - 1)]?.[clamp(ch, 0, source.names.length - 1)] ?? source.planes[0]![0]!
    const mask = new Uint8Array(w * h)
    // Compute deterministic p20 (background) & p92 (foreground) percentiles from raw image intensities
    const stride = Math.max(1, Math.floor(plane.length / 4096))
    const sample: number[] = []
    for (let i = 0; i < plane.length; i += stride) {
      const val = plane[i]!
      if (Number.isFinite(val)) sample.push(val)
    }
    sample.sort((a, b) => a - b)
    const p20 = sample[Math.floor(sample.length * 0.2)] ?? 0
    const p92 = sample[Math.floor(sample.length * 0.92)] ?? 1
    let c1 = 0
    let c2 = 0
    const step = Math.max(2, Math.floor(Math.min(w, h) / 48))
    for (let y = 4; y < h - 4 && (c1 < 120 || c2 < 120); y += step) {
      for (let x = 4; x < w - 4 && (c1 < 120 || c2 < 120); x += step) {
        const val = plane[y * w + x]!
        if (val <= p20 && c1 < 120) {
          for (let dy = -1; dy <= 1; dy++) {
            for (let dx = -1; dx <= 1; dx++) {
              mask[(y + dy) * w + (x + dx)] = 1
            }
          }
          c1 += 9
        } else if (val >= p92 && c2 < 120) {
          for (let dy = -1; dy <= 1; dy++) {
            for (let dx = -1; dx <= 1; dx++) {
              mask[(y + dy) * w + (x + dx)] = 2
            }
          }
          c2 += 9
        }
      }
    }
    // Guarantee non-empty seeds for both classes even on nearly uniform planes
    if (c1 === 0) {
      for (let y = 2; y < Math.min(h, 10); y++)
        for (let x = 2; x < Math.min(w, 10); x++) mask[y * w + x] = 1
    }
    if (c2 === 0) {
      const cy = Math.floor(h / 2)
      const cx = Math.floor(w / 2)
      for (let y = Math.max(0, cy - 4); y < Math.min(h, cy + 4); y++)
        for (let x = Math.max(0, cx - 4); x < Math.min(w, cx + 4); x++) mask[y * w + x] = 2
    }
    brushMaskRef.current = mask
    setBrushVersion((v) => v + 1)
  }, [source, s.z, ch])
  const d = useMemo(() => {
    if (s.woundView && source.wound) {
      const {frames,width,height,pixelSize}=source.wound
      return {...source, width, height:height??frames[0].length/width, pixelSize, planes:[[frames[s.t]]], names:['Wound'], timepoints:frames.map(f=>[[f]]), sha256:undefined, blake3:undefined}
    }
    const frames = preprocessed?.timepoints ?? source.timepoints
    const basePlanes = preprocessed?.planes ?? source.planes
    const wound =
      frames && frames.length > 1 && source.mode === modes[4]
        ? {
            frames: frames.map((stack) => stack[s.z][ch]),
            width: source.width,
            height: source.height,
            dt: s.dtHours ?? 1,
            pixelSize: source.pixelSize,
          }
        : source.wound
    return {
      ...source,
      planes: frames?.[s.t] ?? basePlanes,
      timepoints: frames,
      wound,
    }
  }, [source, preprocessed, s.t, s.z, s.dtHours, ch, s.woundView])
  const [split, setSplit] = useState(false)
  const [ortho, setOrtho] = useState(false)
  const [selected, select] = useState(-1)
  const [pending, setPending] = useState<Roi[]>([])
  const [edited, setEdited] = useState(false)
  const [analysisRun, rerun] = useState(0)
  const [snapshot, setWasmSnap] = useState<WasmAnalysisSnapshot>()
  const proofreadCellReqRef = useRef(0)
  const {wasmSnap,...gates}=useGates(d,s,snapshot)
  const [backend, setBackend] = useState('Initializing')
  const [createdAt] = useState(() => new Date().toISOString())
  const [hud, setHud] = useState('')
  const [solo, setSolo] = useState<{ ch: number; previous: boolean[] }>()
  const scope = s.scope && d.mode === modes[1] ? s.rois[selected] : undefined
  const camera = useRef<(action: string | Roi) => void>(() => {})

  // Run real Rust WASM analysis reactively on active document/slice/channel
  useEffect(() => {
    let active = true
    setWasmSnap(undefined)
    void analyzeDocumentWasm(d, s, ch, scope)
      .then((snap) => {
        if (active) setWasmSnap(snap)
      })
      .catch((err) => {
        if (active) u.notify('Analysis failed: ' + (err instanceof Error ? err.message : String(err)))
      })
    return () => {
      active = false
    }
  }, [
    analysisRun,
    d,
    s.z,
    ch,
    s.rim,
    s.stain,
    s.customStainMatrix,
    s.pixelSizeOverride,
    s.threshold,
    s.scoring,
    s.subMode === 'stereology',
    s.channelA,
    s.channelB,
    scope,
    s.segmentation,
    s.nuclear,
    s.signal,
    s.ringWidth,
    s.autoGate,
    s.tiers,
    s.polarity,
    s.background,
    s.laneAdjustments,
    s.spheroid,
    s.layout,
    s.layout === 'Oval ROIs' ? s.rois : null,
  ])

  const propose = (regions: Roi[], nudged = false) => {
    setPending(regions)
    setEdited(nudged)
  }

  function review(accepted: boolean) {
    const status = accepted ? (edited ? 'accepted_with_edits' : 'accepted') : 'rejected'
    const rois = accepted ? [...s.rois, ...pending] : s.rois
    change({ reviews: [...s.reviews, { status, z: s.z, regions: pending }], rois })
    if (accepted) select(rois.length - 1)
    propose([])
  }

  const restore = (i: number) => {
    const target = clamp(i, 0, history.length - 1)
    if (target === index) return
    editId.current++
    setTimeline(({ history: h }) => ({ history: h, index: clamp(i, 0, h.length - 1) }))
    propose([])
    select(-1)
    setSolo(undefined)
  }

  function change(patch: Partial<Stage>, gesture?: symbol) {
    editId.current++
    if ((patch.z !== undefined && patch.z !== s.z) || (patch.t !== undefined && patch.t !== s.t)) propose([])
    setTimeline((prev) => {
      const merge = gesture !== undefined && gesture === prev.gesture
      const end = prev.index + (merge ? 0 : 1)
      const history = prev.history.slice(Math.max(0, end - historyLimit + 1), end)
      history.push({ ...prev.history[prev.index], ...patch })
      return { history, index: history.length - 1, gesture }
    })
  }

  function channel(i: number, alt = false) {
    const reset = alt && solo?.ch === i
    const previous = solo?.previous ?? s.channels.map((c) => c.visible)
    change({
      channels: s.channels.map((c, j) => ({
        ...c,
        visible: reset ? previous[j] : alt ? i === j : i === j ? !c.visible : c.visible,
      })),
    })
    setSolo(!alt || reset ? undefined : { ch: i, previous })
    setCh(i)
  }

  const rois = (rs: Roi[]) => {
    change({ rois: rs })
    select(rs.length - 1)
  }

  const exclude = (lanes: number[]) => {
    const unique = [...new Set(lanes)].sort((a, b) => a - b)
    const count = wasmSnap?.blot?.lane_count ?? Math.max(unique.length + 1, s.reference + 1)
    let reference = s.reference
    if (unique.includes(reference)) {
      const next = Array.from({ length: count }, (_, idx) => idx).find((idx) => !unique.includes(idx))
      if (next !== undefined) reference = next
    }
    change({ excluded: unique, reference })
  }

  const auto = () => {
    const ticket = ++editId.current
    void detectLanesWasm(d, s.z, s, ch)
      .then((detected) => {
        if (ticket !== editId.current) return
        const retained = s.rois.filter((r) => r.kind !== 'Band' && r.kind !== 'Lane')
        const next = [...retained, ...detected]
        change({ rois: next })
        select(-1)
        setTab('Analysis')
      })
      .catch((err) => {
        if (ticket === editId.current) {
          u.notify('Lane detection failed: ' + (err instanceof Error ? err.message : String(err)))
        }
      })
  }

  const slice = (delta: number) =>
    change({ z: clamp(s.z + delta, 0, d.planes.length - 1), projection: 'Slice' })
  const plot = () => u.setQuant(true)

  useEffect(() => {
    if (u.imported?.length) {
      rois([...s.rois, ...u.imported])
      u.setImported(undefined)
      setTab('ROIs')
    }
  }, [u.imported])

  const exportFijiRois = useCallback(async () => {
    if (!s.rois.length) {
      u.notify('Draw or import at least one ROI before exporting.')
      return
    }
    try {
      const { bytes, extension, count } = await exportRoisToFiji(s.rois as InteropRoi[])
      const stem = d.name.replace(/\.[^.]+$/, '') || 'pixelogy'
      const filename = extension === '.roi' ? `${stem}.roi` : `${stem}-RoiSet.zip`
      download(
        filename,
        new Blob([bytes.slice()], {
          type: extension === '.zip' ? 'application/zip' : 'application/octet-stream',
        }),
      )
      u.notify(`Exported ${count} ROI${count === 1 ? '' : 's'} as Fiji ${extension}`)
    } catch (e) {
      u.notify('Fiji ROI export failed: ' + (e instanceof Error ? e.message : String(e)))
    }
  }, [s.rois, d.name, u])

  const exportQuPathGeoJson = useCallback(() => {
    if (!s.rois.length) {
      u.notify('Draw or import at least one ROI before exporting.')
      return
    }
    try {
      const collection = exportRoisToQuPathGeoJson(s.rois as InteropRoi[])
      if (!collection.features.length) {
        u.notify('No exportable ROIs found.')
        return
      }
      const stem = d.name.replace(/\.[^.]+$/, '') || 'pixelogy'
      download(
        `${stem}.geojson`,
        new Blob([JSON.stringify(collection, null, 2)], { type: 'application/geo+json' }),
      )
      u.notify(
        `Exported ${collection.features.length} ROI${collection.features.length === 1 ? '' : 's'} as QuPath GeoJSON`,
      )
    } catch (e) {
      u.notify('QuPath GeoJSON export failed: ' + (e instanceof Error ? e.message : String(e)))
    }
  }, [s.rois, d.name, u])

  useEffect(() => {
    function key(e: KeyboardEvent) {
      if (u.panel || editingText(e)) return
      const digit = e.altKey && /^Digit[1-9]$/.test(e.code) ? e.code.slice(-1) : e.key
      const k = digit.toLowerCase(),
        cmd = e.metaKey || e.ctrlKey
      const tools: Record<string, Tool> = {
        r: 'Rectangle',
        l: 'Line',
        o: 'Oval',
        p: 'Polygon',
        f: 'Freehand',
        w: 'Wand',
        v: 'Select',
        h: 'Pan',
      }
      if (cmd && k === 'z') restore(index + (e.shiftKey ? 1 : -1))
      else if (cmd && k === 'y') restore(index + 1)
      else if (cmd && k === '0') camera.current('fit')
      else if (cmd && k === 'm') plot()
      else if (cmd && k === '1' && d.mode !== modes[0]) camera.current('native')
      else if (cmd && d.mode === modes[0] && k === '1') auto()
      else if (cmd && d.mode === modes[0] && k === '2') setTool('Lane')
      else if (
        (cmd && d.mode === modes[0] && k === '3') ||
        (k === 'k' && (u.fiji ? cmd && !e.shiftKey : !cmd && e.shiftKey))
      )
        plot()
      else if (cmd) return
      else if (k === '.' || k === ',') slice(k === '.' ? 1 : -1)
      else if ((k === '[' || k === ']') && (d.timepoints?.length ?? 1) > 1)
        change({ t: clamp(s.t + (k === ']' ? 1 : -1), 0, (d.timepoints?.length ?? 1) - 1) })
      else if (k === '+' || k === '=' || k === '-') camera.current(k === '-' ? '-' : '+')
      else if (k === '0') change({ channels: s.channels.map((c) => ({ ...c, visible: true })) })
      else if (/^[1-9]$/.test(k) && +k <= s.channels.length) channel(+k - 1, e.altKey)
      else if (e.shiftKey && (k === 'z' || k === 'c')) {
        setTab('Display')
        requestAnimationFrame(() =>
          document.getElementById(k === 'c' ? 'contrast' : 'channels')?.scrollIntoView(),
        )
      } else if (k === 'b' && !e.shiftKey && d.mode === modes[2]) {
        setTool('Brush')
        setTab('Analysis')
        if (s.subMode !== 'classifier') change({ subMode: 'classifier' })
      } else if (k === 'c' && !e.shiftKey) {
        if (d.mode === modes[2] && s.subMode === 'classifier' && tool === 'Brush') {
          clearBrush()
          u.notify('Cleared brush strokes')
        } else if (d.names.length > 1) {
          setCh((cur) => (cur + 1) % d.names.length)
        } else {
          setTab('Display')
          requestAnimationFrame(() => document.getElementById('contrast')?.scrollIntoView())
        }
      } else if (tools[k]) setTool(tools[k])
      else if (k === 'a' && !e.shiftKey) {
        const a = d.planes[s.z][ch]
        const bounds = contrastWindow(a, d.ceiling)
        change({ channels: s.channels.map((item, j) => (j === ch ? { ...item, ...bounds } : item)) })
      } else if (k === 's' && e.shiftKey && d.names.length > 1) setSplit(!split)
      else if ((k === 'backspace' || k === 'delete') && s.rois[selected])
        rois(s.rois.filter((_, i) => i !== selected))
      else if (k.startsWith('arrow') && s.rois[selected] && !(e.target instanceof HTMLInputElement)) {
        const r = s.rois[selected],
          step = e.shiftKey ? 10 : 1,
          edge = r.kind === 'Line' ? 1 : 0
        const x = clamp(
          r.x + (k === 'arrowleft' ? -step : k === 'arrowright' ? step : 0),
          Math.max(0, -r.w),
          d.width - edge - Math.max(0, r.w),
        )
        const y = clamp(
          r.y + (k === 'arrowup' ? -step : k === 'arrowdown' ? step : 0),
          Math.max(0, -r.h),
          d.height - edge - Math.max(0, r.h),
        )
        const dx = x - r.x
        const dy = y - r.y
        const shifted: Roi = {
          ...r,
          x,
          y,
          ...(r.points
            ? { points: r.points.map(([px, py]) => [px + dx, py + dy] as [number, number]) }
            : {}),
          ...(r.subtractPoints
            ? {
                subtractPoints: r.subtractPoints.map((hole) =>
                  hole.map(([px, py]) => [px + dx, py + dy] as [number, number]),
                ),
              }
            : {}),
        }
        change({ rois: s.rois.with(selected, shifted) })
      } else return
      e.preventDefault()
    }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  })

  function recipe(patch: Partial<Stage> = {}) {
    const current = history[index]
    const next = { ...current, ...patch }
    return buildSessionRecipe({
      d,
      s: next,
      ch,
      selected,
      createdAt,
      wasmSnap,
      gateCut: gates.gate?.cut,
      sameColocChannels:
        next.channelA === current.channelA && next.channelB === current.channelB,
    })
  }

  const applyProofreadLabels = useCallback(
    (nextLabels: Uint32Array, _editedCount: number) => {
      const copyLabels = new Uint32Array(nextLabels)
      const uniqueIds = new Set<number>()
      for (let i = 0; i < copyLabels.length; i++) {
        const id = copyLabels[i]!
        if (id > 0) uniqueIds.add(id)
      }
      const objectCount = uniqueIds.size

      setAdvancedOverlay((prev) =>
        prev.onnxMask
          ? {
              ...prev,
              onnxMask: {
                ...prev.onnxMask,
                labels: copyLabels,
                objectCount,
              },
            }
          : prev,
      )

      setWasmSnap((prev) => {
        if (!prev) {
          return {
            computedBy: 'Rust WASM',
            segmentation: {
              nucleiLabels: copyLabels,
              wholeCellLabels: copyLabels,
              width: d.width,
              height: d.height,
              objectCount,
              labelsSha256: '',
            },
          }
        }
        const next: WasmAnalysisSnapshot = { ...prev }
        if (d.mode === modes[4] && s.spheroid) {
          next.spheroidMask = copyLabels
        } else if (d.mode === modes[4] && !s.manualColony && prev.colonyMask) {
          next.colonyMask = copyLabels
        } else if (d.mode === modes[3] && s.scoring === 'Nuclear' && prev.histology) {
          next.histology = { ...prev.histology, nucleiLabels: copyLabels }
        } else if (prev.segmentation) {
          next.segmentation = {
            ...prev.segmentation,
            nucleiLabels: copyLabels,
            wholeCellLabels: copyLabels,
            objectCount,
          }
        } else {
          next.segmentation = {
            nucleiLabels: copyLabels,
            wholeCellLabels: copyLabels,
            width: d.width,
            height: d.height,
            objectCount,
            labelsSha256: '',
          }
        }
        return next
      })

      const ticket = ++proofreadCellReqRef.current
      const slice = d.planes[s.z] ?? d.planes[0]
      if (!slice || slice.length === 0) return
      const pxUm = effectivePixelSize(d, s) ?? 1.0
      void runExtractCellTableWasm({
        nucLabels: copyLabels,
        experimentId: 'unknown',
        biologicalReplicateId: 'unknown',
        technicalReplicateId: 'unknown',
        wholeCellLabels: copyLabels,
        width: d.width,
        height: d.height,
        pixelSizeUm: pxUm,
        channels: d.names.slice(0, slice.length).map((name, idx) => ({
          name,
          data: slice[idx]!,
        })),
      })
        .then((cellTable) => {
          if (proofreadCellReqRef.current !== ticket) return
          setWasmSnap((prev) => (prev ? { ...prev, cellTable } : prev))
        })
        .catch(() => {
          // Optional WASM table extraction if WASM runtime not loaded
        })
    },
    [d, s],
  )

  return {
    source,
    d,
    s,
    u,
    wasmSnap,
    applyProofreadLabels,
    ...gates,
    preprocessLabel: preprocessed?.label ?? null,
    applyPreprocess: (label: string, planes: Samples[][], timepoints?: Samples[][][]) =>
      setPreprocessed({ label, planes, timepoints }),
    resetPreprocess: () => {
      setPreprocessed(null)
      const defaults = initial(source).channels
      change({
        channels: s.channels.map((item, idx) =>
          defaults[idx] ? { ...item, min: defaults[idx].min, max: defaults[idx].max } : item,
        ),
      })
    },
    advancedOverlay,
    setAdvancedOverlay,
    brush: {
      activeClass: brushClass,
      setActiveClass: setBrushClass,
      radius: brushRadius,
      setRadius: setBrushRadius,
      maskRef: brushMaskRef,
      version: brushVersion,
      paintSegment: paintBrushSegment,
      clear: clearBrush,
      autoSeed: autoSeedBrush,
    },
    rerun: () => rerun((i) => i + 1),
    change,
    index,
    history,
    restore,
    tool,
    setTool,
    tab,
    setTab,
    ch,
    setCh,
    ortho,
    split,
    setSplit,
    scope,
    setOrtho,
    selected,
    select,
    pending,
    propose,
    review,
    backend,
    setBackend,
    hud,
    setHud,
    camera,
    channel,
    rois,
    exclude,
    auto,
    slice,
    recipe,
    exportFijiRois,
    exportQuPathGeoJson,
  }
}

export function buildSessionRecipe({
  d,
  s,
  ch,
  selected = -1,
  createdAt = new Date().toISOString(),
  wasmSnap,
  gateCut,
  sameColocChannels = true,
}: {
  d: Dataset
  s: Stage
  ch: number
  selected?: number
  createdAt?: string
  wasmSnap?: WasmAnalysisSnapshot
  gateCut?: number
  sameColocChannels?: boolean
}) {
  const { laneIdx, targetIdx } = laneSelection(s)
  const autoPlate = !s.manualColony && !s.spheroid && !!wasmSnap?.colony
  const effPx = effectivePixelSize(d, s)
  const hasLaneEdits = s.laneAdjustments && Object.keys(s.laneAdjustments).length > 0
  const expectedLaneCount =
    wasmSnap?.blot?.lane_count ?? Math.max(1, s.rois.filter((r) => r.kind === 'Lane').length || 6)
  const roiInputs = s.rois.map((_, i) => 'roi' + i)
  const analysisInputs =
    d.mode === modes[0]
      ? ['source', 'bg', 'lanes', ...roiInputs]
      : d.mode === extraModes[1]
        ? ['source', 'segment', ...roiInputs]
        : ['source', ...roiInputs]

  return RecipeV1Schema.parse({
    schemaVersion: 'bioimg-recipe-v1',
    recipeId: 'session-' + createdAt.replace(/[^a-zA-Z0-9]/g, '').slice(0, 14),
    name: d.name,
    createdAt,
    engineVersion: PIXELOGY_VERSION,
    determinism: {
      prng: 'chacha8',
      floatPolicy: 'exact-u64-i128-and-neumaier-f64',
      seed: d.seed ?? 42,
      rawInputHashRequired: !!d.sha256,
    },
    steps: [
      {
        stepId: 'source',
        op: 'io.open',
        params: {
          name: d.name,
          sha256: d.sha256,
          fixture: d.fixture,
          fixtureId: d.fixtureId,
          z: s.z,
          t: s.t,
          channel: ch,
          engine: d.engine,
          ...(effPx ? { pixelSizeUm: effPx } : {}),
        },
      },
      ...(s.pstash
        ? [{ stepId: 'ladder', op: 'handoff.importPstash', params: s.pstash, inputs: ['source'] }]
        : []),
      ...s.reviews.flatMap(({ regions, z, status }, i) => [
        {
          stepId: 'proposal' + i,
          op: 'overlay.propose',
          inputs: ['source'],
          params: { status: 'proposed', z, regions },
        },
        {
          stepId: 'review' + i,
          op: status === 'rejected' ? 'overlay.reject' : 'overlay.accept',
          inputs: ['proposal' + i],
          params: { status },
        },
      ]),
      ...s.rois.map((r, i) => ({ stepId: 'roi' + i, op: 'roi.create', inputs: ['source'], params: r })),
      {
        stepId: 'qc',
        op: 'audit.checkSaturation',
        inputs: ['source'],
        params: { ceiling: Number.isFinite(d.ceiling) ? d.ceiling : null },
      },
      ...(d.mode === modes[0]
        ? [
            {
              stepId: 'bg',
              op: 'preprocess.subtractBackground',
              inputs: ['source'],
              params: {
                method: s.background.toLowerCase().replace(/[- ]/g, '_'),
                radiusPx: 50,
                lightBackground: lightBackground(d, s.z, s.polarity, ch),
              },
            },
            {
              stepId: 'lanes',
              op: 'blot.detectLanes',
              inputs: ['bg'],
              params: {
                channel: ch,
                expectedLaneCount,
              },
              parityBadge: 'APPROXIMATE',
            },
          ]
        : []),
      ...(d.mode === extraModes[1]
        ? [
            {
              stepId: 'segment',
              op: 'segment.threshold',
              inputs: ['source'],
              params: {
                channel: ch,
                method: s.segmentation,
                ...(s.segmentation === 'manual' ? { threshold: s.threshold } : {}),
              },
              parityBadge: 'EXACT',
            },
          ]
        : []),
      {
        stepId: 'analysis',
        op:
          d.mode === modes[0]
            ? 'blot.quantifyBands'
            : d.mode === modes[1]
              ? 'quant.colocalization'
              : d.mode === modes[2]
                ? 'quant.spatialRipley'
                : d.mode === modes[3]
                  ? 'segment.threshold'
                  : d.mode === extraModes[0]
                    ? 'quant.kymograph'
                    : d.mode === extraModes[1]
                      ? 'quant.singleCellTable'
                      : d.mode === extraModes[2]
                        ? 'audit.reviewer2'
                        : s.spheroid
                          ? 'quant.spheroid'
                          : 'quant.colony',
        inputs: analysisInputs,
        params: {
          channel: ch,
          channel1: s.channelA,
          channel2: s.channelB,
          t: s.t,
          z: s.z,
          roiIndex: s.scope && s.rois[selected] ? selected : undefined,
          nuclearChannel: s.nuclear,
          ...(effPx ? { pixelSizeUm: effPx } : {}),
          ...(d.mode === modes[0]
            ? {
                referenceLane: s.reference + 1,
                excludedLanes: s.excluded.map((i) => i + 1),
                ...(hasLaneEdits ? { laneAdjustments: s.laneAdjustments } : {}),
              }
            : {}),
          ...(d.mode === modes[1]
            ? {
                autoGate: s.autoGate,
                minSnr: s.snr,
                signalChannel: s.signal,
                ringWidthPx: s.ringWidth,
                segmentation: s.segmentation,
              }
            : {}),
          ...(d.mode === modes[2]
            ? {
                gateFeature: s.gateFeature,
                gatePreset: s.gatePreset,
                gateCut,
                markerChannel: s.signal,
                gatedRipley: s.gatedRipley,
                ringWidthPx: s.ringWidth,
              }
            : {}),
          ...(d.mode === modes[3] ? { tierOd: s.tiers } : {}),
          ...(d.mode === modes[4]
            ? {
                minAreaPx: s.minArea,
                maxAreaPx: s.maxArea,
                minCircularity: s.minCirc,
                woundView: s.woundView,
              }
            : {}),
          layout: s.layout,
          dtHours: s.dtHours,
          scoring: s.scoring,
          ...((d.mode === modes[2] && s.segmentation !== 'manual') || autoPlate
            ? { thresholdMethod: autoPlate ? 'otsu' : s.segmentation }
            : { threshold: s.threshold }),
          rim: s.rim,
          stain: s.stain,
          norm: s.norm,
          lane: laneIdx,
          target: targetIdx,
          detector: Number.isFinite(s.detector) ? s.detector : null,
          psfPx: sameColocChannels ? wasmSnap?.colocalization?.costes_psf_block_size_px : undefined,
          costesRandomizations: 40,
        },
        parityBadge: 'APPROXIMATE',
      },
    ],
  })
}
