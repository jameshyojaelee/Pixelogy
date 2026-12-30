import type { PrivacyTier } from '@pixelogy/data'
import webPackage from '../../package.json'

export const PIXELOGY_APP_VERSION: string =
  typeof webPackage?.version === 'string' && webPackage.version.trim().length > 0
    ? webPackage.version.trim()
    : '0.2.4'

export const PIXELOGY_REPO = 'jameshyojaelee/Pixelogy'
export const OPENSCIENCEINFRA_UPDATES_API_URL =
  'https://openscienceinfra.com/api/updates/pixelogy'
export const GITHUB_LATEST_RELEASE_API_URL =
  'https://api.github.com/repos/jameshyojaelee/Pixelogy/releases/latest'

function detectPixelogyRuntimeOs(): 'macos' | 'windows' | 'linux' | 'web' {
  if (typeof window === 'undefined') return 'web'
  const isTauri = '__TAURI__' in window || '__TAURI_INTERNALS__' in window
  if (!isTauri) return 'web'
  const ua = (typeof navigator !== 'undefined' ? navigator.userAgent : '').toLowerCase()
  if (ua.includes('mac')) return 'macos'
  if (ua.includes('win')) return 'windows'
  return 'linux'
}

export function buildOsiUpdateCheckUrl(currentVersion: string): string {
  const os = detectPixelogyRuntimeOs()
  return `${OPENSCIENCEINFRA_UPDATES_API_URL}?v=${encodeURIComponent(currentVersion)}&os=${os}&arch=unknown`
}
export const PIXELOGY_DOWNLOAD_PAGE_URL = 'https://jameshyojaelee.github.io/Pixelogy/download/'
export const PIXELOGY_RELEASES_PAGE_URL = 'https://github.com/jameshyojaelee/Pixelogy/releases'
export const UPDATE_CHECK_TIMEOUT_MS = 5000

export const STORAGE_CHECK_UPDATES_ON_STARTUP_KEY = 'pixelogy:check-updates-on-startup:v1'
export const STORAGE_DISMISSED_UPDATE_VERSION_KEY = 'pixelogy:dismissed-update-version:v1'
export const STORAGE_LAST_UPDATE_CHECK_AT_KEY = 'pixelogy:last-update-check-at:v1'
export const UPDATE_CHECK_COOLDOWN_MS = 24 * 60 * 60 * 1000

export interface ParsedSemver {
  major: number
  minor: number
  patch: number
  prerelease: string[]
  raw: string
}

export interface ReleaseInfo {
  tagName: string
  version: string
  htmlUrl: string
  downloadUrl: string
  publishedAt: string | null
  notes: string
}

export type UpdateCheckStatus =
  | 'idle'
  | 'checking'
  | 'up-to-date'
  | 'update-available'
  | 'offline'
  | 'error'

export interface UpdateCheckResult {
  status: Exclude<UpdateCheckStatus, 'idle' | 'checking'>
  currentVersion: string
  release?: ReleaseInfo
  error?: string
  checkedAt?: string
}

export interface StorageLike {
  getItem(key: string): string | null
  setItem(key: string, value: string): void
  removeItem(key: string): void
}

const SEMVER_RE =
  /^[vV]?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$/

const DIGITS_ONLY_RE = /^\d+$/

/**
 * Parses a SemVer 2.0.0 string with optional leading `v`/`V`, pre-release tags,
 * and build metadata (`+...`, ignored for precedence). Returns `null` if invalid.
 */
export function parseSemver(raw: string): ParsedSemver | null {
  if (typeof raw !== 'string') return null
  const trimmed = raw.trim()
  if (!trimmed) return null
  const match = SEMVER_RE.exec(trimmed)
  if (!match) return null

  const major = Number(match[1])
  const minor = Number(match[2])
  const patch = Number(match[3])
  if (!Number.isSafeInteger(major) || !Number.isSafeInteger(minor) || !Number.isSafeInteger(patch)) {
    return null
  }

  const prerelease = match[4] ? match[4].split('.') : []
  return { major, minor, patch, prerelease, raw: trimmed }
}

/**
 * Strips leading whitespace and optional `v`/`V` prefix from a release tag or version string.
 */
export function normalizeReleaseVersion(tagName: string): string {
  return tagName.trim().replace(/^[vV]/, '')
}

/**
 * Compares two SemVer strings according to SemVer 2.0.0 section 11 precedence rules.
 * Returns `-1` when `a < b`, `0` when `a === b` (or if either cannot be parsed), and `1` when `a > b`.
 */
export function compareSemver(a: string, b: string): -1 | 0 | 1 {
  const pa = parseSemver(a)
  const pb = parseSemver(b)
  if (!pa || !pb) return 0

  if (pa.major !== pb.major) return pa.major < pb.major ? -1 : 1
  if (pa.minor !== pb.minor) return pa.minor < pb.minor ? -1 : 1
  if (pa.patch !== pb.patch) return pa.patch < pb.patch ? -1 : 1

  const aPre = pa.prerelease
  const bPre = pb.prerelease
  if (aPre.length === 0 && bPre.length === 0) return 0
  if (aPre.length === 0) return 1
  if (bPre.length === 0) return -1

  const len = Math.max(aPre.length, bPre.length)
  for (let i = 0; i < len; i += 1) {
    const idA = aPre[i]
    const idB = bPre[i]
    if (idA === undefined) return -1
    if (idB === undefined) return 1
    if (idA === idB) continue

    const aNum = DIGITS_ONLY_RE.test(idA)
    const bNum = DIGITS_ONLY_RE.test(idB)
    if (aNum && bNum) {
      const nA = Number(idA)
      const nB = Number(idB)
      if (nA !== nB) return nA < nB ? -1 : 1
      continue
    }
    if (aNum !== bNum) return aNum ? -1 : 1
    return idA < idB ? -1 : 1
  }

  return 0
}

/**
 * Returns `true` strictly when both versions are valid SemVer and `candidate > current`.
 */
export function isNewerVersion(candidate: string, current: string): boolean {
  if (!parseSemver(candidate) || !parseSemver(current)) return false
  return compareSemver(candidate, current) > 0
}

/**
 * Validates that a release or download URL is an HTTPS link belonging exclusively to
 * Pixelogy's GitHub Releases or Pixelogy's official GitHub Pages download page.
 */
export function sanitizeReleaseUrl(
  rawUrl: string | null | undefined,
  fallback: string = PIXELOGY_RELEASES_PAGE_URL,
): string {
  if (typeof rawUrl !== 'string') return fallback
  const trimmed = rawUrl.trim()
  if (!trimmed || /[\s\\]/.test(trimmed)) return fallback

  let parsed: URL
  try {
    parsed = new URL(trimmed)
  } catch {
    return fallback
  }

  if (parsed.protocol !== 'https:') return fallback
  if (parsed.username || parsed.password) return fallback
  if (parsed.port && parsed.port !== '443') return fallback

  const host = parsed.hostname.toLowerCase()
  const pathname = parsed.pathname

  const isGithubReleases =
    host === 'github.com' &&
    (pathname === '/jameshyojaelee/Pixelogy/releases' ||
      pathname.startsWith('/jameshyojaelee/Pixelogy/releases/'))

  const isDownloadPage =
    host === 'jameshyojaelee.github.io' &&
    (pathname === '/Pixelogy/download' || pathname.startsWith('/Pixelogy/download/'))

  if (!isGithubReleases && !isDownloadPage) {
    return fallback
  }

  return parsed.toString()
}

function truncateNotes(raw: unknown, maxChars = 600): string {
  if (typeof raw !== 'string') return ''
  const trimmed = raw.trim()
  if (trimmed.length <= maxChars) return trimmed
  return `${trimmed.slice(0, maxChars).trimEnd()}...`
}

/**
 * Parses a GitHub `/releases/latest` JSON payload into a validated `ReleaseInfo`.
 */
export function parseGitHubReleasePayload(payload: unknown): ReleaseInfo {
  if (!payload || typeof payload !== 'object') {
    throw new Error('Unexpected GitHub release response payload')
  }
  const rec = payload as Record<string, unknown>
  const tagName = typeof rec.tag_name === 'string' ? rec.tag_name.trim() : ''
  if (!tagName) {
    throw new Error('GitHub release payload is missing tag_name')
  }
  const version = normalizeReleaseVersion(tagName)
  if (!parseSemver(version)) {
    throw new Error(`Invalid semantic version in GitHub release tag "${tagName}"`)
  }

  const htmlUrl = sanitizeReleaseUrl(
    typeof rec.html_url === 'string' ? rec.html_url : undefined,
    PIXELOGY_RELEASES_PAGE_URL,
  )
  const publishedAt =
    typeof rec.published_at === 'string' && rec.published_at.trim().length > 0
      ? rec.published_at.trim()
      : null
  const notes = truncateNotes(rec.body)

  return {
    tagName,
    version,
    htmlUrl,
    downloadUrl: PIXELOGY_DOWNLOAD_PAGE_URL,
    publishedAt,
    notes,
  }
}

function defaultStorage(): StorageLike | null {
  try {
    return typeof localStorage !== 'undefined' ? localStorage : null
  } catch {
    return null
  }
}

/**
 * Reads the "Check for updates on startup" preference.
 * Defaults to `false` on web (`defaultWhenUnset = false`) and `true` on standalone desktop
 * when callers pass `defaultWhenUnset = true`, while always honoring explicit user opt-out.
 */
export function readCheckUpdatesOnStartup(
  storage: StorageLike | null = defaultStorage(),
  defaultWhenUnset = false,
): boolean {
  if (!storage) return defaultWhenUnset
  try {
    const raw = storage.getItem(STORAGE_CHECK_UPDATES_ON_STARTUP_KEY)
    if (raw === 'true') return true
    if (raw === 'false') return false
    return defaultWhenUnset
  } catch {
    return defaultWhenUnset
  }
}

export function shouldRunScheduledUpdateCheck(
  nowMs: number = Date.now(),
  storage: StorageLike | null = defaultStorage(),
  cooldownMs: number = UPDATE_CHECK_COOLDOWN_MS,
): boolean {
  if (!storage) return true
  try {
    const raw = storage.getItem(STORAGE_LAST_UPDATE_CHECK_AT_KEY)
    if (!raw) return true
    const lastMs = Number(raw)
    if (!Number.isFinite(lastMs) || lastMs <= 0) return true
    return nowMs - lastMs >= cooldownMs
  } catch {
    return true
  }
}

export function recordUpdateCheckTimestamp(
  nowMs: number = Date.now(),
  storage: StorageLike | null = defaultStorage(),
): void {
  if (!storage) return
  try {
    storage.setItem(STORAGE_LAST_UPDATE_CHECK_AT_KEY, String(nowMs))
  } catch {
    // Ignore storage quota or private-mode restrictions
  }
}

export function writeCheckUpdatesOnStartup(
  enabled: boolean,
  storage: StorageLike | null = defaultStorage(),
): void {
  if (!storage) return
  try {
    storage.setItem(STORAGE_CHECK_UPDATES_ON_STARTUP_KEY, enabled ? 'true' : 'false')
  } catch {
    // Ignore storage quota or private-mode restrictions
  }
}

export function readDismissedUpdateVersion(
  storage: StorageLike | null = defaultStorage(),
): string | null {
  if (!storage) return null
  try {
    const raw = storage.getItem(STORAGE_DISMISSED_UPDATE_VERSION_KEY)
    return raw && raw.trim().length > 0 ? normalizeReleaseVersion(raw) : null
  } catch {
    return null
  }
}

export function writeDismissedUpdateVersion(
  version: string | null,
  storage: StorageLike | null = defaultStorage(),
): void {
  if (!storage) return
  try {
    if (!version || !version.trim()) {
      storage.removeItem(STORAGE_DISMISSED_UPDATE_VERSION_KEY)
    } else {
      storage.setItem(STORAGE_DISMISSED_UPDATE_VERSION_KEY, normalizeReleaseVersion(version))
    }
  } catch {
    // Ignore storage errors
  }
}

export function isUpdateDismissed(
  version: string,
  dismissedVersion: string | null | undefined,
): boolean {
  if (!dismissedVersion) return false
  return normalizeReleaseVersion(version) === normalizeReleaseVersion(dismissedVersion)
}

export interface CheckForUpdatesOptions {
  currentVersion?: string
  privacyTier?: PrivacyTier
  strictOffline?: boolean
  fetchImpl?: typeof fetch
  invokeDesktopCheck?: () => Promise<unknown>
  timeoutMs?: number
}

/**
 * Checks GitHub Releases (via openscienceinfra.com edge proxy with fallback) for a newer version of Pixelogy.
 * Immediately short-circuits with `{ status: 'offline' }` (making ZERO network or IPC calls)
 * whenever `privacyTier === 'airgapped_local_only'` or `strictOffline === true`.
 */
export async function checkForUpdates(
  options: CheckForUpdatesOptions,
): Promise<UpdateCheckResult> {
  const currentVersion = normalizeReleaseVersion(options.currentVersion ?? PIXELOGY_APP_VERSION)
  const blocked = options.strictOffline === true || options.privacyTier === 'airgapped_local_only'

  if (blocked) {
    return {
      status: 'offline',
      currentVersion,
    }
  }

  const checkedAt = new Date().toISOString()

  try {
    if (options.invokeDesktopCheck) {
      const desktopPayload = await options.invokeDesktopCheck()
      if (desktopPayload) {
        const release = parseGitHubReleasePayload(desktopPayload)
        const newer = isNewerVersion(release.version, currentVersion)
        return {
          status: newer ? 'update-available' : 'up-to-date',
          currentVersion,
          release,
          checkedAt,
        }
      }
    }

    const fetchFn = options.fetchImpl ?? (typeof fetch === 'function' ? fetch : undefined)
    if (!fetchFn) {
      return {
        status: 'error',
        currentVersion,
        error: 'Network fetch is unavailable in this environment.',
        checkedAt,
      }
    }

    const timeoutMs = options.timeoutMs ?? UPDATE_CHECK_TIMEOUT_MS
    const fetchOne = async (targetUrl: string): Promise<Response> => {
      const controller = typeof AbortController !== 'undefined' ? new AbortController() : null
      let timer: ReturnType<typeof setTimeout> | null = null
      if (controller && timeoutMs > 0) {
        timer = setTimeout(() => controller.abort(), timeoutMs)
      }
      try {
        return await fetchFn(targetUrl, {
          method: 'GET',
          headers: {
            Accept: 'application/vnd.github+json',
          },
          cache: 'no-store',
          signal: controller?.signal,
        })
      } finally {
        if (timer !== null) clearTimeout(timer)
      }
    }

    const osiUrl = buildOsiUpdateCheckUrl(currentVersion)
    let response: Response
    try {
      const primary = await fetchOne(osiUrl)
      if (primary.ok || primary.status === 404 || primary.status === 403 || primary.status === 429) {
        response = primary
      } else {
        response = await fetchOne(GITHUB_LATEST_RELEASE_API_URL)
      }
    } catch {
      response = await fetchOne(GITHUB_LATEST_RELEASE_API_URL)
    }

    if (response.status === 404) {
      return {
        status: 'error',
        currentVersion,
        error: 'No published GitHub release found yet.',
        checkedAt,
      }
    }
    if (response.status === 403 || response.status === 429) {
      return {
        status: 'error',
        currentVersion,
        error: 'GitHub API rate limit reached. Try again later.',
        checkedAt,
      }
    }
    if (!response.ok) {
      return {
        status: 'error',
        currentVersion,
        error: `GitHub release check returned HTTP ${response.status}.`,
        checkedAt,
      }
    }

    const json = (await response.json()) as unknown
    const release = parseGitHubReleasePayload(json)
    const newer = isNewerVersion(release.version, currentVersion)
    return {
      status: newer ? 'update-available' : 'up-to-date',
      currentVersion,
      release,
      checkedAt,
    }
  } catch (err) {
    const isAbort =
      err instanceof Error && (err.name === 'AbortError' || /abort/i.test(err.message))
    const message = isAbort
      ? 'Update check timed out (5 s).'
      : err instanceof Error
        ? err.message
        : String(err)
    if (/air[- ]?gap|strict offline/i.test(message)) {
      return {
        status: 'offline',
        currentVersion,
        error: message,
        checkedAt,
      }
    }
    return {
      status: 'error',
      currentVersion,
      error: message,
      checkedAt,
    }
  }
}

export function isPixelogyTauriDesktop(): boolean {
  if (typeof window === 'undefined') return false
  return '__TAURI__' in window || '__TAURI_INTERNALS__' in window
}

export async function installSignedDesktopUpdate(): Promise<
  'installed' | 'fallback' | 'up-to-date'
> {
  if (typeof window === 'undefined') return 'fallback'
  const w = window as unknown as {
    __TAURI__?: { core?: { invoke?: <T>(cmd: string) => Promise<T> } }
    __TAURI_INTERNALS__?: { invoke?: <T>(cmd: string) => Promise<T> }
  }
  const invoke = w.__TAURI__?.core?.invoke ?? w.__TAURI_INTERNALS__?.invoke
  if (!invoke) return 'fallback'
  try {
    await invoke<void>('install_signed_update')
    return 'installed'
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err)
    if (msg.includes('NO_SIGNED_MANIFEST:')) return 'fallback'
    if (msg.includes('UP_TO_DATE:')) return 'up-to-date'
    throw err instanceof Error ? err : new Error(msg)
  }
}
