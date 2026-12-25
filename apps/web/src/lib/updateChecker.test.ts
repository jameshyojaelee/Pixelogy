import { describe, expect, it, vi } from 'vitest'
import {
  PIXELOGY_APP_VERSION,
  PIXELOGY_DOWNLOAD_PAGE_URL,
  PIXELOGY_RELEASES_PAGE_URL,
  STORAGE_CHECK_UPDATES_ON_STARTUP_KEY,
  STORAGE_DISMISSED_UPDATE_VERSION_KEY,
  STORAGE_LAST_UPDATE_CHECK_AT_KEY,
  UPDATE_CHECK_COOLDOWN_MS,
  checkForUpdates,
  compareSemver,
  isNewerVersion,
  isUpdateDismissed,
  normalizeReleaseVersion,
  parseGitHubReleasePayload,
  parseSemver,
  readCheckUpdatesOnStartup,
  readDismissedUpdateVersion,
  recordUpdateCheckTimestamp,
  sanitizeReleaseUrl,
  shouldRunScheduledUpdateCheck,
  writeCheckUpdatesOnStartup,
  writeDismissedUpdateVersion,
  type StorageLike,
} from './updateChecker'

function memoryStorage(): StorageLike {
  const map = new Map<string, string>()
  return {
    getItem: (k) => (map.has(k) ? map.get(k)! : null),
    setItem: (k, v) => {
      map.set(k, v)
    },
    removeItem: (k) => {
      map.delete(k)
    },
  }
}

describe('updateChecker SemVer 2.0.0 parsing & precedence', () => {
  it('reads current Pixelogy version from package.json', () => {
    expect(parseSemver(PIXELOGY_APP_VERSION)).not.toBeNull()
    expect(PIXELOGY_APP_VERSION).toBe('0.2.1')
  })

  it('parses valid SemVer tags and rejects invalid strings', () => {
    expect(parseSemver('v1.2.3')).toMatchObject({ major: 1, minor: 2, patch: 3, prerelease: [] })
    expect(parseSemver('0.3.0-rc.1+build.42')).toMatchObject({
      major: 0,
      minor: 3,
      patch: 0,
      prerelease: ['rc', '1'],
    })
    expect(parseSemver('not-a-version')).toBeNull()
    expect(parseSemver('1.2')).toBeNull()
    expect(normalizeReleaseVersion('  v0.2.1  ')).toBe('0.2.1')
  })

  it('follows SemVer 2.0.0 section 11 precedence rules', () => {
    expect(compareSemver('0.2.0', '0.2.1')).toBe(-1)
    expect(compareSemver('0.2.1', '0.2.0')).toBe(1)
    expect(compareSemver('1.0.0-alpha', '1.0.0-alpha.1')).toBe(-1)
    expect(compareSemver('1.0.0-alpha.1', '1.0.0-alpha.beta')).toBe(-1)
    expect(compareSemver('1.0.0-beta.2', '1.0.0-beta.11')).toBe(-1)
    expect(compareSemver('1.0.0-rc.1', '1.0.0')).toBe(-1)
    expect(compareSemver('0.2.0+abc', '0.2.0+xyz')).toBe(0)

    expect(isNewerVersion('v0.2.1', '0.2.0')).toBe(true)
    expect(isNewerVersion('0.2.0', '0.2.0')).toBe(false)
    expect(isNewerVersion('0.2.0-rc.1', '0.2.0')).toBe(false)
    expect(isNewerVersion('invalid', '0.2.0')).toBe(false)
  })
})

describe('updateChecker URL sanitization', () => {
  it('allows only Pixelogy GitHub Releases and Pixelogy GitHub Pages download URLs', () => {
    expect(sanitizeReleaseUrl('https://github.com/jameshyojaelee/Pixelogy/releases/tag/v0.3.0')).toBe(
      'https://github.com/jameshyojaelee/Pixelogy/releases/tag/v0.3.0',
    )
    expect(sanitizeReleaseUrl('https://jameshyojaelee.github.io/Pixelogy/download/')).toBe(
      PIXELOGY_DOWNLOAD_PAGE_URL,
    )
    expect(sanitizeReleaseUrl('https://jameshyojaelee.github.io/Pixelogy/download/#mac')).toBe(
      'https://jameshyojaelee.github.io/Pixelogy/download/#mac',
    )
  })

  it('rejects untrusted hosts, HTTP, credentials, non-443 ports, and other repos', () => {
    const untrusted = [
      'http://github.com/jameshyojaelee/Pixelogy/releases/tag/v0.3.0',
      'https://evil.example/jameshyojaelee/Pixelogy/releases/tag/v0.3.0',
      'https://github.com/attacker/Pixelogy/releases/tag/v0.3.0',
      'https://jameshyojaelee.github.io/Pixelogy/other/',
      'https://user:pass@github.com/jameshyojaelee/Pixelogy/releases',
      'https://github.com:8443/jameshyojaelee/Pixelogy/releases',
      'javascript:alert(1)',
      'https://github.com/jameshyojaelee/Pixelogy/releases\\evil',
    ]
    for (const u of untrusted) {
      expect(sanitizeReleaseUrl(u)).toBe(PIXELOGY_RELEASES_PAGE_URL)
    }
  })

  it('sanitizes untrusted html_url inside GitHub release payloads', () => {
    const info = parseGitHubReleasePayload({
      tag_name: 'v0.3.0',
      html_url: 'https://evil.example/phish',
      published_at: '2026-12-20T00:00:00Z',
      body: 'Bug fixes and performance improvements.',
    })
    expect(info.version).toBe('0.3.0')
    expect(info.htmlUrl).toBe(PIXELOGY_RELEASES_PAGE_URL)
    expect(info.downloadUrl).toBe(PIXELOGY_DOWNLOAD_PAGE_URL)
  })
})

describe('updateChecker opt-in storage and Air-Gapped enforcement', () => {
  it('defaults startup check to false on web, true on desktop, respects explicit opt-out, and throttles to 24h', () => {
    const store = memoryStorage()
    expect(readCheckUpdatesOnStartup(store)).toBe(false)
    expect(readCheckUpdatesOnStartup(store, true)).toBe(true)
    writeCheckUpdatesOnStartup(false, store)
    expect(readCheckUpdatesOnStartup(store, true)).toBe(false)
    writeCheckUpdatesOnStartup(true, store)
    expect(store.getItem(STORAGE_CHECK_UPDATES_ON_STARTUP_KEY)).toBe('true')
    expect(readCheckUpdatesOnStartup(store)).toBe(true)

    expect(shouldRunScheduledUpdateCheck(1_000, store)).toBe(true)
    recordUpdateCheckTimestamp(1_000, store)
    expect(store.getItem(STORAGE_LAST_UPDATE_CHECK_AT_KEY)).toBe('1000')
    expect(shouldRunScheduledUpdateCheck(1_000 + UPDATE_CHECK_COOLDOWN_MS - 1, store)).toBe(false)
    expect(shouldRunScheduledUpdateCheck(1_000 + UPDATE_CHECK_COOLDOWN_MS, store)).toBe(true)

    expect(readDismissedUpdateVersion(store)).toBeNull()
    writeDismissedUpdateVersion('v0.3.0', store)
    expect(store.getItem(STORAGE_DISMISSED_UPDATE_VERSION_KEY)).toBe('0.3.0')
    expect(isUpdateDismissed('0.3.0', readDismissedUpdateVersion(store))).toBe(true)
    expect(isUpdateDismissed('0.3.1', readDismissedUpdateVersion(store))).toBe(false)
  })

  it('prefers native desktop check when provided and still blocks in Air-Gapped mode', async () => {
    const desktopSpy = vi.fn(async () => ({
      tag_name: 'v0.3.0',
      html_url: 'https://github.com/jameshyojaelee/Pixelogy/releases/tag/v0.3.0',
      published_at: '2026-12-25T00:00:00Z',
      body: 'Desktop check',
    }))
    const fetchSpy = vi.fn()

    const blocked = await checkForUpdates({
      currentVersion: '0.2.1',
      privacyTier: 'airgapped_local_only',
      invokeDesktopCheck: desktopSpy,
      fetchImpl: fetchSpy as unknown as typeof fetch,
    })
    expect(blocked.status).toBe('offline')
    expect(desktopSpy).not.toHaveBeenCalled()

    const res = await checkForUpdates({
      currentVersion: '0.2.1',
      privacyTier: 'open_local_default',
      invokeDesktopCheck: desktopSpy,
      fetchImpl: fetchSpy as unknown as typeof fetch,
    })
    expect(res.status).toBe('update-available')
    expect(res.release?.version).toBe('0.3.0')
    expect(desktopSpy).toHaveBeenCalledTimes(1)
    expect(fetchSpy).not.toHaveBeenCalled()
  })

  it('hard-blocks network calls under airgapped_local_only privacy tier', async () => {
    const fetchSpy = vi.fn()
    const res = await checkForUpdates({
      privacyTier: 'airgapped_local_only',
      fetchImpl: fetchSpy as unknown as typeof fetch,
    })
    expect(res.status).toBe('offline')
    expect(fetchSpy).not.toHaveBeenCalled()
  })

  it('detects newer and up-to-date releases with proper headers', async () => {
    const fetchMock = vi.fn(async () =>
      new Response(
        JSON.stringify({
          tag_name: 'v0.3.0',
          html_url: 'https://github.com/jameshyojaelee/Pixelogy/releases/tag/v0.3.0',
          published_at: '2026-12-20T12:00:00Z',
          body: 'Release notes',
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      ),
    )

    const newer = await checkForUpdates({
      currentVersion: '0.2.0',
      privacyTier: 'open_local_default',
      fetchImpl: fetchMock as unknown as typeof fetch,
    })
    expect(newer.status).toBe('update-available')
    expect(newer.release?.version).toBe('0.3.0')
    expect(fetchMock).toHaveBeenCalledTimes(1)

    const same = await checkForUpdates({
      currentVersion: '0.3.0',
      privacyTier: 'metrics_only_redaction',
      fetchImpl: fetchMock as unknown as typeof fetch,
    })
    expect(same.status).toBe('up-to-date')
  })

  it('reports rate-limit, 404, and timeout errors cleanly', async () => {
    const rateLimited = await checkForUpdates({
      privacyTier: 'open_local_default',
      fetchImpl: (async () => new Response('', { status: 403 })) as unknown as typeof fetch,
    })
    expect(rateLimited.status).toBe('error')
    expect(rateLimited.error).toMatch(/rate limit/i)

    const missing = await checkForUpdates({
      privacyTier: 'open_local_default',
      fetchImpl: (async () => new Response('', { status: 404 })) as unknown as typeof fetch,
    })
    expect(missing.status).toBe('error')
    expect(missing.error).toMatch(/no published github release/i)

    const aborted = await checkForUpdates({
      privacyTier: 'open_local_default',
      fetchImpl: (async () => {
        const err = new Error('aborted')
        err.name = 'AbortError'
        throw err
      }) as unknown as typeof fetch,
    })
    expect(aborted.status).toBe('error')
    expect(aborted.error).toMatch(/timed out/i)
  })

  it('falls back to GitHub Releases when openscienceinfra.com is unreachable', async () => {
    const urls: string[] = []
    const fallbackFetch = vi.fn(async (input: RequestInfo | URL) => {
      const u = String(input)
      urls.push(u)
      if (u.startsWith('https://openscienceinfra.com/api/updates/pixelogy')) {
        throw new Error('DNS blocked')
      }
      return new Response(
        JSON.stringify({
          tag_name: 'v0.3.0',
          html_url: 'https://github.com/jameshyojaelee/Pixelogy/releases/tag/v0.3.0',
          published_at: '2026-12-21T00:00:00Z',
          body: 'Fallback OK',
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      )
    })

    const res = await checkForUpdates({
      currentVersion: '0.2.0',
      privacyTier: 'open_local_default',
      fetchImpl: fallbackFetch as unknown as typeof fetch,
    })
    expect(res.status).toBe('update-available')
    expect(res.release?.version).toBe('0.3.0')
    expect(urls).toHaveLength(2)
    expect(urls[0]).toMatch(/^https:\/\/openscienceinfra\.com\/api\/updates\/pixelogy\?v=0\.2\.0&os=/)
    expect(urls[1]).toBe('https://api.github.com/repos/jameshyojaelee/Pixelogy/releases/latest')
  })
})
