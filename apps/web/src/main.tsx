import { createRoot } from 'react-dom/client'
import { useEffect, useState } from 'react'
import { AnimatePresence, MotionConfig, motion, useReducedMotion } from 'framer-motion'
import { FolderOpen } from 'lucide-react'
import { Footer, Header, Home, Navigation } from './components/Shell'
import { MobileHostBar } from './components/MobileHostBar'
import { Workbench } from './components/Workbench'
import { Panels } from './components/Panels'
import { useStudio, useSession, type Studio } from './studio'
import { type Dataset } from './lib/model'
import { useBridges } from './lib/bridges'
import { initOsiMobileDocument, isOsiMobileHost } from './lib/desktop-bridge'
import './style.css'
import './workbench.css'
import './panels.css'

initOsiMobileDocument('pixelogy')

// Cookie-free Web Studio session ping (strictly browser-only on deployed OSI HTTPS origins)
try {
  const isTauri = '__TAURI_INTERNALS__' in window || '__TAURI__' in window
  const host = window.location.hostname
  const isDeployedWeb =
    window.location.protocol === 'https:' &&
    (host === 'jameshyojaelee.github.io' ||
      host === 'openscienceinfra.com' ||
      host === 'app.openscienceinfra.com')
  if (!isTauri && isDeployedWeb && !window.sessionStorage.getItem('osi:studio_open:pixelogy')) {
    window.sessionStorage.setItem('osi:studio_open:pixelogy', '1')
    void fetch('https://openscienceinfra.com/api/event', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ app: 'pixelogy', event: 'studio_open', surface: 'web-studio', detail: 'web' }),
      keepalive: true,
    }).catch(() => {})
  }
} catch {
  /* ignore storage/network errors */
}

if (
  typeof window !== 'undefined' &&
  '__TAURI_INTERNALS__' in window &&
  !isOsiMobileHost() &&
  /Mac/i.test(navigator.userAgent)
) {
  const root = document.documentElement.classList
  root.add('tauri-macos')
  const syncFullscreen = () =>
    root.toggle('tauri-fullscreen', innerHeight === screen.height && innerWidth === screen.width)
  syncFullscreen()
  window.addEventListener('resize', syncFullscreen)
}

const documentIds = new WeakMap<Dataset, number>()
let nextDocumentId = 0
function documentId(d: Dataset) {
  if (!documentIds.has(d)) documentIds.set(d, ++nextDocumentId)
  return documentIds.get(d)!
}

function DocumentView({
  u,
  d,
  status,
  mobileHost,
  navOpen,
  onToggleNav,
  onCloseNav,
}: {
  u: Studio
  d: Dataset
  status: string[]
  mobileHost: boolean
  navOpen: boolean
  onToggleNav: () => void
  onCloseNav: () => void
}) {
  const v = useSession(u, d)
  const [mobileInspectorOpen, setMobileInspectorOpen] = useState(false)
  return (
    <>
      {mobileHost && (
        <MobileHostBar
          u={u}
          v={v}
          navOpen={navOpen}
          onToggleNav={onToggleNav}
          inspectorOpen={mobileInspectorOpen}
          onToggleInspector={() => setMobileInspectorOpen((prev) => !prev)}
        />
      )}
      <div className={'workspace' + (mobileHost && navOpen ? ' osi-nav-open' : '')}>
        {mobileHost && navOpen && (
          <div className="osi-drawer-backdrop" aria-hidden="true" onClick={onCloseNav} />
        )}
        <Navigation u={u} />
        <Workbench
          v={v}
          mobileInspectorOpen={mobileHost ? mobileInspectorOpen : undefined}
          onCloseMobileInspector={mobileHost ? () => setMobileInspectorOpen(false) : undefined}
        />
      </div>
      <Footer
        u={u}
        status={status}
        hud={
          v.hud ||
          (d.citation
            ? `${d.engine} · ${v.backend} · ${d.citation}`
            : `${d.engine} · ${v.backend}`)
        }
      />
      <Panels u={u} v={v} status={status} />
    </>
  )
}

function App() {
  const u = useStudio(),
    status = useBridges(u.panel === 'Open BioSuite')
  const mobileHost = isOsiMobileHost()
  const [navOpen, setNavOpen] = useState(false)
  const reduced = useReducedMotion()
  const { load, notify } = u
  const [dragging, drag] = useState(false)
  useEffect(() => {
    setNavOpen(false)
  }, [u.data, u.panel])
  useEffect(() => {
    const over = (e: DragEvent) => {
      if (!e.dataTransfer?.types.includes('Files')) return
      if (e.target instanceof Element && e.target.closest('.scanner-dropzone')) {
        drag(false)
        return
      }
      e.preventDefault()
      drag(true)
    }
    const leave = (e: DragEvent) => {
      if (!e.relatedTarget) drag(false)
    }
    const captureDrop = () => {
      drag(false)
    }
    const drop = (e: DragEvent) => {
      if (!e.dataTransfer?.types.includes('Files')) return
      e.preventDefault()
      drag(false)
      const f = e.dataTransfer?.files
      if (f?.length === 1) void load(f[0])
      else notify('Drop one image or ROI at a time.')
    }
    const end = () => drag(false)
    window.addEventListener('dragend', end)
    window.addEventListener('dragover', over)
    window.addEventListener('dragleave', leave)
    window.addEventListener('drop', captureDrop, true)
    window.addEventListener('drop', drop)
    return () => {
      window.removeEventListener('dragend', end)
      window.removeEventListener('dragover', over)
      window.removeEventListener('dragleave', leave)
      window.removeEventListener('drop', captureDrop, true)
      window.removeEventListener('drop', drop)
    }
  }, [load, notify])
  return (
    <MotionConfig reducedMotion="user" skipAnimations={!!reduced}>
      <div
        className={
          'app ' +
          (u.light ? 'light ' : '') +
          (u.compact ? 'compact ' : '') +
          (u.data ? 'loaded ' : '') +
          (mobileHost ? 'osi-mobile ' : '')
        }
      >
        {!mobileHost && <Header u={u} />}
        {u.data ? (
          <DocumentView
            u={u}
            key={documentId(u.data)}
            d={u.data}
            status={status}
            mobileHost={mobileHost}
            navOpen={navOpen}
            onToggleNav={() => setNavOpen((prev) => !prev)}
            onCloseNav={() => setNavOpen(false)}
          />
        ) : (
          <>
            {mobileHost && (
              <MobileHostBar
                u={u}
                navOpen={navOpen}
                onToggleNav={() => setNavOpen((prev) => !prev)}
                inspectorOpen={false}
              />
            )}
            <div className={'workspace' + (mobileHost && navOpen ? ' osi-nav-open' : '')}>
              {mobileHost && navOpen && (
                <div
                  className="osi-drawer-backdrop"
                  aria-hidden="true"
                  onClick={() => setNavOpen(false)}
                />
              )}
              <Navigation u={u} />
              <Home u={u} />
            </div>
            <Footer u={u} status={status} />
            <Panels u={u} status={status} />
          </>
        )}
        <input
          hidden
          type="file"
          ref={u.input}
          accept=".tif,.tiff,.ome.tiff,.ome.tif,.czi,.gel,.qptiff,.svs,.ndpi,.mrxs,.nd2,.lif,.scn,.lsm,.oib,.oir,.vsi,.dcm,.nii,.nii.gz,.avi,.mp4,.webm,.mov,.ogv,.png,.jpg,.jpeg,.gif,.roi,.zip,.geojson"
          onChange={(e) => {
            const file = e.target.files?.[0]
            if (file) void u.load(file)
            e.target.value = ''
          }}
        />
        <AnimatePresence>
          {dragging && (
            <motion.div
              className="drop"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
            >
              <FolderOpen />
              Drop your image or ROI
            </motion.div>
          )}
          {(u.toast || u.busy) && (
            <motion.div
              className="toast"
              role="status"
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: 10 }}
            >
              {u.busy ? 'Opening locally…' : u.toast}
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </MotionConfig>
  )
}
createRoot(document.getElementById('root')!).render(<App />)
