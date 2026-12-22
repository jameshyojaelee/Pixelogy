import { useState } from 'react'
import { ArrowLeft, Camera, FolderOpen, Menu, PanelRight, Share2 } from 'lucide-react'
import { getOsiHost, osiTriggerHaptic } from '../lib/desktop-bridge'
import { shareCalibratedSnapshot } from '../lib/osi-handoff'
import type { Session, Studio } from '../studio'

export interface MobileHostBarProps {
  u: Studio
  v?: Session
  navOpen: boolean
  onToggleNav: () => void
  inspectorOpen: boolean
  onToggleInspector?: () => void
}

/**
 * Compact safe-area iOS/iPadOS host bar rendered ONLY when `window.__OSI_HOST__` is present.
 * Provides `<- Hub`, Pixelogy title + amber accent dot, prominent RUO badge, Camera Gel/Blot
 * capture, Share, and responsive drawer toggles for iPad Portrait and iPhone.
 */
export function MobileHostBar({
  u,
  v,
  navOpen,
  onToggleNav,
  inspectorOpen,
  onToggleInspector,
}: MobileHostBarProps) {
  const host = getOsiHost()
  const [sharing, setSharing] = useState(false)
  if (!host) return null

  async function handleShare() {
    if (!v) {
      u.open()
      return
    }
    setSharing(true)
    try {
      const ok = await shareCalibratedSnapshot(v)
      if (ok) u.notify('Opened iOS Share Sheet for calibrated scale-bar PNG')
    } catch (e) {
      u.notify(e instanceof Error ? e.message : 'Unable to share snapshot.')
    } finally {
      setSharing(false)
    }
  }

  return (
    <div className="osi-mobile-bar" role="banner" data-testid="osi-mobile-host-bar">
      <div className="osi-bar-left">
        <button
          type="button"
          className="osi-hub-btn"
          aria-label="Return to Open Science Infra Hub"
          onClick={() => {
            void osiTriggerHaptic('light')
            host.returnToHub()
          }}
        >
          <ArrowLeft size={16} />
          <span>Hub</span>
        </button>
        <button
          type="button"
          className={'osi-bar-icon ' + (navOpen ? 'active' : '')}
          aria-label="Toggle studio navigation"
          aria-expanded={navOpen}
          onClick={onToggleNav}
        >
          <Menu size={17} />
        </button>
        <span className="osi-brand-pill">
          <i className="osi-accent-dot" aria-hidden="true" />
          <strong>Pixelogy</strong>
        </span>
        <span
          className="osi-ruo-badge"
          data-testid="osi-ruo-badge"
          role="note"
          title="Research Use Only. Not intended for clinical diagnostic procedures."
          aria-label="Research Use Only. Not intended for clinical diagnostic procedures."
        >
          RUO<span className="osi-hide-xs">{'\u00a0· Research Use Only'}</span>
        </span>
      </div>

      <div className="osi-bar-right">
        <button
          type="button"
          className="osi-bar-action osi-camera-btn"
          data-testid="osi-bar-camera-btn"
          aria-label="Capture Gel or Blot with Camera"
          onClick={() => void u.captureGelBlotCamera()}
        >
          <Camera size={16} />
          <span>Camera</span>
        </button>
        {!v && (
          <button
            type="button"
            className="osi-bar-action"
            aria-label="Open file"
            onClick={u.open}
          >
            <FolderOpen size={16} />
            <span className="osi-hide-xs">Open</span>
          </button>
        )}
        <button
          type="button"
          className="osi-bar-action"
          data-testid="osi-bar-share-btn"
          aria-label={v ? 'Share calibrated snapshot' : 'Open bio-imaging file'}
          disabled={sharing}
          onClick={() => void handleShare()}
        >
          <Share2 size={16} />
          <span>Share</span>
        </button>
        {v && onToggleInspector && (
          <button
            type="button"
            className={'osi-bar-icon osi-inspector-toggle ' + (inspectorOpen ? 'active' : '')}
            aria-label="Toggle inspector drawer"
            aria-expanded={inspectorOpen}
            onClick={onToggleInspector}
          >
            <PanelRight size={17} />
          </button>
        )}
      </div>
    </div>
  )
}
