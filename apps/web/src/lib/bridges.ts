import { useEffect, useState } from 'react'
import { ports } from '../components/Shell'
import { isOsiMobileHost } from './desktop-bridge'

export function useBridges(enabled: boolean) {
  const [status, setStatus] = useState<string[]>(() => ports.map((p) => (p == null ? 'file' : 'unknown')))
  useEffect(() => {
    if (!enabled || isOsiMobileHost()) return
    const pending = new Set<() => void>()
    function check() {
      ports.forEach((port, i) => {
        if (port == null) return
        const update = (value: string) => setStatus((a) => a.map((old, j) => (j === i ? value : old)))
        let socket: WebSocket
        try {
          socket = new WebSocket('ws://127.0.0.1:' + port)
        } catch {
          update('offline')
          return
        }
        const dispose = () => {
          clearTimeout(timer)
          socket.onopen = socket.onerror = socket.onclose = null
          socket.close()
          pending.delete(dispose)
        }
        const finish = (value: string) => {
          dispose()
          update(value)
        }
        const timer = setTimeout(() => finish('offline'), 1800)
        pending.add(dispose)
        socket.onopen = () => finish('on')
        socket.onerror = socket.onclose = () => finish('offline')
      })
    }
    check()
    const t = setInterval(check, 60000)
    return () => {
      clearInterval(t)
      pending.forEach((dispose) => dispose())
    }
  }, [enabled])
  return status
}
