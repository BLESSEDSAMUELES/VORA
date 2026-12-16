import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from './api'

const EMPTY = { objects: [], relationships: [], frames: [], changes: [] }

/**
 * Keeps the world model and processing status fresh.
 * Polls the cheap status/health endpoints and reloads the world only when the
 * latest frame changes, so it stays light while a video or camera is running.
 */
export function useWorld() {
  const [world, setWorld] = useState(EMPTY)
  const [status, setStatus] = useState(null)
  const [connected, setConnected] = useState(true)
  const [loaded, setLoaded] = useState(false)
  const lastFrame = useRef(null)
  const inflight = useRef(false)

  const loadWorld = useCallback(async () => {
    if (inflight.current) return
    inflight.current = true
    try {
      const [o, r, f, c] = await Promise.all([
        api.objects(), api.relationships(), api.frames(), api.changes(),
      ])
      setWorld({
        objects: o.objects,
        // Drop self-relations ("chair right of chair") the backend sometimes emits.
        relationships: r.relationships.filter((x) => x.subject_id !== x.object_id),
        frames: f.frames,
        changes: c.changes,
      })
      setLoaded(true)
    } finally {
      inflight.current = false
    }
  }, [])

  const tick = useCallback(async () => {
    try {
      const [s, h] = await Promise.all([api.status(), api.health()])
      setStatus(s)
      setConnected(true)
      if (h.latest_frame !== lastFrame.current) {
        lastFrame.current = h.latest_frame
        await loadWorld()
      } else if (!loaded) {
        await loadWorld()
      }
    } catch {
      setConnected(false)
    }
  }, [loadWorld, loaded])

  useEffect(() => {
    tick()
    const busy = status && status.mode !== 'idle'
    const id = setInterval(tick, busy ? 1000 : 3000)
    return () => clearInterval(id)
  }, [tick, status?.mode]) // eslint-disable-line react-hooks/exhaustive-deps

  const refresh = useCallback(async () => {
    lastFrame.current = null
    await tick()
  }, [tick])

  return { world, status, connected, loaded, refresh }
}
