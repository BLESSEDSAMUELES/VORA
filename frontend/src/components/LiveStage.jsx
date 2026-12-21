import { useCallback, useEffect, useRef, useState } from 'react'
import { Camera, Square, Video } from 'lucide-react'
import { api } from '../api'
import { Overlay } from './Overlay'

const RATES = [
  { fps: 1, label: '1 / s' },
  { fps: 2, label: '2 / s' },
  { fps: 4, label: '4 / s' },
]

function cameraError(err) {
  if (!window.isSecureContext) {
    return 'The browser only allows camera access on https or localhost. Open VORA at http://localhost, or serve it over https.'
  }
  switch (err?.name) {
    case 'NotAllowedError': return 'Camera access was blocked. Allow the camera for this site in the browser’s address bar, then try again.'
    case 'NotFoundError': return 'No camera was found. Connect one and try again.'
    case 'NotReadableError': return 'The camera is in use by another app. Close that app and try again.'
    default: return `Couldn’t start the camera: ${err?.message || err}`
  }
}

/**
 * Live camera: previews the camera, and while analysis is on, sends a frame to the
 * server, draws the returned detections, then sends the next one (never more than
 * one request in flight, so a slow machine just analyses fewer frames).
 */
export function LiveStage({ names, focusId, busyReason, onSessionChange, onFrame, onError, onExit }) {
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const streamRef = useRef(null)
  const sessionRef = useRef(null)
  const runRef = useRef(false)

  const [devices, setDevices] = useState([])
  const [deviceId, setDeviceId] = useState('')
  const [camState, setCamState] = useState('starting') // starting | ready | error
  const [camMessage, setCamMessage] = useState('')
  const [aspect, setAspect] = useState(16 / 9)
  const [rate, setRate] = useState(2)
  const [running, setRunning] = useState(false)
  const [startFresh, setStartFresh] = useState(false)
  const [boxes, setBoxes] = useState([])
  const [stats, setStats] = useState({ frames: 0, ms: 0 })
  const [starting, setStarting] = useState(false)
  const rateRef = useRef(rate)
  rateRef.current = rate

  // ── camera ────────────────────────────────────────────────────────────
  const openCamera = useCallback(async (id) => {
    streamRef.current?.getTracks().forEach((t) => t.stop())
    setCamState('starting')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: id ? { deviceId: { exact: id }, width: { ideal: 1280 }, height: { ideal: 720 } }
          : { width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      })
      streamRef.current = stream
      const v = videoRef.current
      v.srcObject = stream
      await v.play().catch(() => {})
      const list = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput')
      setDevices(list)
      setDeviceId(stream.getVideoTracks()[0]?.getSettings().deviceId || id || '')
      setCamState('ready')
    } catch (err) {
      setCamMessage(navigator.mediaDevices ? cameraError(err) : cameraError({ name: 'insecure' }))
      setCamState('error')
    }
  }, [])

  useEffect(() => {
    openCamera()
    return () => {
      runRef.current = false
      streamRef.current?.getTracks().forEach((t) => t.stop())
      if (sessionRef.current) api.liveStop(sessionRef.current).catch(() => {})
    }
  }, [openCamera])

  // ── analysis loop ─────────────────────────────────────────────────────
  const loop = useCallback(async () => {
    const v = videoRef.current
    const c = canvasRef.current
    let failures = 0
    while (runRef.current) {
      const t0 = performance.now()
      if (v.videoWidth) {
        const w = Math.min(640, v.videoWidth)
        const h = Math.round(v.videoHeight * (w / v.videoWidth))
        c.width = w; c.height = h
        c.getContext('2d').drawImage(v, 0, 0, w, h)
        const blob = await new Promise((r) => c.toBlob(r, 'image/jpeg', 0.8))
        try {
          const res = await api.liveFrame(sessionRef.current, blob)
          if (!runRef.current) break
          failures = 0
          setBoxes(res.detections)
          setStats((s) => ({ frames: s.frames + 1, ms: res.elapsed_ms }))
          onFrame?.(res)
        } catch (err) {
          if (!runRef.current) break
          if (err.status === 410 || err.status === 409) {
            onError?.(err.message)
            runRef.current = false
            setRunning(false)
            sessionRef.current = null
            onSessionChange?.(null)
            break
          }
          // 429: sent a little too fast for the server's per-camera limit. Skip this
          // frame (still waiting below) without counting it as a failure.
          if (err.status !== 429) {
            failures += 1
            if (failures >= 5) {
              onError?.(`Live analysis stopped: ${err.message}`)
              runRef.current = false
              setRunning(false)
              break
            }
          }
        }
      }
      const wait = 1000 / rateRef.current - (performance.now() - t0)
      if (wait > 0) await new Promise((r) => setTimeout(r, wait))
    }
  }, [onError, onFrame, onSessionChange])

  const start = async () => {
    setStarting(true)
    try {
      const { session_id } = await api.liveStart(startFresh)
      sessionRef.current = session_id
      onSessionChange?.(session_id)
      setStats({ frames: 0, ms: 0 })
      runRef.current = true
      setRunning(true)
      loop()
    } catch (err) {
      onError?.(err.message)
    } finally {
      setStarting(false)
    }
  }

  const stop = async () => {
    runRef.current = false
    setRunning(false)
    setBoxes([])
    const sid = sessionRef.current
    sessionRef.current = null
    onSessionChange?.(null)
    if (sid) await api.liveStop(sid).catch(() => {})
  }

  return (
    <div className="flex h-full flex-col">
      <div className="relative min-h-0 flex-1 overflow-hidden rounded-t-[10px] bg-stage">
        <video
          ref={videoRef}
          muted
          playsInline
          className="absolute inset-0 h-full w-full object-contain"
          onLoadedMetadata={(e) => setAspect(e.currentTarget.videoWidth / e.currentTarget.videoHeight)}
        />
        <canvas ref={canvasRef} className="hidden" />
        {running && <Overlay boxes={boxes} contentAspect={aspect} focusId={focusId} names={names} />}

        {camState === 'starting' && (
          <div className="absolute inset-0 grid place-items-center text-sm text-white/75">Starting the camera…</div>
        )}
        {camState === 'error' && (
          <div className="absolute inset-0 grid place-items-center p-6">
            <div className="max-w-md text-center text-white">
              <Camera className="mx-auto mb-3 opacity-70" size={28} />
              <p className="mb-4 text-[15px] leading-relaxed">{camMessage}</p>
              <div className="flex justify-center gap-2">
                <button className="btn btn-primary" onClick={() => openCamera(deviceId)}>Try again</button>
                <button className="btn bg-white/10 text-white hover:bg-white/20" onClick={onExit}>Back</button>
              </div>
            </div>
          </div>
        )}

        {running && (
          <div className="absolute left-3 top-3 flex items-center gap-2 rounded-md bg-black/55 px-2.5 py-1 text-xs font-medium text-white num">
            <span className="rec-dot h-2 w-2 rounded-full bg-[#E5484D]" />
            Analysing: {stats.frames} frames, {Math.round(stats.ms)} ms each
          </div>
        )}
      </div>

      <div className="flex flex-wrap items-center gap-3 rounded-b-[10px] border border-t-0 border-line bg-paper px-3 py-2.5">
        {!running ? (
          <button
            className="btn btn-primary"
            onClick={start}
            disabled={camState !== 'ready' || starting || !!busyReason}
            title={busyReason || undefined}
          >
            <Video size={16} /> {starting ? 'Starting…' : 'Start analysis'}
          </button>
        ) : (
          <button className="btn btn-danger" onClick={stop}>
            <Square size={14} fill="currentColor" /> Stop analysis
          </button>
        )}

        {devices.length > 1 && (
          <select
            className="h-9 max-w-[220px] rounded-lg border border-line bg-paper px-2 text-sm"
            value={deviceId}
            onChange={(e) => openCamera(e.target.value)}
            disabled={running}
            aria-label="Camera"
          >
            {devices.map((d, i) => <option key={d.deviceId} value={d.deviceId}>{d.label || `Camera ${i + 1}`}</option>)}
          </select>
        )}

        <label className="flex items-center gap-2 text-sm text-slate">
          Frames analysed
          <select
            className="h-9 rounded-lg border border-line bg-paper px-2 text-sm text-ink"
            value={rate}
            onChange={(e) => setRate(Number(e.target.value))}
          >
            {RATES.map((r) => <option key={r.fps} value={r.fps}>{r.label}</option>)}
          </select>
        </label>

        {!running && (
          <label className="flex items-center gap-2 text-sm text-slate">
            <input type="checkbox" checked={startFresh} onChange={(e) => setStartFresh(e.target.checked)} className="accent-teal" />
            Clear the world model first
          </label>
        )}

        <span className="ml-auto text-sm text-slate">{busyReason}</span>
      </div>
    </div>
  )
}
