import { useEffect, useMemo, useState } from 'react'
import { ChevronLeft, ChevronRight, Pause, Play } from 'lucide-react'
import { api } from '../api'
import { fmtTime } from '../util'
import { Overlay } from './Overlay'

const SPEEDS = [1, 2, 4]

/** Plays back processed frames with their detections. Follows the newest frame while processing. */
export function ReviewStage({ frames, changes, names, focusId, follow }) {
  const [idx, setIdx] = useState(Math.max(0, frames.length - 1))
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [det, setDet] = useState({ frameId: null, boxes: [] })
  const [natural, setNatural] = useState({ w: 640, h: 480 })
  const [imgError, setImgError] = useState(false)
  const aspect = natural.w / natural.h

  const frame = frames[Math.min(idx, frames.length - 1)]
  const frameId = frame?.frame_id

  // Follow the newest frame while a video or camera is feeding the model.
  useEffect(() => {
    if (follow && frames.length) setIdx(frames.length - 1)
  }, [follow, frames.length])

  useEffect(() => {
    if (idx > frames.length - 1) setIdx(Math.max(0, frames.length - 1))
  }, [frames.length, idx])

  // Playback
  useEffect(() => {
    if (!playing) return
    const id = setInterval(() => {
      setIdx((i) => {
        if (i >= frames.length - 1) { setPlaying(false); return i }
        return i + 1
      })
    }, 600 / speed)
    return () => clearInterval(id)
  }, [playing, speed, frames.length])

  // Detections for the current frame
  useEffect(() => {
    if (frameId == null) return
    setImgError(false)
    let alive = true
    api.frameDetections(frameId)
      .then((d) => { if (alive) setDet({ frameId, raw: d.detections }) })
      .catch(() => { if (alive) setDet({ frameId, raw: [] }) })
    return () => { alive = false }
  }, [frameId])

  const boxes = useMemo(() => {
    const { w, h } = natural
    return (det.raw || [])
      .filter((d) => d.bbox_x1 != null && d.confidence >= 0.25)
      .map((d) => ({
        class_name: d.class_name, confidence: d.confidence, object_id: d.object_id,
        x1: d.bbox_x1 / w, y1: d.bbox_y1 / h, x2: d.bbox_x2 / w, y2: d.bbox_y2 / h,
      }))
  }, [det, natural])

  // Frames with changes, for the scrubber markers
  const marks = useMemo(() => {
    if (frames.length < 2) return []
    const byFrame = new Map()
    for (const c of changes) {
      if (c.change_type === 'relationship_changed') continue
      const k = c.change_type === 'created' ? 'appeared' : c.change_type === 'moved' ? 'moved' : 'gone'
      const prev = byFrame.get(c.frame_id)
      if (!prev || prev === 'moved') byFrame.set(c.frame_id, k)
    }
    const first = frames[0].frame_id, last = frames[frames.length - 1].frame_id
    return [...byFrame].map(([f, k]) => ({ f, k, x: (f - first) / Math.max(1, last - first) }))
  }, [changes, frames])

  useEffect(() => {
    const onKey = (e) => {
      if (e.target.closest('input, textarea, select, [contenteditable]')) return
      if (e.key === 'ArrowLeft') setIdx((i) => Math.max(0, i - 1))
      else if (e.key === 'ArrowRight') setIdx((i) => Math.min(frames.length - 1, i + 1))
      else if (e.key === ' ' && !e.target.closest('button')) { e.preventDefault(); setPlaying((p) => !p) }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [frames.length])

  if (!frame) return null

  return (
    <div className="flex h-full flex-col">
      <div className="relative min-h-0 flex-1 overflow-hidden rounded-t-[10px] bg-stage">
        {!imgError ? (
          <img
            key={frameId}
            src={api.frameImageUrl(frameId)}
            alt={`Frame ${frameId}`}
            className="absolute inset-0 h-full w-full object-contain"
            onLoad={(e) => {
              const { naturalWidth: w, naturalHeight: h } = e.currentTarget
              setNatural((n) => (n.w === w && n.h === h ? n : { w, h }))
              setImgError(false)
            }}
            onError={() => setImgError(true)}
          />
        ) : (
          <div className="absolute inset-0 grid place-items-center text-sm text-white/70">
            The image for frame {frameId} is no longer on the server.
          </div>
        )}
        {!imgError && det.frameId === frameId && (
          <Overlay boxes={boxes} contentAspect={aspect} focusId={focusId} names={names} />
        )}
        <div className="absolute bottom-3 left-3 rounded-md bg-black/55 px-2 py-1 text-xs text-white num">
          Frame {frameId} of {frames[frames.length - 1].frame_id} at {fmtTime(frame.timestamp_s)}
        </div>
      </div>

      <div className="flex items-center gap-3 rounded-b-[10px] border border-t-0 border-line bg-paper px-3 py-2.5">
        <button className="btn btn-quiet btn-icon hidden sm:inline-flex" onClick={() => setIdx((i) => Math.max(0, i - 1))} aria-label="Previous frame">
          <ChevronLeft size={18} />
        </button>
        <button
          className="btn btn-primary btn-icon"
          onClick={() => { if (idx >= frames.length - 1) setIdx(0); setPlaying((p) => !p) }}
          aria-label={playing ? 'Pause' : 'Play'}
        >
          {playing ? <Pause size={17} /> : <Play size={17} />}
        </button>
        <button className="btn btn-quiet btn-icon hidden sm:inline-flex" onClick={() => setIdx((i) => Math.min(frames.length - 1, i + 1))} aria-label="Next frame">
          <ChevronRight size={18} />
        </button>

        <div className="relative flex-1 py-2">
          <div className="pointer-events-none absolute inset-x-0 top-1/2 -translate-y-[10px]">
            {marks.map((m) => (
              <span
                key={m.f}
                title={`Frame ${m.f}: something ${m.k}`}
                className="absolute h-2 w-[3px] -translate-x-1/2 rounded-sm"
                style={{
                  left: `${m.x * 100}%`,
                  background: m.k === 'appeared' ? 'var(--color-here)' : m.k === 'gone' ? 'var(--color-gone)' : 'var(--color-tape-deep)',
                }}
              />
            ))}
          </div>
          <input
            type="range"
            className="range"
            min={0}
            max={frames.length - 1}
            value={idx}
            onChange={(e) => { setPlaying(false); setIdx(Number(e.target.value)) }}
            aria-label="Frame"
          />
        </div>

        <div className="hidden rounded-lg border border-line p-0.5 sm:flex" role="group" aria-label="Playback speed">
          {SPEEDS.map((s) => (
            <button
              key={s}
              onClick={() => setSpeed(s)}
              className={`h-7 rounded-md px-2 text-xs font-medium num ${speed === s ? 'bg-ink text-white' : 'text-slate hover:text-ink'}`}
              aria-pressed={speed === s}
            >
              {s}×
            </button>
          ))}
        </div>
      </div>
    </div>
  )
}
