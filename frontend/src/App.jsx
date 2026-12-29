import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Camera, Download, Film, RotateCcw, Upload, X } from 'lucide-react'
import { api } from './api'
import { useWorld } from './useWorld'
import { buildNames } from './util'
import { ReviewStage } from './components/ReviewStage'
import { LiveStage } from './components/LiveStage'
import { UploadDialog } from './components/UploadDialog'
import { ObjectsPanel } from './components/ObjectsPanel'
import { AskPanel } from './components/AskPanel'
import { ChangeLog } from './components/ChangeLog'

function Wordmark() {
  return (
    <div className="flex items-center gap-2.5">
      <svg width="26" height="26" viewBox="0 0 26 26" aria-hidden>
        <rect x="1" y="1" width="24" height="24" rx="6" fill="var(--color-ink)" />
        <rect x="6.5" y="7.5" width="13" height="11" fill="none" stroke="var(--color-tape)" strokeWidth="2" />
        <rect x="6.5" y="4.5" width="7" height="3" fill="var(--color-tape)" />
      </svg>
      <span className="text-[17px] font-bold tracking-tight">VORA</span>
    </div>
  )
}

function SourceSwitch({ source, onChange, disabled }) {
  const opts = [
    ['video', 'Video', Film],
    ['camera', 'Camera', Camera],
  ]
  return (
    <div className="flex rounded-lg border border-line bg-paper p-0.5" role="tablist" aria-label="Source">
      {opts.map(([k, label, Icon]) => (
        <button
          key={k}
          role="tab"
          aria-selected={source === k}
          disabled={disabled && source !== k}
          onClick={() => onChange(k)}
          className={`flex h-8 items-center gap-1.5 rounded-md px-3 text-sm font-medium disabled:opacity-40 ${
            source === k ? 'bg-ink text-white' : 'text-slate hover:text-ink'
          }`}
        >
          <Icon size={15} /> {label}
        </button>
      ))}
    </div>
  )
}

function JobBar({ job, onCancel, onDismiss }) {
  if (!job) return null
  const active = job.status === 'queued' || job.status === 'running'
  const share = job.total ? Math.min(1, job.done / job.total) : 0
  let text
  if (job.status === 'queued') text = `Getting ready to analyse ${job.filename}…`
  else if (job.status === 'running') text = `Analysing ${job.filename}: frame ${job.done} of about ${job.total}`
  else if (job.status === 'done') text = `Finished ${job.filename}: ${job.summary?.frames_processed ?? job.done} frames analysed, ${job.summary?.world_model?.objects_present ?? 0} objects in view at the end.`
  else if (job.status === 'cancelled') text = `Stopped analysing ${job.filename} after ${job.done} frames.`
  else text = `Couldn’t analyse ${job.filename}: ${job.error}`

  return (
    <div className={`panel flex items-center gap-4 px-4 py-2.5 text-sm ${job.status === 'error' ? 'border-gone/40' : ''}`} role="status">
      <span className={`min-w-0 flex-1 ${job.status === 'error' ? 'text-gone' : ''}`}>{text}</span>
      {active && (
        <div className="hidden h-1.5 w-48 overflow-hidden rounded-full bg-fog sm:block">
          <div className="h-full bg-teal transition-[width] duration-500" style={{ width: `${share * 100}%` }} />
        </div>
      )}
      {active ? (
        <button className="btn btn-quiet h-8" onClick={onCancel}>Stop</button>
      ) : (
        <button className="btn btn-quiet btn-icon h-8 w-8" onClick={onDismiss} aria-label="Dismiss"><X size={15} /></button>
      )}
    </div>
  )
}

function EmptyStage({ onUpload, onCamera, onDropFile }) {
  const [drag, setDrag] = useState(false)
  return (
    <div
      className={`flex h-full flex-col items-center justify-center rounded-[10px] border-2 border-dashed p-8 text-center transition-colors ${
        drag ? 'border-teal bg-teal/5' : 'border-line bg-paper'
      }`}
      onDragOver={(e) => { e.preventDefault(); setDrag(true) }}
      onDragLeave={() => setDrag(false)}
      onDrop={(e) => { e.preventDefault(); setDrag(false); const f = e.dataTransfer.files?.[0]; if (f) onDropFile(f) }}
    >
      <h1 className="max-w-[22ch] text-[28px] font-semibold leading-tight tracking-tight">
        Show VORA a scene and it keeps track of everything in it.
      </h1>
      <p className="mt-3 max-w-[52ch] text-slate">
        It finds objects frame by frame, remembers where they were, notices when they move or leave,
        and answers questions about what it saw.
      </p>
      <div className="mt-7 flex flex-wrap justify-center gap-3">
        <button className="btn btn-primary h-11 px-5 text-[15px]" onClick={onUpload}><Upload size={17} /> Upload a video</button>
        <button className="btn btn-quiet h-11 px-5 text-[15px]" onClick={onCamera}><Camera size={17} /> Use your camera</button>
      </div>
      <p className="mt-4 text-sm text-slate">You can also drop a video file anywhere in this box.</p>
    </div>
  )
}

function ConfirmReset({ open, onCancel, onConfirm, busy }) {
  const ref = useRef(null)
  useEffect(() => {
    const d = ref.current
    if (open && !d.open) d.showModal()
    else if (!open && d.open) d.close()
  }, [open])
  return (
    <dialog ref={ref} onCancel={onCancel} className="m-auto w-[min(420px,calc(100vw-32px))] rounded-xl border border-line bg-paper p-6 text-ink backdrop:bg-ink/40">
      <h2 className="text-lg font-semibold">Clear the world model?</h2>
      <p className="mt-2 text-sm text-slate">This deletes every tracked object, change and saved frame. Uploaded video files are kept. This can’t be undone.</p>
      <div className="mt-6 flex justify-end gap-2">
        <button className="btn btn-quiet" onClick={onCancel}>Cancel</button>
        <button className="btn btn-danger" onClick={onConfirm} disabled={busy}>{busy ? 'Clearing…' : 'Clear everything'}</button>
      </div>
    </dialog>
  )
}

export default function App() {
  const { world, status, connected, loaded, refresh } = useWorld()
  const [source, setSource] = useState('video')
  const [uploadOpen, setUploadOpen] = useState(false)
  const [droppedFile, setDroppedFile] = useState(null)
  const [focusId, setFocusId] = useState(null)
  const [liveSession, setLiveSession] = useState(null)
  const [notice, setNotice] = useState('')
  const [resetOpen, setResetOpen] = useState(false)
  const [resetting, setResetting] = useState(false)
  const [dismissedJob, setDismissedJob] = useState(null)

  const names = useMemo(() => buildNames(world.objects), [world.objects])
  const job = status?.job && status.job.job_id !== dismissedJob ? status.job : null
  const jobActive = status?.mode === 'video'
  const hasFrames = world.frames.length > 0
  const present = world.objects.filter((o) => o.status === 'present').length

  useEffect(() => {
    if (focusId && !world.objects.some((o) => o.object_id === focusId)) setFocusId(null)
  }, [world.objects, focusId])

  useEffect(() => {
    if (!notice) return
    const t = setTimeout(() => setNotice(''), 7000)
    return () => clearTimeout(t)
  }, [notice])

  const onLiveFrame = useCallback(() => { refresh() }, [refresh])

  const doReset = async () => {
    setResetting(true)
    try {
      await api.reset()
      setFocusId(null)
      if (status?.job) setDismissedJob(status.job.job_id)
      await refresh()
      setResetOpen(false)
    } catch (err) {
      setNotice(err.message)
      setResetOpen(false)
    } finally {
      setResetting(false)
    }
  }

  const startUpload = (file) => { setDroppedFile(file || null); setUploadOpen(true) }

  return (
    <div className="mx-auto flex min-h-full max-w-[1600px] flex-col gap-3 p-3 sm:p-4 lg:h-full">
      <header className="flex flex-wrap items-center gap-x-5 gap-y-3">
        <Wordmark />
        <SourceSwitch source={source} onChange={(s) => { setSource(s) }} disabled={!!liveSession} />
        <span className="text-sm text-slate num">
          {!connected ? (
            <span className="text-gone">Can’t reach the server. Retrying…</span>
          ) : status && !status.ready ? (
            'Loading the detector…'
          ) : hasFrames ? (
            `${world.frames.length} frames analysed, ${present} objects in view`
          ) : null}
        </span>
        <div className="ml-auto flex items-center gap-2">
          <details className="relative">
            <summary className="btn btn-quiet list-none [&::-webkit-details-marker]:hidden" aria-label="Export">
              <Download size={16} /> <span className="hidden sm:inline">Export</span>
            </summary>
            <div className="panel absolute right-0 z-20 mt-1 w-60 p-1 text-sm shadow-lg">
              <a className="block rounded-md px-3 py-2 hover:bg-fog" href={api.exportGraphUrl} download>Object map (interactive HTML)</a>
              <a className="block rounded-md px-3 py-2 hover:bg-fog" href={api.timelineImageUrl} download>Confidence over time (PNG)</a>
              <a className="block rounded-md px-3 py-2 hover:bg-fog" href="/docs" target="_blank" rel="noreferrer">API reference</a>
            </div>
          </details>
          <button className="btn btn-quiet" onClick={() => setResetOpen(true)} disabled={!hasFrames || jobActive || !!liveSession}>
            <RotateCcw size={15} /> <span className="hidden sm:inline">Clear</span>
          </button>
          <button className="btn btn-primary" onClick={() => startUpload()} disabled={jobActive || !!liveSession || !connected}>
            <Upload size={16} /> Upload video
          </button>
        </div>
      </header>

      {job && (
        <JobBar
          job={job}
          onCancel={() => api.cancelJob().catch((e) => setNotice(e.message))}
          onDismiss={() => setDismissedJob(job.job_id)}
        />
      )}
      {notice && (
        <div role="alert" className="panel flex items-center gap-3 border-gone/40 px-4 py-2.5 text-sm text-gone">
          <span className="flex-1">{notice}</span>
          <button className="btn btn-quiet btn-icon h-8 w-8" onClick={() => setNotice('')} aria-label="Dismiss"><X size={15} /></button>
        </div>
      )}

      <main className="grid min-h-0 flex-1 gap-3 lg:grid-cols-[minmax(0,1fr)_360px]">
        <div className="flex min-h-0 flex-col gap-3">
          <section className="h-[56vh] min-h-[320px] lg:h-auto lg:min-h-0 lg:flex-[3]" aria-label="Scene">
            {source === 'camera' ? (
              <LiveStage
                names={names}
                focusId={focusId}
                busyReason={jobActive ? 'A video is being analysed. Live analysis can start when it finishes.' : ''}
                onSessionChange={setLiveSession}
                onFrame={onLiveFrame}
                onError={setNotice}
                onExit={() => setSource('video')}
              />
            ) : hasFrames ? (
              <ReviewStage
                frames={world.frames}
                changes={world.changes}
                names={names}
                focusId={focusId}
                follow={jobActive}
              />
            ) : loaded || !connected ? (
              jobActive ? (
                <div className="panel grid h-full place-items-center text-slate">The first frames will appear here in a moment.</div>
              ) : (
                <EmptyStage onUpload={() => startUpload()} onCamera={() => setSource('camera')} onDropFile={startUpload} />
              )
            ) : (
              <div className="panel h-full" />
            )}
          </section>
          <section className="h-72 lg:h-auto lg:min-h-0 lg:flex-[1.15]" aria-label="Changes">
            <ChangeLog changes={world.changes} names={names} onFocus={setFocusId} />
          </section>
        </div>

        <aside className="panel flex min-h-[420px] flex-col lg:min-h-0" aria-label="Objects and questions">
          <AskPanel objects={world.objects} disabled={!hasFrames} />
          <div className="border-t border-line" />
          <ObjectsPanel
            objects={world.objects}
            names={names}
            relationships={world.relationships}
            focusId={focusId}
            onFocus={setFocusId}
          />
        </aside>
      </main>

      <UploadDialog
        open={uploadOpen}
        limits={status?.limits}
        initialFile={droppedFile}
        onClose={() => { setUploadOpen(false); setDroppedFile(null) }}
        onStarted={() => { setSource('video'); setDismissedJob(null); refresh() }}
      />
      <ConfirmReset open={resetOpen} busy={resetting} onCancel={() => setResetOpen(false)} onConfirm={doReset} />
    </div>
  )
}
