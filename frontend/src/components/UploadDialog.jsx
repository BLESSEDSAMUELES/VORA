import { useEffect, useRef, useState } from 'react'
import { FileVideo, Upload, X } from 'lucide-react'
import { api, uploadVideo } from '../api'
import { ACCEPT, describeLimits, findProblem, readDuration } from '../videoFile'

const mb = (bytes) => `${(bytes / 1024 / 1024).toFixed(bytes > 100 * 1024 * 1024 ? 0 : 1)} MB`

export function UploadDialog({ open, onClose, onStarted, initialFile, limits }) {
  const dialogRef = useRef(null)
  const inputRef = useRef(null)
  const [file, setFile] = useState(null)
  const [fresh, setFresh] = useState(true)
  const [progress, setProgress] = useState(null)
  const [error, setError] = useState('')
  const [drag, setDrag] = useState(false)
  const [serverVideos, setServerVideos] = useState([])
  const [length, setLength] = useState({ file: null, seconds: null })

  useEffect(() => {
    const d = dialogRef.current
    if (!d) return
    if (open && !d.open) {
      d.showModal()
      setError(''); setProgress(null); setFile(initialFile || null)
      api.videos().then((r) => setServerVideos(r.videos)).catch(() => setServerVideos([]))
    } else if (!open && d.open) d.close()
  }, [open, initialFile])

  useEffect(() => {
    if (!file) return
    let current = true
    readDuration(file).then((seconds) => { if (current) setLength({ file, seconds }) })
    return () => { current = false }
  }, [file])

  const uploading = progress !== null
  const checked = length.file === file
  const duration = checked ? length.seconds : null
  const problem = findProblem(file, duration, limits)
  const limitText = describeLimits(limits)

  const submit = async () => {
    if (!file || problem) return
    setError(''); setProgress(0)
    try {
      await uploadVideo(file, { reset: fresh, onProgress: setProgress })
      onStarted?.(file.name)
      onClose()
    } catch (err) {
      setError(err.message)
    } finally {
      setProgress(null)
    }
  }

  const analyseExisting = async (name) => {
    setError('')
    try {
      await api.processExisting(name, fresh)
      onStarted?.(name)
      onClose()
    } catch (err) {
      setError(err.message)
    }
  }

  return (
    <dialog
      ref={dialogRef}
      onCancel={(e) => { if (uploading) e.preventDefault(); else onClose() }}
      onClick={(e) => { if (e.target === dialogRef.current && !uploading) onClose() }}
      className="m-auto w-[min(560px,calc(100vw-32px))] rounded-xl border border-line bg-paper p-0 text-ink backdrop:bg-ink/40"
      aria-labelledby="upload-title"
    >
      <div className="p-6">
        <div className="mb-5 flex items-start justify-between gap-4">
          <div>
            <h2 id="upload-title" className="text-lg font-semibold">Analyse a video</h2>
            <p className="mt-1 text-sm text-slate">VORA samples the video, finds objects in each frame and tracks them over time.</p>
          </div>
          <button className="btn btn-quiet btn-icon shrink-0" onClick={onClose} disabled={uploading} aria-label="Close">
            <X size={18} />
          </button>
        </div>

        <label
          onDragOver={(e) => { e.preventDefault(); setDrag(true) }}
          onDragLeave={() => setDrag(false)}
          onDrop={(e) => {
            e.preventDefault(); setDrag(false)
            const f = e.dataTransfer.files?.[0]
            if (f) { setFile(f); setError('') }
          }}
          className={`flex cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed px-6 py-8 text-center transition-colors ${
            drag ? 'border-teal bg-teal/5' : 'border-line hover:border-slate'
          }`}
        >
          <input
            ref={inputRef}
            type="file"
            accept={ACCEPT}
            className="sr-only"
            onChange={(e) => { const f = e.target.files?.[0]; if (f) { setFile(f); setError('') } }}
            disabled={uploading}
          />
          {file ? (
            <>
              <FileVideo size={26} className="mb-2 text-teal" />
              <span className="font-medium break-all">{file.name}</span>
              <span className="text-sm text-slate num">{mb(file.size)}{duration ? `, ${Math.ceil(duration)} seconds` : ''}. Click to choose a different file.</span>
            </>
          ) : (
            <>
              <Upload size={26} className="mb-2 text-slate" />
              <span className="font-medium">Drop a video here, or click to choose one</span>
              <span className="text-sm text-slate">MP4, MOV, AVI, MKV or WebM</span>
              {limitText && <span className="text-sm text-slate num">{limitText}</span>}
            </>
          )}
        </label>

        <label className="mt-4 flex items-start gap-2.5 text-sm">
          <input type="checkbox" className="mt-0.5 accent-teal" checked={fresh} onChange={(e) => setFresh(e.target.checked)} disabled={uploading} />
          <span>
            Start a new world model
            <span className="block text-slate">Turn off to add this video to what VORA already knows.</span>
          </span>
        </label>

        {uploading && (
          <div className="mt-4">
            <div className="mb-1 flex justify-between text-sm"><span>Uploading</span><span className="num">{Math.round(progress * 100)}%</span></div>
            <div className="h-1.5 overflow-hidden rounded-full bg-fog">
              <div className="h-full bg-teal transition-[width]" style={{ width: `${progress * 100}%` }} />
            </div>
          </div>
        )}

        {(problem || error) && <p role="alert" className="mt-4 rounded-lg bg-gone/10 px-3 py-2 text-sm text-gone">{problem || error}</p>}

        <div className="mt-6 flex justify-end gap-2">
          <button className="btn btn-quiet" onClick={onClose} disabled={uploading}>Cancel</button>
          <button className="btn btn-primary" onClick={submit} disabled={!file || !checked || !!problem || uploading}>
            {uploading ? 'Uploading…' : 'Upload and analyse'}
          </button>
        </div>

        {serverVideos.length > 0 && !uploading && (
          <div className="mt-6 border-t border-line pt-4">
            <h3 className="mb-2 text-sm font-medium">Or use a video already on the server</h3>
            <ul className="scroll-thin max-h-40 space-y-1 overflow-y-auto">
              {serverVideos.map((v) => (
                <li key={v.filename}>
                  <button
                    className="flex w-full items-center justify-between gap-3 rounded-md px-2 py-1.5 text-left text-sm hover:bg-fog"
                    onClick={() => analyseExisting(v.filename)}
                  >
                    <span className="truncate">{v.filename}</span>
                    <span className="shrink-0 text-slate num">{v.size_mb} MB</span>
                  </button>
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </dialog>
  )
}
