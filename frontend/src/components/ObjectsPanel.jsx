import { useEffect, useMemo, useState } from 'react'
import { ArrowLeft } from 'lucide-react'
import { api } from '../api'
import { describeChange, pct, predicate } from '../util'

function ConfidenceBar({ value, gone }) {
  return (
    <div className="h-1 w-14 overflow-hidden rounded-full bg-fog" aria-hidden>
      <div className="h-full" style={{ width: pct(value), background: gone ? 'var(--color-line)' : 'var(--color-ink)' }} />
    </div>
  )
}

function ObjectDetail({ obj, names, relationships, onBack }) {
  const [history, setHistory] = useState(null)

  useEffect(() => {
    let alive = true
    setHistory(null)
    api.objectHistory(obj.object_id)
      .then((r) => { if (alive) setHistory(r.history) })
      .catch(() => { if (alive) setHistory([]) })
    return () => { alive = false }
  }, [obj.object_id, obj.last_seen])

  const rels = relationships.filter((r) => r.subject_id === obj.object_id || r.object_id === obj.object_id)
  const gone = obj.status !== 'present'

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="flex items-center gap-2 border-b border-line px-4 py-3">
        <button className="btn btn-quiet btn-icon h-8 w-8" onClick={onBack} aria-label="Back to all objects">
          <ArrowLeft size={16} />
        </button>
        <h3 className="font-semibold">{names[obj.object_id]}</h3>
        <span className={`ml-auto text-sm ${gone ? 'text-gone' : 'text-here'}`}>{gone ? 'Not in view' : 'In view'}</span>
      </div>
      <div className="scroll-thin min-h-0 flex-1 space-y-5 overflow-y-auto px-4 py-4 text-sm">
        <dl className="grid grid-cols-2 gap-x-4 gap-y-3">
          <div><dt className="text-slate">Confidence</dt><dd className="font-medium num">{pct(obj.confidence)}</dd></div>
          <div><dt className="text-slate">Position in frame</dt><dd className="font-medium">{obj.location || 'Unknown'}</dd></div>
          <div><dt className="text-slate">First seen</dt><dd className="font-medium num">Frame {obj.first_seen}</dd></div>
          <div><dt className="text-slate">Last seen</dt><dd className="font-medium num">Frame {obj.last_seen}</dd></div>
        </dl>

        {rels.length > 0 && (
          <section>
            <h4 className="mb-1.5 font-medium">Relative to other objects</h4>
            <ul className="space-y-1">
              {rels.map((r) => (
                <li key={r.rel_id}>
                  {names[r.subject_id] || r.subject_id} {predicate(r.predicate)} {names[r.object_id] || r.object_id}
                </li>
              ))}
            </ul>
          </section>
        )}

        <section>
          <h4 className="mb-1.5 font-medium">What happened to it</h4>
          {history === null ? (
            <p className="text-slate">Loading…</p>
          ) : history.length === 0 ? (
            <p className="text-slate">No changes recorded.</p>
          ) : (
            <ol className="space-y-2">
              {history.filter((h) => h.change_type !== 'relationship_changed').map((h) => {
                const d = describeChange(h, names)
                return (
                  <li key={h.history_id} className="flex gap-3">
                    <span className="w-16 shrink-0 text-slate num">Frame {h.frame_id}</span>
                    <span>{d.text.replace(`${names[obj.object_id]} `, '').replace(/^./, (c) => c.toUpperCase())} {d.detail && <span className="text-slate">{d.detail}</span>}</span>
                  </li>
                )
              })}
            </ol>
          )}
        </section>
      </div>
    </div>
  )
}

export function ObjectsPanel({ objects, names, relationships, focusId, onFocus }) {
  const [filter, setFilter] = useState('present')

  const counts = useMemo(() => ({
    present: objects.filter((o) => o.status === 'present').length,
    all: objects.length,
  }), [objects])

  const list = useMemo(() => {
    const l = filter === 'present' ? objects.filter((o) => o.status === 'present') : objects
    return [...l].sort((a, b) =>
      (a.status === 'present' ? 0 : 1) - (b.status === 'present' ? 0 : 1) || b.confidence - a.confidence)
  }, [objects, filter])

  const focused = objects.find((o) => o.object_id === focusId)
  if (focused) {
    return <ObjectDetail obj={focused} names={names} relationships={relationships} onBack={() => onFocus(null)} />
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="flex items-center justify-between gap-3 px-4 pt-3 pb-2">
        <h2 className="font-semibold">Objects</h2>
        <div className="flex rounded-lg border border-line p-0.5 text-xs" role="group" aria-label="Which objects">
          {[['present', `In view (${counts.present})`], ['all', `All (${counts.all})`]].map(([k, label]) => (
            <button
              key={k}
              onClick={() => setFilter(k)}
              aria-pressed={filter === k}
              className={`h-7 rounded-md px-2.5 font-medium num ${filter === k ? 'bg-ink text-white' : 'text-slate hover:text-ink'}`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>
      {list.length === 0 ? (
        <p className="px-4 pb-4 text-sm text-slate">
          {objects.length ? 'Nothing is in view right now. Switch to All to see objects that left.' : 'Objects appear here as VORA finds them.'}
        </p>
      ) : (
        <ul className="scroll-thin min-h-0 flex-1 overflow-y-auto px-2 pb-2">
          {list.map((o) => {
            const gone = o.status !== 'present'
            return (
              <li key={o.object_id}>
                <button
                  onClick={() => onFocus(o.object_id)}
                  className="flex w-full items-center gap-3 rounded-md px-2 py-2 text-left hover:bg-fog"
                >
                  <span className={`h-2.5 w-2.5 shrink-0 rounded-sm ${gone ? 'bg-line' : 'bg-tape'}`} aria-hidden />
                  <span className="min-w-0 flex-1">
                    <span className={`block truncate font-medium ${gone ? 'text-slate' : ''}`}>{names[o.object_id]}</span>
                    <span className="block truncate text-xs text-slate">
                      {gone ? `Left view after frame ${o.last_seen}` : o.location || 'In view'}
                    </span>
                  </span>
                  <span className="flex shrink-0 flex-col items-end gap-1">
                    <span className="text-xs text-slate num">{pct(o.confidence)}</span>
                    <ConfidenceBar value={o.confidence} gone={gone} />
                  </span>
                </button>
              </li>
            )
          })}
        </ul>
      )}
    </div>
  )
}
