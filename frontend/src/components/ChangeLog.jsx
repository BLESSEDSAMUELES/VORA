import { useMemo } from 'react'
import { describeChange } from '../util'

const COLOR = {
  appeared: 'var(--color-here)',
  moved: 'var(--color-tape-deep)',
  gone: 'var(--color-gone)',
}

/** Newest-first log of things that changed in the scene. */
export function ChangeLog({ changes, names, onFocus }) {
  const rows = useMemo(() => {
    // The backend re-logs "not seen" every frame an object stays missing;
    // keep only the first one of each run so the log shows real events.
    const lastKind = {}
    const out = []
    for (const c of changes) {
      if (c.change_type === 'relationship_changed') continue
      const d = describeChange(c, names)
      if (d.kind === 'gone' && lastKind[c.object_id] === 'gone') continue
      lastKind[c.object_id] = d.kind
      out.push({ c, d })
    }
    return out.slice(-200).reverse()
  }, [changes, names])

  return (
    <div className="panel flex h-full min-h-0 flex-col">
      <div className="flex items-baseline justify-between px-4 pt-3 pb-2">
        <h2 className="font-semibold">What changed</h2>
        <span className="text-xs text-slate num">{rows.length} events</span>
      </div>
      {rows.length === 0 ? (
        <p className="px-4 pb-4 text-sm text-slate">Changes show up here as objects appear, move or leave the view.</p>
      ) : (
        <ol className="scroll-thin min-h-0 flex-1 overflow-y-auto px-2 pb-2 text-sm">
          {rows.map(({ c, d }) => (
            <li key={c.history_id}>
              <button
                className="flex w-full items-baseline gap-3 rounded-md px-2 py-1.5 text-left hover:bg-fog"
                onClick={() => onFocus(c.object_id)}
              >
                <span className="w-[4.5rem] shrink-0 text-xs text-slate num">Frame {c.frame_id}</span>
                <span className="h-2 w-2 shrink-0 translate-y-[-1px] rounded-full" style={{ background: COLOR[d.kind] || 'var(--color-slate)' }} aria-hidden />
                <span className="min-w-0">
                  {d.text} {d.detail && <span className="text-slate">{d.detail}</span>}
                </span>
              </button>
            </li>
          ))}
        </ol>
      )}
    </div>
  )
}
