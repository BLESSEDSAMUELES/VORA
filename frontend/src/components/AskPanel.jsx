import { useRef, useState } from 'react'
import { SendHorizontal } from 'lucide-react'
import { api } from '../api'

function suggestionsFor(objects) {
  const present = objects.filter((o) => o.status === 'present')
  const gone = objects.filter((o) => o.status !== 'present')
  const s = []
  if (present[0]) s.push(`Where is the ${present[0].class.toLowerCase()}?`)
  s.push('What objects are visible?')
  if (gone.length) s.push('What disappeared?')
  if (present.length > 1) s.push(`How many ${present[0].class.toLowerCase()}s are there?`)
  s.push('What changed since frame 1?')
  return s.slice(0, 4)
}

export function AskPanel({ objects, disabled }) {
  const [q, setQ] = useState('')
  const [items, setItems] = useState([])
  const [pending, setPending] = useState(false)
  const listRef = useRef(null)

  const ask = async (question) => {
    const text = question.trim()
    if (!text || pending) return
    setQ('')
    setPending(true)
    const id = Date.now()
    setItems((it) => [...it, { id, q: text, a: null }])
    try {
      const r = await api.ask(text)
      setItems((it) => it.map((x) => (x.id === id ? { ...x, a: r.answer, frame: r.frame_id } : x)))
    } catch (err) {
      setItems((it) => it.map((x) => (x.id === id ? { ...x, a: err.message, error: true } : x)))
    } finally {
      setPending(false)
      requestAnimationFrame(() => listRef.current?.scrollTo({ top: listRef.current.scrollHeight, behavior: 'smooth' }))
    }
  }

  return (
    <div className="flex min-h-0 flex-col">
      <h2 className="px-4 pt-3 pb-2 font-semibold">Ask about the scene</h2>

      {items.length > 0 && (
        <ol ref={listRef} className="scroll-thin max-h-64 space-y-3 overflow-y-auto px-4 pb-3 text-sm" aria-live="polite">
          {items.map((it) => (
            <li key={it.id}>
              <p className="font-medium">{it.q}</p>
              <p className={`mt-0.5 leading-relaxed ${it.error ? 'text-gone' : 'text-ink/85'}`}>
                {it.a ?? <span className="text-slate">Thinking…</span>}
              </p>
            </li>
          ))}
        </ol>
      )}

      <form
        className="px-4 pb-3"
        onSubmit={(e) => { e.preventDefault(); ask(q) }}
      >
        <div className="flex items-center gap-2 rounded-lg border border-line bg-paper pr-1 focus-within:border-teal">
          <input
            value={q}
            onChange={(e) => setQ(e.target.value)}
            placeholder={disabled ? 'Add a video or start the camera first' : 'Where is the laptop?'}
            className="h-10 min-w-0 flex-1 bg-transparent px-3 text-sm outline-none placeholder:text-slate/70"
            disabled={disabled}
            aria-label="Question"
          />
          <button className="btn btn-primary btn-icon h-8 w-8" disabled={!q.trim() || pending || disabled} aria-label="Ask">
            <SendHorizontal size={15} />
          </button>
        </div>
      </form>

      {!disabled && items.length === 0 && (
        <div className="flex flex-wrap gap-1.5 px-4 pb-3">
          {suggestionsFor(objects).map((s) => (
            <button key={s} onClick={() => ask(s)} className="rounded-full border border-line px-3 py-1 text-xs text-slate hover:border-slate hover:text-ink">
              {s}
            </button>
          ))}
        </div>
      )}
    </div>
  )
}
