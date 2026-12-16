/** "Chair", "Chair 2", ... numbered per class in order of first sighting. */
export function buildNames(objects) {
  const byClass = {}
  const sorted = [...objects].sort((a, b) => a.first_seen - b.first_seen || a.object_id.localeCompare(b.object_id))
  for (const o of sorted) (byClass[cap(o.class)] ||= []).push(o.object_id)
  const names = {}
  for (const [cls, ids] of Object.entries(byClass)) {
    ids.forEach((id, i) => { names[id] = ids.length > 1 ? `${cls} ${i + 1}` : cls })
  }
  return names
}

export const cap = (s = '') => (s.toLowerCase() === 'tv' ? 'TV' : s.charAt(0).toUpperCase() + s.slice(1))

export const pct = (v) => `${Math.round((v ?? 0) * 100)}%`

export function fmtTime(s) {
  if (s == null || Number.isNaN(s)) return '—'
  const m = Math.floor(s / 60)
  const sec = Math.floor(s % 60)
  return `${m}:${String(sec).padStart(2, '0')}`
}

export const PREDICATES = {
  on: 'is on', above: 'is above', below: 'is below', left_of: 'is left of',
  right_of: 'is right of', near: 'is near', contains: 'contains', inside: 'is inside',
  next_to: 'is next to', under: 'is under', behind: 'is behind', in_front_of: 'is in front of',
}
export const predicate = (p) => PREDICATES[p] || p.replaceAll('_', ' ')

const INVERSE = {
  left_of: 'right_of', right_of: 'left_of', above: 'below', below: 'above',
  on: 'under', under: 'on', in_front_of: 'behind', behind: 'in_front_of',
  near: 'near', next_to: 'next_to', inside: 'contains', contains: 'inside',
}

/** Phrase a relationship with `selfId` as the subject when possible. */
export function relationFrom(selfId, r, names) {
  const name = (id) => names[id] || id
  if (r.object_id === selfId && INVERSE[r.predicate]) {
    return `${name(selfId)} ${predicate(INVERSE[r.predicate])} ${name(r.subject_id)}`
  }
  return `${name(r.subject_id)} ${predicate(r.predicate)} ${name(r.object_id)}`
}

const STATUS_WORDS = new Set(['present', 'absent', 'uncertain', 'unknown', 'gone'])
const place = (v) => (v && !STATUS_WORDS.has(String(v).toLowerCase()) ? v : '')

export function describeChange(c, names) {
  const who = names[c.object_id] || c.object_id
  switch (c.change_type) {
    case 'created': return { kind: 'appeared', text: `${who} appeared`, detail: place(c.new_value) ? `at ${c.new_value}` : '' }
    case 'moved': return { kind: 'moved', text: `${who} moved`, detail: `${c.old_value ?? '?'} to ${c.new_value ?? '?'}` }
    case 'not_seen':
    case 'disappeared':
    case 'removed': return { kind: 'gone', text: `${who} left view`, detail: place(c.old_value) ? `last seen at ${c.old_value}` : '' }
    case 'relationship_changed': return { kind: 'relation', text: `${who}: position relative to others changed`, detail: c.new_value || '' }
    default: return { kind: 'other', text: `${who}: ${c.change_type.replaceAll('_', ' ')}`, detail: c.new_value || '' }
  }
}
