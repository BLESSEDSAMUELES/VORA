import { useLayoutEffect, useRef, useState } from 'react'
import { pct } from '../util'

/**
 * Detection boxes drawn over an image or video shown with object-fit: contain.
 * Boxes use normalised 0..1 coords; the overlay measures itself to match the
 * letterboxed content area, so it lines up at any size.
 */
export function Overlay({ boxes, contentAspect, focusId, names = {} }) {
  const ref = useRef(null)
  const [rect, setRect] = useState(null)

  useLayoutEffect(() => {
    const el = ref.current
    if (!el || !contentAspect) return
    const measure = () => {
      const W = el.clientWidth, H = el.clientHeight
      if (!W || !H) return
      let w = W, h = W / contentAspect
      if (h > H) { h = H; w = H * contentAspect }
      setRect({ left: (W - w) / 2, top: (H - h) / 2, width: w, height: h })
    }
    measure()
    const ro = new ResizeObserver(measure)
    ro.observe(el)
    return () => ro.disconnect()
  }, [contentAspect])

  return (
    <div ref={ref} className="pointer-events-none absolute inset-0">
      {rect && boxes?.length > 0 && (
        <div className="absolute" style={rect}>
          {boxes.map((b, i) => {
            const dim = focusId && b.object_id !== focusId
            const label = (b.object_id && names[b.object_id]) || b.class_name
            const nearTop = b.y1 < 0.06
            return (
              <div
                key={`${b.object_id || 'd'}-${i}`}
                className="absolute"
                style={{
                  left: `${b.x1 * 100}%`, top: `${b.y1 * 100}%`,
                  width: `${(b.x2 - b.x1) * 100}%`, height: `${(b.y2 - b.y1) * 100}%`,
                  border: '2px solid var(--color-tape)',
                  opacity: dim ? 0.25 : 1,
                  boxShadow: focusId && !dim ? '0 0 0 4px rgba(245,197,24,.35)' : 'none',
                }}
              >
                <span className={`tape-tag absolute -left-[2px] ${nearTop ? 'top-0' : '-top-[22px]'}`}>
                  {label} <span className="font-normal opacity-70">{pct(b.confidence)}</span>
                </span>
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}
