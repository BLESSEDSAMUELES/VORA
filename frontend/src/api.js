// REST client for the VORA FastAPI backend. In dev Vite proxies /api; in production
// the backend serves this app itself, so relative URLs work in both.

const BASE = '/api'

export class ApiError extends Error {
  constructor(status, message) {
    super(message)
    this.status = status
  }
}

async function request(path, options = {}) {
  let res
  try {
    res = await fetch(`${BASE}${path}`, options)
  } catch {
    throw new ApiError(0, 'Can’t reach the VORA server. Check that it is running.')
  }
  if (!res.ok) {
    let message = `${res.status} ${res.statusText}`
    try {
      const body = await res.json()
      if (body?.detail) message = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
    } catch { /* not JSON */ }
    throw new ApiError(res.status, message)
  }
  return res.json()
}

const post = (path, body) =>
  request(path, {
    method: 'POST',
    headers: body ? { 'Content-Type': 'application/json' } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  })

export const api = {
  status: () => request('/system/status'),
  health: () => request('/system/health'),
  stats: () => request('/system/stats'),
  reset: () => post('/system/reset'),

  objects: () => request('/world/objects'),
  relationships: () => request('/world/relationships'),
  frames: () => request('/history/frames'),
  changes: () => request('/history/changes?since_frame=0'),
  objectHistory: (id) => request(`/history/object/${encodeURIComponent(id)}`),
  frameDetections: (id) => request(`/frames/${id}/detections`),
  frameImageUrl: (id) => `${BASE}/frames/${id}/image`,

  ask: (question) => post('/query/', { question }),

  videos: () => request('/video/list'),
  processExisting: (filename, reset) =>
    post(`/video/process-existing?filename=${encodeURIComponent(filename)}&reset_db=${reset}`),
  cancelJob: () => post('/video/cancel'),

  liveStart: (reset) => post('/live/start', { reset_db: reset }),
  liveStop: (sid) => post(`/live/${sid}/stop`),
  async liveFrame(sid, blob, signal) {
    return request(`/live/${sid}/frame`, {
      method: 'POST',
      headers: { 'Content-Type': 'image/jpeg' },
      body: blob,
      signal,
    })
  },

  exportGraphUrl: `${BASE}/visualization/export-graph`,
  timelineImageUrl: `${BASE}/visualization/timeline-image`,
}

/** Upload with progress (fetch has no upload progress). Resolves to the JSON body. */
export function uploadVideo(file, { reset, onProgress }) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', `${BASE}/video/upload?reset_db=${reset}`)
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) onProgress?.(e.loaded / e.total)
    }
    xhr.onload = () => {
      let body = null
      try { body = JSON.parse(xhr.responseText) } catch { /* ignore */ }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body)
      else reject(new ApiError(xhr.status, body?.detail || `Upload failed (${xhr.status})`))
    }
    xhr.onerror = () => reject(new ApiError(0, 'Upload failed: the server could not be reached.'))
    const form = new FormData()
    form.append('file', file)
    xhr.send(form)
  })
}
