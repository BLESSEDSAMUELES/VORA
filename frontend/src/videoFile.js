// Checks on a chosen video that don't need the server, so a file it would refuse
// is caught before a long upload. The server still enforces every limit itself.

const EXTENSIONS = ['.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v']   // same as the server

export const ACCEPT = `${EXTENSIONS.join(',')},video/*`

/** Length in seconds, or null when this browser can't tell (e.g. AVI or MKV). */
export function readDuration(file, timeoutMs = 4000) {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(file)
    const video = document.createElement('video')
    const finish = (seconds) => {
      clearTimeout(timer)
      video.onloadedmetadata = video.onerror = null
      video.removeAttribute('src')
      URL.revokeObjectURL(url)
      resolve(Number.isFinite(seconds) && seconds > 0 ? seconds : null)
    }
    const timer = setTimeout(() => finish(null), timeoutMs)
    video.preload = 'metadata'
    video.onloadedmetadata = () => finish(video.duration)
    video.onerror = () => finish(null)
    video.src = url
  })
}

const size = (mb) => (mb >= 1024 ? `${+(mb / 1024).toFixed(1)} GB` : `${mb} MB`)

/** e.g. "Up to 60 seconds and 100 MB", or '' when nothing is limited. */
export function describeLimits(limits) {
  const parts = []
  if (limits?.max_video_seconds) parts.push(`${limits.max_video_seconds} seconds`)
  if (limits?.max_upload_mb) parts.push(size(limits.max_upload_mb))
  return parts.length ? `Up to ${parts.join(' and ')}` : ''
}

/** Why the server would refuse this file, or '' if it looks fine. */
export function findProblem(file, duration, limits) {
  if (!file) return ''
  if (!EXTENSIONS.some((ext) => file.name.toLowerCase().endsWith(ext))) {
    return 'This isn’t a supported video. Choose an MP4, MOV, AVI, MKV, WebM or M4V file.'
  }
  const maxMb = limits?.max_upload_mb
  if (maxMb && file.size > maxMb * 1024 * 1024) {
    return `This file is ${size(Math.ceil(file.size / 1024 / 1024))}. The limit is ${size(maxMb)}: trim or compress it, or choose another.`
  }
  // Half a second of slack: browsers count a slightly longer audio track, the server doesn't.
  const maxSeconds = limits?.max_video_seconds
  if (maxSeconds && duration > maxSeconds + 0.5) {
    return `This video is ${Math.ceil(duration)} seconds long. The limit is ${maxSeconds} seconds: trim it or choose another.`
  }
  return ''
}
