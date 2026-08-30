/**
 * Feature 1 — VideoStream  (rewritten with playback engine)
 * Feature 2 — DetectionOverlay
 *
 * Full video-player-style frame streamer:
 * - Plays through all processed frames like a video
 * - Play / Pause / Scrub / Speed control
 * - Live FPS counter (how fast the display is cycling)
 * - Bounding-box overlays from world model objects
 */

import React, { useState, useEffect, useRef, useCallback } from 'react';
import { useFramePlayback } from '../hooks/useFramePlayback';
import { getFrameImageUrl, getFrameDetections } from '../api/client';

// ── Detection Overlay (Feature 2) ─────────────────────────────────────────────

function DetectionOverlay({ detections = [], imgWidth = 640, imgHeight = 480 }) {
  // Accept per-frame YOLO detections (with absolute bbox coords)
  const valid = detections.filter(
    d => d.bbox_x1 != null && d.bbox_x2 != null && d.bbox_x2 > d.bbox_x1
  );
  if (valid.length === 0) return null;

  const COLORS = [
    '#6366f1','#22d3ee','#10b981','#f59e0b',
    '#f43f5e','#8b5cf6','#ec4899','#84cc16',
  ];

  return (
    <svg
      style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', pointerEvents: 'none' }}
      viewBox={`0 0 ${imgWidth} ${imgHeight}`}
      preserveAspectRatio="xMidYMid meet"
    >
      {valid.map((det, i) => {
        const x1   = det.bbox_x1;
        const y1   = det.bbox_y1;
        const x2   = det.bbox_x2;
        const y2   = det.bbox_y2;
        const w    = x2 - x1;
        const h    = y2 - y1;
        const color  = COLORS[i % COLORS.length];
        const label  = det.label || det.class_name || 'Object';
        const conf   = Math.round((det.confidence || 0) * 100);
        const L      = Math.min(w, h) * 0.15;  // corner accent length

        return (
          <g key={`${det.object_id || i}-${i}`}>
            {/* Main bbox */}
            <rect x={x1} y={y1} width={w} height={h}
              fill="none" stroke={color} strokeWidth="1.5" opacity="0.9" />
            {/* Corner TL */}
            <line x1={x1}   y1={y1}   x2={x1+L} y2={y1}   stroke={color} strokeWidth="3"/>
            <line x1={x1}   y1={y1}   x2={x1}   y2={y1+L} stroke={color} strokeWidth="3"/>
            {/* Corner TR */}
            <line x1={x2}   y1={y1}   x2={x2-L} y2={y1}   stroke={color} strokeWidth="3"/>
            <line x1={x2}   y1={y1}   x2={x2}   y2={y1+L} stroke={color} strokeWidth="3"/>
            {/* Corner BL */}
            <line x1={x1}   y1={y2}   x2={x1+L} y2={y2}   stroke={color} strokeWidth="3"/>
            <line x1={x1}   y1={y2}   x2={x1}   y2={y2-L} stroke={color} strokeWidth="3"/>
            {/* Corner BR */}
            <line x1={x2}   y1={y2}   x2={x2-L} y2={y2}   stroke={color} strokeWidth="3"/>
            <line x1={x2}   y1={y2}   x2={x2}   y2={y2-L} stroke={color} strokeWidth="3"/>
            {/* Label pill */}
            <rect
              x={x1} y={y1 > 20 ? y1 - 20 : y2}
              width={label.length * 7.5 + conf.toString().length * 7 + 20}
              height={18}
              fill={color} opacity="0.92" rx="3"
            />
            <text
              x={x1 + 5}
              y={y1 > 20 ? y1 - 6 : y2 + 13}
              fill="white"
              fontSize="11"
              fontFamily="JetBrains Mono, monospace"
              fontWeight="700"
            >
              {label} {conf}%
            </text>
          </g>
        );
      })}
    </svg>
  );
}

// ── VideoStream ────────────────────────────────────────────────────────────────

export default function VideoStream({ objects, latestFrame, pb, activeFrame }) {
  // Image loading state
  const [imgSrc, setImgSrc]         = useState(null);
  const [imgError, setImgError]     = useState(false);
  const [imgDims, setImgDims]       = useState({ width: 640, height: 480 });

  // Per-frame YOLO detections fetched from /api/frames/{id}/detections
  const [frameDetections, setFrameDetections] = useState([]);

  // Display FPS counter (tracks image swap rate)
  const [displayFps, setDisplayFps] = useState(0);
  const lastSwapTime = useRef(null);

  const frameId = activeFrame?.frame_id;

  // Load image + fetch YOLO detections whenever frame changes
  useEffect(() => {
    if (!frameId) return;
    setImgError(false);

    const now = Date.now();
    if (lastSwapTime.current) {
      const diff = now - lastSwapTime.current;
      if (diff > 0) setDisplayFps(Math.min(99, Math.round(1000 / diff)));
    }
    lastSwapTime.current = now;

    setImgSrc(`${getFrameImageUrl(frameId)}?t=${now}`);

    // Fetch per-frame YOLO detections from the observations table
    getFrameDetections(frameId)
      .then(data => setFrameDetections(data.detections || []))
      .catch(() => setFrameDetections([]));
  }, [frameId]);

  // When a new live frame arrives from SSE, refresh the frame list
  useEffect(() => {
    if (latestFrame?.frame_id) pb.refresh();
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [latestFrame?.frame_id]);

  // Auto-play when frames are loaded
  useEffect(() => {
    if (pb.frames.length > 0 && !pb.isPlaying) {
      pb.play();
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pb.frames.length]);

  const detCount    = frameDetections.filter(d => d.bbox_x1 != null).length;
  const presentCount = objects.filter(o => o.status === 'present').length;
  const displayCount = detCount > 0 ? detCount : presentCount;
  const progress     = pb.totalFrames > 0
    ? ((pb.currentIndex + 1) / pb.totalFrames) * 100
    : 0;

  const SPEEDS = [0.5, 1, 2, 3, 5];

  return (
    <div className="glass-card p-4 flex flex-col gap-3">
      {/* ── Header ── */}
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 6 }}>
        <div className="section-header" style={{ margin: 0 }}>
          <span className="section-header-icon">📹</span> Video Stream
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
          <span className="fps-counter">{displayFps} FPS</span>
          {activeFrame && (
            <span className="fps-counter" style={{ color: 'var(--color-primary)' }}>
              F#{activeFrame.frame_id} &middot; {activeFrame.timestamp_s?.toFixed(1)}s
            </span>
          )}
          <span className="badge badge-present">
            {displayCount} object{displayCount !== 1 ? 's' : ''}
            {detCount > 0 && <span style={{ fontSize: '0.6rem', opacity: 0.75, marginLeft: 4 }}>YOLO</span>}
          </span>
          {pb.loading && (
            <span style={{ fontSize: '0.68rem', color: 'var(--color-text-muted)' }}>Loading frames…</span>
          )}
        </div>
      </div>

      {/* ── Frame Viewer ── */}
      <div style={{
        position: 'relative', background: '#000',
        borderRadius: 'var(--radius-md)', overflow: 'hidden',
        height: 380, display: 'flex',  // Fixed height instead of aspectRatio to prevent pushing controls off screen
        alignItems: 'center', justifyContent: 'center',
        border: '1px solid var(--color-border)',
      }}>
        {imgSrc && !imgError ? (
          <>
            <img
              key={frameId}   /* key forces remount = no stale image flash */
              src={imgSrc}
              alt={`Frame ${frameId}`}
              onLoad={(e) => setImgDims({ width: e.target.naturalWidth, height: e.target.naturalHeight })}
              onError={() => setImgError(true)}
              style={{ width: '100%', height: '100%', objectFit: 'contain', display: 'block' }}
            />
            <DetectionOverlay
              detections={frameDetections.length > 0 ? frameDetections : objects.filter(o => o.status === 'present').map(o => ({...o, class_name: o.class || o.class_name}))}
              imgWidth={imgDims.width}
              imgHeight={imgDims.height}
            />
          </>
        ) : (
          <div style={{
            display: 'flex', flexDirection: 'column', alignItems: 'center',
            gap: 12, color: 'var(--color-text-muted)', padding: '1rem',
          }}>
            <div style={{
              width: 48, height: 48, borderRadius: '50%',
              border: '2px solid var(--color-border)',
              display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: 24,
            }}>📷</div>
            <span style={{ fontSize: '0.8rem', textAlign: 'center' }}>
              {pb.loading ? 'Loading frames…'
               : pb.error  ? `Error: ${pb.error}`
               : imgError   ? 'Frame image not saved (process video first)'
               : 'Waiting for processed frames…'}
            </span>
            {!pb.loading && !pb.error && (
              <span style={{ fontSize: '0.72rem', color: 'var(--color-text-muted)' }}>
                Run: <code style={{ color: 'var(--color-cyan)' }}>
                  python app.py --reset-db --video &lt;your_video.mp4&gt;
                </code>
              </span>
            )}
          </div>
        )}

        {/* Scan-line overlay */}
        {imgSrc && !imgError && (
          <div style={{
            position: 'absolute', inset: 0, pointerEvents: 'none',
            background: 'repeating-linear-gradient(0deg, transparent, transparent 2px, rgba(0,0,0,0.03) 2px, rgba(0,0,0,0.03) 4px)',
          }} />
        )}

        {/* Frame index badge (top-left) */}
        {pb.totalFrames > 0 && (
          <div style={{
            position: 'absolute', top: 8, left: 8,
            background: 'rgba(0,0,0,0.65)',
            border: '1px solid rgba(99,102,241,0.4)',
            borderRadius: 'var(--radius-sm)',
            padding: '2px 8px',
            fontFamily: 'JetBrains Mono, monospace',
            fontSize: '0.72rem', color: 'var(--color-primary)',
          }}>
            {pb.currentIndex + 1} / {pb.totalFrames}
          </div>
        )}
      </div>

      {/* ── Progress Bar (scrubber) ── */}
      {pb.totalFrames > 0 && (
        <div>
          <div style={{
            display: 'flex', justifyContent: 'space-between',
            fontSize: '0.68rem', color: 'var(--color-text-muted)', marginBottom: 4
          }}>
            <span>
              {activeFrame ? `t=${activeFrame.timestamp_s?.toFixed(1)}s` : '—'}
            </span>
            <span style={{ color: 'var(--color-cyan)', fontFamily: 'JetBrains Mono, monospace' }}>
              {pb.totalFrames} frame{pb.totalFrames !== 1 ? 's' : ''} processed
            </span>
          </div>
          <input
            type="range"
            min={0}
            max={pb.totalFrames - 1}
            value={pb.currentIndex}
            onChange={e => pb.goToIndex(Number(e.target.value))}
            style={{
              width: '100%',
              appearance: 'none',
              height: 4,
              borderRadius: 2,
              background: `linear-gradient(to right,
                var(--color-primary) ${progress}%,
                rgba(255,255,255,0.1) ${progress}%)`,
              outline: 'none',
              cursor: 'pointer',
            }}
          />
        </div>
      )}

      {/* ── Playback Controls ── */}
      <div style={{
        display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap',
      }}>
        {/* Go to first */}
        <button onClick={pb.goToFirst} title="First frame"
          style={controlBtnStyle}>⏮</button>

        {/* Play / Pause */}
        <button
          onClick={pb.togglePlay}
          style={{
            ...controlBtnStyle,
            background: pb.isPlaying
              ? 'rgba(99,102,241,0.3)' : 'rgba(99,102,241,0.15)',
            border: '1px solid rgba(99,102,241,0.5)',
            color: 'var(--color-primary)',
            minWidth: 36,
          }}
        >
          {pb.isPlaying ? '⏸' : '▶'}
        </button>

        {/* Go to last */}
        <button onClick={pb.goToLast} title="Last frame"
          style={controlBtnStyle}>⏭</button>

        {/* Refresh */}
        <button onClick={pb.refresh} title="Reload frames"
          style={controlBtnStyle}>⟳</button>

        {/* Speed selector */}
        <div style={{ display: 'flex', gap: 4, marginLeft: 4 }}>
          {SPEEDS.map(s => (
            <button
              key={s}
              onClick={() => pb.setFps(s)}
              style={{
                ...controlBtnStyle,
                background: pb.fps === s
                  ? 'rgba(34,211,238,0.2)' : 'rgba(255,255,255,0.04)',
                border: `1px solid ${pb.fps === s
                  ? 'rgba(34,211,238,0.5)' : 'var(--color-border)'}`,
                color: pb.fps === s ? 'var(--color-cyan)' : 'var(--color-text-muted)',
                padding: '3px 8px',
                fontSize: '0.7rem',
              }}
            >
              {s}×
            </button>
          ))}
        </div>
      </div>

      {/* ── Frame Metadata Row ── */}
      {activeFrame && (
        <div style={{
          display: 'flex', gap: 12, fontSize: '0.72rem',
          color: 'var(--color-text-muted)', flexWrap: 'wrap',
          background: 'rgba(255,255,255,0.02)',
          border: '1px solid var(--color-border)',
          borderRadius: 'var(--radius-sm)',
          padding: '5px 10px',
        }}>
          <span>🏠 {activeFrame.room_name || activeFrame.room || 'office'}</span>
          <span style={{ color: 'rgba(255,255,255,0.15)' }}>|</span>
          <span>📦 {activeFrame.object_count || 0} objects</span>
          <span style={{ color: 'rgba(255,255,255,0.15)' }}>|</span>
          <span>⏱ {activeFrame.processing_time_ms?.toFixed(0) || 0}ms</span>
          <span style={{ color: 'rgba(255,255,255,0.15)' }}>|</span>
          <span style={{ color: 'var(--color-primary)', fontFamily: 'JetBrains Mono, monospace' }}>
            F#{activeFrame.frame_id}
          </span>
        </div>
      )}
    </div>
  );
}

const controlBtnStyle = {
  background: 'rgba(255,255,255,0.05)',
  border: '1px solid var(--color-border)',
  borderRadius: 'var(--radius-sm)',
  color: 'var(--color-text-secondary)',
  cursor: 'pointer',
  padding: '4px 10px',
  fontSize: '0.85rem',
  lineHeight: 1,
  transition: 'all 0.15s ease',
};
