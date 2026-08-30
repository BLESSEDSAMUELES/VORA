/**
 * Feature 4 — WorldModelPanel (live world model)
 * Feature 6 — AnimatedObjectCard (green/yellow/red highlights)
 * Feature 9 — ObjectHistory (click to expand)
 */

import React, { useState, useCallback } from 'react';
import ObjectHistory from './ObjectHistory';

// ── Confidence color helper ──────────────────────────────────────────────────
function confColor(c) {
  if (c >= 0.8) return 'var(--color-emerald)';
  if (c >= 0.6) return 'var(--color-amber)';
  return 'var(--color-rose)';
}

// ── AnimatedObjectCard (Feature 6) ──────────────────────────────────────────
function AnimatedObjectCard({ obj, changeType, onClick }) {
  const conf     = obj.confidence || 0;
  const confPct  = Math.round(conf * 100);
  const cls      = obj.class || obj.class_name || 'Unknown';
  const loc      = obj.location || 'unknown';
  const status   = obj.status || 'present';
  const idShort  = (obj.object_id || '').replace(/_\d+$/, '').replace(/_/g, ' ');

  const stateClass = changeType ? `state-${changeType}` : '';

  const CHANGE_ICONS = { added: '🟢', updated: '🟡', removed: '🔴' };
  const changeIcon = CHANGE_ICONS[changeType] || '';

  return (
    <div
      className={`obj-card ${stateClass}`}
      onClick={() => onClick(obj)}
      style={{ position: 'relative' }}
    >
      {/* Change flash indicator */}
      {changeType && (
        <span style={{
          position: 'absolute', top: 6, right: 8,
          fontSize: '0.65rem', opacity: 0.9
        }}>{changeIcon}</span>
      )}

      {/* Header row */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
        <div>
          <span style={{ fontWeight: 700, fontSize: '0.9rem', color: 'var(--color-text-primary)' }}>
            {cls}
          </span>
          <span style={{
            fontSize: '0.7rem', color: 'var(--color-text-muted)', marginLeft: 6
          }}>
            #{idShort}
          </span>
        </div>
        <span style={{
          fontSize: '0.75rem', fontWeight: 700,
          color: confColor(conf),
          fontFamily: 'JetBrains Mono, monospace',
        }}>
          {confPct}%
        </span>
      </div>

      {/* Location */}
      <div style={{
        fontSize: '0.75rem', color: 'var(--color-text-muted)', marginTop: 3
      }}>
        📌 {loc}
      </div>

      {/* Status + frames */}
      <div style={{
        display: 'flex', justifyContent: 'space-between',
        alignItems: 'center', marginTop: 4
      }}>
        <span className={`badge badge-${status}`}>{status}</span>
        <span style={{ fontSize: '0.65rem', color: 'var(--color-text-muted)' }}>
          F{obj.first_seen}→F{obj.last_seen}
        </span>
      </div>

      {/* Confidence bar */}
      <div className="conf-bar-track">
        <div
          className="conf-bar-fill"
          style={{ width: `${confPct}%`, background: confColor(conf) }}
        />
      </div>
    </div>
  );
}

// ── WorldModelPanel (Feature 4) ──────────────────────────────────────────────
export default function WorldModelPanel({ objects, objectChanges, latestFrame }) {
  const [selectedObj, setSelectedObj]   = useState(null);
  const [showAbsent, setShowAbsent]     = useState(false);
  const [sortKey, setSortKey]           = useState('confidence'); // confidence | name | frame

  const present = objects.filter(o => o.status === 'present');
  const absent  = objects.filter(o => o.status !== 'present');

  const displayed = showAbsent ? [...present, ...absent] : present;

  const sorted = [...displayed].sort((a, b) => {
    if (sortKey === 'confidence') return (b.confidence || 0) - (a.confidence || 0);
    if (sortKey === 'name')       return (a.class || '').localeCompare(b.class || '');
    if (sortKey === 'frame')      return b.last_seen - a.last_seen;
    return 0;
  });

  const onCardClick = useCallback((obj) => setSelectedObj(obj), []);
  const onCloseHistory = useCallback(() => setSelectedObj(null), []);

  return (
    <div className="glass-card p-4 flex flex-col gap-3 h-full">
      {/* Header */}
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
        <div className="section-header" style={{ margin: 0 }}>
          <span className="section-header-icon">🌍</span> World Model
          {latestFrame && (
            <span style={{
              marginLeft: 8, fontSize: '0.7rem', fontWeight: 400,
              color: 'var(--color-primary)', fontFamily: 'JetBrains Mono, monospace'
            }}>
              F#{latestFrame.frame_id}
            </span>
          )}
        </div>
        <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
          <span className="badge badge-present">{present.length} present</span>
          <span className="badge badge-absent">{absent.length} absent</span>
        </div>
      </div>

      {/* Controls */}
      <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
        {/* Sort */}
        <select
          value={sortKey}
          onChange={e => setSortKey(e.target.value)}
          style={{
            background: 'rgba(255,255,255,0.04)',
            border: '1px solid var(--color-border)',
            borderRadius: 'var(--radius-sm)',
            color: 'var(--color-text-secondary)',
            fontSize: '0.75rem',
            padding: '3px 8px',
            cursor: 'pointer',
          }}
        >
          <option value="confidence">Sort: Confidence</option>
          <option value="name">Sort: Name</option>
          <option value="frame">Sort: Last Seen</option>
        </select>

        {/* Show absent toggle */}
        <label style={{
          display: 'flex', alignItems: 'center', gap: 5,
          cursor: 'pointer', fontSize: '0.75rem', color: 'var(--color-text-muted)'
        }}>
          <input
            type="checkbox"
            checked={showAbsent}
            onChange={e => setShowAbsent(e.target.checked)}
            style={{ accentColor: 'var(--color-primary)', cursor: 'pointer' }}
          />
          Show absent
        </label>
      </div>

      {/* Object Cards */}
      <div style={{
        flex: 1, overflowY: 'auto',
        display: 'flex', flexDirection: 'column', gap: 6,
        paddingRight: 2,
      }}>
        {sorted.length === 0 ? (
          <div style={{
            textAlign: 'center', color: 'var(--color-text-muted)',
            padding: '2rem 1rem', fontSize: '0.85rem'
          }}>
            No objects in world model yet.<br />
            <span style={{ fontSize: '0.75rem' }}>Process a video to begin.</span>
          </div>
        ) : (
          sorted.map(obj => (
            <AnimatedObjectCard
              key={obj.object_id}
              obj={obj}
              changeType={objectChanges[obj.object_id]}
              onClick={onCardClick}
            />
          ))
        )}
      </div>

      {/* Object History Modal (Feature 9) */}
      {selectedObj && (
        <ObjectHistory obj={selectedObj} onClose={onCloseHistory} />
      )}
    </div>
  );
}
