/**
 * Feature 9 — ObjectHistory
 *
 * Modal that opens when user clicks an object card.
 * Fetches and displays full history for that object from /api/history/object/{id}
 */

import React, { useState, useEffect } from 'react';
import { getObjectHistory } from '../api/client';

const CHANGE_ICONS = {
  created:             '🟢',
  moved:               '🟡',
  not_seen:            '🔴',
  attribute_changed:   '🔵',
  relationship_changed:'🟣',
};

export default function ObjectHistory({ obj, onClose }) {
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError]     = useState(null);

  useEffect(() => {
    if (!obj?.object_id) return;
    setLoading(true);
    setError(null);
    getObjectHistory(obj.object_id)
      .then(data => { setHistory(data.history || []); setLoading(false); })
      .catch(e  => { setError(e.message); setLoading(false); });
  }, [obj?.object_id]);

  const cls      = obj.class || obj.class_name || 'Object';
  const confPct  = Math.round((obj.confidence || 0) * 100);
  const location = obj.location || '—';

  // Unique frames seen
  const frames = [...new Set(history.map(h => h.frame_id))].sort((a,b) => a-b);

  // Confidence history from observations (approximate from history entries)
  const locationHistory = history
    .filter(h => h.change_type === 'moved')
    .map(h => ({ frame: h.frame_id, from: h.old_value, to: h.new_value }));

  return (
    <div
      onClick={e => { if (e.target === e.currentTarget) onClose(); }}
      style={{
        position: 'fixed', inset: 0,
        background: 'rgba(0,0,0,0.7)',
        backdropFilter: 'blur(8px)',
        display: 'flex', alignItems: 'center', justifyContent: 'center',
        zIndex: 1000, padding: 24,
      }}
    >
      <div className="glass-card" style={{
        width: '100%', maxWidth: 480,
        maxHeight: '80vh', display: 'flex', flexDirection: 'column',
        padding: '1.5rem', gap: '1rem',
        animation: 'fadeInUp 0.25s ease-out',
      }}>
        {/* Modal header */}
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
          <div>
            <div style={{ fontSize: '1.1rem', fontWeight: 700, color: 'var(--color-text-primary)' }}>
              {cls}
            </div>
            <div style={{ fontSize: '0.72rem', color: 'var(--color-text-muted)', marginTop: 2 }}>
              {obj.object_id}
            </div>
          </div>
          <button
            onClick={onClose}
            style={{
              background: 'rgba(255,255,255,0.06)',
              border: '1px solid var(--color-border)',
              borderRadius: 'var(--radius-sm)',
              color: 'var(--color-text-secondary)',
              cursor: 'pointer',
              padding: '4px 10px',
              fontSize: '0.8rem',
            }}
          >✕ Close</button>
        </div>

        {/* Key facts */}
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
          {[
            { label: 'Frames Appeared', value: `F${obj.first_seen} to F${obj.last_seen}` },
            { label: 'Confidence', value: `${confPct}%` },
          ].map(m => (
            <div key={m.label} className="metric-card">
              <div className="metric-value" style={{ fontSize: '1rem' }}>{m.value}</div>
              <div className="metric-label">{m.label}</div>
            </div>
          ))}
        </div>

        {/* Location */}
        <div style={{
          background: 'rgba(255,255,255,0.03)',
          border: '1px solid var(--color-border)',
          borderRadius: 'var(--radius-sm)',
          padding: '0.5rem 0.75rem',
          fontSize: '0.82rem',
        }}>
          <span style={{ color: 'var(--color-text-muted)' }}>Current Location: </span>
          <span style={{ color: 'var(--color-cyan)', fontWeight: 600 }}>{location}</span>
          {obj.status !== 'present' && (
            <span className="badge badge-absent" style={{ marginLeft: 8 }}>{obj.status}</span>
          )}
        </div>

        {/* Timeline */}
        <div style={{ flex: 1, overflowY: 'auto' }}>
          <div className="section-header">⏱ Change Timeline ({history.length})</div>

          {loading && (
            <div style={{ color: 'var(--color-text-muted)', fontSize: '0.82rem', padding: '1rem 0' }}>
              Loading history…
            </div>
          )}
          {error && (
            <div style={{ color: 'var(--color-rose)', fontSize: '0.82rem' }}>{error}</div>
          )}

          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            {history.map((entry, i) => {
              const icon   = CHANGE_ICONS[entry.change_type] || '⚪';
              const change = entry.change_type;
              let desc = change;
              if (change === 'moved')             desc = `${entry.old_value} → ${entry.new_value}`;
              if (change === 'created')           desc = `Appeared at ${entry.new_value}`;
              if (change === 'not_seen')          desc = 'Not seen this frame';
              if (change === 'attribute_changed') desc = `${entry.field_name}: ${entry.old_value} → ${entry.new_value}`;

              return (
                <div key={entry.history_id || i} className="timeline-entry">
                  <div className="timeline-dot" style={{
                    background: change === 'created'  ? 'var(--color-emerald)'
                              : change === 'moved'    ? 'var(--color-amber)'
                              : change === 'not_seen' ? 'var(--color-rose)'
                              : 'var(--color-primary)',
                  }} />
                  <div style={{
                    background: 'rgba(255,255,255,0.03)',
                    border: '1px solid var(--color-border)',
                    borderRadius: 'var(--radius-sm)',
                    padding: '0.4rem 0.6rem',
                    fontSize: '0.75rem',
                  }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 2 }}>
                      <span>{icon} {change.replace(/_/g, ' ')}</span>
                      <span style={{ color: 'var(--color-primary)', fontFamily: 'JetBrains Mono, monospace' }}>
                        F{entry.frame_id}
                      </span>
                    </div>
                    <div style={{ color: 'var(--color-text-secondary)' }}>{desc}</div>
                  </div>
                </div>
              );
            })}

            {!loading && history.length === 0 && (
              <div style={{ color: 'var(--color-text-muted)', fontSize: '0.8rem' }}>
                No history recorded for this object.
              </div>
            )}
          </div>

          {/* Movement history summary */}
          {locationHistory.length > 0 && (
            <div style={{ marginTop: 12 }}>
              <div className="section-header">📍 Movement History</div>
              {locationHistory.map((m, i) => (
                <div key={i} style={{
                  fontSize: '0.75rem', color: 'var(--color-text-secondary)',
                  display: 'flex', gap: 6, alignItems: 'center', marginBottom: 4
                }}>
                  <span style={{ color: 'var(--color-primary)', fontFamily: 'monospace' }}>F{m.frame}</span>
                  <span style={{ color: 'var(--color-text-muted)' }}>{m.from}</span>
                  <span>→</span>
                  <span style={{ color: 'var(--color-cyan)' }}>{m.to}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
