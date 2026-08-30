/**
 * Feature 3 — SceneSummaryPanel
 *
 * Shows current room, detected objects, relationships, and metadata
 * for the most recently processed frame.
 */

import React from 'react';

export default function SceneSummaryPanel({ latestFrame, objects, relationships }) {
  const present = objects.filter(o => o.status === 'present');
  const room    = latestFrame?.room || '—';
  const frameId = latestFrame?.frame_id || '—';
  const ts      = latestFrame?.timestamp_s?.toFixed(1) ?? '—';
  const procMs  = latestFrame?.processing_time_ms?.toFixed(0) ?? '—';

  // Group objects by class
  const classCounts = {};
  present.forEach(o => {
    const cls = o.class || o.class_name || 'Unknown';
    classCounts[cls] = (classCounts[cls] || 0) + 1;
  });

  // Average confidence
  const avgConf = present.length
    ? Math.round(present.reduce((s, o) => s + (o.confidence || 0), 0) / present.length * 100)
    : 0;

  return (
    <div className="glass-card p-4 flex flex-col gap-3 h-full">
      <div className="section-header">
        <span className="section-header-icon">🎬</span> Live Scene Summary
      </div>

      {/* Frame ID banner */}
      <div style={{
        background: 'rgba(99,102,241,0.1)',
        border: '1px solid rgba(99,102,241,0.3)',
        borderRadius: 'var(--radius-md)',
        padding: '0.5rem 0.75rem',
        display: 'flex',
        justifyContent: 'space-between',
        alignItems: 'center',
      }}>
        <span style={{ fontSize: '1.1rem', fontWeight: 700, color: 'var(--color-primary)' }}>
          Frame {frameId}
        </span>
        <span style={{ fontSize: '0.72rem', color: 'var(--color-text-muted)' }}>
          t={ts}s · {procMs}ms
        </span>
      </div>

      {/* Room */}
      <div>
        <div style={{ fontSize: '0.72rem', color: 'var(--color-text-muted)', marginBottom: 4 }}>
          CURRENT ROOM
        </div>
        <div style={{
          display: 'flex', alignItems: 'center', gap: 8,
          fontSize: '0.95rem', fontWeight: 600
        }}>
          <span>🏠</span>
          <span style={{ color: 'var(--color-cyan)' }}>{room}</span>
        </div>
      </div>

      {/* Detected Objects */}
      <div>
        <div style={{
          fontSize: '0.72rem', color: 'var(--color-text-muted)', marginBottom: 6
        }}>
          DETECTED OBJECTS ({present.length})
        </div>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5 }}>
          {Object.entries(classCounts).map(([cls, count]) => (
            <span key={cls} style={{
              background: 'rgba(99,102,241,0.12)',
              border: '1px solid rgba(99,102,241,0.25)',
              borderRadius: 999,
              padding: '2px 10px',
              fontSize: '0.75rem',
              color: 'var(--color-primary)',
              fontWeight: 500,
            }}>
              {cls}{count > 1 ? ` ×${count}` : ''}
            </span>
          ))}
          {present.length === 0 && (
            <span style={{ color: 'var(--color-text-muted)', fontSize: '0.8rem' }}>
              No objects detected
            </span>
          )}
        </div>
      </div>

      {/* Relationships */}
      <div style={{ flex: 1, minHeight: 0 }}>
        <div style={{
          fontSize: '0.72rem', color: 'var(--color-text-muted)', marginBottom: 6
        }}>
          RELATIONSHIPS ({relationships.length})
        </div>
        <div style={{
          maxHeight: 140, overflowY: 'auto',
          display: 'flex', flexDirection: 'column', gap: 4
        }}>
          {relationships.slice(0, 10).map((rel, i) => {
            const subj = rel.subject_label || rel.subject_class || rel.subject_id?.split('_')[0] || '?';
            const obj  = rel.object_label  || rel.object_class  || rel.object_id?.split('_')[0]  || '?';
            return (
              <div key={rel.rel_id || i} style={{
                fontSize: '0.78rem',
                color: 'var(--color-text-secondary)',
                display: 'flex', gap: 6, alignItems: 'center'
              }}>
                <span style={{ color: 'var(--color-emerald)', fontWeight: 600 }}>{subj}</span>
                <span style={{ color: 'var(--color-text-muted)' }}>{rel.predicate}</span>
                <span style={{ color: 'var(--color-cyan)', fontWeight: 600 }}>{obj}</span>
              </div>
            );
          })}
          {relationships.length === 0 && (
            <span style={{ color: 'var(--color-text-muted)', fontSize: '0.78rem' }}>
              No relationships yet
            </span>
          )}
        </div>
      </div>

      {/* Stats row */}
      <div style={{
        display: 'grid', gridTemplateColumns: '1fr 1fr 1fr',
        gap: 8, marginTop: 4,
      }}>
        {[
          { label: 'Total',   value: present.length },
          { label: 'Rels',    value: relationships.length },
          { label: 'Avg Conf',value: `${avgConf}%` },
        ].map(m => (
          <div key={m.label} className="metric-card">
            <div className="metric-value" style={{ fontSize: '1.1rem' }}>{m.value}</div>
            <div className="metric-label">{m.label}</div>
          </div>
        ))}
      </div>
    </div>
  );
}
