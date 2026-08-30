/**
 * Feature 5 — StateTimeline
 *
 * Displays only meaningful state changes (not unchanged objects).
 * Each entry shows frame, change type, and old→new values.
 */

import React from 'react';

const CHANGE_CONFIG = {
  created:             { icon: '🟢', label: 'Added',             color: 'var(--color-emerald)' },
  moved:               { icon: '🟡', label: 'Moved',             color: 'var(--color-amber)'   },
  not_seen:            { icon: '🔴', label: 'Disappeared',       color: 'var(--color-rose)'    },
  attribute_changed:   { icon: '🔵', label: 'Attr Changed',      color: 'var(--color-primary)' },
  relationship_changed:{ icon: '🟣', label: 'Rel Changed',       color: 'var(--color-violet)'  },
};

function TimelineEntry({ entry }) {
  const cfg   = CHANGE_CONFIG[entry.change_type] || { icon: '⚪', label: entry.change_type, color: 'var(--color-text-muted)' };
  const name  = (entry.object_id || '').split('_')[0] || 'Object';
  const nameP = name.charAt(0).toUpperCase() + name.slice(1);

  let detail = '';
  if (entry.change_type === 'moved') {
    detail = `${entry.old_value || '?'} → ${entry.new_value || '?'}`;
  } else if (entry.change_type === 'created') {
    detail = `at ${entry.new_value || 'unknown'}`;
  } else if (entry.change_type === 'attribute_changed') {
    detail = `${entry.field_name}: ${entry.old_value} → ${entry.new_value}`;
  }

  return (
    <div className="timeline-entry animate-in">
      <div className="timeline-dot" style={{ background: cfg.color }} />
      <div style={{
        background: 'rgba(255,255,255,0.02)',
        border: `1px solid rgba(255,255,255,0.06)`,
        borderLeft: `2px solid ${cfg.color}`,
        borderRadius: `0 var(--radius-sm) var(--radius-sm) 0`,
        padding: '0.4rem 0.6rem',
        marginBottom: 4,
      }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <span style={{ fontSize: '0.85rem' }}>{cfg.icon}</span>
            <span style={{
              fontSize: '0.8rem', fontWeight: 600,
              color: 'var(--color-text-primary)'
            }}>
              {nameP}
            </span>
            <span style={{
              fontSize: '0.72rem', color: cfg.color, fontWeight: 500
            }}>
              {cfg.label}
            </span>
          </div>
          <span style={{
            fontSize: '0.68rem',
            color: 'var(--color-primary)',
            fontFamily: 'JetBrains Mono, monospace',
            background: 'rgba(99,102,241,0.1)',
            padding: '1px 6px',
            borderRadius: 999,
          }}>
            F{entry.frame_id}
          </span>
        </div>
        {detail && (
          <div style={{
            fontSize: '0.72rem', color: 'var(--color-text-muted)', marginTop: 2, paddingLeft: 22
          }}>
            {detail}
          </div>
        )}
      </div>
    </div>
  );
}

export default function StateTimeline({ timeline }) {
  const meaningful = timeline.filter(e =>
    e.change_type !== 'not_seen'  // suppress noisy "not seen" events unless we want them
  );

  return (
    <div className="glass-card p-4 flex flex-col gap-3 h-full">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <div className="section-header" style={{ margin: 0 }}>
          <span className="section-header-icon">⏱</span> State Timeline
        </div>
        <span style={{
          fontSize: '0.7rem', color: 'var(--color-text-muted)',
          fontFamily: 'JetBrains Mono, monospace'
        }}>
          {timeline.length} events
        </span>
      </div>

      {/* Legend */}
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
        {Object.entries(CHANGE_CONFIG).slice(0,3).map(([k, v]) => (
          <span key={k} style={{
            fontSize: '0.65rem', color: v.color,
            background: `${v.color}18`,
            border: `1px solid ${v.color}40`,
            borderRadius: 999, padding: '1px 8px',
          }}>
            {v.icon} {v.label}
          </span>
        ))}
      </div>

      {/* Entries */}
      <div style={{ flex: 1, overflowY: 'auto', paddingRight: 2 }}>
        {meaningful.length === 0 ? (
          <div style={{
            textAlign: 'center', color: 'var(--color-text-muted)',
            padding: '2rem 1rem', fontSize: '0.82rem'
          }}>
            No state changes yet.<br />
            <span style={{ fontSize: '0.72rem' }}>Changes appear here as frames are processed.</span>
          </div>
        ) : (
          meaningful.map((entry, i) => (
            <TimelineEntry key={entry.history_id || i} entry={entry} />
          ))
        )}
      </div>
    </div>
  );
}
