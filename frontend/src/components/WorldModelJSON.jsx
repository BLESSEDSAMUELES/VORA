/**
 * Feature 8 — WorldModelJSON (fixed)
 *
 * Pretty-formatted, collapsible JSON viewer for the current world model.
 * Auto-refreshes on every SSE frame_processed event.
 *
 * Fix: react-json-view-lite's style prop expects CSS class name strings,
 * not inline style objects. Removed invalid style prop; use the default
 * dark-compatible rendering with our custom CSS overrides in index.css.
 */

import React, { useState, useEffect, useCallback } from 'react';
import { JsonView, allExpanded, collapseAllNested } from 'react-json-view-lite';
import 'react-json-view-lite/dist/index.css';
import { getModelJson } from '../api/client';

export default function WorldModelJSON({ latestFrame }) {
  const [data, setData]             = useState(null);
  const [loading, setLoading]       = useState(false);
  const [error, setError]           = useState(null);
  const [expanded, setExpanded]     = useState(false);
  const [lastUpdated, setLastUpdated] = useState(null);

  const refresh = useCallback(() => {
    setLoading(true);
    setError(null);
    getModelJson()
      .then(d  => { setData(d); setLastUpdated(new Date()); setLoading(false); })
      .catch(e => { setError(e.message); setLoading(false); });
  }, []);

  // Auto-refresh when a new frame arrives
  useEffect(() => {
    if (latestFrame?.frame_id != null) refresh();
  }, [latestFrame?.frame_id, refresh]);

  // Initial load
  useEffect(() => { refresh(); }, [refresh]);

  const frameId = data?.frame_id ?? '—';

  return (
    <div className="glass-card p-4 flex flex-col gap-3 h-full">
      {/* Header */}
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
        <div className="section-header" style={{ margin: 0 }}>
          <span className="section-header-icon">📄</span> World Model JSON
          {frameId !== '—' && (
            <span style={{
              marginLeft: 8, fontSize: '0.68rem', fontWeight: 400,
              color: 'var(--color-primary)', fontFamily: 'JetBrains Mono, monospace',
            }}>
              F#{frameId}
            </span>
          )}
        </div>
        <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
          {lastUpdated && (
            <span style={{ fontSize: '0.68rem', color: 'var(--color-text-muted)' }}>
              {lastUpdated.toLocaleTimeString()}
            </span>
          )}
          <button
            onClick={refresh}
            disabled={loading}
            style={{
              background: 'rgba(255,255,255,0.05)',
              border: '1px solid var(--color-border)',
              borderRadius: 'var(--radius-sm)',
              color: 'var(--color-text-secondary)',
              cursor: loading ? 'default' : 'pointer',
              padding: '3px 10px', fontSize: '0.75rem',
            }}
          >
            ⟳ Refresh
          </button>
        </div>
      </div>

      {/* Summary pills */}
      {data?.summary && (
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          {Object.entries(data.summary).map(([k, v]) => (
            <span key={k} style={{
              background: 'rgba(255,255,255,0.04)',
              border: '1px solid var(--color-border)',
              borderRadius: 999, padding: '2px 10px',
              fontSize: '0.7rem', color: 'var(--color-text-secondary)',
            }}>
              {k.replace(/_/g, ' ')}: <strong style={{ color: 'var(--color-cyan)' }}>{v}</strong>
            </span>
          ))}
        </div>
      )}

      {/* Expand / Collapse controls */}
      <div style={{ display: 'flex', gap: 6 }}>
        <button
          onClick={() => setExpanded(true)}
          style={{
            background: 'rgba(99,102,241,0.08)',
            border: '1px solid rgba(99,102,241,0.2)',
            borderRadius: 'var(--radius-sm)',
            color: 'var(--color-primary)',
            cursor: 'pointer', padding: '3px 10px', fontSize: '0.72rem',
          }}
        >
          ↕ Expand All
        </button>
        <button
          onClick={() => setExpanded(false)}
          style={{
            background: 'rgba(255,255,255,0.04)',
            border: '1px solid var(--color-border)',
            borderRadius: 'var(--radius-sm)',
            color: 'var(--color-text-muted)',
            cursor: 'pointer', padding: '3px 10px', fontSize: '0.72rem',
          }}
        >
          ↕ Collapse All
        </button>
      </div>

      {/* JSON viewer */}
      <div style={{
        flex: 1, overflowY: 'auto',
        background: 'rgba(0,0,0,0.35)',
        borderRadius: 'var(--radius-md)',
        border: '1px solid var(--color-border)',
        padding: '0.75rem',
      }}>
        {error && (
          <div style={{ color: 'var(--color-rose)', fontSize: '0.82rem', padding: '0.5rem' }}>
            ⚠ {error}
          </div>
        )}
        {loading && !data && (
          <div style={{ color: 'var(--color-text-muted)', fontSize: '0.82rem', padding: '0.5rem' }}>
            Loading…
          </div>
        )}
        {data && (
          <JsonView
            data={data}
            shouldExpandNode={expanded ? allExpanded : collapseAllNested}
          />
        )}
      </div>
    </div>
  );
}
