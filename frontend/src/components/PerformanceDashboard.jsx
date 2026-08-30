/**
 * Feature 11 — PerformanceDashboard
 *
 * Live performance metrics: FPS, avg processing time, inference, DB update, totals.
 */

import React, { useState, useEffect } from 'react';
import { getStats } from '../api/client';

function MetricGauge({ value, max, color, label, unit = '' }) {
  const pct = Math.min(100, (value / max) * 100);
  return (
    <div style={{ textAlign: 'center' }}>
      <div style={{
        width: 60, height: 60, position: 'relative',
        margin: '0 auto 6px',
      }}>
        <svg viewBox="0 0 36 36" style={{ width: '100%', height: '100%', transform: 'rotate(-90deg)' }}>
          <circle cx="18" cy="18" r="15.9" fill="none" stroke="rgba(255,255,255,0.05)" strokeWidth="3.5" />
          <circle
            cx="18" cy="18" r="15.9"
            fill="none"
            stroke={color}
            strokeWidth="3.5"
            strokeDasharray={`${pct} ${100 - pct}`}
            strokeLinecap="round"
            style={{ filter: `drop-shadow(0 0 4px ${color}80)` }}
          />
        </svg>
        <div style={{
          position: 'absolute', inset: 0,
          display: 'flex', alignItems: 'center', justifyContent: 'center',
          fontSize: '0.72rem', fontWeight: 700, fontFamily: 'JetBrains Mono, monospace',
          color,
        }}>
          {value}{unit}
        </div>
      </div>
      <div className="metric-label">{label}</div>
    </div>
  );
}

export default function PerformanceDashboard({ stats, latestFrame }) {
  const [dbStats, setDbStats] = useState(null);

  useEffect(() => {
    getStats()
      .then(setDbStats)
      .catch(() => {});
  }, [latestFrame?.frame_id]);

  const avgMs  = stats.avgProcessingMs || 0;
  const lastMs = stats.lastProcessingMs || 0;
  const frames = dbStats?.frames_processed || stats.framesProcessed || 0;
  const total  = dbStats?.total_objects    || stats.totalObjects || 0;
  const present= dbStats?.present_objects  || 0;

  // Estimate fps from avg processing time
  const estFps = avgMs > 0 ? Math.min(99, Math.round(1000 / avgMs)) : 0;

  const rows = [
    { label: 'Frames Processed', value: frames,  unit: '',    color: 'var(--color-primary)', icon: '🎞' },
    { label: 'Avg Processing',   value: avgMs,   unit: 'ms',  color: 'var(--color-cyan)',    icon: '⏱' },
    { label: 'Last Frame',       value: lastMs,  unit: 'ms',  color: 'var(--color-amber)',   icon: '⚡' },
    { label: 'Total Objects',    value: total,   unit: '',    color: 'var(--color-emerald)', icon: '📦' },
    { label: 'Present Objects',  value: present, unit: '',    color: 'var(--color-violet)',  icon: '✅' },
    { label: 'Changes Logged',   value: dbStats?.total_changes || 0, unit: '', color: 'var(--color-rose)', icon: '📝' },
  ];

  return (
    <div className="glass-card p-4 flex flex-col gap-3 h-full">
      <div className="section-header">
        <span className="section-header-icon">📊</span> Performance Dashboard
      </div>

      {/* FPS Gauges */}
      <div style={{ display: 'flex', justifyContent: 'space-around', padding: '4px 0' }}>
        <MetricGauge value={estFps}         max={10}   color="var(--color-cyan)"    label="Est. FPS"    />
        <MetricGauge value={Math.round(avgMs/1000*10)/10} max={30} color="var(--color-amber)"  label="Avg (s)" unit="s" />
        <MetricGauge value={Math.round(dbStats?.avg_processing_ms || 0)} max={5000} color="var(--color-primary)" label="DB Avg (ms)" unit="" />
      </div>

      {/* Metric rows */}
      <div style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: 6 }}>
        {rows.map(r => (
          <div key={r.label} style={{
            display: 'flex', alignItems: 'center', justifyContent: 'space-between',
            background: 'rgba(255,255,255,0.02)',
            border: '1px solid var(--color-border)',
            borderRadius: 'var(--radius-sm)',
            padding: '0.4rem 0.75rem',
          }}>
            <span style={{ fontSize: '0.78rem', color: 'var(--color-text-secondary)' }}>
              {r.icon} {r.label}
            </span>
            <span style={{
              fontFamily: 'JetBrains Mono, monospace',
              fontSize: '0.88rem', fontWeight: 700,
              color: r.color,
            }}>
              {r.value}{r.unit}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}
