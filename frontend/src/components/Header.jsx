/**
 * Header — Top navigation bar with connection status
 */

import React from 'react';

export default function Header({ connected, latestFrame, stats }) {
  return (
    <header style={{
      background: 'linear-gradient(135deg, rgba(17,24,39,0.9) 0%, rgba(12,16,32,0.95) 100%)',
      borderBottom: '1px solid rgba(99,102,241,0.2)',
      backdropFilter: 'blur(20px)',
      padding: '0 1.5rem',
      height: 64,
      display: 'flex',
      alignItems: 'center',
      justifyContent: 'space-between',
      position: 'sticky',
      top: 0,
      zIndex: 100,
      boxShadow: '0 4px 30px rgba(0,0,0,0.5)',
    }}>
      {/* Left: Branding */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 16 }}>
        <div style={{
          width: 38, height: 38, borderRadius: 10,
          background: 'linear-gradient(135deg, #6366f1 0%, #22d3ee 100%)',
          display: 'flex', alignItems: 'center', justifyContent: 'center',
          fontSize: 20, boxShadow: '0 0 16px rgba(99,102,241,0.5)',
        }}>
          🌍
        </div>
        <div>
          <div style={{
            fontSize: '1rem', fontWeight: 800, letterSpacing: '-0.01em',
            background: 'linear-gradient(90deg, #f1f5f9 0%, #94a3b8 100%)',
            WebkitBackgroundClip: 'text',
            WebkitTextFillColor: 'transparent',
            backgroundClip: 'text',
          }}>
            Vision World Model
          </div>
          <div style={{ fontSize: '0.68rem', color: 'rgba(148,163,184,0.7)', letterSpacing: '0.08em' }}>
            HACKTRONIX 2.0 · TRACK 2 · PERSISTENT SCENE UNDERSTANDING
          </div>
        </div>
      </div>

      {/* Center: Stats pill */}
      <div style={{
        display: 'flex', gap: 12, alignItems: 'center',
        background: 'rgba(255,255,255,0.03)',
        border: '1px solid rgba(255,255,255,0.06)',
        borderRadius: 999, padding: '6px 16px',
      }}>
        {[
          { label: 'Frames', value: stats?.framesProcessed || 0, color: 'var(--color-primary)' },
          { label: 'Objects', value: stats?.totalObjects || 0,   color: 'var(--color-emerald)' },
          { label: 'Avg ms', value: `${stats?.avgProcessingMs || 0}ms`, color: 'var(--color-amber)' },
        ].map((m, i) => (
          <React.Fragment key={m.label}>
            {i > 0 && <span style={{ color: 'rgba(255,255,255,0.1)' }}>│</span>}
            <div style={{ textAlign: 'center' }}>
              <div style={{
                fontFamily: 'JetBrains Mono, monospace',
                fontSize: '0.9rem', fontWeight: 700, color: m.color
              }}>{m.value}</div>
              <div style={{ fontSize: '0.6rem', color: 'rgba(148,163,184,0.6)', letterSpacing: '0.06em' }}>
                {m.label}
              </div>
            </div>
          </React.Fragment>
        ))}
      </div>

      {/* Right: Connection + frame indicator */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
        {latestFrame && (
          <div style={{
            fontFamily: 'JetBrains Mono, monospace',
            fontSize: '0.8rem',
            color: 'var(--color-primary)',
            background: 'rgba(99,102,241,0.1)',
            border: '1px solid rgba(99,102,241,0.25)',
            borderRadius: 'var(--radius-sm)',
            padding: '4px 12px',
          }}>
            F#{latestFrame.frame_id}
          </div>
        )}
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: '0.78rem' }}>
          <span className={`connection-dot ${connected ? 'connected' : 'disconnected'}`} />
          <span style={{ color: connected ? 'var(--color-emerald)' : 'var(--color-rose)' }}>
            {connected ? 'Live' : 'Offline'}
          </span>
        </div>
      </div>
    </header>
  );
}
