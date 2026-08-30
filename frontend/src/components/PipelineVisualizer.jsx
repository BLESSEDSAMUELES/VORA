/**
 * Feature 12 — PipelineVisualizer
 *
 * Shows the 7-stage processing pipeline.
 * Highlights the currently active stage via SSE pipeline_stage events.
 */

import React from 'react';

const STAGES = [
  { id: 'frame',       label: 'Frame Input',       icon: '🎥', desc: 'Video frame extracted' },
  { id: 'vision',      label: 'Vision Model',       icon: '👁',  desc: 'Moondream2 VLM analysis' },
  { id: 'parser',      label: 'Scene Parser',       icon: '🔍', desc: 'VLM text → SceneFrame' },
  { id: 'reconciler',  label: 'State Reconciliation',icon: '⚖', desc: 'IoU matching + delta' },
  { id: 'belief',      label: 'Belief Manager',     icon: '🧠', desc: 'Confidence scoring' },
  { id: 'updater',     label: 'World Model Updater',icon: '✏️', desc: 'Atomic DB write' },
  { id: 'db',          label: 'SQLite Database',    icon: '🗄',  desc: 'Persistent world state' },
  { id: 'query',       label: 'Query Engine',       icon: '💬', desc: 'NL query answering' },
];

const STAGE_ORDER = STAGES.map(s => s.id);

function getStageStatus(stageId, activeStage) {
  if (activeStage === 'idle') return 'idle';
  const activeIdx = STAGE_ORDER.indexOf(activeStage);
  const thisIdx   = STAGE_ORDER.indexOf(stageId);
  if (thisIdx < activeIdx)  return 'done';
  if (thisIdx === activeIdx) return 'active';
  return 'idle';
}

export default function PipelineVisualizer({ pipelineStage }) {
  return (
    <div className="glass-card p-4 flex flex-col gap-2">
      <div className="section-header">
        <span className="section-header-icon">⚙️</span> Processing Pipeline
        {pipelineStage !== 'idle' && (
          <span style={{
            marginLeft: 8, fontSize: '0.68rem',
            color: 'var(--color-cyan)',
            fontFamily: 'JetBrains Mono, monospace',
            animation: 'pulse-dot 1s infinite',
          }}>
            ● LIVE
          </span>
        )}
      </div>

      <div style={{
        display: 'flex', flexDirection: 'column', gap: 2
      }}>
        {STAGES.map((stage, i) => {
          const status = getStageStatus(stage.id, pipelineStage);
          return (
            <React.Fragment key={stage.id}>
              <div className={`pipeline-stage ${status}`}>
                <span style={{ fontSize: '1rem' }}>{stage.icon}</span>
                <div style={{ flex: 1 }}>
                  <div style={{ fontWeight: 600, fontSize: '0.75rem' }}>
                    {stage.label}
                  </div>
                  <div style={{ fontSize: '0.65rem', opacity: 0.7, marginTop: 1 }}>
                    {stage.desc}
                  </div>
                </div>
                {status === 'active' && (
                  <span style={{
                    fontSize: '0.65rem',
                    color: 'var(--color-primary)',
                    background: 'rgba(99,102,241,0.15)',
                    padding: '2px 8px',
                    borderRadius: 999,
                    animation: 'pulse-dot 1s infinite',
                  }}>
                    ACTIVE
                  </span>
                )}
                {status === 'done' && (
                  <span style={{ color: 'var(--color-emerald)', fontSize: '0.8rem' }}>✓</span>
                )}
              </div>

              {/* Connector line between stages */}
              {i < STAGES.length - 1 && (
                <div className="pipeline-connector" />
              )}
            </React.Fragment>
          );
        })}
      </div>
    </div>
  );
}
