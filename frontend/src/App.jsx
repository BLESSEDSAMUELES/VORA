/**
 * App.jsx — Main Layout Assembly
 *
 * Assembles all 12 feature panels into the specified grid layout:
 *
 * ┌─────────────────────────────────────────────────┐
 * │  HEADER                                          │
 * ├──────────────────────┬──────────────────────────┤
 * │  VideoStream         │  SceneSummaryPanel        │
 * ├──────────────────────┼──────────────────────────┤
 * │  WorldModelPanel     │  WorldModelJSON            │
 * ├──────────────────────┼──────────────────────────┤
 * │  StateTimeline       │  PerformanceDashboard     │
 * ├──────────────────────┼──────────────────────────┤
 * │  QueryPanel          │  PipelineVisualizer       │
 * ├─────────────────────────────────────────────────┤
 * │  WorldGraph (full width)                         │
 * └─────────────────────────────────────────────────┘
 */

import React, { useState } from 'react';
import { useWorldModel } from './hooks/useWorldModel';
import { useFramePlayback } from './hooks/useFramePlayback';

import Header              from './components/Header';
import VideoStream         from './components/VideoStream';
import SceneSummaryPanel   from './components/SceneSummaryPanel';
import WorldModelPanel     from './components/WorldModelPanel';
import WorldModelJSON      from './components/WorldModelJSON';
import StateTimeline       from './components/StateTimeline';
import PerformanceDashboard from './components/PerformanceDashboard';
import QueryPanel          from './components/QueryPanel';
import PipelineVisualizer  from './components/PipelineVisualizer';
import WorldGraph          from './components/WorldGraph';

const GRID_2 = {
  display: 'grid',
  gridTemplateColumns: '1fr 1fr',
  gap: 16,
};

export default function App() {
  const [activeTab, setActiveTab] = useState('dashboard');
  const {
    connected,
    latestFrame,
    objects,
    relationships,
    timeline,
    pipelineStage,
    stats,
    objectChanges,
  } = useWorldModel();

  const pb = useFramePlayback();
  const activeFrame = pb.currentFrame || latestFrame;

  const tabStyle = (tabId) => ({
    padding: '0.75rem 1rem',
    cursor: 'pointer',
    borderBottom: activeTab === tabId ? '2px solid var(--color-primary)' : '2px solid transparent',
    color: activeTab === tabId ? 'var(--color-primary)' : 'var(--color-text-secondary)',
    fontWeight: activeTab === tabId ? 700 : 500,
    transition: 'all 0.2s',
    textTransform: 'uppercase',
    letterSpacing: '0.05em',
    fontSize: '0.85rem'
  });

  return (
    <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>
      {/* ── Header ── */}
      <Header
        connected={connected}
        latestFrame={latestFrame}
        stats={stats}
      />

      {/* ── Tab Navigation ── */}
      <div style={{ 
        display: 'flex', 
        gap: '1.5rem', 
        padding: '0 1.5rem', 
        borderBottom: '1px solid var(--color-border)',
        background: 'rgba(12,16,32,0.95)',
        position: 'sticky',
        top: 64,
        zIndex: 90,
        backdropFilter: 'blur(10px)'
      }}>
        <div style={tabStyle('dashboard')} onClick={() => setActiveTab('dashboard')}>
          Dashboard
        </div>
        <div style={tabStyle('world_model')} onClick={() => setActiveTab('world_model')}>
          World Model
        </div>
        <div style={tabStyle('analytics')} onClick={() => setActiveTab('analytics')}>
          Query & Analytics
        </div>
      </div>

      {/* ── Main Content ── */}
      <main style={{
        flex: 1,
        padding: '1.5rem 1.5rem 2rem',
        display: 'flex',
        flexDirection: 'column',
        gap: 16,
        maxWidth: 1600,
        width: '100%',
        margin: '0 auto',
        boxSizing: 'border-box',
      }}>

        {activeTab === 'dashboard' && (
          <>
            <div style={GRID_2}>
              <VideoStream
                latestFrame={latestFrame}
                objects={objects}
                pb={pb}
                activeFrame={activeFrame}
              />
              <SceneSummaryPanel
                latestFrame={activeFrame}
                objects={objects}
                relationships={relationships}
              />
            </div>
            <div style={GRID_2}>
              <div style={{ minHeight: 300 }}>
                <StateTimeline timeline={timeline} />
              </div>
              <div style={{ minHeight: 300 }}>
                <PerformanceDashboard
                  stats={stats}
                  latestFrame={latestFrame}
                />
              </div>
            </div>
          </>
        )}

        {activeTab === 'world_model' && (
          <div style={{ ...GRID_2, alignItems: 'stretch', flex: 1 }}>
            <div style={{ minHeight: 600 }}>
              <WorldModelPanel
                objects={objects}
                objectChanges={objectChanges}
                latestFrame={latestFrame}
              />
            </div>
            <div style={{ minHeight: 600 }}>
              <WorldModelJSON latestFrame={latestFrame} />
            </div>
          </div>
        )}

        {activeTab === 'analytics' && (
          <>
            <div style={{ ...GRID_2, alignItems: 'stretch' }}>
              <QueryPanel />
              <PipelineVisualizer pipelineStage={pipelineStage} />
            </div>
            <WorldGraph
              objects={objects}
              relationships={relationships}
            />
          </>
        )}

      </main>

      {/* ── Footer ── */}
      <footer style={{
        textAlign: 'center',
        padding: '0.75rem',
        fontSize: '0.68rem',
        color: 'rgba(148,163,184,0.4)',
        borderTop: '1px solid rgba(255,255,255,0.04)',
      }}>
        HackTronix 2.0 · Track 2 · Vision World Model · Moondream2 + Gemma2 · SQLite
      </footer>
    </div>
  );
}
