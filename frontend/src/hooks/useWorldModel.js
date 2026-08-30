/**
 * hooks/useWorldModel.js — Central world model state
 *
 * Subscribes to SSE events and maintains:
 * - Latest frame metadata
 * - All objects (with prev-state for animation)
 * - Active relationships
 * - Change timeline
 * - Performance metrics
 * - Active pipeline stage
 */

import { useState, useCallback, useRef } from 'react';
import { useSSE } from './useSSE';

const SSE_URL = '/api/stream/events';

export function useWorldModel() {
  // ── Core State ────────────────────────────────────────────────────────────
  const [latestFrame, setLatestFrame]       = useState(null);
  const [objects, setObjects]               = useState([]);
  const [relationships, setRelationships]   = useState([]);
  const [timeline, setTimeline]             = useState([]);   // last 50 change events
  const [pipelineStage, setPipelineStage]   = useState('idle');
  const [stats, setStats]                   = useState({
    framesProcessed: 0,
    totalObjects: 0,
    avgProcessingMs: 0,
    lastProcessingMs: 0,
    fps: 0,
  });

  // Track previous object states for animation class assignment
  const prevObjectsRef = useRef({});   // object_id → { status, location }
  const [objectChanges, setObjectChanges] = useState({}); // object_id → 'added'|'updated'|'removed'
  const changeTimers = useRef({});

  // ── Helpers ───────────────────────────────────────────────────────────────

  const flashObject = useCallback((objectId, changeType) => {
    setObjectChanges(prev => ({ ...prev, [objectId]: changeType }));
    clearTimeout(changeTimers.current[objectId]);
    changeTimers.current[objectId] = setTimeout(() => {
      setObjectChanges(prev => {
        const next = { ...prev };
        delete next[objectId];
        return next;
      });
    }, 1800);
  }, []);

  // ── SSE Event Handlers ────────────────────────────────────────────────────

  const onFrameProcessed = useCallback((data) => {
    setLatestFrame(data);
    setStats(prev => {
      const total = prev.framesProcessed + 1;
      const avgMs = prev.avgProcessingMs
        ? (prev.avgProcessingMs * (total - 1) + (data.processing_time_ms || 0)) / total
        : (data.processing_time_ms || 0);
      return {
        framesProcessed:   total,
        totalObjects:      data.object_count,
        avgProcessingMs:   Math.round(avgMs),
        lastProcessingMs:  Math.round(data.processing_time_ms || 0),
        fps: prev.fps,
      };
    });
  }, []);

  const onWorldUpdated = useCallback((data) => {
    const prev = prevObjectsRef.current;

    // Detect per-object changes for animations
    const nextMap = {};
    (data.objects || []).forEach(obj => {
      const pid = obj.object_id || obj.object_id;
      nextMap[pid] = obj;
      const prevObj = prev[pid];
      if (!prevObj) {
        flashObject(pid, 'added');
      } else if (
        prevObj.status !== obj.status ||
        prevObj.location !== obj.location ||
        Math.abs((prevObj.confidence || 0) - (obj.confidence || 0)) > 0.05
      ) {
        if (obj.status === 'absent' && prevObj.status !== 'absent') {
          flashObject(pid, 'removed');
        } else {
          flashObject(pid, 'updated');
        }
      }
    });

    // Objects that vanished entirely
    Object.keys(prev).forEach(pid => {
      if (!nextMap[pid]) flashObject(pid, 'removed');
    });

    prevObjectsRef.current = nextMap;
    setObjects(data.objects || []);
    setRelationships(data.relationships || []);
  }, [flashObject]);

  const onObjectChanged = useCallback((data) => {
    setTimeline(prev => {
      const next = [data, ...prev].slice(0, 50);
      return next;
    });
  }, []);

  const onPipelineStage = useCallback((data) => {
    setPipelineStage(data.stage || 'idle');
  }, []);

  // ── Connect SSE ───────────────────────────────────────────────────────────

  const { connected: sseConnected } = useSSE(SSE_URL, {
    frame_processed: onFrameProcessed,
    world_updated:   onWorldUpdated,
    object_changed:  onObjectChanged,
    pipeline_stage:  onPipelineStage,
  });

  return {
    connected: sseConnected,
    latestFrame,
    objects,
    relationships,
    timeline,
    pipelineStage,
    stats,
    objectChanges,
  };
}
