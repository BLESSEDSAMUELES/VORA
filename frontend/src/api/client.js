/**
 * api/client.js — REST helpers for the FastAPI backend
 *
 * All endpoints target /api/* which Vite proxies to http://localhost:8000
 */

const API_BASE = '/api';

async function apiFetch(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, options);
  if (!res.ok) {
    const err = await res.text().catch(() => res.statusText);
    throw new Error(`API ${res.status}: ${err}`);
  }
  return res.json();
}

// ── World Model ──────────────────────────────────────────────────────────────

export const getObjects      = (status) =>
  apiFetch(`/world/objects${status ? `?status=${status}` : ''}`);

export const getObject       = (id)    => apiFetch(`/world/objects/${id}`);
export const getRooms        = ()      => apiFetch('/world/rooms');
export const getRelationships= ()      => apiFetch('/world/relationships');
export const getSnapshot     = ()      => apiFetch('/world/snapshot');
export const getModelJson    = ()      => apiFetch('/world/model-json');
export const getBeliefs      = ()      => apiFetch('/world/beliefs');

// ── Query ────────────────────────────────────────────────────────────────────

export const queryWorld = (question) =>
  apiFetch('/query/', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question }),
  });

// ── History ──────────────────────────────────────────────────────────────────

export const getFrames        = ()          => apiFetch('/history/frames');
export const getChanges       = (sinceFrame = 0) =>
  apiFetch(`/history/changes?since_frame=${sinceFrame}`);
export const getObjectHistory = (objectId)  =>
  apiFetch(`/history/object/${objectId}`);

// ── System ───────────────────────────────────────────────────────────────────

export const getHealth = () => apiFetch('/system/health');
export const getStats  = () => apiFetch('/system/stats');

// ── Frames ───────────────────────────────────────────────────────────────────

export const getFrameImageUrl    = (frameId) => `${API_BASE}/frames/${frameId}/image`;
export const getLatestFrameUrl   = ()        => `${API_BASE}/frames/latest/image`;

/** Fetch per-frame YOLO detections with bounding boxes. Returns { detections: [...] } */
export const getFrameDetections  = (frameId) => apiFetch(`/frames/${frameId}/detections`);

/** URL for the JPEG frame with OpenCV bounding boxes burned in */
export const getAnnotatedFrameUrl = (frameId) => `${API_BASE}/frames/${frameId}/annotated`;
