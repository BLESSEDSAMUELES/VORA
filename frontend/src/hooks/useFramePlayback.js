/**
 * hooks/useFramePlayback.js
 *
 * Manages video-like playback of all processed frames.
 * - Fetches the full frame list from /api/history/frames on mount
 * - Cycles through frames at a configurable FPS
 * - Independently of the SSE live stream
 */

import { useState, useEffect, useRef, useCallback } from 'react';
import { getFrames } from '../api/client';

const DEFAULT_FPS = 1; // frames per second

export function useFramePlayback() {
  const [frames, setFrames]           = useState([]);   // all frame metadata rows
  const [currentIndex, setCurrentIndex] = useState(0);  // index into frames[]
  const [isPlaying, setIsPlaying]     = useState(false);
  const [fps, setFps]                 = useState(DEFAULT_FPS);
  const [loading, setLoading]         = useState(true);
  const [error, setError]             = useState(null);

  const intervalRef = useRef(null);
  const framesRef   = useRef([]);  // keep stable ref for interval callback
  const indexRef    = useRef(0);

  // ── Load frames once ────────────────────────────────────────────────────────
  const loadFrames = useCallback(() => {
    setLoading(true);
    setError(null);
    getFrames()
      .then(data => {
        const list = (data.frames || []).sort((a, b) => a.frame_id - b.frame_id);
        framesRef.current = list;
        setFrames(list);
        setCurrentIndex(0);
        indexRef.current = 0;
        setLoading(false);
      })
      .catch(e => {
        setError(e.message);
        setLoading(false);
      });
  }, []);

  useEffect(() => { loadFrames(); }, [loadFrames]);

  // ── Playback interval ────────────────────────────────────────────────────────
  const stopInterval = useCallback(() => {
    if (intervalRef.current) {
      clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
  }, []);

  const startInterval = useCallback(() => {
    stopInterval();
    intervalRef.current = setInterval(() => {
      const list = framesRef.current;
      if (list.length === 0) return;
      indexRef.current = (indexRef.current + 1) % list.length;
      setCurrentIndex(indexRef.current);
    }, 1000 / fps);
  }, [fps, stopInterval]);

  // Restart interval when fps changes while playing
  useEffect(() => {
    if (isPlaying) startInterval();
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [fps]);

  useEffect(() => {
    return () => stopInterval();
  }, [stopInterval]);

  // ── Controls ─────────────────────────────────────────────────────────────────
  const play = useCallback(() => {
    if (framesRef.current.length === 0) return;
    setIsPlaying(true);
    startInterval();
  }, [startInterval]);

  const pause = useCallback(() => {
    setIsPlaying(false);
    stopInterval();
  }, [stopInterval]);

  const togglePlay = useCallback(() => {
    if (isPlaying) pause();
    else play();
  }, [isPlaying, play, pause]);

  const goToIndex = useCallback((idx) => {
    const clamped = Math.max(0, Math.min(idx, framesRef.current.length - 1));
    indexRef.current = clamped;
    setCurrentIndex(clamped);
  }, []);

  const goToFirst = useCallback(() => goToIndex(0), [goToIndex]);
  const goToLast  = useCallback(() => goToIndex(framesRef.current.length - 1), [goToIndex]);

  // When new frames arrive (live processing), refresh
  const refresh = useCallback(() => {
    loadFrames();
  }, [loadFrames]);

  const currentFrame = frames[currentIndex] || null;

  return {
    frames,
    currentFrame,
    currentIndex,
    totalFrames: frames.length,
    isPlaying,
    fps,
    setFps,
    loading,
    error,
    play,
    pause,
    togglePlay,
    goToIndex,
    goToFirst,
    goToLast,
    refresh,
  };
}
