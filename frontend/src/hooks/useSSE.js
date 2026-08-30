/**
 * hooks/useSSE.js — Server-Sent Events connection hook
 *
 * Connects to /api/stream/events and dispatches typed events.
 * Reconnects automatically on disconnect.
 */

import { useEffect, useRef, useState, useCallback } from 'react';

/**
 * @param {string} url           SSE endpoint URL
 * @param {Object} handlers      Map of event name → callback(data)
 * @param {boolean} enabled      Whether to connect (default: true)
 */
export function useSSE(url, handlers, enabled = true) {
  const [connected, setConnected] = useState(false);
  const esRef     = useRef(null);
  const reconnect = useRef(null);
  const handlersRef = useRef(handlers);

  // Keep handlers ref current without re-subscribing
  useEffect(() => { handlersRef.current = handlers; }, [handlers]);

  const connect = useCallback(() => {
    if (esRef.current) {
      esRef.current.close();
    }

    const es = new EventSource(url);
    esRef.current = es;

    es.onopen = () => {
      setConnected(true);
      clearTimeout(reconnect.current);
    };

    es.onerror = () => {
      setConnected(false);
      es.close();
      // Reconnect after 3 seconds
      reconnect.current = setTimeout(connect, 3000);
    };

    // Register named event handlers
    const EVENTS = [
      'frame_processed',
      'world_updated',
      'object_changed',
      'pipeline_stage',
    ];

    for (const event of EVENTS) {
      es.addEventListener(event, (e) => {
        try {
          const data = JSON.parse(e.data);
          handlersRef.current[event]?.(data);
        } catch (err) {
          console.warn('SSE parse error for', event, err);
        }
      });
    }
  }, [url]);

  useEffect(() => {
    if (!enabled) return;
    connect();
    return () => {
      clearTimeout(reconnect.current);
      esRef.current?.close();
    };
  }, [connect, enabled]);

  return { connected };
}
