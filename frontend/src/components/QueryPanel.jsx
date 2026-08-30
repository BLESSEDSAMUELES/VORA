/**
 * Feature 7 — QueryPanel (rewritten)
 *
 * Natural language query interface. Calls POST /api/query/.
 * - Clean chat-style history of Q&A pairs
 * - No quick queries — user types their own questions
 * - Confident, direct answers from the world model
 */

import React, { useState, useRef, useEffect } from 'react';
import { queryWorld } from '../api/client';

const PLACEHOLDER_HINTS = [
  'What electronic devices are in the scene?',
  'Where is the chair?',
  'How many laptops are visible?',
  'Which objects moved between frames?',
  'What objects disappeared?',
  'List all furniture in the room.',
  'What changed since frame 1?',
  'Describe the current scene.',
];

export default function QueryPanel() {
  const [question, setQuestion]   = useState('');
  const [history, setHistory]     = useState([]);   // [{q, answer, intent, count, success}]
  const [loading, setLoading]     = useState(false);
  const [placeholder, setPlaceholder] = useState(PLACEHOLDER_HINTS[0]);
  const inputRef   = useRef(null);
  const bottomRef  = useRef(null);

  // Rotate placeholder hint every 4 seconds
  useEffect(() => {
    const interval = setInterval(() => {
      setPlaceholder(h => {
        const idx = PLACEHOLDER_HINTS.indexOf(h);
        return PLACEHOLDER_HINTS[(idx + 1) % PLACEHOLDER_HINTS.length];
      });
    }, 4000);
    return () => clearInterval(interval);
  }, []);

  // Auto-scroll to bottom on new message
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [history, loading]);

  const submit = async () => {
    const text = question.trim();
    if (!text || loading) return;

    const userMsg = { q: text, answer: null, loading: true };
    setHistory(h => [...h, userMsg]);
    setQuestion('');
    setLoading(true);

    try {
      const res = await queryWorld(text);
      setHistory(h => h.map((m, i) =>
        i === h.length - 1
          ? { q: text, answer: res.answer, intent: res.intent, count: res.object_count, success: res.success, loading: false }
          : m
      ));
    } catch (e) {
      setHistory(h => h.map((m, i) =>
        i === h.length - 1
          ? { q: text, answer: `Error: ${e.message || 'Query failed'}`, intent: 'error', count: 0, success: false, loading: false }
          : m
      ));
    } finally {
      setLoading(false);
    }
  };

  const onKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      submit();
    }
  };

  const clearHistory = () => setHistory([]);

  return (
    <div className="glass-card p-4 flex flex-col gap-3 h-full" style={{ minHeight: 0 }}>

      {/* ── Header ── */}
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
        <div className="section-header" style={{ margin: 0 }}>
          <span className="section-header-icon">💬</span> Natural Language Query
        </div>
        {history.length > 0 && (
          <button
            onClick={clearHistory}
            title="Clear history"
            style={{
              background: 'transparent', border: 'none',
              color: 'var(--color-text-muted)', cursor: 'pointer',
              fontSize: '0.72rem', padding: '2px 6px',
              borderRadius: 'var(--radius-sm)',
              transition: 'color 0.15s',
            }}
            onMouseEnter={e => e.target.style.color = 'var(--color-rose)'}
            onMouseLeave={e => e.target.style.color = 'var(--color-text-muted)'}
          >
            ✕ Clear
          </button>
        )}
      </div>

      {/* ── Chat History ── */}
      <div style={{
        flex: 1,
        overflowY: 'auto',
        display: 'flex',
        flexDirection: 'column',
        gap: 12,
        minHeight: 0,
        paddingRight: 2,
      }}>

        {/* Empty state */}
        {history.length === 0 && (
          <div style={{
            flex: 1,
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            gap: 10,
            color: 'var(--color-text-muted)',
            textAlign: 'center',
            padding: '1rem',
          }}>
            <div style={{ fontSize: 32, opacity: 0.4 }}>🧠</div>
            <div style={{ fontSize: '0.82rem', fontWeight: 600, opacity: 0.7 }}>
              Ask anything about the scene
            </div>
            <div style={{ fontSize: '0.72rem', opacity: 0.5, maxWidth: 260, lineHeight: 1.6 }}>
              The world model has been built from your video.
              Query it in plain English and get direct, confident answers.
            </div>
            {/* Example chips */}
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, justifyContent: 'center', marginTop: 4 }}>
              {['What electronics are here?', 'Where is the chair?', 'List all objects'].map(hint => (
                <button
                  key={hint}
                  onClick={() => { setQuestion(hint); inputRef.current?.focus(); }}
                  style={{
                    background: 'rgba(99,102,241,0.1)',
                    border: '1px solid rgba(99,102,241,0.25)',
                    borderRadius: 20,
                    color: 'var(--color-primary)',
                    fontSize: '0.68rem',
                    padding: '3px 10px',
                    cursor: 'pointer',
                    transition: 'all 0.15s',
                  }}
                  onMouseEnter={e => e.currentTarget.style.background = 'rgba(99,102,241,0.2)'}
                  onMouseLeave={e => e.currentTarget.style.background = 'rgba(99,102,241,0.1)'}
                >
                  {hint}
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Q&A pairs */}
        {history.map((msg, idx) => (
          <div key={idx} style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>

            {/* User question bubble */}
            <div style={{
              alignSelf: 'flex-end',
              background: 'rgba(99,102,241,0.18)',
              border: '1px solid rgba(99,102,241,0.35)',
              borderRadius: '12px 12px 4px 12px',
              padding: '7px 12px',
              fontSize: '0.82rem',
              color: 'var(--color-text-primary)',
              maxWidth: '90%',
              lineHeight: 1.5,
            }}>
              {msg.q}
            </div>

            {/* Answer bubble */}
            {msg.loading ? (
              <div style={{
                alignSelf: 'flex-start',
                background: 'rgba(255,255,255,0.04)',
                border: '1px solid var(--color-border)',
                borderRadius: '4px 12px 12px 12px',
                padding: '8px 14px',
                fontSize: '0.82rem',
                color: 'var(--color-text-muted)',
                display: 'flex', alignItems: 'center', gap: 8,
              }}>
                <span style={{ display: 'inline-block', animation: 'spin 1s linear infinite' }}>⟳</span>
                Querying world model…
              </div>
            ) : (
              <div style={{
                alignSelf: 'flex-start',
                background: msg.success === false
                  ? 'rgba(244,63,94,0.08)'
                  : 'rgba(16,185,129,0.06)',
                border: `1px solid ${msg.success === false
                  ? 'rgba(244,63,94,0.25)'
                  : 'rgba(16,185,129,0.2)'}`,
                borderRadius: '4px 12px 12px 12px',
                padding: '8px 14px',
                fontSize: '0.84rem',
                color: 'var(--color-text-primary)',
                lineHeight: 1.6,
                maxWidth: '95%',
              }}>
                {msg.answer}

                {/* Meta row */}
                {msg.intent && (
                  <div style={{
                    marginTop: 6,
                    display: 'flex', gap: 10,
                    fontSize: '0.65rem',
                    color: 'var(--color-text-muted)',
                    borderTop: '1px solid rgba(255,255,255,0.06)',
                    paddingTop: 5,
                  }}>
                    <span style={{
                      background: 'rgba(99,102,241,0.12)',
                      borderRadius: 4,
                      padding: '1px 6px',
                      color: 'var(--color-primary)',
                      fontFamily: 'JetBrains Mono, monospace',
                    }}>
                      {msg.intent?.replace(/_/g, ' ')}
                    </span>
                    <span>{msg.count} object{msg.count !== 1 ? 's' : ''}</span>
                    <span style={{ color: msg.success ? 'var(--color-emerald)' : 'var(--color-rose)' }}>
                      {msg.success ? '✓' : '✗'}
                    </span>
                  </div>
                )}
              </div>
            )}
          </div>
        ))}
        <div ref={bottomRef} />
      </div>

      {/* ── Input Row ── */}
      <div style={{
        display: 'flex',
        gap: 8,
        borderTop: '1px solid var(--color-border)',
        paddingTop: 10,
      }}>
        <input
          ref={inputRef}
          className="query-input"
          value={question}
          onChange={e => setQuestion(e.target.value)}
          onKeyDown={onKeyDown}
          placeholder={placeholder}
          disabled={loading}
          style={{ flex: 1 }}
        />
        <button
          className="query-btn"
          onClick={submit}
          disabled={loading || !question.trim()}
          style={{ flexShrink: 0, opacity: loading ? 0.6 : 1 }}
        >
          {loading
            ? <span style={{ display: 'inline-block', animation: 'spin 1s linear infinite' }}>⟳</span>
            : '🚀'} Ask
        </button>
      </div>

    </div>
  );
}
