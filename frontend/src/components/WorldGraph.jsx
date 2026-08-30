/**
 * Feature 10 — WorldGraph (fixed)
 *
 * Interactive React Flow graph of objects and relationships.
 * Fixed: removed useNodesState/useEdgesState + useEffect pattern that caused
 * "Maximum update depth exceeded". Now passes nodes/edges as controlled props directly.
 */

import React, { useMemo } from 'react';
import ReactFlow, {
  Background,
  Controls,
  MiniMap,
  MarkerType,
} from 'reactflow';
import 'reactflow/dist/style.css';

function confColor(conf) {
  if (conf >= 0.8) return '#10b981';
  if (conf >= 0.6) return '#f59e0b';
  return '#f43f5e';
}

function statusBorder(status) {
  if (status === 'present')   return '#6366f1';
  if (status === 'uncertain') return '#f59e0b';
  return '#f43f5e';
}

function layoutNodes(nodes) {
  const cols = Math.ceil(Math.sqrt(nodes.length)) || 1;
  return nodes.map((n, i) => ({
    ...n,
    position: {
      x: (i % cols) * 220 + 50,
      y: Math.floor(i / cols) * 140 + 50,
    },
  }));
}

// Noop handlers — we don't need user-driven edge/node changes
const noop = () => {};

export default function WorldGraph({ objects, relationships }) {
  const present = objects.filter(o => o.status === 'present');

  // Build node definitions (memoised on objects array reference)
  const nodes = useMemo(() => {
    const raw = present.map(obj => ({
      id: String(obj.object_id),
      type: 'default',
      data: {
        label: (
          <div style={{ textAlign: 'center', lineHeight: 1.4 }}>
            <div style={{ fontWeight: 700, fontSize: '0.78rem', color: '#f1f5f9' }}>
              {obj.class || obj.class_name || 'Object'}
            </div>
            <div style={{
              fontSize: '0.62rem',
              color: confColor(obj.confidence || 0),
              fontFamily: 'JetBrains Mono, monospace',
            }}>
              {Math.round((obj.confidence || 0) * 100)}%
            </div>
            {obj.location && (
              <div style={{ fontSize: '0.6rem', color: '#64748b', marginTop: 1 }}>
                {obj.location}
              </div>
            )}
          </div>
        ),
      },
      style: {
        background: '#111827',
        border: `2px solid ${statusBorder(obj.status)}`,
        borderRadius: 10,
        padding: '8px 12px',
        minWidth: 100,
        boxShadow: `0 0 12px ${statusBorder(obj.status)}40`,
        cursor: 'default',
      },
    }));
    return layoutNodes(raw);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [objects]);

  // Build edge definitions
  const nodeIds = useMemo(() => new Set(nodes.map(n => n.id)), [nodes]);

  const edges = useMemo(() =>
    relationships
      .filter(rel => rel.subject_id && rel.object_id)
      .map(rel => ({
        id: rel.rel_id || `${rel.subject_id}-${rel.predicate}-${rel.object_id}`,
        source: String(rel.subject_id),
        target: String(rel.object_id),
        label: rel.predicate,
        labelStyle: { fontSize: 9, fill: '#94a3b8' },
        labelBgStyle: { fill: '#0c1020', fillOpacity: 0.8 },
        style: { stroke: '#6366f1', strokeWidth: 1.5 },
        markerEnd: {
          type: MarkerType.ArrowClosed,
          color: '#6366f1',
          width: 14,
          height: 14,
        },
        animated: true,
      }))
      .filter(edge => nodeIds.has(edge.source) && nodeIds.has(edge.target))
  , [relationships, nodeIds]);

  if (present.length === 0) {
    return (
      <div className="glass-card p-4" style={{ height: 340 }}>
        <div className="section-header">
          <span className="section-header-icon">🔗</span> World Graph
        </div>
        <div style={{
          display: 'flex', alignItems: 'center', justifyContent: 'center',
          color: 'var(--color-text-muted)', fontSize: '0.85rem', height: 260,
        }}>
          No objects to graph yet — process a video first.
        </div>
      </div>
    );
  }

  return (
    <div className="glass-card p-4 flex flex-col gap-2" style={{ height: 420 }}>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
        <div className="section-header" style={{ margin: 0 }}>
          <span className="section-header-icon">🔗</span> World Graph
        </div>
        <div style={{ display: 'flex', gap: 8, fontSize: '0.7rem', color: 'var(--color-text-muted)' }}>
          <span>{present.length} nodes</span>
          <span>·</span>
          <span>{edges.length} edges</span>
        </div>
      </div>

      {/* Legend */}
      <div style={{ display: 'flex', gap: 10 }}>
        {[
          { color: '#10b981', label: 'High conf' },
          { color: '#f59e0b', label: 'Med conf'  },
          { color: '#f43f5e', label: 'Low conf'  },
        ].map(l => (
          <div key={l.label} style={{
            display: 'flex', alignItems: 'center', gap: 4,
            fontSize: '0.68rem', color: 'var(--color-text-muted)',
          }}>
            <div style={{ width: 8, height: 8, borderRadius: '50%', background: l.color }} />
            {l.label}
          </div>
        ))}
      </div>

      {/* Graph — pass nodes & edges as read-only; suppress onChange handlers */}
      <div style={{
        flex: 1, borderRadius: 'var(--radius-md)',
        overflow: 'hidden', background: '#050810',
      }}>
        <ReactFlow
          nodes={nodes}
          edges={edges}
          onNodesChange={noop}
          onEdgesChange={noop}
          nodesDraggable={false}
          nodesConnectable={false}
          elementsSelectable={false}
          fitView
          fitViewOptions={{ padding: 0.2 }}
          attributionPosition="bottom-right"
          style={{ background: '#050810' }}
        >
          <Background color="#1e293b" gap={24} size={1} />
          <Controls style={{
            background: '#111827',
            border: '1px solid rgba(99,102,241,0.2)',
            borderRadius: 8,
          }} />
          <MiniMap
            nodeColor={(n) =>
              n.style?.border?.includes('#10b981') ? '#10b981'
            : n.style?.border?.includes('#f59e0b') ? '#f59e0b'
            : '#f43f5e'
            }
            style={{
              background: '#0c1020',
              border: '1px solid rgba(99,102,241,0.2)',
            }}
          />
        </ReactFlow>
      </div>
    </div>
  );
}
