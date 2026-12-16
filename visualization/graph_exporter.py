"""
visualization/graph_exporter.py — Standalone Interactive World Graph Exporter

Generates interactive, physics-driven HTML knowledge graph visualizations
of the VORA world model.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

from world_model.database import WorldModelDB

logger = logging.getLogger(__name__)


class WorldGraphExporter:
    """
    Exports the current or historical VORA world model knowledge graph
    to interactive HTML using PyVis (with pure HTML/SVG fallback).
    """

    def __init__(self, db: WorldModelDB) -> None:
        self.db = db

    def export_html(self, output_path: str | Path = "world_graph.html") -> Path:
        """
        Generate an interactive HTML knowledge graph file.

        Args:
            output_path: Path where the HTML will be saved.

        Returns:
            Path to the saved HTML file.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        objects = self.db.objects.list_present()
        relationships = self.db.relationships.list_active()
        rooms = self.db.rooms.list_all()

        try:
            from pyvis.network import Network

            net = Network(
                height="800px",
                width="100%",
                bgcolor="#0c1020",
                font_color="#f8fafc",
                directed=True,
            )
            net.barnes_hut(
                gravity=-3000,
                central_gravity=0.3,
                spring_length=160,
                spring_strength=0.05,
                damping=0.09,
            )

            # Add Room nodes
            for room in rooms:
                room_id = f"room_{room['room_id']}"
                net.add_node(
                    room_id,
                    label=f"Room: {room['name'].upper()}",
                    title=f"Room: {room['name']}\nType: {room.get('type')}",
                    color="#8b5cf6",
                    shape="hexagon",
                    size=28,
                    font={"size": 14, "face": "system-ui", "color": "#c4b5fd"},
                )

            # Add Object nodes
            for obj in objects:
                conf = float(obj.get("confidence") or 0.5)
                conf_pct = int(conf * 100)
                status = obj.get("status", "present")

                # Confidence-based node color
                if conf >= 0.8:
                    color = "#10b981"  # Emerald
                elif conf >= 0.6:
                    color = "#f59e0b"  # Amber
                else:
                    color = "#f43f5e"  # Rose

                tooltip = (
                    f"Class: {obj['class']}\n"
                    f"Label: {obj.get('label')}\n"
                    f"Confidence: {conf_pct}%\n"
                    f"Location: {obj.get('location', 'N/A')}\n"
                    f"First Seen: Frame {obj.get('first_seen')}\n"
                    f"Last Seen: Frame {obj.get('last_seen')}"
                )

                net.add_node(
                    obj["object_id"],
                    label=f"{obj['class']}\n({conf_pct}%)",
                    title=tooltip,
                    color=color,
                    shape="dot",
                    size=22,
                    font={"size": 12, "face": "system-ui"},
                )

                # Link object to room if present
                if obj.get("room_id"):
                    net.add_edge(
                        f"room_{obj['room_id']}",
                        obj["object_id"],
                        label="contains",
                        color="#475569",
                        dashes=True,
                    )

            # Add active spatial relationships
            for rel in relationships:
                net.add_edge(
                    rel["subject_id"],
                    rel["object_id"],
                    label=rel["predicate"],
                    color="#38bdf8",
                    font={"size": 10, "align": "middle", "color": "#94a3b8"},
                    arrows="to",
                )

            net.save_graph(str(output_path))
            logger.info("Exported PyVis graph to: %s", output_path)
            return output_path

        except ImportError:
            logger.warning("pyvis not installed; falling back to standalone HTML generation.")
            return self._export_fallback_html(output_path, objects, relationships, rooms)

    def _export_fallback_html(
        self,
        output_path: Path,
        objects: List[dict],
        relationships: List[dict],
        rooms: List[dict],
    ) -> Path:
        """Standalone HTML/SVG graph when pyvis is unavailable."""
        nodes_json = json.dumps([
            {
                "id": o["object_id"],
                "label": f"{o['class']} ({int((o.get('confidence') or 0.5) * 100)}%)",
                "status": o.get("status"),
                "location": o.get("location"),
                "conf": o.get("confidence", 0.5),
            }
            for o in objects
        ])
        edges_json = json.dumps([
            {
                "from": r["subject_id"],
                "to": r["object_id"],
                "label": r["predicate"],
            }
            for r in relationships
        ])

        html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>VORA — World Model Knowledge Graph</title>
  <style>
    body {{ margin: 0; background: #0c1020; color: #f8fafc; font-family: system-ui, sans-serif; overflow: hidden; }}
    #header {{ position: absolute; top: 15px; left: 20px; z-index: 10; }}
    h1 {{ margin: 0; font-size: 1.25rem; color: #6366f1; }}
    p {{ margin: 4px 0 0; font-size: 0.8rem; color: #94a3b8; }}
    #canvas-container {{ width: 100vw; height: 100vh; display: flex; align-items: center; justify-content: center; }}
    .stats-card {{ position: absolute; bottom: 20px; right: 20px; background: rgba(30,41,59,0.8);
                   padding: 12px 16px; border-radius: 8px; border: 1px solid rgba(255,255,255,0.1); font-size: 0.8rem; }}
  </style>
  <script src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
</head>
<body>
  <div id="header">
    <h1>VORA World Model Knowledge Graph</h1>
    <p>Spatiotemporal Entity & Relationship Topology</p>
  </div>
  <div id="canvas-container" id="network"></div>
  <div class="stats-card">
    Entities: <strong>{len(objects)}</strong> | Relationships: <strong>{len(relationships)}</strong>
  </div>
  <script>
    const rawNodes = {nodes_json};
    const rawEdges = {edges_json};
    const nodes = new vis.DataSet(rawNodes.map(n => ({{
      id: n.id,
      label: n.label,
      color: n.conf >= 0.8 ? '#10b981' : (n.conf >= 0.6 ? '#f59e0b' : '#f43f5e'),
      shape: 'dot',
      size: 20,
      font: {{ color: '#fff', size: 12 }}
    }})));
    const edges = new vis.DataSet(rawEdges.map(e => ({{
      from: e.from,
      to: e.to,
      label: e.label,
      arrows: 'to',
      color: '#38bdf8',
      font: {{ color: '#94a3b8', size: 10 }}
    }})));
    const container = document.getElementById('canvas-container');
    const data = {{ nodes: nodes, edges: edges }};
    const options = {{
      physics: {{ solver: 'forceAtlas2Based', stabilization: {{ iterations: 150 }} }},
      nodes: {{ borderWidth: 2 }},
      edges: {{ smooth: {{ type: 'continuous' }} }}
    }};
    new vis.Network(container, data, options);
  </script>
</body>
</html>
"""
        output_path.write_text(html_content, encoding="utf-8")
        logger.info("Exported standalone HTML graph to: %s", output_path)
        return output_path
