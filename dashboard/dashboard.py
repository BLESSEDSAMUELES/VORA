"""
dashboard/dashboard.py — Streamlit Live World Model Dashboard

Run with: streamlit run dashboard/dashboard.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st

# Page config MUST be first Streamlit call
st.set_page_config(
    page_title="VORA | Visual Observation & Reasoning Agent",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

from config import get_config
from world_model.database import WorldModelDB
from world_model.query_engine import QueryEngine

# ---------------------------------------------------------------------------
# Init (cached — runs once per session)
# ---------------------------------------------------------------------------

@st.cache_resource
def init_system():
    config = get_config()
    db     = WorldModelDB(config)
    db.initialize()
    engine = QueryEngine(db, config)
    return db, engine, config


db, engine, config = init_system()


# ---------------------------------------------------------------------------
# Helper functions MUST be defined before they are called
# ---------------------------------------------------------------------------

def _get_stats(db: WorldModelDB) -> dict:
    try:
        with db.get_manager()._sync_connection() as conn:
            total   = conn.execute("SELECT COUNT(*) as c FROM objects").fetchone()["c"]
            present = conn.execute("SELECT COUNT(*) as c FROM objects WHERE status='present'").fetchone()["c"]
            absent  = conn.execute("SELECT COUNT(*) as c FROM objects WHERE status IN ('absent','uncertain')").fetchone()["c"]
            frames  = conn.execute("SELECT COUNT(*) as c FROM frames").fetchone()["c"]
            avg_c   = conn.execute("SELECT AVG(confidence) as a FROM objects WHERE status='present'").fetchone()["a"]
        return {
            "total": total, "present": present, "absent": absent,
            "frames": frames, "avg_conf": avg_c or 0.0,
        }
    except Exception:
        return {"total": 0, "present": 0, "absent": 0, "frames": 0, "avg_conf": 0.0}


def _render_graph(db: WorldModelDB) -> None:
    """Render the world model relationship graph."""
    try:
        import networkx as nx
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        G = nx.DiGraph()

        for row in db.objects.list_present():
            G.add_node(row["class"], status=row["status"], conf=row.get("confidence", 0.5))

        for rel in db.relationships.list_active():
            subj_row = db.objects.get_by_id(rel["subject_id"])
            obj_row  = db.objects.get_by_id(rel["object_id"])
            if subj_row and obj_row:
                G.add_edge(subj_row["class"], obj_row["class"], label=rel["predicate"])

        if len(G.nodes) == 0:
            st.info("No objects in world model yet.")
            return

        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_facecolor("#161b22")
        ax.set_facecolor("#161b22")

        pos = nx.spring_layout(G, seed=42)
        node_colors = ["#3fb950" if G.nodes[n].get("conf", 0) > 0.6 else "#e3b341" for n in G.nodes]
        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=600, ax=ax)
        nx.draw_networkx_labels(G, pos, font_color="#e6edf3", font_size=8, ax=ax)
        nx.draw_networkx_edges(G, pos, edge_color="#58a6ff", arrows=True, ax=ax)
        edge_labels = nx.get_edge_attributes(G, "label")
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color="#8b949e", font_size=7, ax=ax)
        ax.axis("off")
        st.pyplot(fig)
        plt.close(fig)

    except ImportError:
        st.warning("networkx/matplotlib not installed")
    except Exception as e:
        st.error(f"Graph error: {e}")


def _render_timeline(db: WorldModelDB) -> None:
    """Render recent change history as a timeline."""
    try:
        entries = db.history.since_frame(0)[-15:]
        if not entries:
            st.info("No changes recorded yet.")
            return

        CHANGE_ICONS = {
            "created": "🟢",
            "moved": "🟡",
            "not_seen": "🔴",
            "attribute_changed": "🔵",
            "relationship_changed": "🟣",
        }

        for entry in reversed(entries):
            icon   = CHANGE_ICONS.get(entry.get("change_type", ""), "⚪")
            change = entry.get("change_type", "unknown")
            obj_id = entry.get("object_id") or ""
            old_v  = entry.get("old_value") or ""
            new_v  = entry.get("new_value") or ""
            fid    = entry.get("frame_id", 0)
            name   = obj_id.split("_")[0].title() if obj_id else "Object"

            if change == "moved":
                desc = f"**{name}** moved: `{old_v}` → `{new_v}`"
            elif change == "created":
                desc = f"**{name}** appeared at `{new_v}`"
            elif change == "not_seen":
                desc = f"**{name}** not seen this frame"
            elif change == "attribute_changed":
                desc = f"**{name}** {entry.get('field_name','attr')}: `{old_v}` → `{new_v}`"
            else:
                desc = f"**{name}** {change}"

            st.markdown(f"{icon} F{fid} · {desc}")

    except Exception as e:
        st.error(f"Timeline error: {e}")


# ---------------------------------------------------------------------------
# CSS Styling
# ---------------------------------------------------------------------------

st.markdown("""
<style>
    .stApp { background: #0d1117; color: #c9d1d9; }
    .main-header {
        background: linear-gradient(135deg, #1a237e 0%, #0d47a1 50%, #006064 100%);
        padding: 1.5rem 2rem; border-radius: 12px; margin-bottom: 1.5rem;
        text-align: center; box-shadow: 0 4px 20px rgba(0,100,255,0.3);
    }
    .main-header h1 { color: #ffffff; font-size: 2rem; margin: 0; font-weight: 700; }
    .main-header p  { color: #90caf9; margin: 0.3rem 0 0; font-size: 0.95rem; }
    .obj-card {
        background: #161b22; border: 1px solid #30363d; border-radius: 8px;
        padding: 0.8rem; margin: 0.4rem 0; border-left: 3px solid #58a6ff;
    }
    .obj-card.absent   { border-left-color: #f85149; opacity: 0.7; }
    .obj-card.uncertain { border-left-color: #e3b341; }
    .obj-class    { font-weight: 600; color: #e6edf3; font-size: 1rem; }
    .obj-location { color: #8b949e; font-size: 0.85rem; }
    .obj-conf     { float: right; font-size: 0.8rem; }
    .query-answer {
        background: #1c2128; border: 1px solid #388bfd; border-radius: 8px;
        padding: 1rem; margin-top: 0.5rem; color: #e6edf3;
        font-size: 0.95rem; line-height: 1.6;
    }
    .conf-bar-bg { background: #21262d; border-radius: 4px; height: 6px; }
    .conf-bar    { border-radius: 4px; height: 6px; }
    #MainMenu, footer { visibility: hidden; }
    .block-container { padding-top: 1rem; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown("""
<div class="main-header">
    <h1>🌍 VORA — Visual Observation & Reasoning Agent</h1>
    <p>Persistent Vision World Model & Spatiotemporal Reasoning Engine</p>
</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## 🔍 Query the World")
    query_input = st.text_input(
        "Ask anything about the scene:",
        placeholder="Where is the laptop?",
        key="query_input",
    )
    query_btn = st.button("🚀 Ask", width="stretch")

    st.markdown("---")
    st.markdown("### Quick Queries")
    quick_queries = [
        "Show current world model",
        "Where is the laptop?",
        "List all chairs",
        "Which objects disappeared?",
        "How many people are visible?",
        "Find all electronic devices",
    ]
    for qq in quick_queries:
        if st.button(qq, width="stretch", key=f"qq_{qq}"):
            query_input = qq
            query_btn   = True

    st.markdown("---")
    st.markdown("### Settings")
    auto_refresh = st.checkbox("Auto-refresh (2s)", value=False)
    show_absent  = st.checkbox("Show absent objects", value=False)


# ---------------------------------------------------------------------------
# Stats Row
# ---------------------------------------------------------------------------

stats = _get_stats(db)   # safe to call now — function defined above
c1, c2, c3, c4, c5 = st.columns(5)

with c1:
    st.metric("📦 Total Objects", stats["total"])
with c2:
    st.metric("✅ Present", stats["present"])
with c3:
    st.metric("❌ Absent", stats["absent"])
with c4:
    st.metric("🎞️ Frames", stats["frames"])
with c5:
    st.metric("📊 Avg Confidence", f"{stats['avg_conf']:.0%}")


# ---------------------------------------------------------------------------
# Query Result
# ---------------------------------------------------------------------------

if query_btn and query_input:
    with st.spinner("Querying world model..."):
        result = engine.query(query_input)

    st.markdown("### 💬 Answer")
    st.markdown(f'<div class="query-answer">{result.natural_answer}</div>', unsafe_allow_html=True)

    if result.data and isinstance(result.data, list) and len(result.data) > 0:
        with st.expander(f"📋 Raw data ({result.object_count} results)"):
            if hasattr(result.data[0], "model_dump"):
                st.json([o.model_dump() for o in result.data[:20]])
            else:
                st.json(result.data[:20])
    st.markdown("---")


# ---------------------------------------------------------------------------
# Main Content: Two Columns
# ---------------------------------------------------------------------------

col_left, col_right = st.columns([3, 2])

# --- LEFT: Object Cards ---
with col_left:
    st.markdown("### 🗂️ Current World Model")

    objects_rows = db.objects.list_present()
    if show_absent:
        objects_rows += db.objects.list_absent()

    if not objects_rows:
        st.info("No objects in the world model yet. Process a video first.")
    else:
        rooms_map: Dict[str, List] = {}
        for row in objects_rows:
            rid = row.get("room_id") or "unknown"
            rooms_map.setdefault(rid, []).append(row)

        room_names = {r["room_id"]: r["name"] for r in db.rooms.list_all()}

        for rid, objs in rooms_map.items():
            room_label = room_names.get(rid, "Unknown Room").title()
            st.markdown(f"**📍 {room_label}** ({len(objs)} objects)")

            for obj in objs:
                status    = obj.get("status", "present")
                conf      = obj.get("confidence", 0)
                cls       = obj.get("class", "Unknown")
                loc       = obj.get("location") or "location unknown"
                attrs     = json.loads(obj.get("attributes") or "{}")
                card_cls  = "obj-card" if status == "present" else f"obj-card {status}"
                conf_col  = "#3fb950" if conf > 0.7 else "#e3b341" if conf > 0.4 else "#f85149"
                conf_pct  = int(conf * 100)
                attr_text = (" · " + ", ".join(f"{k}={v}" for k, v in list(attrs.items())[:2])) if attrs else ""

                st.markdown(f"""
                <div class="{card_cls}">
                    <span class="obj-class">{cls}</span>
                    <span class="obj-conf" style="color:{conf_col}">{conf_pct}%</span>
                    <br><span class="obj-location">📌 {loc}{attr_text}</span>
                    <div class="conf-bar-bg" style="margin-top:6px">
                        <div class="conf-bar" style="width:{conf_pct}%;background:{conf_col}"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)


# --- RIGHT: Graph + Timeline ---
with col_right:
    st.markdown("### 🔗 Relationship Graph")
    _render_graph(db)   # safe — defined above

    st.markdown("### ⏱️ Recent Changes")
    _render_timeline(db)   # safe — defined above


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.markdown("---")
frame_row = db.frames.get_latest()
if frame_row:
    st.markdown(
        f"🎞️ **Last frame:** #{frame_row['frame_id']} "
        f"| ⏱️ {frame_row.get('processing_time_ms', 0):.0f}ms "
        f"| 🕐 {frame_row.get('processed_at', '')[:19]}"
    )
else:
    st.markdown("📭 No frames processed yet. Run `python app.py --video data/videos/office_scene.mp4`")

if auto_refresh:
    time.sleep(2)
    st.rerun()
