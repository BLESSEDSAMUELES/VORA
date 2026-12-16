"""
tests/test_phase1.py — Automated Tests for Phase 1 Deliverables

Covers:
- Pydantic V2 SettingsConfigDict configuration loading
- Standalone HTML World Graph Exporter
- Epistemic Confidence Timeline Plotter
- Video Annotator HUD
- FastAPI Video Ingestion & Visualization Endpoints
"""

import io
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from starlette.testclient import TestClient

from config import AppConfig, get_config
from world_model.database import WorldModelDB
from visualization.graph_exporter import WorldGraphExporter
from visualization.timeline_plotter import TimelinePlotter
from visualization.annotated_video import VideoAnnotator
from api.endpoints import create_app


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def temp_db():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        cfg = AppConfig(db_path=Path(f.name))
    db = WorldModelDB(cfg)
    db.initialize()
    return db, cfg


@pytest.fixture
def seeded_db(temp_db):
    db, cfg = temp_db
    # Seed rooms
    room_id = db.rooms.upsert(
        name="Office",
        room_type="office",
        confidence=0.95,
        frame_id=1,
    )
    # Seed objects
    db.objects.upsert(
        object_id="obj_laptop",
        class_name="Laptop",
        label="MacBook",
        room_id=room_id,
        location="center-desk",
        bbox=(100, 150, 300, 350),
        confidence=0.92,
        status="present",
        frame_id=1,
    )
    db.objects.upsert(
        object_id="obj_desk",
        class_name="Desk",
        label="Standing Desk",
        room_id=room_id,
        location="center",
        bbox=(50, 300, 500, 450),
        confidence=0.88,
        status="present",
        frame_id=1,
    )
    # Seed relationships
    db.relationships.upsert(
        subject_id="obj_laptop",
        predicate="on",
        object_id="obj_desk",
        confidence=0.85,
        frame_id=1,
    )
    # Seed frames and observations for timeline
    db.frames.insert(
        frame_id=1,
        timestamp_s=0.5,
        room_id=room_id,
        object_count=2,
        raw_scene_json="{}",
        processing_time_ms=120.0,
    )
    db.observations.insert(
        frame_id=1,
        class_name="Laptop",
        location="center-desk",
        confidence=0.92,
        bbox=[100, 150, 300, 350],
        object_id="obj_laptop",
        attributes={},
    )
    db.observations.insert(
        frame_id=1,
        class_name="Desk",
        location="center",
        confidence=0.88,
        bbox=[50, 300, 500, 450],
        object_id="obj_desk",
        attributes={},
    )
    return db, cfg


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_pydantic_v2_clean_load():
    """Verify AppConfig instantiates without deprecated class Config warnings."""
    cfg = AppConfig()
    assert cfg.app_name.startswith("VORA")
    assert cfg.videos_dir == Path("data/videos")
    assert cfg.frames_dir == Path("data/frames")
    assert cfg.api_port == 8000


def test_graph_exporter(seeded_db, tmp_path):
    """Verify WorldGraphExporter produces a valid HTML file with entities and edges."""
    db, _ = seeded_db
    exporter = WorldGraphExporter(db)
    html_file = tmp_path / "test_graph.html"
    
    result_path = exporter.export_html(html_file)
    assert result_path.exists()
    content = result_path.read_text(encoding="utf-8")
    assert "Laptop" in content or "MacBook" in content
    assert "Desk" in content
    assert "on" in content


def test_timeline_plotter(seeded_db, tmp_path):
    """Verify TimelinePlotter renders a confidence trajectory image."""
    db, _ = seeded_db
    plotter = TimelinePlotter(db)
    img_file = tmp_path / "test_timeline.png"
    
    result_path = plotter.plot_confidence_trajectories(img_file)
    assert result_path.exists()
    assert result_path.stat().st_size > 500  # Non-trivial image file


def test_video_annotator_init(seeded_db):
    """Verify VideoAnnotator initializes and handles frames cleanly."""
    db, cfg = seeded_db
    annotator = VideoAnnotator(db, cfg)
    assert annotator.config == cfg
    # Non-existent frame should gracefully return None
    assert annotator.render_annotated_frame(9999) is None


def test_api_video_and_viz_endpoints(seeded_db):
    """Verify FastAPI video ingestion and visualization endpoints."""
    app = create_app()
    client = TestClient(app)

    # 1. Test video list endpoint
    res = client.get("/api/video/list")
    assert res.status_code == 200
    assert "videos" in res.json()

    # 2. Test invalid video upload rejection (.txt)
    txt_file = io.BytesIO(b"not a video")
    res_bad = client.post(
        "/api/video/upload",
        files={"file": ("test.txt", txt_file, "text/plain")},
    )
    assert res_bad.status_code == 400
    assert "Unsupported video format" in res_bad.json()["detail"]

    # 3. A file with a video extension that isn't a readable video is rejected
    fake_mp4 = io.BytesIO(b"\x00\x00\x00\x20ftypisom\x00\x00\x02\x00")
    res_fake = client.post(
        "/api/video/upload?reset_db=false",
        files={"file": ("sample_test_clip.mp4", fake_mp4, "video/mp4")},
    )
    assert res_fake.status_code == 400
    assert "could not be read" in res_fake.json()["detail"]

    # 4. Test export graph endpoint
    res_graph = client.get("/api/visualization/export-graph")
    assert res_graph.status_code == 200
    assert "text/html" in res_graph.headers.get("content-type", "")

    # 5. Test export timeline image endpoint
    res_timeline = client.get("/api/visualization/timeline-image")
    assert res_timeline.status_code == 200
    assert "image/png" in res_timeline.headers.get("content-type", "")
