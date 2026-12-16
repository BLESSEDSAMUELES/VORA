"""
tests/test_phase2_tracker.py — Automated Tests for Phase 2 Deliverables

Covers:
- Visual Appearance Embedding extraction and L2 normalization
- Cosine similarity computation
- Kalman filter constant-velocity prediction and update
- Re-ID matching across quadrants without duplicate creation
- Temporary occlusion recovery for uncertain objects
"""

import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest
from PIL import Image

from config import AppConfig
from models.object import BoundingBox, DetectedObject, ObjectStatus, WorldObject
from models.observation import EnrichedScene, SceneFrame
from world_model.database import WorldModelDB
from world_model.kalman_tracker import KalmanBoxTracker, MultiObjectKalmanTracker
from world_model.reconciler import StateReconciliationEngine
from vision.embeddings import AppearanceEmbedder, cosine_similarity


@pytest.fixture
def in_memory_db():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        cfg = AppConfig(db_path=Path(f.name))
    db = WorldModelDB(cfg)
    db.initialize()
    return db


# ---------------------------------------------------------------------------
# Embedding & Cosine Similarity Tests
# ---------------------------------------------------------------------------

def test_appearance_embedder_extraction():
    """Verify AppearanceEmbedder extracts normalized vectors."""
    embedder = AppearanceEmbedder(embedding_dim=64)
    # Create synthetic RGB image (solid blue)
    img = Image.new("RGB", (100, 100), color=(0, 120, 255))
    bbox = [10, 10, 80, 80]

    emb = embedder.extract_embedding(img, bbox)
    assert len(emb) in (64, 576)  # 576 for MobileNetV3 deep backbone, 64 for color histogram
    norm = np.linalg.norm(emb)
    assert abs(norm - 1.0) < 1e-3  # L2 normalized

    # Also test pure histogram fallback method explicitly
    hist_emb = embedder._compute_spatial_color_histogram(np.array(img))
    assert len(hist_emb) == 64
    assert abs(np.linalg.norm(hist_emb) - 1.0) < 1e-3

    # Cosine similarity with itself should be ~1.0
    sim_self = cosine_similarity(emb, emb)
    assert abs(sim_self - 1.0) < 1e-4

    # Test histogram discriminability on distinct colors (blue vs red)
    red_img = Image.new("RGB", (100, 100), color=(255, 20, 0))
    red_hist = embedder._compute_spatial_color_histogram(np.array(red_img))
    sim_hist_diff = cosine_similarity(hist_emb, red_hist)
    assert sim_hist_diff < 0.75  # Color histogram clearly differentiates blue from red
    assert sim_self - sim_hist_diff > 0.25  # Significant distance margin


# ---------------------------------------------------------------------------
# Kalman Filter Tracking Tests
# ---------------------------------------------------------------------------

def test_kalman_filter_velocity_and_prediction():
    """Verify KalmanBoxTracker estimates velocity and projects motion forward."""
    initial_bbox = BoundingBox(x1=10, y1=10, x2=50, y2=50)
    tracker = KalmanBoxTracker(initial_bbox, object_id="obj_1")

    # Feed linear horizontal rightward movement (+20px per frame)
    box2 = BoundingBox(x1=30, y1=10, x2=70, y2=50)
    tracker.predict()
    tracker.update(box2)

    box3 = BoundingBox(x1=50, y1=10, x2=90, y2=50)
    tracker.predict()
    tracker.update(box3)

    vx, vy = tracker.velocity
    assert vx > 5.0  # Positive horizontal velocity detected

    # Predict frame 4 location without measurement
    pred_box = tracker.predict()
    assert pred_box.x1 > box3.x1  # Projected rightward in motion direction


def test_multi_object_kalman_tracker():
    """Verify MultiObjectKalmanTracker manages multiple trackers and pruning."""
    mot = MultiObjectKalmanTracker()
    b1 = BoundingBox(x1=10, y1=10, x2=40, y2=40)
    b2 = BoundingBox(x1=100, y1=100, x2=150, y2=150)

    mot.update_tracker("obj_a", b1)
    mot.update_tracker("obj_b", b2)

    predictions = mot.predict_all()
    assert "obj_a" in predictions
    assert "obj_b" in predictions

    # Simulate obj_a missing for 20 frames
    for _ in range(20):
        mot.trackers["obj_a"].time_since_update += 1

    mot.prune_stale(max_unseen_frames=15)
    assert "obj_a" not in mot.trackers
    assert "obj_b" in mot.trackers


# ---------------------------------------------------------------------------
# Re-ID Cross-Quadrant & Occlusion Recovery Tests
# ---------------------------------------------------------------------------

def test_cross_quadrant_reid_match(in_memory_db):
    """
    Verify that an object moving to a different quadrant (IoU = 0)
    is matched via visual appearance Re-ID embedding without creating a duplicate.
    """
    reconciler = StateReconciliationEngine(in_memory_db, reid_threshold=0.70)

    # Seed world model with Laptop in top-left
    dummy_emb = [0.1] * 64
    norm = np.linalg.norm(dummy_emb)
    dummy_emb = (np.array(dummy_emb) / norm).tolist()

    in_memory_db.objects.upsert(
        object_id="laptop_001",
        class_name="Laptop",
        label="MacBook",
        frame_id=1,
        location="top-left",
        bbox=(10, 10, 60, 60),
        confidence=0.90,
        status="present",
        attributes={"embedding": dummy_emb},
    )

    # In incoming frame, Laptop has relocated to bottom-right (IoU = 0 with top-left)
    detected = DetectedObject(
        id="det_new",
        **{"class": "Laptop"},
        label="MacBook",
        location="bottom-right",
        bbox=BoundingBox(x1=300, y1=300, x2=360, y2=360),
        confidence=0.92,
        embedding=dummy_emb,  # Same visual appearance
    )

    scene = SceneFrame(
        frame_id=2,
        timestamp_s=1.0,
        room="office",
        objects=[detected],
        relationships=[],
        raw_vlm_text="",
        parse_success=True,
        parse_errors=[],
    )
    enriched = EnrichedScene(
        scene=scene,
        derived_relationships=[],
        inferred_room_type="office",
        scene_context={},
    )

    delta = reconciler.reconcile(enriched)

    # Should match existing laptop_001 as MOVED rather than creating a new object
    assert len(delta.new_objects) == 0
    assert len(delta.moved_objects) == 1
    moved_obj, new_loc = delta.moved_objects[0]
    assert moved_obj.object_id == "laptop_001"
    assert new_loc == "bottom-right"


def test_temporary_occlusion_recovery(in_memory_db):
    """
    Verify that an uncertain object that disappeared is recovered
    when re-observed with visual Re-ID embedding.
    """
    reconciler = StateReconciliationEngine(in_memory_db, reid_threshold=0.70)

    dummy_emb = [0.2] * 64
    norm = np.linalg.norm(dummy_emb)
    dummy_emb = (np.array(dummy_emb) / norm).tolist()

    # Object decayed to uncertain
    in_memory_db.objects.upsert(
        object_id="cup_001",
        class_name="Cup",
        label="Coffee Mug",
        frame_id=3,
        location="desk",
        bbox=(100, 100, 140, 140),
        confidence=0.62,
        status="uncertain",
        attributes={"embedding": dummy_emb},
    )

    # Re-observed in frame 5
    detected = DetectedObject(
        id="det_cup",
        **{"class": "Cup"},
        label="Coffee Mug",
        location="desk",
        bbox=BoundingBox(x1=102, y1=98, x2=142, y2=138),
        confidence=0.88,
        embedding=dummy_emb,
    )

    scene = SceneFrame(
        frame_id=5,
        timestamp_s=2.5,
        room="office",
        objects=[detected],
        relationships=[],
        raw_vlm_text="",
        parse_success=True,
        parse_errors=[],
    )
    enriched = EnrichedScene(
        scene=scene,
        derived_relationships=[],
        inferred_room_type="office",
        scene_context={},
    )

    delta = reconciler.reconcile(enriched)

    # Verified: recovered existing uncertain cup_001 instead of generating a new object
    assert len(delta.new_objects) == 0
    assert len(delta.confirmed_objects) == 1
    assert delta.confirmed_objects[0].object_id == "cup_001"
