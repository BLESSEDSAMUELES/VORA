"""
tests/test_reconciler.py — Unit tests for StateReconciliationEngine

Tests the core reconciliation logic — the most critical module.
"""
from __future__ import annotations

import pytest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.object import BoundingBox, DetectedObject, ObjectStatus, WorldObject
from models.observation import EnrichedScene, SceneFrame
from models.relationship import DetectedRelationship
from world_model.database import WorldModelDB
from world_model.reconciler import StateReconciliationEngine


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def in_memory_db():
    """Fresh in-memory SQLite DB for each test."""
    import tempfile
    from config import AppConfig
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        cfg = AppConfig(db_path=Path(f.name))
    db = WorldModelDB(cfg)
    db.initialize()
    return db


@pytest.fixture
def reconciler(in_memory_db):
    return StateReconciliationEngine(in_memory_db)


def make_detected(class_name: str, location: str, confidence: float = 0.9) -> DetectedObject:
    return DetectedObject(
        id=f"det_{class_name.lower()}",
        **{"class": class_name},
        label=class_name,
        location=location,
        confidence=confidence,
    )


def make_world_obj(object_id: str, class_name: str, location: str) -> WorldObject:
    return WorldObject(
        object_id=object_id,
        class_name=class_name,
        label=class_name,
        location=location,
        confidence=0.7,
        status=ObjectStatus.PRESENT,
        first_seen=1, last_seen=1, last_updated=1,
    )


def make_scene(frame_id: int, objects, relationships=None) -> EnrichedScene:
    scene = SceneFrame(
        frame_id=frame_id,
        timestamp_s=float(frame_id),
        room="Office",
        objects=objects,
        relationships=relationships or [],
    )
    return EnrichedScene(scene=scene)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestReconcilerNewObjects:
    """New object detection."""

    def test_empty_world_all_new(self, reconciler):
        """All detected objects are new when world model is empty."""
        detected = [make_detected("Laptop", "on desk"), make_detected("Chair", "near desk")]
        scene = make_scene(1, detected)
        delta = reconciler.reconcile(scene)

        assert len(delta.new_objects) == 2
        assert len(delta.confirmed_objects) == 0
        assert len(delta.moved_objects) == 0

    def test_new_object_assigned_id(self, reconciler):
        """New objects get stable IDs assigned."""
        detected = [make_detected("Bottle", "on table")]
        scene = make_scene(1, detected)
        delta = reconciler.reconcile(scene)

        assert len(delta.new_objects) == 1
        assert delta.new_objects[0].id != ""


class TestReconcilerConfirmation:
    """Object confirmation (seen again, same location)."""

    def test_same_object_confirmed(self, reconciler, in_memory_db):
        """Object seen twice in same location → confirmed."""
        # Insert existing world object
        in_memory_db.objects.upsert(
            "laptop_001", "Laptop", "Laptop", frame_id=1,
            location="on desk", status="present",
        )

        detected = [make_detected("Laptop", "on desk")]
        scene = make_scene(2, detected)
        delta = reconciler.reconcile(scene)

        assert len(delta.confirmed_objects) == 1
        assert len(delta.new_objects) == 0
        assert delta.confirmed_objects[0].object_id == "laptop_001"


class TestReconcilerMovement:
    """Object movement detection."""

    def test_moved_object_detected(self, reconciler, in_memory_db):
        """Object seen at different location → moved."""
        in_memory_db.objects.upsert(
            "bottle_001", "Bottle", "Bottle", frame_id=1,
            location="on table", status="present",
        )

        detected = [make_detected("Bottle", "on shelf")]
        scene = make_scene(5, detected)
        delta = reconciler.reconcile(scene)

        assert len(delta.moved_objects) == 1
        world_obj, new_loc = delta.moved_objects[0]
        assert world_obj.object_id == "bottle_001"
        assert new_loc == "on shelf"

    def test_moved_does_not_duplicate(self, reconciler, in_memory_db):
        """Moved object is NOT in new_objects — no duplication."""
        in_memory_db.objects.upsert(
            "bottle_001", "Bottle", "Bottle", frame_id=1,
            location="on table", status="present",
        )

        detected = [make_detected("Bottle", "on shelf")]
        scene = make_scene(5, detected)
        delta = reconciler.reconcile(scene)

        # Must not appear in both moved AND new
        new_ids = [o.id for o in delta.new_objects]
        moved_ids = [o.object_id for o, _ in delta.moved_objects]
        overlap = set(new_ids) & set(moved_ids)
        assert len(overlap) == 0


class TestReconcilerBboxMatching:
    """IoU-based object identity matching."""

    def test_iou_match(self, reconciler, in_memory_db):
        """Objects with high IoU are matched even if location differs slightly."""
        in_memory_db.objects.upsert(
            "laptop_001", "Laptop", "Laptop", frame_id=1,
            location="desk area",
            bbox=(100, 50, 250, 150),
            status="present",
        )

        # Slightly different bbox but >0.4 IoU
        detected = DetectedObject(
            id="det_laptop",
            **{"class": "Laptop"},
            label="Laptop",
            location="desk area",
            confidence=0.9,
            bbox=BoundingBox(x1=110, y1=55, x2=260, y2=155),
        )
        scene = make_scene(2, [detected])
        delta = reconciler.reconcile(scene)

        assert len(delta.confirmed_objects) + len(delta.moved_objects) >= 1
        assert len(delta.new_objects) == 0


class TestReconcilerDelta:
    """ReconciliationDelta properties."""

    def test_has_changes_true(self, reconciler):
        detected = [make_detected("Phone", "on desk")]
        scene = make_scene(1, detected)
        delta = reconciler.reconcile(scene)
        assert delta.has_changes is True

    def test_has_changes_false_on_empty(self, reconciler):
        scene = make_scene(1, [])
        delta = reconciler.reconcile(scene)
        assert delta.has_changes is False

    def test_summary_format(self, reconciler):
        detected = [make_detected("Monitor", "on desk")]
        scene = make_scene(1, detected)
        delta = reconciler.reconcile(scene)
        summary = delta.summary()
        assert "Frame 1" in summary
