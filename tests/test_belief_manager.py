"""
tests/test_belief_manager.py — Unit tests for BeliefManager (WorldKnowledgeManager)
"""
from __future__ import annotations

import pytest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import AppConfig
from models.object import DetectedObject, ObjectStatus, WorldObject
from models.world_state import ReconciliationDelta
from world_model.database import WorldModelDB
from world_model.belief_manager import BeliefManager


@pytest.fixture
def setup(tmp_path):
    cfg = AppConfig(db_path=tmp_path / "test.db")
    db  = WorldModelDB(cfg)
    db.initialize()
    mgr = BeliefManager(db, cfg)
    return db, mgr, cfg


def make_world_obj(object_id: str, class_name: str, location: str, confidence: float = 0.7) -> WorldObject:
    return WorldObject(
        object_id=object_id,
        class_name=class_name,
        label=class_name,
        location=location,
        confidence=confidence,
        status=ObjectStatus.PRESENT,
        first_seen=1, last_seen=1, last_updated=1,
    )


def make_detected(obj_id: str, class_name: str, confidence: float = 0.9) -> DetectedObject:
    return DetectedObject(id=obj_id, **{"class": class_name}, confidence=confidence)


class TestBeliefInitialization:
    def test_initial_confidence_is_scaled(self, setup):
        db, mgr, cfg = setup
        detected = make_detected("laptop_001", "Laptop", confidence=0.9)

        # Pre-insert the object so belief can reference it
        db.objects.upsert("laptop_001", "Laptop", "Laptop", 1, confidence=0.5, status="present")

        delta = ReconciliationDelta(
            frame_id=1,
            new_objects=[detected],
        )
        updates = mgr.process_delta(delta, [])

        init_update = next((u for u in updates if u.action == "initialize"), None)
        assert init_update is not None
        # Confidence should be raw * initial_scale
        expected = 0.9 * cfg.initial_confidence_scale
        assert abs(init_update.new_confidence - expected) < 0.05

    def test_initial_confidence_below_one(self, setup):
        db, mgr, cfg = setup
        detected = make_detected("bottle_001", "Bottle", confidence=1.0)
        db.objects.upsert("bottle_001", "Bottle", "Bottle", 1, confidence=0.5, status="present")

        delta = ReconciliationDelta(frame_id=1, new_objects=[detected])
        updates = mgr.process_delta(delta, [])
        init = next(u for u in updates if u.action == "initialize")
        assert init.new_confidence < 1.0


class TestBeliefConfirmation:
    def test_confidence_increases_on_confirmation(self, setup):
        db, mgr, cfg = setup
        db.objects.upsert("chair_001", "Chair", "Chair", 1, confidence=0.5, status="present")
        db.beliefs.upsert(
            object_id="chair_001", confidence=0.5,
            confirmation_count=1, contradiction_count=0,
            is_uncertain=False, last_confirmed=1, last_contradicted=None, decay_rate=0.05,
        )

        world_obj = make_world_obj("chair_001", "Chair", "near desk", confidence=0.5)
        delta = ReconciliationDelta(frame_id=2, confirmed_objects=[world_obj])
        updates = mgr.process_delta(delta, ["chair_001"])

        confirm = next((u for u in updates if u.action == "confirm"), None)
        assert confirm is not None
        assert confirm.new_confidence > confirm.old_confidence
        assert confirm.delta > 0

    def test_stable_lock_after_n_confirmations(self, setup):
        db, mgr, cfg = setup
        db.objects.upsert("monitor_001", "Monitor", "Monitor", 1, confidence=0.7, status="present")
        db.beliefs.upsert(
            object_id="monitor_001", confidence=0.7,
            confirmation_count=cfg.high_confidence_frames - 1,  # one more will trigger stable
            contradiction_count=0,
            is_uncertain=False, last_confirmed=4, last_contradicted=None, decay_rate=0.05,
        )

        world_obj = make_world_obj("monitor_001", "Monitor", "on desk", confidence=0.7)
        delta = ReconciliationDelta(frame_id=5, confirmed_objects=[world_obj])
        updates = mgr.process_delta(delta, ["monitor_001"])

        confirm = next(u for u in updates if u.action == "confirm")
        assert confirm.new_confidence == 0.95  # stable lock


class TestBeliefDecay:
    def test_confidence_decays_when_not_seen(self, setup):
        db, mgr, cfg = setup
        db.objects.upsert("plant_001", "Plant", "Plant", 1, confidence=0.8, status="present")
        db.beliefs.upsert(
            object_id="plant_001", confidence=0.8,
            confirmation_count=3, contradiction_count=0,
            is_uncertain=False, last_confirmed=1, last_contradicted=None, decay_rate=0.05,
        )

        # No confirmed/moved — only decay
        delta = ReconciliationDelta(frame_id=2)
        updates = mgr.process_delta(delta, ["plant_001"])

        decay = next((u for u in updates if u.action == "decay"), None)
        assert decay is not None
        assert decay.new_confidence < 0.8
        assert decay.delta < 0

    def test_absent_status_below_threshold(self, setup):
        db, mgr, cfg = setup
        very_low = cfg.min_confidence_for_absent + 0.001
        db.objects.upsert("ghost_001", "Ghost", "Ghost", 1, confidence=very_low, status="present")
        db.beliefs.upsert(
            object_id="ghost_001", confidence=very_low,
            confirmation_count=1, contradiction_count=0,
            is_uncertain=True, last_confirmed=1, last_contradicted=None, decay_rate=0.5,
        )

        delta = ReconciliationDelta(frame_id=10)
        mgr.process_delta(delta, ["ghost_001"])

        obj_row = db.objects.get_by_id("ghost_001")
        assert obj_row["status"] in ("absent", "uncertain")


class TestBeliefContradiction:
    def test_contradiction_records_update(self, setup):
        db, mgr, cfg = setup
        db.objects.upsert("book_001", "Book", "Book", 1, confidence=0.8, status="present")
        db.beliefs.upsert(
            object_id="book_001", confidence=0.8,
            confirmation_count=3, contradiction_count=0,
            is_uncertain=False, last_confirmed=3, last_contradicted=None, decay_rate=0.05,
        )

        world_obj = make_world_obj("book_001", "Book", "on desk", confidence=0.8)
        delta = ReconciliationDelta(
            frame_id=5,
            moved_objects=[(world_obj, "on shelf")],
        )
        updates = mgr.process_delta(delta, ["book_001"])

        contradict = next((u for u in updates if u.action == "contradict"), None)
        assert contradict is not None
        assert contradict.object_id == "book_001"

    def test_contradiction_count_increments(self, setup):
        db, mgr, cfg = setup
        db.objects.upsert("phone_001", "Phone", "Phone", 1, confidence=0.7, status="present")
        db.beliefs.upsert(
            object_id="phone_001", confidence=0.7,
            confirmation_count=2, contradiction_count=1,  # already had 1
            is_uncertain=False, last_confirmed=2, last_contradicted=1, decay_rate=0.05,
        )

        world_obj = make_world_obj("phone_001", "Phone", "on desk")
        delta = ReconciliationDelta(
            frame_id=6,
            moved_objects=[(world_obj, "in bag")],
        )
        mgr.process_delta(delta, ["phone_001"])

        belief = db.beliefs.get_by_object("phone_001")
        assert belief["contradiction_count"] == 2
