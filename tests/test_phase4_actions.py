"""
tests/test_phase4_actions.py — Automated Tests for Phase 4 Deliverables

Covers:
- Action Pydantic model serialization & deserialization
- ActionDetector: sitting_on detection
- ActionDetector: state transitions (stationary -> picked_up -> carrying -> placed)
- Database ActionRepository CRUD and query operations
- WorldModelUpdater: atomic action persistence and history logging
- QueryEngine: causal explanation and HOI questions
- FastAPI /api/actions/* endpoints
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from fastapi.testclient import TestClient

from api.endpoints import create_app
from config import AppConfig
from models.action import Action
from models.belief import BeliefUpdate
from models.object import BoundingBox, DetectedObject, WorldObject
from models.observation import EnrichedScene, SceneFrame
from models.world_state import ReconciliationDelta
from vision.action_detector import ActionDetector
from world_model.database import WorldModelDB
from world_model.query_engine import QueryEngine, QueryIntent
from world_model.updater import WorldModelUpdater


@pytest.fixture
def temp_db(tmp_path: Path) -> WorldModelDB:
    cfg = AppConfig(db_path=tmp_path / "test_phase4.db", db_wal_mode=False)
    db = WorldModelDB(cfg)
    db.initialize()
    return db


# ---------------------------------------------------------------------------
# 1. Action Model Tests
# ---------------------------------------------------------------------------

def test_action_model_and_db_row():
    act = Action(
        frame_id=5,
        timestamp_s=2.5,
        actor_id="person_01",
        actor_label="Person",
        verb="picked_up",
        target_id="cup_01",
        target_label="Cup",
        confidence=0.85,
        details={"initial_location": "desk"},
    )
    assert act.action_id.startswith("act_")
    assert act.verb == "picked_up"

    db_row = {
        "action_id": act.action_id,
        "frame_id": act.frame_id,
        "timestamp_s": act.timestamp_s,
        "actor_id": act.actor_id,
        "actor_label": act.actor_label,
        "verb": act.verb,
        "target_id": act.target_id,
        "target_label": act.target_label,
        "confidence": act.confidence,
        "details": '{"initial_location": "desk"}',
    }
    restored = Action.from_db_row(db_row)
    assert restored.action_id == act.action_id
    assert restored.details.get("initial_location") == "desk"


# ---------------------------------------------------------------------------
# 2. ActionDetector Kinematic & HOI Tests
# ---------------------------------------------------------------------------

def test_action_detector_sitting():
    detector = ActionDetector()

    # Person overlapping chair vertically and horizontally
    person = DetectedObject(
        id="p1",
        **{"class": "Person"},
        label="Person",
        bbox=BoundingBox(x1=100, y1=80, x2=160, y2=200, velocity=(0.0, 0.0)),
    )
    chair = DetectedObject(
        id="c1",
        **{"class": "Chair"},
        label="Chair",
        bbox=BoundingBox(x1=90, y1=140, x2=170, y2=240, velocity=(0.0, 0.0)),
    )

    actions = detector.detect_actions([person, chair], frame_id=1, timestamp_s=0.5)
    verbs = [a.verb for a in actions]
    assert "sitting_on" in verbs
    act = next(a for a in actions if a.verb == "sitting_on")
    assert act.actor_id == "p1"
    assert act.target_id == "c1"


def test_action_detector_pickup_and_placement_lifecycle():
    detector = ActionDetector()

    # Frame 1: Person stands near desk, cup is stationary on desk
    cup_f1 = DetectedObject(
        id="cup_1",
        **{"class": "Cup"},
        label="Cup",
        location="on desk",
        bbox=BoundingBox(x1=120, y1=150, x2=140, y2=180, velocity=(0.0, 0.0)),
    )
    # Establish stationary baseline
    detector.detect_actions([cup_f1], frame_id=1, timestamp_s=0.5)

    # Frame 2: Person moves and picks up cup (co-moving)
    person_f2 = DetectedObject(
        id="person_1",
        **{"class": "Person"},
        label="Person",
        bbox=BoundingBox(x1=100, y1=100, x2=160, y2=220, velocity=(8.0, 1.0)),
    )
    cup_f2 = DetectedObject(
        id="cup_1",
        **{"class": "Cup"},
        label="Cup",
        bbox=BoundingBox(x1=125, y1=152, x2=145, y2=182, velocity=(7.5, 0.8)),
    )

    actions_f2 = detector.detect_actions([person_f2, cup_f2], frame_id=2, timestamp_s=1.0)
    verbs_f2 = [a.verb for a in actions_f2]
    assert "picked_up" in verbs_f2

    # Frame 3: Person continues carrying cup
    person_f3 = DetectedObject(
        id="person_1",
        **{"class": "Person"},
        label="Person",
        bbox=BoundingBox(x1=140, y1=100, x2=200, y2=220, velocity=(8.0, 0.0)),
    )
    cup_f3 = DetectedObject(
        id="cup_1",
        **{"class": "Cup"},
        label="Cup",
        bbox=BoundingBox(x1=165, y1=152, x2=185, y2=182, velocity=(8.0, 0.0)),
    )
    actions_f3 = detector.detect_actions([person_f3, cup_f3], frame_id=3, timestamp_s=1.5)
    verbs_f3 = [a.verb for a in actions_f3]
    assert "carrying" in verbs_f3

    # Frame 4: Person puts down cup (cup velocity drops to 0)
    person_f4 = DetectedObject(
        id="person_1",
        **{"class": "Person"},
        label="Person",
        bbox=BoundingBox(x1=160, y1=100, x2=220, y2=220, velocity=(5.0, 0.0)),
    )
    cup_f4 = DetectedObject(
        id="cup_1",
        **{"class": "Cup"},
        label="Cup",
        location="on counter",
        bbox=BoundingBox(x1=210, y1=152, x2=230, y2=182, velocity=(0.0, 0.0)),
    )
    actions_f4 = detector.detect_actions([person_f4, cup_f4], frame_id=4, timestamp_s=2.0)
    verbs_f4 = [a.verb for a in actions_f4]
    assert "placed" in verbs_f4


# ---------------------------------------------------------------------------
# 3. ActionRepository & Database Tests
# ---------------------------------------------------------------------------

def test_action_repository_crud(temp_db: WorldModelDB):
    # Setup base entities for foreign keys
    temp_db.rooms.upsert("Office", "office", frame_id=1)
    temp_db.objects.upsert(
        object_id="p_001",
        class_name="Person",
        label="Person",
        frame_id=1,
    )
    temp_db.objects.upsert(
        object_id="c_001",
        class_name="Cup",
        label="Cup",
        frame_id=1,
    )
    temp_db.frames.insert(
        frame_id=1,
        timestamp_s=0.5,
        room_id=None,
        object_count=2,
        raw_scene_json="{}",
        processing_time_ms=10.0,
    )

    aid = temp_db.actions.insert(
        frame_id=1,
        timestamp_s=0.5,
        actor_id="p_001",
        actor_label="Person",
        verb="picked_up",
        target_id="c_001",
        target_label="Cup",
        confidence=0.88,
        details={"location": "desk"},
    )
    assert aid is not None

    by_target = temp_db.actions.get_for_target("c_001")
    assert len(by_target) == 1
    assert by_target[0]["verb"] == "picked_up"

    by_actor = temp_db.actions.get_for_actor("p_001")
    assert len(by_actor) == 1

    by_frame = temp_db.actions.get_for_frame(1)
    assert len(by_frame) == 1

    by_verb = temp_db.actions.find_by_verb("picked_up")
    assert len(by_verb) == 1


# ---------------------------------------------------------------------------
# 4. WorldModelUpdater & Action Integration Tests
# ---------------------------------------------------------------------------

def test_updater_persists_actions_and_history(temp_db: WorldModelDB):
    updater = WorldModelUpdater(temp_db)

    # Frame 1 objects
    p_det = DetectedObject(
        id="actor_p",
        **{"class": "Person"},
        label="Person",
        bbox=BoundingBox(x1=50, y1=50, x2=100, y2=150),
    )
    cup_det = DetectedObject(
        id="target_cup",
        **{"class": "Cup"},
        label="Cup",
        bbox=BoundingBox(x1=60, y1=80, x2=80, y2=100),
    )

    action = Action(
        frame_id=1,
        timestamp_s=0.5,
        actor_id="actor_p",
        actor_label="Person",
        verb="picked_up",
        target_id="target_cup",
        target_label="Cup",
        confidence=0.85,
    )

    scene = SceneFrame(
        frame_id=1,
        timestamp_s=0.5,
        room="office",
        objects=[p_det, cup_det],
    )
    enriched = EnrichedScene(scene=scene, actions=[action])
    delta = ReconciliationDelta(frame_id=1, new_objects=[p_det, cup_det])
    belief_updates = [
        BeliefUpdate(
            object_id="actor_p",
            action="confirm",
            old_confidence=0.8,
            new_confidence=0.9,
            delta=0.1,
            reason="confirmed",
        ),
        BeliefUpdate(
            object_id="target_cup",
            action="confirm",
            old_confidence=0.8,
            new_confidence=0.9,
            delta=0.1,
            reason="confirmed",
        ),
    ]

    updater.apply(enriched, delta, belief_updates, processing_time_ms=15.0)

    # Assert action persisted in DB
    acts = temp_db.actions.get_for_target("target_cup")
    assert len(acts) == 1
    assert acts[0]["verb"] == "picked_up"

    # Assert history recorded
    hist = temp_db.history.for_object("target_cup")
    action_events = [h for h in hist if h["change_type"] == "action"]
    assert len(action_events) >= 1
    assert action_events[0]["field_name"] == "picked_up"


# ---------------------------------------------------------------------------
# 5. QueryEngine Causal Reasoning Tests
# ---------------------------------------------------------------------------

def test_query_engine_causal_reasoning(temp_db: WorldModelDB):
    temp_db.rooms.upsert("Office", "office", frame_id=1)
    temp_db.objects.upsert(
        object_id="person_10",
        class_name="Person",
        label="Person",
        frame_id=1,
    )
    temp_db.objects.upsert(
        object_id="cup_20",
        class_name="Cup",
        label="Cup",
        location="desk",
        frame_id=1,
    )
    temp_db.frames.insert(
        frame_id=1,
        timestamp_s=0.5,
        room_id=None,
        object_count=2,
        raw_scene_json="{}",
        processing_time_ms=10.0,
    )

    temp_db.actions.insert(
        frame_id=1,
        timestamp_s=0.5,
        actor_id="person_10",
        actor_label="Person",
        verb="picked_up",
        target_id="cup_20",
        target_label="Cup",
        confidence=0.88,
        details={"initial_location": "desk"},
    )

    engine = QueryEngine(temp_db)

    # Test Intent classification
    assert engine._classify_intent("Why did the cup move?") == QueryIntent.CAUSAL_EXPLANATION
    assert engine._classify_intent("Who picked up the cup?") == QueryIntent.CAUSAL_EXPLANATION

    # Test Query Execution
    res = engine.query("Why did the cup move?")
    assert res.query_type == QueryIntent.CAUSAL_EXPLANATION
    assert res.success is True
    assert "Person picked up the Cup" in res.natural_answer
    assert "frame 1" in res.natural_answer


# ---------------------------------------------------------------------------
# 6. REST API Tests
# ---------------------------------------------------------------------------

def test_actions_api_endpoints(temp_db: WorldModelDB):
    app = create_app()
    # Substitute db on app state and routers
    app.state.db = temp_db
    from api.endpoints import actions_router
    actions_router.db = temp_db

    temp_db.rooms.upsert("Lab", "lab", frame_id=1)
    temp_db.objects.upsert(object_id="p_api", class_name="Person", label="Person", frame_id=1)
    temp_db.objects.upsert(object_id="b_api", class_name="Bottle", label="Bottle", frame_id=1)
    temp_db.frames.insert(
        frame_id=2,
        timestamp_s=1.0,
        room_id=None,
        object_count=2,
        raw_scene_json="{}",
        processing_time_ms=10.0,
    )

    temp_db.actions.insert(
        frame_id=2,
        timestamp_s=1.0,
        actor_id="p_api",
        actor_label="Person",
        verb="carrying",
        target_id="b_api",
        target_label="Bottle",
    )

    client = TestClient(app)

    # GET /api/actions/list
    res_list = client.get("/api/actions/list")
    assert res_list.status_code == 200
    data_list = res_list.json()
    assert data_list["count"] >= 1
    assert data_list["actions"][0]["verb"] == "carrying"

    # GET /api/actions/target/b_api
    res_target = client.get("/api/actions/target/b_api")
    assert res_target.status_code == 200
    assert len(res_target.json()["actions"]) == 1

    # GET /api/actions/actor/p_api
    res_actor = client.get("/api/actions/actor/p_api")
    assert res_actor.status_code == 200
    assert len(res_actor.json()["actions"]) == 1
