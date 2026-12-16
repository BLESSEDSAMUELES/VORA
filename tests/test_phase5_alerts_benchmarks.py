"""
tests/test_phase5_alerts_benchmarks.py — Automated Tests for Phase 5 Deliverables

Covers:
- AnomalyAlertEngine: Restricted zone security breach detection
- AnomalyAlertEngine: Unattended object detection across consecutive frames
- AnomalyAlertEngine: Rapid displacement anomaly detection
- AnomalyAlertEngine: Real-time listener callback subscription
- FastAPI /api/alerts/* endpoints (zones, recent, clear)
- BenchmarkRunner: Automated MOTA, IDF1, Re-ID, and VQA benchmark execution
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from fastapi.testclient import TestClient

from api.endpoints import create_app
from models.action import Action
from models.object import BoundingBox, DetectedObject
from tests.benchmark.benchmark_runner import BenchmarkRunner
from world_model.alert_engine import AnomalyAlert, AnomalyAlertEngine


# ---------------------------------------------------------------------------
# 1. AnomalyAlertEngine: Restricted Zone Breach Tests
# ---------------------------------------------------------------------------

def test_alert_engine_restricted_zone_breach():
    engine = AnomalyAlertEngine()
    engine.add_restricted_zone("ServerRoom", x1=100, y1=100, x2=200, y2=200, severity="critical")

    # Person outside zone
    person_outside = DetectedObject(
        id="p1",
        **{"class": "Person"},
        label="Person",
        bbox=BoundingBox(x1=20, y1=20, x2=50, y2=80),
    )
    alerts1 = engine.check_frame([person_outside], frame_id=1, timestamp_s=0.5)
    assert len(alerts1) == 0

    # Person enters zone
    person_inside = DetectedObject(
        id="p1",
        **{"class": "Person"},
        label="Person",
        bbox=BoundingBox(x1=120, y1=120, x2=160, y2=180),
    )
    alerts2 = engine.check_frame([person_inside], frame_id=2, timestamp_s=1.0)
    assert len(alerts2) == 1
    assert alerts2[0].alert_type == "zone_breach"
    assert alerts2[0].severity == "critical"
    assert "ServerRoom" in alerts2[0].message


# ---------------------------------------------------------------------------
# 2. AnomalyAlertEngine: Unattended Object Detection Tests
# ---------------------------------------------------------------------------

def test_alert_engine_unattended_object():
    engine = AnomalyAlertEngine(unattended_frames_threshold=3, unattended_distance_px=150.0)

    # Backpack at (300, 300)
    backpack = DetectedObject(
        id="bag_01",
        **{"class": "Backpack"},
        label="Backpack",
        bbox=BoundingBox(x1=290, y1=290, x2=320, y2=330),
    )
    # Person far away at (50, 50)
    person_far = DetectedObject(
        id="p1",
        **{"class": "Person"},
        label="Person",
        bbox=BoundingBox(x1=30, y1=30, x2=70, y2=100),
    )

    # Frame 1: alone, count=1
    alerts1 = engine.check_frame([backpack, person_far], frame_id=1, timestamp_s=0.5)
    assert len(alerts1) == 0

    # Frame 2: alone, count=2
    alerts2 = engine.check_frame([backpack, person_far], frame_id=2, timestamp_s=1.0)
    assert len(alerts2) == 0

    # Frame 3: reaches threshold of 3 -> triggers unattended_object alert!
    alerts3 = engine.check_frame([backpack, person_far], frame_id=3, timestamp_s=1.5)
    assert len(alerts3) == 1
    assert alerts3[0].alert_type == "unattended_object"
    assert alerts3[0].severity == "high"
    assert "Backpack" in alerts3[0].message


# ---------------------------------------------------------------------------
# 3. AnomalyAlertEngine: Rapid Displacement Tests
# ---------------------------------------------------------------------------

def test_alert_engine_rapid_displacement():
    engine = AnomalyAlertEngine(rapid_displacement_speed=30.0)

    # Laptop moving very fast with velocity (40.0, 0.0) without carrier action
    laptop = DetectedObject(
        id="lap_01",
        **{"class": "Laptop"},
        label="Laptop",
        bbox=BoundingBox(x1=100, y1=100, x2=150, y2=140),
        velocity=(40.0, 0.0),
    )

    alerts = engine.check_frame([laptop], frame_id=1, timestamp_s=0.5, actions=[])
    assert len(alerts) == 1
    assert alerts[0].alert_type == "rapid_displacement"
    assert "Laptop" in alerts[0].message

    # If carrier action is present, rapid displacement should NOT be an anomaly
    action = Action(
        frame_id=2,
        timestamp_s=1.0,
        actor_id="p1",
        actor_label="Person",
        verb="carrying",
        target_id="lap_01",
        target_label="Laptop",
    )
    alerts_carried = engine.check_frame([laptop], frame_id=2, timestamp_s=1.0, actions=[action])
    assert len(alerts_carried) == 0


# ---------------------------------------------------------------------------
# 4. AnomalyAlertEngine: Listener Subscription Tests
# ---------------------------------------------------------------------------

def test_alert_engine_subscription():
    engine = AnomalyAlertEngine()
    engine.add_restricted_zone("Vault", 0, 0, 100, 100)

    emitted_alerts = []
    engine.subscribe(lambda a: emitted_alerts.append(a))

    person = DetectedObject(
        id="p_intruder",
        **{"class": "Person"},
        label="Person",
        bbox=BoundingBox(x1=10, y1=10, x2=50, y2=50),
    )
    engine.check_frame([person], frame_id=1, timestamp_s=0.5)

    assert len(emitted_alerts) == 1
    assert emitted_alerts[0].alert_type == "zone_breach"


# ---------------------------------------------------------------------------
# 5. REST API /api/alerts/* Endpoints Tests
# ---------------------------------------------------------------------------

def test_alerts_api_endpoints():
    app = create_app()
    client = TestClient(app)

    # 1. POST /api/alerts/zones
    res_zone = client.post("/api/alerts/zones", json={
        "name": "Armory",
        "x1": 50.0,
        "y1": 50.0,
        "x2": 250.0,
        "y2": 250.0,
        "severity": "critical",
    })
    assert res_zone.status_code == 200
    assert res_zone.json()["success"] is True

    # 2. GET /api/alerts/zones
    res_list = client.get("/api/alerts/zones")
    assert res_list.status_code == 200
    zones = res_list.json()["zones"]
    assert any(z["name"] == "Armory" for z in zones)

    # 3. GET /api/alerts/recent
    res_recent = client.get("/api/alerts/recent")
    assert res_recent.status_code == 200
    assert "alerts" in res_recent.json()

    # 4. POST /api/alerts/clear
    res_clear = client.post("/api/alerts/clear")
    assert res_clear.status_code == 200
    assert res_clear.json()["success"] is True


# ---------------------------------------------------------------------------
# 6. Benchmark Runner Execution Test
# ---------------------------------------------------------------------------

def test_benchmark_runner_full_suite(tmp_path: Path):
    runner = BenchmarkRunner(output_dir=tmp_path)
    report = runner.run_full_benchmark()

    assert "tracking" in report
    assert "reid" in report
    assert "vqa" in report
    assert report["tracking"]["mota"] > 0.70
    assert report["tracking"]["idf1"] > 0.80
    assert report["reid"]["reid_top1_recall"] >= 0.90
    assert report["vqa"]["intent_accuracy"] == 1.0
    assert report["overall_score"] >= 80.0

    # Ensure scorecard and JSON files were written
    assert (tmp_path / "benchmark_report.json").exists()
    assert (tmp_path / "benchmark_scorecard.md").exists()
