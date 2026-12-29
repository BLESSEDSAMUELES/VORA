"""
tests/test_demo_mode.py — Public demo (VWM_MULTI_SESSION=true)

Each visitor gets a private world model, shared limits keep a small server usable,
and idle workspaces are cleaned up. These run the real app, cookies and databases;
only the neural networks are replaced, by a detector the tests control.
"""
import io
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import config as config_module
from api.endpoints import create_app
from api.runtime import SharedModels
from api.workspaces import COOKIE
from vision.cv_detector import CVDetection
from world_model.database import WorldModelDB

SAMPLE_OBJECT = "Samplechair"


class FakeDetector:
    """Finds one cup in every frame. `gate` lets a test hold a video job open."""

    _model_name = "fake"

    def __init__(self):
        self.gate = threading.Event()
        self.gate.set()

    def is_available(self):
        return True

    def detect(self, image):
        assert self.gate.wait(20), "test left the detector blocked"
        return [CVDetection(class_id=41, class_name="cup", confidence=0.9, x1=10, y1=10, x2=50, y2=50,
                            frame_width=image.width, frame_height=image.height)]


class FakeEmbedder:
    def extract_embedding(self, image, bbox):
        return [1.0, 0.0]


@pytest.fixture
def demo(tmp_path, monkeypatch):
    """demo(**settings) builds the app in demo mode; demo.visitor() is a new browser."""
    detector = FakeDetector()

    def load(self):
        self.cv_detector = self.video_detector = detector
        self.embedder = FakeEmbedder()
        return self.cv_detector, self.embedder

    monkeypatch.setattr(SharedModels, "get", load)
    base = config_module.AppConfig()

    def make(**settings):
        cfg = base.model_copy(update={
            "multi_session": True, "use_vlm": False,
            "sessions_dir": tmp_path / "sessions", "sample_dir": tmp_path / "sample",
            "db_path": tmp_path / "shared" / "world.db", "frames_dir": tmp_path / "shared" / "frames",
            "videos_dir": tmp_path / "shared" / "videos",
            "max_sessions": 10, "session_idle_minutes": 60, "new_sessions_per_hour": 0,
            "uploads_per_hour": 0, "max_concurrent_jobs": 0, "max_live_sessions": 0,
            "max_video_seconds": 0, "client_ip_header": "cf-connecting-ip", "live_min_interval_s": 0, **settings,
        })
        # The pre-analysed sample every new visitor starts from.
        sample = WorldModelDB(cfg.model_copy(update={"db_path": cfg.sample_dir / "world.db", "db_wal_mode": False}))
        sample.initialize()
        sample.frames.insert(frame_id=1, timestamp_s=0.0, room_id=None, object_count=1,
                             raw_scene_json="{}", processing_time_ms=1.0)
        sample.objects.upsert(object_id="s1", class_name=SAMPLE_OBJECT, label=SAMPLE_OBJECT, frame_id=1)
        (cfg.sample_dir / "frames").mkdir()
        (cfg.sample_dir / "frames" / "frame_0001_t0.0s.jpg").write_bytes(jpeg("green"))
        monkeypatch.setattr(config_module, "_config_instance", cfg)
        make.app = create_app()
        make.manager = make.app.state.manager
        make.config = cfg
        return make

    def visitor(ip="1.1.1.1"):
        client = TestClient(make.app, headers={"cf-connecting-ip": ip})
        client.get("/api/system/status")
        return client

    make.visitor, make.detector = visitor, detector
    yield make
    detector.gate.set()
    if hasattr(make, "manager"):                 # let jobs finish before tmp_path goes away
        for rt in list(make.manager._spaces.values()):
            wait_idle(rt)


def jpeg(color="gray", size=(64, 48)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "JPEG")
    return buf.getvalue()


def video(tmp_path, seconds=1.0, fps=5):
    path = tmp_path / f"clip_{seconds}.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for _ in range(int(seconds * fps)):
        out.write(np.full((48, 64, 3), 127, np.uint8))
    out.release()
    return path.read_bytes()


def upload(client, data, name="clip.mp4"):
    return client.post("/api/video/upload", files={"file": (name, data, "video/mp4")})


def labels(client):
    return {o["label"] for o in client.get("/api/world/objects").json()["objects"]}


def workspace(demo, client):
    return demo.manager._spaces[client.cookies[COOKIE]]


def wait_idle(rt, timeout=20):
    end = time.time() + timeout
    while rt._busy_with_job():
        assert time.time() < end, "video job did not finish"
        time.sleep(0.02)
    # The job's slot and uploaded file are released just after its status changes.
    end = time.time() + 3
    while rt._job is not None and any(rt.config.videos_dir.glob("*")) and time.time() < end:
        time.sleep(0.02)


# ---------------------------------------------------------------------------
# Privacy
# ---------------------------------------------------------------------------

def test_new_visitors_start_with_their_own_copy_of_the_sample(demo):
    demo()
    a, b = demo.visitor(), demo.visitor()
    assert a.cookies[COOKIE] != b.cookies[COOKIE]
    assert labels(a) == labels(b) == {SAMPLE_OBJECT}
    assert a.get("/api/frames/1/image").status_code == 200


def test_clear_only_affects_your_own_workspace(demo):
    demo()
    a, b = demo.visitor(), demo.visitor()
    assert a.post("/api/system/reset").json() == {"success": True}
    assert labels(a) == set()
    assert a.get("/api/frames/1/image").status_code == 404
    assert labels(b) == {SAMPLE_OBJECT}
    assert b.get("/api/frames/1/image").status_code == 200
    assert labels(demo.visitor()) == {SAMPLE_OBJECT}      # the sample itself is untouched


def test_uploads_and_camera_frames_stay_private(demo, tmp_path):
    demo()
    a, b, c = demo.visitor(), demo.visitor(), demo.visitor()
    assert upload(a, video(tmp_path)).status_code == 200
    wait_idle(workspace(demo, a))
    assert a.get("/api/system/status").json()["job"]["status"] == "done"

    sid = b.post("/api/live/start").json()["session_id"]
    assert c.post(f"/api/live/{sid}/frame", content=jpeg()).status_code == 410   # not C's camera
    frame = b.post(f"/api/live/{sid}/frame", content=jpeg("red")).json()

    assert labels(a) == {"Cup"}
    assert labels(b) == {SAMPLE_OBJECT, "Cup"}
    assert labels(c) == {SAMPLE_OBJECT}
    assert c.get(f"/api/frames/{frame['frame_id']}/image").status_code == 404
    assert c.get("/api/system/status").json()["job"] is None
    assert not (demo.config.db_path).exists()             # nothing went to a shared database


def test_exports_contain_only_your_own_objects(demo):
    demo()
    a, b = demo.visitor(), demo.visitor()
    workspace(demo, a).db.objects.upsert(object_id="x", class_name="Secretvase", label="Secretvase", frame_id=1)
    assert "Secretvase" in a.get("/api/visualization/export-graph").text
    other = b.get("/api/visualization/export-graph").text
    assert SAMPLE_OBJECT in other and "Secretvase" not in other


def test_uploaded_videos_are_deleted_after_analysis(demo, tmp_path):
    demo()
    a = demo.visitor()
    upload(a, video(tmp_path))
    rt = workspace(demo, a)
    wait_idle(rt)
    assert list(rt.config.videos_dir.iterdir()) == []


def test_cookie_is_private_and_forged_ids_get_a_fresh_workspace(demo):
    demo()
    r = TestClient(demo.app).get("/api/system/status", headers={"x-forwarded-proto": "https"})
    cookie = r.headers["set-cookie"].lower()
    assert all(flag in cookie for flag in ("httponly", "secure", "samesite=lax"))

    for bad in ("../../etc", "a" * 31, "G" * 32):
        r = TestClient(demo.app).get("/api/system/status", headers={"cookie": f"{COOKIE}={bad}"})
        assert r.status_code == 200 and COOKIE in r.cookies and r.cookies[COOKIE] != bad
    root = demo.config.sessions_dir
    assert {p.name for p in root.iterdir()} == set(demo.manager._spaces)


def test_health_probe_makes_no_workspace_and_paths_stay_hidden(demo):
    demo()
    r = TestClient(demo.app).get("/api/system/health")
    assert r.status_code == 200 and "set-cookie" not in r.headers
    assert demo.manager.count == 0
    assert "db_path" not in demo.visitor().get("/api/system/health").json()


# ---------------------------------------------------------------------------
# Limits
# ---------------------------------------------------------------------------

def test_long_videos_are_rejected_and_not_kept(demo, tmp_path):
    demo(max_video_seconds=2)
    a = demo.visitor()
    r = upload(a, video(tmp_path, seconds=4))
    assert r.status_code == 400 and "up to 2 seconds" in r.json()["detail"]
    assert list(workspace(demo, a).config.videos_dir.iterdir()) == []
    assert labels(a) == {SAMPLE_OBJECT}                   # a rejected upload clears nothing


def test_hourly_upload_limit_is_per_network_and_ignores_rejected_uploads(demo, tmp_path):
    demo(uploads_per_hour=1, max_video_seconds=2)
    a, same_ip, other_ip = demo.visitor("1.1.1.1"), demo.visitor("1.1.1.1"), demo.visitor("2.2.2.2")
    short = video(tmp_path)
    assert upload(a, video(tmp_path, seconds=4)).status_code == 400
    assert upload(a, short).status_code == 200            # the rejected one didn't count
    wait_idle(workspace(demo, a))
    assert upload(same_ip, short).status_code == 429
    assert upload(other_ip, short).status_code == 200
    wait_idle(workspace(demo, other_ip))
    demo.manager._uploads_per_ip._hits["1.1.1.1"][0] -= 3601      # an hour later
    assert upload(a, short).status_code == 200


def test_a_made_up_forwarded_address_does_not_dodge_the_limits(demo, tmp_path):
    demo(uploads_per_hour=1, new_sessions_per_hour=1)
    a = demo.visitor("1.1.1.1")
    assert upload(a, video(tmp_path)).status_code == 200
    wait_idle(workspace(demo, a))
    a.headers["x-forwarded-for"] = "203.0.113.7"
    assert upload(a, video(tmp_path)).status_code == 429
    fresh = TestClient(demo.app, headers=dict(a.headers))
    assert fresh.get("/api/system/status").status_code == 429


@pytest.mark.parametrize("header, sent, counted_as", [
    ("cf-connecting-ip", {"cf-connecting-ip": "1.1.1.1", "x-forwarded-for": "9.9.9.9"}, "1.1.1.1"),
    ("cf-connecting-ip", {"cf-connecting-ip": "2001:db8:1:2:aaaa::1"}, "2001:db8:1:2::/64"),
    ("", {"cf-connecting-ip": "9.9.9.9", "x-forwarded-for": "9.9.9.9"}, "testclient"),
])
def test_which_address_is_counted(demo, header, sent, counted_as):
    demo(client_ip_header=header, new_sessions_per_hour=5)
    TestClient(demo.app).get("/api/system/status", headers=sent)
    assert list(demo.manager._new_per_ip._hits) == [counted_as]


def test_only_so_many_videos_run_at_once(demo, tmp_path):
    demo(max_concurrent_jobs=1)
    a, b = demo.visitor(), demo.visitor()
    clip = video(tmp_path)
    demo.detector.gate.clear()                            # A's video keeps running
    assert upload(a, clip).status_code == 200
    r = upload(b, clip)
    assert r.status_code == 409 and "other visitors" in r.json()["detail"]
    assert labels(b) == {SAMPLE_OBJECT}
    demo.detector.gate.set()
    wait_idle(workspace(demo, a))
    assert upload(b, clip).status_code == 200             # the slot was given back


def test_camera_limit_and_abandoned_cameras(demo):
    demo(max_live_sessions=1)
    a, b = demo.visitor(), demo.visitor()
    sid = a.post("/api/live/start").json()["session_id"]
    assert b.post("/api/live/start").status_code == 409
    a.post(f"/api/live/{sid}/stop")
    assert b.post("/api/live/start").status_code == 200

    # B closes the tab without stopping: the slot must come back for A.
    assert a.post("/api/live/start").status_code == 409
    workspace(demo, b)._live.last_seen_at -= 31
    assert a.post("/api/live/start").status_code == 200


def test_camera_frames_sent_too_fast_are_refused(demo):
    demo(live_min_interval_s=30)
    a = demo.visitor()
    sid = a.post("/api/live/start").json()["session_id"]
    assert a.post(f"/api/live/{sid}/frame", content=jpeg()).status_code == 200
    assert a.post(f"/api/live/{sid}/frame", content=jpeg()).status_code == 429


def test_new_session_limit_is_per_network(demo):
    demo(new_sessions_per_hour=1)
    a = demo.visitor("1.1.1.1")
    blocked = TestClient(demo.app).get("/api/system/status", headers={"cf-connecting-ip": "1.1.1.1"})
    assert blocked.status_code == 429
    assert a.get("/api/system/status").status_code == 200           # existing visitors carry on
    ok = TestClient(demo.app).get("/api/system/status", headers={"cf-connecting-ip": "2.2.2.2"})
    assert ok.status_code == 200


# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------

def test_full_server_evicts_the_oldest_idle_visitor_but_never_a_busy_one(demo):
    demo(max_sessions=2)
    a, b = demo.visitor(), demo.visitor()
    a_id, b_id = a.cookies[COOKIE], b.cookies[COOKIE]
    a.post("/api/live/start")                             # A is oldest, but using the camera
    workspace(demo, a).last_used -= 100
    c = demo.visitor()
    assert set(demo.manager._spaces) == {a_id, c.cookies[COOKIE]}
    assert not (demo.config.sessions_dir / b_id).exists()

    c.post("/api/live/start")
    full = TestClient(demo.app).get("/api/system/status")
    assert full.status_code == 503 and "full" in full.json()["detail"]


def test_idle_workspaces_are_deleted(demo):
    demo(session_idle_minutes=10)
    idle, active, busy = demo.visitor(), demo.visitor(), demo.visitor()
    busy.post("/api/live/start")
    for v in (idle, busy):
        workspace(demo, v).last_used -= 601
    with demo.manager._lock:
        demo.manager._sweep_locked()
    kept = {active.cookies[COOKIE], busy.cookies[COOKIE]}
    assert set(demo.manager._spaces) == kept
    assert {p.name for p in Path(demo.config.sessions_dir).iterdir()} == kept
    assert labels(idle) == {SAMPLE_OBJECT}                # coming back starts afresh


def test_restart_clears_leftover_workspaces(demo):
    demo()
    leftover = demo.config.sessions_dir / ("0" * 32)
    leftover.mkdir()
    from api.workspaces import WorkspaceManager
    WorkspaceManager(demo.config)
    assert list(demo.config.sessions_dir.iterdir()) == []


def test_local_mode_has_one_world_model_and_no_cookie(demo):
    demo(multi_session=False)
    a, b = TestClient(demo.app), TestClient(demo.app)
    r = a.get("/api/system/status")
    assert "set-cookie" not in r.headers and r.json()["private"] is False
    demo.manager.get(None).db.objects.upsert(object_id="x", class_name="Vase", label="Vase", frame_id=1)
    assert labels(a) == labels(b) == {"Vase"}
