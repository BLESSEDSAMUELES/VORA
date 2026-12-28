"""
tests/test_transaction.py — One connection and one commit per frame

WorldModelDB.transaction() must keep the repositories' behaviour while sharing a
connection: all-or-nothing, invisible until committed, one failed call contained.
"""
import sqlite3
import threading

import pytest

from config import get_config
from world_model.database import WorldModelDB


@pytest.fixture
def db(tmp_path):
    db = WorldModelDB(get_config().model_copy(update={"db_path": tmp_path / "w.db"}))
    db.initialize()
    return db


def _rooms(db):
    return [r["name"] for r in db.rooms.list_all()]


def test_commits_everything_on_one_connection(db, monkeypatch):
    opened = []
    connect = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: opened.append(1) or connect(*a, **k))
    with db.transaction():
        db.rooms.upsert("Lab", "lab", frame_id=1)
        with db.transaction():                       # nesting joins the outer one
            db.rooms.upsert("Office", "office", frame_id=1)
        assert _rooms(db) == ["Lab", "Office"]       # sees its own writes
    assert len(opened) == 1
    assert _rooms(db) == ["Lab", "Office"]


def test_error_rolls_back_the_whole_block(db):
    with pytest.raises(RuntimeError):
        with db.transaction():
            db.rooms.upsert("Lab", "lab", frame_id=1)
            raise RuntimeError("frame failed")
    assert _rooms(db) == []
    db.rooms.upsert("Office", "office", frame_id=2)  # still usable afterwards
    assert _rooms(db) == ["Office"]


def test_failed_call_undoes_only_itself(db):
    with db.transaction():
        db.rooms.upsert("Lab", "lab", frame_id=1)
        with pytest.raises(sqlite3.Error):
            with db.get_manager()._sync_connection() as conn:
                conn.execute("UPDATE rooms SET type='changed'")
                conn.execute("INSERT INTO no_such_table VALUES (1)")
        db.rooms.upsert("Office", "office", frame_id=1)
    assert _rooms(db) == ["Lab", "Office"]
    assert db.rooms.list_all()[0]["type"] == "lab"


def test_other_threads_see_nothing_until_commit(db):
    seen = []

    def read():
        t = threading.Thread(target=lambda: seen.append(_rooms(db)))
        t.start()
        t.join(10)

    with db.transaction():
        db.rooms.upsert("Lab", "lab", frame_id=1)
        read()
    read()
    assert seen == [[], ["Lab"]]
