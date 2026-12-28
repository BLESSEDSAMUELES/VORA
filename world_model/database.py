"""
world_model/database.py — SQLite Repository Layer

WHY THIS EXISTS:
    All raw SQL is encapsulated here. Business logic never touches SQL strings.
    Repository Pattern: each entity has its own Repository class.
    This makes the DB swappable (e.g., PostgreSQL) without touching business logic.

    WAL mode is enabled for concurrent reads during live frame processing.
    All writes use atomic transactions to guarantee consistency.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import uuid
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncGenerator, Generator, List, Optional

import aiosqlite

from config import AppConfig, get_config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Schema DDL
# ---------------------------------------------------------------------------

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

-- -----------------------------------------------------------------------
-- rooms: discovered room entities
-- -----------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS rooms (
    room_id      TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    type         TEXT,
    confidence   REAL DEFAULT 1.0,
    first_seen   INTEGER NOT NULL,
    last_seen    INTEGER NOT NULL,
    last_updated INTEGER NOT NULL,
    attributes   TEXT DEFAULT '{}'
);

-- -----------------------------------------------------------------------
-- objects: THE CURRENT WORLD STATE (one row per object — never duplicated)
-- -----------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS objects (
    object_id    TEXT PRIMARY KEY,
    class        TEXT NOT NULL,
    label        TEXT,
    room_id      TEXT REFERENCES rooms(room_id),
    location     TEXT,
    bbox_x1      REAL,
    bbox_y1      REAL,
    bbox_x2      REAL,
    bbox_y2      REAL,
    confidence   REAL DEFAULT 0.5,
    status       TEXT DEFAULT 'present',
    first_seen   INTEGER NOT NULL,
    last_seen    INTEGER NOT NULL,
    last_updated INTEGER NOT NULL,
    attributes   TEXT DEFAULT '{}'
);

-- -----------------------------------------------------------------------
-- relationships: current relationships (non-duplicating)
-- ONE current relation per object pair (stored in canonical order)
-- -----------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS relationships (
    rel_id       TEXT PRIMARY KEY,
    subject_id   TEXT NOT NULL REFERENCES objects(object_id),
    predicate    TEXT NOT NULL,
    object_id    TEXT NOT NULL REFERENCES objects(object_id),
    confidence   REAL DEFAULT 0.5,
    status       TEXT DEFAULT 'active',
    first_seen   INTEGER NOT NULL,
    last_seen    INTEGER NOT NULL,
    last_updated INTEGER NOT NULL,
    UNIQUE(subject_id, object_id)
);

-- -----------------------------------------------------------------------
-- frames: lightweight metadata log for each processed frame
-- -----------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS frames (
    frame_id           INTEGER PRIMARY KEY,
    timestamp_s        REAL NOT NULL,
    processed_at       TEXT NOT NULL,
    room_id            TEXT REFERENCES rooms(room_id),
    object_count       INTEGER DEFAULT 0,
    raw_scene_json     TEXT,
    processing_time_ms REAL
);

-- -----------------------------------------------------------------------
-- observations: raw per-frame evidence (append-only log)
-- -----------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS observations (
    obs_id      TEXT PRIMARY KEY,
    frame_id    INTEGER NOT NULL REFERENCES frames(frame_id),
    object_id   TEXT,
    class       TEXT NOT NULL,
    location    TEXT,
    confidence  REAL,
    bbox        TEXT,
    attributes  TEXT DEFAULT '{}',
    observed_at TEXT NOT NULL
);

-- -----------------------------------------------------------------------
-- beliefs: one row per object — confidence scoring metadata
-- -----------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS beliefs (
    belief_id           TEXT PRIMARY KEY,
    object_id           TEXT UNIQUE NOT NULL REFERENCES objects(object_id),
    confirmation_count  INTEGER DEFAULT 1,
    contradiction_count INTEGER DEFAULT 0,
    confidence          REAL DEFAULT 0.5,
    last_confirmed      INTEGER,
    last_contradicted   INTEGER,
    is_uncertain        INTEGER DEFAULT 0,
    decay_rate          REAL DEFAULT 0.05
);

-- -----------------------------------------------------------------------
-- world_state: snapshot of the full world model at each frame
-- -----------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS world_state (
    snapshot_id   TEXT PRIMARY KEY,
    frame_id      INTEGER NOT NULL REFERENCES frames(frame_id),
    snapshot_json TEXT NOT NULL,
    created_at    TEXT NOT NULL
);

-- -----------------------------------------------------------------------
-- history: immutable change log (enables temporal queries)
-- -----------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS history (
    history_id  TEXT PRIMARY KEY,
    frame_id    INTEGER NOT NULL REFERENCES frames(frame_id),
    object_id   TEXT,
    change_type TEXT NOT NULL,
    field_name  TEXT,
    old_value   TEXT,
    new_value   TEXT,
    recorded_at TEXT NOT NULL
);

-- -----------------------------------------------------------------------
-- attributes: normalized key-value store for searchable attributes
-- -----------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS attributes (
    attr_id      TEXT PRIMARY KEY,
    object_id    TEXT NOT NULL REFERENCES objects(object_id),
    key          TEXT NOT NULL,
    value        TEXT NOT NULL,
    confidence   REAL DEFAULT 1.0,
    last_updated INTEGER,
    UNIQUE(object_id, key)
);

-- -----------------------------------------------------------------------
-- actions: Human-Object Interactions (HOI) & spatiotemporal events
-- -----------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS actions (
    action_id    TEXT PRIMARY KEY,
    frame_id     INTEGER NOT NULL REFERENCES frames(frame_id),
    timestamp_s  REAL NOT NULL,
    actor_id     TEXT NOT NULL REFERENCES objects(object_id),
    actor_label  TEXT NOT NULL,
    verb         TEXT NOT NULL,
    target_id    TEXT NOT NULL REFERENCES objects(object_id),
    target_label TEXT NOT NULL,
    confidence   REAL DEFAULT 0.8,
    details      TEXT DEFAULT '{}'
);

-- -----------------------------------------------------------------------
-- Indexes for query performance
-- -----------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_objects_class      ON objects(class);
CREATE INDEX IF NOT EXISTS idx_objects_status     ON objects(status);
CREATE INDEX IF NOT EXISTS idx_objects_room       ON objects(room_id);
CREATE INDEX IF NOT EXISTS idx_objects_location   ON objects(location);
CREATE INDEX IF NOT EXISTS idx_relationships_subj ON relationships(subject_id);
CREATE INDEX IF NOT EXISTS idx_relationships_obj  ON relationships(object_id);
CREATE INDEX IF NOT EXISTS idx_history_frame      ON history(frame_id);
CREATE INDEX IF NOT EXISTS idx_history_object     ON history(object_id);
CREATE INDEX IF NOT EXISTS idx_history_change     ON history(change_type);
CREATE INDEX IF NOT EXISTS idx_beliefs_confidence ON beliefs(confidence);
CREATE INDEX IF NOT EXISTS idx_observations_frame ON observations(frame_id);
CREATE INDEX IF NOT EXISTS idx_attributes_object  ON attributes(object_id);
CREATE INDEX IF NOT EXISTS idx_actions_frame      ON actions(frame_id);
CREATE INDEX IF NOT EXISTS idx_actions_actor      ON actions(actor_id);
CREATE INDEX IF NOT EXISTS idx_actions_target     ON actions(target_id);
CREATE INDEX IF NOT EXISTS idx_actions_verb       ON actions(verb);
"""


# ---------------------------------------------------------------------------
# Database Connection Manager
# ---------------------------------------------------------------------------

class _Connection(sqlite3.Connection):
    """A connection whose commit() can be deferred while it's shared by a transaction()."""

    defer_commit = False

    def commit(self) -> None:
        if not self.defer_commit:
            super().commit()


class DatabaseManager:
    """
    Manages sync and async SQLite connections.

    Sync connections used for: migrations, tests.
    Async connections used for: live frame processing pipeline.
    """

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self._config = config or get_config()
        self._db_path = self._config.db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()     # .conn: this thread's open transaction()

    # ------------------------------------------------------------------
    # Schema bootstrap
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        """Create all tables + indexes. Idempotent (safe to call multiple times)."""
        with self._sync_connection() as conn:
            self._migrate_relationships(conn)
            conn.executescript(SCHEMA_SQL)
            conn.commit()
        logger.info("Database initialized at %s", self._db_path)

    @staticmethod
    def _migrate_relationships(conn: sqlite3.Connection) -> None:
        """
        Older databases keyed relationships by (subject, predicate), which let
        contradictory rows pile up. Rebuild the table keyed by object pair; the
        old rows can't be trusted, so they are dropped and rebuilt as frames
        are processed.
        """
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='relationships'"
        ).fetchone()
        if row and "UNIQUE(subject_id, predicate)" in (row[0] or ""):
            logger.info("Migrating relationships table to one row per object pair")
            conn.execute("DROP TABLE relationships")
            conn.commit()

    # ------------------------------------------------------------------
    # Sync context manager (tests / migrations)
    # ------------------------------------------------------------------

    @contextmanager
    def transaction(self) -> Generator[None, None, None]:
        """
        Run everything this thread does to the database on one connection, in one
        transaction: committed at the end, or rolled back as a whole on an error.

        Repositories need no changes: inside this block `_sync_connection()` hands
        them the shared connection and their own commits are deferred. Opening,
        committing and closing per call costs far more than the queries themselves.
        """
        if getattr(self._local, "conn", None) is not None:    # already in one
            yield
            return
        with self._open() as conn:
            # IMMEDIATE takes the write lock up front, so a write can't fail later
            # because another connection committed after our first read.
            conn.execute("BEGIN IMMEDIATE")
            conn.defer_commit = True
            self._local.conn = conn
            try:
                yield
            except BaseException:
                conn.rollback()
                raise
            else:
                conn.defer_commit = False
                conn.commit()
            finally:
                self._local.conn = None

    @contextmanager
    def _sync_connection(self) -> Generator[sqlite3.Connection, None, None]:
        shared = getattr(self._local, "conn", None)
        if shared is None:
            with self._open() as conn:
                yield conn
            return
        # Inside transaction(): a failed call undoes only its own writes, as it
        # would on a connection of its own.
        shared.execute("SAVEPOINT repo_call")
        try:
            yield shared
        except BaseException:
            shared.execute("ROLLBACK TO repo_call")
            raise
        finally:
            shared.execute("RELEASE repo_call")

    @contextmanager
    def _open(self) -> Generator["_Connection", None, None]:
        conn = sqlite3.connect(
            str(self._db_path),
            timeout=self._config.db_timeout_s,
            detect_types=sqlite3.PARSE_DECLTYPES,
            factory=_Connection,
        )
        conn.row_factory = sqlite3.Row
        if self._config.db_wal_mode:
            conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Async context manager (live pipeline)
    # ------------------------------------------------------------------

    @asynccontextmanager
    async def _async_connection(self) -> AsyncGenerator[aiosqlite.Connection, None]:
        async with aiosqlite.connect(
            str(self._db_path),
            timeout=self._config.db_timeout_s,
        ) as conn:
            conn.row_factory = aiosqlite.Row
            if self._config.db_wal_mode:
                await conn.execute("PRAGMA journal_mode=WAL;")
            await conn.execute("PRAGMA foreign_keys=ON;")
            yield conn


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _new_id() -> str:
    """Generate a compact UUID4 primary key."""
    return str(uuid.uuid4())


def _now_iso() -> str:
    """UTC ISO-8601 timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, default=str)


# ---------------------------------------------------------------------------
# Repository: Rooms
# ---------------------------------------------------------------------------

class RoomRepository:
    """CRUD for the rooms table."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def upsert(
        self,
        name: str,
        room_type: Optional[str],
        frame_id: int,
        confidence: float = 1.0,
        attributes: Optional[dict] = None,
    ) -> str:
        """
        Insert or update a room record.
        Returns the room_id.
        """
        with self._db._sync_connection() as conn:
            existing = conn.execute(
                "SELECT room_id FROM rooms WHERE name = ?", (name,)
            ).fetchone()

            if existing:
                room_id = existing["room_id"]
                conn.execute(
                    """
                    UPDATE rooms SET
                        type=?, confidence=?, last_seen=?, last_updated=?, attributes=?
                    WHERE room_id=?
                    """,
                    (room_type, confidence, frame_id, frame_id,
                     _json_dumps(attributes or {}), room_id),
                )
            else:
                room_id = _new_id()
                conn.execute(
                    """
                    INSERT INTO rooms
                        (room_id, name, type, confidence, first_seen, last_seen,
                         last_updated, attributes)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (room_id, name, room_type, confidence, frame_id, frame_id,
                     frame_id, _json_dumps(attributes or {})),
                )
            conn.commit()
        return room_id

    def get_by_name(self, name: str) -> Optional[dict]:
        with self._db._sync_connection() as conn:
            row = conn.execute(
                "SELECT * FROM rooms WHERE name = ?", (name,)
            ).fetchone()
            return dict(row) if row else None

    def list_all(self) -> List[dict]:
        with self._db._sync_connection() as conn:
            rows = conn.execute("SELECT * FROM rooms").fetchall()
            return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Repository: Objects
# ---------------------------------------------------------------------------

class ObjectRepository:
    """
    CRUD for the objects table — the heart of the world model.

    NEVER does a plain INSERT without checking for existence first.
    All writes go through upsert() to guarantee no duplication.
    """

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def upsert(
        self,
        object_id: str,
        class_name: str,
        label: str,
        frame_id: int,
        room_id: Optional[str] = None,
        location: Optional[str] = None,
        bbox: Optional[tuple] = None,
        confidence: float = 0.5,
        status: str = "present",
        attributes: Optional[dict] = None,
    ) -> str:
        """
        Insert or update an object in the world model.
        Returns the object_id.
        """
        bbox_x1, bbox_y1, bbox_x2, bbox_y2 = bbox if bbox else (None, None, None, None)
        attrs_json = _json_dumps(attributes or {})

        with self._db._sync_connection() as conn:
            existing = conn.execute(
                "SELECT object_id, first_seen FROM objects WHERE object_id = ?",
                (object_id,)
            ).fetchone()

            if existing:
                conn.execute(
                    """
                    UPDATE objects SET
                        class=?, label=?, room_id=?, location=?,
                        bbox_x1=?, bbox_y1=?, bbox_x2=?, bbox_y2=?,
                        confidence=?, status=?,
                        last_seen=?, last_updated=?, attributes=?
                    WHERE object_id=?
                    """,
                    (class_name, label, room_id, location,
                     bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                     confidence, status,
                     frame_id, frame_id, attrs_json,
                     object_id),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO objects
                        (object_id, class, label, room_id, location,
                         bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                         confidence, status,
                         first_seen, last_seen, last_updated, attributes)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (object_id, class_name, label, room_id, location,
                     bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                     confidence, status,
                     frame_id, frame_id, frame_id, attrs_json),
                )
            conn.commit()
        return object_id

    def get_by_id(self, object_id: str) -> Optional[dict]:
        with self._db._sync_connection() as conn:
            row = conn.execute(
                "SELECT * FROM objects WHERE object_id = ?", (object_id,)
            ).fetchone()
            return dict(row) if row else None

    def find_by_class(self, class_name: str, status: Optional[str] = "present") -> List[dict]:
        with self._db._sync_connection() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM objects WHERE class = ? AND status = ?",
                    (class_name, status),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM objects WHERE class = ?",
                    (class_name,),
                ).fetchall()
            return [dict(r) for r in rows]

    def find_by_location(self, location: str) -> List[dict]:
        with self._db._sync_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM objects WHERE location LIKE ? AND status='present'",
                (f"%{location}%",),
            ).fetchall()
            return [dict(r) for r in rows]

    def find_by_room(self, room_id: str) -> List[dict]:
        with self._db._sync_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM objects WHERE room_id = ? AND status='present'",
                (room_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_present(self) -> List[dict]:
        with self._db._sync_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM objects WHERE status='present' ORDER BY last_seen DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def list_absent(self) -> List[dict]:
        with self._db._sync_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM objects WHERE status IN ('absent','uncertain')"
            ).fetchall()
            return [dict(r) for r in rows]

    def list_all(self) -> List[dict]:
        with self._db._sync_connection() as conn:
            rows = conn.execute("SELECT * FROM objects ORDER BY class").fetchall()
            return [dict(r) for r in rows]

    def update_status(self, object_id: str, status: str, frame_id: int) -> None:
        with self._db._sync_connection() as conn:
            conn.execute(
                "UPDATE objects SET status=?, last_updated=? WHERE object_id=?",
                (status, frame_id, object_id),
            )
            conn.commit()

    def update_confidence(self, object_id: str, confidence: float, frame_id: int) -> None:
        with self._db._sync_connection() as conn:
            conn.execute(
                "UPDATE objects SET confidence=?, last_updated=? WHERE object_id=?",
                (confidence, frame_id, object_id),
            )
            conn.commit()

    def search_by_class_fuzzy(self, query: str, status: Optional[str] = "present") -> List[dict]:
        """Broad search — returns all objects where class contains query substring."""
        with self._db._sync_connection() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM objects WHERE class LIKE ? AND status=?",
                    (f"%{query}%", status),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM objects WHERE class LIKE ?",
                    (f"%{query}%",),
                ).fetchall()
            return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Repository: Relationships
# ---------------------------------------------------------------------------

class RelationshipRepository:
    """
    CRUD for the relationships table.

    Key invariant: UNIQUE(subject_id, predicate) ensures no duplicate relations.
    When a relationship changes (e.g., Bottle moves from Table→Shelf),
    the old row is REPLACED, not appended.
    """

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def upsert(
        self,
        subject_id: str,
        predicate: str,
        object_id: str,
        frame_id: int,
        confidence: float = 0.5,
    ) -> str:
        """Set the current relation for the (subject, object) pair."""
        with self._db._sync_connection() as conn:
            existing = conn.execute(
                "SELECT rel_id FROM relationships WHERE subject_id=? AND object_id=?",
                (subject_id, object_id),
            ).fetchone()

            if existing:
                rel_id = existing["rel_id"]
                conn.execute(
                    """
                    UPDATE relationships SET
                        predicate=?, confidence=?, status='active',
                        last_seen=?, last_updated=?
                    WHERE rel_id=?
                    """,
                    (predicate, confidence, frame_id, frame_id, rel_id),
                )
            else:
                rel_id = _new_id()
                conn.execute(
                    """
                    INSERT INTO relationships
                        (rel_id, subject_id, predicate, object_id, confidence,
                         status, first_seen, last_seen, last_updated)
                    VALUES (?, ?, ?, ?, ?, 'active', ?, ?, ?)
                    """,
                    (rel_id, subject_id, predicate, object_id, confidence,
                     frame_id, frame_id, frame_id),
                )
            conn.commit()
        return rel_id

    def get_for_subject(self, subject_id: str) -> List[dict]:
        with self._db._sync_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM relationships WHERE subject_id=? AND status='active'",
                (subject_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_active(self) -> List[dict]:
        with self._db._sync_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM relationships WHERE status='active'"
            ).fetchall()
            return [dict(r) for r in rows]

    def deactivate(self, rel_id: str, frame_id: int) -> None:
        with self._db._sync_connection() as conn:
            conn.execute(
                "UPDATE relationships SET status='inactive', last_updated=? WHERE rel_id=?",
                (frame_id, rel_id),
            )
            conn.commit()


# ---------------------------------------------------------------------------
# Repository: Frames
# ---------------------------------------------------------------------------

class FrameRepository:
    """Lightweight log of every processed frame."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def insert(
        self,
        frame_id: int,
        timestamp_s: float,
        room_id: Optional[str],
        object_count: int,
        raw_scene_json: str,
        processing_time_ms: float,
    ) -> int:
        with self._db._sync_connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO frames
                    (frame_id, timestamp_s, processed_at, room_id,
                     object_count, raw_scene_json, processing_time_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (frame_id, timestamp_s, _now_iso(), room_id,
                 object_count, raw_scene_json, processing_time_ms),
            )
            conn.commit()
        return frame_id

    def get_latest(self) -> Optional[dict]:
        with self._db._sync_connection() as conn:
            row = conn.execute(
                "SELECT * FROM frames ORDER BY frame_id DESC LIMIT 1"
            ).fetchone()
            return dict(row) if row else None

    def get_by_id(self, frame_id: int) -> Optional[dict]:
        with self._db._sync_connection() as conn:
            row = conn.execute(
                "SELECT * FROM frames WHERE frame_id=?", (frame_id,)
            ).fetchone()
            return dict(row) if row else None


# ---------------------------------------------------------------------------
# Repository: Observations
# ---------------------------------------------------------------------------

class ObservationRepository:
    """Append-only log of raw frame observations."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def insert(
        self,
        frame_id: int,
        class_name: str,
        object_id: Optional[str],
        location: Optional[str],
        confidence: float,
        bbox: Optional[list],
        attributes: Optional[dict],
    ) -> str:
        obs_id = _new_id()
        with self._db._sync_connection() as conn:
            conn.execute(
                """
                INSERT INTO observations
                    (obs_id, frame_id, object_id, class, location,
                     confidence, bbox, attributes, observed_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (obs_id, frame_id, object_id, class_name, location,
                 confidence, _json_dumps(bbox or []),
                 _json_dumps(attributes or {}), _now_iso()),
            )
            conn.commit()
        return obs_id


# ---------------------------------------------------------------------------
# Repository: Beliefs
# ---------------------------------------------------------------------------

class BeliefRepository:
    """Manages the belief confidence table."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def upsert(
        self,
        object_id: str,
        confidence: float,
        confirmation_count: int,
        contradiction_count: int,
        is_uncertain: bool,
        last_confirmed: Optional[int],
        last_contradicted: Optional[int],
        decay_rate: float,
    ) -> str:
        with self._db._sync_connection() as conn:
            existing = conn.execute(
                "SELECT belief_id FROM beliefs WHERE object_id=?", (object_id,)
            ).fetchone()

            if existing:
                belief_id = existing["belief_id"]
                conn.execute(
                    """
                    UPDATE beliefs SET
                        confidence=?, confirmation_count=?, contradiction_count=?,
                        is_uncertain=?, last_confirmed=?, last_contradicted=?,
                        decay_rate=?
                    WHERE object_id=?
                    """,
                    (confidence, confirmation_count, contradiction_count,
                     int(is_uncertain), last_confirmed, last_contradicted,
                     decay_rate, object_id),
                )
            else:
                belief_id = _new_id()
                conn.execute(
                    """
                    INSERT INTO beliefs
                        (belief_id, object_id, confidence, confirmation_count,
                         contradiction_count, is_uncertain, last_confirmed,
                         last_contradicted, decay_rate)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (belief_id, object_id, confidence, confirmation_count,
                     contradiction_count, int(is_uncertain), last_confirmed,
                     last_contradicted, decay_rate),
                )
            conn.commit()
        return belief_id

    def get_by_object(self, object_id: str) -> Optional[dict]:
        with self._db._sync_connection() as conn:
            row = conn.execute(
                "SELECT * FROM beliefs WHERE object_id=?", (object_id,)
            ).fetchone()
            return dict(row) if row else None

    def get_low_confidence(self, threshold: float = 0.3) -> List[dict]:
        with self._db._sync_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM beliefs WHERE confidence < ?", (threshold,)
            ).fetchall()
            return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Repository: History
# ---------------------------------------------------------------------------

class HistoryRepository:
    """Append-only change log — enables temporal queries."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def record(
        self,
        frame_id: int,
        change_type: str,
        object_id: Optional[str] = None,
        field_name: Optional[str] = None,
        old_value: Optional[str] = None,
        new_value: Optional[str] = None,
    ) -> str:
        history_id = _new_id()
        with self._db._sync_connection() as conn:
            conn.execute(
                """
                INSERT INTO history
                    (history_id, frame_id, object_id, change_type,
                     field_name, old_value, new_value, recorded_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (history_id, frame_id, object_id, change_type,
                 field_name, old_value, new_value, _now_iso()),
            )
            conn.commit()
        return history_id

    def since_frame(self, since_frame_id: int) -> List[dict]:
        with self._db._sync_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM history WHERE frame_id > ? ORDER BY frame_id ASC",
                (since_frame_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def for_object(self, object_id: str) -> List[dict]:
        with self._db._sync_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM history WHERE object_id=? ORDER BY frame_id ASC",
                (object_id,),
            ).fetchall()
            return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Repository: WorldState Snapshots
# ---------------------------------------------------------------------------

class WorldStateRepository:
    """Stores full world model snapshots per frame."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def save_snapshot(self, frame_id: int, snapshot: dict) -> str:
        snapshot_id = _new_id()
        with self._db._sync_connection() as conn:
            conn.execute(
                """
                INSERT INTO world_state (snapshot_id, frame_id, snapshot_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (snapshot_id, frame_id, _json_dumps(snapshot), _now_iso()),
            )
            conn.commit()
        return snapshot_id

    def get_latest(self) -> Optional[dict]:
        with self._db._sync_connection() as conn:
            row = conn.execute(
                "SELECT * FROM world_state ORDER BY frame_id DESC LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            d = dict(row)
            d["snapshot"] = json.loads(d["snapshot_json"])
            return d

    def get_at_frame(self, frame_id: int) -> Optional[dict]:
        with self._db._sync_connection() as conn:
            row = conn.execute(
                "SELECT * FROM world_state WHERE frame_id <= ? ORDER BY frame_id DESC LIMIT 1",
                (frame_id,),
            ).fetchone()
            if row is None:
                return None
            d = dict(row)
            d["snapshot"] = json.loads(d["snapshot_json"])
            return d


# ---------------------------------------------------------------------------
# Repository: Actions (HOI & Kinematics)
# ---------------------------------------------------------------------------

class ActionRepository:
    """Stores and queries Human-Object Interactions and kinematic events."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def insert(
        self,
        frame_id: int,
        timestamp_s: float,
        actor_id: str,
        actor_label: str,
        verb: str,
        target_id: str,
        target_label: str,
        confidence: float = 0.8,
        details: Optional[dict] = None,
        action_id: Optional[str] = None,
    ) -> str:
        aid = action_id or _new_id()
        det_json = _json_dumps(details or {})
        with self._db._sync_connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO actions
                    (action_id, frame_id, timestamp_s, actor_id, actor_label,
                     verb, target_id, target_label, confidence, details)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (aid, frame_id, timestamp_s, actor_id, actor_label,
                 verb, target_id, target_label, confidence, det_json),
            )
            conn.commit()
        return aid

    def get_for_target(self, target_id: str) -> List[dict]:
        with self._db._sync_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM actions WHERE target_id=? ORDER BY frame_id ASC",
                (target_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_for_actor(self, actor_id: str) -> List[dict]:
        with self._db._sync_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM actions WHERE actor_id=? ORDER BY frame_id ASC",
                (actor_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_for_frame(self, frame_id: int) -> List[dict]:
        with self._db._sync_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM actions WHERE frame_id=? ORDER BY timestamp_s ASC",
                (frame_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def find_by_verb(self, verb: str) -> List[dict]:
        with self._db._sync_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM actions WHERE verb=? ORDER BY frame_id ASC",
                (verb,),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_all(self, limit: int = 100) -> List[dict]:
        with self._db._sync_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM actions ORDER BY frame_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Facade: all repositories in one place (dependency injection target)
# ---------------------------------------------------------------------------

class WorldModelDB:
    """
    Facade that exposes all repositories.

    Usage:
        db = WorldModelDB(config)
        db.initialize()
        room_id = db.rooms.upsert("Office", "office", frame_id=1)
        obj_id  = db.objects.upsert("obj_001", "Laptop", ...)
    """

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self._manager = DatabaseManager(config)
        self.rooms        = RoomRepository(self._manager)
        self.objects      = ObjectRepository(self._manager)
        self.relationships = RelationshipRepository(self._manager)
        self.frames       = FrameRepository(self._manager)
        self.observations = ObservationRepository(self._manager)
        self.beliefs      = BeliefRepository(self._manager)
        self.history      = HistoryRepository(self._manager)
        self.world_state  = WorldStateRepository(self._manager)
        self.actions      = ActionRepository(self._manager)

    def initialize(self) -> None:
        """Bootstrap: create all tables and indexes."""
        self._manager.initialize()

    def reset(self) -> None:
        """Delete every row from every table (keeps the schema). Starts a fresh world model."""
        self._manager.initialize()
        with self._manager._sync_connection() as conn:
            conn.execute("PRAGMA foreign_keys = OFF")
            tables = [
                r[0] for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            ]
            for t in tables:
                conn.execute(f'DELETE FROM "{t}"')
            conn.commit()
            conn.execute("PRAGMA foreign_keys = ON")

    def transaction(self):
        """One connection and one all-or-nothing commit for everything inside the block."""
        return self._manager.transaction()

    def get_manager(self) -> DatabaseManager:
        return self._manager
