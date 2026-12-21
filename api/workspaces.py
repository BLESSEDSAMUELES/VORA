"""
api/workspaces.py — One world model per visitor (public demo) or one shared one (local)

WHY THIS EXISTS:
    On a public deployment every visitor used to share a single world model, so
    one person's Clear or upload wiped what everyone else was looking at.

    With VWM_MULTI_SESSION=true each browser gets its own workspace (its own
    SQLite DB, frames and videos under VWM_SESSIONS_DIR/<id>/), identified by a
    random id in the "vora_ws" cookie. New workspaces start with a copy of a
    pre-analysed sample so the app isn't empty. Idle workspaces are deleted, and
    the total is capped so a small server's disk and memory stay bounded.

    Locally (the default) there is exactly one workspace using VWM_DB_PATH and
    VWM_FRAMES_DIR, so nothing changes for a single user.
"""

from __future__ import annotations

import logging
import re
import secrets
import shutil
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Deque, Dict, Optional

from api.runtime import RateLimited, Runtime, SharedModels

logger = logging.getLogger(__name__)

COOKIE = "vora_ws"
_ID_RE = re.compile(r"^[a-f0-9]{32}$")


class ServerFull(RuntimeError):
    """Every workspace slot is in use by someone who is actively working."""


def new_workspace_id() -> str:
    return secrets.token_hex(16)


def valid_workspace_id(value: Optional[str]) -> bool:
    return bool(value and _ID_RE.match(value))


class _Window:
    """Sliding one-hour counter per key (e.g. client IP)."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, record: bool = True) -> bool:
        """True if `key` is under the limit; counts this hit unless record=False."""
        if not self.limit:
            return True
        now = time.time()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] > 3600:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            if record:
                hits.append(now)
            if len(self._hits) > 10_000:            # don't grow forever
                for k in [k for k, v in self._hits.items() if not v]:
                    del self._hits[k]
            return True


class WorkspaceManager:
    """Creates, finds and cleans up workspaces; owns the shared models."""

    SWEEP_EVERY_S = 300

    def __init__(self, config: Any) -> None:
        self.config = config
        self.multi = bool(config.multi_session)
        self.models = SharedModels()
        self._job_slots = (
            threading.BoundedSemaphore(config.max_concurrent_jobs) if config.max_concurrent_jobs else None
        )
        self._live_slots = (
            threading.BoundedSemaphore(config.max_live_sessions) if config.max_live_sessions else None
        )
        self._new_per_ip = _Window(config.new_sessions_per_hour)
        self._uploads_per_ip = _Window(config.uploads_per_hour)
        self._lock = threading.Lock()
        self._spaces: Dict[str, Runtime] = {}
        self._sample_ready = threading.Event()
        self._default: Optional[Runtime] = None

        if self.multi:
            # Workspaces don't survive a restart; clear leftovers from the last run.
            root = Path(config.sessions_dir)
            if root.exists():
                shutil.rmtree(root, ignore_errors=True)
            root.mkdir(parents=True, exist_ok=True)
            if (Path(config.sample_dir) / "world.db").is_file():
                self._sample_ready.set()
        else:
            self._default = Runtime(config, self.models)

    # ------------------------------------------------------------------
    # Startup
    # ------------------------------------------------------------------

    def warm_up(self) -> None:
        """Load models (and build the sample if needed) in the background."""

        def run() -> None:
            self.models.get()
            if self.multi and not self._sample_ready.is_set():
                self._build_sample()
            if self.multi:
                self._sweeper()

        threading.Thread(target=run, daemon=True, name="vora-warmup").start()

    def _build_sample(self) -> None:
        video = Path(self.config.sample_video)
        if not video.is_file():
            logger.info("No sample video at %s; new workspaces start empty", video)
            return
        try:
            from api.sample import build_sample
            build_sample(video, Path(self.config.sample_dir), self.config, self.models)
            self._sample_ready.set()
        except Exception:
            logger.exception("Building the sample world model failed; new workspaces start empty")

    def _sweeper(self) -> None:
        while True:
            time.sleep(self.SWEEP_EVERY_S)
            try:
                with self._lock:
                    self._sweep_locked()
            except Exception:
                logger.exception("Workspace sweep failed")

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    @property
    def count(self) -> int:
        return len(self._spaces) if self.multi else 1

    def get(self, workspace_id: Optional[str], client_ip: str = "", create: bool = True) -> Optional[Runtime]:
        """The workspace for this id, creating it (from the sample) if needed."""
        if not self.multi:
            self._default.touch()
            return self._default
        if not valid_workspace_id(workspace_id):
            return None
        with self._lock:
            rt = self._spaces.get(workspace_id)
            if rt is not None:
                rt.touch()
                return rt
            if not create:
                return None
            if not self._new_per_ip.allow(client_ip or "?"):
                raise RateLimited("Too many new sessions from your network. Try again later.")
            self._sweep_locked()
            if len(self._spaces) >= self.config.max_sessions and not self._evict_one_locked():
                raise ServerFull("The demo is full right now. Try again in a few minutes.")
            rt = self._create_locked(workspace_id)
            self._spaces[workspace_id] = rt
            logger.info("Workspace %s… created (%d active)", workspace_id[:8], len(self._spaces))
            return rt

    def reap_idle_live(self) -> None:
        """End live sessions whose browser went away, freeing their camera slots."""
        with self._lock:
            spaces = list(self._spaces.values())
        for rt in spaces:
            rt.expire_idle_live()

    def can_upload(self, client_ip: str) -> bool:
        return self._uploads_per_ip.allow(client_ip or "?", record=False)

    def record_upload(self, client_ip: str) -> None:
        """Count an upload once it has been accepted (rejected ones don't count)."""
        self._uploads_per_ip.allow(client_ip or "?")

    # ------------------------------------------------------------------
    # Internals (called with self._lock held)
    # ------------------------------------------------------------------

    def _workspace_config(self, folder: Path):
        return self.config.model_copy(update={
            "db_path":    folder / "world.db",
            "frames_dir": folder / "frames",
            "videos_dir": folder / "videos",
        })

    def _create_locked(self, workspace_id: str) -> Runtime:
        folder = Path(self.config.sessions_dir) / workspace_id
        folder.mkdir(parents=True, exist_ok=True)
        sample = Path(self.config.sample_dir)
        if self._sample_ready.is_set():
            shutil.copy2(sample / "world.db", folder / "world.db")
            if (sample / "frames").is_dir():
                shutil.copytree(sample / "frames", folder / "frames", dirs_exist_ok=True)
        return Runtime(
            self._workspace_config(folder), self.models,
            job_slots=self._job_slots, live_slots=self._live_slots, private=True,
            reap_idle_live=self.reap_idle_live,
        )

    def _remove_locked(self, workspace_id: str) -> None:
        rt = self._spaces.pop(workspace_id, None)
        if rt is not None:
            rt.close()
        shutil.rmtree(Path(self.config.sessions_dir) / workspace_id, ignore_errors=True)

    def _sweep_locked(self) -> None:
        limit = self.config.session_idle_minutes * 60
        now = time.time()
        for wid, rt in list(self._spaces.items()):
            if now - rt.last_used > limit and not rt.busy:
                logger.info("Workspace %s… idle, removing", wid[:8])
                self._remove_locked(wid)

    def _evict_one_locked(self) -> bool:
        idle = [(rt.last_used, wid) for wid, rt in self._spaces.items() if not rt.busy]
        if not idle:
            return False
        _, wid = min(idle)
        logger.info("Workspace %s… evicted to make room", wid[:8])
        self._remove_locked(wid)
        return True
