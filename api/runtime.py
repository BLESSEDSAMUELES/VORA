"""
api/runtime.py — Shared processing runtime for the API server

WHY THIS EXISTS:
    The API needs one place that owns the (expensive) pipeline so YOLO is
    loaded once, and that serialises every write to the world model:

    - Background video jobs (upload / re-process an existing file) with
      progress, cancel and error reporting.
    - Live camera sessions: the browser sends JPEG frames one at a time and
      gets detections back for its overlay, while each frame is also written
      into the world model like a video frame.

    Only one thing writes at a time: a video job and a live session cannot
    run together, and live frames are processed one by one under a lock.
"""

from __future__ import annotations

import io
import logging
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

from PIL import Image

logger = logging.getLogger(__name__)


class BusyError(RuntimeError):
    """Raised when the runtime is busy with another kind of work."""


@dataclass
class VideoJob:
    job_id:      str
    filename:    str
    status:      str = "queued"          # queued | running | done | error | cancelled
    done:        int = 0
    total:       int = 0
    started_at:  float = field(default_factory=time.time)
    finished_at: Optional[float] = None
    error:       Optional[str] = None
    summary:     Optional[Dict[str, Any]] = None
    last_frame:  Optional[int] = None

    @property
    def active(self) -> bool:
        return self.status in ("queued", "running")


@dataclass
class LiveSession:
    session_id:   str
    started_at:   float
    base_ts:      float                   # timestamp offset so live time continues the timeline
    frames:       int = 0
    total_ms:     float = 0.0
    last_frame:   Optional[int] = None
    last_seen_at: float = field(default_factory=time.time)


class Runtime:
    """Owns the pipeline and coordinates video jobs and live sessions."""

    # A live session with no frames for this long is treated as abandoned.
    LIVE_IDLE_TIMEOUT_S = 30.0

    def __init__(self, config: Any) -> None:
        self.config = config
        self._pipeline = None
        self._pipeline_lock = threading.Lock()     # guards pipeline creation
        self._work_lock = threading.Lock()         # one frame / job at a time
        self._state_lock = threading.Lock()        # guards job/live fields
        self._job: Optional[VideoJob] = None
        self._cancel = threading.Event()
        self._live: Optional[LiveSession] = None

    # ------------------------------------------------------------------
    # Pipeline
    # ------------------------------------------------------------------

    @property
    def pipeline(self):
        with self._pipeline_lock:
            if self._pipeline is None:
                from app import WorldModelPipeline
                logger.info("Loading processing pipeline (YOLO)...")
                self._pipeline = WorldModelPipeline()
            return self._pipeline

    def warm_up(self) -> None:
        """Load models in the background so the first request is fast."""
        threading.Thread(target=lambda: self.pipeline, daemon=True, name="vora-warmup").start()

    @property
    def ready(self) -> bool:
        return self._pipeline is not None

    def _rebuild_pipeline(self) -> None:
        """Fresh stateful components (reconciler, trackers) keeping loaded models."""
        from app import WorldModelPipeline
        old = self.pipeline
        with self._pipeline_lock:
            self._pipeline = WorldModelPipeline(
                cv_detector=old.cv_detector, embedder=old.embedder,
            )

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def status(self) -> Dict[str, Any]:
        with self._state_lock:
            self._expire_idle_live()
            job = asdict(self._job) if self._job else None
            if self._job:
                job["active"] = self._job.active
            live = None
            if self._live:
                s = self._live
                live = {
                    "session_id": s.session_id,
                    "frames":     s.frames,
                    "avg_ms":     round(s.total_ms / s.frames, 1) if s.frames else 0,
                    "last_frame": s.last_frame,
                    "running_s":  round(time.time() - s.started_at, 1),
                }
        if job and job["active"]:
            mode = "video"
        elif live:
            mode = "live"
        else:
            mode = "idle"
        return {
            "mode":        mode,
            "ready":       self.ready,
            "vlm_enabled": bool(self.config.use_vlm),
            "job":         job,
            "live":        live,
        }

    def _busy_with_job(self) -> bool:
        return bool(self._job and self._job.active)

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Clear the world model and saved frames."""
        with self._state_lock:
            if self._busy_with_job():
                raise BusyError("A video is being processed. Cancel it before resetting.")
            if self._live:
                raise BusyError("A live session is running. Stop it before resetting.")
        with self._work_lock:
            self.pipeline.db.reset()
            frames_dir: Path = self.config.frames_dir
            if frames_dir.exists():
                for p in frames_dir.glob("frame_*.jpg"):
                    try:
                        p.unlink()
                    except OSError:
                        pass
            self._rebuild_pipeline()
        logger.info("World model reset")

    # ------------------------------------------------------------------
    # Video jobs
    # ------------------------------------------------------------------

    def start_video_job(self, video_path: Path, display_name: str, reset: bool) -> VideoJob:
        with self._state_lock:
            if self._busy_with_job():
                raise BusyError("Another video is already being processed.")
            if self._live:
                raise BusyError("Stop the live camera session before processing a video.")
            job = VideoJob(job_id=uuid.uuid4().hex[:12], filename=display_name)
            self._job = job
            self._cancel.clear()

        threading.Thread(
            target=self._run_video_job, args=(job, video_path, reset),
            daemon=True, name=f"vora-job-{job.job_id}",
        ).start()
        return job

    def cancel_job(self) -> bool:
        with self._state_lock:
            if not self._busy_with_job():
                return False
        self._cancel.set()
        return True

    def _run_video_job(self, job: VideoJob, video_path: Path, reset: bool) -> None:
        try:
            if reset:
                with self._work_lock:
                    self.pipeline.db.reset()
                    for p in self.config.frames_dir.glob("frame_*.jpg"):
                        try:
                            p.unlink()
                        except OSError:
                            pass
                    self._rebuild_pipeline()

            with self._state_lock:
                job.status = "running"

            def on_progress(done: int, total: int, result: Dict[str, Any]) -> None:
                with self._state_lock:
                    job.done, job.total = done, total
                    job.last_frame = result["frame_id"]

            with self._work_lock:
                info = self.pipeline.reader.get_video_info(video_path)
                with self._state_lock:
                    job.total = max(1, round(info["duration_s"] * self.config.target_fps))
                summary = self.pipeline.process_video(
                    video_path,
                    skip_vlm_check=True,
                    on_progress=on_progress,
                    should_cancel=self._cancel.is_set,
                )
            with self._state_lock:
                job.summary = summary
                job.total = max(job.total, job.done)
                job.status = "cancelled" if summary.get("cancelled") else "done"
        except Exception as exc:
            logger.exception("Video job %s failed", job.job_id)
            with self._state_lock:
                job.status = "error"
                job.error = str(exc)
        finally:
            with self._state_lock:
                job.finished_at = time.time()

    # ------------------------------------------------------------------
    # Live camera
    # ------------------------------------------------------------------

    def _expire_idle_live(self) -> None:
        """Drop a live session whose client went away (called under _state_lock)."""
        if self._live and time.time() - self._live.last_seen_at > self.LIVE_IDLE_TIMEOUT_S:
            logger.info("Live session %s timed out", self._live.session_id)
            self._live = None

    def start_live(self) -> LiveSession:
        with self._state_lock:
            self._expire_idle_live()
            if self._busy_with_job():
                raise BusyError("A video is being processed. Wait for it or cancel it first.")
            if self._live:
                # Take over: one camera at a time; a new start replaces the old session.
                logger.info("Replacing live session %s", self._live.session_id)
            latest = self.pipeline.db.frames.get_latest()
            base_ts = (latest["timestamp_s"] + 1.0) if latest else 0.0
            self._live = LiveSession(
                session_id=uuid.uuid4().hex[:12], started_at=time.time(), base_ts=base_ts,
            )
            return self._live

    def stop_live(self, session_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with self._state_lock:
            s = self._live
            if not s or (session_id and s.session_id != session_id):
                return None
            self._live = None
        with self._work_lock:
            self.pipeline.finalize(s.frames)
        return {
            "session_id": s.session_id,
            "frames":     s.frames,
            "avg_ms":     round(s.total_ms / s.frames, 1) if s.frames else 0,
        }

    def process_live_frame(self, session_id: str, jpeg: bytes) -> Dict[str, Any]:
        with self._state_lock:
            s = self._live
            if not s or s.session_id != session_id:
                raise LookupError("Live session not found or already stopped.")
            s.last_seen_at = time.time()

        try:
            image = Image.open(io.BytesIO(jpeg)).convert("RGB")
        except Exception as exc:
            raise ValueError(f"Not a valid image: {exc}") from exc

        # Keep aspect ratio; cap width so YOLO + DB stay fast.
        max_w = self.config.frame_resize_width
        if image.width > max_w:
            h = round(image.height * max_w / image.width)
            image = image.resize((max_w, h), Image.Resampling.BILINEAR)

        with self._work_lock:
            with self._state_lock:
                if self._live is not s:
                    raise LookupError("Live session was stopped.")
            frame_id = self.pipeline.next_frame_id()
            ts = round(s.base_ts + (time.time() - s.started_at), 2)

            frames_dir: Path = self.config.frames_dir
            frames_dir.mkdir(parents=True, exist_ok=True)
            image.save(frames_dir / f"frame_{frame_id:04d}_t{ts:.1f}s.jpg", format="JPEG", quality=85)

            result = self.pipeline.process_frame(image, frame_id, ts)

            # Map detections to world-model identities for the overlay.
            ids = self._object_ids_for_frame(frame_id, result["detections"])

        with self._state_lock:
            s.frames += 1
            s.total_ms += result["elapsed_ms"]
            s.last_frame = frame_id

        w, h = image.width, image.height
        detections = []
        for i, d in enumerate(result["detections"]):
            detections.append({
                "class_name": d["class_name"],
                "confidence": d["confidence"],
                "object_id":  ids.get(i),
                # normalised 0..1 so the client can draw on any display size
                "x1": d["x1"] / w, "y1": d["y1"] / h,
                "x2": d["x2"] / w, "y2": d["y2"] / h,
            })
        return {
            "frame_id":    frame_id,
            "timestamp_s": ts,
            "room":        result["room"],
            "elapsed_ms":  result["elapsed_ms"],
            "summary":     result["summary"],
            "detections":  detections,
        }

    def _object_ids_for_frame(self, frame_id: int, detections: list) -> Dict[int, Optional[str]]:
        """Best-effort: detection index -> tracked world object id (same class, best IoU)."""
        db = self.pipeline.db
        with db.get_manager()._sync_connection() as conn:
            rows = conn.execute(
                "SELECT object_id, class, bbox_x1, bbox_y1, bbox_x2, bbox_y2 FROM objects "
                "WHERE last_seen = ? AND status = 'present'", (frame_id,),
            ).fetchall()
        objs = [dict(r) for r in rows if r["bbox_x1"] is not None]

        def iou(a, b) -> float:
            ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
            iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
            inter = ix * iy
            union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
            return inter / union if union > 0 else 0.0

        result: Dict[int, Optional[str]] = {}
        taken: set = set()
        for i, d in enumerate(detections):
            box = (d["x1"], d["y1"], d["x2"], d["y2"])
            best, best_iou = None, 0.3
            for o in objs:
                if o["object_id"] in taken or o["class"].lower() != d["class_name"].lower():
                    continue
                v = iou(box, (o["bbox_x1"], o["bbox_y1"], o["bbox_x2"], o["bbox_y2"]))
                if v > best_iou:
                    best, best_iou = o["object_id"], v
            if best:
                taken.add(best)
            result[i] = best
        return result
