"""
app.py — VORA: Visual Observation & Reasoning Agent (Vision World Model)

Usage:
    # Process a video and build the world model
    python app.py --video data/videos/office_scene.mp4

    # Process video and start API server
    python app.py --video data/videos/office_scene.mp4 --api

    # Start API server only (world model already built)
    python app.py --api
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL import Image

from config import get_config
from video.frame_reader import FrameReader
from vision.detector import VisionDetector
from vision.cv_detector import CVDetector
from vision.embeddings import AppearanceEmbedder
from vision.parser import SceneParser
from vision.scene_understanding import SceneUnderstanding
from models.object import BoundingBox, DetectedObject
from models.observation import SceneFrame
from world_model.database import WorldModelDB
from world_model.reconciler import StateReconciliationEngine
from world_model.belief_manager import BeliefManager
from world_model.updater import WorldModelUpdater
from world_model.query_engine import QueryEngine

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class WorldModelPipeline:
    """
    Orchestrates the full frame-to-world-model pipeline.

    For each frame:
    1. VisionDetector → raw VLM text
    2. SceneParser    → SceneFrame (typed)
    3. SceneUnderstanding → EnrichedScene (with derived relations)
    4. StateReconciliationEngine → ReconciliationDelta
    5. BeliefManager  → BeliefUpdates (confidence scoring)
    6. WorldModelUpdater → atomic DB write
    """

    def __init__(self, cv_detector: CVDetector | None = None,
                 embedder: AppearanceEmbedder | None = None,
                 config=None) -> None:
        # A config can be passed in so each workspace has its own DB and frames folder.
        self.config = config or get_config()
        self.use_vlm = self.config.use_vlm
        self.db     = WorldModelDB(self.config)
        self.db.initialize()

        self.reader       = FrameReader(self.config)
        self.detector     = VisionDetector(self.config)
        # Heavy models can be passed in so a reset doesn't reload them.
        self.cv_detector  = cv_detector or CVDetector()       # YOLOv8 — primary detector
        self.embedder     = embedder or AppearanceEmbedder()  # Visual Re-ID embeddings
        self.parser       = SceneParser()
        self.understander = SceneUnderstanding()
        self.reconciler   = StateReconciliationEngine(
            self.db,
            iou_threshold=self.config.bbox_iou_threshold,
            label_sim_threshold=self.config.label_similarity_threshold,
        )
        self.belief_mgr   = BeliefManager(self.db, self.config)
        self.updater      = WorldModelUpdater(self.db, self.config)
        self.query_engine = QueryEngine(self.db, self.config)

    def check_ollama(self) -> bool:
        """Verify Ollama is running and vision model is available."""
        logger.info("Checking Ollama availability...")
        if self.detector.is_available():
            logger.info("✅ Moondream2 is available")
            return True
        else:
            models = self.detector.get_available_models()
            logger.error(
                "❌ Vision model '%s' not found. Available: %s",
                self.config.vision_model, models,
            )
            logger.error(
                "Pull it with: ollama pull %s", self.config.vision_model
            )
            return False

    def next_frame_id(self) -> int:
        """The id the next processed frame should get (continues after the DB's latest)."""
        row = self.db.frames.get_latest()
        return (row["frame_id"] + 1) if row else 1

    def process_frame(
        self,
        image: "Image.Image",
        frame_id: int,
        timestamp_s: float,
        detector=None,
    ) -> dict:
        """
        Run one frame through the full pipeline and write it to the world model.

        Shared by video processing and the live-camera endpoint.

        Returns:
            dict with frame_id, timestamp_s, room, elapsed_ms, delta summary and
            the YOLO detections (pixel bboxes in the frame's own size).

        detector: optional YOLO detector to use instead of the pipeline's own
        (uploaded videos can use a larger, more accurate model than live frames).
        """
        start_time = time.monotonic()

        # ── 1a. YOLOv8 CV detection (primary — always has bboxes) ──
        cv_detections = []
        cv_detector = detector or self.cv_detector
        if cv_detector.is_available():
            cv_detections = cv_detector.detect(image)
            logger.debug("  CV (YOLO): %d objects detected", len(cv_detections))

        # ── 1b. VLM for room context only (best-effort, skipped if disabled) ──
        raw_text = (
            self.detector.analyze_frame(image, frame_id) if self.use_vlm else None
        )

        # ── 2a. If YOLO found objects, build SceneFrame from CV results ──
        if cv_detections or not self.use_vlm:
            det_objects = []
            for i, det in enumerate(cv_detections):
                cls_name = det.class_name.capitalize()
                emb = self.embedder.extract_embedding(
                    image, [det.x1, det.y1, det.x2, det.y2],
                )
                det_objects.append(DetectedObject(
                    id=f"cv_{frame_id:04d}_{i:03d}",
                    **{"class": cls_name},
                    label=cls_name,
                    location=det.location_hint,
                    bbox=BoundingBox(x1=det.x1, y1=det.y1, x2=det.x2, y2=det.y2),
                    confidence=det.confidence,
                    embedding=emb,
                ))

            # Use VLM text to infer room, fall back to parser heuristics
            vlm_scene = self.parser.parse(raw_text or "", frame_id, timestamp_s)
            room = vlm_scene.room if vlm_scene.room != "Unknown" else "office"

            scene = SceneFrame(
                frame_id=frame_id,
                timestamp_s=timestamp_s,
                room=room,
                objects=det_objects,
                relationships=[],
                raw_vlm_text=raw_text or "",
                parse_success=True,
                parse_errors=[],
            )
        else:
            # ── 2b. Fallback to VLM parsing if YOLO found nothing ──
            scene = self.parser.parse(raw_text or "", frame_id, timestamp_s)

        # 3. Enrich with spatial reasoning
        enriched = self.understander.enrich(scene)

        # One connection and one commit for the whole frame: fast, and a frame is
        # either fully in the world model or not at all.
        with self.db.transaction():
            # 4. Reconcile against world model
            delta = self.reconciler.reconcile(enriched)

            # 5. Belief scoring
            present_ids = [r["object_id"] for r in self.db.objects.list_present()]
            belief_updates = self.belief_mgr.process_delta(delta, present_ids)

            # 6. Write to the world model
            elapsed_ms = (time.monotonic() - start_time) * 1000
            self.updater.apply(enriched, delta, belief_updates, elapsed_ms)

        elapsed_ms = (time.monotonic() - start_time) * 1000   # now including the write

        return {
            "frame_id":    frame_id,
            "timestamp_s": timestamp_s,
            "room":        scene.room,
            "elapsed_ms":  round(elapsed_ms, 1),
            "summary":     delta.summary(),
            "detections": [
                {
                    "class_name": d.class_name,
                    "confidence": round(d.confidence, 3),
                    "x1": d.x1, "y1": d.y1, "x2": d.x2, "y2": d.y2,
                }
                for d in cv_detections
            ],
        }

    def process_video(
        self,
        video_path: Path,
        skip_vlm_check: bool = False,
        start_frame_id: int | None = None,
        on_progress=None,
        should_cancel=None,
        detector=None,
    ) -> dict:
        """
        Process an entire video file through the world model pipeline.

        Args:
            video_path:      Path to the video file
            skip_vlm_check:  Skip Ollama availability check (for testing)
            start_frame_id:  First frame id to use (default: continue after DB's latest)
            on_progress:     Optional callback(done: int, total: int, result: dict)
            should_cancel:   Optional callable returning True to stop early
            detector:        Optional YOLO detector for this video (default: the pipeline's)

        Returns:
            Summary dict with processing stats
        """
        if self.use_vlm and not skip_vlm_check and not self.check_ollama():
            raise RuntimeError("Vision model unavailable. See logs for details.")
        if not self.use_vlm:
            logger.info("VLM disabled (VWM_USE_VLM=false) — running YOLO-only, room inferred heuristically")

        info = self.reader.get_video_info(video_path)
        approx_frames = max(1, round(info["duration_s"] * self.config.target_fps))
        logger.info(
            "Starting pipeline: %s | %.1fs | %.0f FPS source | ~%d frames to process",
            video_path.name, info["duration_s"], info["fps"], approx_frames,
        )

        if start_frame_id is None:
            start_frame_id = self.next_frame_id()

        frames_processed = 0
        total_time_ms    = 0.0
        cancelled        = False

        for frame_data in self.reader.read(video_path, start_frame_id=start_frame_id):
            if should_cancel and should_cancel():
                cancelled = True
                logger.info("Processing of %s cancelled", video_path.name)
                break
            try:
                result = self.process_frame(
                    frame_data.image, frame_data.frame_id, frame_data.timestamp_s,
                    detector=detector,
                )
            except Exception as e:
                logger.exception("Frame %d failed: %s", frame_data.frame_id, e)
                continue

            frames_processed += 1
            total_time_ms    += result["elapsed_ms"]
            logger.info(
                "  [OK] Frame %d done in %.0fms | %s",
                frame_data.frame_id, result["elapsed_ms"], result["summary"],
            )
            if on_progress:
                on_progress(frames_processed, max(approx_frames, frames_processed), result)

        avg_ms = total_time_ms / frames_processed if frames_processed > 0 else 0
        self.finalize(frames_processed)

        summary = {
            "frames_processed": frames_processed,
            "total_time_s":     round(total_time_ms / 1000, 1),
            "avg_frame_ms":     round(avg_ms, 0),
            "cancelled":        cancelled,
            "world_model":      self._world_model_summary(),
        }
        logger.info("Pipeline complete: %s", summary)
        return summary

    def finalize(self, frames_processed: int) -> None:
        """
        Post-processing after a batch: purge one-off low-confidence detections
        and lift present objects to a confidence floor.

        Adaptive threshold: short runs don't require many confirmations;
        longer runs require more to filter noise.
        """
        if frames_processed <= 0:
            return
        with self.db.transaction():
            self._finalize(frames_processed)

    def _finalize(self, frames_processed: int) -> None:
        if frames_processed <= 6:
            min_frames_seen = 1
        elif frames_processed <= 15:
            min_frames_seen = 2
        else:
            min_frames_seen = 3
        min_present_conf = 0.40      # Low floor — YOLO detections start at 0.35+

        latest = self.next_frame_id() - 1
        purged = boosted = 0
        for obj_row in self.db.objects.list_all():
            if obj_row["status"] != "present":
                continue
            obj_id = obj_row["object_id"]
            conf   = obj_row["confidence"]
            span   = obj_row["last_seen"] - obj_row["first_seen"] + 1
            if span < min_frames_seen and conf < 0.50:
                self.db.objects.update_status(obj_id, "absent", latest)
                self.db.objects.update_confidence(obj_id, 0.10, latest)
                purged += 1
            elif conf < min_present_conf:
                self.db.objects.update_confidence(obj_id, min_present_conf, latest)
                boosted += 1

        if purged or boosted:
            logger.info(
                "Post-processing: purged %d hallucinations, boosted %d objects to %.0f%%",
                purged, boosted, min_present_conf * 100,
            )

    def query(self, question: str) -> str:
        """Ask a question about the current world model."""
        result = self.query_engine.query(question)
        return result.natural_answer

    def _world_model_summary(self) -> dict:
        objects = self.db.objects.list_present()
        return {
            "objects_present": len(objects),
            "objects_absent":  len(self.db.objects.list_absent()),
            "rooms":           len(self.db.rooms.list_all()),
            "relationships":   len(self.db.relationships.list_active()),
        }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="VORA: Visual Observation & Reasoning Agent — Vision World Model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--video", type=Path, help="Path to video file to process")
    p.add_argument("--api",   action="store_true", help="Start FastAPI server after processing")
    p.add_argument("--query", type=str, help="Query the world model and exit")
    p.add_argument("--every-frame", action="store_true", help="Process every single frame (useful for short test videos)")
    p.add_argument("--reset-db", action="store_true", help="Clear the existing world model database before starting")
    p.add_argument("--skip-vlm-check", action="store_true", help="Skip Ollama availability check")
    p.add_argument("--no-vlm", action="store_true", help="Run YOLO-only: never call Ollama/VLM, even per-frame")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG","INFO","WARNING","ERROR"])
    return p


def main() -> int:
    args = build_parser().parse_args()
    setup_logging(args.log_level)

    logger.info("VORA: Visual Observation & Reasoning Agent — Starting Pipeline")

    if args.every_frame:
        import os
        os.environ["VWM_TARGET_FPS"] = "999" # Hack to force frame_interval=1 in FrameReader

    if args.no_vlm:
        import os
        os.environ["VWM_USE_VLM"] = "false"

    if args.reset_db:
        db_path = get_config().db_path
        if db_path.exists():
            db_path.unlink()
            logger.info("Deleted existing world model database: %s", db_path)
        
        frames_dir = get_config().frames_dir
        if frames_dir.exists():
            import shutil
            shutil.rmtree(frames_dir)
            logger.info("Deleted existing extracted frames: %s", frames_dir)

    # Only the CLI modes need a pipeline here; the API builds its own (with shared models),
    # so `--api` alone mustn't load a second, unused copy of YOLO and the embedder.
    pipeline = WorldModelPipeline() if (args.query or args.video) else None

    # Query mode
    if args.query:
        answer = pipeline.query(args.query)
        print(f"\n[Answer] {answer}\n")
        return 0

    # Video processing
    if args.video:
        if not args.video.exists():
            logger.error("Video not found: %s", args.video)
            return 1
        try:
            summary = pipeline.process_video(args.video, skip_vlm_check=args.skip_vlm_check)
            print("\n" + "=" * 60)
            print("  World Model Processing Complete")
            print("=" * 60)
            print(f"  Frames:    {summary['frames_processed']}")
            print(f"  Total:     {summary['total_time_s']}s")
            print(f"  Avg/frame: {summary['avg_frame_ms']:.0f}ms")
            print(f"  Objects:   {summary['world_model']['objects_present']} present")
            print("=" * 60 + "\n")
        except Exception as e:
            logger.exception("Pipeline failed: %s", e)
            return 1

    # API server
    if args.api:
        try:
            import uvicorn
            from api.endpoints import create_app
            cfg = get_config()
            logger.info("Starting FastAPI on http://%s:%d", cfg.api_host, cfg.api_port)
            logger.info("Swagger docs: http://localhost:%d/docs", cfg.api_port)
            uvicorn.run(
                create_app(),
                host=cfg.api_host,
                port=cfg.api_port,
                log_level=args.log_level.lower(),
            )
        except ImportError:
            logger.error("uvicorn not installed. Run: pip install uvicorn")
            return 1

    if not args.video and not args.api and not args.query:
        build_parser().print_help()

    return 0


if __name__ == "__main__":
    sys.exit(main())
