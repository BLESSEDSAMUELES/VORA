"""
app.py — VORA: Visual Observation & Reasoning Agent (Vision World Model)

Usage:
    # Process a video and build the world model
    python app.py --video data/videos/office_scene.mp4

    # Process video and start API server
    python app.py --video data/videos/office_scene.mp4 --api

    # Start API server only (world model already built)
    python app.py --api

    # Start dashboard
    streamlit run dashboard/dashboard.py
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from config import get_config
from video.frame_reader import FrameReader
from vision.detector import VisionDetector
from vision.cv_detector import CVDetector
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

    def __init__(self) -> None:
        self.config = get_config()
        self.db     = WorldModelDB(self.config)
        self.db.initialize()

        self.reader       = FrameReader(self.config)
        self.detector     = VisionDetector(self.config)
        self.cv_detector  = CVDetector()           # YOLOv8 — primary object detector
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

    def process_video(self, video_path: Path, skip_vlm_check: bool = False) -> dict:
        """
        Process an entire video file through the world model pipeline.

        Args:
            video_path:      Path to the video file
            skip_vlm_check:  Skip Ollama availability check (for testing)

        Returns:
            Summary dict with processing stats
        """
        if not skip_vlm_check and not self.check_ollama():
            raise RuntimeError("Vision model unavailable. See logs for details.")

        info = self.reader.get_video_info(video_path)

        approx_frames = round(info["duration_s"] * self.config.target_fps)
        logger.info(
            "Starting pipeline: %s | %.1fs | %.0f FPS source | ~%d frames to process",
            video_path.name, info["duration_s"], info["fps"], approx_frames,
        )

        frames_processed = 0
        total_time_ms    = 0.0

        for frame_data in self.reader.read(video_path):
            start_time = time.monotonic()

            logger.info(
                "=== Frame %d (t=%.1fs) ===",
                frame_data.frame_id, frame_data.timestamp_s,
            )

            try:
                # ── 1a. YOLOv8 CV detection (primary — always has bboxes) ──
                cv_detections = []
                if self.cv_detector.is_available():
                    cv_detections = self.cv_detector.detect(frame_data.image)
                    logger.info(
                        "  CV (YOLO): %d objects detected", len(cv_detections)
                    )

                # ── 1b. VLM for room context only (best-effort) ──
                raw_text = self.detector.analyze_frame(
                    frame_data.image, frame_data.frame_id
                )

                # ── 2a. If YOLO found objects, build SceneFrame from CV results ──
                if cv_detections:
                    det_objects = []
                    for i, det in enumerate(cv_detections):
                        cls_name = det.class_name.capitalize()
                        det_objects.append(DetectedObject(
                            id=f"cv_{frame_data.frame_id:04d}_{i:03d}",
                            **{"class": cls_name},
                            label=cls_name,
                            location=det.location_hint,
                            bbox=BoundingBox(
                                x1=det.x1, y1=det.y1,
                                x2=det.x2, y2=det.y2,
                            ),
                            confidence=det.confidence,
                        ))

                    # Use VLM text to infer room, fall back to parser heuristics
                    vlm_scene = self.parser.parse(
                        raw_text or "", frame_data.frame_id, frame_data.timestamp_s
                    )
                    room = vlm_scene.room if vlm_scene.room != "Unknown" else "office"

                    scene = SceneFrame(
                        frame_id=frame_data.frame_id,
                        timestamp_s=frame_data.timestamp_s,
                        room=room,
                        objects=det_objects,
                        relationships=[],
                        raw_vlm_text=raw_text or "",
                        parse_success=True,
                        parse_errors=[],
                    )
                else:
                    # ── 2b. Fallback to VLM parsing if YOLO unavailable ──
                    scene = self.parser.parse(
                        raw_text or "", frame_data.frame_id, frame_data.timestamp_s
                    )

                logger.info(
                    "  Parsed: %d objects in '%s' (success=%s, source=%s)",
                    scene.object_count, scene.room, scene.parse_success,
                    'yolo' if cv_detections else 'vlm',
                )

                # 3. Enrich with spatial reasoning
                enriched = self.understander.enrich(scene)

                # 4. Reconcile against world model
                delta = self.reconciler.reconcile(enriched)

                # 5. Belief scoring
                present_ids = [
                    r["object_id"] for r in self.db.objects.list_present()
                ]
                belief_updates = self.belief_mgr.process_delta(delta, present_ids)

                # 6. Atomic DB write
                elapsed_ms = (time.monotonic() - start_time) * 1000
                self.updater.apply(enriched, delta, belief_updates, elapsed_ms)

                frames_processed += 1
                total_time_ms    += elapsed_ms

                logger.info(
                    "  [OK] Frame %d done in %.0fms | %s",
                    frame_data.frame_id, elapsed_ms, delta.summary(),
                )

            except Exception as e:
                logger.exception("Frame %d failed: %s", frame_data.frame_id, e)
                continue

        avg_ms = total_time_ms / frames_processed if frames_processed > 0 else 0

        # ---------------------------------------------------------------
        # POST-PROCESSING: Purge hallucinations & boost survivors
        # ---------------------------------------------------------------
        # Adaptive threshold: for short videos don't require many confirmations.
        # YOLO detections are already accurate — be lenient.
        # For videos with many frames, require more confirmations to filter noise.
        if frames_processed <= 6:
            MIN_FRAMES_SEEN = 1      # Every detection counts in short videos
        elif frames_processed <= 15:
            MIN_FRAMES_SEEN = 2
        else:
            MIN_FRAMES_SEEN = 3      # Conservative for long videos

        MIN_PRESENT_CONF = 0.40      # Low floor — YOLO detections start at 0.35+

        all_objects = self.db.objects.list_all()
        purged = 0
        boosted = 0
        for obj_row in all_objects:
            obj_id    = obj_row["object_id"]
            status    = obj_row["status"]
            first_seen = obj_row["first_seen"]
            last_seen  = obj_row["last_seen"]
            conf       = obj_row["confidence"]
            span       = last_seen - first_seen + 1

            if status == "present" and span < MIN_FRAMES_SEEN and conf < 0.50:
                # Only purge very-low-confidence objects seen in too few frames
                self.db.objects.update_status(obj_id, "absent", frames_processed)
                self.db.objects.update_confidence(obj_id, 0.10, frames_processed)
                purged += 1
            elif status == "present" and conf < MIN_PRESENT_CONF:
                # Boost objects that are present but confidence dipped low
                self.db.objects.update_confidence(obj_id, MIN_PRESENT_CONF, frames_processed)
                boosted += 1

        if purged or boosted:
            logger.info(
                "Post-processing: purged %d hallucinations, boosted %d objects to %.0f%%",
                purged, boosted, MIN_PRESENT_CONF * 100,
            )

        summary = {
            "frames_processed": frames_processed,
            "total_time_s":     round(total_time_ms / 1000, 1),
            "avg_frame_ms":     round(avg_ms, 0),
            "world_model":      self._world_model_summary(),
        }
        logger.info("Pipeline complete: %s", summary)
        return summary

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
    p.add_argument("--log-level", default="INFO", choices=["DEBUG","INFO","WARNING","ERROR"])
    return p


def main() -> int:
    args = build_parser().parse_args()
    setup_logging(args.log_level)

    logger.info("VORA: Visual Observation & Reasoning Agent — Starting Pipeline")

    if args.every_frame:
        import os
        os.environ["VWM_TARGET_FPS"] = "999" # Hack to force frame_interval=1 in FrameReader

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

    pipeline = WorldModelPipeline()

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
            logger.info("Starting FastAPI on http://%s:%d", pipeline.config.api_host, pipeline.config.api_port)
            logger.info("Swagger docs: http://localhost:%d/docs", pipeline.config.api_port)
            uvicorn.run(
                create_app(),
                host=pipeline.config.api_host,
                port=pipeline.config.api_port,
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
