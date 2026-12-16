"""
visualization/annotated_video.py — Annotated Video & Frame HUD Renderer

Compiles extracted frames and world model observation records
into an annotated video file or sequence with detection bounding boxes and telemetry HUD.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from config import AppConfig, get_config
from world_model.database import WorldModelDB

logger = logging.getLogger(__name__)


class VideoAnnotator:
    """
    Renders telemetry HUD and object bounding boxes onto extracted video frames,
    optionally compiling them into an MP4 video.
    """

    COLORS = [
        (241, 102, 99),   # indigo
        (238, 211, 34),   # cyan
        (129, 185, 16),   # emerald
        (11, 158, 245),   # amber
        (94, 63, 244),    # rose
        (246, 92, 139),   # violet
        (153, 72, 236),   # pink
    ]

    def __init__(self, db: WorldModelDB, config: Optional[AppConfig] = None) -> None:
        self.db = db
        self.config = config or get_config()

    def render_annotated_frame(self, frame_id: int) -> Optional[np.ndarray]:
        """
        Reads the raw frame JPEG from disk and overlays bounding boxes and HUD.
        """
        frames_dir = self.config.frames_dir
        matches = list(frames_dir.glob(f"frame_{frame_id:04d}_t*.jpg")) or list(frames_dir.glob(f"frame_{frame_id}_t*.jpg"))
        if not matches:
            return None

        img = cv2.imread(str(matches[0]))
        if img is None:
            return None

        h, w = img.shape[:2]

        # Fetch observations for this frame
        with self.db.get_manager()._sync_connection() as conn:
            obs_rows = conn.execute(
                "SELECT class, confidence, bbox, location, object_id FROM observations WHERE frame_id = ? ORDER BY confidence DESC",
                (frame_id,),
            ).fetchall()
            frame_row = conn.execute(
                "SELECT * FROM frames WHERE frame_id = ?", (frame_id,)
            ).fetchone()

        # Draw HUD bar at top
        hud_bg = img.copy()
        cv2.rectangle(hud_bg, (0, 0), (w, 36), (15, 23, 42), -1)
        cv2.addWeighted(hud_bg, 0.85, img, 0.15, 0, img)

        ts = frame_row["timestamp_s"] if frame_row else 0.0
        hud_text = f"VORA HUD | Frame: {frame_id:03d} | t={ts:.1f}s | Tracked: {len(obs_rows)}"
        cv2.putText(img, hud_text, (12, 24), cv2.FONT_HERSHEY_DUPLEX, 0.55, (248, 250, 252), 1, cv2.LINE_AA)

        # Draw each detected object
        for i, row in enumerate(obs_rows):
            bbox_raw = row["bbox"]
            if not bbox_raw:
                continue
            try:
                coords = json.loads(bbox_raw)
                if len(coords) != 4:
                    continue
                x1, y1, x2, y2 = int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3])
            except Exception:
                continue

            color = self.COLORS[i % len(self.COLORS)]
            conf_pct = int((row["confidence"] or 0) * 100)
            label = f"{row['class']} {conf_pct}%"

            # Draw rectangle with corners
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            corner_len = min(14, int((x2 - x1) * 0.2), int((y2 - y1) * 0.2))
            cv2.line(img, (x1, y1), (x1 + corner_len, y1), color, 3)
            cv2.line(img, (x1, y1), (x1, y1 + corner_len), color, 3)
            cv2.line(img, (x2, y2), (x2 - corner_len, y2), color, 3)
            cv2.line(img, (x2, y2), (x2, y2 - corner_len), color, 3)

            # Label banner
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.45, 1)
            label_y = y1 - 6 if y1 > 22 else y2 + th + 6
            cv2.rectangle(img, (x1, label_y - th - 3), (x1 + tw + 6, label_y + 3), color, -1)
            cv2.putText(img, label, (x1 + 3, label_y), cv2.FONT_HERSHEY_DUPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        return img

    def export_video(
        self,
        output_path: str | Path = "data/annotated_output.mp4",
        fps: float = 2.0,
    ) -> Optional[Path]:
        """
        Compiles all processed frames into an annotated video file.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with self.db.get_manager()._sync_connection() as conn:
            frames = conn.execute("SELECT frame_id FROM frames ORDER BY frame_id ASC").fetchall()

        if not frames:
            logger.warning("No frames to compile into video.")
            return None

        writer = None
        for r in frames:
            fid = r["frame_id"]
            annotated = self.render_annotated_frame(fid)
            if annotated is None:
                continue

            h, w = annotated.shape[:2]
            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))

            writer.write(annotated)

        if writer:
            writer.release()
            logger.info("Successfully exported annotated video: %s", output_path)
            return output_path
        return None
