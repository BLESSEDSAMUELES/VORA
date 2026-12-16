"""
video/frame_reader.py — Frame Extraction at Exactly 1 FPS

WHY THIS EXISTS:
    Decouples video I/O from all vision logic.
    Single responsibility: read a video, yield exactly one frame per second.

    Key design decisions:
    - Target FPS is configurable (defaults to 1.0)
    - Frames are resized before yielding (reduces VLM input size → faster inference)
    - Yields (frame_id, timestamp_s, PIL.Image) tuples — clean typed interface
    - Saves frames as JPEG if configured (enables offline replay/debugging)
    - Never crashes the pipeline on a corrupt frame — skips with warning
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Generator, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from config import AppConfig, get_config

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FrameData:
    """
    A single extracted video frame — the typed output of FrameReader.

    Attributes:
        frame_id:    Sequential integer (1-based, increments per extracted frame)
        timestamp_s: Position in the video in seconds
        image:       PIL Image ready for VLM input
        width:       Pixel width of the (resized) image
        height:      Pixel height of the (resized) image
    """
    frame_id:    int
    timestamp_s: float
    image:       Image.Image
    width:       int
    height:      int

    def __repr__(self) -> str:
        return (
            f"FrameData(id={self.frame_id}, t={self.timestamp_s:.1f}s, "
            f"size={self.width}x{self.height})"
        )


class FrameReader:
    """
    Reads a video file and yields one frame per second.

    Usage:
        reader = FrameReader(config)
        for frame_data in reader.read("data/videos/office.mp4"):
            process(frame_data)

    Guarantees:
        - Exactly target_fps frames per second of video
        - All frames resized to (resize_width, resize_height)
        - frame_id starts at 1
        - timestamp_s = position in video (not wall clock)
    """

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self._config = config or get_config()
        self._target_fps   = self._config.target_fps
        self._resize_w     = self._config.frame_resize_width
        self._resize_h     = self._config.frame_resize_height
        self._frames_dir   = self._config.frames_dir
        self._save_frames  = True  # always save for debugging during hackathon

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def read(
        self, video_path: str | Path, start_frame_id: int = 1,
    ) -> Generator[FrameData, None, None]:
        """
        Primary generator — yields one FrameData per second of video.

        Args:
            video_path: Absolute or relative path to a video file.

        Yields:
            FrameData objects, one per second of video.

        Raises:
            FileNotFoundError: If the video file does not exist.
            RuntimeError: If OpenCV cannot open the video.
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV could not open video: {video_path}")

        source_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_s = total_frames / source_fps if source_fps > 0 else 0

        logger.info(
            "Opening video: %s | source_fps=%.2f | duration=%.1fs | total_frames=%d",
            video_path.name, source_fps, duration_s, total_frames,
        )

        # Number of source frames to skip between extractions.
        # Default: target_fps (e.g. 2 FPS) → skip every source_fps/target_fps frames.
        frame_interval = max(1, round(source_fps / self._target_fps))



        self._frames_dir.mkdir(parents=True, exist_ok=True)

        frame_id      = start_frame_id - 1
        source_frame_index = 0

        try:
            while True:
                # Seek to the next target frame position
                cap.set(cv2.CAP_PROP_POS_FRAMES, source_frame_index)
                ret, bgr_frame = cap.read()

                if not ret:
                    logger.info("Video stream ended at source frame %d", source_frame_index)
                    break

                timestamp_s = source_frame_index / source_fps if source_fps > 0 else frame_id

                try:
                    pil_image = self._process_frame(bgr_frame)
                except Exception as e:
                    logger.warning(
                        "Frame %d (t=%.1fs) could not be processed: %s — skipping",
                        frame_id, timestamp_s, e
                    )
                    source_frame_index += frame_interval
                    continue

                frame_id += 1

                if self._save_frames:
                    self._save_frame(pil_image, frame_id, timestamp_s)

                frame_data = FrameData(
                    frame_id=frame_id,
                    timestamp_s=timestamp_s,
                    image=pil_image,
                    width=pil_image.width,
                    height=pil_image.height,
                )

                logger.debug("Extracted %s", frame_data)
                yield frame_data

                source_frame_index += frame_interval

        finally:
            cap.release()
            logger.info("FrameReader closed. Total frames extracted: %d", frame_id)

    def get_video_info(self, video_path: str | Path) -> dict:
        """
        Returns metadata about a video file without reading all frames.

        Returns:
            dict with keys: fps, total_frames, duration_s, width, height
        """
        video_path = Path(video_path)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        info = {
            "fps":          cap.get(cv2.CAP_PROP_FPS),
            "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "duration_s":   cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(cap.get(cv2.CAP_PROP_FPS), 1),
            "width":        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height":       int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
        cap.release()
        return info

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _process_frame(self, bgr_frame: np.ndarray) -> Image.Image:
        """
        Convert BGR numpy array → resized RGB PIL Image.

        OpenCV reads BGR by default. Pillow expects RGB.
        We resize here to reduce VLM memory and inference time.
        """
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame)

        if pil_image.width != self._resize_w or pil_image.height != self._resize_h:
            pil_image = pil_image.resize(
                (self._resize_w, self._resize_h),
                Image.Resampling.LANCZOS,
            )
        return pil_image

    def _save_frame(self, image: Image.Image, frame_id: int, timestamp_s: float) -> None:
        """Save frame as JPEG for debugging and offline replay."""
        filename = self._frames_dir / f"frame_{frame_id:04d}_t{timestamp_s:.1f}s.jpg"
        try:
            image.save(str(filename), format="JPEG", quality=90)
        except Exception as e:
            logger.warning("Could not save frame %d: %s", frame_id, e)
