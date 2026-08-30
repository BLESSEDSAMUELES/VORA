"""
vision/cv_detector.py — OpenCV + YOLOv8 Object Detector

WHY THIS EXISTS:
    Moondream (VLM) is great at describing scenes in natural language but:
      - Never outputs bounding boxes
      - Inconsistently outputs JSON, causing parser fallbacks
      - Detects 0 objects when prompt/model mismatch occurs

    YOLOv8n solves all of this:
      - Real-time detection on 80 COCO classes (chairs, laptops, monitors, etc.)
      - Returns pixel-accurate bounding boxes every time
      - Runs offline after initial model download (~6MB ONNX)
      - Perfect for office/room scenes

    The model weights are cached at ~/.cache/ultralytics/ after first download.
    Subsequent runs are fully offline.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# COCO class names (80 classes) — subset most relevant to indoor/office scenes
COCO_CLASS_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]


@dataclass
class CVDetection:
    """A single object detection from the CV pipeline."""
    class_id: int
    class_name: str
    confidence: float
    x1: float          # Pixel coords (absolute)
    y1: float
    x2: float
    y2: float
    frame_width: int
    frame_height: int

    @property
    def bbox_normalized(self):
        """Returns (x1, y1, x2, y2) normalized 0-1."""
        return (
            self.x1 / self.frame_width,
            self.y1 / self.frame_height,
            self.x2 / self.frame_width,
            self.y2 / self.frame_height,
        )

    @property
    def location_hint(self) -> str:
        """Rough location based on bbox center position."""
        cx = (self.x1 + self.x2) / 2 / self.frame_width
        cy = (self.y1 + self.y2) / 2 / self.frame_height
        h = "left" if cx < 0.33 else ("right" if cx > 0.66 else "center")
        v = "top" if cy < 0.4 else ("bottom" if cy > 0.7 else "middle")
        return f"{v}-{h}"

    def to_dict(self) -> dict:
        return {
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "bbox_x1": round(self.x1, 1),
            "bbox_y1": round(self.y1, 1),
            "bbox_x2": round(self.x2, 1),
            "bbox_y2": round(self.y2, 1),
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
            "location": self.location_hint,
        }


class CVDetector:
    """
    YOLOv8-based object detector using ultralytics.

    Usage:
        detector = CVDetector()
        detections = detector.detect(pil_image)

    On first call, downloads YOLOv8n weights (~6MB ONNX) to ~/.cache/ultralytics.
    All subsequent calls are fully offline.
    """

    # Minimum confidence threshold for a detection to be reported
    CONFIDENCE_THRESHOLD = 0.35

    # Maximum detections per frame (prevents clutter)
    MAX_DETECTIONS = 30

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        confidence: float = CONFIDENCE_THRESHOLD,
    ) -> None:
        self._model_name = model_name
        self._confidence = confidence
        self._model = None
        self._available = False
        self._load_model()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, image: Image.Image) -> List[CVDetection]:
        """
        Run YOLOv8 detection on a PIL image.

        Returns:
            List of CVDetection objects, sorted by confidence descending.
            Returns empty list if model unavailable or error occurs.
        """
        if not self._available or self._model is None:
            return []

        try:
            # Convert PIL → numpy (RGB)
            img_np = np.array(image.convert("RGB"))
            w, h = image.size

            results = self._model(
                img_np,
                conf=self._confidence,
                verbose=False,
            )

            detections: List[CVDetection] = []
            for result in results:
                if result.boxes is None:
                    continue
                boxes = result.boxes
                for i in range(len(boxes)):
                    try:
                        cls_id = int(boxes.cls[i].item())
                        conf   = float(boxes.conf[i].item())
                        xyxy   = boxes.xyxy[i].cpu().numpy()
                        x1, y1, x2, y2 = float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])

                        cls_name = COCO_CLASS_NAMES[cls_id] if cls_id < len(COCO_CLASS_NAMES) else f"class_{cls_id}"

                        detections.append(CVDetection(
                            class_id=cls_id,
                            class_name=cls_name,
                            confidence=conf,
                            x1=x1, y1=y1, x2=x2, y2=y2,
                            frame_width=w,
                            frame_height=h,
                        ))
                    except Exception as e:
                        logger.debug("Skipping detection %d: %s", i, e)

            # Sort by confidence, cap at max
            detections.sort(key=lambda d: d.confidence, reverse=True)
            detections = detections[:self.MAX_DETECTIONS]

            logger.info(
                "CVDetector: %d detections (conf≥%.2f) [model=%s]",
                len(detections), self._confidence, self._model_name,
            )
            return detections

        except Exception as e:
            logger.error("CVDetector.detect() failed: %s", e)
            return []

    def is_available(self) -> bool:
        return self._available

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        try:
            from ultralytics import YOLO
            logger.info("Loading YOLOv8 model: %s (downloads on first run)", self._model_name)
            self._model = YOLO(self._model_name)
            self._available = True
            logger.info("✅ YOLOv8 model ready: %s", self._model_name)
        except ImportError:
            logger.warning(
                "ultralytics not installed — CV detector disabled. "
                "Install with: pip install ultralytics"
            )
            self._available = False
        except Exception as e:
            logger.error("Failed to load YOLOv8 model '%s': %s", self._model_name, e)
            self._available = False
