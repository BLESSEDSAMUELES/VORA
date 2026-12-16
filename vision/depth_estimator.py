"""
vision/depth_estimator.py — Monocular Depth Estimator & 3D Spatial Metrics

Estimates dense per-pixel depth maps from single 2D video frames.
Computes median depth Z in [0.0, 1.0] and metric distances for detected entities.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from models.object import BoundingBox

logger = logging.getLogger(__name__)


class MonocularDepthEstimator:
    """
    Generates normalized dense depth maps and extracts 3D object depths.

    Z = 0.0 is closest to camera; Z = 1.0 is farthest (infinity).
    """

    def __init__(self) -> None:
        self._deep_model = None
        self._try_load_deep_model()

    def _try_load_deep_model(self) -> None:
        """Attempts to load a MiDaS / DepthAnything model if PyTorch is available."""
        try:
            import torch
            # Check for lightweight DPT or MiDaS small
            model_type = "MiDaS_small"
            midas = torch.hub.load("intel-isl/MiDaS", model_type, pretrained=True, verbose=False, trust_repo=True)
            midas.eval()
            self._deep_model = midas
            self._transforms = torch.hub.load("intel-isl/MiDaS", "transforms", verbose=False, trust_repo=True).small_transform
            logger.info("MonocularDepthEstimator: Deep MiDaS small model loaded.")
        except Exception as e:
            logger.info("MonocularDepthEstimator: Using geometric perspective depth engine (fast heuristic mode).")
            self._deep_model = None

    def estimate_depth_map(self, image: Union[Image.Image, np.ndarray]) -> np.ndarray:
        """
        Generates a 2D float32 depth map normalized to [0.0, 1.0].

        Args:
            image: Full frame as PIL Image or numpy RGB array.

        Returns:
            np.ndarray of shape (H, W) with values in [0.0, 1.0].
        """
        if isinstance(image, Image.Image):
            img_np = np.array(image.convert("RGB"))
        else:
            img_np = image

        h, w = img_np.shape[:2]

        if self._deep_model is not None:
            try:
                import torch
                input_batch = self._transforms(img_np)
                with torch.no_grad():
                    prediction = self._deep_model(input_batch)
                    prediction = torch.nn.functional.interpolate(
                        prediction.unsqueeze(1),
                        size=(h, w),
                        mode="bicubic",
                        align_corners=False,
                    ).squeeze()
                    depth = prediction.cpu().numpy()

                # Invert so 0=near, 1=far (MiDaS outputs disparity where large=near)
                depth = -depth
                d_min, d_max = depth.min(), depth.max()
                if d_max > d_min:
                    depth = (depth - d_min) / (d_max - d_min)
                return depth.astype(np.float32)
            except Exception as e:
                logger.debug("Deep depth estimation failed: %s, falling back to geometric model.", e)

        # Geometric Perspective & Gradient Depth Model (Indoor Camera Geometry)
        # In indoor scenes, objects lower in the frame (larger y) rest on ground/table
        # closer to the camera, while objects higher in the frame (smaller y) are farther.
        y_coords = np.linspace(1.0, 0.2, h, dtype=np.float32)[:, None]
        base_depth = 1.0 - np.tile(y_coords, (1, w))

        # Add Sobel edge defocus cue: sharp edges correlate with foreground in focus
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        laplacian = cv2.Laplacian(gray, cv2.CV_32F)
        blur_cue = cv2.GaussianBlur(np.abs(laplacian), (21, 21), 0)
        b_min, b_max = blur_cue.min(), blur_cue.max()
        if b_max > b_min:
            blur_cue = (blur_cue - b_min) / (b_max - b_min)
            base_depth = 0.85 * base_depth + 0.15 * (1.0 - blur_cue)

        # Normalize to [0.0, 1.0]
        base_depth = np.clip(base_depth, 0.0, 1.0)
        return base_depth.astype(np.float32)

    def estimate_object_depth(
        self,
        depth_map: np.ndarray,
        bbox: Union[BoundingBox, List[float], Tuple[float, float, float, float]],
    ) -> Tuple[float, float]:
        """
        Calculates the median depth Z in [0.0, 1.0] and metric distance (m) for a bounding box.

        Returns:
            (depth_z, distance_m)
        """
        if isinstance(bbox, BoundingBox):
            x1, y1, x2, y2 = bbox.x1, bbox.y1, bbox.x2, bbox.y2
        else:
            x1, y1, x2, y2 = bbox

        h, w = depth_map.shape[:2]
        ix1 = max(0, min(w - 1, int(round(x1))))
        iy1 = max(0, min(h - 1, int(round(y1))))
        ix2 = max(ix1 + 1, min(w, int(round(x2))))
        iy2 = max(iy1 + 1, min(h, int(round(y2))))

        crop = depth_map[iy1:iy2, ix1:ix2]
        if crop.size == 0:
            return 0.5, 2.5

        # Use median to avoid edge boundary artifacts
        z = float(np.median(crop))
        z = max(0.0, min(1.0, z))

        # Approximate metric distance in meters: 0.5m (near) to 8.0m (far)
        # Linear/perspective mapping: D = 0.5 + 7.5 * Z
        distance_m = round(0.5 + 7.5 * z, 2)

        return round(z, 3), distance_m
