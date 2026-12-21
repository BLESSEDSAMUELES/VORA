"""
vision/embeddings.py — Visual Appearance Feature Extractor & Re-ID

Extracts normalized visual appearance embeddings for detected bounding box crops.
Computes cosine similarity to track objects across camera pans, occlusions,
and cross-quadrant movements.
"""

from __future__ import annotations

import logging
import threading
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def cosine_similarity(
    vec1: Union[List[float], np.ndarray],
    vec2: Union[List[float], np.ndarray],
) -> float:
    """
    Computes cosine similarity between two feature vectors:
    cos_sim = (u . v) / (||u|| * ||v||)
    Returns float in [-1.0, 1.0].
    """
    if vec1 is None or vec2 is None:
        return 0.0
    u = np.asarray(vec1, dtype=np.float32)
    v = np.asarray(vec2, dtype=np.float32)

    norm_u = np.linalg.norm(u)
    norm_v = np.linalg.norm(v)

    if norm_u < 1e-6 or norm_v < 1e-6:
        return 0.0

    return float(np.dot(u, v) / (norm_u * norm_v))


class AppearanceEmbedder:
    """
    Visual feature extractor for object Re-Identification (Re-ID).

    Uses a fast spatial-color-texture descriptor with L2 normalization,
    optionally upgrading to deep torchvision backbones when available.
    """

    def __init__(self, embedding_dim: int = 64) -> None:
        self.embedding_dim = embedding_dim
        self._deep_model = None
        self._lock = threading.Lock()
        self._try_init_deep_backbone()

    def _try_init_deep_backbone(self) -> None:
        """Attempt to load a lightweight deep feature extractor if available."""
        try:
            import torch
            import torchvision.models as models
            import torchvision.transforms as transforms

            # Use pretrained lightweight mobilenet or resnet if available
            weights = models.MobileNet_V3_Small_Weights.DEFAULT
            model = models.mobilenet_v3_small(weights=weights)
            model.classifier = torch.nn.Identity()  # Return 576-dim feature pooling
            model.eval()
            self._deep_model = model
            self._transform = transforms.Compose([
                transforms.Resize((128, 128)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            logger.info("AppearanceEmbedder: MobileNetV3 deep visual backbone loaded.")
        except Exception as e:
            logger.info("AppearanceEmbedder: Using spatial-color HSV descriptor (lightweight mode).")
            self._deep_model = None

    def extract_crop(
        self,
        image: Union[Image.Image, np.ndarray],
        bbox: Union[Tuple[float, float, float, float], List[float]],
    ) -> Optional[np.ndarray]:
        """Crops an object region from image according to bounding box [x1, y1, x2, y2]."""
        if isinstance(image, Image.Image):
            img_np = np.array(image.convert("RGB"))
        else:
            img_np = image

        h, w = img_np.shape[:2]
        x1, y1, x2, y2 = [int(round(c)) for c in bbox]

        # Clamp coordinates
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(x1 + 1, min(w, x2))
        y2 = max(y1 + 1, min(h, y2))

        crop = img_np[y1:y2, x1:x2]
        if crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 4:
            return None
        return crop

    def extract_embedding(
        self,
        image: Union[Image.Image, np.ndarray],
        bbox: Optional[Union[Tuple[float, float, float, float], List[float]]] = None,
    ) -> List[float]:
        """
        Extracts a normalized visual feature embedding vector for an object crop.

        Args:
            image: Full frame image or pre-cropped object patch.
            bbox: [x1, y1, x2, y2] pixel coordinates. If None, uses entire image.

        Returns:
            List of floats representing L2-normalized feature vector.
        """
        if bbox is not None:
            patch = self.extract_crop(image, bbox)
        else:
            patch = np.array(image) if isinstance(image, Image.Image) else image

        if patch is None or patch.size == 0:
            # Fallback zero vector
            return [0.0] * self.embedding_dim

        # If deep model is active, run forward pass
        if self._deep_model is not None:
            try:
                import torch
                pil_patch = Image.fromarray(patch)
                tensor = self._transform(pil_patch).unsqueeze(0)
                with self._lock, torch.no_grad():   # shared across workspaces
                    features = self._deep_model(tensor).squeeze().cpu().numpy()
                norm = np.linalg.norm(features)
                if norm > 1e-6:
                    features = features / norm
                return [round(float(x), 5) for x in features.tolist()]
            except Exception as e:
                logger.debug("Deep feature extraction failed: %s, using histogram fallback.", e)

        # Fast Spatial-Color HSV & Texture Descriptor (deterministic & invariant)
        return self._compute_spatial_color_histogram(patch)

    def _compute_spatial_color_histogram(self, patch: np.ndarray) -> List[float]:
        """
        Computes spatial quadrant HSV color histograms + Sobel gradient texture.
        Yields a 64-dimensional L2-normalized vector.
        """
        patch_rgb = patch if patch.ndim == 3 else cv2.cvtColor(patch, cv2.COLOR_GRAY2RGB)
        patch_hsv = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2HSV)

        # Resize to standard patch
        patch_hsv = cv2.resize(patch_hsv, (48, 48))

        # Split into 4 quadrants (top-left, top-right, bottom-left, bottom-right)
        h, w = patch_hsv.shape[:2]
        quads = [
            patch_hsv[0 : h // 2, 0 : w // 2],
            patch_hsv[0 : h // 2, w // 2 : w],
            patch_hsv[h // 2 : h, 0 : w // 2],
            patch_hsv[h // 2 : h, w // 2 : w],
        ]

        features = []
        quad_pixels = max(1, (h // 2) * (w // 2))
        for quad in quads:
            # 8 Hue bins + 4 Saturation bins + 2 Value bins = 14 features per quadrant
            h_hist = cv2.calcHist([quad], [0], None, [8], [0, 180]).flatten() / quad_pixels
            s_hist = cv2.calcHist([quad], [1], None, [4], [0, 256]).flatten() / quad_pixels
            v_hist = cv2.calcHist([quad], [2], None, [2], [0, 256]).flatten() / quad_pixels
            features.extend(h_hist)
            features.extend(s_hist)
            features.extend(v_hist)

        # Add 8 edge texture features via Sobel gradients on grayscale
        gray = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        total_pixels = max(1, gray.shape[0] * gray.shape[1])
        mag_hist = cv2.calcHist([mag], [0], None, [8], [0, 255]).flatten() / total_pixels
        features.extend(mag_hist)

        # Pad or truncate to self.embedding_dim (64)
        vec = np.array(features[: self.embedding_dim], dtype=np.float32)
        if len(vec) < self.embedding_dim:
            vec = np.pad(vec, (0, self.embedding_dim - len(vec)))

        # L2 Normalize
        norm = np.linalg.norm(vec)
        if norm > 1e-6:
            vec = vec / norm

        return [round(float(x), 5) for x in vec.tolist()]
