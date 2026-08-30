"""
vision/detector.py — VLM Inference via Ollama (Moondream2)

WHY THIS EXISTS:
    Isolates all Ollama API calls and prompt engineering in one place.
    The rest of the system never knows which VLM is running.
    Moondream2 is the primary model — fast, lightweight, and fits fully
    into GPU VRAM (1.7GB) for maximum speed.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import time
from typing import Optional

from PIL import Image

from config import AppConfig, get_config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Prompt Templates — Optimized for Moondream2
# ---------------------------------------------------------------------------

SCENE_ANALYSIS_PROMPT = """\
Identify every distinct object in this image.
Output a simple comma-separated list of the objects you see.
CRITICAL: If you see multiple instances of the exact same type of object, you MUST list that object's name multiple times in the list, once for each instance you see.
For instance, if there are 4 of a certain item, write that item's name 4 times separated by commas.
Do NOT output anything else. Do NOT hallucinate objects that are not clearly visible.
"""


# ---------------------------------------------------------------------------
# VisionDetector
# ---------------------------------------------------------------------------

class VisionDetector:
    """
    Calls Ollama to analyze a frame using Moondream2.
    Returns natural language text. The SceneParser uses regex to extract known objects.
    This avoids complex JSON parsing which Moondream struggles with, maximizing speed and accuracy.
    """

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self._config        = config or get_config()
        self._primary_model = self._config.vision_model     # moondream
        self._host          = self._config.ollama_host
        self._temperature   = self._config.vision_temperature
        self._max_tokens    = 512
        self._retries       = self._config.vision_retries
        self._client        = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze_frame(
        self,
        image: Image.Image,
        frame_id: int,
        use_simple_prompt: bool = False,
    ) -> Optional[str]:
        """
        Analyze a PIL image and return plain text description.
        The SceneParser will use its regex fallback to extract objects.
        """
        image_b64 = self._image_to_base64(image)
        
        for attempt in range(1, self._retries + 1):
            try:
                start = time.monotonic()
                result = self._call_ollama(image_b64, SCENE_ANALYSIS_PROMPT)
                elapsed = time.monotonic() - start

                if result and result.strip():
                    logger.info(
                        "Frame %d: VLM response in %.1fs (attempt %d/%d) [model=%s]",
                        frame_id, elapsed, attempt, self._retries, self._primary_model,
                    )
                    return result

                logger.warning("Frame %d: Empty VLM response (attempt %d/%d)", frame_id, attempt, self._retries)

            except Exception as e:
                logger.error("Frame %d: VLM call failed (attempt %d/%d): %s", frame_id, attempt, self._retries, e)

        logger.error("Frame %d: All VLM attempts failed", frame_id)
        return None

    def is_available(self) -> bool:
        """Check if Ollama is running and the vision model is accessible."""
        try:
            client = self._get_client()
            if client is None:
                return False
            response = client.list()
            if hasattr(response, "models"):
                model_names = [getattr(m, "model", "") for m in response.models]
            elif isinstance(response, dict):
                model_names = [m.get("name", "") for m in response.get("models", [])]
            else:
                model_names = []

            if any(self._primary_model in name for name in model_names):
                logger.info("Primary vision model '%s' is available", self._primary_model)
                return True

            logger.warning("No vision model found. Available: %s", model_names)
            return False
        except Exception as e:
            logger.error("Ollama availability check failed: %s", e)
            return False

    def get_available_models(self) -> list:
        try:
            client = self._get_client()
            if client is None:
                return []
            response = client.list()
            if hasattr(response, "models"):
                return [getattr(m, "model", "") for m in response.models]
            return []
        except Exception:
            return []

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_client(self):
        if self._client is None:
            try:
                import ollama
                self._client = ollama.Client(host=self._host)
            except ImportError:
                logger.error("ollama package not installed")
                return None
        return self._client

    def _call_ollama(self, image_b64: str, prompt: str) -> Optional[str]:
        client = self._get_client()
        if client is None:
            return None

        try:
            response = client.chat(
                model=self._primary_model,
                messages=[{
                    "role": "user",
                    "content": prompt,
                    "images": [image_b64],
                }],
                options={
                    "temperature":  self._temperature,
                    "num_predict":  self._max_tokens,
                },
            )
            if hasattr(response, "message") and hasattr(response.message, "content"):
                return response.message.content.strip()
            if isinstance(response, dict):
                return response.get("message", {}).get("content", "").strip()
        except Exception as e:
            logger.error("API failed for %s: %s", self._primary_model, e)

        return None

    def _image_to_base64(self, image: Image.Image) -> str:
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")
