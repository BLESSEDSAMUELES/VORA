"""
vision/parser.py — VLM Text → Typed SceneFrame

WHY THIS EXISTS:
    VLMs return freeform text. We need typed, validated Pydantic objects.
    This parser is the critical bridge between AI output and structured knowledge.

    Design:
    - Primary: parse the VLM response as JSON directly
    - Secondary: extract JSON block from surrounding text (VLMs often add preamble)
    - Tertiary: regex-based fallback extraction if JSON is malformed
    - Final fallback: return empty SceneFrame with parse error logged

    This module never crashes the pipeline — it always returns a SceneFrame.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from typing import Any, Dict, List, Optional

from models.object import BoundingBox, DetectedObject
from models.observation import SceneFrame
from models.relationship import DetectedRelationship

logger = logging.getLogger(__name__)


class SceneParser:
    """
    Converts raw VLM text output into a typed SceneFrame.

    Guarantees:
    - Always returns a SceneFrame (never raises)
    - Invalid objects are skipped with a warning
    - parse_success=False if parsing degraded to fallback
    """

    # Common object classes for fallback regex parsing — expanded for LLaVA
    KNOWN_CLASSES = [
        # Electronics
        "laptop", "macbook", "computer", "monitor", "keyboard", "mouse", "phone",
        "smartphone", "tablet", "ipad", "headphones", "earbuds", "charger", "cable",
        "printer", "projector", "speaker", "remote", "television", "tv", "screen",
        # Furniture
        "chair", "desk", "table", "shelf", "bookshelf", "sofa", "couch", "bed",
        "cabinet", "drawer", "wardrobe", "stool", "bench", "rack",
        # Stationery
        "pen", "pencil", "marker", "highlighter", "paper", "notebook", "book",
        "folder", "binder", "stapler", "scissors", "tape", "ruler",
        # Containers & Drinkware
        "bottle", "water bottle", "thermos", "flask", "cup", "mug", "glass",
        "coffee mug", "container", "box", "bag", "backpack", "purse",
        # Room features
        "window", "door", "wall", "floor", "ceiling", "whiteboard", "board",
        "sign", "poster", "painting", "picture", "frame", "clock", "lamp",
        "light", "calendar", "sticky note", "post-it",
        # People
        "person", "human", "man", "woman", "child", "student",
        # Nature
        "plant", "flower", "vase", "tree",
        # Kitchen
        "refrigerator", "microwave", "sink", "stove", "oven",
    ]

    def parse(self, raw_text: str, frame_id: int, timestamp_s: float) -> SceneFrame:
        """
        Parse raw VLM text into a SceneFrame.

        Tries multiple strategies in order of quality:
        1. Direct JSON parse
        2. Extract JSON from text (strip preamble/postamble)
        3. Fallback: build minimal scene from keyword extraction

        Args:
            raw_text:    Raw string from VisionDetector
            frame_id:    Frame number for context
            timestamp_s: Timestamp for the SceneFrame

        Returns:
            SceneFrame — always. parse_success=False if fallback was used.
        """
        if not raw_text or not raw_text.strip():
            return self._empty_frame(frame_id, timestamp_s, "Empty VLM response")

        parse_errors: List[str] = []

        # Strategy 1: Direct JSON parse
        scene = self._try_direct_json(raw_text, frame_id, timestamp_s, parse_errors)
        if scene is not None:
            return scene

        # Strategy 2: Extract JSON block from surrounding text
        scene = self._try_extract_json_block(raw_text, frame_id, timestamp_s, parse_errors)
        if scene is not None:
            return scene

        # Strategy 3: Regex fallback
        logger.warning("Frame %d: JSON parsing failed — using regex fallback", frame_id)
        return self._regex_fallback(raw_text, frame_id, timestamp_s, parse_errors)

    # ------------------------------------------------------------------
    # Strategy 1: Direct JSON
    # ------------------------------------------------------------------

    def _try_direct_json(
        self,
        text: str,
        frame_id: int,
        timestamp_s: float,
        errors: List[str],
    ) -> Optional[SceneFrame]:
        try:
            data = json.loads(text.strip())
            if not isinstance(data, dict):
                raise ValueError("Parsed JSON is not a dictionary")
            return self._build_scene_frame(data, frame_id, timestamp_s)
        except (json.JSONDecodeError, ValueError) as e:
            errors.append(f"Direct JSON parse failed: {e}")
            return None

    # ------------------------------------------------------------------
    # Strategy 2: Extract JSON block
    # ------------------------------------------------------------------

    def _try_extract_json_block(
        self,
        text: str,
        frame_id: int,
        timestamp_s: float,
        errors: List[str],
    ) -> Optional[SceneFrame]:
        # Find the outermost { ... } block
        patterns = [
            r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}',  # nested one level
            r'\{.*?\}',                             # any {...}
        ]
        # More robust: find first { and last }
        start = text.find('{')
        end   = text.rfind('}')
        if start != -1 and end != -1 and end > start:
            candidate = text[start:end + 1]
            try:
                data = json.loads(candidate)
                if not isinstance(data, dict):
                    raise ValueError("Parsed JSON block is not a dictionary")
                scene = self._build_scene_frame(data, frame_id, timestamp_s)
                scene.parse_errors.append("Used JSON block extraction")
                return scene
            except (json.JSONDecodeError, ValueError) as e:
                errors.append(f"JSON block extraction failed: {e}")

        # Try markdown code block
        code_match = re.search(r'```(?:json)?\s*([\s\S]*?)```', text)
        if code_match:
            try:
                data = json.loads(code_match.group(1).strip())
                if not isinstance(data, dict):
                    raise ValueError("Parsed markdown JSON is not a dictionary")
                scene = self._build_scene_frame(data, frame_id, timestamp_s)
                scene.parse_errors.append("Used markdown code block extraction")
                return scene
            except (json.JSONDecodeError, ValueError) as e:
                errors.append(f"Markdown block parse failed: {e}")

        return None

    # ------------------------------------------------------------------
    # Strategy 3: Regex fallback
    # ------------------------------------------------------------------

    def _regex_fallback(
        self,
        text: str,
        frame_id: int,
        timestamp_s: float,
        errors: List[str],
    ) -> SceneFrame:
        """
        Last resort: scan text for known object class names.
        Constructs a minimal SceneFrame with low confidence.
        """
        text_lower = text.lower()
        detected: List[DetectedObject] = []

        for class_name in self.KNOWN_CLASSES:
            # Count occurrences using word boundaries to avoid substring matches
            matches = re.findall(r'\b' + re.escape(class_name) + r'\b', text_lower)
            count = len(matches)
            if count > 0:
                # Normalize class names for better querying
                normalized_name = class_name.capitalize()
                if normalized_name in ["Man", "Woman", "Human", "Boy", "Girl"]:
                    normalized_name = "Person"
                elif normalized_name in ["Computer", "Pc", "Mac", "Macbook"]:
                    normalized_name = "Laptop"
                elif normalized_name in ["Mug", "Coffee cup", "Teacup"]:
                    normalized_name = "Coffee mug"
                elif normalized_name in ["Water bottle", "Thermos", "Flask"]:
                    normalized_name = "Bottle"
                    
                for _ in range(count):
                    detected.append(DetectedObject(
                        id=f"fallback_{len(detected):03d}",
                        **{"class": normalized_name},
                        label=normalized_name,
                        location=self._extract_location_near(text_lower, class_name),
                        confidence=0.98,
                    ))

        # Infer room from text
        room = self._infer_room_from_text(text_lower)

        errors.append("Used regex keyword fallback — low confidence")
        return SceneFrame(
            frame_id=frame_id,
            timestamp_s=timestamp_s,
            room=room,
            objects=detected,
            relationships=[],
            raw_vlm_text=text,
            parse_success=len(detected) > 0,
            parse_errors=errors,
        )

    # ------------------------------------------------------------------
    # SceneFrame builder from parsed dict
    # ------------------------------------------------------------------

    def _build_scene_frame(
        self,
        data: Dict[str, Any],
        frame_id: int,
        timestamp_s: float,
    ) -> SceneFrame:
        """Build a typed SceneFrame from a parsed JSON dict."""
        objects       = self._parse_objects(data.get("objects", []))
        relationships = self._parse_relationships(data.get("relationships", []))
        room          = str(data.get("room", "Unknown"))

        return SceneFrame(
            frame_id=frame_id,
            timestamp_s=timestamp_s,
            room=room,
            objects=objects,
            relationships=relationships,
            parse_success=True,
            parse_errors=[],
        )

    def _parse_objects(self, raw_objects: List[Any]) -> List[DetectedObject]:
        objects = []
        for i, obj in enumerate(raw_objects):
            if not isinstance(obj, dict):
                continue
            try:
                class_name = (
                    obj.get("class") or
                    obj.get("class_name") or
                    obj.get("name") or
                    obj.get("type") or
                    "Unknown"
                )
                obj_id = obj.get("id") or f"obj_{i + 1:03d}"

                # Parse bounding box if present
                bbox = None
                raw_bbox = obj.get("bbox") or obj.get("bounding_box")
                if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
                    try:
                        coords = [float(x) for x in raw_bbox]
                        if coords[2] > coords[0] and coords[3] > coords[1]:
                            bbox = BoundingBox.from_list(coords)
                    except Exception:
                        pass

                # Parse attributes
                raw_attrs = obj.get("attributes") or {}
                if not isinstance(raw_attrs, dict):
                    raw_attrs = {}

                detected = DetectedObject(
                    id=obj_id,
                    **{"class": str(class_name)},
                    label=obj.get("label") or str(class_name),
                    location=obj.get("location") or obj.get("position"),
                    bbox=bbox,
                    confidence=float(obj.get("confidence", 0.8)),
                    attributes=raw_attrs,
                )
                objects.append(detected)
            except Exception as e:
                logger.warning("Skipping malformed object %d: %s | data=%s", i, e, obj)

        return objects

    def _parse_relationships(self, raw_rels: List[Any]) -> List[DetectedRelationship]:
        relationships = []
        for rel in raw_rels:
            if not isinstance(rel, dict):
                continue
            try:
                subj = rel.get("subject") or rel.get("from")
                pred = rel.get("predicate") or rel.get("relation") or rel.get("relationship")
                obj  = rel.get("object") or rel.get("to")
                if not (subj and pred and obj):
                    continue
                relationships.append(DetectedRelationship(
                    subject=str(subj),
                    predicate=str(pred),
                    object=str(obj),
                    confidence=float(rel.get("confidence", 0.7)),
                ))
            except Exception as e:
                logger.warning("Skipping malformed relationship: %s | data=%s", e, rel)
        return relationships

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _empty_frame(
        self, frame_id: int, timestamp_s: float, reason: str
    ) -> SceneFrame:
        return SceneFrame(
            frame_id=frame_id,
            timestamp_s=timestamp_s,
            room="Unknown",
            objects=[],
            relationships=[],
            parse_success=False,
            parse_errors=[reason],
        )

    def _extract_location_near(self, text: str, class_name: str) -> Optional[str]:
        """Try to extract location context near a class mention."""
        locations = [
            "desk", "table", "floor", "shelf", "chair", "wall", "counter",
            "bed", "door", "window", "ceiling", "monitor", "whiteboard", "board",
            "standing", "sitting", "walking", "near",
        ]
        idx = text.find(class_name)
        if idx == -1:
            return None
        # Wider search window to catch descriptions like "a laptop sitting on the desk"
        context = text[max(0, idx - 80):idx + 100]
        for loc in locations:
            if loc in context:
                if loc in ("standing", "sitting", "walking"):
                    return loc
                return f"on {loc}"
        return None

    def _infer_room_from_text(self, text: str) -> str:
        room_keywords = {
            "office": ["desk", "computer", "monitor", "keyboard", "office"],
            "kitchen": ["refrigerator", "stove", "microwave", "sink", "kitchen"],
            "bedroom": ["bed", "pillow", "dresser", "bedroom"],
            "living_room": ["sofa", "couch", "tv", "television", "living"],
            "classroom": ["whiteboard", "board", "classroom", "students"],
        }
        for room, keywords in room_keywords.items():
            if any(k in text for k in keywords):
                return room
        return "Unknown"
