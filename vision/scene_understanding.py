"""
vision/scene_understanding.py — Scene Enrichment & Spatial Reasoning

WHY THIS EXISTS:
    The raw VLM output gives us objects and some relationships.
    But we can derive MORE from geometric analysis of bounding boxes:
    - If Object A's bbox center is left of Object B → "left_of" relationship
    - If Object A's y2 is close to Object B's y1 → "on" relationship
    - Room type can be inferred from the object inventory (even without labels)

    This module adds a second intelligence layer on top of raw VLM output,
    making the world model richer without additional VLM calls (free inference).
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

from models.object import BoundingBox, DetectedObject
from models.observation import EnrichedScene, SceneFrame
from models.relationship import DetectedRelationship
from vision.action_detector import ActionDetector
from vision.spatial_3d import Spatial3DReasoningEngine

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Room classification rules (object inventory → room type)
# ---------------------------------------------------------------------------

ROOM_SIGNATURES: Dict[str, List[str]] = {
    "office":      ["laptop", "computer", "monitor", "keyboard", "mouse", "desk", "printer", "whiteboard"],
    "kitchen":     ["refrigerator", "stove", "microwave", "sink", "oven", "toaster", "kettle"],
    "bedroom":     ["bed", "pillow", "blanket", "dresser", "wardrobe", "nightstand"],
    "living_room": ["sofa", "couch", "tv", "television", "coffee table", "remote"],
    "classroom":   ["whiteboard", "desk", "chair", "projector", "board", "student"],
    "lab":         ["microscope", "flask", "beaker", "computer", "equipment", "sensor"],
    "bathroom":    ["toilet", "sink", "shower", "bathtub", "mirror"],
}

# Electronic device classes for category queries
ELECTRONIC_CLASSES = {
    "laptop", "computer", "monitor", "keyboard", "mouse", "phone",
    "tablet", "tv", "television", "printer", "projector", "speaker",
    "camera", "router",
}

FURNITURE_CLASSES = {
    "chair", "desk", "table", "sofa", "couch", "bed", "shelf",
    "bookshelf", "cabinet", "drawer", "wardrobe", "dresser",
}


class SceneUnderstanding:
    """
    Enriches a SceneFrame with derived knowledge.

    Takes a SceneFrame from the parser and:
    1. Infers room type from object inventory
    2. Derives spatial relationships from 2D and 3D bounding geometry
    3. Adds scene-level context (object categories, density, etc.)

    Returns an EnrichedScene — the final typed input to the reconciler.
    """

    def __init__(self) -> None:
        self._spatial_3d = Spatial3DReasoningEngine()
        self._action_detector = ActionDetector()

    def enrich(self, scene: SceneFrame) -> EnrichedScene:
        """
        Enrich a SceneFrame with derived knowledge.

        Args:
            scene: Raw output from SceneParser

        Returns:
            EnrichedScene with derived relationships, room type, and detected actions
        """
        derived_rels   = self._derive_spatial_relationships(scene.objects)
        inferred_room  = self._infer_room_type(scene)
        scene_context  = self._build_scene_context(scene)
        actions        = self._action_detector.detect_actions(
            scene.objects, scene.frame_id, scene.timestamp_s
        )

        enriched = EnrichedScene(
            scene=scene,
            derived_relationships=derived_rels,
            inferred_room_type=inferred_room,
            scene_context=scene_context,
            actions=actions,
        )

        logger.debug(
            "Frame %d enriched: room=%s, +%d derived_rels, +%d actions, context=%s",
            scene.frame_id, inferred_room,
            len(derived_rels), len(actions), list(scene_context.keys()),
        )
        return enriched

    # ------------------------------------------------------------------
    # 1. Room Type Inference
    # ------------------------------------------------------------------

    def _infer_room_type(self, scene: SceneFrame) -> str:
        """
        Infer room type from object inventory using signature matching.

        Scoring: each matching object class adds 1 point to the room score.
        Returns the room with highest score, or the VLM-reported room as fallback.
        """
        # If VLM already gave a specific room type, trust it (but still validate)
        vlm_room = scene.room.lower().replace(" ", "_")
        if vlm_room in ROOM_SIGNATURES:
            return vlm_room

        class_names = {obj.class_name.lower() for obj in scene.objects}
        scores: Dict[str, int] = {}

        for room_type, signatures in ROOM_SIGNATURES.items():
            score = sum(1 for sig in signatures if any(sig in cls for cls in class_names))
            if score > 0:
                scores[room_type] = score

        if not scores:
            return vlm_room if vlm_room else "unknown"

        best_room = max(scores, key=lambda r: scores[r])
        logger.debug(
            "Frame %d room inference: scores=%s → %s",
            scene.frame_id, scores, best_room,
        )
        return best_room

    # ------------------------------------------------------------------
    # 2. Spatial Relationship Derivation (2D & 3D)
    # ------------------------------------------------------------------

    def _derive_spatial_relationships(
        self, objects: List[DetectedObject]
    ) -> List[DetectedRelationship]:
        """
        Derive spatial relationships from bounding box geometry.

        When 3D depth Z is available, uses Spatial3DReasoningEngine for metric 3D topology.
        Otherwise falls back to 2D geometric heuristics.
        """
        has_depth = any(obj.depth_z is not None or (obj.bbox and obj.bbox.depth_z is not None) for obj in objects)
        if has_depth:
            rels_3d = self._spatial_3d.derive_3d_relationships(objects)
            if rels_3d:
                return rels_3d

        derived: List[DetectedRelationship] = []
        bbox_objects = [obj for obj in objects if obj.bbox is not None]

        if len(bbox_objects) < 2:
            return derived

        for i, obj_a in enumerate(bbox_objects):
            for j, obj_b in enumerate(bbox_objects):
                if i >= j:
                    continue
                rel = self._spatial_relation(obj_a, obj_b)
                if rel:
                    derived.append(rel)

        return derived

    def _spatial_relation(
        self, a: DetectedObject, b: DetectedObject
    ) -> Optional[DetectedRelationship]:
        """Determine the primary spatial relationship between two bboxed objects."""
        if a.bbox is None or b.bbox is None:
            return None

        cx_a, cy_a = a.bbox.center
        cx_b, cy_b = b.bbox.center

        dx = cx_a - cx_b  # positive → a is to the right of b
        dy = cy_a - cy_b  # positive → a is below b (screen coords)

        abs_dx = abs(dx)
        abs_dy = abs(dy)

        # "on" relationship: a is above b and vertically close
        # (y_bottom of a is near y_top of b)
        if abs_dy > abs_dx:
            if dy < 0 and abs(a.bbox.y2 - b.bbox.y1) < 50:
                return DetectedRelationship(
                    subject=a.class_name, subject_ref=a.id,
                    predicate="on",
                    object=b.class_name, object_ref=b.id,
                    confidence=0.6,
                )
            elif dy > 0:
                return DetectedRelationship(
                    subject=a.class_name, subject_ref=a.id,
                    predicate="above" if dy < -30 else "near",
                    object=b.class_name, object_ref=b.id,
                    confidence=0.5,
                )
        else:
            # Horizontal relationship
            if dx < 0:
                return DetectedRelationship(
                    subject=a.class_name, subject_ref=a.id,
                    predicate="left_of",
                    object=b.class_name, object_ref=b.id,
                    confidence=0.6,
                )
            else:
                return DetectedRelationship(
                    subject=a.class_name, subject_ref=a.id,
                    predicate="right_of",
                    object=b.class_name, object_ref=b.id,
                    confidence=0.6,
                )

    # ------------------------------------------------------------------
    # 3. Scene Context
    # ------------------------------------------------------------------

    def _build_scene_context(self, scene: SceneFrame) -> Dict:
        """
        Build metadata about the scene for downstream use.

        Includes: object categories, density estimate, notable objects.
        """
        class_names = {obj.class_name.lower() for obj in scene.objects}

        electronics = [
            obj.class_name for obj in scene.objects
            if obj.class_name.lower() in ELECTRONIC_CLASSES
        ]
        furniture = [
            obj.class_name for obj in scene.objects
            if obj.class_name.lower() in FURNITURE_CLASSES
        ]
        people = [
            obj for obj in scene.objects
            if obj.class_name.lower() in {"person", "human", "man", "woman", "child"}
        ]

        avg_confidence = (
            sum(obj.confidence for obj in scene.objects) / len(scene.objects)
            if scene.objects else 0.0
        )

        return {
            "total_objects":    len(scene.objects),
            "electronics":      electronics,
            "furniture":        furniture,
            "people_count":     len(people),
            "avg_confidence":   round(avg_confidence, 3),
            "has_bboxes":       any(obj.bbox is not None for obj in scene.objects),
            "parse_success":    scene.parse_success,
        }
