"""
vision/spatial_3d.py — 3D Spatial Reasoning & Geometric Topology Engine

Uses 2D bounding boxes combined with monocular depth estimates Z in [0.0, 1.0]
to derive metric 3D spatial relationships:
- in_front_of / behind
- physical support: on / resting_on (depth-disambiguated)
- inside / contains
- left_of / right_of
- 3D Euclidean proximity
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np

from models.object import BoundingBox, DetectedObject
from models.relationship import DetectedRelationship

logger = logging.getLogger(__name__)


class Spatial3DReasoningEngine:
    """
    Evaluates 3D spatial geometry between object pairs.
    """

    DEPTH_SUPPORT_TOLERANCE = 0.18   # Maximum depth disparity for physical contact (on/inside)
    DEPTH_DEPTH_SEPARATION  = 0.20   # Threshold to declare in_front_of / behind

    def __init__(self) -> None:
        pass

    def derive_3d_relationships(
        self,
        objects: List[DetectedObject],
    ) -> List[DetectedRelationship]:
        """
        Derives pairwise 3D spatial relationships for all detected objects.

        Only evaluates objects that have both bounding boxes and valid depth Z.
        """
        valid_objs = [
            obj for obj in objects
            if obj.bbox is not None and (obj.depth_z is not None or obj.bbox.depth_z is not None)
        ]

        # Sync depth_z onto bbox if needed
        for obj in valid_objs:
            if obj.depth_z is not None and obj.bbox.depth_z is None:
                obj.bbox.depth_z = obj.depth_z

        relationships: List[DetectedRelationship] = []
        n = len(valid_objs)
        if n < 2:
            return relationships

        for i in range(n):
            for j in range(i + 1, n):
                rel = self.evaluate_pair_3d(valid_objs[i], valid_objs[j])
                if rel:
                    relationships.append(rel)

        return relationships

    def evaluate_pair_3d(
        self,
        obj_a: DetectedObject,
        obj_b: DetectedObject,
    ) -> Optional[DetectedRelationship]:
        """
        Evaluates the primary 3D spatial relationship between two entities.
        """
        box_a = obj_a.bbox
        box_b = obj_b.bbox
        if box_a is None or box_b is None:
            return None

        z_a = obj_a.depth_z if obj_a.depth_z is not None else box_a.depth_z
        z_b = obj_b.depth_z if obj_b.depth_z is not None else box_b.depth_z
        if z_a is None or z_b is None:
            return None

        cx_a, cy_a = box_a.center
        cx_b, cy_b = box_b.center

        dx = cx_a - cx_b
        dy = cy_a - cy_b      # positive -> A is below B in image pixels
        dz = z_a - z_b        # positive -> A is farther from camera than B

        # ---------------------------------------------------------------
        # 1. Perspective Occlusion Disambiguation: in_front_of / behind
        # ---------------------------------------------------------------
        # Check horizontal line-of-sight overlap:
        h_overlap = max(0.0, min(box_a.x2, box_b.x2) - max(box_a.x1, box_b.x1))
        has_overlap = h_overlap > min(box_a.width, box_b.width) * 0.25

        if abs(dz) >= self.DEPTH_DEPTH_SEPARATION and has_overlap:
            if dz < 0:
                # A is significantly closer to camera than B
                return DetectedRelationship(
                    subject=obj_a.class_name, subject_ref=obj_a.id,
                    predicate="in_front_of",
                    object=obj_b.class_name, object_ref=obj_b.id,
                    confidence=0.75,
                )
            else:
                # A is significantly farther from camera than B
                return DetectedRelationship(
                    subject=obj_a.class_name, subject_ref=obj_a.id,
                    predicate="behind",
                    object=obj_b.class_name, object_ref=obj_b.id,
                    confidence=0.75,
                )

        # ---------------------------------------------------------------
        # 2. Physical Support: "on" (depth-verified)
        # ---------------------------------------------------------------
        # Object A can only physically rest "on" Object B if:
        # a) Depth disparity is small (|dz| <= tolerance)
        # b) A's bottom is vertically touching B's top: abs(box_a.y2 - box_b.y1) <= 45
        # c) A is horizontally centered over B
        if abs(dz) <= self.DEPTH_SUPPORT_TOLERANCE:
            vertical_contact = abs(box_a.y2 - box_b.y1) <= 50 and dy < 0
            if vertical_contact and h_overlap > min(box_a.width, box_b.width) * 0.3:
                return DetectedRelationship(
                    subject=obj_a.class_name, subject_ref=obj_a.id,
                    predicate="on",
                    object=obj_b.class_name, object_ref=obj_b.id,
                    confidence=0.85,
                )

            # Reverse test: B resting on A
            vertical_contact_rev = abs(box_b.y2 - box_a.y1) <= 50 and dy > 0
            if vertical_contact_rev and h_overlap > min(box_a.width, box_b.width) * 0.3:
                return DetectedRelationship(
                    subject=obj_b.class_name, subject_ref=obj_b.id,
                    predicate="on",
                    object=obj_a.class_name, object_ref=obj_a.id,
                    confidence=0.85,
                )

        # ---------------------------------------------------------------
        # 3. Containment: "inside"
        # ---------------------------------------------------------------
        if abs(dz) <= self.DEPTH_SUPPORT_TOLERANCE:
            if (box_a.x1 >= box_b.x1 - 10 and box_a.x2 <= box_b.x2 + 10 and
                box_a.y1 >= box_b.y1 - 10 and box_a.y2 <= box_b.y2 + 10):
                return DetectedRelationship(
                    subject=obj_a.class_name, subject_ref=obj_a.id,
                    predicate="inside",
                    object=obj_b.class_name, object_ref=obj_b.id,
                    confidence=0.80,
                )
            if (box_b.x1 >= box_a.x1 - 10 and box_b.x2 <= box_a.x2 + 10 and
                box_b.y1 >= box_a.y1 - 10 and box_b.y2 <= box_a.y2 + 10):
                return DetectedRelationship(
                    subject=obj_b.class_name, subject_ref=obj_b.id,
                    predicate="inside",
                    object=obj_a.class_name, object_ref=obj_a.id,
                    confidence=0.80,
                )

        # ---------------------------------------------------------------
        # 4. Horizontal Ordering (depth-consistent)
        # ---------------------------------------------------------------
        if abs(dx) > abs(dy):
            predicate = "left_of" if dx < 0 else "right_of"
            return DetectedRelationship(
                subject=obj_a.class_name, subject_ref=obj_a.id,
                predicate=predicate,
                object=obj_b.class_name, object_ref=obj_b.id,
                confidence=0.65,
            )

        # ---------------------------------------------------------------
        # 5. General Proximity: "near"
        # ---------------------------------------------------------------
        dist_3d = np.sqrt(dx**2 + dy**2 + (dz * 400)**2)
        if dist_3d < 250:
            return DetectedRelationship(
                subject=obj_a.class_name, subject_ref=obj_a.id,
                predicate="near",
                object=obj_b.class_name, object_ref=obj_b.id,
                confidence=0.60,
            )

        return None
