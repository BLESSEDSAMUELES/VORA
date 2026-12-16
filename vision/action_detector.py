"""
vision/action_detector.py — Human-Object Interaction (HOI) & Action Reasoning Engine

WHY THIS EXISTS:
    Analyzes spatial, kinematic, and temporal relationships between human actors
    (e.g., person, worker) and passive objects (e.g., cup, laptop, chair, bottle).
    Extracts high-level semantic actions:
      - 'picked_up': object was static, now moving with actor
      - 'placed': object was carried, now stationary on a surface
      - 'holding' / 'carrying': object co-moving or contained within actor reach
      - 'sitting_on': actor seated on chair / couch / sofa
      - 'relocating': actor transporting an object across locations
      - 'interacting_with': actor working with laptop, keyboard, appliance
"""

from __future__ import annotations

import math
import logging
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from models.action import Action
from models.object import BoundingBox, DetectedObject, WorldObject

logger = logging.getLogger(__name__)

ACTOR_CLASSES: Set[str] = {
    "person", "human", "man", "woman", "worker", "child", "pedestrian", "boy", "girl"
}

SEATING_CLASSES: Set[str] = {
    "chair", "sofa", "couch", "bench", "stool", "armchair", "seat"
}

SURFACE_CLASSES: Set[str] = {
    "table", "desk", "dining table", "counter", "countertop", "shelf", "stand"
}

INTERACTION_TARGETS: Set[str] = {
    "laptop", "computer", "keyboard", "mouse", "cell phone", "phone", "tv",
    "remote", "book", "microwave", "oven", "refrigerator"
}


def _bbox_center_and_dims(bbox: Optional[BoundingBox]) -> Tuple[float, float, float, float]:
    """Returns (cx, cy, width, height)."""
    if not bbox:
        return 0.0, 0.0, 0.0, 0.0
    w = max(1.0, float(bbox.x2 - bbox.x1))
    h = max(1.0, float(bbox.y2 - bbox.y1))
    cx = float(bbox.x1 + bbox.x2) / 2.0
    cy = float(bbox.y1 + bbox.y2) / 2.0
    return cx, cy, w, h


def _euclidean_dist(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.hypot(x1 - x2, y1 - y2)


class ActionDetector:
    """
    Detects semantic Human-Object Interactions across temporal frames.

    Maintains internal kinematic tracking to detect state transitions
    (stationary -> picked up -> carrying -> placed).
    """

    def __init__(
        self,
        proximity_threshold_px: float = 90.0,
        velocity_co_move_threshold: float = 18.0,
        stationary_velocity_threshold: float = 4.0,
    ) -> None:
        self.proximity_threshold_px = proximity_threshold_px
        self.velocity_co_move_threshold = velocity_co_move_threshold
        self.stationary_velocity_threshold = stationary_velocity_threshold

        # Historical state buffer: object_id -> dict
        # {
        #    "held_by": Optional[str],
        #    "last_center": (cx, cy),
        #    "last_location": Optional[str],
        #    "frame_id": int,
        #    "was_stationary": bool,
        # }
        self._target_history: Dict[str, Dict[str, Any]] = {}

    def detect_actions(
        self,
        objects: List[Union[DetectedObject, WorldObject]],
        frame_id: int,
        timestamp_s: float,
    ) -> List[Action]:
        """
        Analyze current frame objects and history to extract HOI actions.
        """
        actions: List[Action] = []

        # Split into actors and passive objects
        actors: List[Union[DetectedObject, WorldObject]] = []
        passives: List[Union[DetectedObject, WorldObject]] = []

        for obj in objects:
            cls_lower = (getattr(obj, "class_name", None) or getattr(obj, "label", "") or "").lower()
            if cls_lower in ACTOR_CLASSES:
                actors.append(obj)
            else:
                passives.append(obj)

        if not actors:
            # Update history for stationary passives
            self._update_unattended_passives(passives, frame_id)
            return actions

        for actor in actors:
            actor_id = getattr(actor, "id", None) or getattr(actor, "object_id", "actor")
            actor_label = getattr(actor, "label", None) or getattr(actor, "class_name", "person")
            actor_bbox = actor.bbox
            if not actor_bbox:
                continue

            a_cx, a_cy, a_w, a_h = _bbox_center_and_dims(actor_bbox)
            a_vel = getattr(actor, "velocity", None) or getattr(actor_bbox, "velocity", None) or (0.0, 0.0)
            a_vx, a_vy = float(a_vel[0]), float(a_vel[1])
            a_speed = math.hypot(a_vx, a_vy)

            for target in passives:
                target_id = getattr(target, "id", None) or getattr(target, "object_id", "target")
                target_label = getattr(target, "label", None) or getattr(target, "class_name", "object")
                target_bbox = target.bbox
                if not target_bbox:
                    continue

                t_cx, t_cy, t_w, t_h = _bbox_center_and_dims(target_bbox)
                t_vel = getattr(target, "velocity", None) or getattr(target_bbox, "velocity", None) or (0.0, 0.0)
                t_vx, t_vy = float(t_vel[0]), float(t_vel[1])
                t_speed = math.hypot(t_vx, t_vy)
                dist = _euclidean_dist(a_cx, a_cy, t_cx, t_cy)

                t_cls = (getattr(target, "class_name", None) or getattr(target, "label", "") or "").lower()

                # --- 1. Check sitting_on ---
                if t_cls in SEATING_CLASSES:
                    if self._is_sitting(actor_bbox, target_bbox, a_speed):
                        actions.append(Action(
                            frame_id=frame_id,
                            timestamp_s=timestamp_s,
                            actor_id=actor_id,
                            actor_label=actor_label,
                            verb="sitting_on",
                            target_id=target_id,
                            target_label=target_label,
                            confidence=0.88,
                            details={"chair_type": t_cls, "speed": round(a_speed, 2)},
                        ))
                    continue

                # --- 2. Check movable / interactive target ---
                # Check bounding box containment or proximity
                is_contained_or_near = (
                    (actor_bbox.x1 - 25 <= t_cx <= actor_bbox.x2 + 25 and
                     actor_bbox.y1 - 10 <= t_cy <= actor_bbox.y2 + 25)
                    or dist < self.proximity_threshold_px
                )

                if not is_contained_or_near:
                    continue

                # Velocity alignment
                vel_diff = math.hypot(a_vx - t_vx, a_vy - t_vy)
                co_moving = (
                    (a_speed > self.stationary_velocity_threshold and t_speed > self.stationary_velocity_threshold and vel_diff <= self.velocity_co_move_threshold)
                    or (a_speed > 3.0 and dist < 60.0)
                )

                hist = self._target_history.get(target_id)
                prev_held_by = hist.get("held_by") if hist else None
                was_stationary = hist.get("was_stationary", True) if hist else True

                # Check pick-up transition
                if was_stationary and co_moving:
                    actions.append(Action(
                        frame_id=frame_id,
                        timestamp_s=timestamp_s,
                        actor_id=actor_id,
                        actor_label=actor_label,
                        verb="picked_up",
                        target_id=target_id,
                        target_label=target_label,
                        confidence=0.85,
                        details={"initial_location": hist.get("last_location") if hist else getattr(target, "location", None)},
                    ))
                    self._target_history[target_id] = {
                        "held_by": actor_id,
                        "last_center": (t_cx, t_cy),
                        "last_location": getattr(target, "location", None),
                        "frame_id": frame_id,
                        "was_stationary": False,
                    }
                    continue

                # Check put-down / placed transition
                if prev_held_by == actor_id and t_speed <= self.stationary_velocity_threshold:
                    actions.append(Action(
                        frame_id=frame_id,
                        timestamp_s=timestamp_s,
                        actor_id=actor_id,
                        actor_label=actor_label,
                        verb="placed",
                        target_id=target_id,
                        target_label=target_label,
                        confidence=0.86,
                        details={"new_location": getattr(target, "location", None)},
                    ))
                    self._target_history[target_id] = {
                        "held_by": None,
                        "last_center": (t_cx, t_cy),
                        "last_location": getattr(target, "location", None),
                        "frame_id": frame_id,
                        "was_stationary": True,
                    }
                    continue

                # Continuous holding or carrying
                if co_moving:
                    actions.append(Action(
                        frame_id=frame_id,
                        timestamp_s=timestamp_s,
                        actor_id=actor_id,
                        actor_label=actor_label,
                        verb="carrying",
                        target_id=target_id,
                        target_label=target_label,
                        confidence=0.80,
                        details={"speed": round(a_speed, 2)},
                    ))
                    self._target_history[target_id] = {
                        "held_by": actor_id,
                        "last_center": (t_cx, t_cy),
                        "last_location": getattr(target, "location", None),
                        "frame_id": frame_id,
                        "was_stationary": False,
                    }
                elif is_contained_or_near:
                    if t_cls in INTERACTION_TARGETS:
                        verb = "interacting_with"
                    else:
                        verb = "holding"

                    actions.append(Action(
                        frame_id=frame_id,
                        timestamp_s=timestamp_s,
                        actor_id=actor_id,
                        actor_label=actor_label,
                        verb=verb,
                        target_id=target_id,
                        target_label=target_label,
                        confidence=0.78,
                        details={"distance_px": round(dist, 1)},
                    ))
                    self._target_history[target_id] = {
                        "held_by": actor_id if verb in ("holding", "carrying") else None,
                        "last_center": (t_cx, t_cy),
                        "last_location": getattr(target, "location", None),
                        "frame_id": frame_id,
                        "was_stationary": t_speed <= self.stationary_velocity_threshold,
                    }

        return actions

    def _is_sitting(self, a_bbox: BoundingBox, t_bbox: BoundingBox, a_speed: float) -> bool:
        """Heuristic check if person is sitting on a chair/sofa."""
        if a_speed > 15.0:
            return False

        # Horizontal overlap
        overlap_x1 = max(a_bbox.x1, t_bbox.x1)
        overlap_x2 = min(a_bbox.x2, t_bbox.x2)
        overlap_w = max(0.0, overlap_x2 - overlap_x1)
        chair_w = max(1.0, t_bbox.x2 - t_bbox.x1)

        if overlap_w / chair_w < 0.25:
            return False

        # Person hips/feet overlap chair seat vertically
        # Person head above chair seat, person bottom at or below seat line
        chair_mid_y = (t_bbox.y1 + t_bbox.y2) / 2.0
        if a_bbox.y1 < t_bbox.y2 and a_bbox.y2 >= chair_mid_y:
            return True

        return False

    def _update_unattended_passives(
        self, passives: List[Union[DetectedObject, WorldObject]], frame_id: int
    ) -> None:
        """Update history when no actors are present."""
        for target in passives:
            target_id = getattr(target, "id", None) or getattr(target, "object_id", "target")
            bbox = target.bbox
            if not bbox:
                continue
            cx, cy, _, _ = _bbox_center_and_dims(bbox)
            vel = getattr(target, "velocity", None) or getattr(bbox, "velocity", None) or (0.0, 0.0)
            vx, vy = float(vel[0]), float(vel[1])
            is_stat = math.hypot(vx, vy) <= self.stationary_velocity_threshold

            hist = self._target_history.get(target_id, {})
            # If was held, now actor is gone, mark released / stationary
            if hist.get("held_by"):
                hist["held_by"] = None

            hist["last_center"] = (cx, cy)
            hist["was_stationary"] = is_stat
            hist["frame_id"] = frame_id
            self._target_history[target_id] = hist

    def reset(self) -> None:
        """Reset historical tracking state."""
        self._target_history.clear()
