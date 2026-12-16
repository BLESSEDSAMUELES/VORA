"""
world_model/alert_engine.py — Autonomous Anomaly & Security Alert Engine

WHY THIS EXISTS:
    Monitors the evolving 4D world model in real-time to detect anomalous events:
      1. Unattended Objects: Bags, backpacks, laptops left without a human nearby.
      2. Restricted Zone Breaches: Actors or objects entering forbidden spatial zones.
      3. Rapid Displacements: Objects moving unexpectedly fast without a known actor.
    Dispatches alerts to the SSE stream and frontend dashboard.
"""

from __future__ import annotations

import math
import time
import uuid
import logging
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

from pydantic import BaseModel, Field

from models.action import Action
from models.object import BoundingBox, DetectedObject, WorldObject
from models.world_state import ReconciliationDelta

logger = logging.getLogger(__name__)

MONITORED_UNATTENDED_CLASSES: Set[str] = {
    "backpack", "handbag", "suitcase", "bag", "laptop", "box", "briefcase", "package"
}


class RestrictedZone(BaseModel):
    """Spatial bounding box defining a restricted boundary in the scene."""
    name: str
    x1: float
    y1: float
    x2: float
    y2: float
    severity: str = "critical"


class AnomalyAlert(BaseModel):
    """Structured security / operational alert emitted by the engine."""
    alert_id: str = Field(default_factory=lambda: f"alert_{uuid.uuid4().hex[:8]}")
    alert_type: str  # 'unattended_object', 'zone_breach', 'rapid_displacement'
    severity: str    # 'info', 'low', 'medium', 'high', 'critical'
    frame_id: int
    timestamp_s: float
    message: str
    target_id: Optional[str] = None
    target_label: Optional[str] = None
    actor_id: Optional[str] = None
    details: Dict[str, Any] = Field(default_factory=dict)
    created_at: float = Field(default_factory=time.time)


class AnomalyAlertEngine:
    """
    Evaluates spatiotemporal constraints on incoming world model frames.
    """

    def __init__(
        self,
        unattended_frames_threshold: int = 4,
        unattended_distance_px: float = 160.0,
        rapid_displacement_speed: float = 35.0,
    ) -> None:
        self.unattended_frames_threshold = unattended_frames_threshold
        self.unattended_distance_px = unattended_distance_px
        self.rapid_displacement_speed = rapid_displacement_speed

        self.restricted_zones: List[RestrictedZone] = []
        self._alerts: List[AnomalyAlert] = []
        self._alert_listeners: List[Callable[[AnomalyAlert], None]] = []

        # Tracking state for unattended duration: object_id -> frame_counter
        self._unattended_tracker: Dict[str, Dict[str, Any]] = {}

    def add_restricted_zone(
        self, name: str, x1: float, y1: float, x2: float, y2: float, severity: str = "critical"
    ) -> None:
        """Register a restricted geometric zone."""
        self.restricted_zones.append(
            RestrictedZone(name=name, x1=x1, y1=y1, x2=x2, y2=y2, severity=severity)
        )

    def subscribe(self, callback: Callable[[AnomalyAlert], None]) -> None:
        """Subscribe to real-time alert notifications."""
        self._alert_listeners.append(callback)

    def check_frame(
        self,
        objects: List[Union[DetectedObject, WorldObject]],
        frame_id: int,
        timestamp_s: float,
        actions: Optional[List[Action]] = None,
    ) -> List[AnomalyAlert]:
        """
        Evaluate frame objects for unattended items, breaches, and sudden displacements.
        """
        new_alerts: List[AnomalyAlert] = []

        actors: List[Union[DetectedObject, WorldObject]] = []
        passives: List[Union[DetectedObject, WorldObject]] = []

        for obj in objects:
            cls = (getattr(obj, "class_name", None) or getattr(obj, "label", "") or "").lower()
            if cls in ("person", "human", "worker", "man", "woman"):
                actors.append(obj)
            else:
                passives.append(obj)

        # ── 1. Check Restricted Zones ──
        for actor in actors:
            bbox = actor.bbox
            if not bbox:
                continue
            cx = (bbox.x1 + bbox.x2) / 2.0
            cy = (bbox.y1 + bbox.y2) / 2.0
            actor_id = getattr(actor, "id", None) or getattr(actor, "object_id", "actor")

            for zone in self.restricted_zones:
                if zone.x1 <= cx <= zone.x2 and zone.y1 <= cy <= zone.y2:
                    alert = AnomalyAlert(
                        alert_type="zone_breach",
                        severity=zone.severity,
                        frame_id=frame_id,
                        timestamp_s=timestamp_s,
                        message=f"SECURITY ALERT: Person {actor_id} entered restricted zone '{zone.name}'.",
                        actor_id=actor_id,
                        details={"zone": zone.name, "coordinates": [zone.x1, zone.y1, zone.x2, zone.y2]},
                    )
                    new_alerts.append(alert)

        # ── 2. Check Unattended Objects ──
        for target in passives:
            t_cls = (getattr(target, "class_name", None) or getattr(target, "label", "") or "").lower()
            target_id = getattr(target, "id", None) or getattr(target, "object_id", "target")
            target_label = getattr(target, "label", None) or getattr(target, "class_name", "Object")
            t_bbox = target.bbox
            if not t_bbox:
                continue

            # Check if this item is in monitored unattended classes
            is_monitored = any(m in t_cls for m in MONITORED_UNATTENDED_CLASSES)
            if not is_monitored:
                continue

            t_cx = (t_bbox.x1 + t_bbox.x2) / 2.0
            t_cy = (t_bbox.y1 + t_bbox.y2) / 2.0

            # Find closest actor distance
            min_dist = float("inf")
            for actor in actors:
                a_bbox = actor.bbox
                if not a_bbox:
                    continue
                a_cx = (a_bbox.x1 + a_bbox.x2) / 2.0
                a_cy = (a_bbox.y1 + a_bbox.y2) / 2.0
                d = math.hypot(t_cx - a_cx, t_cy - a_cy)
                if d < min_dist:
                    min_dist = d

            # Unattended if no actor within threshold distance
            is_alone = min_dist > self.unattended_distance_px

            tracker = self._unattended_tracker.get(target_id, {"count": 0, "first_alone_frame": frame_id, "alerted": False})
            if is_alone:
                tracker["count"] += 1
                if tracker["count"] >= self.unattended_frames_threshold and not tracker["alerted"]:
                    tracker["alerted"] = True
                    alert = AnomalyAlert(
                        alert_type="unattended_object",
                        severity="high",
                        frame_id=frame_id,
                        timestamp_s=timestamp_s,
                        message=f"WARNING: Unattended {target_label} detected for {tracker['count']} consecutive frames (no person within {int(self.unattended_distance_px)}px).",
                        target_id=target_id,
                        target_label=target_label,
                        details={"frames_unattended": tracker["count"], "min_dist_to_person_px": round(min_dist, 1)},
                    )
                    new_alerts.append(alert)
            else:
                # Person returned or nearby — reset
                tracker["count"] = 0
                tracker["alerted"] = False

            self._unattended_tracker[target_id] = tracker

        # ── 3. Check Rapid Displacement Without Carrier ──
        for target in passives:
            target_id = getattr(target, "id", None) or getattr(target, "object_id", "target")
            target_label = getattr(target, "label", None) or getattr(target, "class_name", "Object")
            bbox = target.bbox
            if not bbox:
                continue

            vel = getattr(target, "velocity", None) or getattr(bbox, "velocity", None) or (0.0, 0.0)
            speed = math.hypot(vel[0], vel[1])

            if speed >= self.rapid_displacement_speed:
                # Check if an active carrying action exists
                is_being_carried = False
                if actions:
                    for a in actions:
                        if a.target_id == target_id and a.verb in ("carrying", "holding", "picked_up"):
                            is_being_carried = True
                            break

                if not is_being_carried:
                    alert = AnomalyAlert(
                        alert_type="rapid_displacement",
                        severity="medium",
                        frame_id=frame_id,
                        timestamp_s=timestamp_s,
                        message=f"Anomaly: Rapid displacement detected for {target_label} ({speed:.1f}px/f) without known carrier.",
                        target_id=target_id,
                        target_label=target_label,
                        details={"speed": round(speed, 2)},
                    )
                    new_alerts.append(alert)

        # Record alerts and notify listeners
        for alert in new_alerts:
            self._alerts.append(alert)
            for listener in self._alert_listeners:
                try:
                    listener(alert)
                except Exception as e:
                    logger.warning("Alert listener error: %s", e)

        return new_alerts

    def get_recent_alerts(self, limit: int = 50) -> List[AnomalyAlert]:
        """Return latest alerts sorted descending."""
        return list(reversed(self._alerts[-limit:]))

    def clear(self) -> None:
        """Clear alerts and tracking states."""
        self._alerts.clear()
        self._unattended_tracker.clear()
