"""
models/action.py — Pydantic model for Human-Object Interactions (HOI) and Spatiotemporal Actions.

WHY THIS EXISTS:
    Represents semantic actions and kinematic events linking actors (e.g. Person)
    and passive target objects (e.g. Cup, Laptop, Chair).
    Examples: 'picked_up', 'placed', 'holding', 'sitting_on', 'relocating'.
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field


class Action(BaseModel):
    """
    Structured representation of a detected action or interaction event.
    """
    action_id: str = Field(default_factory=lambda: f"act_{uuid.uuid4().hex[:8]}")
    frame_id: int
    timestamp_s: float
    actor_id: str
    actor_label: str
    verb: str  # e.g., 'picked_up', 'placed', 'holding', 'sitting_on', 'relocating'
    target_id: str
    target_label: str
    confidence: float = 0.8
    details: Dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_db_row(cls, row: dict) -> "Action":
        raw_details = row.get("details")
        details_dict: Dict[str, Any] = {}
        if raw_details:
            if isinstance(raw_details, str):
                try:
                    details_dict = json.loads(raw_details)
                except Exception:
                    details_dict = {}
            elif isinstance(raw_details, dict):
                details_dict = raw_details

        return cls(
            action_id=row["action_id"],
            frame_id=row["frame_id"],
            timestamp_s=float(row["timestamp_s"]),
            actor_id=row["actor_id"],
            actor_label=row.get("actor_label") or "person",
            verb=row["verb"],
            target_id=row["target_id"],
            target_label=row.get("target_label") or "object",
            confidence=float(row.get("confidence", 0.8)),
            details=details_dict,
        )
