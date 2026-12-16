"""
models/relationship.py — Relationship models.

WHY: Relationships encode HOW objects relate to each other.
     "Bottle on Table" is richer than just knowing both objects exist.
     This is what elevates the system from a detector to a world model.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class RelationshipType(str, Enum):
    ON         = "on"
    NEAR       = "near"
    UNDER      = "under"
    NEXT_TO    = "next_to"
    LEFT_OF    = "left_of"
    RIGHT_OF   = "right_of"
    ABOVE      = "above"
    BELOW      = "below"
    INSIDE     = "inside"
    BEHIND     = "behind"
    IN_FRONT   = "in_front_of"
    HOLDS      = "holds"
    USES       = "uses"
    UNKNOWN    = "unknown"


class DetectedRelationship(BaseModel):
    """
    A raw relationship extracted from a single frame.
    Uses string subject/object names (not IDs) — resolved during reconciliation.
    """
    subject:   str
    predicate: str
    object:    str
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    # Ids of the exact detections involved (when known), so two objects of the
    # same class (two chairs) are never confused. Resolved to world ids later.
    subject_ref: Optional[str] = None
    object_ref:  Optional[str] = None


class Relationship(BaseModel):
    """
    A persistent relationship in the world model.
    subject_id and object_id reference WorldObject.object_id.
    """
    rel_id:       str
    subject_id:   str
    predicate:    str
    object_id:    str
    confidence:   float = Field(default=0.5, ge=0.0, le=1.0)
    status:       str = "active"
    first_seen:   int = 0
    last_seen:    int = 0
    last_updated: int = 0

    @classmethod
    def from_db_row(cls, row: dict) -> "Relationship":
        return cls(
            rel_id=row["rel_id"],
            subject_id=row["subject_id"],
            predicate=row["predicate"],
            object_id=row["object_id"],
            confidence=row.get("confidence", 0.5),
            status=row.get("status", "active"),
            first_seen=row.get("first_seen", 0),
            last_seen=row.get("last_seen", 0),
            last_updated=row.get("last_updated", 0),
        )

    def summary(self) -> str:
        return f"{self.subject_id} --[{self.predicate}]--> {self.object_id}"
