"""
models/world_state.py — World model and query models.

WHY: WorldModel is the typed snapshot of the entire world at a point in time.
     ReconciliationDelta is the typed diff between current frame and world model.
     QueryResult is the typed API response for any query.

     Having these as Pydantic models means:
       - API responses are auto-documented in FastAPI
       - Dashboard code just receives typed objects
       - Tests can assert on structured data
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from models.object import WorldObject, DetectedObject
from models.relationship import Relationship, DetectedRelationship
from models.room import Room


class AttributeChange(BaseModel):
    """Records an attribute change for an existing object."""
    object_id:  str
    field_name: str
    old_value:  Any
    new_value:  Any


class RelationshipChange(BaseModel):
    """Records a relationship update (replaced, not appended)."""
    subject_id:    str
    predicate:     str
    old_object_id: Optional[str]
    new_object_id: str
    confidence:    float
    old_predicate: Optional[str] = None   # previous relation for this pair, if any
    is_change:     bool = True            # False = same relation re-confirmed (no history entry)


class ReconciliationDelta(BaseModel):
    """
    Output of the StateReconciliationEngine.

    Represents the DIFF between:
      - Current frame's EnrichedScene
      - Current world model state in DB

    Every field is a typed list of changes — nothing vague.
    """
    frame_id:              int
    new_objects:           List[DetectedObject]           = Field(default_factory=list)
    confirmed_objects:     List[WorldObject]              = Field(default_factory=list)
    moved_objects:         List[Tuple[WorldObject, str]]  = Field(default_factory=list)
    disappeared_objects:   List[WorldObject]              = Field(default_factory=list)
    attribute_changes:     List[AttributeChange]          = Field(default_factory=list)
    relationship_changes:  List[RelationshipChange]       = Field(default_factory=list)
    relationships_ended:   List[str]                      = Field(default_factory=list)  # rel_ids no longer true

    @property
    def has_changes(self) -> bool:
        return bool(
            self.new_objects or self.moved_objects or
            self.disappeared_objects or self.attribute_changes or
            any(r.is_change for r in self.relationship_changes) or
            self.relationships_ended
        )

    def summary(self) -> str:
        parts = []
        if self.new_objects:
            parts.append(f"+{len(self.new_objects)} new")
        if self.confirmed_objects:
            parts.append(f"✓{len(self.confirmed_objects)} confirmed")
        if self.moved_objects:
            parts.append(f"→{len(self.moved_objects)} moved")
        if self.disappeared_objects:
            parts.append(f"-{len(self.disappeared_objects)} gone")
        if self.attribute_changes:
            parts.append(f"~{len(self.attribute_changes)} changed")
        return f"Frame {self.frame_id}: " + (", ".join(parts) or "no changes")


class WorldModel(BaseModel):
    """
    Complete snapshot of the world model at a given frame.

    Returned by the QueryEngine for 'show current world model' queries.
    Also used for world_state snapshots.
    """
    frame_id:      int
    rooms:         List[Room]          = Field(default_factory=list)
    objects:       List[WorldObject]   = Field(default_factory=list)
    relationships: List[Relationship]  = Field(default_factory=list)
    total_objects: int = 0
    present_count: int = 0
    absent_count:  int = 0
    avg_confidence: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class QueryResult(BaseModel):
    """
    Typed response for any QueryEngine query.

    The `data` field carries the actual result payload (objects, count, history, etc.)
    `query_type` identifies what kind of query was run.
    `natural_answer` is an LLM-generated human-readable answer.
    """
    query:          str
    query_type:     str
    data:           Any
    natural_answer: str
    object_count:   int = 0
    frame_id:       int = 0
    success:        bool = True
    error:          Optional[str] = None


class HistoryEntry(BaseModel):
    """A single change log entry for temporal queries."""
    history_id:  str
    frame_id:    int
    object_id:   Optional[str]
    change_type: str
    field_name:  Optional[str]
    old_value:   Optional[str]
    new_value:   Optional[str]
    recorded_at: str

    @classmethod
    def from_db_row(cls, row: dict) -> "HistoryEntry":
        return cls(**{k: row[k] for k in row.keys()})
