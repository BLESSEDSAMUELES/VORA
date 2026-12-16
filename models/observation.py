"""
models/observation.py — Raw frame observation models.

WHY: SceneFrame is the typed output of the SceneParser — the bridge
     between unstructured VLM text and the world model.
     EnrichedScene adds derived relationships and room context.

     These models are TRANSIENT — they exist during frame processing
     and are persisted to the observations table, but they are NOT
     the world model (that lives in the objects table).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Any

from pydantic import BaseModel, Field

from models.action import Action
from models.object import DetectedObject
from models.relationship import DetectedRelationship


class SceneFrame(BaseModel):
    """
    Typed output of SceneParser — one per processed frame.

    Contains everything extracted from a single VLM analysis.
    This is raw evidence, not world knowledge.
    """
    frame_id:      int
    timestamp_s:   float
    room:          str = "Unknown"
    objects:       List[DetectedObject] = Field(default_factory=list)
    relationships: List[DetectedRelationship] = Field(default_factory=list)
    raw_vlm_text:  Optional[str] = None
    parse_success: bool = True
    parse_errors:  List[str] = Field(default_factory=list)

    @property
    def object_count(self) -> int:
        return len(self.objects)

    @property
    def has_objects(self) -> bool:
        return len(self.objects) > 0


class EnrichedScene(BaseModel):
    """
    SceneFrame + derived/inferred knowledge from SceneUnderstanding.

    Added by scene_understanding.py:
      - derived_relationships (from bounding box spatial analysis)
      - inferred_room_type
      - scene_context (ambient descriptors)
      - actions (Human-Object Interactions)
    """
    scene:                  SceneFrame
    derived_relationships:  List[DetectedRelationship] = Field(default_factory=list)
    inferred_room_type:     Optional[str] = None
    scene_context:          Dict[str, Any] = Field(default_factory=dict)
    actions:                List[Action] = Field(default_factory=list)

    @property
    def frame_id(self) -> int:
        return self.scene.frame_id

    @property
    def all_relationships(self) -> List[DetectedRelationship]:
        return self.scene.relationships + self.derived_relationships

    @property
    def all_objects(self) -> List[DetectedObject]:
        return self.scene.objects

    @property
    def room(self) -> str:
        return self.inferred_room_type or self.scene.room
