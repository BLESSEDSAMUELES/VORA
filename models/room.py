"""
models/room.py — Room entity models.

WHY: Encapsulates room knowledge. A room is a spatial context for objects.
     Without this, every object would float in undefined space.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field


class RoomType(str, Enum):
    OFFICE    = "office"
    KITCHEN   = "kitchen"
    BEDROOM   = "bedroom"
    LIVING    = "living_room"
    BATHROOM  = "bathroom"
    HALLWAY   = "hallway"
    CLASSROOM = "classroom"
    LAB       = "lab"
    OUTDOOR   = "outdoor"
    UNKNOWN   = "unknown"


class Room(BaseModel):
    """
    A room entity in the world model.
    Rooms provide spatial context for all objects.
    """
    room_id:      str
    name:         str
    type:         RoomType = RoomType.UNKNOWN
    confidence:   float = Field(default=1.0, ge=0.0, le=1.0)
    first_seen:   int   = 0
    last_seen:    int   = 0
    last_updated: int   = 0
    attributes:   Dict[str, Any] = Field(default_factory=dict)

    model_config = {"use_enum_values": True}

    @classmethod
    def from_db_row(cls, row: dict) -> "Room":
        import json
        return cls(
            room_id=row["room_id"],
            name=row["name"],
            type=RoomType(row.get("type") or "unknown"),
            confidence=row.get("confidence", 1.0),
            first_seen=row.get("first_seen", 0),
            last_seen=row.get("last_seen", 0),
            last_updated=row.get("last_updated", 0),
            attributes=json.loads(row.get("attributes") or "{}"),
        )
