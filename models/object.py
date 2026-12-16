"""
models/object.py — WorldObject and associated models.

WHY: The WorldObject is the atomic unit of the world model.
     It holds the CURRENT belief about a physical entity — not a log entry.
     Using Pydantic ensures every object that enters the system is well-typed
     and validated before being written to the DB.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field, field_validator


class ObjectStatus(str, Enum):
    PRESENT   = "present"    # Actively visible in recent frames
    ABSENT    = "absent"     # Not seen, assumed gone
    UNCERTAIN = "uncertain"  # Low confidence, may or may not be there


class BoundingBox(BaseModel):
    """Axis-aligned bounding box in pixel coordinates with optional 3D depth."""
    x1: float
    y1: float
    x2: float
    y2: float
    depth_z: Optional[float] = None      # Normalized depth in [0.0, 1.0] (0=closest)
    distance_m: Optional[float] = None   # Estimated metric distance in meters
    velocity: Optional[Tuple[float, float]] = None

    @field_validator("x2")
    @classmethod
    def x2_gt_x1(cls, v: float, info: Any) -> float:
        x1 = info.data.get("x1", 0)
        if v <= x1:
            raise ValueError(f"x2={v} must be > x1={x1}")
        return v

    @field_validator("y2")
    @classmethod
    def y2_gt_y1(cls, v: float, info: Any) -> float:
        y1 = info.data.get("y1", 0)
        if v <= y1:
            raise ValueError(f"y2={v} must be > y1={y1}")
        return v

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    def iou(self, other: "BoundingBox") -> float:
        """Intersection over Union — used for object identity matching."""
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        intersection = (ix2 - ix1) * (iy2 - iy1)
        union = self.area + other.area - intersection
        return intersection / union if union > 0 else 0.0

    def to_list(self) -> List[float]:
        return [self.x1, self.y1, self.x2, self.y2]

    @classmethod
    def from_list(cls, coords: List[float], depth_z: Optional[float] = None) -> "BoundingBox":
        if len(coords) != 4:
            raise ValueError(f"Expected [x1,y1,x2,y2], got {coords}")
        return cls(x1=coords[0], y1=coords[1], x2=coords[2], y2=coords[3], depth_z=depth_z)


class DetectedObject(BaseModel):
    """
    Raw detected object from a single frame — output of SceneParser.

    This is NOT the world model object. This is the raw observation.
    The ReconciliationEngine converts DetectedObjects → WorldObjects.
    """
    id:          str                  # temporary per-frame ID (e.g. 'obj_001')
    class_name:  str = Field(alias="class")
    label:       Optional[str] = None
    location:    Optional[str] = None
    bbox:        Optional[BoundingBox] = None
    confidence:  float = Field(default=0.8, ge=0.0, le=1.0)
    attributes:  Dict[str, Any] = Field(default_factory=dict)
    embedding:   Optional[List[float]] = None
    velocity:    Optional[Tuple[float, float]] = None
    depth_z:     Optional[float] = None
    distance_m:  Optional[float] = None

    model_config = {"populate_by_name": True}

    @property
    def display_label(self) -> str:
        return self.label or self.class_name


class WorldObject(BaseModel):
    """
    A persistent object in the world model.

    This represents a STABLE BELIEF about a physical entity.
    Updated in-place as new observations arrive.
    NEVER duplicated — one row per physical entity.
    """
    object_id:    str
    class_name:   str
    label:        str
    room_id:      Optional[str]   = None
    location:     Optional[str]   = None
    bbox:         Optional[BoundingBox] = None
    confidence:   float = Field(default=0.5, ge=0.0, le=1.0)
    status:       ObjectStatus = ObjectStatus.PRESENT
    first_seen:   int = 0
    last_seen:    int = 0
    last_updated: int = 0
    attributes:   Dict[str, Any] = Field(default_factory=dict)
    embedding:    Optional[List[float]] = None
    velocity:     Optional[Tuple[float, float]] = None
    depth_z:      Optional[float] = None
    distance_m:   Optional[float] = None

    model_config = {"use_enum_values": True}

    @classmethod
    def from_db_row(cls, row: dict) -> "WorldObject":
        import json
        bbox = None
        if row.get("bbox_x1") is not None:
            bbox = BoundingBox(
                x1=row["bbox_x1"], y1=row["bbox_y1"],
                x2=row["bbox_x2"], y2=row["bbox_y2"],
                depth_z=row.get("depth_z"),
            )
        attrs = json.loads(row.get("attributes") or "{}")
        emb = attrs.get("embedding")
        vel = attrs.get("velocity")
        depth_z = row.get("depth_z") or attrs.get("depth_z")
        dist_m = attrs.get("distance_m")
        if vel and isinstance(vel, list) and len(vel) == 2:
            vel = (float(vel[0]), float(vel[1]))
        else:
            vel = None

        return cls(
            object_id=row["object_id"],
            class_name=row["class"],
            label=row.get("label") or row["class"],
            room_id=row.get("room_id"),
            location=row.get("location"),
            bbox=bbox,
            confidence=row.get("confidence", 0.5),
            status=ObjectStatus(row.get("status", "present")),
            first_seen=row.get("first_seen", 0),
            last_seen=row.get("last_seen", 0),
            last_updated=row.get("last_updated", 0),
            attributes=attrs,
            embedding=emb,
            velocity=vel,
            depth_z=depth_z,
            distance_m=dist_m,
        )

    @property
    def is_present(self) -> bool:
        return self.status == ObjectStatus.PRESENT

    @property
    def is_high_confidence(self) -> bool:
        return self.confidence >= 0.8

    def summary(self) -> str:
        loc = f" on {self.location}" if self.location else ""
        conf = f" (conf={self.confidence:.2f})"
        return f"{self.class_name}{loc}{conf} [{self.status}]"
