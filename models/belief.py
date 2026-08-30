"""
models/belief.py — Belief and confidence models.

WHY: Belief management is what separates a world model from a detector log.
     A Belief tracks HOW MUCH the system trusts a given fact,
     based on multi-frame evidence, contradictions, and time decay.

     This is the epistemic layer of the system.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class Belief(BaseModel):
    """
    Epistemic state of a single world object.

    Tracks:
      - How many times the object was confirmed (seen again in same state)
      - How many times it was contradicted (location/state changed)
      - Current confidence score
      - Uncertainty flag
    """
    belief_id:           str
    object_id:           str
    confirmation_count:  int   = 1
    contradiction_count: int   = 0
    confidence:          float = Field(default=0.5, ge=0.0, le=1.0)
    last_confirmed:      Optional[int] = None
    last_contradicted:   Optional[int] = None
    is_uncertain:        bool  = False
    decay_rate:          float = Field(default=0.05, ge=0.0, le=1.0)

    @classmethod
    def from_db_row(cls, row: dict) -> "Belief":
        return cls(
            belief_id=row["belief_id"],
            object_id=row["object_id"],
            confirmation_count=row.get("confirmation_count", 1),
            contradiction_count=row.get("contradiction_count", 0),
            confidence=row.get("confidence", 0.5),
            last_confirmed=row.get("last_confirmed"),
            last_contradicted=row.get("last_contradicted"),
            is_uncertain=bool(row.get("is_uncertain", 0)),
            decay_rate=row.get("decay_rate", 0.05),
        )

    @property
    def is_high_confidence(self) -> bool:
        return self.confidence >= 0.80

    @property
    def is_stable(self) -> bool:
        """True if confirmed many times with few contradictions."""
        return self.confirmation_count >= 5 and self.contradiction_count == 0

    def confidence_label(self) -> str:
        if self.confidence >= 0.85:
            return "HIGH"
        elif self.confidence >= 0.50:
            return "MEDIUM"
        elif self.confidence >= 0.20:
            return "LOW"
        else:
            return "VERY_LOW"


class BeliefUpdate(BaseModel):
    """
    The output of WorldKnowledgeManager for one object in one frame.

    Tells the Updater exactly what happened to this object's belief.
    """
    object_id:    str
    action:       str           # 'confirm', 'contradict', 'decay', 'initialize', 'remove'
    old_confidence: float
    new_confidence: float
    delta:        float         # signed change
    reason:       str           # human-readable explanation


class ConfidenceScore(BaseModel):
    """Standalone typed confidence score with provenance."""
    value:   float = Field(ge=0.0, le=1.0)
    source:  str   = "detection"   # 'detection', 'confirmation', 'decay', 'contradiction'
    frame_id: int  = 0
