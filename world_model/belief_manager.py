"""
world_model/belief_manager.py — World Knowledge Manager

WHY THIS EXISTS:
    This is what makes the system a WORLD MODEL, not a detector log.

    Every object has a belief — a confidence score grounded in evidence:
    - How many times has it been seen? (confirmation_count)
    - Has its state ever been contradicted? (contradiction_count)
    - How recently was it observed? (decay over time)

    Rules:
    1. First observation:    confidence = raw_confidence * initial_scale (cautious)
    2. Confirmed (same):     confidence += boost, capped at max
    3. Contradicted (moved): old belief -penalty, new belief at fresh start
    4. Not seen (decay):     confidence *= (1 - decay_rate) per frame
    5. Stable (5+ confirms): confidence = 0.95 (locked in)
    6. Below absent threshold: status → 'absent'
    7. Below uncertain threshold: status → 'uncertain'
"""

from __future__ import annotations

import logging
import uuid
from typing import List, Optional

from config import AppConfig, get_config
from models.belief import Belief, BeliefUpdate
from models.object import ObjectStatus, WorldObject
from models.world_state import ReconciliationDelta
from world_model.database import WorldModelDB

logger = logging.getLogger(__name__)


class BeliefManager:
    """
    World Knowledge Manager — manages confidence scores for all world objects.

    This is the epistemic core of the system. It translates raw
    ReconciliationDelta events into typed BeliefUpdates, then applies
    them atomically to the beliefs table and objects table.

    The BeliefManager is the ONLY component that writes to the beliefs table.
    """

    def __init__(
        self,
        db: WorldModelDB,
        config: Optional[AppConfig] = None,
    ) -> None:
        self._db     = db
        self._config = config or get_config()

        # Belief parameters (from config)
        self._initial_scale    = self._config.initial_confidence_scale
        self._confirm_boost    = self._config.confirmation_boost
        self._contradict_penalty = self._config.contradiction_penalty
        self._max_conf         = self._config.max_confidence
        self._uncertain_thresh = self._config.min_confidence_for_uncertain
        self._absent_thresh    = self._config.min_confidence_for_absent
        self._decay_rate       = self._config.belief_decay_rate
        self._stable_frames    = self._config.high_confidence_frames

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_delta(
        self,
        delta: ReconciliationDelta,
        all_present_object_ids: List[str],
    ) -> List[BeliefUpdate]:
        """
        Process a ReconciliationDelta and return all belief updates.

        Args:
            delta:                   Output of StateReconciliationEngine
            all_present_object_ids:  All object_ids currently marked 'present' in DB

        Returns:
            List of BeliefUpdate — one per affected object
        """
        updates: List[BeliefUpdate] = []

        # 1. Initialize beliefs for new objects
        for detected_obj in delta.new_objects:
            update = self._initialize_belief(detected_obj, delta.frame_id)
            if update:
                updates.append(update)

        # 2. Confirm objects seen again in same state
        for world_obj in delta.confirmed_objects:
            update = self._confirm_belief(world_obj, delta.frame_id)
            if update:
                updates.append(update)

        # 3. Handle moved/contradicted objects
        for world_obj, new_location in delta.moved_objects:
            update = self._contradict_belief(world_obj, new_location, delta.frame_id)
            if update:
                updates.append(update)

        # 4. Decay beliefs for objects NOT seen in this frame
        seen_ids = (
            {obj.object_id for obj in delta.confirmed_objects} |
            {obj.object_id for obj, _ in delta.moved_objects}
        )
        new_obj_ids = set()  # new objects don't have IDs yet (assigned during upsert)

        for obj_id in all_present_object_ids:
            if obj_id not in seen_ids:
                update = self._decay_belief(obj_id, delta.frame_id)
                if update:
                    updates.append(update)

        logger.info(
            "Frame %d: %d belief updates (new=%d, confirmed=%d, moved=%d, decayed=%d)",
            delta.frame_id,
            len(updates),
            len(delta.new_objects),
            len(delta.confirmed_objects),
            len(delta.moved_objects),
            len(all_present_object_ids) - len(seen_ids),
        )
        return updates

    # ------------------------------------------------------------------
    # Belief Operations
    # ------------------------------------------------------------------

    def _initialize_belief(
        self, detected_obj, frame_id: int
    ) -> Optional[BeliefUpdate]:
        """
        Compute initial belief for a newly discovered object.

        NOTE: Does NOT write to DB here — the object row doesn't exist yet.
        The WorldModelUpdater inserts the object first, then creates the belief
        row immediately after to satisfy the FK constraint.

        Confidence starts cautiously: raw_confidence * initial_scale.
        This prevents spurious one-frame detections from polluting the world model.
        """
        raw_conf  = detected_obj.confidence
        init_conf = min(raw_conf * self._initial_scale, self._max_conf)
        object_id = self._get_or_create_object_id(detected_obj)

        logger.debug(
            "Frame %d: INIT belief for %s: conf=%.3f (DB write deferred to updater)",
            frame_id, detected_obj.class_name, init_conf,
        )
        return BeliefUpdate(
            object_id=object_id,
            action="initialize",
            old_confidence=0.0,
            new_confidence=init_conf,
            delta=init_conf,
            reason=f"First observation of {detected_obj.class_name} (raw={raw_conf:.2f})",
        )

    def _confirm_belief(
        self, world_obj: WorldObject, frame_id: int
    ) -> Optional[BeliefUpdate]:
        """
        Increase confidence for an object seen again in same state.

        Boost: +confirmation_boost per frame, capped at max_confidence.
        After stable_frames confirmations: lock at high confidence.
        """
        belief = self._load_belief(world_obj.object_id)
        if belief is None:
            return None

        old_conf = belief.confidence
        new_count = belief.confirmation_count + 1

        # Stable lock-in: confirmed many times with no contradictions
        if new_count >= self._stable_frames and belief.contradiction_count == 0:
            new_conf = 0.95
            reason = f"Stable belief: confirmed {new_count} times"
        else:
            new_conf = min(old_conf + self._confirm_boost, self._max_conf)
            reason = f"Confirmed in frame {frame_id} (count={new_count})"

        self._db.beliefs.upsert(
            object_id=world_obj.object_id,
            confidence=new_conf,
            confirmation_count=new_count,
            contradiction_count=belief.contradiction_count,
            is_uncertain=False,
            last_confirmed=frame_id,
            last_contradicted=belief.last_contradicted,
            decay_rate=belief.decay_rate,
        )
        self._db.objects.update_confidence(world_obj.object_id, new_conf, frame_id)

        return BeliefUpdate(
            object_id=world_obj.object_id,
            action="confirm",
            old_confidence=old_conf,
            new_confidence=new_conf,
            delta=new_conf - old_conf,
            reason=reason,
        )

    def _contradict_belief(
        self,
        world_obj: WorldObject,
        new_location: str,
        frame_id: int,
    ) -> Optional[BeliefUpdate]:
        """
        Handle a contradiction: object moved or changed state.

        The old location belief is penalized.
        The new location starts a fresh (but slightly boosted) belief.
        History is recorded by the Updater.
        """
        belief = self._load_belief(world_obj.object_id)
        if belief is None:
            return None

        old_conf     = belief.confidence
        new_conf     = max(old_conf - self._contradict_penalty, 0.1)
        new_contra   = belief.contradiction_count + 1

        # Re-boost for the new observation (we trust the new frame)
        recovery_conf = min(new_conf + self._confirm_boost * 2, self._max_conf)

        self._db.beliefs.upsert(
            object_id=world_obj.object_id,
            confidence=recovery_conf,
            confirmation_count=1,  # reset: new location = fresh start
            contradiction_count=new_contra,
            is_uncertain=recovery_conf < self._uncertain_thresh,
            last_confirmed=frame_id,
            last_contradicted=frame_id,
            decay_rate=belief.decay_rate,
        )
        self._db.objects.update_confidence(world_obj.object_id, recovery_conf, frame_id)

        logger.info(
            "Frame %d: CONTRADICTION for %s (obj_id=%s) → moved to '%s' | conf %.3f→%.3f",
            frame_id, world_obj.class_name, world_obj.object_id, new_location,
            old_conf, recovery_conf,
        )

        return BeliefUpdate(
            object_id=world_obj.object_id,
            action="contradict",
            old_confidence=old_conf,
            new_confidence=recovery_conf,
            delta=recovery_conf - old_conf,
            reason=(
                f"{world_obj.class_name} moved: '{world_obj.location}' → '{new_location}'. "
                f"Contradictions={new_contra}"
            ),
        )

    def _decay_belief(self, object_id: str, frame_id: int) -> Optional[BeliefUpdate]:
        """
        Apply per-frame confidence decay for objects not seen in current frame.

        Formula: new_conf = old_conf * (1 - decay_rate)
        Below uncertain_threshold → mark uncertain
        Below absent_threshold   → mark absent
        """
        belief = self._load_belief(object_id)
        if belief is None:
            return None

        old_conf = belief.confidence
        new_conf = max(old_conf * (1.0 - belief.decay_rate), 0.0)

        # Determine new status
        if new_conf < self._absent_thresh:
            new_status = ObjectStatus.ABSENT.value
        elif new_conf < self._uncertain_thresh:
            new_status = ObjectStatus.UNCERTAIN.value
        else:
            new_status = ObjectStatus.PRESENT.value

        self._db.beliefs.upsert(
            object_id=object_id,
            confidence=new_conf,
            confirmation_count=belief.confirmation_count,
            contradiction_count=belief.contradiction_count,
            is_uncertain=(new_conf < self._uncertain_thresh),
            last_confirmed=belief.last_confirmed,
            last_contradicted=belief.last_contradicted,
            decay_rate=belief.decay_rate,
        )
        self._db.objects.update_confidence(object_id, new_conf, frame_id)

        if new_status != ObjectStatus.PRESENT.value:
            self._db.objects.update_status(object_id, new_status, frame_id)

        return BeliefUpdate(
            object_id=object_id,
            action="decay",
            old_confidence=old_conf,
            new_confidence=new_conf,
            delta=new_conf - old_conf,
            reason=f"Not seen in frame {frame_id}. Status → {new_status}",
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _load_belief(self, object_id: str) -> Optional[Belief]:
        """Load a Belief from DB, or return None if not found."""
        row = self._db.beliefs.get_by_object(object_id)
        if row is None:
            logger.warning("No belief found for object_id=%s", object_id)
            return None
        return Belief.from_db_row(row)

    def _get_or_create_object_id(self, detected_obj) -> str:
        """
        Get the object_id for a newly detected object.

        For new objects the ID is generated here and will be consistent
        with what the Updater uses (the reconciler assigns stable IDs).
        """
        # The reconciler assigns object_id before calling belief_manager
        # so detected_obj.id is already the stable ID after reconciliation
        return detected_obj.id
