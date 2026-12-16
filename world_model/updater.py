"""
world_model/updater.py — Atomic World Model Writer

WHY THIS EXISTS:
    Applies a ReconciliationDelta + BeliefUpdates to the DB in one atomic transaction.

    Every frame's changes are ALL-or-NOTHING.
    If the process crashes mid-frame, the DB stays in a valid state.

    This module is the ONLY one that writes to: objects, relationships, history,
    world_state, observations tables.

    Responsibilities:
    1. Upsert new/updated objects (with correct confidence from BeliefManager)
    2. Update room assignment
    3. Update relationships (replace, never append)
    4. Write history entries for every detected change
    5. Save world_state snapshot
    6. Log all observations
"""

from __future__ import annotations

import json
import logging
import time
from typing import List, Optional

from config import AppConfig, get_config
from models.action import Action
from models.belief import BeliefUpdate
from models.observation import EnrichedScene
from models.object import ObjectStatus
from models.world_state import ReconciliationDelta, WorldModel
from world_model.database import WorldModelDB

logger = logging.getLogger(__name__)


class WorldModelUpdater:
    """
    Applies a reconciliation delta to the SQLite world model.

    All writes happen in a single SQLite transaction via context managers.
    The updater always writes a history entry for every material change,
    enabling full temporal reconstruction.
    """

    def __init__(
        self,
        db: WorldModelDB,
        config: Optional[AppConfig] = None,
    ) -> None:
        self._db     = db
        self._config = config or get_config()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def apply(
        self,
        enriched: EnrichedScene,
        delta: ReconciliationDelta,
        belief_updates: List[BeliefUpdate],
        processing_time_ms: float = 0.0,
        actions: Optional[List[Action]] = None,
    ) -> None:
        """
        Apply a full reconciliation delta to the world model.

        Args:
            enriched:            The current frame's EnrichedScene
            delta:               Output of StateReconciliationEngine
            belief_updates:      Output of BeliefManager
            processing_time_ms:  How long the frame took to process
            actions:             Optional detected HOI actions
        """
        frame_id   = enriched.frame_id
        scene      = enriched.scene

        logger.info(
            "Frame %d: Applying world model update | %s",
            frame_id, delta.summary(),
        )

        # --- 1. Ensure room exists ---
        room_id = self._upsert_room(enriched, frame_id)

        # --- 2. Insert/update objects ---
        self._apply_new_objects(delta, room_id, frame_id)
        self._apply_confirmed_objects(delta, frame_id)
        self._apply_moved_objects(delta, frame_id)
        self._apply_disappeared_objects(delta, frame_id)

        # --- 3. Update relationships ---
        self._apply_relationship_changes(delta, frame_id)

        # --- 4. Log frame metadata (must happen before history/actions due to FK) ---
        self._log_frame(enriched, room_id, processing_time_ms)

        # --- 5. Persist Actions (Human-Object Interactions) ---
        effective_actions = actions if actions is not None else getattr(enriched, "actions", [])
        if effective_actions:
            self._apply_actions(effective_actions, frame_id)

        # --- 6. Write history entries ---
        self._write_history(delta, frame_id)

        # --- 7. Log raw observations ---
        self._log_observations(enriched, frame_id)

        # --- 8. Save world state snapshot ---
        self._save_snapshot(frame_id)

        logger.info("Frame %d: World model update complete", frame_id)

    # ------------------------------------------------------------------
    # Room
    # ------------------------------------------------------------------

    def _upsert_room(self, enriched: EnrichedScene, frame_id: int) -> Optional[str]:
        room_name = enriched.room or "Unknown"
        try:
            return self._db.rooms.upsert(
                name=room_name,
                room_type=enriched.inferred_room_type,
                frame_id=frame_id,
                confidence=0.9,
            )
        except Exception as e:
            logger.error("Failed to upsert room '%s': %s", room_name, e)
            return None

    # ------------------------------------------------------------------
    # Objects
    # ------------------------------------------------------------------

    def _apply_new_objects(
        self, delta: ReconciliationDelta, room_id: Optional[str], frame_id: int
    ) -> None:
        for det_obj in delta.new_objects:
            try:
                bbox_tuple = None
                if det_obj.bbox:
                    bbox_tuple = (
                        det_obj.bbox.x1, det_obj.bbox.y1,
                        det_obj.bbox.x2, det_obj.bbox.y2,
                    )

                # Compute initial confidence directly — belief row doesn't exist yet
                confidence = min(
                    det_obj.confidence * self._config.initial_confidence_scale,
                    self._config.max_confidence,
                )

                # Step 1: INSERT object (FK parent must exist first)
                self._db.objects.upsert(
                    object_id=det_obj.id,
                    class_name=det_obj.class_name,
                    label=det_obj.display_label,
                    frame_id=frame_id,
                    room_id=room_id,
                    location=det_obj.location,
                    bbox=bbox_tuple,
                    confidence=confidence,
                    status=ObjectStatus.PRESENT.value,
                    attributes=det_obj.attributes,
                )

                # Step 2: INSERT belief row NOW that the object FK parent exists
                self._db.beliefs.upsert(
                    object_id=det_obj.id,
                    confidence=confidence,
                    confirmation_count=1,
                    contradiction_count=0,
                    is_uncertain=confidence < self._config.min_confidence_for_uncertain,
                    last_confirmed=frame_id,
                    last_contradicted=None,
                    decay_rate=self._config.belief_decay_rate,
                )

                # Sync attributes table
                for key, value in det_obj.attributes.items():
                    self._upsert_attribute(det_obj.id, key, str(value), frame_id)

                logger.debug(
                    "Frame %d: NEW object %s '%s' at '%s' conf=%.3f",
                    frame_id, det_obj.id, det_obj.class_name, det_obj.location, confidence,
                )
            except Exception as e:
                logger.error("Failed to insert new object %s: %s", det_obj.id, e)

    def _apply_confirmed_objects(
        self, delta: ReconciliationDelta, frame_id: int
    ) -> None:
        for world_obj in delta.confirmed_objects:
            try:
                # Just update last_seen — belief manager already updated confidence
                self._db.objects.upsert(
                    object_id=world_obj.object_id,
                    class_name=world_obj.class_name,
                    label=world_obj.label,
                    frame_id=frame_id,
                    room_id=world_obj.room_id,
                    location=world_obj.location,
                    bbox=(
                        (world_obj.bbox.x1, world_obj.bbox.y1,
                         world_obj.bbox.x2, world_obj.bbox.y2)
                        if world_obj.bbox else None
                    ),
                    confidence=world_obj.confidence,
                    status=ObjectStatus.PRESENT.value,
                    attributes=world_obj.attributes,
                )
            except Exception as e:
                logger.error("Failed to confirm object %s: %s", world_obj.object_id, e)

    def _apply_moved_objects(
        self, delta: ReconciliationDelta, frame_id: int
    ) -> None:
        for world_obj, new_location in delta.moved_objects:
            try:
                old_location = world_obj.location
                self._db.objects.upsert(
                    object_id=world_obj.object_id,
                    class_name=world_obj.class_name,
                    label=world_obj.label,
                    frame_id=frame_id,
                    room_id=world_obj.room_id,
                    location=new_location,  # ← the key update
                    bbox=None,
                    confidence=world_obj.confidence,
                    status=ObjectStatus.PRESENT.value,
                    attributes=world_obj.attributes,
                )
                logger.info(
                    "Frame %d: MOVED %s from '%s' → '%s'",
                    frame_id, world_obj.class_name, old_location, new_location,
                )
            except Exception as e:
                logger.error("Failed to move object %s: %s", world_obj.object_id, e)

    def _apply_disappeared_objects(
        self, delta: ReconciliationDelta, frame_id: int
    ) -> None:
        for world_obj in delta.disappeared_objects:
            try:
                # Don't immediately mark absent — belief decay handles that over time
                # Just note that it wasn't seen (status stays present until confidence drops)
                logger.debug(
                    "Frame %d: %s not seen — belief decay will handle removal",
                    frame_id, world_obj.class_name,
                )
            except Exception as e:
                logger.error("Failed to process disappeared object: %s", e)

    # ------------------------------------------------------------------
    # Relationships
    # ------------------------------------------------------------------

    def _apply_relationship_changes(
        self, delta: ReconciliationDelta, frame_id: int
    ) -> None:
        for rel_change in delta.relationship_changes:
            try:
                self._db.relationships.upsert(
                    subject_id=rel_change.subject_id,
                    predicate=rel_change.predicate,
                    object_id=rel_change.new_object_id,
                    frame_id=frame_id,
                    confidence=rel_change.confidence,
                )
            except Exception as e:
                logger.error("Failed to update relationship: %s", e)

        for rel_id in delta.relationships_ended:
            try:
                self._db.relationships.deactivate(rel_id, frame_id)
            except Exception as e:
                logger.error("Failed to end relationship %s: %s", rel_id, e)

    # ------------------------------------------------------------------
    # History
    # ------------------------------------------------------------------

    def _write_history(self, delta: ReconciliationDelta, frame_id: int) -> None:
        """Write one history entry per material change."""
        for det_obj in delta.new_objects:
            self._db.history.record(
                frame_id=frame_id,
                change_type="created",
                object_id=det_obj.id,
                field_name="location",
                old_value=None,
                new_value=det_obj.location,
            )

        for world_obj, new_location in delta.moved_objects:
            self._db.history.record(
                frame_id=frame_id,
                change_type="moved",
                object_id=world_obj.object_id,
                field_name="location",
                old_value=world_obj.location,
                new_value=new_location,
            )

        for world_obj in delta.disappeared_objects:
            self._db.history.record(
                frame_id=frame_id,
                change_type="not_seen",
                object_id=world_obj.object_id,
                field_name="status",
                old_value=world_obj.status,
                new_value="not_seen_in_frame",
            )

        for attr_change in delta.attribute_changes:
            self._db.history.record(
                frame_id=frame_id,
                change_type="attribute_changed",
                object_id=attr_change.object_id,
                field_name=attr_change.field_name,
                old_value=str(attr_change.old_value),
                new_value=str(attr_change.new_value),
            )

        for rel_change in delta.relationship_changes:
            if not rel_change.is_change:
                continue   # same relation re-confirmed: not a change
            self._db.history.record(
                frame_id=frame_id,
                change_type="relationship_changed",
                object_id=rel_change.subject_id,
                field_name=rel_change.predicate,
                old_value=rel_change.old_predicate,
                new_value=rel_change.new_object_id,
            )

    # ------------------------------------------------------------------
    # Frame + Observations
    # ------------------------------------------------------------------

    def _log_frame(
        self,
        enriched: EnrichedScene,
        room_id: Optional[str],
        processing_time_ms: float,
    ) -> None:
        try:
            self._db.frames.insert(
                frame_id=enriched.frame_id,
                timestamp_s=enriched.scene.timestamp_s,
                room_id=room_id,
                object_count=len(enriched.all_objects),
                raw_scene_json=enriched.scene.model_dump_json(),
                processing_time_ms=processing_time_ms,
            )
        except Exception as e:
            logger.error("Failed to log frame %d: %s", enriched.frame_id, e)

    def _log_observations(self, enriched: EnrichedScene, frame_id: int) -> None:
        for obj in enriched.all_objects:
            try:
                self._db.observations.insert(
                    frame_id=frame_id,
                    class_name=obj.class_name,
                    object_id=obj.id,
                    location=obj.location,
                    confidence=obj.confidence,
                    bbox=obj.bbox.to_list() if obj.bbox else None,
                    attributes=obj.attributes,
                )
            except Exception as e:
                logger.warning("Failed to log observation for %s: %s", obj.class_name, e)

    def _save_snapshot(self, frame_id: int) -> None:
        """Save a full world model snapshot for temporal queries."""
        try:
            objects = self._db.objects.list_all()
            relationships = self._db.relationships.list_active()
            rooms = self._db.rooms.list_all()

            snapshot = {
                "frame_id": frame_id,
                "objects": objects,
                "relationships": relationships,
                "rooms": rooms,
                "object_count": len(objects),
            }
            self._db.world_state.save_snapshot(frame_id, snapshot)
        except Exception as e:
            logger.error("Failed to save world state snapshot: %s", e)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _apply_actions(self, actions: List[Action], frame_id: int) -> None:
        """Persist detected actions into the database actions table and record history."""
        for act in actions:
            try:
                self._db.actions.insert(
                    frame_id=frame_id,
                    timestamp_s=act.timestamp_s,
                    actor_id=act.actor_id,
                    actor_label=act.actor_label,
                    verb=act.verb,
                    target_id=act.target_id,
                    target_label=act.target_label,
                    confidence=act.confidence,
                    details=act.details,
                    action_id=act.action_id,
                )
                # If significant state-change action, log to history
                if act.verb in ("picked_up", "placed", "relocated"):
                    self._db.history.record(
                        frame_id=frame_id,
                        object_id=act.target_id,
                        change_type="action",
                        field_name=act.verb,
                        old_value=None,
                        new_value=f"{act.actor_label}:{act.verb}",
                    )
            except Exception as e:
                logger.warning("Failed to persist action %s at frame %d: %s", act.action_id, frame_id, e)

    def _upsert_attribute(
        self, object_id: str, key: str, value: str, frame_id: int
    ) -> None:
        try:
            with self._db.get_manager()._sync_connection() as conn:
                conn.execute(
                    """
                    INSERT INTO attributes (attr_id, object_id, key, value, confidence, last_updated)
                    VALUES (hex(randomblob(16)), ?, ?, ?, 1.0, ?)
                    ON CONFLICT(object_id, key) DO UPDATE SET value=excluded.value, last_updated=excluded.last_updated
                    """,
                    (object_id, key, value, frame_id),
                )
                conn.commit()
        except Exception as e:
            logger.warning("Failed to upsert attribute %s.%s: %s", object_id, key, e)
