"""
world_model/reconciler.py — State Reconciliation Engine

WHY THIS EXISTS:
    This is the BRAIN of the world model system.

    Every frame gives us a new observation of the world.
    The reconciler answers: "What changed since last time?"

    Without this, the system would just log observations.
    With this, the system UNDERSTANDS change and CORRECTS its beliefs.

    Object identity problem (hardest part):
    How do we know that "Laptop on desk" in frame 1 is the SAME laptop
    in frame 10? We use a 3-tier matching strategy:
    1. Exact class + location match
    2. IoU (bounding box overlap) >= threshold
    3. Fuzzy label similarity (rapidfuzz)

    If none match → new object. Let belief decay handle false positives.
"""

from __future__ import annotations

import logging
import uuid
from typing import Dict, List, Optional, Set, Tuple

from models.object import BoundingBox, DetectedObject, ObjectStatus, WorldObject
from models.observation import EnrichedScene
from models.world_state import (
    AttributeChange,
    ReconciliationDelta,
    RelationshipChange,
)
from world_model.database import WorldModelDB
from vision.embeddings import cosine_similarity
from world_model.kalman_tracker import MultiObjectKalmanTracker

logger = logging.getLogger(__name__)

# Try to import rapidfuzz for fuzzy matching
try:
    from rapidfuzz import fuzz
    _HAS_RAPIDFUZZ = True
except ImportError:
    _HAS_RAPIDFUZZ = False
    logger.warning("rapidfuzz not available — fuzzy label matching disabled")


class StateReconciliationEngine:
    """
    Compares an EnrichedScene against the current WorldModel in DB.

    Returns a ReconciliationDelta describing exactly what changed.

    Integrates:
    1. Kalman kinematic motion predictions across frames
    2. Visual appearance Re-ID embeddings for cross-quadrant tracking
    3. Multi-tier geometric IoU and fuzzy label reconciliation
    """

    def __init__(
        self,
        db: WorldModelDB,
        iou_threshold: float = 0.40,
        label_sim_threshold: float = 0.75,
        reid_threshold: float = 0.70,
    ) -> None:
        self._db                  = db
        self._iou_threshold       = iou_threshold
        self._label_sim_threshold = label_sim_threshold
        self._reid_threshold      = reid_threshold
        self._kalman_tracker      = MultiObjectKalmanTracker()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reconcile(self, enriched: EnrichedScene) -> ReconciliationDelta:
        """
        Compare current scene against world model and produce a delta.

        Args:
            enriched: Current frame's EnrichedScene

        Returns:
            ReconciliationDelta describing all changes
        """
        frame_id       = enriched.frame_id
        detected_objs  = enriched.all_objects
        world_objects  = self._load_present_world_objects()

        # Step 1: Predict kinematic positions for all active trackers
        self._kalman_tracker.predict_all()

        logger.info(
            "Frame %d reconciliation: %d detected vs %d in world model",
            frame_id, len(detected_objs), len(world_objects),
        )

        # Match detected objects against world objects
        matches, new_detected, disappeared_ids = self._match_objects(
            detected_objs, world_objects
        )

        # Classify matches into: confirmed / moved / attribute_changed
        confirmed:         List[WorldObject]                = []
        moved:             List[Tuple[WorldObject, str]]    = []
        attribute_changes: List[AttributeChange]            = []

        id_map: Dict[str, str] = {}   # detection id (as seen by relationships) -> world id
        for detected, world_obj in matches:
            # The detection is this world object now: carry its stable id so the
            # observation log and relationships link back to the tracked object.
            id_map[detected.id] = world_obj.object_id
            detected.id = world_obj.object_id

            # Update kinematics and appearance
            if detected.bbox:
                vel = self._kalman_tracker.update_tracker(world_obj.object_id, detected.bbox)
                detected.velocity = vel
                world_obj.velocity = vel
                world_obj.bbox = detected.bbox
            if detected.embedding:
                world_obj.embedding = detected.embedding

            classification = self._classify_match(detected, world_obj, frame_id)
            if classification == "confirmed":
                confirmed.append(world_obj)
            elif classification == "moved":
                moved.append((world_obj, detected.location or "unknown"))
                attr_changes = self._detect_attribute_changes(detected, world_obj, frame_id)
                attribute_changes.extend(attr_changes)
            else:  # attribute_changed
                confirmed.append(world_obj)
                attr_changes = self._detect_attribute_changes(detected, world_obj, frame_id)
                attribute_changes.extend(attr_changes)

        # Build disappeared list from unmatched world objects
        disappeared = [
            world_obj for world_obj in world_objects
            if world_obj.object_id in disappeared_ids
        ]

        # Assign stable IDs to new objects and initialize trackers
        provisional_ids = [o.id for o in new_detected]
        self._assign_stable_ids(new_detected, frame_id)
        for old_id, obj in zip(provisional_ids, new_detected):
            id_map[old_id] = obj.id

        # Relationship changes (needs final ids for every detection)
        rel_changes, rels_ended = self._reconcile_relationships(
            enriched, id_map, disappeared_ids, frame_id,
        )
        for new_obj in new_detected:
            if new_obj.bbox:
                vel = self._kalman_tracker.update_tracker(new_obj.id, new_obj.bbox)
                new_obj.velocity = vel

        delta = ReconciliationDelta(
            frame_id=frame_id,
            new_objects=new_detected,
            confirmed_objects=confirmed,
            moved_objects=moved,
            disappeared_objects=disappeared,
            attribute_changes=attribute_changes,
            relationship_changes=rel_changes,
            relationships_ended=rels_ended,
        )

        logger.info("Reconciliation result: %s", delta.summary())
        return delta

    # ------------------------------------------------------------------
    # Object Matching (3-tier strategy + Re-ID + Kalman)
    # ------------------------------------------------------------------

    def _match_objects(
        self,
        detected: List[DetectedObject],
        world_objs: List[WorldObject],
    ) -> Tuple[
        List[Tuple[DetectedObject, WorldObject]],  # matched pairs
        List[DetectedObject],                       # unmatched detected (new)
        Set[str],                                   # unmatched world obj IDs (disappeared)
    ]:
        matched_pairs:      List[Tuple[DetectedObject, WorldObject]] = []
        unmatched_detected: List[DetectedObject] = list(detected)
        unmatched_world_ids: Set[str] = {obj.object_id for obj in world_objs}

        world_by_class: Dict[str, List[WorldObject]] = {}
        for wobj in world_objs:
            world_by_class.setdefault(wobj.class_name.lower(), []).append(wobj)

        remaining_detected = []

        for det_obj in detected:
            cls_key = det_obj.class_name.lower()
            candidates = world_by_class.get(cls_key, [])
            candidates = [c for c in candidates if c.object_id in unmatched_world_ids]

            best_match = self._find_best_match(det_obj, candidates)

            if best_match is not None:
                matched_pairs.append((det_obj, best_match))
                unmatched_world_ids.discard(best_match.object_id)
            else:
                # Tier 3: try fuzzy class name match across ALL remaining world objects
                fuzzy_match = self._fuzzy_class_match(
                    det_obj,
                    [w for w in world_objs if w.object_id in unmatched_world_ids]
                )
                if fuzzy_match is not None:
                    matched_pairs.append((det_obj, fuzzy_match))
                    unmatched_world_ids.discard(fuzzy_match.object_id)
                else:
                    remaining_detected.append(det_obj)

        return matched_pairs, remaining_detected, unmatched_world_ids

    def _find_best_match(
        self,
        detected: DetectedObject,
        candidates: List[WorldObject],
    ) -> Optional[WorldObject]:
        if not candidates:
            return None

        # Tier 1: Exact class + location match
        if detected.location:
            for wobj in candidates:
                if (
                    wobj.location and
                    detected.location.lower().strip() == wobj.location.lower().strip()
                ):
                    return wobj

        # Tier 2: IoU match (with Kalman predicted position fusion)
        if detected.bbox is not None:
            best_iou   = 0.0
            best_match = None
            for wobj in candidates:
                # Compare against both current bbox and Kalman predicted box
                pred_bbox = self._kalman_tracker.get_predicted_bbox(wobj.object_id)
                target_bbox = pred_bbox or wobj.bbox
                if target_bbox is not None:
                    iou = detected.bbox.iou(target_bbox)
                    if iou > best_iou and iou >= self._iou_threshold:
                        best_iou   = iou
                        best_match = wobj
            if best_match is not None:
                return best_match

        # Tier 2.5: Re-ID Visual Appearance Embedding Cosine Similarity
        if detected.embedding is not None:
            best_sim   = 0.0
            best_match = None
            for wobj in candidates:
                if wobj.embedding is not None:
                    sim = cosine_similarity(detected.embedding, wobj.embedding)
                    if sim > best_sim and sim >= self._reid_threshold:
                        best_sim   = sim
                        best_match = wobj
            if best_match is not None:
                return best_match

        # Tier 1.5: Location substring match (e.g. "on desk" ≈ "desk")
        if detected.location and len(candidates) == 1:
            return candidates[0]

        # Tier 1.6: If no location on detected but candidates exist, match first
        if not detected.location and candidates:
            return candidates[0]

        return None

    def _fuzzy_class_match(
        self,
        detected: DetectedObject,
        candidates: List[WorldObject],
    ) -> Optional[WorldObject]:
        """Tier 3: fuzzy string match on class name for robustness."""
        if not _HAS_RAPIDFUZZ or not candidates:
            return None

        best_score = 0.0
        best_match = None
        det_class  = detected.class_name.lower()

        for wobj in candidates:
            score = fuzz.ratio(det_class, wobj.class_name.lower()) / 100.0
            if score > best_score and score >= self._label_sim_threshold:
                best_score = score
                best_match = wobj

        return best_match

    # ------------------------------------------------------------------
    # Match Classification
    # ------------------------------------------------------------------

    def _classify_match(
        self,
        detected: DetectedObject,
        world_obj: WorldObject,
        frame_id: int,
    ) -> str:
        """
        Classify a matched pair as: 'confirmed', 'moved', or 'attribute_changed'.
        """
        # Check for location change (the key "moved" indicator)
        if detected.location and world_obj.location:
            det_loc   = detected.location.lower().strip()
            world_loc = world_obj.location.lower().strip()
            if det_loc != world_loc and not self._locations_equivalent(det_loc, world_loc):
                return "moved"

        return "confirmed"

    def _locations_equivalent(self, loc_a: str, loc_b: str) -> bool:
        """Check if two location strings are semantically equivalent."""
        # "on desk" == "desk", "on the table" == "on table", etc.
        clean_a = loc_a.replace("on the ", "on ").replace("on a ", "on ").strip()
        clean_b = loc_b.replace("on the ", "on ").replace("on a ", "on ").strip()
        if clean_a == clean_b:
            return True
        # Substring equivalence
        return clean_a in clean_b or clean_b in clean_a

    # ------------------------------------------------------------------
    # Attribute Changes
    # ------------------------------------------------------------------

    def _detect_attribute_changes(
        self,
        detected: DetectedObject,
        world_obj: WorldObject,
        frame_id: int,
    ) -> List[AttributeChange]:
        """Detect attribute-level changes (color, state, etc.)."""
        changes = []
        for key, new_val in detected.attributes.items():
            old_val = world_obj.attributes.get(key)
            if old_val is not None and str(old_val).lower() != str(new_val).lower():
                changes.append(AttributeChange(
                    object_id=world_obj.object_id,
                    field_name=key,
                    old_value=old_val,
                    new_value=new_val,
                ))
        return changes

    # ------------------------------------------------------------------
    # Relationship Reconciliation
    # ------------------------------------------------------------------

    # Inverse predicates, used to store each pair in one canonical direction so
    # "A left_of B" and "B right_of A" are the same fact, never two rows.
    _INVERSE = {
        "left_of": "right_of", "right_of": "left_of",
        "above": "below", "below": "above",
        "on": "under", "under": "on",
        "in_front_of": "behind", "behind": "in_front_of",
        "near": "near", "next_to": "next_to",
    }

    def _reconcile_relationships(
        self,
        enriched: EnrichedScene,
        id_map: Dict[str, str],
        disappeared_ids: Set[str],
        frame_id: int,
    ) -> Tuple[List[RelationshipChange], List[str]]:
        """
        Turn this frame's relationships into world-model updates.

        Relationships describe the scene as it is now, one per object pair:
          - each detected relation is resolved to the exact tracked objects
            (by detection id; by class only if that class is unambiguous),
          - a pair whose relation changed is updated, not duplicated,
          - a stored relation is ended when both objects are in view and it no
            longer holds, or when either object is in view/left but the pair
            wasn't re-observed this frame.

        Returns:
            (changes to upsert, rel_ids to end)
        """
        seen_ids: Set[str] = set(id_map.values())

        # Class-name fallback (e.g. VLM-parsed relations): only if exactly one
        # object of that class is in view this frame.
        by_class: Dict[str, List[str]] = {}
        for obj in enriched.all_objects:
            by_class.setdefault(obj.class_name.lower(), []).append(obj.id)

        def resolve(ref: Optional[str], cls: str) -> Optional[str]:
            if ref and ref in id_map:
                return id_map[ref]
            candidates = by_class.get(cls.lower(), [])
            return candidates[0] if len(candidates) == 1 else None

        current: Dict[Tuple[str, str], Tuple[str, float]] = {}
        for det_rel in enriched.all_relationships:
            s = resolve(det_rel.subject_ref, det_rel.subject)
            o = resolve(det_rel.object_ref, det_rel.object)
            if not s or not o or s == o:
                continue
            pred = det_rel.predicate
            if s > o and pred in self._INVERSE:
                s, o, pred = o, s, self._INVERSE[pred]
            key = (s, o)
            if key not in current or det_rel.confidence > current[key][1]:
                current[key] = (pred, det_rel.confidence)

        existing: Dict[Tuple[str, str], dict] = {}
        for row in self._db.relationships.list_active():
            existing[(row["subject_id"], row["object_id"])] = row

        changes: List[RelationshipChange] = []
        for (s, o), (pred, conf) in current.items():
            old = existing.get((s, o))
            changes.append(RelationshipChange(
                subject_id=s,
                predicate=pred,
                old_object_id=o if old else None,
                new_object_id=o,
                confidence=conf,
                old_predicate=old["predicate"] if old else None,
                is_change=not old or old["predicate"] != pred,
            ))

        touched = seen_ids | set(disappeared_ids)
        ended = [
            row["rel_id"]
            for key, row in existing.items()
            if key not in current and (key[0] in touched or key[1] in touched)
        ]
        return changes, ended

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _load_present_world_objects(self) -> List[WorldObject]:
        """Load all 'present' and 'uncertain' objects from DB."""
        rows = self._db.objects.list_present()
        uncertain_rows = self._db.objects.list_absent()
        # Include uncertain objects in matching (they may reappear)
        uncertain_rows = [r for r in uncertain_rows if r.get("status") == "uncertain"]
        return [WorldObject.from_db_row(r) for r in rows + uncertain_rows]

    def _assign_stable_ids(
        self, new_objects: List[DetectedObject], frame_id: int
    ) -> None:
        """
        Assign stable, deterministic IDs to new objects.

        Format: <class>_<frame>_<seq>
        Example: Laptop_001_1, Bottle_001_2
        """
        class_counts: Dict[str, int] = {}
        for obj in new_objects:
            cls = obj.class_name.lower().replace(" ", "_")
            count = class_counts.get(cls, 0) + 1
            class_counts[cls] = count
            obj.id = f"{cls}_{frame_id:04d}_{count}"
