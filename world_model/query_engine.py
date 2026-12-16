"""
world_model/query_engine.py — Natural Language + Structured Query Handler

WHY THIS EXISTS:
    The world model is only useful if it can be queried.
    This engine accepts natural language questions and returns typed answers.

    Architecture:
    1. Intent Classification: LLM (Gemma2) classifies the query into one of 9 intent types
    2. Query Execution:      Each intent maps to a specific DB query strategy
    3. Response Generation:  Template-based confident answers + optional LLM enrichment
    4. Fallback:             If LLM unavailable, keyword-based intent classification

    The query engine ONLY READS from the DB — it never writes.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

from config import AppConfig, get_config
from models.object import WorldObject
from models.relationship import Relationship
from models.world_state import HistoryEntry, QueryResult, WorldModel
from world_model.database import WorldModelDB

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Intent Classification
# ---------------------------------------------------------------------------

class QueryIntent:
    CAUSAL_EXPLANATION = "CAUSAL_EXPLANATION" # "Why did the cup move?", "Who moved the laptop?"
    LOCATE_OBJECT  = "LOCATE_OBJECT"    # "Where is the laptop?"
    LIST_CLASS     = "LIST_CLASS"        # "List all chairs"
    COUNT_CLASS    = "COUNT_CLASS"       # "How many people are visible?"
    TEMPORAL_DIFF  = "TEMPORAL_DIFF"    # "What changed since frame 15?"
    WORLD_DUMP     = "WORLD_DUMP"        # "Show current world model"
    STATUS_FILTER  = "STATUS_FILTER"    # "Which objects disappeared?"
    OBJECT_HISTORY = "OBJECT_HISTORY"   # "Show history of the bottle"
    ROOM_FILTER    = "ROOM_FILTER"       # "List objects in kitchen"
    CLASS_FILTER   = "CLASS_FILTER"     # "Find all electronic devices"
    LOCATION_FILTER= "LOCATION_FILTER"  # "List all the things on the desk"
    CONFIDENCE     = "CONFIDENCE"        # "What are the most uncertain objects?"
    UNKNOWN        = "UNKNOWN"


# Keyword patterns for fallback intent classification (no LLM needed)
INTENT_PATTERNS = {
    QueryIntent.CAUSAL_EXPLANATION: [
        r"why did (the )?(\w+)",
        r"why is (the )?(\w+)",
        r"who (took|moved|used|picked up|placed|relocated|touched|carried|held|sat on) (the )?(\w+)",
        r"who is (holding|carrying|using|sitting on) (the )?(\w+)",
        r"what happened to (the )?(\w+)",
        r"how did (the )?(\w+) (move|get|end up)",
        r"cause of (the )?(\w+)",
    ],
    QueryIntent.CLASS_FILTER:   [r"electronic", r"furniture", r"device", r"all (chairs|tables|laptops|bottles|people)"],
    QueryIntent.ROOM_FILTER:    [r"in (?:the )?(kitchen|office|bedroom|living|bathroom|classroom)"],
    QueryIntent.LOCATE_OBJECT:  [r"where is", r"where are", r"where('s| is| are) the", r"find", r"locate", r"what about"],
    QueryIntent.COUNT_CLASS:    [r"how many", r"count", r"number of"],
    QueryIntent.TEMPORAL_DIFF:  [r"changed since", r"what changed", r"since frame", r"different from"],
    QueryIntent.WORLD_DUMP:     [r"show.*(world|model|everything)", r"current world", r"all objects"],
    QueryIntent.STATUS_FILTER:  [r"disappear", r"missing", r"absent", r"gone", r"removed"],
    QueryIntent.OBJECT_HISTORY: [r"history of", r"timeline", r"when was", r"track"],
    QueryIntent.LOCATION_FILTER:[r"on the", r"near the", r"under the", r"next to"],
    QueryIntent.CONFIDENCE:     [r"uncertain", r"confidence", r"reliable", r"trust"],
    QueryIntent.LIST_CLASS:     [r"show all (\w+)s?", r"all (\w+)s?"],
}

# Semantic category sets — expanded to match YOLO COCO class names
ELECTRONIC_CLASSES = {
    "laptop", "tv", "television", "monitor", "phone", "cell phone", "tablet",
    "remote", "keyboard", "mouse", "computer", "screen",
}
FURNITURE_CLASSES = {
    "chair", "desk", "table", "dining table", "sofa", "couch", "bed", "shelf",
    "bench", "cabinet", "bookshelf",
}

# Canonical display names for common YOLO COCO detections
YOLO_DISPLAY_NAMES = {
    "tv": "TV / Monitor",
    "dining table": "Dining Table",
    "cell phone": "Cell Phone",
    "potted plant": "Potted Plant",
}


class QueryEngine:
    """
    Answers natural language and structured queries about the world model.

    Usage:
        engine = QueryEngine(db, config)
        result = engine.query("Where is the laptop?")
        print(result.natural_answer)
    """

    def __init__(
        self,
        db: WorldModelDB,
        config: Optional[AppConfig] = None,
    ) -> None:
        self._db     = db
        self._config = config or get_config()
        self._llm    = None  # lazy-initialized

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def query(self, question: str) -> QueryResult:
        """
        Answer a natural language question about the world model.

        Args:
            question: Free-form question string

        Returns:
            QueryResult with data, intent, and human-readable answer
        """
        question = question.strip()
        logger.info("Query: '%s'", question)

        intent     = self._classify_intent(question)
        frame_row  = self._db.frames.get_latest()
        frame_id   = frame_row["frame_id"] if frame_row else 0

        logger.debug("Intent: %s | frame=%d", intent, frame_id)

        # Dispatch to handler
        try:
            data, count = self._execute_query(intent, question, frame_id)
        except Exception as e:
            logger.error("Query execution failed: %s", e)
            return QueryResult(
                query=question,
                query_type=intent,
                data=[],
                natural_answer=f"Sorry, I encountered an error: {e}",
                object_count=0,
                frame_id=frame_id,
                success=False,
                error=str(e),
            )

        natural_answer = self._generate_answer(question, intent, data, count, frame_id)

        return QueryResult(
            query=question,
            query_type=intent,
            data=data,
            natural_answer=natural_answer,
            object_count=count,
            frame_id=frame_id,
            success=True,
        )

    def get_world_model(self) -> WorldModel:
        """Return the complete current world model as a typed object."""
        objects       = [WorldObject.from_db_row(r) for r in self._db.objects.list_all()]
        relationships = [Relationship.from_db_row(r) for r in self._db.relationships.list_active()]
        rooms         = self._db.rooms.list_all()

        present = [o for o in objects if o.is_present]
        absent  = [o for o in objects if not o.is_present]
        avg_conf = (
            sum(o.confidence for o in objects) / len(objects)
            if objects else 0.0
        )

        frame_row = self._db.frames.get_latest()
        frame_id  = frame_row["frame_id"] if frame_row else 0

        return WorldModel(
            frame_id=frame_id,
            rooms=[],
            objects=objects,
            relationships=relationships,
            total_objects=len(objects),
            present_count=len(present),
            absent_count=len(absent),
            avg_confidence=round(avg_conf, 3),
        )

    # ------------------------------------------------------------------
    # Intent Classification
    # ------------------------------------------------------------------

    def _classify_intent(self, question: str) -> str:
        """
        Classify query intent.

        Primary: regex keyword patterns (fast, no LLM needed)
        Fallback: LLM-based classification (Gemma2)
        """
        q_lower = question.lower()

        for intent, patterns in INTENT_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, q_lower):
                    return intent

        # LLM fallback (skipped entirely when VLM/LLM is disabled)
        if not self._config.use_vlm:
            return QueryIntent.UNKNOWN
        llm_intent = self._llm_classify(question)
        return llm_intent or QueryIntent.UNKNOWN

    def _llm_classify(self, question: str) -> Optional[str]:
        """Use Gemma2 to classify intent if keyword matching fails."""
        try:
            client = self._get_llm_client()
            if client is None:
                return None

            intents_list = [
                "LOCATE_OBJECT", "LIST_CLASS", "COUNT_CLASS", "TEMPORAL_DIFF",
                "WORLD_DUMP", "STATUS_FILTER", "OBJECT_HISTORY", "ROOM_FILTER",
                "CLASS_FILTER", "CONFIDENCE",
            ]
            prompt = (
                f"Classify this question about a visual scene into exactly one category:\n"
                f"Question: {question}\n"
                f"Categories: {', '.join(intents_list)}\n"
                f"Reply with ONLY the category name, nothing else."
            )
            response = client.generate(
                model=self._config.llm_model,
                prompt=prompt,
                options={"temperature": 0.0, "num_predict": 20},
            )
            if hasattr(response, "response"):
                result = response.response.strip().upper()
            else:
                result = response.get("response", "").strip().upper()

            if result in intents_list:
                return result
        except Exception as e:
            logger.debug("LLM intent classification failed: %s", e)
        return None

    # ------------------------------------------------------------------
    # Query Execution Dispatch
    # ------------------------------------------------------------------

    def _execute_query(
        self, intent: str, question: str, frame_id: int
    ) -> tuple[Any, int]:
        """Dispatch to the correct query handler. Returns (data, count)."""

        if intent == QueryIntent.CAUSAL_EXPLANATION:
            return self._query_causal(question)

        elif intent == QueryIntent.LOCATE_OBJECT:
            return self._query_locate(question)

        elif intent == QueryIntent.LIST_CLASS:
            return self._query_list_class(question)

        elif intent == QueryIntent.COUNT_CLASS:
            return self._query_count_class(question)

        elif intent == QueryIntent.TEMPORAL_DIFF:
            return self._query_temporal_diff(question, frame_id)

        elif intent == QueryIntent.WORLD_DUMP:
            return self._query_world_dump()

        elif intent == QueryIntent.STATUS_FILTER:
            return self._query_absent()

        elif intent == QueryIntent.OBJECT_HISTORY:
            return self._query_object_history(question)

        elif intent == QueryIntent.ROOM_FILTER:
            return self._query_room_filter(question)

        elif intent == QueryIntent.LOCATION_FILTER:
            return self._query_location_filter(question)

        elif intent == QueryIntent.CLASS_FILTER:
            return self._query_class_filter(question)

        elif intent == QueryIntent.CONFIDENCE:
            return self._query_confidence()

        else:
            # Unknown intent: try broad search
            return self._query_broad_search(question)

    # ------------------------------------------------------------------
    # Query Handlers
    # ------------------------------------------------------------------

    def _query_causal(self, question: str) -> tuple[Any, int]:
        """
        Investigate causal explanations:
        'Why did the cup move?'
        'Who picked up the bottle?'
        'Who is sitting on the chair?'
        'Who moved the laptop?'
        """
        target = None
        match = re.search(
            r"(?:why did|who moved|who took|who picked up|who placed|who relocated|who touched|who carried|who held|who sat on|who is holding|who is carrying|who is using|who is sitting on|what happened to|how did|cause of)\s+(?:the\s+)?(\w+)",
            question,
            re.IGNORECASE,
        )
        if match:
            target = match.group(1).lower().rstrip("s?")
        else:
            target = self._extract_object_name(question)

        verb_hint = None
        for v in ("sitting_on", "sitting on", "holding", "carrying", "picked up", "picked_up", "placed", "relocated", "moved"):
            if v in question.lower():
                verb_hint = v.replace(" ", "_")
                break

        actions: List[dict] = []
        matching_objects: List[WorldObject] = []
        hist_rows: List[dict] = []

        if target:
            rows = self._db.objects.search_by_class_fuzzy(target, status=None)
            if not rows:
                rows = self._db.objects.find_by_class(target, status=None)
            
            matching_objects = [WorldObject.from_db_row(r) for r in rows]

            for obj in matching_objects:
                target_actions = self._db.actions.get_for_target(obj.object_id)
                actions.extend(target_actions)

                obj_hist = self._db.history.for_object(obj.object_id)
                hist_rows.extend(obj_hist)

        if not actions and target:
            all_acts = self._db.actions.list_all(100)
            actions = [
                a for a in all_acts
                if target in a.get("target_label", "").lower()
                or target in a.get("target_id", "").lower()
            ]

        if verb_hint and actions:
            matched_verb = [a for a in actions if a.get("verb") == verb_hint]
            if matched_verb:
                actions = matched_verb

        payload = {
            "target": target or "object",
            "verb_hint": verb_hint,
            "actions": actions,
            "history": hist_rows,
            "objects": matching_objects,
        }
        return payload, len(actions) or len(hist_rows)

    def _query_locate(self, question: str) -> tuple:
        """Find where a specific object is and retrieve its history for rich answers."""
        target = self._extract_object_name(question)
        if not target:
            rows = self._db.objects.list_present()
            objects = [WorldObject.from_db_row(r) for r in rows]
            return objects, len(objects)
        else:
            rows = self._db.objects.search_by_class_fuzzy(target, status=None)
            if not rows:
                rows = self._db.objects.find_by_class(target, status=None)
            
            if not rows:
                return [], 0
            
            if len(rows) == 1:
                obj = WorldObject.from_db_row(rows[0])
                hist_rows = self._db.history.for_object(obj.object_id)
                history = [HistoryEntry.from_db_row(r) for r in hist_rows]
                return {"object": obj, "history": history}, 1
            else:
                # Multiple matches — return list of dicts with locations and history
                results = []
                for r in rows:
                    obj = WorldObject.from_db_row(r)
                    hist_rows = self._db.history.for_object(obj.object_id)
                    history = [HistoryEntry.from_db_row(hr) for hr in hist_rows]
                    results.append({"object": obj, "history": history})
                return results, len(results)

    def _query_list_class(self, question: str) -> tuple:
        """List all objects of a specific class."""
        target = self._extract_object_name(question)
        if target:
            rows = self._db.objects.search_by_class_fuzzy(target)
            if not rows:
                rows = self._db.objects.find_by_class(target)
        else:
            rows = self._db.objects.list_present()
        objects = [WorldObject.from_db_row(r) for r in rows]
        return objects, len(objects)

    def _query_count_class(self, question: str) -> tuple:
        """Count objects of a specific class and find their frame ranges."""
        target = self._extract_object_name(question)
        if target:
            # We want ALL objects of this class over time, not just present ones
            rows = self._db.objects.find_by_class(target, status=None)
            if not rows:
                rows = self._db.objects.search_by_class_fuzzy(target, status=None)
        else:
            rows = self._db.objects.list_all()
            
        frame_counts = {}
        for row in rows:
            for f in range(row["first_seen"], row["last_seen"] + 1):
                frame_counts[f] = frame_counts.get(f, 0) + 1

        if frame_counts:
            sorted_frames = sorted(frame_counts.keys())
            ranges = []
            current_count = frame_counts[sorted_frames[0]]
            start_f = sorted_frames[0]
            last_f = sorted_frames[0]

            for f in sorted_frames[1:]:
                if f == last_f + 1 and frame_counts[f] == current_count:
                    last_f = f
                else:
                    ranges.append((current_count, start_f, last_f))
                    current_count = frame_counts[f]
                    start_f = f
                    last_f = f
            ranges.append((current_count, start_f, last_f))

            parts = []
            for cnt, start, end in ranges:
                cls_name = target or "object"
                plural = "s" if cnt != 1 else ""
                if start == end:
                    parts.append(f"{cnt} {cls_name}{plural} in frame {start}")
                else:
                    parts.append(f"{cnt} {cls_name}{plural} in frames {start}–{end}")
            
            custom_answer = " and ".join(parts)
        else:
            custom_answer = f"No {target or 'object'}s were detected in any frame."

        count = len(rows)
        return {"count": count, "class": target or "all", "objects": rows, "custom_answer": custom_answer}, count

    def _query_temporal_diff(self, question: str, current_frame_id: int) -> tuple:
        """Get changes since a specific frame."""
        since_frame = self._extract_frame_number(question)
        if since_frame is None:
            since_frame = max(0, current_frame_id - 5)

        history_rows = self._db.history.since_frame(since_frame)
        entries = [HistoryEntry.from_db_row(r) for r in history_rows]
        return entries, len(entries)

    def _query_world_dump(self) -> tuple:
        """Return the complete current world model."""
        objects       = self._db.objects.list_all()
        relationships = self._db.relationships.list_active()
        rooms         = self._db.rooms.list_all()
        data = {
            "rooms":         rooms,
            "objects":       objects,
            "relationships": relationships,
        }
        return data, len(objects)

    def _query_absent(self) -> tuple:
        """List all absent/disappeared objects."""
        rows    = self._db.objects.list_absent()
        objects = [WorldObject.from_db_row(r) for r in rows]
        return objects, len(objects)

    def _query_object_history(self, question: str) -> tuple:
        """Get the change history for a specific object."""
        target = self._extract_object_name(question)
        if target:
            obj_rows = self._db.objects.search_by_class_fuzzy(target)
            if obj_rows:
                obj_id = obj_rows[0]["object_id"]
                history = self._db.history.for_object(obj_id)
                return history, len(history)
        return [], 0

    def _query_room_filter(self, question: str) -> tuple:
        """List objects in a specific room."""
        room_keywords = {
            "kitchen": "kitchen", "office": "office", "bedroom": "bedroom",
            "living": "living_room", "bathroom": "bathroom", "classroom": "classroom",
        }
        q_lower = question.lower()
        room_name = next(
            (v for k, v in room_keywords.items() if k in q_lower), None
        )

        if room_name:
            room_row = self._db.rooms.get_by_name(room_name)
            if room_row:
                rows = self._db.objects.find_by_room(room_row["room_id"])
                return [WorldObject.from_db_row(r) for r in rows], len(rows)

        return [], 0

    def _query_location_filter(self, question: str) -> tuple:
        """List objects at a specific location (e.g. 'on desk')."""
        target = self._extract_object_name(question)
        if target:
            rows = self._db.objects.list_present()
            objects = [WorldObject.from_db_row(r) for r in rows]
            filtered = [o for o in objects if o.location and target.lower() in o.location.lower()]
            return filtered, len(filtered)
        return [], 0

    def _query_class_filter(self, question: str) -> tuple:
        """
        Filter by semantic category (electronics, furniture, etc.).
        Searches ALL present objects and matches against semantic class sets.
        """
        q_lower = question.lower()
        if any(kw in q_lower for kw in ("electronic", "device", "screen", "display")):
            target_classes = ELECTRONIC_CLASSES
        elif any(kw in q_lower for kw in ("furniture", "seat", "seating")):
            target_classes = FURNITURE_CLASSES
        else:
            target_classes = None

        results = []
        if target_classes:
            # Search all present objects and check if class name matches any synonym
            all_present = self._db.objects.list_present()
            for row in all_present:
                cls = (row.get("class") or "").lower()
                if any(cls == t or t in cls or cls in t for t in target_classes):
                    results.append(WorldObject.from_db_row(row))

            # Also search DB by each canonical name directly
            seen_ids = {o.object_id for o in results}
            for cls in target_classes:
                rows = self._db.objects.find_by_class(cls.capitalize())
                for r in rows:
                    obj = WorldObject.from_db_row(r)
                    if obj.object_id not in seen_ids and obj.is_present:
                        results.append(obj)
                        seen_ids.add(obj.object_id)
        else:
            target = self._extract_object_name(question)
            if target:
                rows = self._db.objects.search_by_class_fuzzy(target)
                results = [WorldObject.from_db_row(r) for r in rows]

        return results, len(results)

    def _query_confidence(self) -> tuple:
        """Return objects sorted by confidence."""
        rows = self._db.beliefs.get_low_confidence(threshold=0.4)
        obj_ids = [r["object_id"] for r in rows]
        objects = []
        for oid in obj_ids:
            row = self._db.objects.get_by_id(oid)
            if row:
                objects.append(WorldObject.from_db_row(row))
        return objects, len(objects)

    def _query_broad_search(self, question: str) -> tuple:
        """Fallback: search for any mention of object classes."""
        target = self._extract_object_name(question)
        if target:
            rows = self._db.objects.search_by_class_fuzzy(target)
            return [WorldObject.from_db_row(r) for r in rows], len(rows)
        rows = self._db.objects.list_present()
        return [WorldObject.from_db_row(r) for r in rows], len(rows)

    # ------------------------------------------------------------------
    # Natural Language Answer Generation  — Confident, Direct, Human
    # ------------------------------------------------------------------

    def _generate_answer(
        self,
        question: str,
        intent: str,
        data: Any,
        count: int,
        frame_id: int,
    ) -> str:
        """
        Generate a confident, human-readable answer directly from the world model data.
        Uses template-first approach for maximum reliability and speed.
        Falls back to LLM only for complex free-form questions.
        """
        # Always generate a confident template answer first
        template_answer = self._template_answer(intent, data, count, frame_id)

        # For count queries, the template already has all the info needed
        if intent == QueryIntent.COUNT_CLASS and isinstance(data, dict) and "custom_answer" in data:
            return template_answer

        # For simple class/location filters and causal queries, template is already great
        if intent in (QueryIntent.CLASS_FILTER, QueryIntent.STATUS_FILTER,
                      QueryIntent.WORLD_DUMP, QueryIntent.ROOM_FILTER,
                      QueryIntent.CAUSAL_EXPLANATION):
            return template_answer

        # Try LLM for richer locate/history answers (skipped when VLM/LLM disabled)
        if not self._config.use_vlm:
            return template_answer
        try:
            client = self._get_llm_client()
            if client is None:
                return template_answer

            context = self._format_context_for_llm(data, count)
            prompt = (
                f"You are a computer vision system that has analyzed a scene.\n"
                f"You have ground-truth data from YOLO object detection.\n"
                f"Answer the question DIRECTLY and CONFIDENTLY based on this data.\n\n"
                f"Question: {question}\n\n"
                f"Detected objects data:\n{context}\n\n"
                f"Rules:\n"
                f"1. Answer in 1-3 natural sentences, like a knowledgeable assistant.\n"
                f"2. State facts directly — do NOT say 'likely', 'probably', 'appears to be', 'it seems'.\n"
                f"3. Do NOT mention confidence scores or UUIDs.\n"
                f"4. If the data shows an object, CONFIRM it exists — do not question it.\n"
                f"5. If no matching object is found in data, say so directly.\n"
                f"Answer:"
            )
            response = client.generate(
                model=self._config.llm_model,
                prompt=prompt,
                options={"temperature": 0.1, "num_predict": 120},
            )
            if hasattr(response, "response"):
                answer = response.response.strip()
            else:
                answer = response.get("response", "").strip()

            # If LLM output is good, use it; otherwise keep template
            if answer and len(answer) > 10 and not answer.lower().startswith("i don't"):
                return answer
            return template_answer

        except Exception as e:
            logger.debug("LLM answer generation failed: %s", e)
            return template_answer

    def _template_answer(
        self, intent: str, data: Any, count: int, frame_id: int
    ) -> str:
        """
        Confident, specific template-based answers using actual world model data.
        These are always correct because they come directly from the DB.
        """
        if intent == QueryIntent.CAUSAL_EXPLANATION:
            if not isinstance(data, dict):
                return "No causal events or interactions were found."

            target = data.get("target", "object")
            actions = data.get("actions", [])
            hist = data.get("history", [])

            if actions:
                sorted_acts = sorted(actions, key=lambda a: a.get("frame_id", 0))
                event_descriptions = []
                for act in sorted_acts[-3:]:
                    frame = act.get("frame_id", 0)
                    ts = act.get("timestamp_s", 0.0)
                    actor = act.get("actor_label", "Person")
                    verb = act.get("verb", "interacted with").replace("_", " ")
                    t_label = act.get("target_label", target)
                    details = act.get("details", {})
                    if isinstance(details, str):
                        try:
                            import json
                            details = json.loads(details)
                        except Exception:
                            details = {}

                    extra = ""
                    if verb == "picked up" and details.get("initial_location"):
                        extra = f" from {details['initial_location']}"
                    elif verb == "placed" and details.get("new_location"):
                        extra = f" at {details['new_location']}"
                    elif verb == "sitting on" and details.get("chair_type"):
                        extra = f" ({details['chair_type']})"

                    event_descriptions.append(
                        f"At frame {frame} (t={ts:.1f}s), {actor} {verb} the {t_label}{extra}."
                    )
                return " ".join(event_descriptions)

            if hist:
                movement_events = [
                    h for h in hist if h.get("change_type") in ("moved", "action") or h.get("field_name") == "location"
                ]
                if movement_events:
                    latest = movement_events[-1]
                    f_id = latest.get("frame_id", 0)
                    old_v = latest.get("old_value", "unknown")
                    new_v = latest.get("new_value", "unknown")
                    return f"The {target} moved from {old_v} to {new_v} at frame {f_id}."

            return f"No movement, interactions, or causal actions were recorded for {target}."

        elif intent == QueryIntent.LOCATE_OBJECT:
            if not data:
                present = self._db.objects.list_present()
                if present:
                    names = ", ".join(r.get("class", "?") for r in present[:5])
                    return f"That specific object was not found. Currently visible objects are: {names}."
                return "No objects are currently tracked in the world model."

            if isinstance(data, dict) and "object" in data:
                obj = data["object"]
                loc = obj.location or "an unspecified location"
                status = "currently visible" if obj.is_present else "no longer visible"
                return f"The {obj.class_name} is {status}, located at {loc}."

            if isinstance(data, list):
                parts = []
                for item in data[:4]:
                    if isinstance(item, dict) and "object" in item:
                        o = item["object"]
                        loc = o.location or "unknown location"
                        parts.append(f"{o.class_name} at {loc}")
                    elif hasattr(item, "class_name"):
                        loc = item.location or "unknown location"
                        parts.append(f"{item.class_name} at {loc}")
                return "Found: " + "; ".join(parts) + "."

        elif intent == QueryIntent.COUNT_CLASS:
            if isinstance(data, dict) and "custom_answer" in data:
                return data["custom_answer"]
            if isinstance(data, dict):
                cls = data.get("class", "objects")
                cnt = data.get("count", 0)
                if cnt == 0:
                    return f"No {cls}s were detected in the scene."
                return f"There {'is' if cnt == 1 else 'are'} {cnt} {cls}{'s' if cnt != 1 else ''} in the scene."
            return f"Found {count} object(s)."

        elif intent == QueryIntent.CLASS_FILTER:
            if count == 0:
                # Double-check by listing all present objects to give a helpful answer
                all_present = self._db.objects.list_present()
                if all_present:
                    names = ", ".join(r.get("class", "?") for r in all_present)
                    return (
                        f"No items matching that category were detected. "
                        f"The objects currently in the scene are: {names}."
                    )
                return "No objects have been detected in the scene yet."

            names_with_loc = []
            for obj in data:
                display = YOLO_DISPLAY_NAMES.get(obj.class_name.lower(), obj.class_name)
                loc = obj.location or "visible in scene"
                names_with_loc.append(f"{display} ({loc})")
            obj_list = ", ".join(names_with_loc)
            return f"{'1 item' if count == 1 else f'{count} items'} detected: {obj_list}."

        elif intent == QueryIntent.TEMPORAL_DIFF:
            if count == 0:
                return "No changes were recorded in that frame range."
            if isinstance(data, list):
                change_types = {}
                for entry in data:
                    ct = getattr(entry, "change_type", str(entry))
                    change_types[ct] = change_types.get(ct, 0) + 1
                parts = [f"{v} {k.replace('_', ' ')}" for k, v in change_types.items()]
                return f"Detected {count} change(s) — " + ", ".join(parts) + "."
            return f"Detected {count} change(s) in the specified frame range."

        elif intent == QueryIntent.STATUS_FILTER:
            if count == 0:
                return "All detected objects are still present in the scene — nothing has disappeared."
            names = ", ".join(o.class_name for o in data[:6])
            return f"{count} object(s) are no longer visible: {names}."

        elif intent == QueryIntent.WORLD_DUMP:
            if isinstance(data, dict):
                objects = data.get("objects", [])
                present = [o for o in objects if o.get("status") == "present"]
                absent  = [o for o in objects if o.get("status") != "present"]
                rooms   = data.get("rooms", [])
                rels    = data.get("relationships", [])
                p_names = ", ".join(o.get("class", "?") for o in present[:8])
                room_name = rooms[0].get("name", "Unknown") if rooms else "Unknown"
                parts = [f"Room: {room_name}"]
                if present:
                    parts.append(f"Present objects ({len(present)}): {p_names}")
                if absent:
                    parts.append(f"Previously seen but gone ({len(absent)}): "
                                 + ", ".join(o.get("class", "?") for o in absent[:5]))
                if rels:
                    parts.append(f"Relationships: {len(rels)} active")
                return " | ".join(parts) + "."
            return f"World model has {count} tracked object(s)."

        elif intent == QueryIntent.CONFIDENCE:
            if not data:
                return "All objects are being tracked with high confidence."
            obj_names = ", ".join(
                f"{o.class_name} ({o.confidence:.0%})" for o in data[:5]
            )
            return f"Lower-confidence detections: {obj_names}."

        else:
            if count == 0:
                all_present = self._db.objects.list_present()
                if all_present:
                    names = ", ".join(r.get("class", "?") for r in all_present[:6])
                    return f"No exact match found. Currently tracked objects: {names}."
                return "No objects are currently being tracked."
            if isinstance(data, list) and data:
                names = []
                for item in data[:6]:
                    if hasattr(item, "class_name"):
                        loc = item.location or "unknown location"
                        names.append(f"{item.class_name} at {loc}")
                    else:
                        names.append(str(item)[:40])
                return "Found: " + ", ".join(names) + "."
            return f"Found {count} result(s)."

    def _format_context_for_llm(self, data: Any, count: int) -> str:
        """Format query results into a compact string for LLM context."""
        import re as _re
        _uuid_pat = _re.compile(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}', _re.I)

        if isinstance(data, dict) and "object" in data and "history" in data:
            obj = data["object"]
            hist = data["history"]
            events = []
            for h in hist:
                if h.change_type == "created":
                    events.append(f"First appeared at frame {h.frame_id} (location: {h.new_value})")
                elif h.change_type == "moved":
                    events.append(f"Moved at frame {h.frame_id}: '{h.old_value}' → '{h.new_value}'")
                elif h.change_type == "not_seen":
                    events.append(f"Not seen at frame {h.frame_id}")
            hist_str = " | ".join(events) if events else "Seen consistently across all frames."
            loc = obj.location or "unknown location"
            status = "currently present" if obj.is_present else "no longer visible"
            return (
                f"Object: {obj.class_name}\n"
                f"Status: {status}\n"
                f"Current location: {loc}\n"
                f"History: {hist_str}"
            )

        elif isinstance(data, list):
            if not data:
                return "No results found."
            
            lines = []
            for item in data[:20]:
                if isinstance(item, dict) and "object" in item and "history" in item:
                    obj = item["object"]
                    hist = item["history"]
                    events = []
                    for h in hist:
                        if h.change_type == "created":
                            events.append(f"first seen frame {h.frame_id} at {h.new_value}")
                        elif h.change_type == "moved":
                            events.append(f"moved frame {h.frame_id}: {h.old_value}→{h.new_value}")
                    hist_str = " | ".join(events) if events else "stable"
                    loc = obj.location or "location unknown"
                    status = "present" if obj.is_present else "absent"
                    lines.append(f"- {obj.class_name}: {loc} [{status}]. {hist_str}")
                elif hasattr(item, "class_name"):  # WorldObject list
                    loc = item.location or "location unknown"
                    status = "present" if item.is_present else "absent"
                    lines.append(f"- {item.class_name}: {loc} [{status}]")
                elif hasattr(item, "change_type"):
                    lines.append(f"- Change: {item.change_type} at frame {item.frame_id}")
                else:
                    lines.append(str(item)[:80])
            return "\n".join(lines)

        elif isinstance(data, dict):
            raw = json.dumps(data, default=str)[:600]
            return _uuid_pat.sub("[id]", raw)

        raw = str(data)[:300]
        return _uuid_pat.sub("[id]", raw)

    # ------------------------------------------------------------------
    # Text Extraction Helpers
    # ------------------------------------------------------------------

    def _extract_object_name(self, question: str) -> Optional[str]:
        """Extract and normalize an object class name from a question string."""
        # Synonym / plural → canonical class name
        CLASS_SYNONYMS = {
            "people": "Person", "person": "Person", "human": "Person",
            "humans": "Person", "man": "Person", "woman": "Person",
            "men": "Person", "women": "Person", "boy": "Person", "girl": "Person",
            "laptop": "Laptop", "laptops": "Laptop", "computer": "Laptop",
            "computers": "Laptop", "macbook": "Laptop", "pc": "Laptop",
            "mug": "Coffee mug", "mugs": "Coffee mug", "cup": "Coffee mug",
            "coffee": "Coffee mug",
            "bottle": "Bottle", "bottles": "Bottle", "water": "Bottle",
            "chair": "Chair", "chairs": "Chair",
            "desk": "Desk", "table": "Desk", "tables": "Desk",
            "bag": "Backpack", "backpack": "Backpack", "bags": "Backpack",
            "plant": "Plant", "plants": "Plant",
            "book": "Book", "books": "Book", "notebook": "Notebook",
            "pen": "Pen", "pens": "Pen", "pencil": "Pen",
            "monitor": "Tv", "tv": "Tv", "television": "Tv", "screen": "Tv",
            "phone": "Cell phone", "smartphone": "Cell phone",
            "dining": "Dining table", "sofa": "Couch", "couch": "Couch",
        }

        q_lower = question.lower()
        # Remove common question words
        for word in ["where are the", "where are", "where is the", "where is", "where's the", "find the",
                     "locate the", "list all", "show all", "all the",
                     "what about the", "what about",
                     "how many", "count", "history of the", "track the",
                     "things on the", "items on the", "objects on the",
                     "things on", "items on", "objects on"]:
            q_lower = q_lower.replace(word, "").strip()

        # Extract first significant noun
        words = [w.strip("?!.,") for w in q_lower.split()]
        stopwords = {"a", "an", "the", "in", "on", "at", "to", "of", "is",
                     "are", "was", "things", "objects", "items", "visible",
                     "currently", "scene", "there", "any", "list", "show"}
        nouns = [w for w in words if w and w not in stopwords and len(w) > 1]
        
        if not nouns:
            return None
        
        candidate = nouns[0]
        # Resolve synonym
        if candidate.lower() in CLASS_SYNONYMS:
            return CLASS_SYNONYMS[candidate.lower()]
        return candidate.capitalize()

    def _extract_frame_number(self, question: str) -> Optional[int]:
        """Extract a frame number from phrases like 'since frame 15'."""
        match = re.search(r'frame\s+(\d+)', question.lower())
        if match:
            return int(match.group(1))
        # "last 5 frames", "past 10 frames"
        match = re.search(r'(?:last|past)\s+(\d+)\s+frames?', question.lower())
        if match:
            frame_row = self._db.frames.get_latest()
            if frame_row:
                return max(0, frame_row["frame_id"] - int(match.group(1)))
        return None

    # ------------------------------------------------------------------
    # LLM Client (lazy)
    # ------------------------------------------------------------------

    def _get_llm_client(self):
        if self._llm is None:
            try:
                import ollama
                self._llm = ollama.Client(host=self._config.ollama_host)
            except ImportError:
                logger.warning("ollama not available — LLM features disabled")
                return None
        return self._llm
