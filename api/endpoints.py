"""
api/endpoints.py — FastAPI REST Layer

WHY THIS EXISTS:
    Exposes the world model over HTTP so any client (dashboard, external tools,
    demo judges) can query it without running Python directly.

    All endpoints are READ-ONLY except:
    - POST /process — trigger manual frame processing (for demo use)

    FastAPI auto-generates Swagger docs at /docs

ADDED (non-breaking):
    - GET /api/stream/events       — SSE live update stream for React frontend
    - GET /api/frames/{id}/image   — serve saved JPEG frame images
    - GET /api/world/model-json    — formatted world model JSON snapshot
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional

from fastapi import APIRouter, BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from config import get_config
from world_model.database import WorldModelDB
from world_model.query_engine import QueryEngine

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App Factory
# ---------------------------------------------------------------------------

def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    config = get_config()

    app = FastAPI(
        title="VORA — Visual Observation & Reasoning Agent API",
        description=(
            "A continuously self-correcting, persistent Vision World Model built from video.\n"
            "Query the world model in natural language or with structured parameters."
        ),
        version="2.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # CORS for dashboard
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Initialize DB and query engine
    db = WorldModelDB(config)
    db.initialize()
    engine = QueryEngine(db, config)

    # Attach to app state for access in routes
    app.state.db     = db
    app.state.engine = engine
    app.state.config = config

    # Register routers
    app.include_router(world_router,   prefix="/api/world",   tags=["World Model"])
    app.include_router(query_router,   prefix="/api/query",   tags=["Query"])
    app.include_router(history_router, prefix="/api/history", tags=["History"])
    app.include_router(system_router,  prefix="/api/system",  tags=["System"])
    app.include_router(stream_router,  prefix="/api/stream",  tags=["Stream"])
    app.include_router(frames_router,  prefix="/api/frames",  tags=["Frames"])

    # Attach state to routers
    world_router.db      = db
    world_router.engine  = engine
    query_router.db      = db
    query_router.engine  = engine
    history_router.db    = db
    system_router.config = config
    system_router.db     = db
    stream_router.db     = db
    stream_router.config = config
    frames_router.config = config
    frames_router.db     = db

    return app


# ---------------------------------------------------------------------------
# Response Models
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    question:        str
    intent:          str
    answer:          str
    object_count:    int
    frame_id:        int
    success:         bool
    error:           Optional[str] = None


class ObjectResponse(BaseModel):
    object_id:   str
    class_name:  str
    label:       str
    location:    Optional[str]
    room_id:     Optional[str]
    confidence:  float
    status:      str
    first_seen:  int
    last_seen:   int
    attributes:  Dict[str, Any]


# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------

world_router   = APIRouter()
query_router   = APIRouter()
history_router = APIRouter()
system_router  = APIRouter()
stream_router  = APIRouter()
frames_router  = APIRouter()


# -----------
# World Model
# -----------

@world_router.get("/objects", summary="List all objects in world model")
async def list_objects(
    status: Optional[str] = Query(None, description="Filter by status: present|absent|uncertain"),
    room:   Optional[str] = Query(None, description="Filter by room name"),
    cls:    Optional[str] = Query(None, description="Filter by class name"),
):
    db: WorldModelDB = world_router.db
    if cls:
        rows = db.objects.find_by_class(cls, status or "present")
    elif room:
        room_row = db.rooms.get_by_name(room)
        if not room_row:
            return {"objects": [], "count": 0}
        rows = db.objects.find_by_room(room_row["room_id"])
    elif status:
        if status == "absent":
            rows = db.objects.list_absent()
        else:
            rows = db.objects.list_present()
    else:
        rows = db.objects.list_all()

    return {"objects": rows, "count": len(rows)}


@world_router.get("/objects/{object_id}", summary="Get a specific object")
async def get_object(object_id: str):
    db: WorldModelDB = world_router.db
    row = db.objects.get_by_id(object_id)
    if not row:
        raise HTTPException(status_code=404, detail=f"Object {object_id} not found")
    return row


@world_router.get("/rooms", summary="List all rooms")
async def list_rooms():
    db: WorldModelDB = world_router.db
    rooms = db.rooms.list_all()
    return {"rooms": rooms, "count": len(rooms)}


@world_router.get("/relationships", summary="List all active relationships")
async def list_relationships():
    db: WorldModelDB = world_router.db
    rels = db.relationships.list_active()
    return {"relationships": rels, "count": len(rels)}


@world_router.get("/snapshot", summary="Get latest world state snapshot")
async def get_snapshot():
    db: WorldModelDB = world_router.db
    snapshot = db.world_state.get_latest()
    if not snapshot:
        return {"message": "No snapshots yet", "snapshot": None}
    return snapshot


@world_router.get("/snapshot/{frame_id}", summary="Get world state at a specific frame")
async def get_snapshot_at(frame_id: int):
    db: WorldModelDB = world_router.db
    snapshot = db.world_state.get_at_frame(frame_id)
    if not snapshot:
        raise HTTPException(status_code=404, detail=f"No snapshot at or before frame {frame_id}")
    return snapshot


@world_router.get("/beliefs", summary="Get belief/confidence state for all objects")
async def list_beliefs():
    db: WorldModelDB = world_router.db
    with db.get_manager()._sync_connection() as conn:
        rows = conn.execute(
            """
            SELECT b.*, o.class, o.label, o.location
            FROM beliefs b
            JOIN objects o ON b.object_id = o.object_id
            ORDER BY b.confidence DESC
            """
        ).fetchall()
        return {"beliefs": [dict(r) for r in rows]}


# -----------
# Query
# -----------

@query_router.post("/", response_model=QueryResponse, summary="Query the world model")
async def query_world(request: QueryRequest):
    engine: QueryEngine = query_router.engine
    result = engine.query(request.question)
    return QueryResponse(
        question=result.query,
        intent=result.query_type,
        answer=result.natural_answer,
        object_count=result.object_count,
        frame_id=result.frame_id,
        success=result.success,
        error=result.error,
    )


@query_router.get("/locate/{class_name}", summary="Locate a specific object class")
async def locate_object(class_name: str):
    engine: QueryEngine = query_router.engine
    result = engine.query(f"Where is the {class_name}?")
    return result.model_dump()


@query_router.get("/count/{class_name}", summary="Count objects of a class")
async def count_objects(class_name: str):
    engine: QueryEngine = query_router.engine
    result = engine.query(f"How many {class_name}s are visible?")
    return {"class": class_name, "count": result.object_count, "answer": result.natural_answer}


# -----------
# History
# -----------

@history_router.get("/frames", summary="List all processed frames")
async def list_frames():
    db: WorldModelDB = history_router.db
    with db.get_manager()._sync_connection() as conn:
        rows = conn.execute(
            "SELECT frame_id, timestamp_s, processed_at, object_count, processing_time_ms FROM frames ORDER BY frame_id"
        ).fetchall()
        return {"frames": [dict(r) for r in rows], "count": len(rows)}


@history_router.get("/changes", summary="Get change history")
async def get_changes(since_frame: int = Query(0, description="Get changes after this frame")):
    db: WorldModelDB = history_router.db
    entries = db.history.since_frame(since_frame)
    return {"changes": entries, "count": len(entries)}


@history_router.get("/object/{object_id}", summary="Get history for a specific object")
async def get_object_history(object_id: str):
    db: WorldModelDB = history_router.db
    entries = db.history.for_object(object_id)
    return {"object_id": object_id, "history": entries, "count": len(entries)}


# -----------
# System
# -----------

@system_router.get("/health", summary="Health check")
async def health():
    db: WorldModelDB = system_router.db
    frame_row = db.frames.get_latest()
    obj_count = len(db.objects.list_present())
    return {
        "status":        "ok",
        "latest_frame":  frame_row["frame_id"] if frame_row else 0,
        "objects_present": obj_count,
        "db_path":       str(system_router.config.db_path),
    }


@system_router.get("/stats", summary="Processing statistics")
async def get_stats():
    db: WorldModelDB = system_router.db
    with db.get_manager()._sync_connection() as conn:
        frames_count = conn.execute("SELECT COUNT(*) as c FROM frames").fetchone()["c"]
        obj_count    = conn.execute("SELECT COUNT(*) as c FROM objects").fetchone()["c"]
        present      = conn.execute("SELECT COUNT(*) as c FROM objects WHERE status='present'").fetchone()["c"]
        absent       = conn.execute("SELECT COUNT(*) as c FROM objects WHERE status='absent'").fetchone()["c"]
        changes      = conn.execute("SELECT COUNT(*) as c FROM history").fetchone()["c"]
        avg_proc     = conn.execute("SELECT AVG(processing_time_ms) as a FROM frames").fetchone()["a"]
    return {
        "frames_processed":  frames_count,
        "total_objects":     obj_count,
        "present_objects":   present,
        "absent_objects":    absent,
        "total_changes":     changes,
        "avg_processing_ms": round(avg_proc or 0, 1),
    }


# ---------------------------------------------------------------------------
# Stream Router — SSE live events for the React frontend
# ---------------------------------------------------------------------------

@stream_router.get("/events", summary="SSE live event stream for React frontend")
async def sse_events(request: Request):
    """
    Server-Sent Events endpoint.
    Polls DB every 1 second. Emits events when a new frame is detected:
      - frame_processed   : metadata for the latest frame
      - world_updated     : current objects + relationships
      - object_changed    : individual state-change history entries
      - pipeline_stage    : active pipeline stage (best-effort)
    """
    db: WorldModelDB = stream_router.db

    async def event_generator() -> AsyncGenerator[str, None]:
        last_frame_id = -1
        last_change_count = 0

        while True:
            # Check if client disconnected
            if await request.is_disconnected():
                break

            try:
                frame_row = db.frames.get_latest()
                current_frame_id = frame_row["frame_id"] if frame_row else -1

                if current_frame_id != last_frame_id and current_frame_id >= 0:
                    last_frame_id = current_frame_id

                    # ── pipeline stage (processing) ──
                    yield _sse("pipeline_stage", {"stage": "db", "frame_id": current_frame_id})

                    # ── frame_processed event ──
                    with db.get_manager()._sync_connection() as conn:
                        row = conn.execute(
                            "SELECT f.*, r.name as room_name FROM frames f "
                            "LEFT JOIN rooms r ON f.room_id = r.room_id "
                            "WHERE f.frame_id = ?", (current_frame_id,)
                        ).fetchone()
                        room_name = row["room_name"] if row and row["room_name"] else "unknown"
                        obj_count = row["object_count"] if row else 0
                        proc_ms   = row["processing_time_ms"] if row else 0
                        ts        = row["timestamp_s"] if row else 0

                    yield _sse("frame_processed", {
                        "frame_id":          current_frame_id,
                        "timestamp_s":       ts,
                        "object_count":      obj_count,
                        "processing_time_ms": proc_ms,
                        "room":              room_name,
                    })

                    # ── world_updated event ──
                    objects = db.objects.list_all()
                    rels    = db.relationships.list_active()
                    yield _sse("world_updated", {
                        "frame_id":     current_frame_id,
                        "objects":      objects,
                        "relationships": rels,
                    })

                    # ── object_changed events (new history entries) ──
                    with db.get_manager()._sync_connection() as conn:
                        changes = conn.execute(
                            "SELECT * FROM history WHERE frame_id = ? ORDER BY recorded_at",
                            (current_frame_id,)
                        ).fetchall()
                        for c in changes:
                            yield _sse("object_changed", dict(c))

                    # ── pipeline stage done ──
                    yield _sse("pipeline_stage", {"stage": "idle", "frame_id": current_frame_id})

            except Exception as exc:
                logger.warning("SSE generator error: %s", exc)

            # Keep-alive comment every second
            yield ": keep-alive\n\n"
            await asyncio.sleep(1.0)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


def _sse(event: str, data: Any) -> str:
    """Format a Server-Sent Event string."""
    payload = json.dumps(data, default=str)
    return f"event: {event}\ndata: {payload}\n\n"


# ---------------------------------------------------------------------------
# Frames Router — serve saved JPEG frames from data/frames/
# ---------------------------------------------------------------------------

@frames_router.get("/{frame_id}/image", summary="Serve a saved frame JPEG")
async def get_frame_image(frame_id: int):
    """
    Returns the saved JPEG image for a given frame_id.
    FrameReader saves frames as: data/frames/frame_{id:04d}_t{ts:.1f}s.jpg
    """
    config = frames_router.config
    frames_dir: Path = config.frames_dir

    # FrameReader names files: frame_0001_t0.0s.jpg — glob to find any timestamp
    matches = list(frames_dir.glob(f"frame_{frame_id:04d}_t*.jpg"))
    if not matches:
        # Try without leading zeros for large frame numbers
        matches = list(frames_dir.glob(f"frame_{frame_id}_t*.jpg"))
    if not matches:
        raise HTTPException(status_code=404, detail=f"No image saved for frame {frame_id}")

    # Sort matches by modification time descending (newest first)
    matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)

    return FileResponse(
        path=str(matches[0]),
        media_type="image/jpeg",
        headers={"Cache-Control": "max-age=3600"},
    )


@frames_router.get("/{frame_id}/detections", summary="Per-frame YOLO detections with bounding boxes")
async def get_frame_detections(frame_id: int):
    """
    Returns all object detections recorded for a specific frame,
    including class names, confidence, and bounding box pixel coordinates.
    These come from the observations table which stores raw per-frame evidence.
    """
    db: WorldModelDB = frames_router.db
    with db.get_manager()._sync_connection() as conn:
        rows = conn.execute(
            """
            SELECT class, confidence, bbox, location, object_id
            FROM observations
            WHERE frame_id = ?
            ORDER BY confidence DESC
            """,
            (frame_id,),
        ).fetchall()

    detections = []
    for row in rows:
        det = {
            "class_name": row["class"],
            "label":      row["class"],
            "confidence": row["confidence"],
            "location":   row["location"],
            "object_id":  row["object_id"],
            "bbox_x1":    None,
            "bbox_y1":    None,
            "bbox_x2":    None,
            "bbox_y2":    None,
        }
        # bbox is stored as JSON array [x1, y1, x2, y2]
        if row["bbox"]:
            try:
                import json as _json
                coords = _json.loads(row["bbox"])
                if len(coords) == 4:
                    det["bbox_x1"] = coords[0]
                    det["bbox_y1"] = coords[1]
                    det["bbox_x2"] = coords[2]
                    det["bbox_y2"] = coords[3]
            except Exception:
                pass
        detections.append(det)

    return {"frame_id": frame_id, "detections": detections, "count": len(detections)}


@frames_router.get("/{frame_id}/annotated", summary="Frame JPEG with bounding boxes drawn by OpenCV")
async def get_annotated_frame(frame_id: int):
    """
    Returns a JPEG image of the frame with bounding boxes and labels
    drawn using OpenCV — useful for visual debugging and the live frontend overlay.
    """
    import cv2
    import io
    import json as _json
    from fastapi.responses import Response

    config = frames_router.config
    frames_dir: Path = config.frames_dir

    matches = list(frames_dir.glob(f"frame_{frame_id:04d}_t*.jpg"))
    if not matches:
        matches = list(frames_dir.glob(f"frame_{frame_id}_t*.jpg"))
    if not matches:
        raise HTTPException(status_code=404, detail=f"No image saved for frame {frame_id}")

    matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    img = cv2.imread(str(matches[0]))
    if img is None:
        raise HTTPException(status_code=500, detail="Failed to read frame image")

    h, w = img.shape[:2]

    # Fetch detections from DB
    db: WorldModelDB = frames_router.db
    with db.get_manager()._sync_connection() as conn:
        rows = conn.execute(
            "SELECT class, confidence, bbox FROM observations WHERE frame_id = ? ORDER BY confidence DESC",
            (frame_id,),
        ).fetchall()

    # Color palette (BGR)
    COLORS = [
        (99, 102, 241),   # indigo
        (34, 211, 238),   # cyan
        (16, 185, 129),   # emerald
        (245, 158, 11),   # amber
        (244, 63, 94),    # rose
        (139, 92, 246),   # violet
        (236, 72, 153),   # pink
        (132, 204, 22),   # lime
    ]

    for i, row in enumerate(rows):
        bbox_raw = row["bbox"]
        if not bbox_raw:
            continue
        try:
            coords = _json.loads(bbox_raw)
            if len(coords) != 4:
                continue
            x1, y1, x2, y2 = int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3])
        except Exception:
            continue

        color   = COLORS[i % len(COLORS)]
        label   = f"{row['class']} {int(row['confidence']*100)}%"

        # Draw bounding box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        # Draw corner accents
        L = 12
        cv2.line(img, (x1, y1), (x1 + L, y1), color, 3)
        cv2.line(img, (x1, y1), (x1, y1 + L), color, 3)
        cv2.line(img, (x2, y1), (x2 - L, y1), color, 3)
        cv2.line(img, (x2, y1), (x2, y1 + L), color, 3)
        cv2.line(img, (x1, y2), (x1 + L, y2), color, 3)
        cv2.line(img, (x1, y2), (x1, y2 - L), color, 3)
        cv2.line(img, (x2, y2), (x2 - L, y2), color, 3)
        cv2.line(img, (x2, y2), (x2, y2 - L), color, 3)

        # Draw label background
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.5, 1)
        label_y = y1 - 6 if y1 > 20 else y2 + th + 6
        cv2.rectangle(img, (x1, label_y - th - 4), (x1 + tw + 6, label_y + 2), color, -1)
        cv2.putText(img, label, (x1 + 3, label_y - 2),
                    cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # Encode as JPEG
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return Response(
        content=buf.tobytes(),
        media_type="image/jpeg",
        headers={"Cache-Control": "no-cache"},
    )



@frames_router.get("/latest/image", summary="Serve the most recently saved frame JPEG")
async def get_latest_frame_image():
    """Returns the JPEG of the highest-numbered saved frame."""
    config = frames_router.config
    frames_dir: Path = config.frames_dir
    all_frames = sorted(frames_dir.glob("frame_*.jpg"))
    if not all_frames:
        raise HTTPException(status_code=404, detail="No frames saved yet")
    return FileResponse(
        path=str(all_frames[-1]),
        media_type="image/jpeg",
        headers={"Cache-Control": "no-cache"},
    )


# ---------------------------------------------------------------------------
# World Model JSON endpoint (added to world_router)
# ---------------------------------------------------------------------------

@world_router.get("/model-json", summary="Full world model as formatted JSON")
async def get_model_json():
    """
    Returns the complete world model as a structured JSON object.
    Suitable for the JSON viewer panel in the React frontend.
    """
    db: WorldModelDB = world_router.db
    objects = db.objects.list_all()
    rels    = db.relationships.list_active()
    rooms   = db.rooms.list_all()
    frame_row = db.frames.get_latest()

    present = [o for o in objects if o.get("status") == "present"]
    absent  = [o for o in objects if o.get("status") != "present"]

    return {
        "frame_id":       frame_row["frame_id"] if frame_row else 0,
        "timestamp_s":    frame_row["timestamp_s"] if frame_row else 0,
        "rooms":          rooms,
        "objects":        objects,
        "relationships":  rels,
        "summary": {
            "total_objects":   len(objects),
            "present_count":   len(present),
            "absent_count":    len(absent),
            "avg_confidence":  round(
                sum(o.get("confidence", 0) for o in present) / len(present), 3
            ) if present else 0,
        },
    }
