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
import ipaddress
import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional

from fastapi import APIRouter, BackgroundTasks, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from config import get_config
from api.runtime import BusyError, RateLimited, Runtime
from api.workspaces import COOKIE, ServerFull, WorkspaceManager, new_workspace_id, valid_workspace_id
from world_model.alert_engine import AnomalyAlertEngine, RestrictedZone
from world_model.database import WorldModelDB
from world_model.query_engine import QueryEngine
from visualization.graph_exporter import WorldGraphExporter
from visualization.timeline_plotter import TimelinePlotter
from visualization.annotated_video import VideoAnnotator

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

    # CORS (only matters when the UI is served from a different origin)
    origins = [o.strip() for o in config.cors_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins or ["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # One workspace locally; one per visitor when VWM_MULTI_SESSION=true.
    manager = WorkspaceManager(config)
    manager.warm_up()
    app.state.config  = config
    app.state.manager = manager

    @app.middleware("http")
    async def attach_workspace(request: Request, call_next):
        """Pick this request's workspace from the vora_ws cookie (issuing one if needed)."""
        path = request.url.path
        issued = None
        wid = None
        if manager.multi:
            wid = request.cookies.get(COOKIE)
            if not valid_workspace_id(wid):
                wid = issued = new_workspace_id()
        # Health checks from the host carry no cookie: answer without making a workspace.
        is_probe = path == "/api/system/health" and (issued is not None)
        if path.startswith("/api/"):
            try:
                request.state.ws = await asyncio.to_thread(
                    manager.get, wid, _client_ip(request), not is_probe,
                )
            except RateLimited as exc:
                return JSONResponse({"detail": str(exc)}, status_code=429)
            except ServerFull as exc:
                return JSONResponse({"detail": str(exc)}, status_code=503)
        response = await call_next(request)
        if issued and not is_probe:
            secure = (request.headers.get("x-forwarded-proto") or request.url.scheme) == "https"
            response.set_cookie(
                COOKIE, issued, max_age=7 * 24 * 3600, httponly=True,
                samesite="lax", secure=secure, path="/",
            )
        return response

    # Register routers
    app.include_router(world_router,   prefix="/api/world",         tags=["World Model"])
    app.include_router(query_router,   prefix="/api/query",         tags=["Query"])
    app.include_router(history_router, prefix="/api/history",       tags=["History"])
    app.include_router(system_router,  prefix="/api/system",        tags=["System"])
    app.include_router(stream_router,  prefix="/api/stream",        tags=["Stream"])
    app.include_router(frames_router,  prefix="/api/frames",        tags=["Frames"])
    app.include_router(video_router,   prefix="/api/video",         tags=["Video Ingestion"])
    app.include_router(viz_router,     prefix="/api/visualization", tags=["Visualization"])
    app.include_router(actions_router, prefix="/api/actions",       tags=["Actions"])
    app.include_router(alerts_router,  prefix="/api/alerts",        tags=["Alerts"])
    app.include_router(live_router,    prefix="/api/live",          tags=["Live Camera"])

    _mount_frontend(app)
    return app


def _mount_frontend(app: FastAPI) -> None:
    """Serve the built React app (frontend/dist) so one process runs everything."""
    dist = Path(__file__).resolve().parent.parent / "frontend" / "dist"
    index = dist / "index.html"
    if not index.exists():
        logger.info("frontend/dist not built — API only (run `npm run build` in frontend/)")
        return

    from fastapi.staticfiles import StaticFiles
    if (dist / "assets").exists():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    async def spa(path: str):
        if path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found")
        candidate = (dist / path).resolve()
        if path and candidate.is_file() and dist.resolve() in candidate.parents:
            return FileResponse(candidate)
        return FileResponse(index, headers={"Cache-Control": "no-cache"})

    logger.info("Serving web UI from %s", dist)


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
video_router   = APIRouter()
viz_router     = APIRouter()
actions_router = APIRouter()
alerts_router  = APIRouter()
live_router    = APIRouter()


def _ws(request: Request) -> Runtime:
    """The caller's workspace (attached by the middleware in create_app)."""
    ws = getattr(request.state, "ws", None)
    if ws is None:
        raise HTTPException(status_code=400, detail="No session. Reload the page to start one.")
    return ws


def _client_ip(request: Request) -> str:
    """
    The visitor's address, for the hourly limits.

    Only the header named by VWM_CLIENT_IP_HEADER is believed. X-Forwarded-For is
    not: visitors can send their own, and proxies keep it at the front of the list.
    """
    header = request.app.state.config.client_ip_header
    value = (header and request.headers.get(header)) or (request.client.host if request.client else "")
    try:
        ip = ipaddress.ip_address(value.strip())
    except ValueError:
        return value
    if ip.version == 6:
        if ip.ipv4_mapped:
            return str(ip.ipv4_mapped)
        # One home or phone gets a whole /64, so count that as a single visitor.
        return str(ipaddress.ip_network((ip, 64), strict=False))
    return str(ip)


# -----------
# World Model
# -----------

@world_router.get("/objects", summary="List all objects in world model")
async def list_objects(
    request: Request,
    status: Optional[str] = Query(None, description="Filter by status: present|absent|uncertain"),
    room:   Optional[str] = Query(None, description="Filter by room name"),
    cls:    Optional[str] = Query(None, description="Filter by class name"),
):
    db: WorldModelDB = _ws(request).db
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
async def get_object(request: Request, object_id: str):
    db: WorldModelDB = _ws(request).db
    row = db.objects.get_by_id(object_id)
    if not row:
        raise HTTPException(status_code=404, detail=f"Object {object_id} not found")
    return row


@world_router.get("/rooms", summary="List all rooms")
async def list_rooms(request: Request):
    db: WorldModelDB = _ws(request).db
    rooms = db.rooms.list_all()
    return {"rooms": rooms, "count": len(rooms)}


@world_router.get("/relationships", summary="List all active relationships")
async def list_relationships(request: Request):
    db: WorldModelDB = _ws(request).db
    rels = db.relationships.list_active()
    return {"relationships": rels, "count": len(rels)}


@world_router.get("/snapshot", summary="Get latest world state snapshot")
async def get_snapshot(request: Request):
    db: WorldModelDB = _ws(request).db
    snapshot = db.world_state.get_latest()
    if not snapshot:
        return {"message": "No snapshots yet", "snapshot": None}
    return snapshot


@world_router.get("/snapshot/{frame_id}", summary="Get world state at a specific frame")
async def get_snapshot_at(request: Request, frame_id: int):
    db: WorldModelDB = _ws(request).db
    snapshot = db.world_state.get_at_frame(frame_id)
    if not snapshot:
        raise HTTPException(status_code=404, detail=f"No snapshot at or before frame {frame_id}")
    return snapshot


@world_router.get("/beliefs", summary="Get belief/confidence state for all objects")
async def list_beliefs(request: Request):
    db: WorldModelDB = _ws(request).db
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
async def query_world(body: QueryRequest, request: Request):
    engine: QueryEngine = _ws(request).query_engine
    result = engine.query(body.question)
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
async def locate_object(request: Request, class_name: str):
    engine: QueryEngine = _ws(request).query_engine
    result = engine.query(f"Where is the {class_name}?")
    return result.model_dump()


@query_router.get("/count/{class_name}", summary="Count objects of a class")
async def count_objects(request: Request, class_name: str):
    engine: QueryEngine = _ws(request).query_engine
    result = engine.query(f"How many {class_name}s are visible?")
    return {"class": class_name, "count": result.object_count, "answer": result.natural_answer}


# -----------
# History
# -----------

@history_router.get("/frames", summary="List all processed frames")
async def list_frames(request: Request):
    db: WorldModelDB = _ws(request).db
    with db.get_manager()._sync_connection() as conn:
        rows = conn.execute(
            "SELECT frame_id, timestamp_s, processed_at, object_count, processing_time_ms FROM frames ORDER BY frame_id"
        ).fetchall()
        return {"frames": [dict(r) for r in rows], "count": len(rows)}


@history_router.get("/changes", summary="Get change history")
async def get_changes(request: Request, since_frame: int = Query(0, description="Get changes after this frame")):
    db: WorldModelDB = _ws(request).db
    entries = db.history.since_frame(since_frame)
    return {"changes": entries, "count": len(entries)}


@history_router.get("/object/{object_id}", summary="Get history for a specific object")
async def get_object_history(request: Request, object_id: str):
    db: WorldModelDB = _ws(request).db
    entries = db.history.for_object(object_id)
    return {"object_id": object_id, "history": entries, "count": len(entries)}


# -----------
# Actions (HOI & Action Graph)
# -----------

@actions_router.get("/list", summary="List recent human-object interactions and actions")
async def list_actions(request: Request, limit: int = Query(50, description="Max actions to return")):
    db: WorldModelDB = _ws(request).db
    rows = db.actions.list_all(limit=limit)
    return {"actions": rows, "count": len(rows)}


@actions_router.get("/target/{target_id}", summary="Get actions for a target object")
async def get_target_actions(request: Request, target_id: str):
    db: WorldModelDB = _ws(request).db
    rows = db.actions.get_for_target(target_id)
    return {"target_id": target_id, "actions": rows, "count": len(rows)}


@actions_router.get("/actor/{actor_id}", summary="Get actions for an actor")
async def get_actor_actions(request: Request, actor_id: str):
    db: WorldModelDB = _ws(request).db
    rows = db.actions.get_for_actor(actor_id)
    return {"actor_id": actor_id, "actions": rows, "count": len(rows)}


@actions_router.get("/frame/{frame_id}", summary="Get actions at a specific frame")
async def get_frame_actions(request: Request, frame_id: int):
    db: WorldModelDB = _ws(request).db
    rows = db.actions.get_for_frame(frame_id)
    return {"frame_id": frame_id, "actions": rows, "count": len(rows)}


# -----------
# Alerts Router
# -----------

class ZoneCreateRequest(BaseModel):
    name: str
    x1: float
    y1: float
    x2: float
    y2: float
    severity: str = "critical"


@alerts_router.get("/recent", summary="List recent security & anomaly alerts")
async def list_alerts(request: Request, limit: int = Query(50, description="Max alerts to retrieve")):
    engine: AnomalyAlertEngine = _ws(request).alert_engine
    alerts = engine.get_recent_alerts(limit=limit)
    return {"alerts": [a.model_dump() for a in alerts], "count": len(alerts)}


@alerts_router.post("/zones", summary="Create a restricted zone boundary")
async def create_restricted_zone(request: Request, req: ZoneCreateRequest):
    engine: AnomalyAlertEngine = _ws(request).alert_engine
    engine.add_restricted_zone(name=req.name, x1=req.x1, y1=req.y1, x2=req.x2, y2=req.y2, severity=req.severity)
    return {"success": True, "zone": req.model_dump()}


@alerts_router.get("/zones", summary="List configured restricted zones")
async def list_restricted_zones(request: Request):
    engine: AnomalyAlertEngine = _ws(request).alert_engine
    return {"zones": [z.model_dump() for z in engine.restricted_zones], "count": len(engine.restricted_zones)}


@alerts_router.post("/clear", summary="Clear alerts history")
async def clear_alerts(request: Request):
    engine: AnomalyAlertEngine = _ws(request).alert_engine
    engine.clear()
    return {"success": True}


# -----------
# System
# -----------

@system_router.get("/health", summary="Health check")
async def health(request: Request):
    ws = getattr(request.state, "ws", None)
    if ws is None:   # the host's health probe (no session cookie)
        return {"status": "ok", "latest_frame": 0, "objects_present": 0}
    db: WorldModelDB = ws.db
    frame_row = db.frames.get_latest()
    obj_count = len(db.objects.list_present())
    body = {
        "status":        "ok",
        "latest_frame":  frame_row["frame_id"] if frame_row else 0,
        "objects_present": obj_count,
    }
    if not ws.private:   # don't reveal server paths on the public demo
        body["db_path"] = str(ws.config.db_path)
    return body


@system_router.get("/status", summary="Processing status: idle, video job or live session")
async def runtime_status(request: Request):
    return _ws(request).status()


@system_router.post("/reset", summary="Clear the world model and all saved frames")
async def reset_world(request: Request):
    try:
        await asyncio.to_thread(_ws(request).reset)
    except BusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"success": True}


@system_router.get("/stats", summary="Processing statistics")
async def get_stats(request: Request):
    db: WorldModelDB = _ws(request).db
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
    db: WorldModelDB = _ws(request).db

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

                    # ── alert events ──
                    alert_eng: Optional[AnomalyAlertEngine] = _ws(request).alert_engine
                    if alert_eng:
                        recent_alerts = alert_eng.get_recent_alerts(limit=10)
                        for a in recent_alerts:
                            if a.frame_id == current_frame_id:
                                yield _sse("alert", a.model_dump())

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
async def get_frame_image(request: Request, frame_id: int):
    """
    Returns the saved JPEG image for a given frame_id.
    FrameReader saves frames as: data/frames/frame_{id:04d}_t{ts:.1f}s.jpg
    """
    config = _ws(request).config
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
        headers={"Cache-Control": "no-cache"},   # ids restart after Clear, so always revalidate
    )


@frames_router.get("/{frame_id}/detections", summary="Per-frame YOLO detections with bounding boxes")
async def get_frame_detections(request: Request, frame_id: int):
    """
    Returns all object detections recorded for a specific frame,
    including class names, confidence, and bounding box pixel coordinates.
    These come from the observations table which stores raw per-frame evidence.
    """
    db: WorldModelDB = _ws(request).db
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
async def get_annotated_frame(request: Request, frame_id: int):
    """
    Returns a JPEG image of the frame with bounding boxes and labels
    drawn using OpenCV — useful for visual debugging and the live frontend overlay.
    """
    import cv2
    import io
    import json as _json
    from fastapi.responses import Response

    config = _ws(request).config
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
    db: WorldModelDB = _ws(request).db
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
async def get_latest_frame_image(request: Request):
    """Returns the JPEG of the highest-numbered saved frame."""
    config = _ws(request).config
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
async def get_model_json(request: Request):
    """
    Returns the complete world model as a structured JSON object.
    Suitable for the JSON viewer panel in the React frontend.
    """
    db: WorldModelDB = _ws(request).db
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


# ---------------------------------------------------------------------------
# Video Router — Ingestion & Upload
# ---------------------------------------------------------------------------

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def _safe_video_name(name: str) -> str:
    """Strip any path and odd characters from a client-supplied file name."""
    import re
    base = Path(name or "video").name
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(base).stem).strip("._") or "video"
    return f"{stem[:60]}{Path(base).suffix.lower()}"


@video_router.post("/upload", summary="Upload a video and process it into the world model")
async def upload_video(
    request: Request,
    file: UploadFile = File(...),
    reset_db: bool = Query(True, description="Start a fresh world model for this video"),
):
    config = _ws(request).config
    runtime: Runtime = _ws(request)

    safe = _safe_video_name(file.filename)
    ext = Path(safe).suffix
    if ext not in VIDEO_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext or 'none'}'. Use one of: {', '.join(sorted(VIDEO_EXTS))}",
        )
    status = runtime.status()
    if status["mode"] != "idle":
        raise HTTPException(status_code=409, detail="Busy: finish the current video or live session first.")
    manager: WorkspaceManager = request.app.state.manager
    if not manager.can_upload(_client_ip(request)):
        raise HTTPException(
            status_code=429,
            detail=f"Upload limit reached ({config.uploads_per_hour} videos an hour). Try again later.",
        )

    config.videos_dir.mkdir(parents=True, exist_ok=True)
    destination = config.videos_dir / safe
    if destination.exists():
        destination = config.videos_dir / f"{Path(safe).stem}_{int(time.time())}{ext}"

    limit = config.max_upload_mb * 1024 * 1024
    written = 0
    try:
        with open(destination, "wb") as f:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > limit:
                    raise HTTPException(status_code=413, detail=f"File too large (max {config.max_upload_mb} MB)")
                f.write(chunk)
    except HTTPException:
        destination.unlink(missing_ok=True)
        raise

    import cv2
    cap = cv2.VideoCapture(str(destination))
    ok = cap.isOpened() and cap.read()[0]
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    if not ok:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="The file could not be read as a video.")
    duration = frame_count / fps if fps > 0 else 0
    if config.max_video_seconds and duration > config.max_video_seconds:
        destination.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail=(f"This video is {duration:.0f} seconds long. The demo accepts videos up to "
                    f"{config.max_video_seconds:.0f} seconds; trim it and try again."),
        )

    try:
        job = runtime.start_video_job(destination, display_name=file.filename or safe, reset=reset_db)
    except BusyError as exc:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=409, detail=str(exc))
    manager.record_upload(_client_ip(request))
    return {"status": "processing_started", "job_id": job.job_id, "filename": destination.name}


@video_router.get("/list", summary="List video files already on the server")
async def list_videos(request: Request):
    config = _ws(request).config
    if not config.videos_dir.exists():
        return {"videos": [], "count": 0}
    files = []
    for p in config.videos_dir.iterdir():
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
            stat = p.stat()
            files.append({
                "filename":    p.name,
                "size_mb":     round(stat.st_size / (1024 * 1024), 2),
                "modified_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime)),
            })
    files.sort(key=lambda x: x["modified_at"], reverse=True)
    return {"videos": files, "count": len(files)}


@video_router.post("/process-existing", summary="Process a video already on the server")
async def process_existing_video(
    request: Request,
    filename: str = Query(..., description="File name in the videos folder"),
    reset_db: bool = Query(True),
):
    config = _ws(request).config
    target_path = (config.videos_dir / Path(filename).name)
    if not target_path.is_file():
        raise HTTPException(status_code=404, detail=f"Video '{filename}' not found")
    try:
        job = _ws(request).start_video_job(target_path, display_name=target_path.name, reset=reset_db)
    except BusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"status": "processing_started", "job_id": job.job_id, "filename": target_path.name}


@video_router.post("/cancel", summary="Cancel the running video job")
async def cancel_video_job(request: Request):
    if not _ws(request).cancel_job():
        raise HTTPException(status_code=409, detail="No video is being processed.")
    return {"success": True}


# ---------------------------------------------------------------------------
# Live Camera Router
# ---------------------------------------------------------------------------

class LiveStartRequest(BaseModel):
    reset_db: bool = False


@live_router.post("/start", summary="Start a live camera session")
async def live_start(request: Request, req: LiveStartRequest | None = None):
    runtime: Runtime = _ws(request)
    try:
        if req and req.reset_db:
            await asyncio.to_thread(runtime.reset)
        session = await asyncio.to_thread(runtime.start_live)
    except BusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"session_id": session.session_id, "base_ts": session.base_ts}


@live_router.post("/{session_id}/frame", summary="Analyse one camera frame (JPEG body)")
async def live_frame(session_id: str, request: Request):
    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="Empty frame")
    if len(body) > 8 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Frame too large")
    try:
        return await asyncio.to_thread(_ws(request).process_live_frame, session_id, body)
    except LookupError as exc:
        raise HTTPException(status_code=410, detail=str(exc))
    except RateLimited as exc:
        raise HTTPException(status_code=429, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@live_router.post("/{session_id}/stop", summary="Stop a live camera session")
async def live_stop(request: Request, session_id: str):
    result = await asyncio.to_thread(_ws(request).stop_live, session_id)
    return {"success": True, "session": result}


# ---------------------------------------------------------------------------
# Visualization Router — Graph & Timeline Exports
# ---------------------------------------------------------------------------

@viz_router.get("/export-graph", summary="Export interactive HTML knowledge graph")
async def export_graph(request: Request):
    config = _ws(request).config
    db = _ws(request).db
    exporter = WorldGraphExporter(db)
    html_path = config.frames_dir.parent / "world_graph.html"
    exporter.export_html(html_path)
    return FileResponse(
        path=str(html_path),
        media_type="text/html",
        filename="vora_world_graph.html",
    )


@viz_router.get("/timeline-image", summary="Export confidence trajectory chart")
async def export_timeline(request: Request):
    config = _ws(request).config
    db = _ws(request).db
    plotter = TimelinePlotter(db)
    img_path = config.frames_dir.parent / "confidence_timeline.png"
    plotter.plot_confidence_trajectories(img_path)
    return FileResponse(
        path=str(img_path),
        media_type="image/png",
        filename="vora_confidence_timeline.png",
    )

