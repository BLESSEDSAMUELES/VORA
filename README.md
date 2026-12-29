<div align="center">

# VORA

### Visual Observation & Reasoning Agent

**A vision world model that remembers what it sees.**
Point it at a video or a live camera: VORA detects every object, keeps track of each one over time,<br/>
notices when things move or disappear, and answers questions about the scene in plain English.

<br/>

[![Live demo](https://img.shields.io/badge/Live_demo-vora--9i32.onrender.com-F5C518?style=for-the-badge&logo=render&logoColor=black)](https://vora-9i32.onrender.com)

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-async_API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-ONNX_on_OpenCV-111F68?logo=opencv&logoColor=white)](https://github.com/ultralytics/ultralytics)
[![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![SQLite](https://img.shields.io/badge/SQLite-WAL-003B57?logo=sqlite&logoColor=white)](https://sqlite.org/)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)](Dockerfile)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://github.com/BLESSEDSAMUELES/VORA/actions/workflows/ci.yml/badge.svg)](https://github.com/BLESSEDSAMUELES/VORA/actions/workflows/ci.yml)

[Live demo](https://vora-9i32.onrender.com) · [How it works](#how-it-works) · [Quick start](#quick-start) · [Deploy](#deploy-for-free) · [API](#rest-api)

</div>

<p align="center">
  <a href="https://vora-9i32.onrender.com">
    <img src="docs/live-camera.gif" alt="VORA's live camera mode: a person walks into an office with a bicycle while boxes track the person, the bicycle, chairs and plants, the object list updates and the change log records what appeared and left" width="900"/>
  </a>
  <br/>
  <sub>Live camera mode, in real time: objects are tracked as they appear, move and leave, and the world model keeps up.</sub>
</p>

> [!NOTE]
> The demo runs on Render's free plan. If nobody has visited for a while, the first page load takes about a minute while the server wakes up.

---

## Why VORA

An object detector looks at each frame on its own. It forgets everything between frames, so one laptop
becomes three "detections", a flicker looks like the laptop vanished, and you can't ask what happened.

VORA keeps a **world model**: a persistent record of every object, where it is, what it's next to,
how sure VORA is that it's really there, and everything that has happened to it.

```
        A plain object detector                       VORA
┌──────────────────────────────────────┐     ┌──────────────────────────────────────────┐
│  Frame 1: laptop 0.90                │     │  Laptop #1                               │
│  Frame 2: laptop 0.88, chair 0.95    │     │  • on the desk, frames 1–12              │
│  Frame 3: (nothing: missed)          │ ──▶ │  • moved to the chair at frame 13        │
│  Frame 4: laptop 0.85  ← "new" one?  │     │  • belief 0.98, confirmed in 12 frames   │
│  Result: 3 unrelated detections      │     │  • "Where is the laptop?" → on the chair │
└──────────────────────────────────────┘     └──────────────────────────────────────────┘
```

## Highlights

| | |
| :--- | :--- |
| 🎥 **Video and live camera** | Upload a clip and watch it analysed frame by frame, or analyse your webcam in real time. Both feed the same world model. |
| 🧭 **Stable identities** | Each object keeps its ID across frames using position, overlap, a Kalman motion tracker and an appearance fingerprint. |
| 📉 **Belief, not just detection** | Every object has a confidence that rises when it's seen again and decays when it isn't, so one-frame glitches never become "objects". |
| 🔗 **Spatial relationships** | *on, above, below, left of, right of, near, inside*: one consistent relation per pair of objects, updated as they move. |
| 🕒 **Complete history** | An append-only change log records every appearance, move, relation change and disappearance. |
| 💬 **Ask in plain English** | "Where is the laptop?", "What changed since frame 5?", "Which objects disappeared?" |
| ⚡ **Light enough for free hosting** | All models run as ONNX on OpenCV: no PyTorch on the server, and it starts in about 150 MB of memory. |

---

## How it works

```mermaid
flowchart LR
    subgraph SOURCES ["Input"]
        V[Video upload]
        C[Live camera in the browser]
    end

    subgraph PERCEPTION ["Perception"]
        FR[Frame sampler<br/>2 fps at 640x480]
        Y[YOLOv8 detector<br/>80 COCO classes]
        S[Scene understanding<br/>spatial relations]
        VLM[Ollama VLM<br/>optional]
    end

    subgraph WORLD ["World model"]
        R[Reconciler<br/>identity matching<br/>and Kalman tracking]
        B[Belief manager<br/>confidence and decay]
        U[Updater<br/>one transaction per frame]
        DB[(SQLite WAL<br/>10 tables)]
    end

    subgraph USE ["Use it"]
        W[Web app]
        Q[Question engine]
        A[REST API and SSE]
    end

    V --> FR
    FR --> Y
    C --> Y
    Y --> S
    VLM -.-> S
    S --> R
    R --> B
    B --> U
    U --> DB
    DB --> W
    DB --> Q
    DB --> A
```

### 1 · Perception
Frames are sampled at 2 fps (every frame for clips under 5 seconds) and passed to **YOLOv8**: the larger, more
accurate **YOLOv8s** for uploaded videos, and the fast **YOLOv8n** for the live camera.
The detector letterboxes, decodes and filters exactly like Ultralytics: on test frames the ONNX path gives
the same confidences as PyTorch. Each object also gets an appearance fingerprint from **MobileNetV3**, so two chairs
stay two chairs even when they move. The scene engine then works out the spatial relations between every pair of objects.
An Ollama vision-language model can add room and scene descriptions, but VORA runs fine without it.

### 2 · Identity matching
For every detection, the reconciler decides: *have I seen this object before?*

```mermaid
flowchart LR
    D[Detection] --> T1{Same class<br/>same place?}
    T1 -- yes --> M[Known object]
    T1 -- no --> T2{Box overlap<br/>IoU >= 0.40?}
    T2 -- yes --> M
    T2 -- no --> T3{Label similarity >= 0.75<br/>plus predicted motion<br/>and appearance?}
    T3 -- yes --> M
    T3 -- no --> N[New object]
```

The result is a typed delta: new, confirmed, moved and disappeared objects, plus relationship changes.

### 3 · Belief
Confidence is updated every frame, so VORA trusts what it sees repeatedly and lets go of what it doesn't:

| Event | Update |
| :--- | :--- |
| First seen | $C_0 = 0.95 \cdot C_{\text{detector}}$ |
| Seen again | $C \leftarrow \min(0.99,\ C + 0.12)$ |
| Contradicted | $C \leftarrow \max(0.10,\ C - 0.10)$ |
| Not seen | $C \leftarrow 0.8 \cdot C$ |

$C \ge 0.70$ is **present**, $0.60 \le C < 0.70$ is **uncertain**, and below $0.60$ the object is **absent**.
After a video, objects seen in only one frame with low confidence are purged as noise.

### 4 · Memory
Everything lives in SQLite (write-ahead logging, so the web app reads while the pipeline writes):
`objects` · `beliefs` · `relationships` · `attributes` · `observations` · `frames` · `history` · `rooms` · `world_state` · `actions`.

---

## The web app

One page, served by the same process as the API:

- **Upload a video** (drag and drop) and follow progress live, with a Stop button.
- **Live camera** at 1, 2 or 4 frames a second, with boxes drawn over the picture.
- **Frame player**: step or play through analysed frames; the timeline marks frames where something appeared, moved or left.
- **Objects**: what's in view and what left, with confidence, position, relations and full history. Select one to highlight it.
- **Ask**: questions in plain English, answered from the world model.
- **Clear and export**: start over, or download the object graph and the confidence chart.

It's responsive down to phone width, and the camera works anywhere served over HTTPS, including the live demo.

<p align="center">
  <img src="docs/screenshot.jpg" alt="VORA analysing an office video: detection boxes on the frame, a timeline of changes, an answer to 'Where is the chair?' and the list of objects in view" width="900"/>
  <br/>
  <sub>Video mode after analysis: tracked objects with confidence, what changed frame by frame, and a question answered from the world model.</sub>
</p>

## Asking questions

The question engine matches intent with fast patterns first. When Ollama is on, Gemma 2 handles anything the patterns miss.

| Intent | Example |
| :--- | :--- |
| Locate | *Where is the laptop?* |
| List / count | *List all chairs* · *How many people are visible?* |
| Changes | *What changed since frame 5?* |
| Status | *Which objects disappeared?* |
| History | *What happened to the bottle?* |
| Location | *What is on the desk?* |
| Category / room | *Find all electronic devices* · *What's in the office?* |
| Confidence | *Which objects are uncertain?* |
| Cause | *Why did the cup move?* |
| Everything | *Show the full world model* |

---

## Quick start

**Needs:** Python 3.11+ and Node.js 18+. Ollama is optional.

```bash
git clone https://github.com/BLESSEDSAMUELES/VORA.git
cd VORA

python -m venv venv
source venv/bin/activate          # Windows: .\venv\Scripts\activate
pip install -r requirements.txt

npm --prefix frontend install
npm --prefix frontend run build

python app.py --api
```

Open **http://localhost:8000**: the web app, the API under `/api` and interactive docs at `/docs`.
YOLOv8 weights download on first start.

> [!TIP]
> To use VORA from another device on your network, set `VWM_API_HOST=0.0.0.0`. Browsers only allow the camera
> on `https://` or `localhost`, so for live camera from another device put VORA behind HTTPS.

### Command line

```bash
python app.py --video data/videos/office_scene.mp4 --reset-db   # build a world model from a video
python app.py --video clip.mp4 --every-frame                     # analyse every frame of a short clip
python app.py --query "Where is the laptop?"                     # ask a question
```

### Develop

```bash
python app.py --api                 # terminal 1: API on :8000
npm --prefix frontend run dev       # terminal 2: hot-reloading UI on :5173
pytest                              # the test suite (also runs in CI on every push)
```

### Optional: vision-language models

Set `VWM_USE_VLM=true` in `.env`, start Ollama, then:

```bash
ollama pull moondream     # room and scene descriptions
ollama pull gemma2:2b     # fallback for questions the patterns don't cover
```

---

## Deploy for free

### Render (what the live demo uses)
[`render.yaml`](render.yaml) is a ready-made Blueprint for a free Docker web service with HTTPS.

1. In the [Render dashboard](https://dashboard.render.com/blueprints) choose **New Blueprint Instance**.
2. Connect GitHub, pick this repository and apply. The first build takes about 10 minutes, and every push to `main` redeploys.

> [!IMPORTANT]
> Free services sleep after 15 minutes without visitors and have no disk, so the world model and uploads reset
> when the service restarts. To keep data, switch to a paid plan and add the disk shown in `render.yaml`.

### Public demo mode
With `VWM_MULTI_SESSION=true` (set in `render.yaml`), many people can use one server without getting in each other's way:

- **A private world model per visitor.** Each browser gets its own database and frames, tied to a random session cookie.
  Clearing or uploading only affects your own workspace.
- **Starts with a sample.** New visitors see an already-analysed office clip ([`samples/`](samples)), built into the image
  with `python -m api.sample`, so there's something to explore straight away.
- **Limits that keep a small server usable:** video length, uploads per hour, how many videos and cameras run at once,
  and how fast one camera may send frames. Idle workspaces are deleted after an hour, and the oldest idle one makes
  room when the server is full.

Locally this is off: there's a single world model in `data/`, as before.

### Docker
```bash
docker build -t vora .
docker run -p 8000:8000 -v vora-data:/var/data vora
```
The image is built in three stages: the web app, a throwaway stage that converts YOLOv8n, YOLOv8s and MobileNetV3 to ONNX
with PyTorch ([`tools/export_models.py`](tools/export_models.py)),
and a slim server with no PyTorch at all. Data lives in `/var/data`; the server runs as a non-root user and
listens on `$PORT` when the host sets it.

### Performance
Measured on CPU over the full flow (upload, live frames, exports, reset):

| | PyTorch path (local) | ONNX path (deployed) |
| :--- | ---: | ---: |
| Peak memory | ~750 MB | **~250 MB** |
| Live frame round trip | ~250 ms | **~65 ms** |
| Startup | ~6 s | **~2 s** |

Locally VORA still uses PyTorch: when no `.onnx` files are present, both models fall back to it.

**Why two YOLO models.** On the same 172 frames from two clips:

| | YOLOv8n (live camera) | YOLOv8s (uploaded videos) |
| :--- | ---: | ---: |
| Objects found | 568 | **789** |
| Monitors / chairs | 103 / 213 | **222 / 262** |
| Confidence on objects both find | 0.65 | **0.75** |
| Detection time per frame | **~120 ms** | ~320 ms |

YOLOv8s finds the white chairs and monitors that YOLOv8n misses, but it's almost three times slower: right for
videos, where accuracy matters and nobody waits frame by frame, and too slow for a live camera on a small server.

Both ONNX models give the same output as PyTorch (cosine similarity 1.000 on every test crop). On the sample clip,
MobileNetV3 fingerprints of the same object across frames average 0.97, and of different objects of the same class
at most 0.63, comfortably either side of the 0.70 matching threshold. A plain colour histogram, the fallback when
no model is available, scores different chairs up to 0.82 and could merge them.
Free hosts give only a fraction of a CPU, so expect the live demo to be slower than these numbers.

---

## REST API

Full interactive docs are at `/docs`. The main endpoints:

| | Endpoint | What it does |
| :--- | :--- | :--- |
| `POST` | `/api/video/upload` | Upload a video (multipart `file`, `?reset_db=true`) and analyse it in the background |
| `POST` | `/api/video/process-existing` | Analyse a video already on the server (`?filename=`) |
| `POST` | `/api/video/cancel` | Stop the running video job |
| `POST` | `/api/live/start` | Start a live session (`{"reset_db": false}`), returns `session_id` |
| `POST` | `/api/live/{session_id}/frame` | Analyse one JPEG frame (raw body), returns normalised boxes |
| `POST` | `/api/live/{session_id}/stop` | End the live session |
| `GET` | `/api/world/objects` | Tracked objects (filter by `status`, `room`, `class`) |
| `GET` | `/api/world/objects/{object_id}` | One object with its box, belief and history |
| `GET` | `/api/world/relationships` | Active spatial relationships |
| `GET` | `/api/world/snapshot` | The latest world state as JSON |
| `POST` | `/api/query/` | Ask a question: `{"question": "..."}` |
| `GET` | `/api/history/changes` | The change log across frame ranges |
| `GET` | `/api/frames/{frame_id}/image` | A frame's JPEG |
| `GET` | `/api/stream/events` | Server-Sent Events with live updates |
| `GET` | `/api/system/status` | What the server is doing: `idle`, a `video` job with progress, or a `live` session |
| `GET` | `/api/system/health` · `/stats` | Health check, pipeline metrics and object counts |
| `POST` | `/api/system/reset` | Clear the world model and saved frames |

## Configuration

Set these as environment variables or in `.env` (see [`.env.example`](.env.example)):

| Variable | Default | |
| :--- | :--- | :--- |
| `VWM_USE_VLM` | `false` | Use Ollama models. `false` runs on YOLO only |
| `VWM_API_HOST` / `VWM_API_PORT` | `127.0.0.1` / `8000` | Where the server listens |
| `VWM_MAX_UPLOAD_MB` | `1024` | Largest video upload accepted |
| `VWM_CORS_ORIGINS` | `*` | Allowed origins, comma separated |
| `VWM_DB_PATH` | `data/world.db` | SQLite database |
| `VWM_TARGET_FPS` | `2.0` | Frames analysed per second of video |
| `VWM_BBOX_IOU_THRESHOLD` | `0.40` | Overlap needed to treat two boxes as the same object |
| `VWM_LABEL_SIMILARITY_THRESHOLD` | `0.75` | Label similarity needed for a fuzzy match |
| `VWM_CONFIRMATION_BOOST` | `0.12` | Confidence gained when an object is seen again |
| `VWM_BELIEF_DECAY_RATE` | `0.20` | Confidence lost per frame an object isn't seen |
| `VWM_MIN_CONFIDENCE_FOR_UNCERTAIN` | `0.70` | Below this an object is uncertain |
| `VWM_MIN_CONFIDENCE_FOR_ABSENT` | `0.60` | Below this an object is absent |
| `VWM_VISION_MODEL` / `VWM_LLM_MODEL` | `moondream` / `gemma2:2b` | Ollama models, when enabled |
| `VWM_YOLO_ONNX` | `yolov8n.onnx` | ONNX model to use; falls back to PyTorch if missing |
| `VWM_YOLO_VIDEO_ONNX` | *(unset)* | A second, more accurate YOLO for uploaded videos (the image uses YOLOv8s); unset = same as live |
| `VWM_EMBEDDER_ONNX` | `mobilenet_v3_small.onnx` | Appearance model; falls back to PyTorch, then a colour histogram |
| `VWM_MULTI_SESSION` | `false` | Public demo mode: a private world model per browser |
| `VWM_MAX_SESSIONS` / `VWM_SESSION_IDLE_MINUTES` | `40` / `60` | Workspaces kept at once, and how long an idle one lives |
| `VWM_MAX_VIDEO_SECONDS` | `0` | Longest video accepted (0 = no limit) |
| `VWM_UPLOADS_PER_HOUR` / `VWM_NEW_SESSIONS_PER_HOUR` | `0` / `0` | Per-IP limits (0 = no limit) |
| `VWM_CLIENT_IP_HEADER` | empty (`cf-connecting-ip` on Render) | Proxy header holding the visitor's address for those limits. Only name one visitors can't forge; when empty, the connection's own address is used |
| `VWM_MAX_CONCURRENT_JOBS` / `VWM_MAX_LIVE_SESSIONS` | `0` / `0` | Videos and cameras running at once, across all visitors (0 = no limit) |

---

## Project structure

```
VORA/
├── app.py                  # Pipeline, CLI and server entry point
├── config.py               # Settings (VWM_* environment variables)
├── api/
│   ├── endpoints.py        # REST, SSE and the web app
│   ├── runtime.py          # One world model: video jobs and live sessions
│   ├── workspaces.py       # Per-visitor workspaces and limits (demo mode)
│   └── sample.py           # Builds the pre-analysed sample
├── vision/
│   ├── cv_detector.py      # YOLOv8: ONNX on OpenCV, or Ultralytics
│   ├── scene_understanding.py, spatial_3d.py   # Spatial relations
│   ├── embeddings.py       # Appearance fingerprints (MobileNetV3: ONNX or PyTorch)
│   └── detector.py, parser.py                  # Optional Ollama VLM
├── world_model/
│   ├── reconciler.py       # Identity matching and change detection
│   ├── kalman_tracker.py   # Motion prediction
│   ├── belief_manager.py   # Confidence and decay
│   ├── updater.py          # Atomic writes
│   ├── database.py         # SQLite schema and repositories
│   └── query_engine.py     # Questions in plain English
├── video/frame_reader.py   # Frame sampling
├── visualization/          # Object graph and confidence chart exports
├── frontend/               # React 19 + Vite + Tailwind web app
├── samples/                # Sample clip new demo visitors start with
├── tools/export_models.py  # Converts the models to ONNX (used by the Docker build)
├── tests/
├── Dockerfile, docker-entrypoint.sh, render.yaml
└── requirements.txt, requirements-server.txt
```

## License

VORA is released under the [MIT License](LICENSE): you can use, change and share it freely, as long as the copyright notice stays with it.

<div align="center">
<br/>
Built by <a href="https://github.com/BLESSEDSAMUELES">BLESSEDSAMUELES</a> · <a href="https://vora-9i32.onrender.com">Try the live demo</a>
</div>
