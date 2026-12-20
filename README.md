# VORA: Visual Observation & Reasoning Agent
### A Spatiotemporally Grounded, Self-Correcting Vision World Model

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF.svg)](https://github.com/ultralytics/ultralytics)
[![Ollama](https://img.shields.io/badge/Ollama-VLMs%20%26%20LLMs-white.svg)](https://ollama.com/)
[![React](https://img.shields.io/badge/React-18-61DAFB.svg)](https://react.dev/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.31%2B-FF4B4B.svg)](https://streamlit.io/)
[![SQLite WAL](https://img.shields.io/badge/Storage-SQLite%20WAL-003B57.svg)](https://sqlite.org/)

---

## 🌟 Executive Overview

**VORA (Visual Observation & Reasoning Agent)** is an autonomous **Vision World Model** engineered to bridge the gap between raw video perception and high-level cognitive reasoning. 

Traditional computer vision pipelines treat video as isolated sequences of static images—running object detectors frame-by-frame, discarding temporal context, and suffering from transient flickers, duplicate entities, and hallucinations. 

**VORA treats perception as continuous evidence collection.** It builds and maintains an evolving **4D Spatiotemporal Knowledge Graph** (Space + Time) of the physical world. VORA tracks object persistence across time, resolves spatial topology (e.g., *on*, *near*, *inside*), balances epistemic belief states through probabilistic confirmation and decay, and synthesizes natural language answers to complex temporal questions.

```
       Traditional Object Detector                   VORA Vision World Model
┌──────────────────────────────────────┐     ┌──────────────────────────────────────┐
│  Frame 1: [Laptop 0.9]               │     │  World State: Object #42 (Laptop)    │
│  Frame 2: [Laptop 0.88, Desk 0.95]   │ vs. │  • Trajectory: On Desk [F1-F12]      │
│  Frame 3: [No detections (flicker)]  │     │  • Movement: Relocated to Chair [F13]│
│  Frame 4: [Laptop 0.85] (New ID!)    │     │  • Belief: 0.98 (Confirmed across 12F)│
│  Result: 3 separate detections       │     │  • Queryable: "Where was the laptop?"│
└──────────────────────────────────────┘     └──────────────────────────────────────┘
```

---

## 🚀 Key Capabilities

- 👁️ **Dual-Perception Subsystem**: Blends high-speed, pixel-accurate bounding box detections (**YOLOv8n**) with rich semantic context and room categorization from Vision-Language Models (**Moondream2 / LLaVA 7B**).
- 🧠 **3-Tier Identity Reconciliation Engine**: Resolves object identity over time using a cascaded matching strategy: *Exact Position $\rightarrow$ Spatial Intersection over Union (IoU) $\rightarrow$ RapidFuzz Token Distance*.
- 📉 **Epistemic Belief Dynamics**: Maintains mathematically sound belief confidences for every object. Confirmations reinforce confidence, contradictions trigger penalties, and unseen entities undergo temporal decay before graceful eviction.
- 📐 **Spatial Relationship Topology**: Computes geometric relations (*on, above, below, left_of, right_of, contains, near*) dynamically to form an interconnected scene graph.
- 🕒 **Immutable Temporal Change Log**: Append-only transaction logging records every appearance, spatial shift, attribute change, and disappearance.
- 💬 **Temporal Natural Language Reasoning**: Answers complex multi-frame queries (*"Where is the laptop?", "What changed since frame 5?", "Which objects disappeared?"*) with human-readable temporal explanations.
- 🖥️ **Multi-Interface Ecosystem**:
  - **Modern React + Vite Web Console**: Dark-mode glassmorphism dashboard with synchronized video playback, live bounding boxes, graph inspector, and JSON tree.
  - **Streamlit Analytics Studio**: Interactive NetworkX knowledge graphs and metric charts.
  - **FastAPI REST & SSE Server**: Complete OpenAPI endpoints with real-time Server-Sent Events.
  - **CLI Pipeline**: Fast batch processing and interactive terminal querying.

---

## 🏗️ System Architecture & Workflow

### High-Level End-to-End Pipeline

```mermaid
flowchart TD
    subgraph INGESTION ["1. Video Ingestion & Sampling"]
        V[Video File / Stream] --> FR[FrameReader<br/>Adaptive FPS & Scaling]
        FR --> FD[(Extracted Frames<br/>data/frames/)]
    end

    subgraph PERCEPTION ["2. Dual-Engine Perception Subsystem"]
        FD --> YOLO[YOLOv8 CV Detector<br/>Bounding Boxes & COCO Classes]
        FD --> VLM[Vision-Language Model<br/>Moondream2 / LLaVA 7B]
        YOLO --> SP[SceneParser & Normalizer]
        VLM --> SP
        SP --> SF[Typed SceneFrame]
    end

    subgraph REASONING ["3. Spatial & Semantic Reasoning"]
        SF --> SU[SceneUnderstanding Engine<br/>2D Spatial Topology & Room Heuristics]
        SU --> ES[EnrichedScene Graph]
    end

    subgraph BRAIN ["4. State Reconciliation Engine (The Brain)"]
        ES --> SRE[StateReconciliationEngine]
        DB_READ[(SQLite World DB<br/>WAL Mode)] -->|Active Entities| SRE
        SRE -->|Tier 1: Location Match<br/>Tier 2: IoU >= 0.40<br/>Tier 3: RapidFuzz >= 0.75| DELTA[ReconciliationDelta]
    end

    subgraph BELIEF ["5. Epistemic Belief Manager"]
        DELTA --> BM[BeliefManager<br/>Confidence Scoring & Decay Engine]
        BM --> BU[BeliefUpdates & State Transitions]
    end

    subgraph STORAGE ["6. Atomic State Persistence"]
        DELTA --> WMU[WorldModelUpdater]
        BU --> WMU
        WMU -->|ACID Transaction| DB_WRITE[(SQLite Repository Layer<br/>9 Relational Tables)]
    end

    subgraph INTERFACES ["7. Access & Presentation Layer"]
        DB_WRITE --> QE[QueryEngine<br/>Gemma 2 LLM + Intent Router]
        DB_WRITE --> API[FastAPI Server & SSE Stream]
        API --> REACT[React 18 + Vite Web App]
        DB_WRITE --> DASH[Streamlit Analytics Studio]
        QE --> CLI[CLI Terminal Query Console]
    end

    style INGESTION fill:#1e293b,stroke:#3b82f6,stroke-width:2px,color:#fff
    style PERCEPTION fill:#1e293b,stroke:#10b981,stroke-width:2px,color:#fff
    style REASONING fill:#1e293b,stroke:#8b5cf6,stroke-width:2px,color:#fff
    style BRAIN fill:#1e293b,stroke:#f59e0b,stroke-width:2px,color:#fff
    style BELIEF fill:#1e293b,stroke:#ec4899,stroke-width:2px,color:#fff
    style STORAGE fill:#1e293b,stroke:#06b6d4,stroke-width:2px,color:#fff
    style INTERFACES fill:#1e293b,stroke:#6366f1,stroke-width:2px,color:#fff
```

---

## 🔬 Core Pipeline Components

### 1. Video Ingestion & Temporal Sampling (`video/frame_reader.py`)
- Extracts frames at a controlled sample rate (default `2.0 FPS`), decoupled from the camera's native framerate.
- **Auto Short-Video Detection**: Automatically detects clips shorter than 5 seconds and switches to full-framerate processing to avoid missing transient events.
- Normalizes and resizes frames (e.g., $640 \times 480$) for optimal neural inference speed while caching frame images for client playback and debugging.

### 2. Dual-Engine Perception Pipeline (`vision/`)
- **Spatial Geometry Detector (`vision/cv_detector.py`)**: Runs YOLOv8n to yield pixel-accurate bounding boxes $[x_1, y_1, x_2, y_2]$, normalized coordinates, class labels, and spatial quadrant hints (`top-left`, `middle-center`, etc.).
- **Semantic Scene Understanding (`vision/detector.py`)**: Leverages local Ollama VLMs (Moondream2 / LLaVA 7B) to classify room contexts, scene ambiance, and global visual descriptors.
- **Scene Parser (`vision/parser.py`)**: Merges CV detections with VLM context into a typed, structured `SceneFrame` schema with robust error fallbacks.

### 3. Spatial Topology Engine (`vision/scene_understanding.py`)
- Analyzes spatial relationships between all pairs of bounding boxes in 2D space:
  - **`on` / `above`**: Object bounding box is vertically resting atop another with horizontal overlap.
  - **`inside` / `contains`**: Bounding box containment checking.
  - **`left_of` / `right_of` / `near`**: Relative centroid coordinate analysis and Euclidean proximity thresholding.
- Generates an interconnected `EnrichedScene` graph with semantic room labeling.

### 4. State Reconciliation Engine (`world_model/reconciler.py`)
The cognitive brain of VORA. Given an incoming `EnrichedScene`, it determines what changed relative to the persisted world model without mutating the database directly:

```mermaid
graph LR
    D[Incoming Detection] --> T1{1. Exact Match?<br/>Class + Location}
    T1 -- Yes --> Match[Matched World Object]
    T1 -- No --> T2{2. Spatial IoU?<br/>Overlap >= 0.40}
    T2 -- Yes --> Match
    T2 -- No --> T3{3. Label Fuzzy Sim?<br/>RapidFuzz >= 0.75}
    T3 -- Yes --> Match
    T3 -- No --> New[New Object Discovered]
```

- Outputs a typed `ReconciliationDelta` containing:
  - `new_objects`: Newly observed entities.
  - `confirmed_objects`: Existing objects re-observed in consistent states.
  - `moved_objects`: Known objects that shifted spatial coordinates/quadrants.
  - `attribute_changes`: Alterations in color, posture, or state.
  - `disappeared_objects`: Previously known objects not visible in the current frame.
  - `relationship_changes`: Formed or dissolved spatial relations.

### 5. Epistemic Belief Manager (`world_model/belief_manager.py`)
Implements probabilistic confidence tracking to prevent false positives and eliminate hallucinations:

$$\text{Initial Observation: } C_0 = C_{\text{raw}} \times 0.95$$

$$\text{Confirmation (Seen Again): } C_{t+1} = \min(0.99, C_t + 0.12)$$

$$\text{Contradiction / Relocation: } C_{t+1} = \max(0.10, C_t - 0.10)$$

$$\text{Temporal Absence Decay: } C_{t+1} = C_t \times (1 - 0.20)$$

- **State Transition Matrix**:
  - $C \ge 0.70$: Object status is `present` (Active & confirmed).
  - $0.60 \le C < 0.70$: Object status degrades to `uncertain`.
  - $C < 0.60$: Object status transitions to `absent` (Evicted from active graph).
- **Post-Processing Purge**: Automatically cleanses single-frame noise and low-confidence visual artifacts at the end of video execution.

### 6. Relational Knowledge Graph Schema (`world_model/database.py`)
Persistent storage implemented over **SQLite with Write-Ahead Logging (WAL)** enabled for simultaneous read/write concurrency across 9 relational tables:

```
┌─────────────────┐       ┌─────────────────┐       ┌─────────────────┐
│      rooms      │◄──────┤     objects     │◄──────┤     beliefs     │
│─────────────────│       │─────────────────│       │─────────────────│
│ room_id (PK)    │       │ object_id (PK)  │       │ belief_id (PK)  │
│ name            │       │ class, label    │       │ object_id (FK)  │
│ type            │       │ room_id (FK)    │       │ conf, confirms  │
│ confidence      │       │ bbox_x1..y2     │       │ contradicts     │
│ first/last_seen │       │ confidence      │       │ decay_rate      │
└─────────────────┘       │ status          │       └─────────────────┘
                          │ first/last_seen │
                          └────────┬────────┘
                                   │
         ┌─────────────────────────┼─────────────────────────┐
         │                         │                         │
         ▼                         ▼                         ▼
┌─────────────────┐       ┌─────────────────┐       ┌─────────────────┐
│  relationships  │       │   attributes    │       │  observations   │
│─────────────────│       │─────────────────│       │─────────────────│
│ rel_id (PK)     │       │ attr_id (PK)    │       │ obs_id (PK)     │
│ subject_id (FK) │       │ object_id (FK)  │       │ frame_id (FK)   │
│ predicate       │       │ key, value      │       │ object_id (FK)  │
│ object_id (FK)  │       │ confidence      │       │ bbox, class     │
└─────────────────┘       └─────────────────┘       └─────────────────┘
         ▲                         ▲                         ▲
         │                         │                         │
         └─────────────────────────┼─────────────────────────┘
                                   │
┌─────────────────┐       ┌────────┴────────┐       ┌─────────────────┐
│     frames      │◄──────┤     history     │       │   world_state   │
│─────────────────│       │─────────────────│       │─────────────────│
│ frame_id (PK)   │       │ history_id (PK) │       │ snapshot_id(PK) │
│ timestamp_s     │       │ frame_id (FK)   │       │ frame_id (FK)   │
│ room_id (FK)    │       │ object_id (FK)  │       │ snapshot_json   │
│ object_count    │       │ change_type     │       │ created_at      │
│ processing_ms   │       │ old/new_value   │       └─────────────────┘
└─────────────────┘       └─────────────────┘
```

---

## 💬 Natural Language Reasoning & Query Engine

The Query Engine (`world_model/query_engine.py`) translates unstructured natural language inquiries into structured spatiotemporal database queries. It uses a **Gemma 2 2B** LLM classifier with deterministic regex fallback covering 11 intent classes:

| Query Intent | Example Natural Language Query | Output Formulation |
| :--- | :--- | :--- |
| `LOCATE_OBJECT` | *"Where is the laptop?"* | Exact room, spatial coordinates, and parent object relationship. |
| `LIST_CLASS` | *"List all chairs in the room"* | Set of detected chairs, their states, and confidence metrics. |
| `COUNT_CLASS` | *"How many people are visible?"* | Discrete entity count with confidence-weighted verification. |
| `TEMPORAL_DIFF` | *"What changed since frame 5?"* | Structured diff of arrivals, departures, and relocated objects. |
| `WORLD_DUMP` | *"Show the full world model"* | Complete JSON snapshot of all active entities and relations. |
| `STATUS_FILTER` | *"Which objects disappeared?"* | Objects that degraded to `absent` along with their departure frame. |
| `OBJECT_HISTORY`| *"What happened to the water bottle?"* | Chronological narrative across frame ranges ($F_1 \rightarrow F_8$). |
| `ROOM_FILTER` | *"Show everything in the office"* | Spatial partition of objects located within a target room. |
| `CLASS_FILTER` | *"Find all electronic devices"* | Semantic category expansion (e.g. laptop, monitor, keyboard, mouse). |
| `LOCATION_FILTER`| *"List all items on the desk"* | Relational lookup for objects with predicate `on(Desk)`. |
| `CONFIDENCE` | *"What are the most uncertain objects?"* | Ranked listing of objects with low confirmation counts or decay. |

---

## 💻 User Interfaces & Visualizations

### 1. Web app (`frontend/`)
A React + Vite app, served by the API server in production:
- **Upload a video** (drag and drop, or pick one already on the server) and watch it being analysed frame by frame, with progress and a Stop button.
- **Live camera**: analyse your webcam in real time (1, 2 or 4 frames a second). Boxes are drawn on the live picture, and every frame feeds the same world model.
- **Frame player**: step or play through analysed frames with detection boxes; the scrubber marks frames where something appeared, moved or left.
- **Objects**: what is in view now and what left, with confidence, position, relations to other objects and each object's history. Selecting one highlights it on the frame.
- **Ask**: natural-language questions about the scene ("Where is the laptop?", "What disappeared?").
- **Clear** the world model to start over, and **export** the object map or confidence chart.

### 2. Streamlit Analytics Studio (`dashboard/dashboard.py`)
- Real-time NetworkX relationship graph rendering.
- Tabular inspection of all 9 database tables.
- System throughput statistics (FPS, latency per frame, DB transaction time).

### 3. FastAPI REST & SSE Backend (`api/endpoints.py`)
- Auto-generated Swagger documentation at `http://localhost:8000/docs`.
- Real-time Server-Sent Events (SSE) stream at `/api/stream/events`.

---

## 📂 Project Structure

```
Vision World Model/
├── app.py                      # Master pipeline entrypoint & CLI interface
├── config.py                   # Pydantic BaseSettings environment configuration
├── requirements.txt            # Python dependencies
├── .env.example                # Sample environment variables
├── yolov8n.pt                  # YOLOv8 nano model weights
│
├── video/
│   └── frame_reader.py         # OpenCV video frame extractor (adaptive FPS)
│
├── vision/
│   ├── cv_detector.py          # YOLOv8 object detector (bounding boxes & COCO classes)
│   ├── detector.py             # Ollama VLM wrapper (Moondream2 / LLaVA 7B)
│   ├── parser.py               # Robust VLM & CV text parser → typed SceneFrame
│   └── scene_understanding.py  # Spatial reasoning, 2D geometry & room context
│
├── world_model/
│   ├── database.py             # SQLite WAL 9-table schema & Repository pattern
│   ├── reconciler.py           # State Reconciliation Engine (3-tier object matching)
│   ├── belief_manager.py       # Epistemic confidence scoring & temporal decay
│   ├── updater.py              # Atomic database transaction writer
│   └── query_engine.py         # Natural language intent parser & response synthesizer
│
├── models/                     # Pydantic schemas
│   ├── object.py               # BoundingBox, DetectedObject, WorldObject
│   ├── observation.py          # SceneFrame, EnrichedScene
│   ├── relationship.py         # Relationship, SpatialRelationship
│   ├── room.py                 # Room entity
│   ├── belief.py               # Belief, BeliefUpdate
│   └── world_state.py          # ReconciliationDelta, HistoryEntry, QueryResult
│
├── api/
│   └── endpoints.py            # FastAPI REST & SSE live stream routers
│
├── dashboard/
│   └── dashboard.py            # Streamlit live analytics studio
│
├── frontend/                   # React 18 + Vite Web App
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── App.jsx             # 12-panel grid layout
│       ├── components/         # VideoStream, WorldGraph, QueryPanel, Timeline
│       └── hooks/              # useWorldModel (SSE), useFramePlayback
│
├── data/
│   ├── videos/                 # Input video directory
│   ├── frames/                 # Extracted frame image cache
│   └── world.db                # SQLite persistent world model database
│
└── tests/
    ├── test_reconciler.py      # Reconciliation engine unit tests
    ├── test_belief_manager.py  # Belief scoring unit tests
    └── generate_sample_video.py# Synthetic test video generator
```

---

## ⚡ Installation & Quick Start

### 1. Prerequisites
- **Python**: `3.11` or higher
- **Node.js**: `18+` (to build the web app)
- **Ollama**: optional. VORA runs on YOLO only by default; see below to turn on the vision-language models.

### 2. Set up Python
```bash
python -m venv venv
# Windows:
.\venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Build the web app
```bash
cd frontend
npm install
npm run build
cd ..
```

### 4. Run it
```bash
python app.py --api
```
Open **http://localhost:8000**. One process serves the web app, the API (`/api/...`) and the API docs (`/docs`).
YOLOv8 weights (`yolov8n.pt`) download on first start.

To use it from other devices on your network, set `VWM_API_HOST=0.0.0.0`. Browsers only allow camera access
on `https://` or `localhost`, so for live camera from another device put VORA behind an HTTPS reverse proxy.

### Run with Docker
```bash
docker build -t vora .
docker run -p 8000:8000 -v vora-data:/var/data vora
```
The image builds the web app, installs CPU-only PyTorch and downloads the YOLO weights at build time.
Data (database, frames, uploaded videos) lives in `/var/data`; mount a volume there to keep it.

### Deploy for free: Hugging Face Spaces
A free CPU Space (2 vCPU, 16 GB memory) runs the Docker image with HTTPS, so the live camera works.
```bash
hf auth login                      # once, with a token that has write access
sh deploy/huggingface/deploy.sh    # creates <your-username>/vora and uploads the last commit
```
Set `PRIVATE=1` to make the Space private, or `SPACE=<user>/<name>` to choose its name.
The first build takes about 10 minutes; follow it on the Space page.

Free Spaces have no persistent storage: uploaded videos and the world model are cleared when the Space
restarts (after a redeploy, or after it sleeps from about two days without visitors).

### Deploy to Render (paid)
`render.yaml` is a Render Blueprint: a Docker web service on the **Standard** plan with a 5 GB disk at
`/var/data`, so data survives restarts. In the Render dashboard choose **New > Blueprint** and connect this
repository. Render's free plan won't work: it has 512 MB of memory, and the server peaks around 750 MB.

### Optional: vision-language models via Ollama
Set `VWM_USE_VLM=true` in `.env`, make sure Ollama is running, then pull the models:
```bash
ollama pull moondream     # scene / room descriptions
ollama pull gemma2:2b     # fallback for questions the built-in patterns don't cover
```

---

## 📖 Complete Usage Guide

### 1. Process a Video & Construct World Model
```bash
# Process a video file (automatically extracts frames and builds knowledge graph)
python app.py --video data/videos/office_scene.mp4

# For short or fast-moving test clips, process every single frame
python app.py --video data/videos/test_clip.mp4 --every-frame

# Reset existing world model database before processing
python app.py --video data/videos/office_scene.mp4 --reset-db
```

### 2. Query the World Model via CLI
```bash
# Locate an object
python app.py --query "Where is the laptop?"

# Temporal change detection
python app.py --query "What changed since frame 3?"

# Category filtering
python app.py --query "Find all electronic devices"

# Temporal tracking
python app.py --query "What happened to the water bottle?"
```

### 3. Run the web app and API
```bash
python app.py --api
# Web app: http://localhost:8000   API docs: http://localhost:8000/docs
```

### 4. Develop the web app (hot reload)
Keep the API running, then in a separate terminal:
```bash
cd frontend
npm run dev
# http://localhost:5173 (proxies /api to port 8000)
```

### 5. Launch the Streamlit Analytics Studio
In a separate terminal:
```bash
streamlit run dashboard/dashboard.py
# Studio available at: http://localhost:8501
```

### 6. Run Test Suite
```bash
pytest tests/ -v
```

---

## 📡 REST API Reference

| HTTP Method | Endpoint Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/world/objects` | List all tracked objects with filter options (`status`, `room`, `class`) |
| `GET` | `/api/world/objects/{id}` | Get detailed record, bbox, and belief state for a specific object |
| `GET` | `/api/world/relationships` | Retrieve active spatial relationships in the scene graph |
| `GET` | `/api/world/snapshot` | Complete JSON snapshot of the latest world state |
| `GET` | `/api/world/model-json` | Formatted export of rooms, entities, and active topology |
| `POST`| `/api/query/` | Execute natural language query (`{"question": "..."}`) |
| `GET` | `/api/query/locate/{class}` | Direct query to locate all instances of a class |
| `GET` | `/api/history/changes` | Temporal change log entries across frame ranges |
| `GET` | `/api/frames/{id}/image` | Serve raw JPEG image for a given frame ID |
| `GET` | `/api/stream/events` | Server-Sent Events (SSE) stream broadcasting real-time updates |
| `GET` | `/api/system/health` | System health check and model availability |
| `GET` | `/api/system/status` | What the server is doing: `idle`, a `video` job (with progress) or a `live` session |
| `POST`| `/api/system/reset` | Clear the world model and saved frames |
| `POST`| `/api/video/upload` | Upload a video (multipart `file`, `?reset_db=true`) and analyse it in the background |
| `POST`| `/api/video/process-existing` | Analyse a video already in the videos folder (`?filename=`) |
| `POST`| `/api/video/cancel` | Stop the running video job |
| `POST`| `/api/live/start` | Start a live camera session (`{"reset_db": false}`), returns `session_id` |
| `POST`| `/api/live/{session_id}/frame` | Analyse one JPEG frame (raw body); returns detections with normalised boxes |
| `POST`| `/api/live/{session_id}/stop` | End the live session |
| `GET` | `/api/system/stats` | Pipeline processing metrics and object counts |

---

## ⚙️ Configuration Reference

Configuration can be set via environment variables or a `.env` file:

| Variable Name | Default | Description |
| :--- | :--- | :--- |
| `VWM_USE_VLM` | `false` | Use Ollama vision/language models. `false` = YOLO only, no Ollama needed |
| `VWM_VISION_MODEL` | `moondream` | Primary Ollama Vision LLM (`moondream`, `llava`) |
| `VWM_LLM_MODEL` | `gemma2:2b` | Query intent classification model |
| `VWM_OLLAMA_HOST` | `http://localhost:11434` | Ollama service endpoint |
| `VWM_DB_PATH` | `data/world.db` | Path to persistent SQLite database |
| `VWM_TARGET_FPS` | `2.0` | Target frame extraction rate |
| `VWM_BBOX_IOU_THRESHOLD` | `0.40` | IoU threshold for object identity matching |
| `VWM_LABEL_SIM_THRESHOLD` | `0.75` | Fuzzy label similarity threshold (RapidFuzz) |
| `VWM_INITIAL_CONFIDENCE_SCALE` | `0.95` | Initial confidence factor for first detections |
| `VWM_CONFIRMATION_BOOST` | `0.12` | Confidence increase per confirmed frame |
| `VWM_BELIEF_DECAY_RATE` | `0.20` | Confidence decay per unseen frame |
| `VWM_MIN_CONFIDENCE_FOR_UNCERTAIN` | `0.70` | Confidence threshold below which object is uncertain |
| `VWM_MIN_CONFIDENCE_FOR_ABSENT` | `0.60` | Confidence threshold below which object is evicted |
| `VWM_API_HOST` | `127.0.0.1` | Address to listen on (`0.0.0.0` for your network) |
| `VWM_API_PORT` | `8000` | Server port |
| `VWM_CORS_ORIGINS` | `*` | Allowed origins, comma separated (only needed if the UI is hosted elsewhere) |
| `VWM_MAX_UPLOAD_MB` | `1024` | Largest video upload accepted |

---

## 🛡️ License

This project is licensed under the [MIT License](LICENSE).
