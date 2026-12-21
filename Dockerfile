# VORA — production image: builds the web app, then serves it and the API from one process.

# ---- 1. Web app ----------------------------------------------------------------
FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ---- 2. Model export -------------------------------------------------------------
# PyTorch is needed only to convert the models to ONNX; it never reaches the final image.
FROM python:3.12-slim AS model
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 YOLO_CONFIG_DIR=/tmp/ultralytics
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
 && pip install ultralytics onnx
WORKDIR /model
COPY tools/export_models.py .
RUN python export_models.py /model \
 && test -f yolov8n.onnx && test -f yolov8s.onnx && test -f mobilenet_v3_small.onnx

# ---- 3. Server -----------------------------------------------------------------
# YOLO runs on OpenCV's DNN module: no PyTorch, so the server fits in 512 MB.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    VWM_YOLO_ONNX=/app/yolov8n.onnx \
    VWM_YOLO_VIDEO_ONNX=/app/yolov8s.onnx \
    VWM_EMBEDDER_ONNX=/app/mobilenet_v3_small.onnx

# OpenCV runtime libraries
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-server.txt .
RUN pip install -r requirements-server.txt

COPY . .
COPY --from=web /web/dist ./frontend/dist
COPY --from=model /model/yolov8n.onnx /model/yolov8s.onnx /model/mobilenet_v3_small.onnx ./

# Fail the build if any ONNX model fails to load.
RUN python -c "from vision.cv_detector import CVDetector; d = CVDetector(); \
assert d.backend == 'onnx', 'YOLO ONNX model failed to load'; \
from api.runtime import SharedModels; m = SharedModels(); m.get(); \
assert m.describe() == {'live': 'yolov8n', 'video': 'yolov8s'}, m.describe(); \
from vision.embeddings import AppearanceEmbedder; \
assert AppearanceEmbedder().backend == 'onnx', 'Embedder ONNX model failed to load'"

# Pre-analyse the sample clip; in demo mode every new visitor starts from a copy.
RUN python -m api.sample samples/office_scene.mp4 /app/sample \
 && test -f /app/sample/world.db

RUN useradd --create-home --uid 1000 vora \
 && mkdir -p /var/data \
 && chown -R vora:vora /app /var/data \
 && sed -i 's/\r$//' docker-entrypoint.sh \
 && chmod +x docker-entrypoint.sh

# Data lives on /var/data so a mounted disk keeps it across deploys.
ENV VWM_API_HOST=0.0.0.0 \
    VWM_USE_VLM=false \
    VWM_DB_PATH=/var/data/world.db \
    VWM_FRAMES_DIR=/var/data/frames \
    VWM_VIDEOS_DIR=/var/data/videos \
    VWM_SESSIONS_DIR=/var/data/sessions \
    VWM_SAMPLE_DIR=/app/sample

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/api/system/health', timeout=4)"

# Starts as root only to fix the data disk's ownership, then runs as "vora".
# Render (and most hosts) pass the port in $PORT.
ENTRYPOINT ["./docker-entrypoint.sh"]
