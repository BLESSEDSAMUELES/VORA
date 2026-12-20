# VORA — production image: builds the web app, then serves it and the API from one process.

# ---- 1. Web app ----------------------------------------------------------------
FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ---- 2. Server -----------------------------------------------------------------
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TORCH_HOME=/app/.cache/torch \
    MPLCONFIGDIR=/tmp/matplotlib \
    YOLO_CONFIG_DIR=/tmp/ultralytics

# OpenCV runtime libraries
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only PyTorch (the default wheels bundle CUDA and are several GB larger)
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision

COPY requirements-server.txt .
RUN pip install -r requirements-server.txt

COPY . .
COPY --from=web /web/dist ./frontend/dist

# Download model weights now so a fresh instance starts without fetching anything.
RUN python -c "from vision.cv_detector import CVDetector; from vision.embeddings import AppearanceEmbedder; \
assert CVDetector().is_available(), 'YOLO failed to load'; AppearanceEmbedder()" \
 && test -f yolov8n.pt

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
    VWM_VIDEOS_DIR=/var/data/videos

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/api/system/health', timeout=4)"

# Starts as root only to fix the data disk's ownership, then runs as "vora".
# Render (and most hosts) pass the port in $PORT.
ENTRYPOINT ["./docker-entrypoint.sh"]
