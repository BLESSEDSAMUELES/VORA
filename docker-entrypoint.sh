#!/bin/sh
# Start VORA. A mounted disk (e.g. Render's) is often owned by root, so fix the
# data folder's ownership first, then run the server as the unprivileged user.
set -e

DATA_DIR="${VORA_DATA_DIR:-/var/data}"
mkdir -p "$DATA_DIR"
if [ "$(id -u)" = "0" ]; then
  chown -R vora:vora "$DATA_DIR" 2>/dev/null || true
  export VWM_API_PORT="${PORT:-8000}"
  exec setpriv --reuid=vora --regid=vora --init-groups python app.py --api
fi

export VWM_API_PORT="${PORT:-8000}"
exec python app.py --api
