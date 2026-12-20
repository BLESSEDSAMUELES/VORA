#!/bin/sh
# Deploy VORA to a Hugging Face Space (free CPU, Docker).
#
#   hf auth login                      # once, with a token that has write access
#   sh deploy/huggingface/deploy.sh    # creates the Space if needed, then uploads
#
# Deploys the last commit (not uncommitted changes), so commit first.
# Options (environment variables):
#   SPACE=<user>/<name>   default: <your username>/vora
#   PRIVATE=1             create the Space as private (only you can open it)
set -e
cd "$(dirname "$0")/../.."

USER_NAME=$(hf auth whoami -q 2>/dev/null | head -1)
case "$USER_NAME" in ""|*"Not logged in"*) echo "Not logged in. Run: hf auth login"; exit 1;; esac
SPACE="${SPACE:-$USER_NAME/vora}"

STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT

# Committed files only, minus what the Docker image doesn't need.
git archive HEAD | tar -x -C "$STAGE"
rm -rf "$STAGE/tests" "$STAGE/dashboard" "$STAGE/deploy" "$STAGE/data" "$STAGE"/scratch_*.py \
       "$STAGE"/check_*.py "$STAGE/fix_db.py" "$STAGE/export_json.py" "$STAGE/render.yaml"
# The Space's README holds its settings (Docker SDK, port).
cp deploy/huggingface/README.md "$STAGE/README.md"

if [ "${PRIVATE:-0}" = "1" ]; then VIS="--private"; else VIS="--public"; fi
hf repos create "$SPACE" --repo-type space --space-sdk docker $VIS --exist-ok

# One commit: replace everything in the Space with the staged files.
hf upload "$SPACE" "$STAGE" . --repo-type space --delete "*" \
  --commit-message "Deploy VORA $(git rev-parse --short HEAD)"

echo
echo "Deployed. Build logs and the app: https://huggingface.co/spaces/$SPACE"
