"""
api/sample.py — Build the pre-analysed sample that new demo workspaces start from.

    python -m api.sample samples/office_scene.mp4 data/sample

Runs the normal pipeline on the video into <out>/world.db and <out>/frames/.
The Docker image builds it at build time so the server starts instantly.
"""

from __future__ import annotations

import logging
import shutil
import sys
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


def copy_database(src: Path, dst: Path) -> None:
    """Consistent copy of a (possibly WAL-mode) SQLite DB into one plain file."""
    import sqlite3
    source = sqlite3.connect(str(src))
    target = sqlite3.connect(str(dst))
    try:
        source.backup(target)
        target.execute("PRAGMA journal_mode=DELETE")
        target.commit()
    finally:
        target.close()
        source.close()


def build_sample(video: Path, out_dir: Path, config: Any = None, models: Any = None) -> Path:
    from app import WorldModelPipeline
    from api.runtime import SharedModels
    from config import get_config

    config = config or get_config()
    models = models or SharedModels()
    tmp = out_dir.with_name(out_dir.name + ".building")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)

    cfg = config.model_copy(update={
        "db_path":    tmp / "world.db",
        "frames_dir": tmp / "frames",
        "videos_dir": tmp / "videos",
    })
    cv_detector, embedder = models.get()
    pipeline = WorldModelPipeline(cv_detector=cv_detector, embedder=embedder, config=cfg)
    summary = pipeline.process_video(video, skip_vlm_check=True, detector=models.get_video_detector())

    # Copy into a fresh, self-contained DB file (no -wal/-shm beside it).
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    copy_database(cfg.db_path, out_dir / "world.db")
    shutil.copytree(tmp / "frames", out_dir / "frames")
    shutil.rmtree(tmp, ignore_errors=True)
    logger.info("Sample built in %s: %s frames", out_dir, summary.get("frames_processed"))
    return out_dir


def main(argv: Optional[list] = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 2:
        print("usage: python -m api.sample <video> <out_dir>")
        return 2
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    out = build_sample(Path(args[0]), Path(args[1]))
    print(f"Sample ready: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
