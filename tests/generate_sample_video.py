"""
tests/generate_sample_video.py — Synthesized Office Scene Video Generator

WHY THIS EXISTS:
    A real video is needed to demonstrate the world model pipeline.
    This script generates a 30-second synthetic office scene video where:

    - Objects appear, move, and disappear over time
    - Designed to trigger all reconciliation cases:
      * New objects (created)
      * Stable objects (confirmed, confidence grows)
      * Moved objects (contradiction handling)
      * Disappeared objects (belief decay)
      * Reappearing objects (confirmation recovery)

    Output: data/videos/office_scene.mp4 (30 seconds, 30 FPS)
    Processing: pipeline will extract 30 frames (1 per second)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Scene Configuration
# ---------------------------------------------------------------------------

WIDTH, HEIGHT = 640, 480
FPS           = 30
DURATION_S    = 30
OUTPUT_PATH   = Path("data/videos/office_scene.mp4")


# Scene objects — each has a position timeline
# Format: { name: str, color: BGR, size: (w,h), positions: [(t_start, t_end, x, y)] }
SCENE_OBJECTS = [
    {
        "name": "Desk",
        "color": (80, 60, 40),
        "size": (400, 20),
        "positions": [(0, 30, 120, 300)],  # always present, static
        "type": "furniture",
    },
    {
        "name": "Laptop",
        "color": (180, 180, 190),
        "size": (120, 80),
        "positions": [(0, 30, 150, 210)],  # always on desk
        "type": "electronic",
        "label": "Laptop (on Desk)",
    },
    {
        "name": "Bottle",
        "color": (40, 160, 210),
        "size": (30, 70),
        "positions": [
            (0, 10, 300, 220),   # starts on desk (frames 0-10)
            (10, 20, 400, 100),  # moves to shelf (frames 10-20)
            (20, 30, 300, 220),  # returns to desk (frames 20-30)
        ],
        "type": "object",
        "label": "Bottle",
    },
    {
        "name": "Chair",
        "color": (100, 80, 60),
        "size": (80, 100),
        "positions": [(0, 30, 450, 250)],
        "type": "furniture",
    },
    {
        "name": "Person",
        "color": (210, 180, 140),
        "size": (60, 160),
        "positions": [
            (5, 15, 200, 100),   # appears (frames 5-15)
            (20, 25, 350, 100),  # reappears at different position (20-25)
        ],
        "type": "person",
        "label": "Person",
    },
    {
        "name": "Coffee Mug",
        "color": (50, 70, 200),
        "size": (35, 45),
        "positions": [(8, 30, 250, 250)],  # appears after 8s
        "type": "object",
    },
    {
        "name": "Shelf",
        "color": (100, 80, 50),
        "size": (200, 15),
        "positions": [(0, 30, 380, 100)],
        "type": "furniture",
    },
    {
        "name": "Monitor",
        "color": (40, 40, 50),
        "size": (140, 90),
        "positions": [(0, 30, 190, 130)],
        "type": "electronic",
        "label": "Monitor (on Desk)",
    },
    {
        "name": "Book",
        "color": (60, 120, 200),
        "size": (50, 70),
        "positions": [
            (0, 12, 340, 230),   # on desk initially
            (12, 30, 390, 55),   # moved to shelf
        ],
        "type": "object",
    },
    {
        "name": "Plant",
        "color": (30, 150, 60),
        "size": (50, 80),
        "positions": [(0, 30, 570, 230)],
        "type": "decoration",
    },
]


# ---------------------------------------------------------------------------
# Video Generator
# ---------------------------------------------------------------------------

def draw_room_background(frame: np.ndarray, t: int) -> None:
    """Draw the office room background."""
    # Floor
    frame[300:, :] = (60, 50, 45)
    # Wall
    frame[:300, :] = (200, 195, 185)
    # Wall-floor boundary
    cv2.line(frame, (0, 300), (WIDTH, 300), (100, 90, 80), 2)
    # Window
    cv2.rectangle(frame, (480, 40), (620, 180), (200, 220, 255), -1)
    cv2.rectangle(frame, (480, 40), (620, 180), (150, 150, 130), 3)
    cv2.line(frame, (550, 40), (550, 180), (150, 150, 130), 2)
    cv2.line(frame, (480, 110), (620, 110), (150, 150, 130), 2)

    # Ambient light variation
    brightness = int(5 * math.sin(t * 0.3))
    frame[:] = np.clip(frame.astype(np.int16) + brightness, 0, 255).astype(np.uint8)


def get_object_position(obj: dict, t_second: float):
    """Get object (x, y) at time t. Returns None if not in scene."""
    for t_start, t_end, x, y in obj["positions"]:
        if t_start <= t_second < t_end:
            return x, y
    return None


def draw_object(frame: np.ndarray, obj: dict, x: int, y: int) -> None:
    """Draw an object rectangle with label."""
    w, h   = obj["size"]
    color  = obj["color"]
    name   = obj.get("label", obj["name"])

    # Draw object body
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, -1)
    # Border
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 0), 1)

    # Label
    font_scale = 0.45
    thickness  = 1
    (tw, th), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    tx = x + (w - tw) // 2
    ty = y - 4 if y > 20 else y + h + 14

    cv2.putText(
        frame, name, (tx, ty),
        cv2.FONT_HERSHEY_SIMPLEX, font_scale,
        (30, 30, 30), thickness, cv2.LINE_AA,
    )


def draw_hud(frame: np.ndarray, second: int, frame_num: int) -> None:
    """Draw HUD overlay (timestamp, frame counter)."""
    cv2.rectangle(frame, (0, 0), (200, 35), (20, 20, 20), -1)
    cv2.putText(
        frame,
        f"t={second}s | frame={frame_num}",
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
        (0, 255, 100), 1, cv2.LINE_AA,
    )
    # Scene label
    cv2.putText(
        frame, "Office Scene",
        (8, 460),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
        (200, 200, 200), 1, cv2.LINE_AA,
    )


def generate_video() -> Path:
    """Generate the synthetic office scene video."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUTPUT_PATH), fourcc, FPS, (WIDTH, HEIGHT))

    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {OUTPUT_PATH}")

    total_frames = FPS * DURATION_S
    print(f"Generating {DURATION_S}s video at {FPS}fps = {total_frames} frames...")

    for frame_num in range(total_frames):
        t_second = frame_num / FPS

        frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        draw_room_background(frame, frame_num)

        # Draw scene objects (sort by y for depth ordering)
        visible = []
        for obj in SCENE_OBJECTS:
            pos = get_object_position(obj, t_second)
            if pos:
                visible.append((pos[1], obj, pos))

        visible.sort(key=lambda x: x[0])
        for _, obj, (x, y) in visible:
            draw_object(frame, obj, x, y)

        draw_hud(frame, int(t_second), frame_num + 1)
        writer.write(frame)

        if frame_num % FPS == 0:
            print(f"  Progress: {int(t_second)}s / {DURATION_S}s")

    writer.release()
    size_mb = OUTPUT_PATH.stat().st_size / (1024 * 1024)
    print(f"\n[OK] Video generated: {OUTPUT_PATH} ({size_mb:.1f} MB)")
    print(f"   Duration: {DURATION_S}s | Resolution: {WIDTH}x{HEIGHT} | FPS: {FPS}")
    print(f"\n   Events designed into video:")
    print(f"   t=0s:  Laptop, Monitor, Desk, Chair, Shelf, Bottle (on desk)")
    print(f"   t=5s:  Person enters scene")
    print(f"   t=8s:  Coffee Mug appears")
    print(f"   t=10s: Bottle MOVES to shelf (tests contradiction)")
    print(f"   t=12s: Book MOVES to shelf (tests contradiction)")
    print(f"   t=15s: Person leaves (tests disappearance + decay)")
    print(f"   t=20s: Bottle RETURNS to desk (tests re-confirmation)")
    print(f"   t=20s: Person reappears at new position")
    print(f"   t=25s: Person leaves again")

    return OUTPUT_PATH


if __name__ == "__main__":
    generate_video()
