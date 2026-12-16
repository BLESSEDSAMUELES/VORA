"""
tests/test_phase3_spatial_3d.py — Automated Tests for Phase 3 Deliverables

Covers:
- Monocular depth map generation and normalization
- Object depth and metric distance estimation
- Perspective occlusion disambiguation (behind/in_front_of vs false "on")
- True 3D physical support ("on") on matching depth planes
- SceneUnderstanding 3D topology integration
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest
from PIL import Image

from models.object import BoundingBox, DetectedObject
from models.observation import SceneFrame
from vision.depth_estimator import MonocularDepthEstimator
from vision.spatial_3d import Spatial3DReasoningEngine
from vision.scene_understanding import SceneUnderstanding


# ---------------------------------------------------------------------------
# Depth Estimator Tests
# ---------------------------------------------------------------------------

def test_depth_estimator_map_generation():
    """Verify MonocularDepthEstimator produces normalized depth maps."""
    estimator = MonocularDepthEstimator()
    img = Image.new("RGB", (320, 240), color=(100, 150, 200))

    depth_map = estimator.estimate_depth_map(img)
    assert depth_map.shape == (240, 320)
    assert depth_map.dtype == np.float32
    assert depth_map.min() >= 0.0
    assert depth_map.max() <= 1.0

    # Test object depth sampling
    bbox = BoundingBox(x1=50, y1=60, x2=150, y2=180)
    z, dist_m = estimator.estimate_object_depth(depth_map, bbox)
    assert 0.0 <= z <= 1.0
    assert 0.5 <= dist_m <= 10.0


# ---------------------------------------------------------------------------
# 3D Spatial Geometry & Disambiguation Tests
# ---------------------------------------------------------------------------

def test_perspective_occlusion_disambiguation():
    """
    Critical test:
    A background Chair positioned right above a foreground Table in 2D
    must NOT be classified as 'on' the table.
    With 3D depth, it must be recognized as 'behind'.
    """
    engine = Spatial3DReasoningEngine()

    # Foreground Table at Z = 0.20 (close)
    table = DetectedObject(
        id="table_1",
        **{"class": "Table"},
        label="Table",
        location="center",
        bbox=BoundingBox(x1=100, y1=300, x2=500, y2=450, depth_z=0.20),
        depth_z=0.20,
    )

    # Background Chair at Z = 0.70 (far away in the back of the room)
    # In 2D, its bottom (y2=305) touches the table's top (y1=300)
    chair = DetectedObject(
        id="chair_1",
        **{"class": "Chair"},
        label="Chair",
        location="center",
        bbox=BoundingBox(x1=200, y1=180, x2=350, y2=305, depth_z=0.70),
        depth_z=0.70,
    )

    rel = engine.evaluate_pair_3d(chair, table)
    assert rel is not None
    # Verified: 3D engine recognizes depth separation (dz = 0.50) and rejects false "on"!
    assert rel.predicate == "behind"
    assert rel.predicate != "on"


def test_true_3d_support_relation():
    """
    Verify that when objects share consistent depth planes (dz < 0.18),
    a vertical stack is correctly recognized as physical support ('on').
    """
    engine = Spatial3DReasoningEngine()

    table = DetectedObject(
        id="table_1",
        **{"class": "Table"},
        label="Table",
        bbox=BoundingBox(x1=100, y1=300, x2=500, y2=450, depth_z=0.28),
        depth_z=0.28,
    )

    # Laptop physically resting on the table (depth closely matches table Z)
    laptop = DetectedObject(
        id="laptop_1",
        **{"class": "Laptop"},
        label="Laptop",
        bbox=BoundingBox(x1=200, y1=210, x2=320, y2=305, depth_z=0.26),
        depth_z=0.26,
    )

    rel = engine.evaluate_pair_3d(laptop, table)
    assert rel is not None
    assert rel.predicate == "on"
    assert rel.subject == "Laptop"
    assert rel.object == "Table"
    assert rel.confidence >= 0.80


def test_scene_understanding_3d_integration():
    """Verify SceneUnderstanding integrates 3D relationships into EnrichedScene."""
    su = SceneUnderstanding()

    table = DetectedObject(
        id="table_1",
        **{"class": "Table"},
        bbox=BoundingBox(x1=100, y1=300, x2=500, y2=450, depth_z=0.30),
        depth_z=0.30,
    )
    laptop = DetectedObject(
        id="laptop_1",
        **{"class": "Laptop"},
        bbox=BoundingBox(x1=200, y1=210, x2=320, y2=305, depth_z=0.29),
        depth_z=0.29,
    )

    scene = SceneFrame(
        frame_id=1,
        timestamp_s=0.5,
        room="office",
        objects=[table, laptop],
        relationships=[],
        raw_vlm_text="",
        parse_success=True,
        parse_errors=[],
    )

    enriched = su.enrich(scene)
    assert len(enriched.derived_relationships) > 0
    preds = [r.predicate for r in enriched.derived_relationships]
    assert "on" in preds
