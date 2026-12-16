"""
world_model/kalman_tracker.py — Kalman Filter Multi-Object Motion Tracker

Tracks bounding box kinematics [x_center, y_center, area, aspect_ratio]
and estimates 2D velocity vectors [vx, vy].
Predicts future positions across temporary detection drops and occlusions.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

from models.object import BoundingBox

logger = logging.getLogger(__name__)


def convert_bbox_to_z(bbox: BoundingBox) -> np.ndarray:
    """
    Converts BoundingBox [x1, y1, x2, y2] into measurement vector [x_center, y_center, s, r]^T.
    s = area, r = aspect ratio (w/h)
    """
    w = max(1.0, bbox.width)
    h = max(1.0, bbox.height)
    x = bbox.x1 + w / 2.0
    y = bbox.y1 + h / 2.0
    s = w * h
    r = w / float(h)
    return np.array([x, y, s, r], dtype=np.float32).reshape((4, 1))


def convert_x_to_bbox(x: np.ndarray) -> BoundingBox:
    """
    Converts state vector [x_center, y_center, s, r, vx, vy, vs]^T back into BoundingBox.
    """
    xc = float(x[0, 0])
    yc = float(x[1, 0])
    s = max(1.0, float(x[2, 0]))
    r = max(0.01, float(x[3, 0]))

    w = np.sqrt(s * r)
    h = s / max(1e-6, w)

    x1 = xc - w / 2.0
    y1 = yc - h / 2.0
    x2 = xc + w / 2.0
    y2 = yc + h / 2.0

    return BoundingBox(x1=round(x1, 1), y1=round(y1, 1), x2=round(x2, 1), y2=round(y2, 1))


class KalmanBoxTracker:
    """
    Represents the internal kinematic state of a single tracked physical object.
    State vector: [x, y, s, r, vx, vy, vs]
    """

    count = 0

    def __init__(self, initial_bbox: BoundingBox, object_id: str) -> None:
        self.object_id = object_id
        self.time_since_update = 0
        self.history: List[BoundingBox] = []
        self.hits = 1
        self.hit_streak = 1
        self.age = 0

        # State transition matrix F (constant velocity motion model)
        self.F = np.eye(7, dtype=np.float32)
        for i in range(3):
            self.F[i, i + 4] = 1.0

        # Measurement function H
        self.H = np.zeros((4, 7), dtype=np.float32)
        for i in range(4):
            self.H[i, i] = 1.0

        # Initial state covariance P
        self.P = np.eye(7, dtype=np.float32) * 10.0
        self.P[4:, 4:] *= 100.0  # High uncertainty in initial velocities

        # Process noise covariance Q
        self.Q = np.eye(7, dtype=np.float32) * 1.0
        self.Q[4:, 4:] *= 0.01

        # Measurement noise covariance R
        self.R = np.eye(4, dtype=np.float32) * 1.0
        self.R[2:, 2:] *= 10.0

        # Initialize state x from measurement
        z = convert_bbox_to_z(initial_bbox)
        self.x = np.zeros((7, 1), dtype=np.float32)
        self.x[:4] = z

    def predict(self) -> BoundingBox:
        """
        Advances the state vector and returns the predicted bounding box.
        """
        # x' = F * x
        self.x = np.dot(self.F, self.x)
        # P' = F * P * F^T + Q
        self.P = np.dot(np.dot(self.F, self.P), self.F.T) + self.Q

        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1

        pred_box = convert_x_to_bbox(self.x)
        self.history.append(pred_box)
        return pred_box

    def update(self, bbox: BoundingBox) -> None:
        """
        Updates the state vector with an observed bounding box measurement.
        """
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1

        z = convert_bbox_to_z(bbox)
        # Innovation y = z - H * x
        y = z - np.dot(self.H, self.x)
        # S = H * P * H^T + R
        S = np.dot(np.dot(self.H, self.P), self.H.T) + self.R
        # Kalman Gain K = P * H^T * S^-1
        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))

        # x = x + K * y
        self.x = self.x + np.dot(K, y)
        # P = (I - K * H) * P
        I = np.eye(7, dtype=np.float32)
        self.P = np.dot(I - np.dot(K, self.H), self.P)

    @property
    def velocity(self) -> Tuple[float, float]:
        """Estimated center velocity (vx, vy) in pixels/frame."""
        vx = float(self.x[4, 0])
        vy = float(self.x[5, 0])
        return (round(vx, 2), round(vy, 2))

    def get_state_bbox(self) -> BoundingBox:
        """Returns the current bounding box estimate."""
        return convert_x_to_bbox(self.x)


class MultiObjectKalmanTracker:
    """
    Maintains KalmanBoxTrackers for all active world objects.
    """

    def __init__(self) -> None:
        self.trackers: Dict[str, KalmanBoxTracker] = {}

    def predict_all(self) -> Dict[str, BoundingBox]:
        """
        Predicts the location of all tracked objects for the next frame.
        """
        predictions = {}
        for obj_id, trk in list(self.trackers.items()):
            pred_box = trk.predict()
            predictions[obj_id] = pred_box
        return predictions

    def update_tracker(self, obj_id: str, bbox: BoundingBox) -> Tuple[float, float]:
        """
        Incorporates a matched detection measurement into tracker.
        Returns estimated velocity (vx, vy).
        """
        if obj_id not in self.trackers:
            self.trackers[obj_id] = KalmanBoxTracker(bbox, obj_id)
        else:
            self.trackers[obj_id].update(bbox)
        return self.trackers[obj_id].velocity

    def get_predicted_bbox(self, obj_id: str) -> Optional[BoundingBox]:
        if obj_id in self.trackers:
            return self.trackers[obj_id].get_state_bbox()
        return None

    def prune_stale(self, max_unseen_frames: int = 15) -> None:
        """Removes trackers for objects that haven't been updated in max_unseen_frames."""
        stale = [
            oid for oid, trk in self.trackers.items()
            if trk.time_since_update > max_unseen_frames
        ]
        for oid in stale:
            del self.trackers[oid]
