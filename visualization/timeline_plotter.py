"""
visualization/timeline_plotter.py — Epistemic Confidence & State Trajectory Visualizer

Plots confidence evolution, confirmation gains, and absence decay
for tracked world objects across processed video frames.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

from world_model.database import WorldModelDB

logger = logging.getLogger(__name__)


class TimelinePlotter:
    """
    Renders high-resolution confidence trajectory plots
    for all tracked objects over video time.
    """

    def __init__(self, db: WorldModelDB) -> None:
        self.db = db

    def plot_confidence_trajectories(
        self,
        output_path: str | Path = "data/confidence_timeline.png",
        min_frames: int = 1,
    ) -> Path:
        """
        Plot confidence vs frame_id for all tracked objects.

        Args:
            output_path: File path to save the chart image (.png or .jpg).
            min_frames: Only plot objects seen in at least this many frames.

        Returns:
            Path to the saved chart image.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Query observations to get frame-by-frame confidence history
        with self.db.get_manager()._sync_connection() as conn:
            rows = conn.execute(
                """
                SELECT obs.frame_id, obs.object_id, obs.confidence, obs.class
                FROM observations obs
                WHERE obs.object_id IS NOT NULL
                ORDER BY obs.frame_id ASC
                """
            ).fetchall()

        if not rows:
            logger.warning("No observations found to plot timeline.")
            # Create a placeholder empty chart
            fig, ax = plt.subplots(figsize=(8, 4), facecolor="#0c1020")
            ax.set_facecolor("#0c1020")
            ax.text(0.5, 0.5, "No observation history recorded yet",
                    color="#94a3b8", ha="center", va="center")
            plt.savefig(output_path, dpi=150)
            plt.close(fig)
            return output_path

        # Group data by object_id
        from collections import defaultdict
        obj_trajectories = defaultdict(lambda: {"frames": [], "confs": [], "label": ""})
        for r in rows:
            oid = r["object_id"]
            obj_trajectories[oid]["frames"].append(r["frame_id"])
            obj_trajectories[oid]["confs"].append(r["confidence"])
            obj_trajectories[oid]["label"] = f"{r['class']} ({oid[-4:]})"

        # Dark theme styling matching VORA UI
        plt.style.use("dark_background")
        fig, ax = plt.subplots(figsize=(10, 5), facecolor="#0c1020")
        ax.set_facecolor("#111827")

        # Color palette
        colors = [
            "#6366f1", "#22d3ee", "#10b981", "#f59e0b",
            "#f43f5e", "#8b5cf6", "#ec4899", "#84cc16",
        ]

        # Uncertainty threshold bands
        ax.axhspan(0.70, 1.0, color="#10b981", alpha=0.08, label="Present State (≥0.70)")
        ax.axhspan(0.60, 0.70, color="#f59e0b", alpha=0.08, label="Uncertain State (0.60-0.70)")
        ax.axhspan(0.0, 0.60, color="#f43f5e", alpha=0.08, label="Absent / Evicted (<0.60)")

        for i, (oid, data) in enumerate(obj_trajectories.items()):
            if len(data["frames"]) < min_frames:
                continue
            color = colors[i % len(colors)]
            ax.plot(
                data["frames"],
                data["confs"],
                marker="o",
                markersize=4,
                linewidth=2,
                color=color,
                label=data["label"],
                alpha=0.9,
            )

        ax.set_title("VORA Epistemic Belief Dynamics Across Video Frames", fontsize=13, color="#f8fafc", pad=12)
        ax.set_xlabel("Frame ID", fontsize=10, color="#cbd5e1")
        ax.set_ylabel("Confidence Score", fontsize=10, color="#cbd5e1")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, linestyle="--", alpha=0.2, color="#475569")
        ax.tick_params(colors="#94a3b8")

        # Place legend outside if many objects
        if len(obj_trajectories) <= 8:
            ax.legend(loc="lower left", framealpha=0.6, fontsize=8)
        else:
            ax.legend(bbox_to_anchor=(1.04, 1), loc="upper left", framealpha=0.6, fontsize=8)

        plt.tight_layout()
        plt.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved confidence trajectory timeline to: %s", output_path)
        return output_path
