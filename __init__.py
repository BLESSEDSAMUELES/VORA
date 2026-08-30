"""
vision_world_model — HackTronix 2.0 Track 2

A continuously self-correcting, persistent World Model built from video frames.

Architecture:
    video/          → Frame extraction (1 FPS)
    vision/         → VLM inference + scene parsing
    world_model/    → Reconciliation, belief management, DB, queries
    models/         → Pydantic data models
    api/            → FastAPI REST layer
    dashboard/      → Streamlit live dashboard
    visualization/  → Graph + timeline renderers
    tests/          → Unit tests
"""
