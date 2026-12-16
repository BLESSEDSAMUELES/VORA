import os
from typing import Optional
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class AppConfig(BaseSettings):
    # App Information
    app_name: str = "VORA — Visual Observation & Reasoning Agent"
    version: str = "2.0.0"

    # API Settings
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    # Comma-separated allowed origins for CORS ("*" = any). Only needed when the
    # web UI is hosted on a different origin than the API.
    cors_origins: str = "*"
    max_upload_mb: int = 1024
    ollama_host: str = "http://localhost:11434"
    ollama_base_url: str = "http://localhost:11434/api"

    # Master switch for Ollama. Default False = YOLO + regex only, no
    # Ollama/VLM/LLM calls at all (room is inferred heuristically, queries use
    # regex intent matching). Set VWM_USE_VLM=true in .env to re-enable
    # Moondream/LLaVA scene calls and the Gemma2 query fallback.
    use_vlm: bool = False

    # Vision VLM
    vision_model: str = "moondream"     # Primary VLM for scene analysis
    fallback_model: str = "moondream"   # Fallback if primary fails
    vision_timeout_s: float = 60.0
    vision_retries: int = 2
    max_retries: int = 2
    vision_temperature: float = 0.1

    # Query LLM
    query_model: str = "gemma2:2b"
    llm_model: str = "gemma2:2b"
    query_temperature: float = 0.2

    # Database
    db_path: Path = Path("data/world.db")
    db_timeout_s: float = 30.0
    db_wal_mode: bool = True
    
    # Video Processing
    target_fps: float = 2.0
    default_fps: float = 2.0
    frame_sample_rate: int = 5
    frame_resize_width: int = 640
    frame_resize_height: int = 480
    frames_dir: Path = Path("data/frames")
    videos_dir: Path = Path("data/videos")

    # Belief & Reconciler
    initial_confidence_scale: float = 0.95   # Start very high — VLM explicitly named it
    confirmation_boost: float = 0.12         # +12% per confirmed frame (reach 99% in 3 frames)
    contradiction_penalty: float = 0.10      # -10% on contradiction (gentle)
    belief_decay_rate: float = 0.20          # 20% loss per unseen frame (aggressive purge)
    min_confidence_for_uncertain: float = 0.70  # Below 70% = uncertain
    min_confidence_for_absent: float = 0.60  # Below 60% = GONE (kills Mouse/Chair hallucinations)
    max_confidence: float = 0.99
    high_confidence_frames: int = 2          # Lock-in after just 2 confirms

    # Object identity matching thresholds
    bbox_iou_threshold: float = 0.40         # IoU >= this -> same object
    label_similarity_threshold: float = 0.75 # fuzzy text sim (rapidfuzz)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="VWM_",
        extra="ignore",
    )

# Global config singleton
_config_instance: Optional[AppConfig] = None

def get_config() -> AppConfig:
    global _config_instance
    if _config_instance is None:
        _config_instance = AppConfig()
    return _config_instance
