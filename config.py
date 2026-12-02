"""
Central configuration for VigilAir AI.
Contains file paths, property zone definitions, vision model settings,
and configurable security alert rules.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

from dotenv import load_dotenv

# Base directories
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
MODELS_DIR: Path = DATA_DIR / "models"
SAMPLE_VIDEOS_DIR: Path = DATA_DIR / "sample_videos"
SAMPLE_FRAMES_DIR: Path = DATA_DIR / "sample_frames"
DOCS_DIR: Path = BASE_DIR / "docs"

# Keep model caches inside workspace so offline/sandboxed runs can read them
os.environ.setdefault("YOLO_CONFIG_DIR", str(DATA_DIR / ".ultralytics"))
os.environ.setdefault("HF_HOME", str(MODELS_DIR / "hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# Load .env if present (never exposes keys in logs)
load_dotenv(BASE_DIR / ".env")


def _resolve_path(env_key: str, default_rel: str) -> Path:
    raw = os.getenv(env_key, "").strip()
    if not raw:
        return BASE_DIR / default_rel
    p = Path(raw)
    return p if p.is_absolute() else BASE_DIR / p


DB_PATH: Path = _resolve_path("DB_PATH", "data/vigilair.db")

# Simulated Property Setup (Clearly labeled as simulated coordinates)
PROPERTY_NAME: str = "Horizon Logistics & Residential Compound (SIMULATED)"
DRONE_ID: str = "FLYT-DOCK-01"
DOCK_COORDS: Tuple[float, float] = (37.421999, -122.084057)  # Simulated base dock

# Four required monitoring locations with simulated GPS offsets and security policies
MONITORING_ZONES: Dict[str, Dict[str, object]] = {
    "Main Gate": {
        "lat": 37.422450,
        "lon": -122.084600,
        "patrol_altitude_m": 25.0,
        "restricted_vehicle": False,
        "restricted_hours": (23, 5),  # 23:00 to 05:00
        "description": "Primary perimeter vehicle & pedestrian entry gate (SIMULATED)",
    },
    "Garage": {
        "lat": 37.422120,
        "lon": -122.083750,
        "patrol_altitude_m": 20.0,
        "restricted_vehicle": False,
        "restricted_hours": (0, 5),
        "description": "Covered service & fleet vehicle garage bay (SIMULATED)",
    },
    "Rear Entrance": {
        "lat": 37.421550,
        "lon": -122.083500,
        "patrol_altitude_m": 22.0,
        "restricted_vehicle": True,  # Vehicles not permitted at rear service corridor
        "restricted_hours": (22, 6),
        "description": "Restricted rear access corridor & utility gate (SIMULATED)",
    },
    "Parking Area": {
        "lat": 37.422300,
        "lon": -122.083900,
        "patrol_altitude_m": 28.0,
        "restricted_vehicle": False,
        "restricted_hours": (0, 5),
        "description": "Visitor & employee open parking lot (SIMULATED)",
    },
}

SUPPORTED_OBJECT_CATEGORIES: Tuple[str, ...] = (
    "person",
    "car",
    "truck",
    "motorcycle",
    "animal",
)

# COCO class IDs -> VigilAir supported security categories
COCO_TO_VIGILAIR: Dict[int, str] = {
    0: "person",
    2: "car",
    3: "motorcycle",
    5: "truck",  # heavy commercial vehicle (raw_label preserves 'bus')
    7: "truck",
    14: "animal",  # bird
    15: "animal",  # cat
    16: "animal",  # dog
    17: "animal",  # horse
    18: "animal",  # sheep
    19: "animal",  # cow
    21: "animal",  # bear
}


@dataclass
class AlertRuleConfig:
    """Configurable thresholds for the Security Alert Engine."""

    midnight_start_hour: int = 0
    midnight_end_hour: int = 5
    unusual_start_hour: int = 23
    unusual_end_hour: int = 5
    loitering_duration_sec: int = 45
    repeated_vehicle_threshold: int = 2
    restricted_vehicle_zones: List[str] = field(default_factory=lambda: ["Rear Entrance"])
    min_patrol_altitude_m: float = 10.0
    max_patrol_altitude_m: float = 60.0
    min_battery_pct: float = 20.0
    min_detection_confidence: float = 0.35


DEFAULT_ALERT_RULES = AlertRuleConfig()

# AI Model & Processing Settings
_raw_yolo = os.getenv("YOLO_MODEL_PATH", "").strip()
YOLO_MODEL_PATH: str = _raw_yolo if _raw_yolo else str(MODELS_DIR / "yolo11s.pt")
YOLO_FAST_MODEL_PATH: str = str(MODELS_DIR / "yolov8n.pt")
BLIP_MODEL_NAME: str = os.getenv("BLIP_MODEL_NAME", "Salesforce/blip-image-captioning-base")
VISION_ALLOW_OFFLINE_FALLBACK: bool = (
    os.getenv("VISION_ALLOW_OFFLINE_FALLBACK", "true").lower() == "true"
)
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "local_fallback").strip().lower()
OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.2")


def ensure_directories() -> None:
    """Create required data and documentation directories if missing."""
    for path in (DATA_DIR, MODELS_DIR, SAMPLE_VIDEOS_DIR, SAMPLE_FRAMES_DIR, DOCS_DIR, DB_PATH.parent):
        path.mkdir(parents=True, exist_ok=True)
