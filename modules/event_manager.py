"""
Event Intelligence Manager for SkySentinel AI.

Converts AI vision frame results and aligned drone telemetry into structured
security/observation events, logs them into SQLite, and tracks repeated
object appearances across timestamps without making unsupported re-ID claims.
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from database.db_manager import DBManager
from modules.drone_simulator import TelemetryRecord
from modules.telemetry_processor import TelemetryProcessor
from modules.vision_analyzer import FrameVisionResult


class EventManager:
    """Manages structured event creation and repeated-appearance counting."""

    def __init__(
        self,
        db: DBManager,
        telemetry_processor: Optional[TelemetryProcessor] = None,
    ) -> None:
        self.db = db
        self.telemetry_processor = telemetry_processor or TelemetryProcessor()

    def count_prior_observations(
        self,
        session_id: str,
        object_category: str,
        object_description: str,
    ) -> int:
        """
        Count how many observations of a matching category + description already
        exist in this session (e.g., 'blue truck' seen earlier).
        """
        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt
                FROM events
                WHERE session_id = ?
                  AND LOWER(object_category) = LOWER(?)
                  AND LOWER(object_description) = LOWER(?)
                """,
                (session_id, object_category, object_description),
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def log_frame_observations(
        self,
        session_id: str,
        frame_id: str,
        timestamp: str,
        vision_result: FrameVisionResult,
        telemetry_records: List[TelemetryRecord],
        telemetry_id_map: Optional[Dict[str, str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Associate a frame with the nearest telemetry observation and log one
        structured event per detected object.
        """
        aligned_tel = self.telemetry_processor.align_frame_to_telemetry(
            frame_timestamp=timestamp,
            telemetry_records=telemetry_records,
        )
        location = aligned_tel.monitoring_zone if aligned_tel else "Unknown"
        tel_id = None
        if aligned_tel and telemetry_id_map:
            tel_id = telemetry_id_map.get(aligned_tel.timestamp)

        created_events: List[Dict[str, Any]] = []

        for det in vision_result.detections:
            prior_count = self.count_prior_observations(
                session_id=session_id,
                object_category=det.object_category,
                object_description=det.description,
            )
            appearance_count = prior_count + 1
            event_type = "repeated_appearance" if appearance_count >= 2 else "observation"

            note = (
                f"Observation #{appearance_count} of '{det.description}' at {location}. "
                "Note: Repeated observation count reflects matching visual attributes, "
                "not guaranteed physical vehicle/person re-identification."
                if appearance_count >= 2
                else f"Observed '{det.description}' at {location}."
            )

            event_dict: Dict[str, Any] = {
                "event_id": f"EVT-{uuid.uuid4().hex[:10].upper()}",
                "session_id": session_id,
                "frame_id": frame_id,
                "telemetry_id": tel_id,
                "timestamp": timestamp,
                "object_category": det.object_category,
                "object_description": det.description,
                "location": location,
                "confidence": det.confidence,
                "event_type": event_type,
                "appearance_count": appearance_count,
                "notes": note,
            }
            self.db.insert_event(event_dict)
            created_events.append(event_dict)

        return created_events
