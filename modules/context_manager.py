"""
Context Manager for SkySentinel AI.

Assembles complete multi-modal investigation packets for security alerts
(alert details, triggering frame, nearby frames, historical events at the
same zone, associated drone telemetry, and evaluated security rules) and
persists conversational turns in SQLite agent_memory.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

from config import DEFAULT_ALERT_RULES, AlertRuleConfig
from database.db_manager import DBManager


def _parse_iso(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


@dataclass
class InvestigationContext:
    """Structured context bundle retrieved before agent reasoning."""

    alert: Dict[str, Any]
    trigger_frame: Optional[Dict[str, Any]]
    nearby_frames: List[Dict[str, Any]]
    prior_location_events: List[Dict[str, Any]]
    associated_telemetry: Optional[Dict[str, Any]]
    anomalous_telemetry: List[Dict[str, Any]]
    applicable_rules: List[Dict[str, Any]]
    supporting_frames: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        """Convert context bundle to serializable dictionary."""
        return asdict(self)


class ContextManager:
    """Retrieves temporal, spatial, and telemetry context for AI agents."""

    def __init__(
        self,
        db: DBManager,
        rules: AlertRuleConfig = DEFAULT_ALERT_RULES,
    ) -> None:
        self.db = db
        self.rules = rules

    def build_alert_context(
        self, alert_id: str, nearby_window: int = 2
    ) -> Optional[InvestigationContext]:
        """
        Execute steps 1-7 of the Contextual Security Investigation workflow:
        1. Retrieve the alert.
        2. Retrieve the triggering frame.
        3. Retrieve nearby frames.
        4. Retrieve previous events at the same location.
        5. Check associated telemetry.
        6. Identify applicable security rules.
        7. Collect supporting evidence frames.
        """
        alert = self.db.get_alert_by_id(alert_id)
        if not alert:
            return None

        session_id = alert["session_id"]
        alert_ts = alert["timestamp"]
        location = alert["location"]

        # 2. Triggering frame
        trigger_frame = (
            self.db.get_frame_by_id(alert["frame_id"]) if alert.get("frame_id") else None
        )

        # 3. Nearby frames around alert timestamp
        nearby_frames = self.db.get_nearby_frames(
            session_id=session_id,
            target_timestamp=alert_ts,
            window_size=nearby_window,
        )

        # 4. Previous events at the same location
        all_loc_events = self.db.get_events_near_location(
            location=location, session_id=session_id
        )
        prior_location_events = [
            ev for ev in all_loc_events if ev.get("timestamp", "") <= alert_ts
        ]

        # 5. Associated telemetry (nearest timestamp + any anomalies in session)
        tel_rows = self.db.get_telemetry(session_id=session_id)
        associated_tel: Optional[Dict[str, Any]] = None
        if tel_rows:
            target_dt = _parse_iso(alert_ts)
            associated_tel = min(
                tel_rows,
                key=lambda r: abs((_parse_iso(r["timestamp"]) - target_dt).total_seconds()),
            )
        anomalous_tel = [r for r in tel_rows if r.get("is_anomalous")]

        # 6. Applicable security rules evaluation summary
        applicable_rules = [
            {
                "rule_id": alert["rule_id"],
                "alert_type": alert["alert_type"],
                "severity": alert["severity"],
                "configured_thresholds": {
                    "midnight_hours": f"{self.rules.midnight_start_hour:02d}:00-{self.rules.midnight_end_hour:02d}:00",
                    "loitering_duration_sec": self.rules.loitering_duration_sec,
                    "repeated_vehicle_threshold": self.rules.repeated_vehicle_threshold,
                    "restricted_vehicle_zones": self.rules.restricted_vehicle_zones,
                    "min_patrol_altitude_m": self.rules.min_patrol_altitude_m,
                    "min_battery_pct": self.rules.min_battery_pct,
                },
                "triggered_reason": alert["reason"],
            }
        ]

        # 7. Supporting evidence frames
        supporting_frames = self.db.get_frames_for_alert(alert_id)
        if not supporting_frames and nearby_frames:
            supporting_frames = nearby_frames

        return InvestigationContext(
            alert=alert,
            trigger_frame=trigger_frame,
            nearby_frames=nearby_frames,
            prior_location_events=prior_location_events,
            associated_telemetry=associated_tel,
            anomalous_telemetry=anomalous_tel,
            applicable_rules=applicable_rules,
            supporting_frames=supporting_frames,
        )

    def save_turn(
        self,
        conversation_id: str,
        role: str,
        content: str,
        session_id: Optional[str] = None,
        cited_frames: Optional[List[str]] = None,
        sql_executed: Optional[str] = None,
    ) -> str:
        """Persist a chat turn into agent_memory."""
        return self.db.add_memory_message(
            conversation_id=conversation_id,
            role=role,
            content=content,
            session_id=session_id,
            cited_frames=cited_frames,
            sql_executed=sql_executed,
        )

    def get_history(self, conversation_id: str, limit: int = 12) -> List[Dict[str, Any]]:
        """Retrieve recent conversation turns with parsed frame citations."""
        rows = self.db.get_conversation_memory(conversation_id=conversation_id, limit=limit)
        for row in rows:
            try:
                row["cited_frames"] = json.loads(row.get("cited_frames_json") or "[]")
            except json.JSONDecodeError:
                row["cited_frames"] = []
        return rows
