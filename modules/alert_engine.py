"""
Security Alert Engine for SkySentinel AI.

Evaluates configurable security and telemetry rules over indexed events and
drone telemetry records. Normal daytime activity does NOT trigger alerts;
alerts are generated only when concrete rule criteria are met, with explicit
reasons, supporting frames, evidence records, and recommended actions.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from config import DEFAULT_ALERT_RULES, MONITORING_ZONES, AlertRuleConfig
from database.db_manager import DBManager
from modules.drone_simulator import TelemetryRecord
from modules.telemetry_processor import TelemetryProcessor

VEHICLE_CATEGORIES = {"car", "truck", "motorcycle"}


def _parse_iso(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def _hour_in_window(hour: int, start_hour: int, end_hour: int) -> bool:
    """Check whether an hour (0-23) falls inside a possibly wrap-around window."""
    if start_hour <= end_hour:
        return start_hour <= hour < end_hour
    return hour >= start_hour or hour < end_hour


class SecurityAlertEngine:
    """Evaluates all 6 required security & telemetry rules."""

    def __init__(
        self,
        db: DBManager,
        rules: Optional[AlertRuleConfig] = None,
        telemetry_processor: Optional[TelemetryProcessor] = None,
    ) -> None:
        self.db = db
        self.rules = rules or DEFAULT_ALERT_RULES
        self.telemetry_processor = telemetry_processor or TelemetryProcessor(self.rules)

    def evaluate_session(
        self,
        session_id: str,
        events: Optional[List[Dict[str, Any]]] = None,
        telemetry_records: Optional[List[TelemetryRecord]] = None,
        persist: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Evaluate all security rules for a session's events and telemetry.
        Normal daytime single observations do not generate alerts.
        """
        if events is None:
            events = self.db.get_events(session_id=session_id)

        if telemetry_records is None:
            raw_tel = self.db.get_telemetry(session_id=session_id)
            telemetry_records = [
                TelemetryRecord(
                    timestamp=r["timestamp"],
                    drone_id=r["drone_id"],
                    latitude=r["latitude"],
                    longitude=r["longitude"],
                    altitude_m=r["altitude_m"],
                    monitoring_zone=r["monitoring_zone"],
                    flight_status=r["flight_status"],
                    camera_status=r["camera_status"],
                    battery_pct=r["battery_pct"],
                    is_simulated=bool(r.get("is_simulated", 1)),
                )
                for r in raw_tel
            ]

        generated_alerts: List[Dict[str, Any]] = []
        seen_keys: set[tuple[str, str]] = set()

        def _add_alert(alert: Dict[str, Any], dedup_key: tuple[str, str]) -> None:
            if dedup_key in seen_keys:
                return
            seen_keys.add(dedup_key)
            if persist:
                self.db.insert_alert(alert)
            generated_alerts.append(alert)

        # Group person events by location to measure restricted-area dwell duration (Rule 2)
        person_events_by_loc: Dict[str, List[Dict[str, Any]]] = {}

        for ev in events:
            cat = str(ev.get("object_category", "")).lower()
            loc = str(ev.get("location", "Unknown"))
            ts = str(ev.get("timestamp", ""))
            frame_id = ev.get("frame_id")
            event_id = ev.get("event_id")
            tel_id = ev.get("telemetry_id")
            desc = str(ev.get("object_description", cat))
            conf = float(ev.get("confidence", 0.0))

            if conf > 0 and conf < self.rules.min_detection_confidence:
                continue

            hour = _parse_iso(ts).hour
            midnight_triggered = False

            # Rule 1: Person detected near Main Gate during midnight hours
            if (
                cat == "person"
                and loc.lower() == "main gate"
                and _hour_in_window(hour, self.rules.midnight_start_hour, self.rules.midnight_end_hour)
            ):
                midnight_triggered = True
                _add_alert(
                    {
                        "alert_id": f"ALT-{uuid.uuid4().hex[:8].upper()}",
                        "session_id": session_id,
                        "frame_id": frame_id,
                        "event_id": event_id,
                        "telemetry_id": tel_id,
                        "rule_id": "R1_MIDNIGHT_MAIN_GATE_PERSON",
                        "alert_type": "Midnight Person at Main Gate",
                        "severity": "High",
                        "timestamp": ts,
                        "location": loc,
                        "reason": (
                            f"Person ({desc}, confidence {conf:.2f}) detected near {loc} at {ts}, "
                            f"within restricted midnight hours "
                            f"({self.rules.midnight_start_hour:02d}:00-{self.rules.midnight_end_hour:02d}:00)."
                        ),
                        "evidence": [
                            {"type": "frame", "frame_id": frame_id, "timestamp": ts, "confidence": conf},
                            {"type": "rule", "rule_id": "R1_MIDNIGHT_MAIN_GATE_PERSON"},
                        ],
                        "recommended_action": (
                            "Dispatch on-site security check to Main Gate immediately, review nearby frames "
                            "for entry attempt, and maintain drone hover over perimeter."
                        ),
                    },
                    ("R1_MIDNIGHT_MAIN_GATE_PERSON", str(frame_id or event_id)),
                )

            # Collect person sightings per zone for dwell/loitering check (Rule 2)
            if cat == "person":
                person_events_by_loc.setdefault(loc, []).append(ev)

            # Rule 3: Vehicle detected in a restricted location (e.g., Rear Entrance)
            restricted_zones_lower = {z.lower() for z in self.rules.restricted_vehicle_zones}
            if cat in VEHICLE_CATEGORIES and loc.lower() in restricted_zones_lower:
                _add_alert(
                    {
                        "alert_id": f"ALT-{uuid.uuid4().hex[:8].upper()}",
                        "session_id": session_id,
                        "frame_id": frame_id,
                        "event_id": event_id,
                        "telemetry_id": tel_id,
                        "rule_id": "R3_RESTRICTED_ZONE_VEHICLE",
                        "alert_type": "Vehicle in Restricted Zone",
                        "severity": "High",
                        "timestamp": ts,
                        "location": loc,
                        "reason": (
                            f"Vehicle ({desc}, category '{cat}', confidence {conf:.2f}) detected in "
                            f"vehicle-restricted zone '{loc}' at {ts}."
                        ),
                        "evidence": [
                            {"type": "frame", "frame_id": frame_id, "timestamp": ts, "object": desc},
                            {"type": "policy", "restricted_zone": loc},
                        ],
                        "recommended_action": (
                            f"Verify access authorization for {loc}, inspect plate/cargo visually via "
                            "drone zoom, and alert perimeter patrol."
                        ),
                    },
                    ("R3_RESTRICTED_ZONE_VEHICLE", str(frame_id or event_id)),
                )

            # Rule 4: Repeated vehicle appearance
            appearance_count = int(ev.get("appearance_count", 1))
            if cat in VEHICLE_CATEGORIES and appearance_count >= self.rules.repeated_vehicle_threshold:
                prior_frames = [
                    e.get("frame_id")
                    for e in events
                    if str(e.get("object_category", "")).lower() == cat
                    and str(e.get("object_description", "")).lower() == desc.lower()
                    and e.get("timestamp", "") <= ts
                ]
                _add_alert(
                    {
                        "alert_id": f"ALT-{uuid.uuid4().hex[:8].upper()}",
                        "session_id": session_id,
                        "frame_id": frame_id,
                        "event_id": event_id,
                        "telemetry_id": tel_id,
                        "rule_id": "R4_REPEATED_VEHICLE_APPEARANCE",
                        "alert_type": "Repeated Vehicle Appearance",
                        "severity": "Medium",
                        "timestamp": ts,
                        "location": loc,
                        "reason": (
                            f"Vehicle matching '{desc}' recorded {appearance_count} times "
                            f"(threshold: {self.rules.repeated_vehicle_threshold}); latest observation "
                            f"at {loc} ({ts}). Count reflects matching visual attributes rather than "
                            "confirmed physical re-identification."
                        ),
                        "evidence": [
                            {"type": "frame", "frame_id": fid} for fid in prior_frames if fid
                        ],
                        "recommended_action": (
                            "Cross-check visitor/delivery logs for recurring vehicle entries and review "
                            "all linked observation frames."
                        ),
                    },
                    ("R4_REPEATED_VEHICLE_APPEARANCE", f"{desc.lower()}:{appearance_count}"),
                )

            # Rule 5: Unusual activity during predefined hours (non-midnight-gate fallback)
            zone_meta = MONITORING_ZONES.get(loc, {})
            zone_hours = zone_meta.get(
                "restricted_hours",
                (self.rules.unusual_start_hour, self.rules.unusual_end_hour),
            )
            in_unusual_hours = _hour_in_window(hour, int(zone_hours[0]), int(zone_hours[1]))
            if (
                not midnight_triggered
                and in_unusual_hours
                and cat in {"person", "car", "truck", "motorcycle"}
            ):
                _add_alert(
                    {
                        "alert_id": f"ALT-{uuid.uuid4().hex[:8].upper()}",
                        "session_id": session_id,
                        "frame_id": frame_id,
                        "event_id": event_id,
                        "telemetry_id": tel_id,
                        "rule_id": "R5_UNUSUAL_HOURS_ACTIVITY",
                        "alert_type": "Unusual After-Hours Activity",
                        "severity": "Medium" if cat != "person" else "High",
                        "timestamp": ts,
                        "location": loc,
                        "reason": (
                            f"Unusual after-hours {cat} activity ('{desc}') observed at {loc} at {ts} "
                            f"during restricted window ({int(zone_hours[0]):02d}:00-{int(zone_hours[1]):02d}:00)."
                        ),
                        "evidence": [
                            {"type": "frame", "frame_id": frame_id, "timestamp": ts, "object": desc}
                        ],
                        "recommended_action": (
                            f"Inspect {loc} lighting and access status and monitor for continued movement."
                        ),
                    },
                    ("R5_UNUSUAL_HOURS_ACTIVITY", str(frame_id or event_id)),
                )

        # Rule 2: Person remaining in restricted area / zone longer than configured duration
        for loc, loc_events in person_events_by_loc.items():
            if len(loc_events) < 2:
                continue
            sorted_evs = sorted(loc_events, key=lambda x: x["timestamp"])
            first_ev = sorted_evs[0]
            last_ev = sorted_evs[-1]
            dwell_sec = (_parse_iso(last_ev["timestamp"]) - _parse_iso(first_ev["timestamp"])).total_seconds()
            zone_meta = MONITORING_ZONES.get(loc, {})
            restricted_hours = zone_meta.get(
                "restricted_hours",
                (self.rules.unusual_start_hour, self.rules.unusual_end_hour),
            )
            hour_first = _parse_iso(first_ev["timestamp"]).hour
            is_restricted_context = (
                loc.lower() in {z.lower() for z in self.rules.restricted_vehicle_zones}
                or _hour_in_window(hour_first, int(restricted_hours[0]), int(restricted_hours[1]))
            )

            if is_restricted_context and dwell_sec >= self.rules.loitering_duration_sec:
                evidence_frames = [
                    {"type": "frame", "frame_id": e.get("frame_id"), "timestamp": e["timestamp"]}
                    for e in sorted_evs
                    if e.get("frame_id")
                ]
                _add_alert(
                    {
                        "alert_id": f"ALT-{uuid.uuid4().hex[:8].upper()}",
                        "session_id": session_id,
                        "frame_id": last_ev.get("frame_id"),
                        "event_id": last_ev.get("event_id"),
                        "telemetry_id": last_ev.get("telemetry_id"),
                        "rule_id": "R2_RESTRICTED_AREA_LOITERING",
                        "alert_type": "Extended Presence / Loitering in Restricted Area",
                        "severity": "High",
                        "timestamp": last_ev["timestamp"],
                        "location": loc,
                        "reason": (
                            f"Person observed in restricted context at {loc} for {int(dwell_sec)}s "
                            f"({first_ev['timestamp']} to {last_ev['timestamp']}), exceeding "
                            f"configured duration limit of {self.rules.loitering_duration_sec}s."
                        ),
                        "evidence": evidence_frames,
                        "recommended_action": (
                            f"Escalate to security operator: dispatch guard to {loc} and preserve "
                            "continuous drone tracking feed."
                        ),
                    },
                    ("R2_RESTRICTED_AREA_LOITERING", f"{loc}:{first_ev['timestamp']}"),
                )

        # Rule 6: Abnormal drone telemetry
        anomalies = self.telemetry_processor.detect_anomalies(telemetry_records)
        for anom in anomalies:
            _add_alert(
                {
                    "alert_id": f"ALT-{uuid.uuid4().hex[:8].upper()}",
                    "session_id": session_id,
                    "frame_id": None,
                    "event_id": None,
                    "telemetry_id": None,
                    "rule_id": "R6_ABNORMAL_TELEMETRY",
                    "alert_type": "Abnormal Drone Telemetry",
                    "severity": anom.severity,
                    "timestamp": anom.timestamp,
                    "location": anom.monitoring_zone,
                    "reason": anom.details,
                    "evidence": [{"type": "telemetry", "telemetry": anom.telemetry}],
                    "recommended_action": (
                        "Trigger Return-to-Dock (RTD) safety check, inspect drone battery/camera "
                        "health, and suspend automated patrol until cleared."
                    ),
                },
                ("R6_ABNORMAL_TELEMETRY", f"{anom.timestamp}:{anom.monitoring_zone}"),
            )

        return generated_alerts
