"""
Telemetry Processor for SkySentinel AI.

Validates simulated drone telemetry records, flags abnormal flight/sensor states,
and aligns video frames with the nearest telemetry observation by timestamp.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

from config import DEFAULT_ALERT_RULES, AlertRuleConfig, MONITORING_ZONES
from modules.drone_simulator import TelemetryRecord


@dataclass
class TelemetryAnomaly:
    """Structured finding when drone telemetry violates safe patrol limits."""

    timestamp: str
    drone_id: str
    monitoring_zone: str
    anomaly_type: str
    details: str
    severity: str
    telemetry: Dict[str, Any]


def _parse_iso(ts: str) -> datetime:
    """Parse an ISO-8601 timestamp safely."""
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


class TelemetryProcessor:
    """Processes, validates, and aligns drone telemetry with video frames."""

    def __init__(self, rules: AlertRuleConfig = DEFAULT_ALERT_RULES) -> None:
        self.rules = rules

    def validate_record(self, record: TelemetryRecord) -> List[str]:
        """Return human-readable validation warnings for a telemetry record."""
        issues: List[str] = []
        if not record.drone_id:
            issues.append("Missing drone_id")
        if record.monitoring_zone not in MONITORING_ZONES:
            issues.append(f"Unknown monitoring_zone: {record.monitoring_zone}")
        if not (-90.0 <= record.latitude <= 90.0 and -180.0 <= record.longitude <= 180.0):
            issues.append("GPS coordinates out of valid bounds")
        if record.altitude_m < 0:
            issues.append("Negative altitude reported")
        if not (0.0 <= record.battery_pct <= 100.0):
            issues.append("Battery percentage outside 0-100 range")
        return issues

    def detect_anomalies(self, records: List[TelemetryRecord]) -> List[TelemetryAnomaly]:
        """
        Inspect telemetry records and return any abnormal drone states:
        - Unexpectedly low or high patrol altitude while airborne
        - Critical low battery
        - Offline or degraded camera during active patrol
        """
        anomalies: List[TelemetryAnomaly] = []

        for rec in records:
            reasons: List[str] = []
            severity = "Medium"

            is_airborne = rec.flight_status in ("patrolling", "hovering", "returning_to_dock", "alert_hold")

            if is_airborne and rec.altitude_m < self.rules.min_patrol_altitude_m:
                reasons.append(
                    f"Airborne altitude {rec.altitude_m:.1f}m below safe floor "
                    f"({self.rules.min_patrol_altitude_m:.1f}m)"
                )
                severity = "High"
            elif is_airborne and rec.altitude_m > self.rules.max_patrol_altitude_m:
                reasons.append(
                    f"Airborne altitude {rec.altitude_m:.1f}m exceeds ceiling "
                    f"({self.rules.max_patrol_altitude_m:.1f}m)"
                )
                severity = "High"

            if rec.battery_pct < self.rules.min_battery_pct:
                reasons.append(
                    f"Battery critically low at {rec.battery_pct:.1f}% "
                    f"(threshold {self.rules.min_battery_pct:.1f}%)"
                )
                severity = "High"

            if rec.camera_status in ("offline", "degraded") and is_airborne:
                reasons.append(f"Camera status '{rec.camera_status}' during active patrol")
                if rec.camera_status == "offline":
                    severity = "High"

            if reasons:
                anomalies.append(
                    TelemetryAnomaly(
                        timestamp=rec.timestamp,
                        drone_id=rec.drone_id,
                        monitoring_zone=rec.monitoring_zone,
                        anomaly_type="abnormal_drone_telemetry",
                        details="; ".join(reasons) + " [SIMULATED TELEMETRY]",
                        severity=severity,
                        telemetry=rec.to_dict(),
                    )
                )

        return anomalies

    def align_frame_to_telemetry(
        self,
        frame_timestamp: str,
        telemetry_records: List[TelemetryRecord],
        max_delta_seconds: float = 300.0,
    ) -> Optional[TelemetryRecord]:
        """
        Associate a video frame timestamp with the closest telemetry record.

        Returns None if telemetry_records is empty or the closest record exceeds
        max_delta_seconds.
        """
        if not telemetry_records:
            return None

        target_dt = _parse_iso(frame_timestamp)
        best_rec: Optional[TelemetryRecord] = None
        best_diff = float("inf")

        for rec in telemetry_records:
            diff = abs((_parse_iso(rec.timestamp) - target_dt).total_seconds())
            if diff < best_diff:
                best_diff = diff
                best_rec = rec

        if best_rec is not None and best_diff <= max_delta_seconds:
            return best_rec
        return None
