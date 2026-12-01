"""
Drone Simulation Engine for SkySentinel AI.

Generates realistic, clearly labeled [SIMULATED] telemetry streams for a
docked autonomous security drone patrolling a fixed property across four
monitoring zones: Main Gate, Garage, Rear Entrance, and Parking Area.

NOTE: All coordinates, flight states, and sensor readings are simulated.
No physical drone connection is claimed.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from config import DOCK_COORDS, DRONE_ID, MONITORING_ZONES


@dataclass
class TelemetryRecord:
    """Represents a single simulated drone telemetry reading."""

    timestamp: str
    drone_id: str
    latitude: float
    longitude: float
    altitude_m: float
    monitoring_zone: str
    flight_status: str
    camera_status: str
    battery_pct: float
    is_simulated: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """Convert the telemetry record into a plain dictionary."""
        return asdict(self)


class DroneSimulator:
    """
    Simulates a docked security drone's daily patrol telemetry.

    Supports both:
    - Full-day patrol schedules with realistic daytime & nighttime scenarios.
    - Frame-aligned telemetry generation for uploaded or sample videos.
    """

    ZONE_ORDER: List[str] = ["Main Gate", "Garage", "Rear Entrance", "Parking Area"]

    def __init__(
        self,
        drone_id: str = DRONE_ID,
        seed: int = 42,
    ) -> None:
        self.drone_id = drone_id
        self.rng = random.Random(seed)

    def _zone_position(
        self,
        zone_name: str,
        jitter_deg: float = 0.00003,
        altitude_offset: float = 0.0,
    ) -> tuple[float, float, float]:
        """Return simulated lat/lon/altitude near the requested property zone."""
        zone = MONITORING_ZONES.get(zone_name)
        if not zone:
            base_lat, base_lon = DOCK_COORDS
            base_alt = 0.0
        else:
            base_lat = float(zone["lat"])
            base_lon = float(zone["lon"])
            base_alt = float(zone["patrol_altitude_m"])

        lat = round(base_lat + self.rng.uniform(-jitter_deg, jitter_deg), 6)
        lon = round(base_lon + self.rng.uniform(-jitter_deg, jitter_deg), 6)
        alt = round(max(0.0, base_alt + altitude_offset + self.rng.uniform(-0.8, 0.8)), 2)
        return lat, lon, alt

    def generate_day_telemetry(
        self,
        base_date: Optional[str] = None,
        interval_minutes: int = 15,
        include_anomaly: bool = True,
    ) -> List[TelemetryRecord]:
        """
        Generate a 24-hour simulated telemetry timeline (clearly marked SIMULATED).

        Args:
            base_date: Date string in YYYY-MM-DD format. Defaults to today.
            interval_minutes: Sampling step across the 24-hour shift.
            include_anomaly: If True, injects one realistic abnormal telemetry
                window (altitude drop + degraded camera) for Rule 6 testing.
        """
        if base_date:
            start_dt = datetime.strptime(base_date, "%Y-%m-%d")
        else:
            now = datetime.now()
            start_dt = now.replace(hour=0, minute=0, second=0, microsecond=0)

        total_steps = max(1, (24 * 60) // interval_minutes)
        records: List[TelemetryRecord] = []

        for step in range(total_steps):
            ts = start_dt + timedelta(minutes=step * interval_minutes)
            hour = ts.hour

            # Simulate scheduled patrol bursts every hour, docked in between
            is_patrol_slot = (ts.minute % 30 == 0) or (hour in (0, 1, 10, 14, 18))
            zone = self.ZONE_ORDER[step % len(self.ZONE_ORDER)]

            if is_patrol_slot:
                flight_status = "hovering" if step % 4 == 0 else "patrolling"
                camera_status = "recording"
                lat, lon, alt = self._zone_position(zone)
                battery = round(max(25.0, 98.0 - (step % 6) * 8.5), 1)
            else:
                flight_status = "docked"
                camera_status = "online"
                lat, lon = DOCK_COORDS
                alt = 0.0
                battery = 100.0

            # Optional simulated telemetry anomaly around 03:30 for alert demo
            if include_anomaly and hour == 3 and ts.minute == 30:
                zone = "Rear Entrance"
                flight_status = "patrolling"
                camera_status = "degraded"
                lat, lon, _ = self._zone_position(zone)
                alt = 4.2  # Abnormal low altitude (< 10 m patrol floor)
                battery = 14.5  # Critical low battery (< 20%)

            records.append(
                TelemetryRecord(
                    timestamp=ts.isoformat(timespec="seconds"),
                    drone_id=self.drone_id,
                    latitude=lat,
                    longitude=lon,
                    altitude_m=alt,
                    monitoring_zone=zone,
                    flight_status=flight_status,
                    camera_status=camera_status,
                    battery_pct=battery,
                    is_simulated=True,
                )
            )

        return records

    def generate_for_timestamps(
        self,
        timestamps: List[str],
        zone_sequence: Optional[List[str]] = None,
        flight_status: str = "patrolling",
        camera_status: str = "recording",
        inject_anomaly_at_index: Optional[int] = None,
    ) -> List[TelemetryRecord]:
        """
        Generate simulated telemetry aligned 1-to-1 with video frame timestamps.

        Args:
            timestamps: List of ISO timestamp strings corresponding to frames.
            zone_sequence: Optional explicit zone per frame; cycles through all 4
                property zones smoothly if omitted.
            flight_status: Active flight state during recording.
            camera_status: Camera operational state.
            inject_anomaly_at_index: Optional frame index to simulate abnormal
                drone altitude/battery/camera state.
        """
        records: List[TelemetryRecord] = []
        total = max(1, len(timestamps))

        for idx, ts in enumerate(timestamps):
            if zone_sequence and idx < len(zone_sequence):
                zone = zone_sequence[idx]
            else:
                # Spend blocks of consecutive frames per zone for realistic patrol sweep
                zone_idx = min(len(self.ZONE_ORDER) - 1, (idx * len(self.ZONE_ORDER)) // total)
                zone = self.ZONE_ORDER[zone_idx]

            lat, lon, alt = self._zone_position(zone)
            battery = round(max(22.0, 96.0 - (idx / total) * 18.0 + math.sin(idx) * 0.2), 1)
            cur_status = flight_status
            cur_cam = camera_status

            if inject_anomaly_at_index is not None and idx == inject_anomaly_at_index:
                alt = 3.5
                battery = 12.0
                cur_cam = "offline"
                cur_status = "alert_hold"

            records.append(
                TelemetryRecord(
                    timestamp=ts,
                    drone_id=self.drone_id,
                    latitude=lat,
                    longitude=lon,
                    altitude_m=alt,
                    monitoring_zone=zone,
                    flight_status=cur_status,
                    camera_status=cur_cam,
                    battery_pct=battery,
                    is_simulated=True,
                )
            )

        return records
