"""Tests for SecurityAlertEngine (midnight person, normal daytime activity, restricted zones, telemetry)."""

from __future__ import annotations

from database.db_manager import DBManager
from modules.alert_engine import SecurityAlertEngine
from modules.drone_simulator import DroneSimulator, TelemetryRecord


def _prep_frame(db: DBManager, sid: str, fid: str, ts: str) -> None:
    db.insert_frame(
        frame_id=fid,
        session_id=sid,
        frame_index=1,
        frame_hash=f"h-{fid}",
        timestamp=ts,
        image_path=f"/tmp/{fid}.jpg",
        vlm_caption="test frame",
    )


def test_normal_daytime_activity_does_not_trigger_alerts(temp_db: DBManager) -> None:
    sid = temp_db.create_session("Daytime Normal", "FLYT-DOCK-01", "day.mp4", "2026-12-01T11:00:00")
    _prep_frame(temp_db, sid, "FRM-DAY-1", "2026-12-01T11:00:00")
    _prep_frame(temp_db, sid, "FRM-DAY-2", "2026-12-01T11:10:00")

    sim = DroneSimulator()
    tel = sim.generate_for_timestamps(
        ["2026-12-01T11:00:00", "2026-12-01T11:10:00"],
        zone_sequence=["Main Gate", "Parking Area"],
    )
    temp_db.insert_telemetry(sid, [t.to_dict() for t in tel])

    events = [
        {
            "event_id": "EVT-D1",
            "session_id": sid,
            "frame_id": "FRM-DAY-1",
            "timestamp": "2026-12-01T11:00:00",
            "object_category": "car",
            "object_description": "silver sedan",
            "location": "Main Gate",
            "confidence": 0.90,
            "event_type": "observation",
            "appearance_count": 1,
        },
        {
            "event_id": "EVT-D2",
            "session_id": sid,
            "frame_id": "FRM-DAY-2",
            "timestamp": "2026-12-01T11:10:00",
            "object_category": "person",
            "object_description": "person in vest",
            "location": "Parking Area",
            "confidence": 0.88,
            "event_type": "observation",
            "appearance_count": 1,
        },
    ]
    for ev in events:
        temp_db.insert_event(ev)

    engine = SecurityAlertEngine(db=temp_db)
    alerts = engine.evaluate_session(session_id=sid, events=events, telemetry_records=tel)
    assert alerts == []


def test_midnight_person_and_loitering_alerts(temp_db: DBManager) -> None:
    sid = temp_db.create_session("Midnight Alert", "FLYT-DOCK-01", "night.mp4", "2026-12-01T00:01:00")
    _prep_frame(temp_db, sid, "FRM-N1", "2026-12-01T00:01:00")
    _prep_frame(temp_db, sid, "FRM-N2", "2026-12-01T00:02:10")

    tel = DroneSimulator().generate_for_timestamps(
        ["2026-12-01T00:01:00", "2026-12-01T00:02:10"],
        zone_sequence=["Main Gate", "Main Gate"],
    )
    events = [
        {
            "event_id": "EVT-N1",
            "session_id": sid,
            "frame_id": "FRM-N1",
            "timestamp": "2026-12-01T00:01:00",
            "object_category": "person",
            "object_description": "person in dark jacket",
            "location": "Main Gate",
            "confidence": 0.92,
            "event_type": "observation",
            "appearance_count": 1,
        },
        {
            "event_id": "EVT-N2",
            "session_id": sid,
            "frame_id": "FRM-N2",
            "timestamp": "2026-12-01T00:02:10",
            "object_category": "person",
            "object_description": "person in dark jacket",
            "location": "Main Gate",
            "confidence": 0.91,
            "event_type": "observation",
            "appearance_count": 2,
        },
    ]
    for ev in events:
        temp_db.insert_event(ev)

    engine = SecurityAlertEngine(db=temp_db)
    alerts = engine.evaluate_session(session_id=sid, events=events, telemetry_records=tel)
    rule_ids = {a["rule_id"] for a in alerts}
    assert "R1_MIDNIGHT_MAIN_GATE_PERSON" in rule_ids
    assert "R2_RESTRICTED_AREA_LOITERING" in rule_ids
    assert all(a["severity"] == "High" for a in alerts)


def test_restricted_area_vehicle_and_abnormal_telemetry_alerts(temp_db: DBManager) -> None:
    sid = temp_db.create_session("Restricted Zone", "FLYT-DOCK-01", "rear.mp4", "2026-12-01T14:00:00")
    _prep_frame(temp_db, sid, "FRM-R1", "2026-12-01T14:00:00")

    tel = [
        TelemetryRecord(
            timestamp="2026-12-01T14:00:00",
            drone_id="FLYT-DOCK-01",
            latitude=37.42155,
            longitude=-122.08350,
            altitude_m=3.0,  # Abnormal low altitude
            monitoring_zone="Rear Entrance",
            flight_status="patrolling",
            camera_status="degraded",
            battery_pct=15.0,
            is_simulated=True,
        )
    ]
    events = [
        {
            "event_id": "EVT-R1",
            "session_id": sid,
            "frame_id": "FRM-R1",
            "timestamp": "2026-12-01T14:00:00",
            "object_category": "truck",
            "object_description": "white truck",
            "location": "Rear Entrance",
            "confidence": 0.87,
            "event_type": "observation",
            "appearance_count": 1,
        }
    ]
    temp_db.insert_event(events[0])

    engine = SecurityAlertEngine(db=temp_db)
    alerts = engine.evaluate_session(session_id=sid, events=events, telemetry_records=tel)
    rule_ids = {a["rule_id"] for a in alerts}
    assert "R3_RESTRICTED_ZONE_VEHICLE" in rule_ids
    assert "R6_ABNORMAL_TELEMETRY" in rule_ids
