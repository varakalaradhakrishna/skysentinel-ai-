"""Tests for EventManager (vehicle event logging & repeated appearance counting)."""

from __future__ import annotations

from database.db_manager import DBManager
from modules.drone_simulator import DroneSimulator
from modules.event_manager import EventManager
from modules.object_detector import DetectedObject
from modules.vision_analyzer import FrameVisionResult


def _seed_frame(db: DBManager, sid: str, fid: str, fhash: str, ts: str) -> None:
    db.insert_frame(
        frame_id=fid,
        session_id=sid,
        frame_index=1,
        frame_hash=fhash,
        timestamp=ts,
        image_path=f"/tmp/{fid}.jpg",
        vlm_caption="blue truck near gate",
        processing_mode="real_ai",
    )


def test_vehicle_event_logging_and_repeated_appearance_counting(temp_db: DBManager) -> None:
    sid = temp_db.create_session("Vehicle Test", "FLYT-DOCK-01", "test.mp4", "2026-12-01T10:00:00")
    sim = DroneSimulator()
    tel_records = sim.generate_for_timestamps(
        timestamps=["2026-12-01T10:00:00", "2026-12-01T14:00:00"],
        zone_sequence=["Main Gate", "Main Gate"],
    )
    tel_ids = temp_db.insert_telemetry(sid, [r.to_dict() for r in tel_records])
    tel_map = {r.timestamp: tid for r, tid in zip(tel_records, tel_ids)}

    _seed_frame(temp_db, sid, "FRM-0001", "hash1", "2026-12-01T10:00:00")
    _seed_frame(temp_db, sid, "FRM-0002", "hash2", "2026-12-01T14:00:00")

    mgr = EventManager(db=temp_db)
    det1 = DetectedObject("FRM-0001", "truck", "truck", 0.91, (10, 10, 100, 100), "blue", "blue truck")
    det2 = DetectedObject("FRM-0002", "truck", "truck", 0.93, (12, 10, 105, 100), "blue", "blue truck")

    evs1 = mgr.log_frame_observations(
        session_id=sid,
        frame_id="FRM-0001",
        timestamp="2026-12-01T10:00:00",
        vision_result=FrameVisionResult("FRM-0001", [det1], "blue truck at gate", None, "real_ai", "OK"),
        telemetry_records=tel_records,
        telemetry_id_map=tel_map,
    )
    evs2 = mgr.log_frame_observations(
        session_id=sid,
        frame_id="FRM-0002",
        timestamp="2026-12-01T14:00:00",
        vision_result=FrameVisionResult("FRM-0002", [det2], "blue truck at gate", None, "real_ai", "OK"),
        telemetry_records=tel_records,
        telemetry_id_map=tel_map,
    )

    assert len(evs1) == 1
    assert evs1[0]["object_category"] == "truck"
    assert evs1[0]["location"] == "Main Gate"
    assert evs1[0]["appearance_count"] == 1
    assert evs1[0]["event_type"] == "observation"

    assert len(evs2) == 1
    assert evs2[0]["appearance_count"] == 2
    assert evs2[0]["event_type"] == "repeated_appearance"
    assert "not guaranteed physical" in evs2[0]["notes"].lower()

    repeated = temp_db.get_repeated_appearances(min_count=2, session_id=sid)
    assert len(repeated) == 1
    assert repeated[0]["observation_count"] == 2
