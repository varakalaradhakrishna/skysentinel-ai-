"""Tests for SQLite Frame Indexing (indexing, duplicate prevention, timestamp/object search, alert evidence)."""

from __future__ import annotations

from database.db_manager import DBManager


def test_frame_indexing_and_duplicate_prevention(temp_db: DBManager) -> None:
    sid = temp_db.create_session("Index Test", "FLYT-DOCK-01", "clip.mp4", "2026-12-01T09:00:00")
    inserted_first = temp_db.insert_frame(
        frame_id="FRM-001",
        session_id=sid,
        frame_index=0,
        frame_hash="abc123hash",
        timestamp="2026-12-01T09:00:00",
        image_path="/tmp/frm1.jpg",
        vlm_caption="truck at gate",
    )
    inserted_dup = temp_db.insert_frame(
        frame_id="FRM-002",
        session_id=sid,
        frame_index=1,
        frame_hash="abc123hash",  # identical hash in same session
        timestamp="2026-12-01T09:00:05",
        image_path="/tmp/frm2.jpg",
        ignore_duplicate=True,
    )
    assert inserted_first is True
    assert inserted_dup is False
    assert len(temp_db.search_frames(session_id=sid)) == 1


def test_timestamp_object_and_alert_evidence_queries(temp_db: DBManager) -> None:
    sid = temp_db.create_session("Query Test", "FLYT-DOCK-01", "clip.mp4", "2026-12-01T08:00:00")
    temp_db.insert_frame("FRM-A", sid, 0, "ha", "2026-12-01T08:00:00", "/tmp/a.jpg", vlm_caption="blue truck")
    temp_db.insert_frame("FRM-B", sid, 1, "hb", "2026-12-01T12:00:00", "/tmp/b.jpg", vlm_caption="person near gate")

    temp_db.insert_detections(sid, "FRM-A", [
        {"object_category": "truck", "raw_label": "truck", "confidence": 0.9, "bbox": (0, 0, 10, 10), "color_hint": "blue", "description": "blue truck"}
    ])
    temp_db.insert_detections(sid, "FRM-B", [
        {"object_category": "person", "raw_label": "person", "confidence": 0.85, "bbox": (0, 0, 10, 10), "color_hint": "black", "description": "person"}
    ])

    temp_db.insert_event({
        "event_id": "EVT-1",
        "session_id": sid,
        "frame_id": "FRM-A",
        "timestamp": "2026-12-01T08:00:00",
        "object_category": "truck",
        "object_description": "blue truck",
        "location": "Main Gate",
        "confidence": 0.9,
        "event_type": "observation",
        "appearance_count": 1,
    })
    temp_db.insert_event({
        "event_id": "EVT-2",
        "session_id": sid,
        "frame_id": "FRM-B",
        "timestamp": "2026-12-01T12:00:00",
        "object_category": "person",
        "object_description": "person",
        "location": "Garage",
        "confidence": 0.85,
        "event_type": "observation",
        "appearance_count": 1,
    })

    temp_db.insert_alert({
        "alert_id": "ALT-TEST1",
        "session_id": sid,
        "frame_id": "FRM-B",
        "event_id": "EVT-2",
        "rule_id": "R1_TEST",
        "alert_type": "Test Alert",
        "severity": "High",
        "timestamp": "2026-12-01T12:00:00",
        "location": "Garage",
        "reason": "Test alert reason",
        "evidence": [{"frame_id": "FRM-A"}, {"frame_id": "FRM-B"}],
        "recommended_action": "Review frames",
    })

    # Object search
    trucks = temp_db.get_truck_detections(session_id=sid)
    persons = temp_db.get_person_detections(session_id=sid)
    assert len(trucks) == 1 and trucks[0]["frame_id"] == "FRM-A"
    assert len(persons) == 1 and persons[0]["frame_id"] == "FRM-B"

    # Timestamp range search
    mid_events = temp_db.get_events_between("2026-12-01T11:00:00", "2026-12-01T13:00:00", session_id=sid)
    assert len(mid_events) == 1 and mid_events[0]["event_id"] == "EVT-2"

    # Location search
    gate_events = temp_db.get_events_near_location("Main Gate", session_id=sid)
    assert len(gate_events) == 1 and gate_events[0]["frame_id"] == "FRM-A"

    # Alert evidence retrieval
    alert_frames = temp_db.get_frames_for_alert("ALT-TEST1")
    assert [f["frame_id"] for f in alert_frames] == ["FRM-A", "FRM-B"]
