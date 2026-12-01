"""
End-to-End Video & Shift Processing Pipeline for SkySentinel AI.

Coordinates VideoProcessor, DroneSimulator, TelemetryProcessor, VisionAnalyzer,
DBManager, EventManager, SecurityAlertEngine, and SecurityAnalystAgent.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np

from config import DEFAULT_ALERT_RULES, DRONE_ID, SAMPLE_FRAMES_DIR, AlertRuleConfig
from database.db_manager import DBManager
from modules.alert_engine import SecurityAlertEngine
from modules.drone_simulator import DroneSimulator, TelemetryRecord
from modules.event_manager import EventManager
from modules.security_agent import SecurityAnalystAgent
from modules.telemetry_processor import TelemetryProcessor
from modules.video_processor import VideoProcessor
from modules.vision_analyzer import VisionAnalyzer


def process_video_session(
    video_path: str | Path,
    db: DBManager,
    session_name: Optional[str] = None,
    start_timestamp: Optional[str] = None,
    sample_interval_sec: float = 1.0,
    max_frames: int = 20,
    run_vlm: bool = True,
    zone_sequence: Optional[List[str]] = None,
    inject_telemetry_anomaly: bool = False,
    vision_analyzer: Optional[VisionAnalyzer] = None,
    alert_rules: AlertRuleConfig = DEFAULT_ALERT_RULES,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Any]:
    """
    Process a video file through the complete SkySentinel AI pipeline:
    1. Create monitoring session in SQLite
    2. Extract & deduplicate frames via OpenCV
    3. Generate & align simulated drone telemetry
    4. Run YOLOv8n object detection + BLIP image captioning
    5. Index frames & detections into SQLite
    6. Log structured events & repeated appearance counts
    7. Evaluate security & telemetry alert rules
    8. Generate grounded one-sentence video summary
    """
    start_ts = start_timestamp or datetime.now().replace(microsecond=0).isoformat(timespec="seconds")
    src_name = Path(video_path).name
    sid = db.create_session(
        session_name=session_name or f"Patrol: {src_name}",
        drone_id=DRONE_ID,
        video_source=str(video_path),
        started_at=start_ts,
        is_simulated=True,
    )

    vp = VideoProcessor()
    extracted = vp.extract_frames(
        video_path=video_path,
        session_id=sid,
        start_timestamp=start_ts,
        sample_interval_sec=sample_interval_sec,
        max_frames=max_frames,
        deduplicate=True,
    )

    sim = DroneSimulator(drone_id=DRONE_ID)
    anomaly_idx = len(extracted) // 2 if (inject_telemetry_anomaly and extracted) else None
    telemetry_records = sim.generate_for_timestamps(
        timestamps=[f.timestamp for f in extracted],
        zone_sequence=zone_sequence,
        inject_anomaly_at_index=anomaly_idx,
    )

    tel_proc = TelemetryProcessor(alert_rules)
    anomalies = tel_proc.detect_anomalies(telemetry_records)
    anomalous_ts = {a.timestamp for a in anomalies}

    tel_dicts = []
    for rec in telemetry_records:
        d = rec.to_dict()
        d["is_anomalous"] = rec.timestamp in anomalous_ts
        tel_dicts.append(d)

    tel_ids = db.insert_telemetry(session_id=sid, records=tel_dicts)
    telemetry_id_map = {rec.timestamp: tid for rec, tid in zip(telemetry_records, tel_ids)}

    va = vision_analyzer or VisionAnalyzer()
    event_mgr = EventManager(db=db, telemetry_processor=tel_proc)

    indexed_count = 0
    all_events: List[Dict[str, Any]] = []
    modes_seen: set[str] = set()

    total = len(extracted)
    for idx, frm in enumerate(extracted):
        if progress_callback:
            progress_callback(idx + 1, total, f"Analyzing {frm.frame_id} ({frm.timestamp})")

        vres = va.analyze_frame(
            image_path=frm.image_path,
            frame_id=frm.frame_id,
            run_vlm=run_vlm,
            save_annotated=True,
        )
        modes_seen.add(vres.processing_mode)

        inserted = db.insert_frame(
            frame_id=frm.frame_id,
            session_id=sid,
            frame_index=frm.frame_index,
            frame_hash=frm.frame_hash,
            timestamp=frm.timestamp,
            image_path=frm.image_path,
            annotated_path=vres.annotated_path,
            vlm_caption=vres.vlm_caption,
            processing_mode=vres.processing_mode,
            ignore_duplicate=True,
        )
        if not inserted:
            continue
        indexed_count += 1

        det_dicts = [d.to_dict() for d in vres.detections]
        db.insert_detections(session_id=sid, frame_id=frm.frame_id, detections=det_dicts)

        created_evs = event_mgr.log_frame_observations(
            session_id=sid,
            frame_id=frm.frame_id,
            timestamp=frm.timestamp,
            vision_result=vres,
            telemetry_records=telemetry_records,
            telemetry_id_map=telemetry_id_map,
        )
        all_events.extend(created_evs)

    alert_engine = SecurityAlertEngine(db=db, rules=alert_rules, telemetry_processor=tel_proc)
    alerts = alert_engine.evaluate_session(
        session_id=sid,
        events=all_events,
        telemetry_records=telemetry_records,
        persist=True,
    )

    summary = VisionAnalyzer.build_one_sentence_summary(
        events=all_events,
        alerts=alerts,
        total_frames=indexed_count,
    )
    end_ts = extracted[-1].timestamp if extracted else start_ts
    db.update_session_summary(session_id=sid, summary_text=summary, ended_at=end_ts)

    return {
        "session_id": sid,
        "frames_indexed": indexed_count,
        "events_logged": len(all_events),
        "alerts_triggered": len(alerts),
        "summary_text": summary,
        "processing_modes": sorted(modes_seen),
        "alerts": alerts,
    }


def _render_shift_preview_frame(
    output_path: Path,
    title: str,
    zone: str,
    timestamp: str,
    caption: str,
    night: bool = False,
) -> None:
    """Create a clearly labeled simulated preview image for shift demo frames."""
    bg = (18, 22, 32) if night else (46, 54, 64)
    img = np.full((360, 640, 3), bg, dtype=np.uint8)
    cv2.rectangle(img, (0, 220), (640, 360), (35, 38, 44) if night else (64, 68, 76), -1)
    cv2.putText(img, f"SKYSENTINEL [SIMULATED SHIFT] - {zone.upper()}", (20, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 220, 180), 2)
    cv2.putText(img, f"TIMESTAMP: {timestamp}", (20, 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 210, 210), 1)
    cv2.putText(img, f"SCENE: {caption[:58]}", (20, 328),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 225, 255), 1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), img)


def seed_simulated_day_shift(
    db: DBManager,
    base_date: str = "2026-12-01",
    auto_investigate: bool = True,
) -> str:
    """
    Create a realistic full-day simulated monitoring shift covering normal
    daytime activity, repeated blue truck appearances, restricted-zone vehicle
    entry, midnight Main Gate person/loitering, and abnormal telemetry.

    All records are explicitly marked as simulated (`is_simulated=1`).
    """
    sid = f"SES-SHIFT-{uuid.uuid4().hex[:6].upper()}"
    db.create_session(
        session_name=f"Simulated 24h Property Shift ({base_date})",
        drone_id=DRONE_ID,
        video_source="simulated_24h_patrol_scenario",
        started_at=f"{base_date}T00:00:00",
        session_id=sid,
        is_simulated=True,
    )

    sim = DroneSimulator(drone_id=DRONE_ID)
    day_tel = sim.generate_day_telemetry(base_date=base_date, interval_minutes=30, include_anomaly=True)

    # Specific key event scenarios across the 24h timeline
    scenarios = [
        {
            "ts": f"{base_date}T00:01:10",
            "zone": "Main Gate",
            "cat": "person",
            "desc": "person in dark jacket",
            "conf": 0.89,
            "caption": "[SIMULATED] Person standing near Main Gate barrier during midnight hours",
            "night": True,
        },
        {
            "ts": f"{base_date}T00:02:15",
            "zone": "Main Gate",
            "cat": "person",
            "desc": "person in dark jacket",
            "conf": 0.91,
            "caption": "[SIMULATED] Person still near Main Gate 65 seconds later",
            "night": True,
        },
        {
            "ts": f"{base_date}T08:30:00",
            "zone": "Parking Area",
            "cat": "car",
            "desc": "silver car",
            "conf": 0.92,
            "caption": "[SIMULATED] Silver sedan entering Parking Area during morning shift",
            "night": False,
        },
        {
            "ts": f"{base_date}T10:00:00",
            "zone": "Main Gate",
            "cat": "truck",
            "desc": "blue pickup truck",
            "conf": 0.94,
            "caption": "[SIMULATED] Blue pickup truck stopped at Main Gate entrance",
            "night": False,
        },
        {
            "ts": f"{base_date}T12:00:00",
            "zone": "Garage",
            "cat": "truck",
            "desc": "blue pickup truck",
            "conf": 0.91,
            "caption": "[SIMULATED] Blue pickup truck parked near Garage service bay",
            "night": False,
        },
        {
            "ts": f"{base_date}T14:15:00",
            "zone": "Rear Entrance",
            "cat": "truck",
            "desc": "white delivery truck",
            "conf": 0.88,
            "caption": "[SIMULATED] White truck entering restricted Rear Entrance corridor",
            "night": False,
        },
        {
            "ts": f"{base_date}T16:40:00",
            "zone": "Parking Area",
            "cat": "animal",
            "desc": "brown dog",
            "conf": 0.78,
            "caption": "[SIMULATED] Dog crossing open Parking Area perimeter",
            "night": False,
        },
    ]

    # Add aligned telemetry entries for exact scenario timestamps
    extra_tel = sim.generate_for_timestamps(
        timestamps=[s["ts"] for s in scenarios],
        zone_sequence=[s["zone"] for s in scenarios],
    )
    all_tel = day_tel + extra_tel
    tel_proc = TelemetryProcessor()
    anomalies = tel_proc.detect_anomalies(all_tel)
    anomalous_ts = {a.timestamp for a in anomalies}
    tel_dicts = []
    for rec in all_tel:
        d = rec.to_dict()
        d["is_anomalous"] = rec.timestamp in anomalous_ts
        tel_dicts.append(d)

    tel_ids = db.insert_telemetry(session_id=sid, records=tel_dicts)
    tel_id_map = {rec.timestamp: tid for rec, tid in zip(all_tel, tel_ids)}

    frame_dir = SAMPLE_FRAMES_DIR / sid
    seen_counts: Dict[tuple[str, str], int] = {}
    created_events: List[Dict[str, Any]] = []

    for idx, sc in enumerate(scenarios, start=1):
        fid = f"FRM-{sid[-6:]}-{idx:04d}"
        img_path = frame_dir / f"{fid}.jpg"
        _render_shift_preview_frame(
            output_path=img_path,
            title=sc["desc"],
            zone=sc["zone"],
            timestamp=sc["ts"],
            caption=sc["caption"],
            night=sc["night"],
        )
        frame_img = cv2.imread(str(img_path))
        fhash = VideoProcessor.compute_frame_hash(frame_img)

        db.insert_frame(
            frame_id=fid,
            session_id=sid,
            frame_index=idx * 30,
            frame_hash=fhash,
            timestamp=sc["ts"],
            image_path=str(img_path),
            annotated_path=str(img_path),
            vlm_caption=sc["caption"],
            processing_mode="simulated_shift",
        )
        db.insert_detections(
            session_id=sid,
            frame_id=fid,
            detections=[
                {
                    "object_category": sc["cat"],
                    "raw_label": sc["cat"],
                    "confidence": sc["conf"],
                    "bbox": (180, 120, 420, 280),
                    "color_hint": sc["desc"].split()[0],
                    "description": sc["desc"],
                    "is_fallback": True,
                }
            ],
        )

        key = (sc["cat"], sc["desc"])
        seen_counts[key] = seen_counts.get(key, 0) + 1
        app_count = seen_counts[key]
        ev = {
            "event_id": f"EVT-{uuid.uuid4().hex[:10].upper()}",
            "session_id": sid,
            "frame_id": fid,
            "telemetry_id": tel_id_map.get(sc["ts"]),
            "timestamp": sc["ts"],
            "object_category": sc["cat"],
            "object_description": sc["desc"],
            "location": sc["zone"],
            "confidence": sc["conf"],
            "event_type": "repeated_appearance" if app_count >= 2 else "observation",
            "appearance_count": app_count,
            "notes": f"Simulated shift scenario observation #{app_count} at {sc['zone']}.",
        }
        db.insert_event(ev)
        created_events.append(ev)

    alert_engine = SecurityAlertEngine(db=db, telemetry_processor=tel_proc)
    alerts = alert_engine.evaluate_session(
        session_id=sid,
        events=created_events,
        telemetry_records=all_tel,
        persist=True,
    )

    summary = VisionAnalyzer.build_one_sentence_summary(
        events=created_events,
        alerts=alerts,
        total_frames=len(scenarios),
    )
    db.update_session_summary(
        session_id=sid, summary_text=summary, ended_at=f"{base_date}T23:59:59"
    )

    if auto_investigate and alerts:
        agent = SecurityAnalystAgent(db=db)
        for al in alerts[:3]:
            agent.investigate_alert(alert_id=al["alert_id"], persist=True)

    return sid
