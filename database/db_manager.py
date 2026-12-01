"""
SQLite Frame Indexing & Persistence Manager for SkySentinel AI.

Manages all 8 core database tables, thread-safe connections with WAL mode,
duplicate frame prevention via SHA-256 frame hashes, and parameterized queries
for Frame Explorer, Event Intelligence, Security Alerts, and AI Agents.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from config import DB_PATH, ensure_directories

SCHEMA_FILE = Path(__file__).resolve().parent / "schema.sql"


def _utc_now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


class DBManager:
    """Thread-safe SQLite database manager for SkySentinel AI."""

    def __init__(self, db_path: str | Path = DB_PATH) -> None:
        ensure_directories()
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a configured SQLite connection with foreign keys and Row factory."""
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize_schema(self) -> None:
        """Create all 8 tables and indexes from schema.sql."""
        sql_script = SCHEMA_FILE.read_text(encoding="utf-8")
        with self.connect() as conn:
            conn.executescript(sql_script)

    # ------------------------------------------------------------------
    # Monitoring Sessions
    # ------------------------------------------------------------------
    def create_session(
        self,
        session_name: str,
        drone_id: str,
        video_source: str,
        started_at: Optional[str] = None,
        session_id: Optional[str] = None,
        is_simulated: bool = True,
    ) -> str:
        """Create a new monitoring session and return its session_id."""
        sid = session_id or f"SES-{uuid.uuid4().hex[:8].upper()}"
        now = _utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO monitoring_sessions (
                    session_id, session_name, drone_id, video_source,
                    started_at, status, is_simulated, created_at
                ) VALUES (?, ?, ?, ?, ?, 'active', ?, ?)
                """,
                (sid, session_name, drone_id, video_source, started_at or now, int(is_simulated), now),
            )
        return sid

    def update_session_summary(
        self,
        session_id: str,
        summary_text: str,
        ended_at: Optional[str] = None,
        status: str = "completed",
    ) -> None:
        """Update session completion status and grounded one-sentence summary."""
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE monitoring_sessions
                SET summary_text = ?, ended_at = ?, status = ?
                WHERE session_id = ?
                """,
                (summary_text, ended_at or _utc_now_iso(), status, session_id),
            )

    def list_sessions(self) -> List[Dict[str, Any]]:
        """Return all monitoring sessions ordered newest first."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM monitoring_sessions ORDER BY created_at DESC, rowid DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Fetch a single monitoring session by ID."""
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM monitoring_sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            return dict(row) if row else None

    # ------------------------------------------------------------------
    # Frames & Detected Objects (with Duplicate Frame Prevention)
    # ------------------------------------------------------------------
    def insert_frame(
        self,
        frame_id: str,
        session_id: str,
        frame_index: int,
        frame_hash: str,
        timestamp: str,
        image_path: str,
        annotated_path: Optional[str] = None,
        vlm_caption: Optional[str] = None,
        processing_mode: str = "real_ai",
        ignore_duplicate: bool = True,
    ) -> bool:
        """
        Insert a video frame record.

        Prevents duplicate frames (same session_id + frame_hash).
        Returns True if inserted, False if duplicate was skipped.
        """
        with self.connect() as conn:
            existing = conn.execute(
                "SELECT frame_id FROM frames WHERE session_id = ? AND frame_hash = ?",
                (session_id, frame_hash),
            ).fetchone()
            if existing is not None:
                if ignore_duplicate:
                    return False
                raise ValueError(
                    f"Duplicate frame hash detected in session {session_id}: {frame_hash}"
                )

            conn.execute(
                """
                INSERT INTO frames (
                    frame_id, session_id, frame_index, frame_hash, timestamp,
                    image_path, annotated_path, vlm_caption, processing_mode, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    frame_id,
                    session_id,
                    frame_index,
                    frame_hash,
                    timestamp,
                    image_path,
                    annotated_path,
                    vlm_caption,
                    processing_mode,
                    _utc_now_iso(),
                ),
            )
            return True

    def insert_frames_bulk(self, frame_rows: List[Tuple[Any, ...]]) -> int:
        """
        High-speed bulk frame insertion used by scalability benchmarking.
        Expects tuples of:
        (frame_id, session_id, frame_index, frame_hash, timestamp,
         image_path, annotated_path, vlm_caption, processing_mode, created_at)
        """
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT OR IGNORE INTO frames (
                    frame_id, session_id, frame_index, frame_hash, timestamp,
                    image_path, annotated_path, vlm_caption, processing_mode, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                frame_rows,
            )
            return conn.total_changes

    def insert_detections(
        self,
        session_id: str,
        frame_id: str,
        detections: List[Dict[str, Any]],
    ) -> List[str]:
        """Insert detected objects for a frame and return generated detection_ids."""
        ids: List[str] = []
        if not detections:
            return ids

        with self.connect() as conn:
            for det in detections:
                det_id = det.get("detection_id") or f"DET-{uuid.uuid4().hex[:10].upper()}"
                bbox = det.get("bbox", (0, 0, 0, 0))
                x1 = det.get("bbox_x1", bbox[0])
                y1 = det.get("bbox_y1", bbox[1])
                x2 = det.get("bbox_x2", bbox[2])
                y2 = det.get("bbox_y2", bbox[3])
                conn.execute(
                    """
                    INSERT INTO detected_objects (
                        detection_id, frame_id, session_id, object_category, raw_label,
                        confidence, bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                        color_hint, description, is_fallback
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        det_id,
                        frame_id,
                        session_id,
                        det["object_category"],
                        det.get("raw_label", det["object_category"]),
                        float(det["confidence"]),
                        int(x1),
                        int(y1),
                        int(x2),
                        int(y2),
                        det.get("color_hint", "unknown"),
                        det["description"],
                        int(bool(det.get("is_fallback", False))),
                    ),
                )
                ids.append(det_id)
        return ids

    # ------------------------------------------------------------------
    # Telemetry, Events, Alerts, Investigations, Agent Memory
    # ------------------------------------------------------------------
    def insert_telemetry(
        self,
        session_id: str,
        records: List[Dict[str, Any]],
    ) -> List[str]:
        """Insert telemetry rows and return telemetry_ids."""
        ids: List[str] = []
        with self.connect() as conn:
            for rec in records:
                tid = rec.get("telemetry_id") or f"TEL-{uuid.uuid4().hex[:10].upper()}"
                conn.execute(
                    """
                    INSERT INTO telemetry (
                        telemetry_id, session_id, drone_id, timestamp, latitude, longitude,
                        altitude_m, monitoring_zone, flight_status, camera_status,
                        battery_pct, is_simulated, is_anomalous
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        tid,
                        session_id,
                        rec["drone_id"],
                        rec["timestamp"],
                        float(rec["latitude"]),
                        float(rec["longitude"]),
                        float(rec["altitude_m"]),
                        rec["monitoring_zone"],
                        rec["flight_status"],
                        rec["camera_status"],
                        float(rec["battery_pct"]),
                        int(bool(rec.get("is_simulated", True))),
                        int(bool(rec.get("is_anomalous", False))),
                    ),
                )
                ids.append(tid)
        return ids

    def insert_event(self, event: Dict[str, Any]) -> str:
        """Insert a security/observation event and return event_id."""
        eid = event.get("event_id") or f"EVT-{uuid.uuid4().hex[:10].upper()}"
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO events (
                    event_id, session_id, frame_id, telemetry_id, timestamp,
                    object_category, object_description, location, confidence,
                    event_type, appearance_count, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eid,
                    event["session_id"],
                    event.get("frame_id"),
                    event.get("telemetry_id"),
                    event["timestamp"],
                    event["object_category"],
                    event["object_description"],
                    event["location"],
                    float(event.get("confidence", 0.0)),
                    event.get("event_type", "observation"),
                    int(event.get("appearance_count", 1)),
                    event.get("notes", ""),
                ),
            )
        return eid

    def insert_alert(self, alert: Dict[str, Any]) -> str:
        """Insert a security alert and return alert_id."""
        aid = alert.get("alert_id") or f"ALT-{uuid.uuid4().hex[:8].upper()}"
        evidence = alert.get("evidence", [])
        evidence_json = json.dumps(evidence) if not isinstance(evidence, str) else evidence
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO alerts (
                    alert_id, session_id, frame_id, event_id, telemetry_id,
                    rule_id, alert_type, severity, timestamp, location,
                    reason, evidence_json, recommended_action, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    aid,
                    alert["session_id"],
                    alert.get("frame_id"),
                    alert.get("event_id"),
                    alert.get("telemetry_id"),
                    alert["rule_id"],
                    alert["alert_type"],
                    alert["severity"],
                    alert["timestamp"],
                    alert["location"],
                    alert["reason"],
                    evidence_json,
                    alert["recommended_action"],
                    alert.get("status", "open"),
                    _utc_now_iso(),
                ),
            )
        return aid

    def insert_investigation(self, inv: Dict[str, Any]) -> str:
        """Persist a Contextual Security Investigation report."""
        inv_id = inv.get("investigation_id") or f"INV-{uuid.uuid4().hex[:8].upper()}"
        frames_json = json.dumps(inv.get("supporting_frames", []))
        rules_json = json.dumps(inv.get("rules_evaluated", []))
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO investigations (
                    investigation_id, alert_id, session_id,
                    confirmed_observations, possible_interpretations,
                    supporting_frames_json, telemetry_summary,
                    rules_evaluated_json, recommended_action, agent_mode, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    inv_id,
                    inv["alert_id"],
                    inv["session_id"],
                    inv["confirmed_observations"],
                    inv["possible_interpretations"],
                    frames_json,
                    inv["telemetry_summary"],
                    rules_json,
                    inv["recommended_action"],
                    inv.get("agent_mode", "langchain_local"),
                    _utc_now_iso(),
                ),
            )
            conn.execute(
                "UPDATE alerts SET status = 'investigated' WHERE alert_id = ?",
                (inv["alert_id"],),
            )
        return inv_id

    def add_memory_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        session_id: Optional[str] = None,
        cited_frames: Optional[List[str]] = None,
        sql_executed: Optional[str] = None,
    ) -> str:
        """Store a conversation turn in agent_memory for follow-up context."""
        mid = f"MEM-{uuid.uuid4().hex[:10].upper()}"
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO agent_memory (
                    memory_id, conversation_id, session_id, role, content,
                    cited_frames_json, sql_executed, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mid,
                    conversation_id,
                    session_id,
                    role,
                    content,
                    json.dumps(cited_frames or []),
                    sql_executed,
                    _utc_now_iso(),
                ),
            )
        return mid

    def get_conversation_memory(
        self, conversation_id: str, limit: int = 12
    ) -> List[Dict[str, Any]]:
        """Retrieve recent messages for a conversation in chronological order."""
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM (
                    SELECT rowid AS _rid, * FROM agent_memory
                    WHERE conversation_id = ?
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                ) sub ORDER BY created_at ASC, _rid ASC
                """,
                (conversation_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Required Assignment Queries (Section 8)
    # ------------------------------------------------------------------
    def get_detections_by_category(
        self, category: str, session_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Return all detections of a given category (e.g., 'truck', 'person') with frame metadata."""
        sql = """
            SELECT d.*, f.timestamp, f.image_path, f.annotated_path, f.vlm_caption
            FROM detected_objects d
            JOIN frames f ON d.frame_id = f.frame_id
            WHERE LOWER(d.object_category) = LOWER(?)
        """
        params: List[Any] = [category]
        if session_id:
            sql += " AND d.session_id = ?"
            params.append(session_id)
        sql += " ORDER BY f.timestamp ASC"

        with self.connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def get_truck_detections(self, session_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Required query: All truck detections."""
        return self.get_detections_by_category("truck", session_id=session_id)

    def get_person_detections(self, session_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Required query: All person detections."""
        return self.get_detections_by_category("person", session_id=session_id)

    def get_events_between(
        self, start_ts: str, end_ts: str, session_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Required query: Events between two ISO timestamps."""
        sql = """
            SELECT * FROM events
            WHERE timestamp >= ? AND timestamp <= ?
        """
        params: List[Any] = [start_ts, end_ts]
        if session_id:
            sql += " AND session_id = ?"
            params.append(session_id)
        sql += " ORDER BY timestamp ASC"
        with self.connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def get_events_near_location(
        self, location: str = "Main Gate", session_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Required query: Events near a given zone (default: Main Gate)."""
        sql = "SELECT * FROM events WHERE LOWER(location) = LOWER(?)"
        params: List[Any] = [location]
        if session_id:
            sql += " AND session_id = ?"
            params.append(session_id)
        sql += " ORDER BY timestamp ASC"
        with self.connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def get_repeated_appearances(
        self, min_count: int = 2, session_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Required query: Repeated object appearances grouped by category & description.
        Returns observation counts, timestamps, and frame IDs without falsely
        asserting physical identity across observations.
        """
        sql = """
            SELECT
                object_category,
                object_description,
                COUNT(*) AS observation_count,
                GROUP_CONCAT(timestamp, ' | ') AS timestamps,
                GROUP_CONCAT(COALESCE(frame_id, ''), ' | ') AS frame_ids,
                GROUP_CONCAT(location, ' | ') AS locations
            FROM events
            WHERE object_category != 'system'
        """
        params: List[Any] = []
        if session_id:
            sql += " AND session_id = ?"
            params.append(session_id)
        sql += """
            GROUP BY object_category, LOWER(object_description)
            HAVING COUNT(*) >= ?
            ORDER BY observation_count DESC
        """
        params.append(min_count)
        with self.connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def get_frames_for_alert(self, alert_id: str) -> List[Dict[str, Any]]:
        """Required query: All frames associated with an alert (trigger + evidence frames)."""
        with self.connect() as conn:
            alert_row = conn.execute(
                "SELECT frame_id, evidence_json FROM alerts WHERE alert_id = ?", (alert_id,)
            ).fetchone()
            if not alert_row:
                return []

            frame_ids: List[str] = []
            if alert_row["frame_id"]:
                frame_ids.append(alert_row["frame_id"])

            try:
                evidence = json.loads(alert_row["evidence_json"] or "[]")
                if isinstance(evidence, list):
                    for item in evidence:
                        if isinstance(item, dict) and item.get("frame_id"):
                            frame_ids.append(item["frame_id"])
                        elif isinstance(item, str) and item.startswith("FRM-"):
                            frame_ids.append(item)
                elif isinstance(evidence, dict) and evidence.get("frame_ids"):
                    frame_ids.extend(evidence["frame_ids"])
            except json.JSONDecodeError:
                pass

            unique_ids = list(dict.fromkeys(fid for fid in frame_ids if fid))
            if not unique_ids:
                return []

            placeholders = ",".join("?" for _ in unique_ids)
            rows = conn.execute(
                f"SELECT * FROM frames WHERE frame_id IN ({placeholders}) ORDER BY timestamp ASC",
                unique_ids,
            ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # General Retrieval & Frame Explorer Queries
    # ------------------------------------------------------------------
    def search_frames(
        self,
        session_id: Optional[str] = None,
        object_category: Optional[str] = None,
        location: Optional[str] = None,
        search_text: Optional[str] = None,
        start_ts: Optional[str] = None,
        end_ts: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """Search and filter indexed frames for the Streamlit Frame Explorer."""
        sql = """
            SELECT DISTINCT
                f.*,
                (SELECT e.location FROM events e WHERE e.frame_id = f.frame_id LIMIT 1) AS location
            FROM frames f
            LEFT JOIN detected_objects d ON f.frame_id = d.frame_id
            WHERE 1=1
        """
        params: List[Any] = []
        if session_id:
            sql += " AND f.session_id = ?"
            params.append(session_id)
        if object_category and object_category.lower() != "all":
            sql += " AND LOWER(d.object_category) = LOWER(?)"
            params.append(object_category)
        if start_ts:
            sql += " AND f.timestamp >= ?"
            params.append(start_ts)
        if end_ts:
            sql += " AND f.timestamp <= ?"
            params.append(end_ts)
        if search_text:
            like = f"%{search_text.strip()}%"
            sql += " AND (LOWER(COALESCE(f.vlm_caption, '')) LIKE LOWER(?) OR LOWER(COALESCE(d.description, '')) LIKE LOWER(?) OR LOWER(f.frame_id) LIKE LOWER(?))"
            params.extend([like, like, like])
        if location and location.lower() != "all":
            sql += """
                AND EXISTS (
                    SELECT 1 FROM events ev
                    WHERE ev.frame_id = f.frame_id AND LOWER(ev.location) = LOWER(?)
                )
            """
            params.append(location)

        sql += " ORDER BY f.timestamp ASC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            results = []
            tel_cache: Dict[str, List[Dict[str, Any]]] = {}
            for row in rows:
                item = dict(row)
                if not item.get("location"):
                    sid = item["session_id"]
                    if sid not in tel_cache:
                        trows = conn.execute(
                            "SELECT timestamp, monitoring_zone FROM telemetry WHERE session_id = ?",
                            (sid,),
                        ).fetchall()
                        tel_cache[sid] = [dict(tr) for tr in trows]
                    if tel_cache[sid]:
                        f_ts = datetime.fromisoformat(item["timestamp"].replace("Z", "+00:00"))
                        nearest = min(
                            tel_cache[sid],
                            key=lambda tr: abs(
                                (datetime.fromisoformat(tr["timestamp"].replace("Z", "+00:00")) - f_ts).total_seconds()
                            ),
                        )
                        item["location"] = nearest["monitoring_zone"]
                    else:
                        item["location"] = "Unknown"
                dets = conn.execute(
                    "SELECT * FROM detected_objects WHERE frame_id = ?", (item["frame_id"],)
                ).fetchall()
                item["detections"] = [dict(x) for x in dets]
                results.append(item)
            return results

    def get_frame_by_id(self, frame_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a single frame with its detections."""
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM frames WHERE frame_id = ?", (frame_id,)).fetchone()
            if not row:
                return None
            item = dict(row)
            dets = conn.execute(
                "SELECT * FROM detected_objects WHERE frame_id = ?", (frame_id,)
            ).fetchall()
            item["detections"] = [dict(d) for d in dets]
            return item

    def get_nearby_frames(
        self, session_id: str, target_timestamp: str, window_size: int = 2
    ) -> List[Dict[str, Any]]:
        """Retrieve frames immediately before and after a target timestamp."""
        with self.connect() as conn:
            before = conn.execute(
                """
                SELECT * FROM frames
                WHERE session_id = ? AND timestamp < ?
                ORDER BY timestamp DESC LIMIT ?
                """,
                (session_id, target_timestamp, window_size),
            ).fetchall()
            at_or_after = conn.execute(
                """
                SELECT * FROM frames
                WHERE session_id = ? AND timestamp >= ?
                ORDER BY timestamp ASC LIMIT ?
                """,
                (session_id, target_timestamp, window_size + 1),
            ).fetchall()
            combined = list(reversed([dict(r) for r in before])) + [dict(r) for r in at_or_after]
            return combined

    def get_events(self, session_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return events ordered chronologically."""
        sql = "SELECT * FROM events"
        params: List[Any] = []
        if session_id:
            sql += " WHERE session_id = ?"
            params.append(session_id)
        sql += " ORDER BY timestamp ASC"
        with self.connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def get_telemetry(self, session_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return telemetry rows ordered chronologically."""
        sql = "SELECT * FROM telemetry"
        params: List[Any] = []
        if session_id:
            sql += " WHERE session_id = ?"
            params.append(session_id)
        sql += " ORDER BY timestamp ASC"
        with self.connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def get_alerts(self, session_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return alerts ordered newest/highest priority first."""
        sql = """
            SELECT * FROM alerts
        """
        params: List[Any] = []
        if session_id:
            sql += " WHERE session_id = ?"
            params.append(session_id)
        sql += """
            ORDER BY
                CASE severity WHEN 'High' THEN 1 WHEN 'Medium' THEN 2 ELSE 3 END,
                timestamp DESC
        """
        with self.connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def get_alert_by_id(self, alert_id: str) -> Optional[Dict[str, Any]]:
        """Return a single alert record."""
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)).fetchone()
            return dict(row) if row else None

    def get_investigations(self, alert_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return saved contextual investigation records."""
        sql = "SELECT * FROM investigations"
        params: List[Any] = []
        if alert_id:
            sql += " WHERE alert_id = ?"
            params.append(alert_id)
        sql += " ORDER BY created_at DESC"
        with self.connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def execute_readonly_select(self, sql: str, limit: int = 50) -> List[Dict[str, Any]]:
        """
        Execute a strictly validated read-only SELECT query for the LangChain assistant.
        Rejects any mutating or multi-statement SQL.
        """
        cleaned = sql.strip().rstrip(";")
        lowered = cleaned.lower()
        if not lowered.startswith("select"):
            raise ValueError("Only single SELECT queries are permitted.")
        forbidden = (";", "insert ", "update ", "delete ", "drop ", "alter ", "attach ", "pragma ", "create ")
        if any(tok in lowered for tok in forbidden):
            raise ValueError("Unsafe SQL keyword detected; read-only SELECT only.")

        if " limit " not in lowered:
            cleaned = f"{cleaned} LIMIT {int(limit)}"

        with self.connect() as conn:
            rows = conn.execute(cleaned).fetchall()
            return [dict(r) for r in rows]
