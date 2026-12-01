-- SkySentinel AI SQLite Schema
-- Frame-by-frame indexing, telemetry association, event intelligence,
-- security alerts, contextual investigations, and agent conversational memory.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS monitoring_sessions (
    session_id TEXT PRIMARY KEY,
    session_name TEXT NOT NULL,
    drone_id TEXT NOT NULL,
    video_source TEXT,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    status TEXT NOT NULL DEFAULT 'active',
    summary_text TEXT,
    is_simulated INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS frames (
    frame_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    frame_index INTEGER NOT NULL,
    frame_hash TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    image_path TEXT NOT NULL,
    annotated_path TEXT,
    vlm_caption TEXT,
    processing_mode TEXT NOT NULL DEFAULT 'real_ai',
    created_at TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES monitoring_sessions(session_id) ON DELETE CASCADE,
    UNIQUE (session_id, frame_hash)
);

CREATE TABLE IF NOT EXISTS detected_objects (
    detection_id TEXT PRIMARY KEY,
    frame_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    object_category TEXT NOT NULL,
    raw_label TEXT NOT NULL,
    confidence REAL NOT NULL,
    bbox_x1 INTEGER NOT NULL,
    bbox_y1 INTEGER NOT NULL,
    bbox_x2 INTEGER NOT NULL,
    bbox_y2 INTEGER NOT NULL,
    color_hint TEXT,
    description TEXT NOT NULL,
    is_fallback INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (frame_id) REFERENCES frames(frame_id) ON DELETE CASCADE,
    FOREIGN KEY (session_id) REFERENCES monitoring_sessions(session_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS telemetry (
    telemetry_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    drone_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    latitude REAL NOT NULL,
    longitude REAL NOT NULL,
    altitude_m REAL NOT NULL,
    monitoring_zone TEXT NOT NULL,
    flight_status TEXT NOT NULL,
    camera_status TEXT NOT NULL,
    battery_pct REAL NOT NULL,
    is_simulated INTEGER NOT NULL DEFAULT 1,
    is_anomalous INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (session_id) REFERENCES monitoring_sessions(session_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    frame_id TEXT,
    telemetry_id TEXT,
    timestamp TEXT NOT NULL,
    object_category TEXT NOT NULL,
    object_description TEXT NOT NULL,
    location TEXT NOT NULL,
    confidence REAL NOT NULL,
    event_type TEXT NOT NULL,
    appearance_count INTEGER NOT NULL DEFAULT 1,
    notes TEXT,
    FOREIGN KEY (session_id) REFERENCES monitoring_sessions(session_id) ON DELETE CASCADE,
    FOREIGN KEY (frame_id) REFERENCES frames(frame_id) ON DELETE SET NULL,
    FOREIGN KEY (telemetry_id) REFERENCES telemetry(telemetry_id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    frame_id TEXT,
    event_id TEXT,
    telemetry_id TEXT,
    rule_id TEXT NOT NULL,
    alert_type TEXT NOT NULL,
    severity TEXT NOT NULL CHECK (severity IN ('Low', 'Medium', 'High')),
    timestamp TEXT NOT NULL,
    location TEXT NOT NULL,
    reason TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    recommended_action TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    created_at TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES monitoring_sessions(session_id) ON DELETE CASCADE,
    FOREIGN KEY (frame_id) REFERENCES frames(frame_id) ON DELETE SET NULL,
    FOREIGN KEY (event_id) REFERENCES events(event_id) ON DELETE SET NULL,
    FOREIGN KEY (telemetry_id) REFERENCES telemetry(telemetry_id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS investigations (
    investigation_id TEXT PRIMARY KEY,
    alert_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    confirmed_observations TEXT NOT NULL,
    possible_interpretations TEXT NOT NULL,
    supporting_frames_json TEXT NOT NULL,
    telemetry_summary TEXT NOT NULL,
    rules_evaluated_json TEXT NOT NULL,
    recommended_action TEXT NOT NULL,
    agent_mode TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (alert_id) REFERENCES alerts(alert_id) ON DELETE CASCADE,
    FOREIGN KEY (session_id) REFERENCES monitoring_sessions(session_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS agent_memory (
    memory_id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    session_id TEXT,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content TEXT NOT NULL,
    cited_frames_json TEXT NOT NULL DEFAULT '[]',
    sql_executed TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES monitoring_sessions(session_id) ON DELETE SET NULL
);

-- Indexes for fast frame-by-frame search & temporal queries
CREATE INDEX IF NOT EXISTS idx_frames_session_ts ON frames(session_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_frames_ts ON frames(timestamp);
CREATE INDEX IF NOT EXISTS idx_frames_hash ON frames(session_id, frame_hash);
CREATE INDEX IF NOT EXISTS idx_detections_category ON detected_objects(object_category, frame_id);
CREATE INDEX IF NOT EXISTS idx_detections_frame ON detected_objects(frame_id);
CREATE INDEX IF NOT EXISTS idx_telemetry_session_ts ON telemetry(session_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_events_session_ts ON events(session_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_events_loc_cat ON events(location, object_category);
CREATE INDEX IF NOT EXISTS idx_alerts_session_sev ON alerts(session_id, severity, timestamp);
CREATE INDEX IF NOT EXISTS idx_memory_conv ON agent_memory(conversation_id, created_at);
