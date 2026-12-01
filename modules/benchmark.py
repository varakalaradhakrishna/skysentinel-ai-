"""
Scalability Benchmark Module for SkySentinel AI.

Measures real, un-fabricated frame indexing performance across 100, 500, 1,000,
and 5,000 frames in an isolated temporary SQLite database:
- Frame processing time (image normalization + SHA-256 hash generation)
- Database insertion time (bulk SQLite transaction)
- Search response time (indexed SQL query across category & timestamp)
- Number of successfully indexed frames
"""

from __future__ import annotations

import hashlib
import tempfile
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Sequence

import cv2
import numpy as np

from database.db_manager import DBManager


DEFAULT_BENCHMARK_SCALES: tuple[int, ...] = (100, 500, 1000, 5000)


def run_scalability_benchmark(
    frame_counts: Sequence[int] = DEFAULT_BENCHMARK_SCALES,
) -> List[Dict[str, Any]]:
    """
    Execute the frame indexing scalability benchmark across the requested counts.
    Returns actual measured timings (never fabricated).
    """
    results: List[Dict[str, Any]] = []

    # Prepare one reusable 320x180 base frame buffer and mutate a small corner per frame
    # to test realistic SHA-256 hashing + unique hash enforcement without massive RAM overhead.
    base_frame = np.full((180, 320, 3), 40, dtype=np.uint8)
    base_ts = datetime(2026, 12, 1, 8, 0, 0)

    with tempfile.TemporaryDirectory() as tmpdir:
        for count in frame_counts:
            db_path = Path(tmpdir) / f"bench_{count}.db"
            db = DBManager(db_path=db_path)
            session_id = db.create_session(
                session_name=f"Benchmark {count}",
                drone_id="FLYT-BENCH-01",
                video_source="synthetic_benchmark_stream",
                started_at=base_ts.isoformat(timespec="seconds"),
                is_simulated=True,
            )

            # 1. Measure frame processing (pixel transform + SHA-256 hash + metadata build)
            t0 = time.perf_counter()
            frame_rows = []
            det_rows = []
            now_iso = datetime.now().isoformat(timespec="seconds")

            for i in range(count):
                # Encode index into an 8x8 block so downscaling to 160x90 preserves uniqueness
                frame_buf = base_frame.copy()
                frame_buf[0:8, 0:8] = ((i * 7) % 256, (i // 256) % 256, (i // 65536) % 256)
                frame_buf[0:8, 8:16] = (i % 256, (i * 13) % 256, (i * 29) % 256)
                small = cv2.resize(frame_buf, (160, 90), interpolation=cv2.INTER_AREA)
                fhash = hashlib.sha256(small.tobytes()).hexdigest()

                fid = f"FRM-B{count}-{i:05d}"
                ts = (base_ts + timedelta(seconds=i)).isoformat(timespec="seconds")
                frame_rows.append(
                    (
                        fid,
                        session_id,
                        i,
                        fhash,
                        ts,
                        f"bench/{fid}.jpg",
                        None,
                        "benchmark patrol frame" if i % 5 else "blue truck near main gate",
                        "benchmark_synthetic",
                        now_iso,
                    )
                )
                if i % 5 == 0:
                    det_rows.append(
                        (
                            f"DET-{uuid.uuid4().hex[:10]}",
                            fid,
                            session_id,
                            "truck",
                            "truck",
                            0.88,
                            10,
                            20,
                            100,
                            90,
                            "blue",
                            "blue truck",
                            0,
                        )
                    )
            processing_time = time.perf_counter() - t0

            # 2. Measure SQLite bulk insertion time (frames + detected_objects)
            t1 = time.perf_counter()
            with db.connect() as conn:
                conn.executemany(
                    """
                    INSERT INTO frames (
                        frame_id, session_id, frame_index, frame_hash, timestamp,
                        image_path, annotated_path, vlm_caption, processing_mode, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    frame_rows,
                )
                conn.executemany(
                    """
                    INSERT INTO detected_objects (
                        detection_id, frame_id, session_id, object_category, raw_label,
                        confidence, bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                        color_hint, description, is_fallback
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    det_rows,
                )
            db_insert_time = time.perf_counter() - t1

            # 3. Verify indexed count & measure search response time
            with db.connect() as conn:
                indexed_count = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM frames WHERE session_id = ?", (session_id,)
                    ).fetchone()[0]
                )

            t2 = time.perf_counter()
            _ = db.get_truck_detections(session_id=session_id)
            _ = db.search_frames(
                session_id=session_id,
                object_category="truck",
                search_text="blue",
                limit=100,
            )
            search_time_ms = (time.perf_counter() - t2) * 1000.0

            results.append(
                {
                    "frame_count": count,
                    "processing_time_sec": round(processing_time, 4),
                    "db_insert_time_sec": round(db_insert_time, 4),
                    "search_time_ms": round(search_time_ms, 2),
                    "indexed_frames": indexed_count,
                }
            )

    return results
