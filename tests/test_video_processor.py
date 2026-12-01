"""Tests for VideoProcessor and TelemetryProcessor (missing/invalid input, deduplication, telemetry alignment)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from modules.drone_simulator import DroneSimulator
from modules.telemetry_processor import TelemetryProcessor
from modules.video_processor import VideoProcessor


def test_missing_video_raises_file_not_found(tmp_path: Path) -> None:
    vp = VideoProcessor(frames_root=tmp_path / "frames")
    with pytest.raises(FileNotFoundError):
        vp.extract_frames(tmp_path / "nonexistent.mp4", session_id="SES-MISSING")


def test_invalid_or_empty_video_raises_value_error(tmp_path: Path) -> None:
    vp = VideoProcessor(frames_root=tmp_path / "frames")

    empty_file = tmp_path / "empty.mp4"
    empty_file.write_bytes(b"")
    with pytest.raises(ValueError):
        vp.extract_frames(empty_file, session_id="SES-EMPTY")

    corrupt_file = tmp_path / "corrupt.mp4"
    corrupt_file.write_bytes(b"not a valid video stream")
    with pytest.raises(ValueError):
        vp.extract_frames(corrupt_file, session_id="SES-CORRUPT")


def test_duplicate_identical_frames_are_deduplicated(tmp_path: Path) -> None:
    video_path = tmp_path / "static_dup.mp4"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 180)
    )
    static_frame = np.full((180, 320, 3), 90, dtype=np.uint8)
    for _ in range(20):
        writer.write(static_frame)
    writer.release()

    vp = VideoProcessor(frames_root=tmp_path / "frames")
    frames = vp.extract_frames(
        video_path=video_path,
        session_id="SES-DEDUP",
        start_timestamp="2026-12-01T10:00:00",
        sample_interval_sec=0.5,
        max_frames=10,
        deduplicate=True,
    )
    assert len(frames) == 1


def test_telemetry_association_matches_nearest_timestamp() -> None:
    sim = DroneSimulator()
    timestamps = ["2026-12-01T10:00:00", "2026-12-01T10:05:00", "2026-12-01T10:10:00"]
    records = sim.generate_for_timestamps(
        timestamps=timestamps,
        zone_sequence=["Main Gate", "Garage", "Rear Entrance"],
    )
    proc = TelemetryProcessor()
    aligned = proc.align_frame_to_telemetry("2026-12-01T10:04:50", records)
    assert aligned is not None
    assert aligned.monitoring_zone == "Garage"
    assert aligned.is_simulated is True
