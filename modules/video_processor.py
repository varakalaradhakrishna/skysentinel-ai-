"""
Video Processing Engine for SkySentinel AI.

Uses OpenCV to read video files, sample frames at a configurable interval,
compute deterministic frame hashes for duplicate prevention, assign unique
frame IDs and timestamps, and save frame images for inspection and AI analysis.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from config import SAMPLE_FRAMES_DIR, SAMPLE_VIDEOS_DIR, ensure_directories


@dataclass
class ExtractedFrame:
    """Metadata and disk reference for an extracted video frame."""

    frame_id: str
    session_id: str
    frame_index: int
    frame_hash: str
    timestamp: str
    elapsed_sec: float
    image_path: str
    width: int
    height: int

    def to_dict(self) -> Dict[str, Any]:
        """Convert extracted frame metadata to dictionary."""
        return asdict(self)


class VideoProcessor:
    """Handles OpenCV video ingestion, validation, frame extraction, and storage."""

    def __init__(self, frames_root: Path = SAMPLE_FRAMES_DIR) -> None:
        ensure_directories()
        self.frames_root = Path(frames_root)
        self.frames_root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def compute_frame_hash(frame_bgr: np.ndarray) -> str:
        """
        Compute a deterministic SHA-256 hash of the frame pixels.
        Used to prevent duplicate frame indexing within a session.
        """
        # Downscale slightly for fast, consistent pixel hashing
        small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
        return hashlib.sha256(small.tobytes()).hexdigest()

    @staticmethod
    def inspect_video(video_path: str | Path) -> Dict[str, Any]:
        """Validate a video file and return basic metadata (fps, frame_count, duration)."""
        path = Path(video_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Video file not found: {path}")
        if path.stat().st_size == 0:
            raise ValueError(f"Video file is empty (0 bytes): {path}")

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            raise ValueError(f"OpenCV could not open video file (invalid or unsupported format): {path}")

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            if total_frames <= 0 or width <= 0 or height <= 0:
                raise ValueError(f"Video contains no readable frames: {path}")
            effective_fps = fps if fps > 0 else 24.0
            duration_sec = total_frames / effective_fps
            return {
                "path": str(path),
                "fps": round(effective_fps, 2),
                "total_frames": total_frames,
                "width": width,
                "height": height,
                "duration_sec": round(duration_sec, 2),
            }
        finally:
            cap.release()

    def extract_frames(
        self,
        video_path: str | Path,
        session_id: str,
        start_timestamp: Optional[str] = None,
        sample_interval_sec: float = 1.0,
        max_frames: int = 30,
        deduplicate: bool = True,
    ) -> List[ExtractedFrame]:
        """
        Extract frames from a video file using OpenCV.

        Args:
            video_path: Path to MP4/AVI/MOV video file.
            session_id: Parent monitoring session identifier.
            start_timestamp: ISO timestamp for frame 0 (defaults to current time).
            sample_interval_sec: Seconds between sampled frames.
            max_frames: Maximum number of frames to extract.
            deduplicate: Skip consecutive/identical frames matching an already seen hash.

        Returns:
            List of ExtractedFrame objects with saved JPEG image paths.
        """
        meta = self.inspect_video(video_path)
        fps = float(meta["fps"])
        step_frames = max(1, int(round(fps * max(0.1, sample_interval_sec))))

        if start_timestamp:
            base_dt = datetime.fromisoformat(start_timestamp.replace("Z", "+00:00"))
        else:
            base_dt = datetime.now().replace(microsecond=0)

        session_dir = self.frames_root / session_id
        session_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Failed to open video stream: {video_path}")

        extracted: List[ExtractedFrame] = []
        seen_hashes: set[str] = set()
        raw_index = 0
        saved_count = 0

        try:
            while saved_count < max_frames:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                if raw_index % step_frames == 0:
                    frame_hash = self.compute_frame_hash(frame)
                    if deduplicate and frame_hash in seen_hashes:
                        raw_index += 1
                        continue

                    seen_hashes.add(frame_hash)
                    elapsed_sec = round(raw_index / fps, 2)
                    frame_dt = base_dt + timedelta(seconds=elapsed_sec)
                    ts_str = frame_dt.isoformat(timespec="seconds")

                    saved_count += 1
                    frame_id = f"FRM-{session_id[:8].upper()}-{saved_count:04d}"
                    img_path = session_dir / f"{frame_id}.jpg"
                    ok = cv2.imwrite(str(img_path), frame)
                    if not ok:
                        raise IOError(f"Failed to write extracted frame image: {img_path}")

                    h, w = frame.shape[:2]
                    extracted.append(
                        ExtractedFrame(
                            frame_id=frame_id,
                            session_id=session_id,
                            frame_index=raw_index,
                            frame_hash=frame_hash,
                            timestamp=ts_str,
                            elapsed_sec=elapsed_sec,
                            image_path=str(img_path),
                            width=w,
                            height=h,
                        )
                    )

                raw_index += 1
        finally:
            cap.release()

        if not extracted:
            raise ValueError(f"No frames could be extracted from video: {video_path}")

        return extracted

    @staticmethod
    def create_synthetic_patrol_video(
        output_path: Optional[str | Path] = None,
        duration_sec: int = 8,
        fps: int = 10,
        width: int = 640,
        height: int = 360,
    ) -> Path:
        """
        Generate a lightweight synthetic patrol MP4 video using OpenCV for
        offline testing and smoke verification (clearly marked as synthetic).
        """
        ensure_directories()
        target = Path(output_path) if output_path else (SAMPLE_VIDEOS_DIR / "synthetic_patrol.mp4")
        target.parent.mkdir(parents=True, exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(target), fourcc, float(fps), (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"OpenCV VideoWriter failed to initialize for: {target}")

        total_frames = max(1, duration_sec * fps)
        try:
            for idx in range(total_frames):
                # Dark courtyard / asphalt background
                frame = np.full((height, width, 3), (38, 42, 48), dtype=np.uint8)
                # Roadway lane markings
                cv2.rectangle(frame, (0, 210), (width, height), (52, 56, 62), -1)
                cv2.line(frame, (0, 280), (width, 280), (180, 180, 120), 2)
                # Simulated gate structure
                cv2.rectangle(frame, (30, 80), (140, 220), (85, 92, 102), 2)
                cv2.putText(frame, "MAIN GATE [SIMULATED FEED]", (24, 34),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 180), 2)

                # Moving vehicle-like rectangle across frame
                vx = int(60 + (idx / total_frames) * (width - 220))
                cv2.rectangle(frame, (vx, 225), (vx + 110, 275), (190, 95, 35), -1)
                cv2.rectangle(frame, (vx + 18, 200), (vx + 72, 225), (170, 85, 30), -1)
                cv2.circle(frame, (vx + 22, 278), 11, (20, 20, 20), -1)
                cv2.circle(frame, (vx + 88, 278), 11, (20, 20, 20), -1)

                # Stationary pedestrian-like figure near gate in second half
                if idx >= total_frames // 2:
                    px, py = 115, 195
                    cv2.circle(frame, (px, py - 24), 8, (210, 190, 170), -1)
                    cv2.rectangle(frame, (px - 7, py - 15), (px + 7, py + 15), (60, 130, 210), -1)

                cv2.putText(frame, f"FRAME {idx:03d}", (width - 145, 34),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
                writer.write(frame)
        finally:
            writer.release()

        return target
