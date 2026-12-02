"""Tests for high-accuracy ObjectDetector enhancements (HSV color accuracy, low-light CLAHE, tiled NMS)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from config import YOLO_MODEL_PATH
from modules.object_detector import (
    ObjectDetector,
    enhance_low_light,
    estimate_crop_color,
    merge_candidate_detections,
)


def test_chroma_filtered_hsv_color_ignores_dark_background() -> None:
    # Dark asphalt frame with a blue vehicle rectangle inside the bounding box
    img = np.full((200, 200, 3), (18, 18, 18), dtype=np.uint8)
    # BGR blue rectangle in the center
    cv2.rectangle(img, (55, 65), (145, 135), (210, 95, 25), -1)
    color = estimate_crop_color(img, (30, 30, 170, 170))
    assert color == "blue"


def test_low_light_clahe_boosts_dark_frames_and_skips_bright_frames() -> None:
    dark = np.full((120, 160, 3), 22, dtype=np.uint8)
    dark[30:90, 40:120] = 45
    enhanced, was_enhanced = enhance_low_light(dark, brightness_threshold=85.0)
    assert was_enhanced is True
    assert float(enhanced.mean()) >= float(dark.mean())

    bright = np.full((120, 160, 3), 180, dtype=np.uint8)
    _, was_bright_enhanced = enhance_low_light(bright, brightness_threshold=85.0)
    assert was_bright_enhanced is False


def test_tiled_nms_merges_overlapping_and_nested_detections() -> None:
    candidates = [
        {"object_category": "truck", "raw_label": "truck", "confidence": 0.92, "bbox": (100, 100, 300, 250)},
        {"object_category": "truck", "raw_label": "truck", "confidence": 0.78, "bbox": (105, 104, 295, 245)},
        # Partial tile fragment nested inside the full-frame detection
        {"object_category": "truck", "raw_label": "truck", "confidence": 0.65, "bbox": (120, 120, 220, 210)},
        # Separate vehicle in another area
        {"object_category": "car", "raw_label": "car", "confidence": 0.84, "bbox": (400, 150, 520, 230)},
    ]
    merged = merge_candidate_detections(candidates, score_threshold=0.35, nms_iou_threshold=0.45)
    assert len(merged) == 2
    assert merged[0]["object_category"] == "truck"
    assert merged[0]["confidence"] == 0.92
    assert merged[1]["object_category"] == "car"


def test_yolo11s_weights_load_and_run_cleanly(tmp_path: Path) -> None:
    det = ObjectDetector(model_path=YOLO_MODEL_PATH, tiled_inference=True, low_light_boost=True)
    assert det.ensure_loaded() is True
    sample_img = tmp_path / "scene.jpg"
    cv2.imwrite(str(sample_img), np.full((480, 640, 3), 60, dtype=np.uint8))
    detections, annotated_path, mode = det.detect_frame(sample_img, "FRM-TEST-ACC")
    assert mode == "real_ai"
    assert isinstance(detections, list)
    assert annotated_path is not None and Path(annotated_path).exists()
