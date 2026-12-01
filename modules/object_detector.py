"""
Object Detection Engine for SkySentinel AI.

Wraps Ultralytics YOLO (default: yolov8n.pt) to detect persons, cars, trucks,
motorcycles, and animals in extracted drone video frames. Also computes a
lightweight pixel-based color hint from each detected bounding box and saves
annotated preview images.

If model weights cannot be loaded (e.g., offline first run without cached
weights), the module clearly reports fallback status and never fabricates
real YOLO predictions.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import (
    COCO_TO_SKYSENTINEL,
    DATA_DIR,
    DEFAULT_ALERT_RULES,
    VISION_ALLOW_OFFLINE_FALLBACK,
    YOLO_MODEL_PATH,
    ensure_directories,
)

# Ensure Ultralytics config directory stays writable inside the project workspace
os.environ.setdefault("YOLO_CONFIG_DIR", str(DATA_DIR / ".ultralytics"))


@dataclass
class DetectedObject:
    """Represents a single object detected in a video frame."""

    frame_id: str
    object_category: str
    raw_label: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    color_hint: str
    description: str
    is_fallback: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Convert detection to dictionary for database and UI use."""
        data = asdict(self)
        data["bbox_x1"], data["bbox_y1"], data["bbox_x2"], data["bbox_y2"] = self.bbox
        return data


def estimate_crop_color(image_bgr: np.ndarray, bbox: Tuple[int, int, int, int]) -> str:
    """
    Estimate a simple dominant color label from the center region of a bounding box.
    Uses actual HSV pixel statistics (never fabricated).
    """
    h_img, w_img = image_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_img, x2), min(h_img, y2)
    if x2 <= x1 or y2 <= y1:
        return "unknown"

    crop = image_bgr[y1:y2, x1:x2]
    # Focus on central 50% of crop to reduce background bleed
    ch, cw = crop.shape[:2]
    cy1, cy2 = ch // 4, max(ch // 4 + 1, (3 * ch) // 4)
    cx1, cx2 = cw // 4, max(cw // 4 + 1, (3 * cw) // 4)
    center = crop[cy1:cy2, cx1:cx2]
    if center.size == 0:
        center = crop

    hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
    mean_h, mean_s, mean_v = hsv.mean(axis=(0, 1))

    if mean_v < 55:
        return "black"
    if mean_s < 35:
        return "white" if mean_v > 185 else "gray"

    # OpenCV Hue range is 0..179
    if mean_h < 10 or mean_h >= 165:
        return "red"
    if mean_h < 25:
        return "orange"
    if mean_h < 35:
        return "yellow"
    if mean_h < 85:
        return "green"
    if mean_h < 130:
        return "blue"
    return "purple"


class ObjectDetector:
    """Ultralytics YOLO object detector with honest fallback reporting."""

    def __init__(
        self,
        model_path: str = YOLO_MODEL_PATH,
        confidence_threshold: float = DEFAULT_ALERT_RULES.min_detection_confidence,
        allow_fallback: bool = VISION_ALLOW_OFFLINE_FALLBACK,
    ) -> None:
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.allow_fallback = allow_fallback
        self._model: Any = None
        self.load_error: Optional[str] = None
        self._load_attempted: bool = False

    def ensure_loaded(self) -> bool:
        """Lazy-load the YOLO model once. Returns True if real model is ready."""
        if self._model is not None:
            return True
        if self._load_attempted:
            return False

        self._load_attempted = True
        ensure_directories()
        try:
            from ultralytics import YOLO

            self._model = YOLO(self.model_path)
            self.load_error = None
            return True
        except Exception as exc:  # pragma: no cover - environment/network dependent
            self.load_error = f"YOLO load failed ({type(exc).__name__}): {exc}"
            self._model = None
            return False

    @property
    def is_real_model_active(self) -> bool:
        """Return True when real YOLO weights are loaded."""
        return self._model is not None

    def detect_frame(
        self,
        image_path: str | Path,
        frame_id: str,
        save_annotated: bool = True,
    ) -> tuple[List[DetectedObject], Optional[str], str]:
        """
        Run object detection on a single saved frame image.

        Returns:
            (detections, annotated_image_path, processing_mode)
            where processing_mode is "real_ai" or "fallback_simulated".
        """
        img_path = Path(image_path)
        frame_bgr = cv2.imread(str(img_path))
        if frame_bgr is None:
            raise FileNotFoundError(f"Could not read frame image: {img_path}")

        model_ready = self.ensure_loaded()
        if not model_ready:
            if not self.allow_fallback:
                raise RuntimeError(self.load_error or "YOLO model unavailable")
            annotated_path = self._save_annotated_image(img_path, frame_bgr, [], fallback=True) if save_annotated else None
            return [], annotated_path, "fallback_simulated"

        results = self._model.predict(
            source=frame_bgr,
            conf=self.confidence_threshold,
            verbose=False,
        )

        detections: List[DetectedObject] = []
        if results:
            result = results[0]
            names = result.names or {}
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    cls_id = int(box.cls[0].item())
                    category = COCO_TO_SKYSENTINEL.get(cls_id)
                    if not category:
                        continue
                    conf = round(float(box.conf[0].item()), 4)
                    if conf < self.confidence_threshold:
                        continue
                    x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
                    raw_label = str(names.get(cls_id, category))
                    color_hint = estimate_crop_color(frame_bgr, (x1, y1, x2, y2))
                    desc = (
                        f"{color_hint} {raw_label}".strip()
                        if color_hint != "unknown"
                        else raw_label
                    )
                    detections.append(
                        DetectedObject(
                            frame_id=frame_id,
                            object_category=category,
                            raw_label=raw_label,
                            confidence=conf,
                            bbox=(x1, y1, x2, y2),
                            color_hint=color_hint,
                            description=desc,
                            is_fallback=False,
                        )
                    )

        annotated_path = (
            self._save_annotated_image(img_path, frame_bgr, detections, fallback=False)
            if save_annotated
            else None
        )
        return detections, annotated_path, "real_ai"

    @staticmethod
    def _save_annotated_image(
        source_path: Path,
        frame_bgr: np.ndarray,
        detections: List[DetectedObject],
        fallback: bool = False,
    ) -> str:
        """Draw bounding boxes and labels onto a frame copy and save to disk."""
        canvas = frame_bgr.copy()
        color_map = {
            "person": (0, 215, 255),
            "car": (255, 175, 0),
            "truck": (60, 140, 255),
            "motorcycle": (210, 90, 255),
            "animal": (100, 220, 100),
        }

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            box_color = color_map.get(det.object_category, (200, 200, 200))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2)
            label = f"{det.description} ({det.confidence:.2f})"
            cv2.putText(
                canvas,
                label,
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                box_color,
                2,
            )

        if fallback:
            cv2.putText(
                canvas,
                "MODEL FALLBACK MODE (NO REAL DETECTIONS)",
                (16, canvas.shape[0] - 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 165, 255),
                1,
            )

        annotated_path = source_path.with_name(f"{source_path.stem}_annotated{source_path.suffix}")
        cv2.imwrite(str(annotated_path), canvas)
        return str(annotated_path)
