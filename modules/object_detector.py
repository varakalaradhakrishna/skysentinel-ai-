"""
High-Accuracy Object Detection Engine for VigilAir AI.

Wraps Ultralytics YOLO11s (with configurable YOLOv8n fast mode) and boosts
drone/aerial detection accuracy through:
1. Low-light CLAHE luminance enhancement for dusk/midnight footage.
2. High-resolution full-frame inference (imgsz=960) paired with 2x2 overlapping
   tiled inference (imgsz=640) to catch small distant targets from drone altitude.
3. Global per-category NMS + nested-box deduplication across full & tiled passes.
4. Chroma-filtered median HSV color estimation for accurate vehicle descriptions.

If model weights cannot be loaded, the module reports fallback status honestly
and never fabricates real YOLO predictions.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import (
    COCO_TO_VIGILAIR,
    DATA_DIR,
    DEFAULT_ALERT_RULES,
    VISION_ALLOW_OFFLINE_FALLBACK,
    YOLO_MODEL_PATH,
    ensure_directories,
)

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


def enhance_low_light(image_bgr: np.ndarray, brightness_threshold: float = 85.0) -> Tuple[np.ndarray, bool]:
    """
    Apply adaptive CLAHE contrast enhancement on the LAB luminance channel
    when a frame is dark (e.g., midnight/dusk drone patrol).
    Returns (processed_bgr, was_enhanced).
    """
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    if float(l_chan.mean()) >= brightness_threshold:
        return image_bgr, False

    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_chan)
    merged = cv2.merge((enhanced_l, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR), True


def estimate_crop_color(image_bgr: np.ndarray, bbox: Tuple[int, int, int, int]) -> str:
    """
    Estimate dominant object color from the central 60% of a bounding box using
    chroma-filtered HSV median statistics (separating chromatic paint from
    background shadows/asphalt).
    """
    h_img, w_img = image_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_img, x2), min(h_img, y2)
    if x2 <= x1 or y2 <= y1:
        return "unknown"

    crop = image_bgr[y1:y2, x1:x2]
    ch, cw = crop.shape[:2]
    cy1, cy2 = ch // 5, max(ch // 5 + 1, (4 * ch) // 5)
    cx1, cx2 = cw // 5, max(cw // 5 + 1, (4 * cw) // 5)
    center = crop[cy1:cy2, cx1:cx2]
    if center.size == 0:
        center = crop

    hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    h_vals = hsv[:, 0]
    s_vals = hsv[:, 1]
    v_vals = hsv[:, 2]

    # Filter out deep shadow pixels if brighter pixels are available
    non_shadow = v_vals >= 30
    if int(non_shadow.sum()) >= max(10, len(v_vals) // 6):
        h_work = h_vals[non_shadow]
        s_work = s_vals[non_shadow]
        v_work = v_vals[non_shadow]
    else:
        h_work, s_work, v_work = h_vals, s_vals, v_vals

    # Chromatic pixels have clear saturation and brightness
    chromatic_mask = (s_work >= 48) & (v_work >= 45)
    chromatic_ratio = float(chromatic_mask.mean()) if len(s_work) > 0 else 0.0

    if chromatic_ratio >= 0.18:
        med_h = float(np.median(h_work[chromatic_mask]))
        if med_h < 10 or med_h >= 165:
            return "red"
        if med_h < 22:
            return "orange"
        if med_h < 34:
            return "yellow"
        if med_h < 85:
            return "green"
        if med_h < 132:
            return "blue"
        return "purple"

    # Achromatic fallback (black / gray / white)
    med_v = float(np.median(v_work))
    if med_v < 58:
        return "black"
    if med_v > 178:
        return "white"
    return "gray"


def _compute_overlap_tiles(
    width: int, height: int, overlap: float = 0.15
) -> List[Tuple[int, int, int, int]]:
    """Return a 2x2 grid of overlapping (x1, y1, x2, y2) tiles covering the frame."""
    half_w = width // 2
    half_h = height // 2
    pad_x = int(width * overlap * 0.5)
    pad_y = int(height * overlap * 0.5)

    return [
        (0, 0, min(width, half_w + pad_x), min(height, half_h + pad_y)),
        (max(0, half_w - pad_x), 0, width, min(height, half_h + pad_y)),
        (0, max(0, half_h - pad_y), min(width, half_w + pad_x), height),
        (max(0, half_w - pad_x), max(0, half_h - pad_y), width, height),
    ]


def _box_ioa(inner: Tuple[int, int, int, int], outer: Tuple[int, int, int, int]) -> float:
    """Intersection over inner-box area (detects partial tile boxes inside full boxes)."""
    ix1 = max(inner[0], outer[0])
    iy1 = max(inner[1], outer[1])
    ix2 = min(inner[2], outer[2])
    iy2 = min(inner[3], outer[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    inner_area = max(1, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / inner_area


def merge_candidate_detections(
    candidates: List[Dict[str, Any]],
    score_threshold: float,
    nms_iou_threshold: float = 0.45,
) -> List[Dict[str, Any]]:
    """
    Merge multi-scale & tiled candidate detections per category using OpenCV NMS
    plus nested partial-box suppression.
    """
    if not candidates:
        return []

    kept_all: List[Dict[str, Any]] = []
    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for c in candidates:
        if c["confidence"] >= score_threshold:
            by_cat.setdefault(c["object_category"], []).append(c)

    for _, items in by_cat.items():
        boxes_xywh = [
            [
                item["bbox"][0],
                item["bbox"][1],
                max(1, item["bbox"][2] - item["bbox"][0]),
                max(1, item["bbox"][3] - item["bbox"][1]),
            ]
            for item in items
        ]
        scores = [float(item["confidence"]) for item in items]
        indices = cv2.dnn.NMSBoxes(
            boxes_xywh, scores, score_threshold=score_threshold, nms_threshold=nms_iou_threshold
        )
        if len(indices) == 0:
            continue

        flat_idx = [int(i[0]) if isinstance(i, (list, tuple, np.ndarray)) else int(i) for i in indices]
        selected = sorted((items[i] for i in flat_idx), key=lambda x: x["confidence"], reverse=True)

        # Suppress smaller partial-tile boxes heavily contained inside a stronger box
        final_cat: List[Dict[str, Any]] = []
        for cand in selected:
            cand_area = max(1, (cand["bbox"][2] - cand["bbox"][0]) * (cand["bbox"][3] - cand["bbox"][1]))
            nested = False
            for strong in final_cat:
                strong_area = max(1, (strong["bbox"][2] - strong["bbox"][0]) * (strong["bbox"][3] - strong["bbox"][1]))
                if cand_area <= strong_area * 0.85 and _box_ioa(cand["bbox"], strong["bbox"]) >= 0.78:
                    nested = True
                    break
            if not nested:
                final_cat.append(cand)
        kept_all.extend(final_cat)

    kept_all.sort(key=lambda x: x["confidence"], reverse=True)
    return kept_all


class ObjectDetector:
    """High-accuracy Ultralytics YOLO detector with tiled inference & CLAHE night boost."""

    def __init__(
        self,
        model_path: str = YOLO_MODEL_PATH,
        confidence_threshold: float = DEFAULT_ALERT_RULES.min_detection_confidence,
        allow_fallback: bool = VISION_ALLOW_OFFLINE_FALLBACK,
        tiled_inference: bool = True,
        low_light_boost: bool = True,
    ) -> None:
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.allow_fallback = allow_fallback
        self.tiled_inference = tiled_inference
        self.low_light_boost = low_light_boost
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

    def _run_yolo_pass(
        self,
        img_bgr: np.ndarray,
        imgsz: int,
        offset_x: int = 0,
        offset_y: int = 0,
        conf_floor: float = 0.25,
    ) -> List[Dict[str, Any]]:
        """Run a single YOLO prediction pass and map detections to full-frame coords."""
        results = self._model.predict(
            source=img_bgr,
            imgsz=imgsz,
            conf=conf_floor,
            iou=0.45,
            agnostic_nms=True,
            verbose=False,
        )
        candidates: List[Dict[str, Any]] = []
        if not results:
            return candidates

        result = results[0]
        names = result.names or {}
        boxes = result.boxes
        if boxes is None:
            return candidates

        for box in boxes:
            cls_id = int(box.cls[0].item())
            category = COCO_TO_VIGILAIR.get(cls_id)
            if not category:
                continue
            conf = round(float(box.conf[0].item()), 4)
            x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
            candidates.append(
                {
                    "object_category": category,
                    "raw_label": str(names.get(cls_id, category)),
                    "confidence": conf,
                    "bbox": (x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y),
                }
            )
        return candidates

    def detect_frame(
        self,
        image_path: str | Path,
        frame_id: str,
        save_annotated: bool = True,
    ) -> tuple[List[DetectedObject], Optional[str], str]:
        """
        Run high-accuracy object detection on a saved frame image.

        Returns:
            (detections, annotated_image_path, processing_mode)
        """
        img_path = Path(image_path)
        frame_bgr = cv2.imread(str(img_path))
        if frame_bgr is None:
            raise FileNotFoundError(f"Could not read frame image: {img_path}")

        model_ready = self.ensure_loaded()
        if not model_ready:
            if not self.allow_fallback:
                raise RuntimeError(self.load_error or "YOLO model unavailable")
            annotated_path = (
                self._save_annotated_image(img_path, frame_bgr, [], fallback=True)
                if save_annotated
                else None
            )
            return [], annotated_path, "fallback_simulated"

        infer_bgr = frame_bgr
        if self.low_light_boost:
            infer_bgr, _ = enhance_low_light(frame_bgr)

        h, w = infer_bgr.shape[:2]
        pass_conf = max(0.22, self.confidence_threshold - 0.08)

        # Pass 1: High-resolution full frame
        candidates = self._run_yolo_pass(
            infer_bgr, imgsz=960, offset_x=0, offset_y=0, conf_floor=pass_conf
        )

        # Pass 2: 2x2 overlapping tiles for small distant objects
        if self.tiled_inference and w >= 480 and h >= 360:
            for tx1, ty1, tx2, ty2 in _compute_overlap_tiles(w, h, overlap=0.15):
                tile = infer_bgr[ty1:ty2, tx1:tx2]
                if tile.size == 0:
                    continue
                candidates.extend(
                    self._run_yolo_pass(
                        tile, imgsz=640, offset_x=tx1, offset_y=ty1, conf_floor=pass_conf
                    )
                )

        merged = merge_candidate_detections(
            candidates,
            score_threshold=self.confidence_threshold,
            nms_iou_threshold=0.45,
        )

        detections: List[DetectedObject] = []
        for item in merged:
            bbox = item["bbox"]
            # Always sample color from the original frame for true paint tone
            color_hint = estimate_crop_color(frame_bgr, bbox)
            raw_label = item["raw_label"]
            desc = f"{color_hint} {raw_label}".strip() if color_hint != "unknown" else raw_label
            detections.append(
                DetectedObject(
                    frame_id=frame_id,
                    object_category=item["object_category"],
                    raw_label=raw_label,
                    confidence=item["confidence"],
                    bbox=bbox,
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
        """Draw crisp bounding boxes with high-contrast label pills and save to disk."""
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
            label = f"{det.description} {det.confidence:.0%}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            pill_y1 = max(0, y1 - th - 8)
            pill_y2 = max(th + 8, y1)
            cv2.rectangle(canvas, (x1, pill_y1), (min(canvas.shape[1], x1 + tw + 8), pill_y2), box_color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 4, pill_y2 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (15, 15, 20),
                1,
                cv2.LINE_AA,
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
