"""
AI Vision Analyzer for VigilAir AI.

Combines Ultralytics YOLO11s/YOLOv8n object detection with BLIP image captioning
(Salesforce/blip-image-captioning-base) to produce structured detections and
natural-language frame descriptions.

If BLIP cannot be loaded (e.g., offline environment without cached weights),
reports fallback status transparently and builds a factual description strictly
from available detections or marks the frame as uncaptioned fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from config import BLIP_MODEL_NAME, VISION_ALLOW_OFFLINE_FALLBACK, ensure_directories
from modules.object_detector import DetectedObject, ObjectDetector


@dataclass
class FrameVisionResult:
    """Combined object detection + VLM caption output for one video frame."""

    frame_id: str
    detections: List[DetectedObject]
    vlm_caption: str
    annotated_path: Optional[str]
    processing_mode: str  # "real_ai" | "partial_ai" | "fallback_simulated"
    model_notes: str


class VisionAnalyzer:
    """Runs YOLO detection + BLIP vision-language captioning on video frames."""

    def __init__(
        self,
        detector: Optional[ObjectDetector] = None,
        blip_model_name: str = BLIP_MODEL_NAME,
        allow_fallback: bool = VISION_ALLOW_OFFLINE_FALLBACK,
    ) -> None:
        self.detector = detector or ObjectDetector(allow_fallback=allow_fallback)
        self.blip_model_name = blip_model_name
        self.allow_fallback = allow_fallback
        self._processor: Any = None
        self._blip_model: Any = None
        self._blip_attempted: bool = False
        self.blip_error: Optional[str] = None

    def ensure_blip_loaded(self) -> bool:
        """Lazy-load BLIP processor and model on CPU."""
        if self._blip_model is not None and self._processor is not None:
            return True
        if self._blip_attempted:
            return False

        self._blip_attempted = True
        ensure_directories()
        try:
            import torch
            from transformers import BlipForConditionalGeneration, BlipProcessor

            try:
                self._processor = BlipProcessor.from_pretrained(
                    self.blip_model_name, local_files_only=True
                )
                self._blip_model = BlipForConditionalGeneration.from_pretrained(
                    self.blip_model_name, local_files_only=True
                )
            except Exception:
                self._processor = BlipProcessor.from_pretrained(self.blip_model_name)
                self._blip_model = BlipForConditionalGeneration.from_pretrained(self.blip_model_name)

            self._blip_model.to(torch.device("cpu"))
            self._blip_model.eval()
            self.blip_error = None
            return True
        except Exception as exc:  # pragma: no cover - environment/network dependent
            self.blip_error = f"BLIP load failed ({type(exc).__name__}): {exc}"
            self._processor = None
            self._blip_model = None
            return False

    def caption_frame(self, image_path: str | Path) -> tuple[Optional[str], bool]:
        """
        Generate a natural-language caption for a frame using BLIP.

        Returns:
            (caption_text, used_real_vlm)
        """
        if not self.ensure_blip_loaded():
            return None, False

        import torch

        with Image.open(image_path) as img:
            rgb_img = img.convert("RGB")
            inputs = self._processor(images=rgb_img, return_tensors="pt")
            with torch.no_grad():
                output_ids = self._blip_model.generate(**inputs, max_new_tokens=35)
            caption = self._processor.decode(output_ids[0], skip_special_tokens=True).strip()
            return caption, True

    def analyze_frame(
        self,
        image_path: str | Path,
        frame_id: str,
        run_vlm: bool = True,
        save_annotated: bool = True,
    ) -> FrameVisionResult:
        """
        Execute YOLO detection and optional BLIP captioning on one frame.
        """
        detections, annotated_path, det_mode = self.detector.detect_frame(
            image_path=image_path,
            frame_id=frame_id,
            save_annotated=save_annotated,
        )

        caption: Optional[str] = None
        used_vlm = False
        if run_vlm:
            caption, used_vlm = self.caption_frame(image_path)

        notes: List[str] = []
        if det_mode != "real_ai" and self.detector.load_error:
            notes.append(self.detector.load_error)
        if run_vlm and not used_vlm and self.blip_error:
            notes.append(self.blip_error)

        if det_mode == "real_ai" and (used_vlm or not run_vlm):
            mode = "real_ai"
        elif det_mode == "real_ai" or used_vlm:
            mode = "partial_ai"
        else:
            mode = "fallback_simulated"

        if not caption:
            if detections:
                labels = ", ".join(d.description for d in detections)
                caption = f"YOLO detected: {labels} (VLM caption skipped or unavailable)"
            elif mode == "fallback_simulated":
                caption = "[FALLBACK] Vision models unavailable; frame indexed without AI predictions."
            else:
                caption = "No supported objects detected in frame."

        return FrameVisionResult(
            frame_id=frame_id,
            detections=detections,
            vlm_caption=caption,
            annotated_path=annotated_path,
            processing_mode=mode,
            model_notes=" | ".join(notes) if notes else "OK",
        )

    @staticmethod
    def build_one_sentence_summary(
        events: List[Dict[str, Any]],
        alerts: List[Dict[str, Any]],
        total_frames: int,
    ) -> str:
        """
        Generate a strictly grounded one-sentence session summary based on
        actual database events and alert counts (Section 11 requirement).
        Never invents unsupported facts.
        """
        if total_frames == 0:
            return "No video frames have been indexed in this monitoring session yet."

        vehicle_cats = {"car", "truck", "motorcycle"}
        vehicle_count = sum(1 for e in events if e.get("object_category") in vehicle_cats)
        person_count = sum(1 for e in events if e.get("object_category") == "person")
        animal_count = sum(1 for e in events if e.get("object_category") == "animal")

        parts: List[str] = []
        if vehicle_count:
            parts.append(f"{vehicle_count} vehicle observation{'s' if vehicle_count != 1 else ''}")
        if person_count:
            parts.append(f"{person_count} person observation{'s' if person_count != 1 else ''}")
        if animal_count:
            parts.append(f"{animal_count} animal observation{'s' if animal_count != 1 else ''}")

        if parts:
            activity_text = ", ".join(parts)
        else:
            activity_text = "no supported objects"

        alert_count = len(alerts)
        if alert_count == 0:
            return (
                f"During the {total_frames}-frame monitoring session, {activity_text} "
                f"were recorded with no security alerts triggered."
            )

        top_loc = alerts[0].get("location", "the monitored property")
        return (
            f"During the {total_frames}-frame monitoring session, {activity_text} were recorded "
            f"and {alert_count} security alert{'s' if alert_count != 1 else ''} "
            f"{'were' if alert_count != 1 else 'was'} generated (including at {top_loc})."
        )
