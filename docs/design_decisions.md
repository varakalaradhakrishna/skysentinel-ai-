# VigilAir AI — Technical Design Decisions & Assumptions

## 1. AI Model Selection & Justification

### Object Detection: Ultralytics YOLO11s (`yolo11s.pt`) + Tiled Multi-Scale Fusion + CLAHE
- **Why chosen:** Upgrading from nano (`yolov8n.pt`) to **YOLO11s** (~18.4 MB) provides substantially higher COCO detection accuracy while staying lightweight enough for laptop CPUs and Streamlit Cloud.
- **Aerial / Drone Accuracy Enhancements:**
  - **Low-Light CLAHE Boost:** Automatically enhances LAB luminance contrast on dark/midnight frames (`mean L < 85`) before inference.
  - **2×2 Overlapping Tiled Fusion:** Combines a `960px` full-frame pass with four `15%`-overlapping `640px` tiles merged via per-class NMS + nested-box suppression so distant people and vehicles at `20–30m` drone altitude are detected accurately without duplicate boxes.
  - **Chroma-Filtered HSV Color Hint:** Computes median Hue over saturated non-shadow pixels in the central 60% of each bounding box (preventing dark asphalt/shadows from turning a blue truck into `"gray"`).

### Vision-Language Model: BLIP (`Salesforce/blip-image-captioning-base`) vs. CLIP
- **Why BLIP over CLIP:**
  - **CLIP** is a contrastive dual-encoder model that scores similarity between an image and a *predefined* list of candidate text prompts (e.g., `"a photo of a blue truck"`). If an unexpected detail appears (such as `"a person standing near a metal gate at night"`), CLIP cannot generate that description unless the exact prompt was anticipated in advance.
  - **BLIP** is a generative vision-language model (`BlipForConditionalGeneration`) that produces open-ended natural-language captions directly from image pixels (~990 MB weights, CPU-compatible). Those free-form descriptions are stored in `frames.vlm_caption` and indexed for keyword search and downstream agent investigation.
- **Honest Offline Fallback:** If weights cannot be loaded offline, `VisionAnalyzer` switches to an explicit `fallback_simulated` mode and never fabricates fake YOLO detections or captions.

### Agent Orchestration: LangChain + SQLite Tool Grounding
- **Why chosen:** Rather than letting an LLM invent answers from raw conversation text, `SecurityAnalystAgent` uses LangChain `@tool` abstractions backed by parameterized `DBManager` methods and read-only `SELECT` execution.
- **Confirmed vs. Possible Separation:** Every investigation explicitly separates **Confirmed Observations** (exact timestamps, frame IDs, confidence scores, telemetry values) from **Possible Interpretations** (analytical hypotheses).
- **Repeated Appearances vs. Re-Identification:** When a `"blue pickup truck"` is logged at `10:00` and `12:00`, VigilAir AI records `appearance_count = 2` based on matching category/color attributes and explicitly notes that this is not confirmed physical vehicle identity without license-plate or dedicated Re-ID tracking.

## 2. How Video Frames, Telemetry, and Indexing Work
1. **Frame Extraction:** OpenCV reads video streams at a configurable sampling interval (`sample_interval_sec`), computes a SHA-256 hash over a resized `160x90` pixel buffer, and skips duplicate frames before writing JPEG images and assigning `FRM-...` IDs.
2. **Telemetry Alignment:** `TelemetryProcessor.align_frame_to_telemetry()` pairs each frame timestamp with the closest telemetry observation (within a configurable max delta), attaching property zone and simulated GPS/altitude/battery state.
3. **SQLite Indexing:** Eight normalized tables (`monitoring_sessions`, `frames`, `detected_objects`, `telemetry`, `events`, `alerts`, `investigations`, `agent_memory`) use `WAL` journal mode, `UNIQUE(session_id, frame_hash)` constraints, and composite indexes on `(session_id, timestamp)`, `(object_category, frame_id)`, and `(location, object_category)`.

## 3. Assumptions & Limitations
- **Simulated Telemetry:** Drone coordinates, flight status, and battery levels are simulated (`is_simulated = 1`) because no physical FlytBase drone hardware is attached.
- **Synthetic vs. Real Video Detections:** YOLOv8n is trained on photographic COCO imagery; when running the built-in synthetic OpenCV shape clip, BLIP captions the scene accurately while YOLOv8n honestly reports 0 photographic detections unless real surveillance/street footage is uploaded.
- **CPU Inference Speed:** Running BLIP on every frame takes ~1–2 seconds/frame on CPU, so production deployments should caption keyframes or detection-triggered frames first.

## 4. Future Improvements (With More Time)
- **ByteTrack / DeepSORT Multi-Object Tracking + ALPR:** True cross-frame and cross-session physical vehicle/person re-identification.
- **Vector Embeddings (CLIP / SigLIP + FAISS/sqlite-vec):** Semantic similarity search alongside exact SQL filtering in Frame Explorer.
- **Multi-Frame Video Summarization (Video-LLaVA / Qwen2-VL):** Native temporal action recognition rather than frame-by-frame caption aggregation.
- **Live RTSP / WebRTC Stream Ingestion:** Direct integration with FlytBase Cloud / MAVLink telemetry feeds.
