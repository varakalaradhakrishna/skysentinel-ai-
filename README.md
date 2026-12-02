# VigilAir AI — Context-Aware Drone Security Analyst Agent

> **FlytBase AI Engineer Assignment**  
> *"An AI security analyst that does not just detect objects, but remembers previous events, connects observations, and investigates suspicious activities using video and telemetry evidence."*

---

## 1. Problem Statement & Vision
Property-patrol drones generate continuous video frames and telemetry streams across multiple zones. Reviewing raw footage manually is slow, and simple object-detection scripts lack context—treating a midday delivery truck identically to an unauthorized person lingering at the main gate after midnight.

**VigilAir AI** prototypes an autonomous Drone Security Analyst Agent for a docked property drone (`FLYT-DOCK-01`, simulated) monitoring four property zones (**Main Gate**, **Garage**, **Rear Entrance**, and **Parking Area**). It pairs video intelligence with telemetry context, indexes every frame in SQLite, evaluates configurable security rules, investigates alerts with a LangChain agent, and answers natural-language questions grounded strictly in database records.

---

## 2. Key Features
- **Simulated Drone Telemetry & Anomaly Detection:** Generates full-day `[SIMULATED]` patrol schedules (`lat`, `lon`, `altitude_m`, `monitoring_zone`, `flight_status`, `camera_status`, `battery_pct`) and aligns each video frame to its nearest telemetry record.
- **High-Accuracy Computer Vision & Vision-Language Analysis:**
  - **OpenCV:** Video inspection, configurable frame sampling, SHA-256 duplicate prevention, and JPEG storage.
  - **Ultralytics YOLO11s + Tiled Inference + Night CLAHE:** High-resolution (`960px`) full-frame inference fused with `2x2` overlapping tiles via per-class NMS + nested-box suppression, automatic low-light LAB CLAHE contrast boost, and chroma-filtered HSV median color estimation for `person`, `car`, `truck`, `motorcycle`, and `animal` (plus an optional `YOLOv8n` fast-CPU profile).
  - **BLIP (`Salesforce/blip-image-captioning-base`):** Generates natural-language frame descriptions (with honest offline fallback mode if model weights are unavailable—never fabricating detections).
- **SQLite Frame-by-Frame Indexing (8 Tables):** Stores sessions, frames, detections, telemetry, events, alerts, investigations, and agent memory with duplicate frame prevention and interactive **Frame Explorer** search.
- **Configurable Security Alert Engine (6 Rules):** Detects midnight Main Gate persons, restricted-area loitering duration, vehicles in restricted zones, repeated vehicle appearances, unusual-hour activity, and abnormal telemetry without flagging normal daytime activity.
- **Signature Feature — Contextual Security Investigation Agent:** Orchestrated via LangChain tools to retrieve the alert, triggering frame, nearby temporal frames, prior zone events, and telemetry—strictly separating **Confirmed Observations** from **Possible Interpretations**.
- **Bonus — Ask Your Drone History & 1-Sentence Video Summarization:** Multi-turn conversational Q&A backed by `agent_memory` and read-only SQLite queries, plus grounded 1-sentence session summaries.
- **Scalability Experiment & PDF Reporting:** Live benchmarking across `100`, `500`, `1,000`, and `5,000` frames with Plotly charts and downloadable Markdown/PDF evaluation reports.

---

## 3. Architecture

```text
Video Input ──► VideoProcessor (OpenCV) ──► VisionAnalyzer (YOLO11s Tiled + CLAHE + BLIP)
                                                      │
Simulated Telemetry ──► TelemetryProcessor ───────────┼──► SQLite Index (8 Tables)
                                                      │          ▲
                                                      ▼          │
                                          EventManager ──► SecurityAlertEngine
                                                                 │
                                                                 ▼
Streamlit 9-Page Dashboard ◄──► ContextManager ◄──► LangChain SecurityAgent
```

See [docs/architecture.md](docs/architecture.md), [docs/feature_spec.md](docs/feature_spec.md), and [docs/design_decisions.md](docs/design_decisions.md) for Mermaid diagrams, BLIP vs. CLIP analysis, and assumptions.

---

## 4. Technology Stack
- **Language:** Python 3.11+ (verified on Python 3.14.3)
- **Dashboard & Charts:** Streamlit, Plotly, Pandas, NumPy
- **Computer Vision & VLM:** OpenCV, Ultralytics YOLO11s / YOLOv8n, PyTorch, Hugging Face Transformers (BLIP)
- **Agent Orchestration:** LangChain (`langchain`, `langchain-core`, `langchain-community`)
- **Database & Reporting:** SQLite (WAL mode), `fpdf2`, `python-dotenv`
- **Testing:** Pytest

---

## 5. Installation & Environment Setup

```powershell
# 1. Navigate to the project folder
cd C:\Users\varka\.gemini\antigravity\scratch\skysentinel-ai

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure optional environment variables
copy .env.example .env
```

> **Offline / Local Mode:** VigilAir AI runs 100% locally out of the box (`LLM_PROVIDER=local_fallback`) using LangChain tools + SQLite retrieval without needing paid API keys. To optionally enable an LLM synthesizer, set `LLM_PROVIDER=openai` (with `OPENAI_API_KEY`), `gemini` (with `GOOGLE_API_KEY`), or `ollama`.

---

## 6. Running the Application

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

On first launch, if the SQLite database is empty, VigilAir AI automatically seeds one clearly labeled `[SIMULATED]` 24-hour property shift so all 9 pages are immediately inspectable. You can upload real `.mp4`/`.avi`/`.mov` videos anytime on the **Video Intelligence** page.

### Dashboard Pages (9 Views)
1. **Command Center** — KPIs, 1-sentence summary, zone/severity charts, quick-demo triggers
2. **Drone Monitoring** — Simulated telemetry map, altitude/battery timeline, anomaly log
3. **Video Intelligence** — Upload or sample video processing with OpenCV + YOLO11s Tiled + CLAHE + BLIP
4. **Security Alerts** — Configurable 6-rule alert cards, supporting frames, 1-click investigate
5. **Event History** — Chronological Plotly timeline & repeated appearance observation tracker
6. **Frame Explorer** — Search/filter indexed frames by category, zone, timestamp, or keyword
7. **Investigation Center** — Confirmed Observations vs. Possible Interpretations + frame strip
8. **AI Security Assistant** — Multi-turn "Ask Your Drone History" Q&A with SQL transparency
9. **Daily Reports** — Markdown/PDF report export & 100–5,000 frame scalability benchmark

---

## 7. Database Structure (SQLite)
Defined in `database/schema.sql`:
- `monitoring_sessions` — Session metadata, video source, and 1-sentence summary
- `frames` — Unique `frame_id`, `frame_hash` (`UNIQUE(session_id, frame_hash)`), timestamp, paths, `vlm_caption`
- `detected_objects` — Category, confidence, bounding box coordinates, color hint
- `telemetry` — Simulated drone GPS, altitude, zone, flight/camera status, battery, anomaly flag
- `events` — Frame-telemetry aligned observations & repeated appearance counts
- `alerts` — Rule ID, severity (`Low`/`Medium`/`High`), reason, JSON evidence, recommended action
- `investigations` — Agent reports separating confirmed facts from possible interpretations
- `agent_memory` — Multi-turn Q&A conversation history and cited frame IDs

---

## 8. Sample Questions for "Ask Your Drone History"
- *"How many vehicles appeared today?"*
- *"How many times was the blue truck detected?"*
- *"What happened near the main gate?"*
- *"Show all truck-related frames."*
- *"Was anyone detected after midnight?"*
- *"What was the highest-priority alert?"*
- *"Why was the last alert generated?"*
- Follow-up: *"Which frames were those?"*

---

## 9. Running Tests & Benchmarks

```powershell
# Run full Pytest suite
.\.venv\Scripts\python.exe -m pytest -p no:langsmith -c pytest.ini tests -v

# Run 100 / 500 / 1,000 / 5,000 frame scalability benchmark
.\.venv\Scripts\python.exe -c "from modules.benchmark import run_scalability_benchmark; print(run_scalability_benchmark())"
```

See [docs/test_report.md](docs/test_report.md) for measured results.

---

## 10. Limitations & AI-Assisted Development Note
- **Simulated Telemetry:** All drone flight/GPS/battery streams are simulated (`is_simulated=1`); no real drone connection is claimed.
- **Observation Counting vs. Re-ID:** Repeated appearance alerts reflect matching object category + color descriptions across timestamps rather than license-plate or biometric re-identification.
- **AI-Assisted Workflow:** Built iteratively phase-by-phase with AI engineering assistance for modular scaffolding, OpenCV/YOLO11s/BLIP integration, SQLite schema indexing, LangChain tool orchestration, and Pytest verification, with every module tested directly in the workspace.
