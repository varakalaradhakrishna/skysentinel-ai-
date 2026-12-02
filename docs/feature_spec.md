# VigilAir AI — Feature Specification

## Product Value Proposition
VigilAir AI transforms a docked property-patrol drone from a passive recording camera into an **autonomous, context-aware security analyst**. Instead of requiring property owners or guards to scrub through hours of raw footage, VigilAir AI continuously pairs simulated drone telemetry with computer-vision detections and vision-language scene captions, indexes every frame in SQLite, flags policy violations with transparent evidence, and lets operators interrogate property history in plain English.

## Key Requirements

### 1. Multi-Modal Frame Intelligence & Telemetry Alignment
- Extract frames from patrol video feeds at configurable sampling intervals with deterministic SHA-256 deduplication.
- Detect supported security entities (`person`, `car`, `truck`, `motorcycle`, `animal`) with high-accuracy YOLO11s (960px + 2x2 tiled inference + night CLAHE) and generate open-ended frame captions with BLIP.
- Align every frame to the nearest drone telemetry reading (`timestamp`, `drone_id`, `latitude`, `longitude`, `altitude_m`, `monitoring_zone`, `flight_status`, `camera_status`, `battery_pct`) so every sighting has spatial context (`Main Gate`, `Garage`, `Rear Entrance`, `Parking Area`).

### 2. Evidence-Backed Security Alerting & Contextual Investigation
- Evaluate configurable security rules (midnight Main Gate person, restricted-area dwell time, vehicle in restricted zone, repeated vehicle observations, unusual-hour activity, abnormal drone telemetry) without marking normal daytime traffic as suspicious.
- When an alert fires, trigger the **Contextual Investigation Agent** to gather the triggering frame, nearby temporal frames (`t-2..t+2`), historical events at the same zone, and telemetry, producing a report that strictly separates **Confirmed Observations** from **Possible Interpretations**.

### 3. Frame-by-Frame Indexing & Conversational History Search
- Store sessions, frames, detections, telemetry, events, alerts, investigations, and conversation memory in an indexed SQLite database.
- Provide both a visual **Frame Explorer** and a LangChain-orchestrated **Ask Your Drone History** assistant that answers questions (and follow-ups) with exact timestamps and `frame_id` citations.
