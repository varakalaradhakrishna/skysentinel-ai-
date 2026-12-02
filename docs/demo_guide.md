# VigilAir AI — Demo Video & Interview Walkthrough Guide

Follow this 4-minute screen-recording flow (with voiceover) to cover every FlytBase evaluation requirement:

1. **Command Center & Problem Statement (30s):**
   - Open `Command Center`, point out the simulated property zones (`Main Gate`, `Garage`, `Rear Entrance`, `Parking Area`), the **1-sentence summary**, and alert severity breakdown.
   - Mention that telemetry is clearly labeled `[SIMULATED]` with no physical drone connection claimed.
2. **Drone Monitoring & Video Intelligence (60s):**
   - Show `Drone Monitoring` (simulated GPS path, altitude/battery telemetry, injected anomaly).
   - Open `Video Intelligence`, upload a real traffic/pedestrian clip (or run the sample patrol video), show OpenCV frame extraction, YOLO11s tiled + CLAHE bounding boxes, BLIP VLM captions, and the generated 1-sentence summary.
3. **Frame Explorer & Event History (45s):**
   - Open `Frame Explorer`, filter by `truck` or search `"blue"`, toggle bounding boxes, and show original vs. annotated frames.
   - Open `Event History` and highlight the **Repeated Appearance Observations** section (explain why it counts visual observations without claiming physical re-ID).
4. **Contextual Investigation Agent (60s — Signature Feature):**
   - Open `Investigation Center`, select the **Midnight Person at Main Gate** alert, click **Run Contextual Investigation**.
   - Walk through **Confirmed Observations** vs. **Possible Interpretations**, associated telemetry, and the nearby frame strip.
5. **AI Security Assistant & Scalability Benchmark (45s):**
   - Open `AI Security Assistant`, click `"How many times was the blue truck detected?"`, `"Was anyone detected after midnight?"`, and follow up with `"Which frames were those?"`. Expand **Executed SQL / Tool Query** to show zero hallucination.
   - Open `Daily Reports`, run the **Scalability Experiment (100–5,000 frames)** to display live Plotly latency charts, and click **Generate & Download PDF Report**.
