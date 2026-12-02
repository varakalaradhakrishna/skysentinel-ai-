# VigilAir AI — System Architecture & Flowcharts

## 1. End-to-End Processing Pipeline

```mermaid
flowchart LR
    V["Video Upload / Sample MP4"] --> VP["VideoProcessor (OpenCV)<br/>Sample + SHA-256 Dedupe"]
    T["DroneSimulator (SIMULATED)<br/>4 Property Zones"] --> TP["TelemetryProcessor<br/>Validate + Anomaly Check"]

    VP --> VA["VisionAnalyzer<br/>YOLO11s Tiled + CLAHE + BLIP"]
    VA --> DB[("SQLite Frame Index<br/>8 Tables + WAL")]
    TP --> DB

    VA --> EM["EventManager<br/>Telemetry Alignment + Repeat Count"]
    TP --> EM
    EM --> DB

    EM --> AE["SecurityAlertEngine<br/>6 Configurable Rules"]
    TP --> AE
    AE --> DB

    DB --> CM["ContextManager<br/>Alert + Nearby Frames + History"]
    CM --> SA["LangChain SecurityAgent<br/>Investigation + Q&A + Memory"]
    DB --> UI["Streamlit 9-Page Dashboard"]
    SA --> UI
```

## 2. Contextual Security Investigation Workflow (Signature Feature)

```mermaid
flowchart TD
    A["Security Alert Triggered"] --> B["1. Retrieve Alert Record"]
    B --> C["2. Retrieve Triggering Frame (t)"]
    C --> D["3. Retrieve Nearby Frames (t-2 .. t+2)"]
    D --> E["4. Query Prior Events at Same Zone"]
    E --> F["5. Inspect Associated Telemetry"]
    F --> G["6. Evaluate Security Rules & Thresholds"]
    G --> H["7. Assemble Supporting Evidence Packet"]
    H --> I["8. Generate Report:<br/>Confirmed Observations vs Possible Interpretations"]
    I --> J["9. Persist Investigation & Recommend Action"]
```

## 3. SQLite Database Entity Relationship

```mermaid
erDiagram
    monitoring_sessions ||--o{ frames : contains
    monitoring_sessions ||--o{ telemetry : records
    monitoring_sessions ||--o{ events : logs
    monitoring_sessions ||--o{ alerts : triggers
    frames ||--o{ detected_objects : has
    frames ||--o{ events : supports
    telemetry ||--o{ events : aligns_with
    alerts ||--o{ investigations : analyzed_by
    monitoring_sessions ||--o{ agent_memory : scopes
```
