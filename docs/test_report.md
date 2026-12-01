# SkySentinel AI — Test & Scalability Report

## 1. Automated Pytest Suite Summary
- **Command:** `.venv\Scripts\python.exe -m pytest -c pytest.ini tests -v`
- **Result:** **13 passed, 0 failed** (in 2.59s on Python 3.14.3, Windows)

### Verified Test Cases
| Test File | Test Case | What Was Verified | Status |
| :--- | :--- | :--- | :--- |
| `tests/test_alert_engine.py` | `test_normal_daytime_activity_does_not_trigger_alerts` | Daytime sedan at Main Gate & person in Parking Area trigger **0 false alerts** | PASSED |
| `tests/test_alert_engine.py` | `test_midnight_person_and_loitering_alerts` | Midnight person at Main Gate + 70s dwell triggers `R1_MIDNIGHT_MAIN_GATE_PERSON` & `R2_RESTRICTED_AREA_LOITERING` (High) | PASSED |
| `tests/test_alert_engine.py` | `test_restricted_area_vehicle_and_abnormal_telemetry_alerts` | Truck at Rear Entrance triggers `R3_RESTRICTED_ZONE_VEHICLE`; 3.0m altitude + 15% battery + degraded camera trigger `R6_ABNORMAL_TELEMETRY` | PASSED |
| `tests/test_event_manager.py` | `test_vehicle_event_logging_and_repeated_appearance_counting` | Blue truck at `10:00` and `14:00` logs 2 observations (`appearance_count=2`) without false physical re-ID | PASSED |
| `tests/test_frame_indexer.py` | `test_frame_indexing_and_duplicate_prevention` | Identical `frame_hash` in same session is deduplicated cleanly | PASSED |
| `tests/test_frame_indexer.py` | `test_timestamp_object_and_alert_evidence_queries` | Truck search, person search, timestamp window query, Main Gate query, alert evidence frames | PASSED |
| `tests/test_security_agent.py` | `test_agent_investigation_context_and_separation` | Investigation cites frame IDs, zone, and separates Confirmed Observations vs Possible Interpretations | PASSED |
| `tests/test_security_agent.py` | `test_ask_your_drone_history_and_followup_memory` | Vehicle counts, blue truck counts, midnight activity, and multi-turn follow-up (`Which frames were those?`) | PASSED |
| `tests/test_security_agent.py` | `test_agent_never_fabricates_on_empty_database` | Empty DB returns 0 matching records with zero fabricated history | PASSED |
| `tests/test_video_processor.py` | `test_missing_video_raises_file_not_found` | Missing video file raises `FileNotFoundError` | PASSED |
| `tests/test_video_processor.py` | `test_invalid_or_empty_video_raises_value_error` | Empty (0-byte) and corrupt video files raise `ValueError` | PASSED |
| `tests/test_video_processor.py` | `test_duplicate_identical_frames_are_deduplicated` | Static video collapses duplicate frames to 1 indexed frame | PASSED |
| `tests/test_video_processor.py` | `test_telemetry_association_matches_nearest_timestamp` | Nearest simulated telemetry zone matched accurately by timestamp | PASSED |

---

## 2. Scalability Experiment (Actual Measured Results)
Executed via `modules/benchmark.py` (`run_scalability_benchmark((100, 500, 1000, 5000))`) using isolated SQLite WAL-mode databases on an 8-core CPU laptop:

| Frames | Frame Processing Time (s) | SQLite Insertion Time (s) | Search Response Time (ms) | Indexed Frames |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 0.0064 | 0.0114 | 6.98 | 100 |
| 500 | 0.0437 | 0.0140 | 13.00 | 500 |
| 1,000 | 0.0615 | 0.0241 | 9.42 | 1,000 |
| 5,000 | 0.3127 | 0.0670 | 17.97 | 5,000 |

**Key Takeaway:** Composite SQLite indexes (`idx_frames_session_ts`, `idx_detections_category`, `idx_events_loc_cat`) keep search response latency under **18 ms** even at **5,000 frames**, and bulk transaction inserts complete 5,000 frames in **0.067 s**.
