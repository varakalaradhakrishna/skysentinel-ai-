"""
Daily Report & FlytBase Evaluation PDF Generator for VigilAir AI.

Generates grounded daily security reports in Markdown and PDF formats directly
from SQLite session records, including summaries, event counts, alerts,
contextual investigations, and optional scalability benchmark results.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from fpdf import FPDF

from config import DATA_DIR, PROPERTY_NAME
from database.db_manager import DBManager
from modules.vision_analyzer import VisionAnalyzer


def _pdf_safe(text: str) -> str:
    """Normalize text for built-in PDF Helvetica font (Latin-1 safe)."""
    return (
        str(text)
        .replace("—", "-")
        .replace("–", "-")
        .replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
        .encode("latin-1", errors="replace")
        .decode("latin-1")
    )


class DailyReportGenerator:
    """Creates grounded Markdown and PDF security reports from SQLite records."""

    def __init__(self, db: DBManager) -> None:
        self.db = db

    def build_report_data(self, session_id: Optional[str] = None) -> Dict[str, Any]:
        """Collect all verified database statistics for reporting."""
        sessions = self.db.list_sessions()
        target_session = None
        if session_id:
            target_session = self.db.get_session(session_id)
        elif sessions:
            target_session = sessions[0]

        sid = target_session["session_id"] if target_session else None
        frames = self.db.search_frames(session_id=sid, limit=10000) if sid else []
        events = self.db.get_events(session_id=sid)
        alerts = self.db.get_alerts(session_id=sid)
        telemetry = self.db.get_telemetry(session_id=sid)
        repeated = self.db.get_repeated_appearances(min_count=2, session_id=sid)
        investigations = self.db.get_investigations()
        if sid:
            investigations = [i for i in investigations if i.get("session_id") == sid]

        one_sentence = (
            target_session.get("summary_text")
            if target_session and target_session.get("summary_text")
            else VisionAnalyzer.build_one_sentence_summary(
                events=events, alerts=alerts, total_frames=len(frames)
            )
        )

        category_counts: Dict[str, int] = {}
        zone_counts: Dict[str, int] = {}
        for ev in events:
            cat = ev.get("object_category", "unknown")
            loc = ev.get("location", "Unknown")
            category_counts[cat] = category_counts.get(cat, 0) + 1
            zone_counts[loc] = zone_counts.get(loc, 0) + 1

        severity_counts = {"High": 0, "Medium": 0, "Low": 0}
        for al in alerts:
            sev = al.get("severity", "Low")
            severity_counts[sev] = severity_counts.get(sev, 0) + 1

        return {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "property_name": PROPERTY_NAME,
            "session": target_session,
            "one_sentence_summary": one_sentence,
            "total_frames": len(frames),
            "total_events": len(events),
            "total_alerts": len(alerts),
            "total_telemetry": len(telemetry),
            "category_counts": category_counts,
            "zone_counts": zone_counts,
            "severity_counts": severity_counts,
            "repeated_appearances": repeated,
            "alerts": alerts,
            "events": events,
            "investigations": investigations,
            "sample_frames": frames[:8],
        }

    def generate_markdown_report(
        self,
        session_id: Optional[str] = None,
        benchmark_results: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """Render a complete Markdown daily security report."""
        data = self.build_report_data(session_id=session_id)
        sess = data["session"]
        sess_label = (
            f"{sess['session_name']} (`{sess['session_id']}`)" if sess else "All Sessions"
        )

        lines: List[str] = [
            "# VigilAir AI - Daily Drone Security Report",
            f"- **Generated At:** {data['generated_at']}",
            f"- **Property:** {data['property_name']}",
            f"- **Session:** {sess_label}",
            "",
            "## 1. Executive One-Sentence Summary",
            f"> {data['one_sentence_summary']}",
            "",
            "## 2. Session Metrics",
            f"- **Indexed Frames:** {data['total_frames']}",
            f"- **Telemetry Records (SIMULATED):** {data['total_telemetry']}",
            f"- **Logged Events:** {data['total_events']}",
            f"- **Security Alerts:** {data['total_alerts']} "
            f"(High: {data['severity_counts']['High']}, "
            f"Medium: {data['severity_counts']['Medium']}, "
            f"Low: {data['severity_counts']['Low']})",
            "",
            "## 3. Object & Zone Breakdown",
        ]

        if data["category_counts"]:
            for cat, cnt in data["category_counts"].items():
                lines.append(f"- **{cat}**: {cnt} observation(s)")
        else:
            lines.append("- No object detections logged.")

        lines.append("")
        lines.append("## 4. Repeated Appearance Observations")
        if data["repeated_appearances"]:
            for rep in data["repeated_appearances"]:
                lines.append(
                    f"- **{rep['object_description']}** ({rep['object_category']}): "
                    f"{rep['observation_count']} observations at timestamps `{rep['timestamps']}`"
                )
        else:
            lines.append("- No repeated object appearances recorded.")

        lines.append("")
        lines.append("## 5. Security Alerts & Investigations")
        if data["alerts"]:
            for al in data["alerts"]:
                lines.append(
                    f"### [{al['severity']}] {al['alert_type']} (`{al['alert_id']}`)"
                )
                lines.append(f"- **Timestamp:** `{al['timestamp']}` | **Location:** {al['location']}")
                lines.append(f"- **Trigger Frame:** `{al.get('frame_id') or 'Telemetry-only'}`")
                lines.append(f"- **Reason:** {al['reason']}")
                lines.append(f"- **Recommended Action:** {al['recommended_action']}")
        else:
            lines.append("- No security alerts triggered.")

        if data["investigations"]:
            lines.append("")
            lines.append("## 6. Contextual Agent Investigation Findings")
            for inv in data["investigations"]:
                lines.append(f"### Investigation `{inv['investigation_id']}` (Alert `{inv['alert_id']}`)")
                lines.append("**Confirmed Observations:**")
                lines.append(inv["confirmed_observations"])
                lines.append("**Possible Interpretations:**")
                lines.append(inv["possible_interpretations"])

        if benchmark_results:
            lines.append("")
            lines.append("## 7. Scalability Benchmark (Measured Results)")
            lines.append("| Frames | Processing (s) | DB Insert (s) | Search Latency (ms) | Indexed |")
            lines.append("| ---: | ---: | ---: | ---: | ---: |")
            for row in benchmark_results:
                lines.append(
                    f"| {row['frame_count']} | {row['processing_time_sec']:.4f} | "
                    f"{row['db_insert_time_sec']:.4f} | {row['search_time_ms']:.2f} | "
                    f"{row['indexed_frames']} |"
                )

        return "\n".join(lines)

    def generate_pdf_report(
        self,
        output_path: Optional[str | Path] = None,
        session_id: Optional[str] = None,
        benchmark_results: Optional[List[Dict[str, Any]]] = None,
    ) -> Path:
        """
        Export a formatted PDF report covering daily operations, AI architecture
        justification (YOLOv8n + BLIP vs. CLIP + LangChain), real frame examples,
        investigations, and scalability measurements.
        """
        data = self.build_report_data(session_id=session_id)
        target = Path(output_path) if output_path else (DATA_DIR / "VigilAir_AI_Report.pdf")
        target.parent.mkdir(parents=True, exist_ok=True)

        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        def write_block(text: str, h: float = 5.2) -> None:
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(pdf.epw, h, _pdf_safe(text), new_x="LMARGIN", new_y="NEXT")

        def section_title(title: str) -> None:
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "B", 12)
            pdf.cell(pdf.epw, 8, _pdf_safe(title), new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 10)

        # Title Banner
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(pdf.epw, 10, _pdf_safe("VigilAir AI - Drone Security Analyst Report"), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        write_block(f"Generated: {data['generated_at']} | Property: {data['property_name']}", h=6)
        pdf.ln(3)

        section_title("1. Executive One-Sentence Summary")
        write_block(data["one_sentence_summary"], h=5.5)
        pdf.ln(3)

        section_title("2. Operational Metrics")
        metrics_line = (
            f"Indexed Frames: {data['total_frames']} | "
            f"Telemetry Rows (Simulated): {data['total_telemetry']} | "
            f"Events: {data['total_events']} | "
            f"Alerts: {data['total_alerts']} "
            f"(High={data['severity_counts']['High']}, "
            f"Medium={data['severity_counts']['Medium']}, "
            f"Low={data['severity_counts']['Low']})"
        )
        write_block(metrics_line, h=5.5)
        pdf.ln(3)

        section_title("3. Model & Architecture Justification (BLIP vs. CLIP & Agent Design)")
        rationale = (
            "- Object Detection (YOLO11s + Tiled Inference + CLAHE): High-resolution (960px) full-frame pass "
            "fused with 2x2 overlapping tiles and low-light contrast enhancement for accurate small-object "
            "detection of persons, cars, trucks, motorcycles, and animals.\n"
            "- Vision-Language Model (BLIP base vs. CLIP): CLIP only scores predefined candidate text prompts, "
            "requiring fixed labels upfront. BLIP generates open-ended natural-language captions (e.g., vehicle "
            "color/context) that feed directly into SQLite text search and investigation context.\n"
            "- Agent Design (LangChain + SQLite): Separates deterministic SQL tool retrieval from reasoning, "
            "strictly distinguishing Confirmed Observations from Possible Interpretations."
        )
        write_block(rationale, h=5.2)
        pdf.ln(3)

        section_title("4. Sample Indexed Frame Observations")
        if data["sample_frames"]:
            for frm in data["sample_frames"][:5]:
                line = f"- {frm['frame_id']} [{frm['timestamp']}] ({frm.get('location', 'Unknown')}): {frm.get('vlm_caption', 'N/A')}"
                write_block(line)
        else:
            write_block("No frames recorded in the selected session.")
        pdf.ln(3)

        section_title("5. Triggered Security Alerts & Agent Recommendations")
        if data["alerts"]:
            for al in data["alerts"][:8]:
                block = (
                    f"[{al['severity']}] {al['alert_type']} ({al['alert_id']}) at {al['location']} @ {al['timestamp']}\n"
                    f"Reason: {al['reason']}\n"
                    f"Action: {al['recommended_action']}"
                )
                write_block(block)
                pdf.ln(2)
        else:
            write_block("No security alerts triggered in this session.")

        if data["investigations"]:
            pdf.ln(2)
            section_title("6. Contextual Investigation Outputs")
            for inv in data["investigations"][:4]:
                write_block(
                    f"Investigation {inv['investigation_id']} (Alert {inv['alert_id']}):\n"
                    f"Confirmed:\n{inv['confirmed_observations']}\n"
                    f"Interpretations:\n{inv['possible_interpretations']}"
                )
                pdf.ln(2)

        if benchmark_results:
            pdf.ln(2)
            section_title("7. Scalability Benchmark Results (Actual Measured Timings)")
            for row in benchmark_results:
                write_block(
                    f"- {row['frame_count']} frames: processing={row['processing_time_sec']:.4f}s, "
                    f"db_insert={row['db_insert_time_sec']:.4f}s, "
                    f"search={row['search_time_ms']:.2f}ms, indexed={row['indexed_frames']}"
                )

        pdf.output(str(target))
        return target
