"""
LangChain Security Analyst Agent & Ask-Your-Drone-History Assistant.

Provides two core AI workflows:
1. Contextual Security Investigation Agent:
   Investigates triggered alerts using retrieved frames, nearby frames, prior
   events, and drone telemetry. Strictly separates CONFIRMED OBSERVATIONS
   from POSSIBLE INTERPRETATIONS.

2. Ask Your Drone History Assistant:
   Answers natural-language questions (and follow-ups via agent_memory)
   strictly grounded in actual SQLite records, always citing timestamps and
   frame IDs and never fabricating history.

Uses LangChain @tool abstractions backed by DBManager and ContextManager.
Supports optional OpenAI / Gemini / Ollama LLMs via environment variables,
and includes a deterministic, tool-backed local reasoning mode so the system
works reliably offline with zero external API dependencies.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from langchain_core.tools import tool

from config import GEMINI_MODEL, LLM_PROVIDER, OLLAMA_BASE_URL, OLLAMA_MODEL, OPENAI_MODEL
from database.db_manager import DBManager
from modules.context_manager import ContextManager, InvestigationContext


@dataclass
class AssistantResponse:
    """Structured answer returned by the Ask Your Drone History assistant."""

    answer: str
    cited_frames: List[str]
    sql_executed: str
    matched_records: List[Dict[str, Any]]
    agent_mode: str


class SecurityAnalystAgent:
    """LangChain-orchestrated Security Investigation and History QA Agent."""

    def __init__(
        self,
        db: DBManager,
        context_manager: Optional[ContextManager] = None,
        llm_provider: str = LLM_PROVIDER,
    ) -> None:
        self.db = db
        self.context_manager = context_manager or ContextManager(db)
        self.llm_provider = llm_provider
        self._llm = self._init_optional_llm()
        self.tools = self._build_langchain_tools()

    def _init_optional_llm(self) -> Any:
        """
        Optionally initialize a LangChain chat model if configured and keys exist.
        Returns None for local_fallback mode (tool-grounded deterministic reasoning).
        """
        provider = self.llm_provider
        if provider == "local_fallback":
            return None

        try:
            if provider in ("openai", "auto") and os.getenv("OPENAI_API_KEY"):
                from langchain_openai import ChatOpenAI  # type: ignore

                return ChatOpenAI(model=OPENAI_MODEL, temperature=0.0)
            if provider in ("gemini", "auto") and os.getenv("GOOGLE_API_KEY"):
                from langchain_google_genai import ChatGoogleGenerativeAI  # type: ignore

                return ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0.0)
            if provider == "ollama":
                from langchain_community.chat_models import ChatOllama

                return ChatOllama(base_url=OLLAMA_BASE_URL, model=OLLAMA_MODEL, temperature=0.0)
        except Exception:
            return None
        return None

    @property
    def active_mode(self) -> str:
        """Human-readable label describing the active reasoning mode."""
        return "langchain_llm" if self._llm is not None else "langchain_tools_local"

    def _build_langchain_tools(self) -> Dict[str, Any]:
        """Create LangChain @tool functions bound to this DBManager & ContextManager."""
        db = self.db

        @tool
        def query_vehicle_events(session_id: str = "") -> str:
            """Query all vehicle observations (car, truck, motorcycle) from the events table."""
            sid = session_id or None
            sql = (
                "SELECT event_id, frame_id, timestamp, object_category, object_description, "
                "location, confidence, appearance_count FROM events "
                "WHERE object_category IN ('car', 'truck', 'motorcycle')"
            )
            if sid:
                sql += f" AND session_id = '{sid}'"
            sql += " ORDER BY timestamp ASC"
            rows = db.execute_readonly_select(sql, limit=100)
            return json.dumps({"sql": sql, "rows": rows})

        @tool
        def query_category_frames(category: str, session_id: str = "") -> str:
            """Retrieve all frames containing a given object category (e.g., truck, person, car)."""
            sid = session_id or None
            rows = db.get_detections_by_category(category=category, session_id=sid)
            sql = (
                f"SELECT d.*, f.timestamp, f.image_path, f.vlm_caption FROM detected_objects d "
                f"JOIN frames f ON d.frame_id = f.frame_id WHERE LOWER(d.object_category) = LOWER('{category}')"
            )
            return json.dumps({"sql": sql, "rows": rows})

        @tool
        def query_location_events(location: str, session_id: str = "") -> str:
            """Retrieve all events recorded near a property zone (e.g., Main Gate, Garage)."""
            sid = session_id or None
            rows = db.get_events_near_location(location=location, session_id=sid)
            sql = f"SELECT * FROM events WHERE LOWER(location) = LOWER('{location}')"
            return json.dumps({"sql": sql, "rows": rows})

        @tool
        def query_midnight_activity(session_id: str = "") -> str:
            """Check for persons or activity recorded during midnight hours (00:00 to 05:00)."""
            sid = session_id or None
            sql = (
                "SELECT event_id, frame_id, timestamp, object_category, object_description, location, confidence "
                "FROM events WHERE CAST(substr(timestamp, 12, 2) AS INTEGER) BETWEEN 0 AND 4"
            )
            if sid:
                sql += f" AND session_id = '{sid}'"
            sql += " ORDER BY timestamp ASC"
            rows = db.execute_readonly_select(sql, limit=100)
            return json.dumps({"sql": sql, "rows": rows})

        @tool
        def query_alerts_summary(session_id: str = "") -> str:
            """Retrieve security alerts ordered by severity (High -> Medium -> Low) and timestamp."""
            sid = session_id or None
            rows = db.get_alerts(session_id=sid)
            sql = "SELECT * FROM alerts ORDER BY severity_priority, timestamp DESC"
            return json.dumps({"sql": sql, "rows": rows})

        @tool
        def query_repeated_objects(session_id: str = "") -> str:
            """Query objects observed multiple times across timestamps."""
            sid = session_id or None
            rows = db.get_repeated_appearances(min_count=2, session_id=sid)
            sql = "SELECT object_category, object_description, COUNT(*) AS observation_count FROM events GROUP BY ..."
            return json.dumps({"sql": sql, "rows": rows})

        return {
            "query_vehicle_events": query_vehicle_events,
            "query_category_frames": query_category_frames,
            "query_location_events": query_location_events,
            "query_midnight_activity": query_midnight_activity,
            "query_alerts_summary": query_alerts_summary,
            "query_repeated_objects": query_repeated_objects,
        }

    # ------------------------------------------------------------------
    # 1. Contextual Security Investigation Agent (Section 9)
    # ------------------------------------------------------------------
    def investigate_alert(
        self,
        alert_id: str,
        nearby_window: int = 2,
        persist: bool = True,
    ) -> Dict[str, Any]:
        """
        Execute the 9-step Contextual Security Investigation workflow for an alert.
        Distinguishes strictly between Confirmed Observations and Possible Interpretations.
        """
        ctx = self.context_manager.build_alert_context(
            alert_id=alert_id, nearby_window=nearby_window
        )
        if ctx is None:
            raise ValueError(f"Alert not found: {alert_id}")

        confirmed = self._build_confirmed_observations(ctx)
        interpretations = self._build_possible_interpretations(ctx)
        telemetry_summary = self._summarize_telemetry(ctx)
        recommended_action = ctx.alert["recommended_action"]

        # If an external LLM is explicitly configured, let it refine wording
        # strictly from the verified facts without inventing data.
        if self._llm is not None:
            confirmed, interpretations, recommended_action = self._llm_refine_investigation(
                ctx, confirmed, interpretations, recommended_action
            )

        supporting_frame_ids = [
            f["frame_id"] for f in ctx.supporting_frames if f.get("frame_id")
        ]

        investigation_record = {
            "investigation_id": f"INV-{uuid.uuid4().hex[:8].upper()}",
            "alert_id": alert_id,
            "session_id": ctx.alert["session_id"],
            "confirmed_observations": confirmed,
            "possible_interpretations": interpretations,
            "supporting_frames": supporting_frame_ids,
            "telemetry_summary": telemetry_summary,
            "rules_evaluated": ctx.applicable_rules,
            "recommended_action": recommended_action,
            "agent_mode": self.active_mode,
        }

        if persist:
            self.db.insert_investigation(investigation_record)

        investigation_record["context"] = ctx.to_dict()
        return investigation_record

    @staticmethod
    def _summarize_telemetry(ctx: InvestigationContext) -> str:
        tel = ctx.associated_telemetry
        if not tel:
            return "No telemetry record associated within window."
        sim_tag = "[SIMULATED] " if tel.get("is_simulated", 1) else ""
        return (
            f"{sim_tag}Drone {tel['drone_id']} at zone '{tel['monitoring_zone']}' "
            f"({tel['timestamp']}): status={tel['flight_status']}, "
            f"camera={tel['camera_status']}, alt={tel['altitude_m']}m, "
            f"battery={tel['battery_pct']}%, GPS=({tel['latitude']}, {tel['longitude']})."
        )

    @staticmethod
    def _build_confirmed_observations(ctx: InvestigationContext) -> str:
        alert = ctx.alert
        lines: List[str] = [
            f"- Alert {alert['alert_id']} ({alert['alert_type']}, Severity: {alert['severity']}) "
            f"triggered at {alert['timestamp']} in zone '{alert['location']}'.",
            f"- Rule trigger reason: {alert['reason']}",
        ]

        if ctx.trigger_frame:
            tf = ctx.trigger_frame
            dets = tf.get("detections", [])
            det_text = (
                ", ".join(f"{d['description']} ({d['confidence']:.2f})" for d in dets)
                if dets
                else "none recorded"
            )
            lines.append(
                f"- Triggering frame {tf['frame_id']} ({tf['timestamp']}): "
                f"caption=\"{tf.get('vlm_caption', 'N/A')}\"; detections=[{det_text}]."
            )

        if ctx.nearby_frames:
            nearby_desc = ", ".join(
                f"{nf['frame_id']}@{nf['timestamp']}" for nf in ctx.nearby_frames
            )
            lines.append(f"- Nearby context frames inspected ({len(ctx.nearby_frames)}): {nearby_desc}.")

        if ctx.prior_location_events:
            lines.append(
                f"- Prior/current events recorded at {alert['location']}: "
                f"{len(ctx.prior_location_events)} observation(s) up to {alert['timestamp']}."
            )

        lines.append(f"- Associated telemetry: {SecurityAnalystAgent._summarize_telemetry(ctx)}")
        return "\n".join(lines)

    @staticmethod
    def _build_possible_interpretations(ctx: InvestigationContext) -> str:
        rule_id = ctx.alert.get("rule_id", "")
        loc = ctx.alert.get("location", "the monitored zone")
        interpretations: List[str] = []

        if rule_id == "R1_MIDNIGHT_MAIN_GATE_PERSON":
            interpretations.append(
                f"- Possible unauthorized after-hours approach or perimeter probing near {loc}."
            )
            interpretations.append(
                "- Alternative benign possibility: scheduled night security guard, maintenance staff, "
                "or authorized resident arriving late (requires visual/badge verification)."
            )
        elif rule_id == "R2_RESTRICTED_AREA_LOITERING":
            interpretations.append(
                f"- Extended dwell duration in {loc} may indicate loitering, reconnaissance, or "
                "awaiting access during restricted hours."
            )
            interpretations.append(
                "- Alternative possibility: stranded visitor or authorized worker awaiting gate release."
            )
        elif rule_id == "R3_RESTRICTED_ZONE_VEHICLE":
            interpretations.append(
                f"- Vehicle entry into vehicle-restricted zone '{loc}' could indicate unauthorized "
                "bypass of main access controls or misrouted delivery."
            )
        elif rule_id == "R4_REPEATED_VEHICLE_APPEARANCE":
            interpretations.append(
                "- Multiple sightings of a visually similar vehicle may reflect repeated visits, "
                "shift-change shuttle/delivery loops, or two distinct vehicles of similar color/type "
                "(physical re-identification is not claimed without license-plate/VIN tracking)."
            )
        elif rule_id == "R5_UNUSUAL_HOURS_ACTIVITY":
            interpretations.append(
                f"- Activity outside normal property hours at {loc} may warrant verification against "
                "scheduled after-hours work orders."
            )
        elif rule_id == "R6_ABNORMAL_TELEMETRY":
            interpretations.append(
                "- Simulated drone altitude drop, battery depletion, or degraded camera feed could "
                "indicate hardware/power fault, wind disturbance, or sensor communication loss."
            )
        else:
            interpretations.append("- Event diverged from baseline property policy; requires operator review.")

        return "\n".join(interpretations)

    def _llm_refine_investigation(
        self,
        ctx: InvestigationContext,
        confirmed: str,
        interpretations: str,
        recommended_action: str,
    ) -> tuple[str, str, str]:
        """Use configured LLM to polish the investigation report strictly from facts."""
        try:
            prompt = (
                "You are SkySentinel AI, a drone security analyst. Rewrite the following verified "
                "evidence into crisp JSON with keys: confirmed_observations, possible_interpretations, "
                "recommended_action. NEVER invent new timestamps, frame IDs, or object identity claims.\n\n"
                f"CONFIRMED:\n{confirmed}\n\nINTERPRETATIONS:\n{interpretations}\n\n"
                f"RECOMMENDED:\n{recommended_action}"
            )
            msg = self._llm.invoke(prompt)
            raw = msg.content if hasattr(msg, "content") else str(msg)
            parsed = json.loads(raw.strip().strip("```json").strip("```"))
            return (
                str(parsed.get("confirmed_observations", confirmed)),
                str(parsed.get("possible_interpretations", interpretations)),
                str(parsed.get("recommended_action", recommended_action)),
            )
        except Exception:
            return confirmed, interpretations, recommended_action

    # ------------------------------------------------------------------
    # 2. Ask Your Drone History Assistant (Section 10)
    # ------------------------------------------------------------------
    def answer_question(
        self,
        question: str,
        conversation_id: str = "default-chat",
        session_id: Optional[str] = None,
    ) -> AssistantResponse:
        """
        Answer a natural-language question about drone history strictly from SQLite.
        Maintains multi-turn context in agent_memory.
        """
        cleaned_q = question.strip()
        if not cleaned_q:
            return AssistantResponse(
                answer="Please enter a question about recorded drone events, frames, or alerts.",
                cited_frames=[],
                sql_executed="",
                matched_records=[],
                agent_mode=self.active_mode,
            )

        history = self.context_manager.get_history(conversation_id=conversation_id, limit=8)
        self.context_manager.save_turn(
            conversation_id=conversation_id,
            role="user",
            content=cleaned_q,
            session_id=session_id,
        )

        response = self._route_and_answer(
            question=cleaned_q,
            history=history,
            session_id=session_id,
        )

        if self._llm is not None and response.matched_records:
            response = self._llm_polish_answer(cleaned_q, response)

        self.context_manager.save_turn(
            conversation_id=conversation_id,
            role="assistant",
            content=response.answer,
            session_id=session_id,
            cited_frames=response.cited_frames,
            sql_executed=response.sql_executed,
        )
        return response

    def _route_and_answer(
        self,
        question: str,
        history: List[Dict[str, Any]],
        session_id: Optional[str],
    ) -> AssistantResponse:
        q = question.lower()
        sid_arg = session_id or ""

        # Check follow-up references using conversation history
        prior_frames: List[str] = []
        prior_text = ""
        for msg in reversed(history):
            if msg.get("role") == "assistant" and msg.get("cited_frames"):
                prior_frames = msg["cited_frames"]
                prior_text = msg.get("content", "")
                break

        # 1. Follow-up: "Which frames were those?" / "Show those frames" / "Tell me more about them"
        if any(p in q for p in ("those frames", "which frames", "show them", "more about that", "what about those")):
            if prior_frames:
                placeholders = ",".join(f"'{fid}'" for fid in prior_frames)
                sql = f"SELECT frame_id, timestamp, vlm_caption, image_path FROM frames WHERE frame_id IN ({placeholders}) ORDER BY timestamp ASC"
                rows = self.db.execute_readonly_select(sql, limit=50)
                details = "\n".join(
                    f"- **{r['frame_id']}** ({r['timestamp']}): {r.get('vlm_caption') or 'No caption'}"
                    for r in rows
                )
                return AssistantResponse(
                    answer=f"Details for the previously referenced frames:\n{details}" if rows else "No matching frame records found.",
                    cited_frames=[r["frame_id"] for r in rows],
                    sql_executed=sql,
                    matched_records=rows,
                    agent_mode=self.active_mode,
                )

        # 2. Highest-priority alert / Why was the last alert generated?
        if "highest" in q and "alert" in q or "priority alert" in q or "most severe" in q:
            payload = json.loads(self.tools["query_alerts_summary"].invoke({"session_id": sid_arg}))
            rows = payload["rows"]
            if not rows:
                return AssistantResponse(
                    answer="No security alerts are currently recorded in the database.",
                    cited_frames=[],
                    sql_executed=payload["sql"],
                    matched_records=[],
                    agent_mode=self.active_mode,
                )
            top = rows[0]
            frames = self.db.get_frames_for_alert(top["alert_id"])
            fids = [f["frame_id"] for f in frames] or ([top["frame_id"]] if top.get("frame_id") else [])
            ans = (
                f"The highest-priority alert is **{top['alert_id']}** (**{top['severity']}** — "
                f"{top['alert_type']}) at **{top['location']}** on `{top['timestamp']}`.\n"
                f"- **Reason:** {top['reason']}\n"
                f"- **Supporting frames:** {', '.join(fids) if fids else 'None (telemetry alert)'}\n"
                f"- **Recommended action:** {top['recommended_action']}"
            )
            return AssistantResponse(
                answer=ans,
                cited_frames=fids,
                sql_executed=payload["sql"],
                matched_records=[top],
                agent_mode=self.active_mode,
            )

        if "why" in q and ("last alert" in q or "latest alert" in q or "alert" in q):
            sql = "SELECT * FROM alerts"
            if session_id:
                sql += f" WHERE session_id = '{session_id}'"
            sql += " ORDER BY timestamp DESC LIMIT 1"
            rows = self.db.execute_readonly_select(sql, limit=1)
            if not rows:
                return AssistantResponse(
                    answer="No alerts have been generated in the database yet.",
                    cited_frames=[],
                    sql_executed=sql,
                    matched_records=[],
                    agent_mode=self.active_mode,
                )
            last = rows[0]
            frames = self.db.get_frames_for_alert(last["alert_id"])
            fids = [f["frame_id"] for f in frames] or ([last["frame_id"]] if last.get("frame_id") else [])
            ans = (
                f"The latest alert **{last['alert_id']}** ({last['alert_type']}, Severity: **{last['severity']}**) "
                f"was generated at `{last['timestamp']}` in **{last['location']}** because:\n"
                f"{last['reason']}\n"
                f"- **Supporting frame(s):** {', '.join(fids) if fids else 'Telemetry-only alert'}"
            )
            return AssistantResponse(
                answer=ans,
                cited_frames=fids,
                sql_executed=sql,
                matched_records=rows,
                agent_mode=self.active_mode,
            )

        # 3. Midnight / after-midnight detections
        if "midnight" in q or "after 12" in q or "night" in q:
            payload = json.loads(self.tools["query_midnight_activity"].invoke({"session_id": sid_arg}))
            rows = payload["rows"]
            if not rows:
                return AssistantResponse(
                    answer="No detections were recorded during midnight hours (00:00–05:00) in the database.",
                    cited_frames=[],
                    sql_executed=payload["sql"],
                    matched_records=[],
                    agent_mode=self.active_mode,
                )
            fids = list(dict.fromkeys(r["frame_id"] for r in rows if r.get("frame_id")))
            summary_lines = [
                f"- `{r['timestamp']}` | **{r['object_category']}** ({r['object_description']}) at **{r['location']}** [Frame: `{r['frame_id']}`]"
                for r in rows[:10]
            ]
            return AssistantResponse(
                answer=f"Yes — **{len(rows)}** midnight-window detection(s) were recorded between 00:00 and 05:00:\n" + "\n".join(summary_lines),
                cited_frames=fids,
                sql_executed=payload["sql"],
                matched_records=rows,
                agent_mode=self.active_mode,
            )

        # 4. Specific colored vehicle or repeated object count (e.g., "blue truck", "blue pickup")
        color_match = re.search(r"\b(blue|red|white|black|gray|green|yellow|orange)\b", q)
        cat_match = re.search(r"\b(truck|pickup|car|motorcycle|person|animal)\b", q)
        if ("how many times" in q or "repeated" in q or color_match) and cat_match:
            cat_word = "truck" if cat_match.group(1) == "pickup" else cat_match.group(1)
            color_word = color_match.group(1) if color_match else ""
            sql = (
                "SELECT event_id, frame_id, timestamp, object_category, object_description, location, confidence "
                f"FROM events WHERE LOWER(object_category) = '{cat_word}'"
            )
            if color_word:
                sql += f" AND LOWER(object_description) LIKE '%{color_word}%'"
            if session_id:
                sql += f" AND session_id = '{session_id}'"
            sql += " ORDER BY timestamp ASC"
            rows = self.db.execute_readonly_select(sql, limit=100)
            if not rows:
                return AssistantResponse(
                    answer=f"0 matching '{(color_word + ' ' + cat_word).strip()}' observations were found in the database.",
                    cited_frames=[],
                    sql_executed=sql,
                    matched_records=[],
                    agent_mode=self.active_mode,
                )
            fids = list(dict.fromkeys(r["frame_id"] for r in rows if r.get("frame_id")))
            bullets = "\n".join(
                f"- `{r['timestamp']}` at **{r['location']}** ({r['object_description']}, conf {r['confidence']:.2f}) [Frame: `{r['frame_id']}`]"
                for r in rows
            )
            return AssistantResponse(
                answer=(
                    f"Recorded **{len(rows)}** observation(s) matching **{(color_word + ' ' + cat_word).strip()}**:\n"
                    f"{bullets}\n\n"
                    "*Note: Observation count reflects visually matching detections, not confirmed physical vehicle re-identification.*"
                ),
                cited_frames=fids,
                sql_executed=sql,
                matched_records=rows,
                agent_mode=self.active_mode,
            )

        # 5. "Show all truck-related frames" (or car/person frames)
        if ("show" in q or "frames" in q or "list" in q) and cat_match:
            cat_word = "truck" if cat_match.group(1) == "pickup" else cat_match.group(1)
            payload = json.loads(
                self.tools["query_category_frames"].invoke({"category": cat_word, "session_id": sid_arg})
            )
            rows = payload["rows"]
            if not rows:
                return AssistantResponse(
                    answer=f"No frames containing '{cat_word}' detections were found in the database.",
                    cited_frames=[],
                    sql_executed=payload["sql"],
                    matched_records=[],
                    agent_mode=self.active_mode,
                )
            fids = list(dict.fromkeys(r["frame_id"] for r in rows if r.get("frame_id")))
            lines = "\n".join(
                f"- **{r['frame_id']}** (`{r['timestamp']}`): {r['description']} (conf {r['confidence']:.2f}) — Caption: \"{r.get('vlm_caption', '')}\""
                for r in rows[:15]
            )
            return AssistantResponse(
                answer=f"Found **{len(rows)}** {cat_word} detection(s) across **{len(fids)}** frame(s):\n{lines}",
                cited_frames=fids,
                sql_executed=payload["sql"],
                matched_records=rows,
                agent_mode=self.active_mode,
            )

        # 6. "How many vehicles appeared today?"
        if "how many" in q and ("vehicle" in q or "vehicles" in q or "cars" in q):
            payload = json.loads(self.tools["query_vehicle_events"].invoke({"session_id": sid_arg}))
            rows = payload["rows"]
            fids = list(dict.fromkeys(r["frame_id"] for r in rows if r.get("frame_id")))
            if not rows:
                return AssistantResponse(
                    answer="0 vehicle observations are recorded in the database.",
                    cited_frames=[],
                    sql_executed=payload["sql"],
                    matched_records=[],
                    agent_mode=self.active_mode,
                )
            by_cat: Dict[str, int] = {}
            for r in rows:
                by_cat[r["object_category"]] = by_cat.get(r["object_category"], 0) + 1
            breakdown = ", ".join(f"{k}: {v}" for k, v in by_cat.items())
            lines = "\n".join(
                f"- `{r['timestamp']}` | {r['object_description']} at **{r['location']}** [Frame: `{r['frame_id']}`]"
                for r in rows[:10]
            )
            return AssistantResponse(
                answer=(
                    f"A total of **{len(rows)}** vehicle observation(s) were recorded ({breakdown}):\n{lines}"
                ),
                cited_frames=fids,
                sql_executed=payload["sql"],
                matched_records=rows,
                agent_mode=self.active_mode,
            )

        # 7. Location-specific questions ("What happened near the main gate?" / garage / rear entrance / parking area)
        for zone in ("Main Gate", "Garage", "Rear Entrance", "Parking Area"):
            if zone.lower() in q:
                payload = json.loads(
                    self.tools["query_location_events"].invoke({"location": zone, "session_id": sid_arg})
                )
                rows = payload["rows"]
                if not rows:
                    return AssistantResponse(
                        answer=f"No events were recorded near **{zone}** in the database.",
                        cited_frames=[],
                        sql_executed=payload["sql"],
                        matched_records=[],
                        agent_mode=self.active_mode,
                    )
                fids = list(dict.fromkeys(r["frame_id"] for r in rows if r.get("frame_id")))
                lines = "\n".join(
                    f"- `{r['timestamp']}` | **{r['object_description']}** ({r['event_type']}, conf {r['confidence']:.2f}) [Frame: `{r['frame_id']}`]"
                    for r in rows[:15]
                )
                return AssistantResponse(
                    answer=f"Recorded **{len(rows)}** event(s) near **{zone}**:\n{lines}",
                    cited_frames=fids,
                    sql_executed=payload["sql"],
                    matched_records=rows,
                    agent_mode=self.active_mode,
                )

        # 8. General "What objects were in the video?" / summary query (also handles follow-up context)
        sql = "SELECT event_id, frame_id, timestamp, object_category, object_description, location, confidence FROM events"
        if session_id:
            sql += f" WHERE session_id = '{session_id}'"
        sql += " ORDER BY timestamp ASC"
        rows = self.db.execute_readonly_select(sql, limit=50)
        if not rows:
            return AssistantResponse(
                answer="No events have been indexed in the database yet. Process a video or load the simulated shift first.",
                cited_frames=[],
                sql_executed=sql,
                matched_records=[],
                agent_mode=self.active_mode,
            )
        fids = list(dict.fromkeys(r["frame_id"] for r in rows if r.get("frame_id")))
        counts: Dict[str, int] = {}
        for r in rows:
            counts[r["object_category"]] = counts.get(r["object_category"], 0) + 1
        summary = ", ".join(f"{k}: {v}" for k, v in counts.items())
        sample_lines = "\n".join(
            f"- `{r['timestamp']}` | {r['object_description']} at **{r['location']}** [Frame: `{r['frame_id']}`]"
            for r in rows[:10]
        )
        follow_note = f" (Context from prior turn retained)" if prior_text else ""
        return AssistantResponse(
            answer=f"Recorded **{len(rows)}** total event(s){follow_note} ({summary}):\n{sample_lines}",
            cited_frames=fids,
            sql_executed=sql,
            matched_records=rows,
            agent_mode=self.active_mode,
        )

    def _llm_polish_answer(self, question: str, base_resp: AssistantResponse) -> AssistantResponse:
        """Optional LLM formatting strictly constrained to retrieved SQLite rows."""
        try:
            prompt = (
                "Answer the user's question concisely using ONLY these verified SQLite rows. "
                "Cite exact timestamps and frame_ids. Never invent facts.\n"
                f"Question: {question}\n"
                f"Rows: {json.dumps(base_resp.matched_records[:20])}"
            )
            msg = self._llm.invoke(prompt)
            text = msg.content if hasattr(msg, "content") else str(msg)
            return AssistantResponse(
                answer=text.strip(),
                cited_frames=base_resp.cited_frames,
                sql_executed=base_resp.sql_executed,
                matched_records=base_resp.matched_records,
                agent_mode="langchain_llm",
            )
        except Exception:
            return base_resp
