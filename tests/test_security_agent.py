"""Tests for ContextManager and SecurityAnalystAgent (context retrieval, Q&A grounding, follow-ups)."""

from __future__ import annotations

from database.db_manager import DBManager
from modules.pipeline import seed_simulated_day_shift
from modules.security_agent import SecurityAnalystAgent


def test_agent_investigation_context_and_separation(temp_db: DBManager) -> None:
    sid = seed_simulated_day_shift(temp_db, base_date="2026-12-01", auto_investigate=False)
    alerts = temp_db.get_alerts(session_id=sid)
    assert len(alerts) >= 4

    agent = SecurityAnalystAgent(db=temp_db)
    target_alert = next(a for a in alerts if a["rule_id"] == "R1_MIDNIGHT_MAIN_GATE_PERSON")

    inv = agent.investigate_alert(alert_id=target_alert["alert_id"], persist=True)
    assert "confirmed_observations" in inv
    assert "possible_interpretations" in inv
    assert target_alert["frame_id"] in inv["confirmed_observations"]
    assert "Main Gate" in inv["confirmed_observations"]
    assert len(inv["supporting_frames"]) >= 1
    assert len(temp_db.get_investigations(alert_id=target_alert["alert_id"])) == 1


def test_ask_your_drone_history_and_followup_memory(temp_db: DBManager) -> None:
    sid = seed_simulated_day_shift(temp_db, base_date="2026-12-01", auto_investigate=False)
    agent = SecurityAnalystAgent(db=temp_db)
    conv_id = "test-conv-1"

    r_vehicles = agent.answer_question("How many vehicles appeared today?", conversation_id=conv_id, session_id=sid)
    assert "4" in r_vehicles.answer
    assert len(r_vehicles.cited_frames) >= 3

    r_blue = agent.answer_question("How many times was the blue truck detected?", conversation_id=conv_id, session_id=sid)
    assert "2" in r_blue.answer
    assert "re-identification" in r_blue.answer.lower()

    r_midnight = agent.answer_question("Was anyone detected after midnight?", conversation_id=conv_id, session_id=sid)
    assert "main gate" in r_midnight.answer.lower()
    assert len(r_midnight.cited_frames) >= 1

    # Follow-up question relying on agent_memory
    r_followup = agent.answer_question("Which frames were those?", conversation_id=conv_id, session_id=sid)
    assert any(fid in r_followup.answer for fid in r_midnight.cited_frames)


def test_agent_never_fabricates_on_empty_database(temp_db: DBManager) -> None:
    agent = SecurityAnalystAgent(db=temp_db)
    resp = agent.answer_question("How many times was the blue truck detected?", conversation_id="empty-conv")
    assert "0 matching" in resp.answer
    assert resp.cited_frames == []
