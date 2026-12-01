"""Tests for the LangGraph agent routing, max-iteration guard, and logger."""
import json
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage

from agent import graph as ag
from agent.logger import log_event


def test_should_continue_routes_correctly():
    no_tools_state = {"messages": [AIMessage(content="Final answer")], "iteration": 0}
    assert ag.should_continue(no_tools_state) == "generation_node"

    with_tools_state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[{"name": "predict_churn", "args": {"features": {}}, "id": "tc_1"}],
            )
        ],
        "iteration": 2,
    }
    assert ag.should_continue(with_tools_state) == "tool_node"

    max_iter_state = {**with_tools_state, "iteration": 5}
    assert ag.should_continue(max_iter_state) == "force_final_node"


def test_generation_node_sets_status(tmp_path, monkeypatch):
    monkeypatch.setattr("agent.logger.DEFAULT_LOG_FILE", tmp_path / "agent_runs.jsonl")

    completed = ag.generation_node(
        {"messages": [AIMessage(content="Recommended offer: Loyalty Discount")], "iteration": 1}
    )
    assert completed == {"status": "completed"}

    needs_input = ag.generation_node(
        {"messages": [AIMessage(content="NEEDS_INPUT: Please provide tenure.")], "iteration": 0}
    )
    assert needs_input == {"status": "needs_input"}


def test_log_event_writes_jsonl(tmp_path):
    log_file = tmp_path / "test_log.jsonl"
    event = log_event(
        run_id="run_123",
        iteration=1,
        action="call_tool",
        tool_name="predict_churn",
        tool_input={"features": {"tenure": 3}},
        tool_output={"status": "ok", "tool": "predict_churn", "data": {"churn_prediction": "Yes"}, "error": None},
        log_path=log_file,
    )

    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["run_id"] == "run_123"
    assert parsed["iteration"] == 1
    assert parsed["action"] == "call_tool"
    assert parsed["tool_name"] == "predict_churn"
    assert parsed["timestamp"] == event["timestamp"]


def test_tool_node_executes_tool_and_logs(tmp_path, monkeypatch):
    log_file = tmp_path / "agent_runs.jsonl"
    monkeypatch.setattr("agent.logger.DEFAULT_LOG_FILE", log_file)

    fake_ai = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "predict_churn",
                "args": {
                    "features": {
                        "tenure": 3,
                        "MonthlyCharges": 80,
                        "Contract": "Month-to-month",
                        "InternetService": "Fiber optic",
                        "PaymentMethod": "Electronic check",
                        "SeniorCitizen": 0,
                        "TechSupport": "No",
                        "PaperlessBilling": "Yes",
                    }
                },
                "id": "call_1",
            }
        ],
    )
    state = {
        "messages": [HumanMessage(content="Check churn", id="msg_1"), fake_ai],
        "iteration": 0,
        "tool_results": [],
        "status": "running",
    }

    with patch.object(ag, "log_event", wraps=lambda **kw: log_event(**kw, log_path=log_file)):
        out = ag.tool_node(state)

    assert out["iteration"] == 1
    assert len(out["tool_results"]) == 1
    assert out["tool_results"][0]["status"] == "ok"
    assert log_file.exists()
