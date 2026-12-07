import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from config import LOGS_DIR

DEFAULT_LOG_FILE = LOGS_DIR / "agent_runs.jsonl"


def log_event(
    *, # programmer should pass the arguments as parameter + value not the value itself .
    run_id: str,
    iteration: int,
    action: str,
    reasoning: Optional[str] = None,
    tool_name: Optional[str] = None,
    tool_input: Optional[dict[str, Any]] = None,
    tool_output: Optional[dict[str, Any]] = None,
    response: Optional[str] = None,
    error: Optional[str] = None,
    log_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Append a structured agent iteration event to logs/agent_runs.jsonl."""
    event = {
        "run_id": run_id,
        "iteration": iteration,
        "reasoning": reasoning,
        "action": action,
        "tool_name": tool_name,
        "tool_input": tool_input,
        "tool_output": tool_output,
        "response": response,
        "error": error,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    target = log_path or DEFAULT_LOG_FILE
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
    except Exception as exc:
        print(f"!!! [LOGGER] Failed to write log event: {exc}", flush=True)

    return event
