import json
from typing import Any
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from agent.graph import (
    agent_graph,
    llm_node,
    tool_node,
    _extract_text,
)
from agent.prompts import SYSTEM_PROMPT
app = FastAPI(title="TeleNova Retention Copilot API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory session store (restored automatically from frontend history if server restarts)
SESSION_STORE: dict[str, list] = {}


class HistoryItem(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    thread_id: str = "default_session"
    history: list[HistoryItem] = []


def _build_neo4j_subgraph(tool_results: list[dict[str, Any]]) -> dict[str, list[dict[str, str]]]:
    """Extract matched offers/segments/plans from tool outputs to render live in Cytoscape."""
    nodes: dict[str, dict[str, str]] = {}
    edges: list[dict[str, str]] = []

    for res in tool_results:
        if res.get("tool") != "query_retention_graph" or res.get("status") != "ok":
            continue
        data = res.get("data", {})
        offers = data.get("offers") or []
        plan_name = data.get("plan")
        segments = data.get("segments") or []

        if plan_name:
            pid = f"plan_{plan_name}"
            nodes[pid] = {"id": pid, "label": f"Plan:\n{plan_name}"}

        for seg in segments:
            sid = f"seg_{seg}"
            nodes[sid] = {"id": sid, "label": f"Segment:\n{seg}"}

        for off in offers:
            oname = off.get("name") or off.get("offer")
            if not oname:
                continue
            oid = f"off_{oname}"
            nodes[oid] = {"id": oid, "label": f"Offer:\n{oname}"}

            if plan_name:
                edges.append({"source": oid, "target": f"plan_{plan_name}", "label": "FOR_PLAN"})
            for seg in segments:
                edges.append({"source": oid, "target": f"seg_{seg}", "label": "TARGETS"})

    # Deduplicate edges
    unique_edges = []
    seen = set()
    for e in edges:
        key = (e["source"], e["target"], e["label"])
        if key not in seen:
            seen.add(key)
            unique_edges.append(e)

    return {"nodes": list(nodes.values()), "edges": unique_edges}


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    thread_id = req.thread_id

    # Restore session from frontend localStorage history if server restarted or session is missing
    if thread_id not in SESSION_STORE and req.history:
        restored_messages = []
        for item in req.history:
            if item.role == "user":
                restored_messages.append(HumanMessage(content=item.content))
            elif item.role == "assistant":
                restored_messages.append(AIMessage(content=item.content))
        SESSION_STORE[thread_id] = restored_messages

    history_msgs = list(SESSION_STORE.get(thread_id, []))
    history_msgs.append(HumanMessage(content=req.message))

    def event_generator():
        state = {
            "messages": history_msgs,
            "iteration": 0,
            "tool_results": [],
            "status": "running",
        }

        all_tool_results: list[dict] = []
        step_num = 0

        try:
            while True:
                step_num += 1
                llm_out = llm_node(state)
                ai_msg = llm_out["messages"][-1]
                state["messages"] = state["messages"] + [ai_msg]

                tool_calls = getattr(ai_msg, "tool_calls", None) or []

                if not tool_calls:
                    raw_answer = _extract_text(ai_msg.content)
                    clean_answer = (
                        raw_answer.strip()
                        .removeprefix("NEEDS_INPUT:")
                        .removeprefix("FINAL:")
                        .strip()
                    )

                    trace_event = {
                        "iteration": step_num,
                        "action": "final_answer",
                        "tool_name": None,
                        "reasoning": "Generated final grounded response.",
                        "tool_output": None,
                    }
                    yield f"data: {json.dumps({'type': 'trace', 'event': trace_event}, ensure_ascii=False)}\n\n"

                    # Persist updated conversation in SESSION_STORE
                    SESSION_STORE[thread_id] = state["messages"]

                    graph_data = _build_neo4j_subgraph(all_tool_results)
                    yield f"data: {json.dumps({'type': 'final', 'final_response': clean_answer, 'graph_data': graph_data}, ensure_ascii=False)}\n\n"
                    break

                if state["iteration"] >= 5:
                    final_msg = AIMessage(
                        content="Reached maximum tool iterations. Please refine your request."
                    )
                    SESSION_STORE[thread_id] = state["messages"] + [final_msg]
                    yield f"data: {json.dumps({'type': 'final', 'final_response': final_msg.content, 'graph_data': _build_neo4j_subgraph(all_tool_results)}, ensure_ascii=False)}\n\n"
                    break

                # Execute tools and stream each tool trace event
                tool_out = tool_node(state)
                state["messages"] = state["messages"] + tool_out["messages"]
                state["iteration"] = tool_out["iteration"]
                new_results = tool_out["tool_results"]
                all_tool_results.extend(new_results)

                for tc, res in zip(tool_calls, new_results):
                    trace_event = {
                        "iteration": step_num,
                        "action": "call_tool",
                        "tool_name": tc["name"],
                        "reasoning": f"Called {tc['name']} with {json.dumps(tc['args'], ensure_ascii=False)}",
                        "tool_output": res,
                    }
                    yield f"data: {json.dumps({'type': 'trace', 'event': trace_event}, ensure_ascii=False)}\n\n"
        except Exception as exc:
            err_msg = f"⚠️ حصل خطأ أثناء الاتصال بنموذج Gemini: {exc}"
            yield f"data: {json.dumps({'type': 'final', 'final_response': err_msg, 'graph_data': _build_neo4j_subgraph(all_tool_results)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")