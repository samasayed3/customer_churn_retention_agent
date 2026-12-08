import json
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END

from config import GEMINI_API_KEY
from agent.logger import log_event
from agent.state import AgentState
from agent.prompts import SYSTEM_PROMPT
from agent.tools import (
    predict_churn,
    compare_scenarios,
    query_retention_graph,
    search_policies,
)

# Map string tool names (returned by the LLM) to their actual callable Python functions
tools_map = {
    "predict_churn": predict_churn,
    "compare_scenarios": compare_scenarios,
    "query_retention_graph": query_retention_graph,
    "search_policies": search_policies,
}

_tool_list = list(tools_map.values())

_models = [
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.7-flash",
    "gemini-2.5-flash",
]

_base_llms = [
    ChatGoogleGenerativeAI(
        model=m,
        google_api_key=GEMINI_API_KEY,
        temperature=0,
        max_retries=2,
        timeout=60,
    )
    for m in _models
]

llm = _base_llms[0].with_fallbacks(_base_llms[1:])
llm_with_tools = _base_llms[0].bind_tools(_tool_list).with_fallbacks(
    [m.bind_tools(_tool_list) for m in _base_llms[1:]]
)


def _extract_text(content) -> str:
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content or "")


# Node 1: Reasoning step (LLM decides whether to call tools or write a user-facing response)
# Node 1: Reasoning step (LLM decides whether to call tools or write a user-facing response)
def llm_node(state: AgentState):
    print(f">>> [LLM_NODE] Iteration {state['iteration']} calling Gemini...", flush=True)
    messages_to_send = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm_with_tools.invoke(messages_to_send)

    # Guard against leaked internal reasoning when the model forgets to emit tool_calls
    content_text = _extract_text(response.content)
    leak_markers = (
        "Wait, looking at",
        "I can proceed directly",
        "The provided customer profile is missing",
        "Let me check the required fields",
    )
    if not getattr(response, "tool_calls", None) and any(m in content_text for m in leak_markers):
        print("!!! [LLM_NODE] Detected leaked reasoning without tool call, retrying...", flush=True)
        retry_messages = messages_to_send + [
            HumanMessage(
                content="Do not output internal reasoning or self-correction. Emit the required tool call immediately."
            )
        ]
        response = llm_with_tools.invoke(retry_messages)

    print(f"<<< [LLM_NODE] Done. Tool calls: {[tc['name'] for tc in (response.tool_calls or [])]}", flush=True)
    return {"messages": [response]}


def _get_run_id(state: AgentState) -> str:
    messages = state.get("messages") or []
    first_id = getattr(messages[0], "id", None) if messages else None
    return str(first_id or "default_run")


# Node 2: Tool execution step (runs requested tools and records results)
def tool_node(state: AgentState):
    last_message = state["messages"][-1]
    tool_response_messages = []
    new_tool_results = []
    next_iter = state["iteration"] + 1
    run_id = _get_run_id(state)

    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        tool_call_id = tool_call["id"]

        print(f"    --> [TOOL_NODE] Running {tool_name}...", flush=True)
        tool_func = tools_map[tool_name]
        result_json = tool_func.invoke(tool_args)
        print(f"    <-- [TOOL_NODE] Finished {tool_name}.", flush=True)

        err_msg = None
        if isinstance(result_json, dict) and result_json.get("status") == "error":
            err_obj = result_json.get("error") or {}
            err_msg = err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj)

        log_event(
            run_id=run_id,
            iteration=next_iter,
            action="call_tool",
            tool_name=tool_name,
            tool_input=tool_args,
            tool_output=result_json if isinstance(result_json, dict) else {"raw": result_json},
            error=err_msg,
        )

        tool_msg = ToolMessage(
            content=json.dumps(result_json, ensure_ascii=False),
            tool_call_id=tool_call_id,
        )
        tool_response_messages.append(tool_msg)
        new_tool_results.append(result_json)

    return {
        "messages": tool_response_messages,
        "tool_results": new_tool_results,
        "iteration": next_iter,
    }


# Node 3: Normal completion (reached when last_message.tool_calls is empty)
def generation_node(state: AgentState):
    last_message = state["messages"][-1]
    content = _extract_text(last_message.content)
    is_needs_input = content.strip().startswith("NEEDS_INPUT:")

    log_event(
        run_id=_get_run_id(state),
        iteration=max(1, state["iteration"]),
        action="ask_user" if is_needs_input else "final_answer",
        response=content,
    )

    if is_needs_input:
        return {"status": "needs_input"}

    return {"status": "completed"}


# Node 4: Safety fallback (reached when iteration >= 5 and the LLM still requests tools)
def force_final_node(state: AgentState):
    warning_msg = HumanMessage(
        content=(
            "You have reached the maximum limit of 5 tool iterations. "
            "Do not call any more tools. Provide the best possible final answer "
            "to the user now using only the information gathered so far."
        )
    )
    messages_to_send = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"] + [warning_msg]
    final_response = llm.invoke(messages_to_send)

    log_event(
        run_id=_get_run_id(state),
        iteration=state["iteration"],
        action="final_answer",
        reasoning="max_iterations_reached",
        response=_extract_text(final_response.content),
    )

    return {
        "messages": [final_response],
        "status": "max_iterations_reached",
    }


# Traffic router after llm_node: decides the next node based on tool_calls and iteration count
def should_continue(state: AgentState):
    last_message = state["messages"][-1]

    if not last_message.tool_calls:
        return "generation_node"

    if state["iteration"] >= 5:
        return "force_final_node"

    return "tool_node"


# Build and compile the LangGraph state machine
workflow = StateGraph(AgentState)

workflow.add_node("llm_node", llm_node)
workflow.add_node("tool_node", tool_node)
workflow.add_node("generation_node", generation_node)
workflow.add_node("force_final_node", force_final_node)

workflow.add_edge(START, "llm_node")

workflow.add_conditional_edges(
    "llm_node",
    should_continue,
    {
        "tool_node": "tool_node",
        "generation_node": "generation_node",
        "force_final_node": "force_final_node",
    },
)

workflow.add_edge("tool_node", "llm_node")
workflow.add_edge("generation_node", END)
workflow.add_edge("force_final_node", END)

agent_graph = workflow.compile()


# Entry function called by the UI or external modules to run a user query
def run_agent(user_input: str, chat_history: list = None):
    messages = list(chat_history) if chat_history else []
    messages.append(HumanMessage(content=user_input))

    initial_state = {
        "messages": messages,
        "iteration": 0,
        "tool_results": [],
        "status": "running",
    }

    final_state = agent_graph.invoke(initial_state)

    raw_answer = _extract_text(final_state["messages"][-1].content)
    clean_answer = (
        raw_answer.strip()
        .removeprefix("NEEDS_INPUT:")
        .removeprefix("FINAL:")
        .strip()
    )

    return {
        "answer": clean_answer,
        "messages": final_state["messages"],
        "tool_results": final_state["tool_results"],
        "status": final_state["status"],
    }


if __name__ == "__main__":
    png_bytes = agent_graph.get_graph().draw_mermaid_png()
    with open("agent_graph.png", "wb") as f:
        f.write(png_bytes)
    print("Graph diagram saved to agent_graph.png")