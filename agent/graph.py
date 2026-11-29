import json
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langgraph.graph import StateGraph, START, END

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

# Note: Initialize `llm` and `llm_with_tools = llm.bind_tools(list(tools_map.values()))` above


# Node 1: Reasoning step (LLM decides whether to call tools or write a user-facing response)
def llm_node(state: AgentState):
    # Combine system instructions with the full conversation history
    messages_to_send = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]

    # Invoke LLM with bound tools; returns an AIMessage containing `tool_calls` and/or `content`
    response = llm_with_tools.invoke(messages_to_send)
    return {"messages": [response]}


# Node 2: Tool execution step (runs requested tools and records results)
def tool_node(state: AgentState):
    # Get the latest AIMessage containing the tool call requests
    last_message = state["messages"][-1]

    tool_response_messages = []
    new_tool_results = []

    # Loop over all requested tools (each tool_call holds `name`, `args`, and `id`)
    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        tool_call_id = tool_call["id"]

        # Look up the matching function in tools_map and execute it with tool_args
        tool_func = tools_map[tool_name]
        result_json = tool_func.invoke(tool_args)

        # Wrap the JSON string inside a ToolMessage object linked to tool_call_id
        # so the LLM knows which request this response belongs to
        tool_msg = ToolMessage(
            content=json.dumps(result_json, ensure_ascii=False),
            tool_call_id=tool_call_id,
        )
        tool_response_messages.append(tool_msg)

        # Keep the raw JSON dictionary in tool_results (appended automatically via operator.add)
        new_tool_results.append(result_json)

    # Return updated messages, raw tool results, and increment iteration counter
    return {
        "messages": tool_response_messages,
        "tool_results": new_tool_results,
        "iteration": state["iteration"] + 1,
    }


# Node 3: Normal completion (reached when last_message.tool_calls is empty)
def generation_node(state: AgentState):
    last_message = state["messages"][-1]
    content = last_message.content

    # Check the LLM's explicit status prefix defined in the system prompt
    if isinstance(content, str) and content.strip().startswith("NEEDS_INPUT:"):
        return {"status": "needs_input"}

    return {"status": "completed"}


# Node 4: Safety fallback (reached when iteration >= 5 and the LLM still requests tools)
def force_final_node(state: AgentState):
    # Add a warning prompt instructing the LLM to answer using only existing data
    warning_msg = HumanMessage(
        content=(
            "You have reached the maximum limit of 5 tool iterations. "
            "Do not call any more tools. Provide the best possible final answer "
            "to the user now using only the information gathered so far."
        )
    )
    messages_to_send = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"] + [warning_msg]

    # Call the base LLM without tools to force a direct text answer
    final_response = llm.invoke(messages_to_send)

    return {
        "messages": [final_response],
        "status": "max_iterations_reached",
    }


# Traffic router after llm_node: decides the next node based on tool_calls and iteration count
def should_continue(state: AgentState):
    last_message = state["messages"][-1]

    # No tool calls requested -> LLM already wrote its response in `content`
    if not last_message.tool_calls:
        return "generation_node"

    # Tool calls requested, but iteration limit (5) reached -> force a final answer
    if state["iteration"] >= 5:
        return "force_final_node"

    # Otherwise -> proceed to execute the requested tools
    return "tool_node"


# Build and compile the LangGraph state machine
workflow = StateGraph(AgentState)

# Register all four nodes
workflow.add_node("llm_node", llm_node)
workflow.add_node("tool_node", tool_node)
workflow.add_node("generation_node", generation_node)
workflow.add_node("force_final_node", force_final_node)

# Entry point: always start at llm_node
workflow.add_edge(START, "llm_node")

# Conditional branching after llm_node using should_continue
workflow.add_conditional_edges(
    "llm_node",
    should_continue,
    {
        "tool_node": "tool_node",
        "generation_node": "generation_node",
        "force_final_node": "force_final_node",
    },
)

# Fixed one-way edges: tool_node loops back to llm_node; terminal nodes go to END
workflow.add_edge("tool_node", "llm_node")
workflow.add_edge("generation_node", END)
workflow.add_edge("force_final_node", END)

# Validate and compile the workflow into an executable graph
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

    # Strip internal status prefixes (`NEEDS_INPUT:` / `FINAL:`) before returning to the user
    raw_answer = final_state["messages"][-1].content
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
    # Save a visual diagram of the compiled LangGraph workflow
    png_bytes = agent_graph.get_graph().draw_mermaid_png()
    with open("agent_graph.png", "wb") as f:
        f.write(png_bytes)
    print("Graph diagram saved to agent_graph.png")