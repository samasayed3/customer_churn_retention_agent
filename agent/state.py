from typing import Annotated, TypedDict, List, Dict, Any
from langgraph.graph.message import add_messages
import operator


# AgentState acts as the shared memory (a Python dictionary) passed between all nodes in LangGraph.
# TypedDict enforces the exact keys and data types allowed inside this state dictionary.
class AgentState(TypedDict):
    # 1. Conversation history:
    # - Uses List[Any] instead of List[str] because LangChain stores message objects
    #   (HumanMessage, AIMessage, ToolMessage), not plain strings.
    # - Annotated attaches metadata to this field so LangGraph knows to use `add_messages` as a Reducer.
    # - Why not list.append()? Because LangGraph nodes return partial updates (a new dict).
    #   Without `add_messages`, returning {"messages": [new_msg]} would overwrite old messages.
    #   `add_messages` safely merges old + new messages into a new list and preserves history for live tracing.
    messages: Annotated[List[Any], add_messages]

    # 2. Loop counter:
    # - Starts at 0 and increments by 1 after each tool execution.
    # - Prevents infinite loops and memory overhead by stopping at max_iterations (5).
    iteration: int

    # 3. Clean archive of tool outputs:
    # - List[Dict[str, Any]] means a list of JSON objects (each dict has string keys like "status"/"data"
    #   and values of any type: strings, floats, lists, or nested dicts).
    
    tool_results: Annotated[List[Dict[str, Any]], operator.add]

    # 4. Current execution status of the agent (e.g., "running", "ask_user", "completed").
    status: str

   