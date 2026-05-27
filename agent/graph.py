"""LangGraph graph construction — wires together router, agent, tools, and fallback."""
from __future__ import annotations

from langgraph.graph import StateGraph, END

from config import get_settings
from agent.state import AgentState
from agent.router import route_query
from agent.nodes import get_agent_node, get_tool_node, out_of_scope_node, fallback_node
from memory.checkpointer import get_checkpointer


def _route_after_classification(state: AgentState) -> str:
    """Route based on query classification result."""
    query_type = state.get("query_type")
    if query_type == "out_of_scope":
        return "out_of_scope"
    return "agent"  # Both structured and unstructured go to agent


def _should_continue(state: AgentState) -> str:
    """Decide whether to continue the agent loop, execute tools, or stop."""
    settings = get_settings()

    # Check iteration limit
    if state.get("iteration_count", 0) >= settings.max_iterations:
        return "fallback"

    # Check if the last message has tool calls
    messages = state.get("messages", [])
    if not messages:
        return "end"

    last_message = messages[-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"

    return "end"


def build_graph():
    """Build and compile the LangGraph agent graph.

    Graph structure::

        router -> (out_of_scope | agent)
        agent  -> (tools | fallback | END)
        tools  -> agent
        out_of_scope -> END
        fallback     -> END

    Returns the compiled graph with SqliteSaver checkpointer.
    """
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("router", route_query)
    graph.add_node("agent", get_agent_node())
    graph.add_node("tools", get_tool_node())
    graph.add_node("out_of_scope", out_of_scope_node)
    graph.add_node("fallback", fallback_node)

    # Set entry point
    graph.set_entry_point("router")

    # Router -> agent or out_of_scope
    graph.add_conditional_edges(
        "router",
        _route_after_classification,
        {"agent": "agent", "out_of_scope": "out_of_scope"},
    )

    # Agent -> tools, fallback, or END
    graph.add_conditional_edges(
        "agent",
        _should_continue,
        {"tools": "tools", "fallback": "fallback", "end": END},
    )

    # Tools -> back to agent
    graph.add_edge("tools", "agent")

    # Terminal nodes
    graph.add_edge("out_of_scope", END)
    graph.add_edge("fallback", END)

    # Compile with checkpointer
    checkpointer = get_checkpointer()
    compiled = graph.compile(checkpointer=checkpointer)

    return compiled
