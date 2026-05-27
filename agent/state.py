"""Agent state definition for the LangGraph graph."""
from __future__ import annotations

from typing import Annotated, Literal

from langgraph.graph import MessagesState


class AgentState(MessagesState):
    """Extended state for the customer service data analyst agent.

    Inherits ``messages`` from MessagesState (with add_messages reducer).
    Adds routing and iteration tracking.
    """

    query_type: Literal["structured", "unstructured", "out_of_scope"] | None = None
    iteration_count: int = 0
    user_id: str = "default"
