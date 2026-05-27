"""Query router node — classifies queries as structured, unstructured, or out-of-scope."""
from __future__ import annotations

from langchain_core.messages import SystemMessage, HumanMessage

from config import get_llm
from agent.state import AgentState

ROUTER_SYSTEM_PROMPT = """You are a query classifier for a Customer Service Data Analyst Agent.
Your job is to classify the user's query into exactly one of three categories:

1. "structured" — The query asks about data in the customer service dataset. This includes:
   - Questions about intents, categories, counts, distributions
   - Requests to filter, search, or sample data
   - Questions about dataset structure or schema
   - Follow-up questions about previous data queries (e.g., "show me more", "what about refunds?")
   - Requests for query recommendations (e.g., "What should I query next?", "What else can I explore?")
   - Confirmations or refinements of suggested queries (e.g., "Yes, do it", "I'd rather see examples")

2. "unstructured" — The query asks for general text search or free-form analysis of the dataset content.
   This includes searching for specific phrases in customer instructions or responses.

3. "out_of_scope" — The query is NOT related to the customer service dataset at all.
   This includes general knowledge questions, personal questions, coding help, etc.
   EXCEPTION: Questions like "What do you remember about me?" or "What's my name?" are about the user profile
   and should be classified as "structured" (they will be handled by the agent).

Respond with ONLY one word: structured, unstructured, or out_of_scope
"""


def route_query(state: AgentState) -> dict:
    """Classify the user's query and update state with query_type.

    Uses the LLM to classify the latest user message into one of:
    structured, unstructured, or out_of_scope.
    """
    llm = get_llm()

    # Get the last human message
    last_message = None
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage) or (
            hasattr(msg, "type") and msg.type == "human"
        ):
            last_message = msg
            break

    if last_message is None:
        return {"query_type": "out_of_scope"}

    response = llm.invoke([
        SystemMessage(content=ROUTER_SYSTEM_PROMPT),
        HumanMessage(content=f"Classify this query: {last_message.content}"),
    ])

    result = response.content.strip().lower().replace('"', "").replace("'", "")

    if "structured" in result and "out" not in result and "unstructured" not in result:
        return {"query_type": "structured"}
    elif "unstructured" in result:
        return {"query_type": "unstructured"}
    else:
        return {"query_type": "out_of_scope"}
