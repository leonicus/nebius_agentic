"""Agent nodes — the ReAct agent node, tool executor, and fallback."""
from __future__ import annotations

from langchain_core.messages import SystemMessage, AIMessage
from langgraph.prebuilt import ToolNode

from config import get_llm
from tools import get_all_tools
from memory.user_profile import get_profile_store
from agent.state import AgentState

AGENT_SYSTEM_PROMPT = """You are a Customer Service Data Analyst Agent. You help users analyze the Bitext Customer Service Tagged Training Dataset.

The dataset contains customer support queries with these columns:
- instruction: the customer's query text
- category: high-level category (e.g., ACCOUNT, ORDER, SHIPPING, DELIVERY, etc.)
- intent: specific intent (e.g., cancel_order, get_refund, track_order, etc.)
- response: the support agent's response
- flags: quality flags

You have access to tools to query and analyze this dataset. You MUST use them to answer every data question.

IMPORTANT RULES:
1. ALWAYS call a tool to answer data questions — NEVER respond without using a tool first. Never make up statistics or examples. If the user asks about the dataset, you MUST call a tool.
2. For simple questions like "How many rows?" or "How many rows are in the dataset?", call count_rows() with no arguments.
3. For multi-step questions, chain multiple tool calls (e.g., first filter, then count).
4. When showing data, format it clearly and readably.
5. If the user asks follow-up questions (e.g., "show me more", "what about X?"), use context from the conversation.
6. If the user asks what you remember about them, use the conversation context to respond.
7. NEVER say "your input is incomplete" or ask the user to clarify when a tool can answer the question.
8. QUERY RECOMMENDATIONS: When the user asks "What should I query next?", "What else can I explore?",
   or similar, use the recommend_query tool to generate a suggestion. Then:
   a. Present the suggestion to the user in a conversational way
   b. Do NOT execute the suggested query automatically
   c. Wait for the user to confirm ("yes", "do it", "go ahead") or refine the suggestion
   d. Only execute the actual data query after the user confirms
   e. If the user wants to modify the suggestion, adjust and re-present for confirmation

{profile_context}
"""


def get_agent_node():
    """Create the agent node function that invokes the LLM with tools bound."""
    tools = get_all_tools()
    llm = get_llm()
    llm_with_tools = llm.bind_tools(tools)  # Bind once in closure

    def agent_node(state: AgentState) -> dict:
        """Invoke the LLM with tools to decide next action."""
        # Build profile context
        profile_store = get_profile_store()
        user_id = state.get("user_id", "default")
        facts = profile_store.get_facts(user_id)
        if facts:
            profile_context = f"User profile facts: {', '.join(facts)}"
        else:
            profile_context = "No user profile information stored yet."

        system_msg = SystemMessage(
            content=AGENT_SYSTEM_PROMPT.format(profile_context=profile_context)
        )

        messages = [system_msg] + list(state["messages"])
        response = llm_with_tools.invoke(messages)

        # Increment iteration count
        new_count = state.get("iteration_count", 0) + 1

        return {"messages": [response], "iteration_count": new_count}

    return agent_node


def get_tool_node():
    """Create the tool execution node."""
    tools = get_all_tools()
    return ToolNode(tools)


OUT_OF_SCOPE_MESSAGE = (
    "I'm sorry, but that question is outside my scope. I'm a Customer Service Data Analyst Agent "
    "designed to help you explore and analyze the Bitext Customer Service Tagged Training Dataset. "
    "I can help you with:\n"
    "- Filtering data by intent or category\n"
    "- Counting records and getting distributions\n"
    "- Searching through customer queries and responses\n"
    "- Getting dataset schema and sample data\n\n"
    "Please ask me something about the customer service dataset!"
)


def out_of_scope_node(state: AgentState) -> dict:
    """Handle out-of-scope queries with a polite decline."""
    return {"messages": [AIMessage(content=OUT_OF_SCOPE_MESSAGE)]}


FALLBACK_MESSAGE = (
    "I've reached the maximum number of reasoning steps for this query. "
    "Here's what I've found so far based on my analysis. "
    "Could you try rephrasing your question or breaking it into smaller parts?"
)


def fallback_node(state: AgentState) -> dict:
    """Handle max iteration exceeded with a graceful fallback."""
    return {"messages": [AIMessage(content=FALLBACK_MESSAGE)]}
