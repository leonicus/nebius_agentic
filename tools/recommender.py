"""Query recommender tool — suggests next queries based on conversation context."""
from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from config import get_llm
from data.loader import get_dataset_info
from memory.user_profile import get_profile_store

logger = logging.getLogger(__name__)


class RecommendQueryInput(BaseModel):
    """Input for the query recommender tool."""

    conversation_summary: str = Field(
        description="A brief summary of what has been discussed so far in the conversation"
    )
    user_id: str = Field(
        default="default",
        description="The user ID to look up profile facts for",
    )


@tool(args_schema=RecommendQueryInput)
def recommend_query(conversation_summary: str, user_id: str = "default") -> str:
    """Suggest what the user should query next based on conversation history and user profile.

    Use this tool when the user asks 'What should I query next?', 'What else can I explore?',
    or similar requests for query suggestions. Returns a suggestion that should be presented
    to the user for confirmation before execution.

    IMPORTANT: Do NOT execute the suggested query automatically. Present it to the user
    and wait for their confirmation or refinement.
    """
    try:
        # Get user profile facts
        store = get_profile_store()
        facts = store.get_facts(user_id)
        profile_info = ", ".join(facts) if facts else "No profile information available"

        # Get dataset info for context
        dataset_info = get_dataset_info()
        columns = dataset_info.get("columns", [])
        sample_values = dataset_info.get("sample_values", {})

        # Build context for recommendation
        available_intents = (
            sample_values.get("intent", [])[:10] if "intent" in sample_values else []
        )
        available_categories = (
            sample_values.get("category", [])[:10]
            if "category" in sample_values
            else []
        )

        llm = get_llm()
        response = llm.invoke(
            [
                SystemMessage(
                    content=(
                        "You are a query recommendation engine for a customer service "
                        "dataset analyst.\n"
                        "Based on the conversation so far and the user's profile, suggest "
                        "ONE specific, actionable query the user could run next to gain "
                        "interesting insights from the dataset.\n\n"
                        f"Available dataset columns: {', '.join(columns)}\n"
                        f"Available intents (sample): {', '.join(str(v) for v in available_intents)}\n"
                        f"Available categories (sample): {', '.join(str(v) for v in available_categories)}\n\n"
                        f"User profile: {profile_info}\n\n"
                        "Available analysis types:\n"
                        "- Filter by intent or category\n"
                        "- Count rows with filters\n"
                        "- Get distribution of values in a column\n"
                        "- Search for specific text in instructions or responses\n"
                        "- Get sample rows with filters\n"
                        "- List unique values in a column\n\n"
                        "Respond with ONLY the suggestion text — a natural language "
                        "description of what to query next and why.\n"
                        "Keep it concise (1-2 sentences). Do NOT include any tool call syntax."
                    )
                ),
                HumanMessage(
                    content=f"Conversation so far: {conversation_summary}"
                ),
            ]
        )

        return f"SUGGESTION: {response.content.strip()}"
    except Exception as e:
        logger.debug("Query recommendation failed: %s", e)
        return (
            "I couldn't generate a recommendation right now. Try asking about "
            "intent distributions, category breakdowns, or searching for specific "
            "topics in the dataset."
        )
