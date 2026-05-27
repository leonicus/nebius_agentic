"""Extract user profile facts from conversation turns."""
from __future__ import annotations

import logging

from langchain_core.messages import SystemMessage, HumanMessage

from config import get_llm
from memory.user_profile import get_profile_store

logger = logging.getLogger(__name__)

EXTRACTION_PROMPT = """Analyze the following user message and extract any personal facts about the user.
Personal facts include: their name, role, preferences, interests, frequently asked topics, or any other personal information they share.

User message: {message}

If there are facts to extract, respond with each fact on a separate line, prefixed with "FACT: ".
If there are no personal facts, respond with "NONE".

Examples:
- "My name is Alice" -> "FACT: User's name is Alice"
- "I work in customer support" -> "FACT: User works in customer support"
- "How many refund intents are there?" -> "NONE"
- "I'm mostly interested in shipping issues" -> "FACT: User is mostly interested in shipping issues"
"""


def extract_and_store_profile(user_id: str, user_message: str) -> None:
    """Extract personal facts from a user message and store them in the profile.

    Uses the LLM to identify personal facts, then stores them via
    :class:`~memory.user_profile.UserProfileStore`.
    This is called after each user message to build up the profile over time.
    """
    try:
        llm = get_llm()
        response = llm.invoke([
            SystemMessage(content=EXTRACTION_PROMPT.format(message=user_message))
        ])

        content = response.content.strip()
        if content.upper() == "NONE" or not content:
            return

        store = get_profile_store()
        for line in content.split("\n"):
            line = line.strip()
            if line.startswith("FACT:"):
                fact = line[5:].strip()
                if fact:
                    store.add_fact(user_id, fact)
    except Exception as e:
        # Profile extraction is best-effort; don't break the main flow
        logger.debug("Profile extraction failed: %s", e)
