"""Tools package for the Bitext customer-support dataset agent.

Exposes :func:`get_all_tools` which returns every LangChain
``StructuredTool`` defined in :mod:`tools.structured_tools`
and :mod:`tools.recommender`.
"""

from __future__ import annotations

from tools.recommender import recommend_query
from tools.structured_tools import (
    count_rows,
    filter_by_category,
    filter_by_intent,
    filter_by_tags,
    get_dataset_schema,
    get_distribution,
    get_sample_rows,
    list_unique_values,
    search_text,
)


def get_all_tools() -> list:
    """Return a list of all available LangChain tool objects.

    Returns:
        list: Every structured tool that the agent can invoke.
    """
    return [
        filter_by_intent,
        filter_by_category,
        filter_by_tags,
        count_rows,
        list_unique_values,
        get_distribution,
        get_sample_rows,
        search_text,
        get_dataset_schema,
        recommend_query,
    ]
