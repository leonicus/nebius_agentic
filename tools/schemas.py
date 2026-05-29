"""Pydantic input schemas for the customer-support dataset tools.

Each schema defines the accepted parameters (with types, defaults, and
descriptions) for one tool exposed to the LLM agent.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class FilterByIntentInput(BaseModel):
    """Input schema for the filter_by_intent tool."""

    intent: str = Field(
        description="The intent value to filter by (e.g., 'cancel_order', 'get_refund')"
    )


class FilterByCategoryInput(BaseModel):
    """Input schema for the filter_by_category tool."""

    category: str = Field(
        description="The category to filter by (e.g., 'ORDER', 'ACCOUNT')"
    )


class FilterByTagsInput(BaseModel):
    """Input schema for the filter_by_tags tool."""

    tags: list[str] = Field(
        description="List of tag values to filter by"
    )
    match_all: bool = Field(
        default=False,
        description="If True, rows must match ALL tags; if False, match ANY",
    )


class CountRowsInput(BaseModel):
    """Input schema for the count_rows tool.

    Call with no arguments to get the total row count of the entire dataset.
    Optionally provide intent and/or category to count only matching rows.
    """

    intent: str | None = Field(
        default=None,
        description="Optional intent filter. Omit to count all intents.",
    )
    category: str | None = Field(
        default=None,
        description="Optional category filter. Omit to count all categories.",
    )


class ListUniqueValuesInput(BaseModel):
    """Input schema for the list_unique_values tool."""

    column: str = Field(
        description="Column name to get unique values from"
    )


class GetDistributionInput(BaseModel):
    """Input schema for the get_distribution tool."""

    column: str = Field(
        description="Column name to get value distribution for (e.g., 'intent', 'category')"
    )
    top_n: int = Field(
        default=10, description="Number of top values to return"
    )


class GetSampleRowsInput(BaseModel):
    """Input schema for the get_sample_rows tool."""

    n: int = Field(
        default=5, description="Number of sample rows to return (max 20)"
    )
    intent: str | None = Field(
        default=None, description="Optional intent filter"
    )
    category: str | None = Field(
        default=None, description="Optional category filter"
    )


class SearchTextInput(BaseModel):
    """Input schema for the search_text tool."""

    query: str = Field(
        description="Text to search for (case-insensitive substring match)"
    )
    column: str = Field(
        default="instruction",
        description="Column to search in ('instruction' or 'response')",
    )
    max_results: int = Field(
        default=5, description="Maximum number of results to return"
    )


class GetDatasetSchemaInput(BaseModel):
    """No input needed — returns dataset schema info."""

    pass
