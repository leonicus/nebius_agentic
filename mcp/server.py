"""FastMCP server exposing customer service dataset analysis tools."""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is in the path
project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from fastmcp import FastMCP
from tools.structured_tools import (
    count_rows as _count_rows,
    filter_by_category as _filter_by_category,
    filter_by_intent as _filter_by_intent,
    get_dataset_schema as _get_dataset_schema,
    get_distribution as _get_distribution,
    get_sample_rows as _get_sample_rows,
    list_unique_values as _list_unique_values,
    search_text as _search_text,
)

mcp = FastMCP(
    name="CustomerServiceAnalyst",
    instructions=(
        "MCP server for analyzing the Bitext Customer Service Tagged Training Dataset. "
        "Provides tools to filter, count, search, and analyze customer support data."
    ),
)


@mcp.tool()
def filter_by_intent(intent: str) -> str:
    """Filter the customer service dataset by a specific intent (e.g., 'cancel_order', 'get_refund').

    Returns a count and sample rows matching the intent.
    """
    return _filter_by_intent.invoke({"intent": intent})


@mcp.tool()
def filter_by_category(category: str) -> str:
    """Filter the customer service dataset by a high-level category (e.g., 'ORDER', 'ACCOUNT', 'SHIPPING').

    Returns a count and sample rows matching the category.
    """
    return _filter_by_category.invoke({"category": category})


@mcp.tool()
def count_rows(intent: str | None = None, category: str | None = None) -> str:
    """Count the number of rows in the dataset. Call with no arguments to get the total row count.

    Optionally filter by intent and/or category to count only matching rows.
    """
    args: dict[str, str] = {}
    if intent is not None:
        args["intent"] = intent
    if category is not None:
        args["category"] = category
    return _count_rows.invoke(args)


@mcp.tool()
def list_unique_values(column: str) -> str:
    """List all unique values in a specified column (e.g., 'intent', 'category').

    Returns the unique values and their count.
    """
    return _list_unique_values.invoke({"column": column})


@mcp.tool()
def get_distribution(column: str, top_n: int = 10) -> str:
    """Get the frequency distribution of values in a column.

    Returns top N values with counts and percentages.
    """
    return _get_distribution.invoke({"column": column, "top_n": top_n})


@mcp.tool()
def get_sample_rows(
    n: int = 5, intent: str | None = None, category: str | None = None
) -> str:
    """Get random sample rows from the dataset with optional filters.

    Returns up to N sample rows (max 20).
    """
    args: dict[str, str | int] = {"n": n}
    if intent is not None:
        args["intent"] = intent
    if category is not None:
        args["category"] = category
    return _get_sample_rows.invoke(args)


@mcp.tool()
def search_text(
    query: str, column: str = "instruction", max_results: int = 5
) -> str:
    """Search for text in the dataset using case-insensitive substring matching.

    Can search in 'instruction' or 'response' columns.
    """
    return _search_text.invoke(
        {"query": query, "column": column, "max_results": max_results}
    )


@mcp.tool()
def get_dataset_schema() -> str:
    """Get the schema information of the customer service dataset.

    Returns column names, types, row count, and sample values.
    """
    return _get_dataset_schema.invoke({})


if __name__ == "__main__":
    mcp.run()
