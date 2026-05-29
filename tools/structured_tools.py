"""LangChain structured tools for querying the Bitext customer-support dataset.

Every public function in this module is decorated with ``@tool`` and uses a
Pydantic ``args_schema`` so that an LLM agent can discover and invoke it with
validated parameters.
"""

from __future__ import annotations

import pandas as pd
from langchain_core.tools import tool

from data.loader import get_dataframe, get_dataset_info
from tools.schemas import (
    CountRowsInput,
    FilterByCategoryInput,
    FilterByIntentInput,
    FilterByTagsInput,
    GetDatasetSchemaInput,
    GetDistributionInput,
    GetSampleRowsInput,
    ListUniqueValuesInput,
    SearchTextInput,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_MAX_TEXT_LEN = 200
_MAX_SAMPLE_ROWS = 20


def _truncate(text: str, max_len: int = _MAX_TEXT_LEN) -> str:
    """Truncate *text* to *max_len* characters, appending '…' if trimmed."""
    if len(text) <= max_len:
        return text
    return text[: max_len - 1] + "…"


def _format_rows(df_slice: pd.DataFrame, max_rows: int = 5) -> str:
    """Return a human-readable representation of up to *max_rows* rows."""
    rows = df_slice.head(max_rows)
    lines: list[str] = []
    for idx, row in rows.iterrows():
        parts = []
        for col in rows.columns:
            val = str(row[col])
            parts.append(f"  {col}: {_truncate(val)}")
        lines.append(f"Row {idx}:\n" + "\n".join(parts))
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@tool(args_schema=FilterByIntentInput)
def filter_by_intent(intent: str) -> str:
    """Filter the dataset by a specific intent value and return a summary with count and sample rows."""
    try:
        df = get_dataframe()
        filtered = df[df["intent"].str.lower() == intent.lower()]

        if filtered.empty:
            available = ", ".join(sorted(df["intent"].dropna().unique()[:20]))
            return (
                f"No rows found for intent '{intent}'.\n"
                f"Available intents (up to 20): {available}"
            )

        summary = (
            f"Found {len(filtered)} rows with intent '{intent}'.\n\n"
            f"Sample rows (up to 5):\n{_format_rows(filtered, max_rows=5)}"
        )
        return summary
    except Exception as exc:
        return f"Error filtering by intent: {exc}"


@tool(args_schema=FilterByCategoryInput)
def filter_by_category(category: str) -> str:
    """Filter the dataset by a specific category value and return a summary with count and sample rows."""
    try:
        df = get_dataframe()
        filtered = df[df["category"].str.upper() == category.upper()]

        if filtered.empty:
            available = ", ".join(sorted(df["category"].dropna().unique()[:20]))
            return (
                f"No rows found for category '{category}'.\n"
                f"Available categories (up to 20): {available}"
            )

        summary = (
            f"Found {len(filtered)} rows with category '{category}'.\n\n"
            f"Sample rows (up to 5):\n{_format_rows(filtered, max_rows=5)}"
        )
        return summary
    except Exception as exc:
        return f"Error filtering by category: {exc}"


@tool(args_schema=FilterByTagsInput)
def filter_by_tags(tags: list[str], match_all: bool = False) -> str:
    """Filter the dataset by flags/tags column. Supports matching ANY or ALL of the provided tags."""
    try:
        df = get_dataframe()

        if "flags" not in df.columns:
            return "Error: 'flags' column not found in the dataset."

        flags_col = df["flags"].astype(str)

        if match_all:
            mask = flags_col.apply(
                lambda val: all(tag.lower() in val.lower() for tag in tags)
            )
        else:
            mask = flags_col.apply(
                lambda val: any(tag.lower() in val.lower() for tag in tags)
            )

        filtered = df[mask]

        mode = "ALL" if match_all else "ANY"
        if filtered.empty:
            return f"No rows found matching {mode} of tags {tags}."

        summary = (
            f"Found {len(filtered)} rows matching {mode} of tags {tags}.\n\n"
            f"Sample rows (up to 5):\n{_format_rows(filtered, max_rows=5)}"
        )
        return summary
    except Exception as exc:
        return f"Error filtering by tags: {exc}"


@tool(args_schema=CountRowsInput)
def count_rows(
    intent: str | None = None, category: str | None = None
) -> str:
    """Count the number of rows in the dataset. Call with no arguments to get the total row count. Optionally filter by intent and/or category to count only matching rows."""
    try:
        df = get_dataframe()

        if intent is not None:
            df = df[df["intent"].str.lower() == intent.lower()]
        if category is not None:
            df = df[df["category"].str.upper() == category.upper()]

        filters_desc: list[str] = []
        if intent is not None:
            filters_desc.append(f"intent='{intent}'")
        if category is not None:
            filters_desc.append(f"category='{category}'")

        filter_text = " and ".join(filters_desc) if filters_desc else "no filters"
        return f"Row count with {filter_text}: {len(df)}"
    except Exception as exc:
        return f"Error counting rows: {exc}"


@tool(args_schema=ListUniqueValuesInput)
def list_unique_values(column: str) -> str:
    """List all unique values in a specified column of the dataset."""
    try:
        df = get_dataframe()

        if column not in df.columns:
            return (
                f"Error: column '{column}' not found. "
                f"Available columns: {', '.join(df.columns)}"
            )

        unique_vals = sorted(df[column].dropna().unique(), key=str)
        count = len(unique_vals)

        # Cap display at 50 values to avoid overwhelming output
        display_vals = unique_vals[:50]
        vals_text = "\n".join(f"  - {v}" for v in display_vals)

        result = f"Column '{column}' has {count} unique values"
        if count > 50:
            result += f" (showing first 50):\n{vals_text}"
        else:
            result += f":\n{vals_text}"
        return result
    except Exception as exc:
        return f"Error listing unique values: {exc}"


@tool(args_schema=GetDistributionInput)
def get_distribution(column: str, top_n: int = 10) -> str:
    """Get the value frequency distribution for a column, showing the top N most common values."""
    try:
        df = get_dataframe()

        if column not in df.columns:
            return (
                f"Error: column '{column}' not found. "
                f"Available columns: {', '.join(df.columns)}"
            )

        value_counts = df[column].value_counts().head(top_n)
        total = len(df)

        lines: list[str] = [
            f"Distribution for '{column}' (top {top_n}, total rows: {total}):"
        ]
        for value, count in value_counts.items():
            pct = count / total * 100
            lines.append(f"  {value}: {count} ({pct:.1f}%)")

        return "\n".join(lines)
    except Exception as exc:
        return f"Error getting distribution: {exc}"


@tool(args_schema=GetSampleRowsInput)
def get_sample_rows(
    n: int = 5,
    intent: str | None = None,
    category: str | None = None,
) -> str:
    """Return a sample of rows from the dataset, optionally filtered by intent and/or category."""
    try:
        df = get_dataframe()

        if intent is not None:
            df = df[df["intent"].str.lower() == intent.lower()]
        if category is not None:
            df = df[df["category"].str.upper() == category.upper()]

        if df.empty:
            return "No rows match the specified filters."

        # Enforce maximum
        n = min(n, _MAX_SAMPLE_ROWS)

        sample = df.sample(n=min(n, len(df)), random_state=42)

        filters_desc: list[str] = []
        if intent is not None:
            filters_desc.append(f"intent='{intent}'")
        if category is not None:
            filters_desc.append(f"category='{category}'")
        filter_text = (
            " with " + " and ".join(filters_desc) if filters_desc else ""
        )

        header = f"Sample of {len(sample)} rows{filter_text} (out of {len(df)} matching):\n"
        return header + _format_rows(sample, max_rows=n)
    except Exception as exc:
        return f"Error getting sample rows: {exc}"


@tool(args_schema=SearchTextInput)
def search_text(
    query: str,
    column: str = "instruction",
    max_results: int = 5,
) -> str:
    """Search for text in the instruction or response columns using case-insensitive substring matching."""
    try:
        df = get_dataframe()

        allowed_columns = {"instruction", "response"}
        if column not in allowed_columns:
            return (
                f"Error: can only search in {allowed_columns}. "
                f"Got '{column}'."
            )

        mask = df[column].str.contains(query, case=False, na=False)
        matches = df[mask]

        if matches.empty:
            return f"No results found for '{query}' in column '{column}'."

        max_results = min(max_results, _MAX_SAMPLE_ROWS)
        display = matches.head(max_results)

        header = (
            f"Found {len(matches)} rows containing '{query}' in '{column}' "
            f"(showing up to {max_results}):\n"
        )
        return header + _format_rows(display, max_rows=max_results)
    except Exception as exc:
        return f"Error searching text: {exc}"


@tool(args_schema=GetDatasetSchemaInput)
def get_dataset_schema() -> str:
    """Return dataset schema information including column names, data types, row count, and sample values."""
    try:
        info = get_dataset_info()

        lines: list[str] = [
            f"Dataset: {info['row_count']} rows, {len(info['columns'])} columns\n",
            "Columns:",
        ]
        for col in info["columns"]:
            dtype = info["dtypes"].get(col, "unknown")
            samples = info["sample_values"].get(col, [])
            samples_text = ", ".join(f"'{s}'" for s in samples[:3])
            lines.append(f"  - {col} ({dtype}): e.g. {samples_text}")

        return "\n".join(lines)
    except Exception as exc:
        return f"Error getting dataset schema: {exc}"
