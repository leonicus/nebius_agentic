"""Dataset loader for the Bitext customer-support training dataset.

This module downloads the dataset from HuggingFace (via the ``datasets``
library), converts it to a pandas ``DataFrame``, and caches the result in
memory so that subsequent calls are essentially free.
"""

from __future__ import annotations

import functools
from typing import Any

import pandas as pd
from datasets import load_dataset

from config import get_settings


@functools.lru_cache(maxsize=1)
def get_dataframe() -> pd.DataFrame:
    """Load the Bitext dataset and return it as a pandas DataFrame.

    The dataset is fetched from HuggingFace on the first call and cached
    in memory for all subsequent calls.

    Returns:
        pd.DataFrame: The full training split of the Bitext customer-support
        dataset.
    """
    settings = get_settings()
    dataset = load_dataset(settings.dataset_name, split="train")
    df: pd.DataFrame = dataset.to_pandas()  # type: ignore[union-attr]
    return df


def get_dataset_info() -> dict[str, Any]:
    """Return summary information about the loaded dataset.

    The returned dictionary contains:
    - ``columns``: list of column names.
    - ``row_count``: total number of rows.
    - ``sample_values``: a dict mapping each column to its first five
      unique values (as strings).
    - ``dtypes``: a dict mapping each column to its dtype string.

    Returns:
        dict[str, Any]: A JSON-serialisable summary of the dataset.
    """
    df = get_dataframe()

    sample_values: dict[str, list[str]] = {}
    for col in df.columns:
        unique_vals = df[col].dropna().unique()[:5]
        sample_values[col] = [str(v) for v in unique_vals]

    return {
        "columns": list(df.columns),
        "row_count": len(df),
        "sample_values": sample_values,
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
    }
