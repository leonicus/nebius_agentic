"""Checkpoint persistence using LangGraph's SqliteSaver."""
from __future__ import annotations

import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver

from config import get_settings

_checkpointer: SqliteSaver | None = None


def get_checkpointer() -> SqliteSaver:
    """Get or create the SqliteSaver checkpointer.

    Uses the database_path from settings. Creates the directory if needed.
    Returns a singleton SqliteSaver instance.
    """
    global _checkpointer
    if _checkpointer is None:
        settings = get_settings()
        db_path = settings.resolved_database_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path), check_same_thread=False)
        _checkpointer = SqliteSaver(conn)
    return _checkpointer
