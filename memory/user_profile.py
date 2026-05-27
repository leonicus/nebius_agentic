"""User profile persistence for storing distilled facts about users."""
from __future__ import annotations

import json
import sqlite3

from config import get_settings


class UserProfileStore:
    """Stores and retrieves per-user profile facts in SQLite."""

    def __init__(self) -> None:
        settings = get_settings()
        db_path = settings.resolved_database_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._create_table()

    def _create_table(self) -> None:
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS user_profiles (
                user_id TEXT PRIMARY KEY,
                facts TEXT NOT NULL DEFAULT '[]'
            )
        """)
        self._conn.commit()

    def get_facts(self, user_id: str) -> list[str]:
        """Get all stored facts for a user."""
        row = self._conn.execute(
            "SELECT facts FROM user_profiles WHERE user_id = ?", (user_id,)
        ).fetchone()
        if row is None:
            return []
        return json.loads(row[0])

    def add_fact(self, user_id: str, fact: str) -> None:
        """Add a fact to the user's profile. Avoids duplicates."""
        facts = self.get_facts(user_id)
        if fact not in facts:
            facts.append(fact)
            self._conn.execute(
                "INSERT OR REPLACE INTO user_profiles (user_id, facts) VALUES (?, ?)",
                (user_id, json.dumps(facts)),
            )
            self._conn.commit()

    def set_facts(self, user_id: str, facts: list[str]) -> None:
        """Replace all facts for a user."""
        self._conn.execute(
            "INSERT OR REPLACE INTO user_profiles (user_id, facts) VALUES (?, ?)",
            (user_id, json.dumps(facts)),
        )
        self._conn.commit()

    def get_profile_summary(self, user_id: str) -> str:
        """Get a formatted summary of what we know about a user."""
        facts = self.get_facts(user_id)
        if not facts:
            return "I don't have any stored information about you yet."
        lines = ["Here's what I remember about you:"]
        for i, fact in enumerate(facts, 1):
            lines.append(f"  {i}. {fact}")
        return "\n".join(lines)


_store: UserProfileStore | None = None


def get_profile_store() -> UserProfileStore:
    """Get or create the singleton UserProfileStore instance."""
    global _store
    if _store is None:
        _store = UserProfileStore()
    return _store
