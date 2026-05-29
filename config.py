"""Configuration module for Assignment 3.

Loads environment variables from a `.env` file and exposes application
settings through a Pydantic ``BaseSettings`` singleton.  Also provides a
convenience factory for the Nebius-backed ``ChatOpenAI`` LLM instance.
"""

from __future__ import annotations

import functools
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic_settings import BaseSettings

# Resolve the project root as the directory containing this file.
PROJECT_ROOT: Path = Path(__file__).resolve().parent

# Load .env from the project root (if present).
load_dotenv(PROJECT_ROOT / ".env")


class Settings(BaseSettings):
    """Application-wide settings populated from environment variables.

    Attributes:
        nebius_api_key: API key for the Nebius AI Studio.
        nebius_base_url: Base URL for the Nebius API endpoint.
        nebius_model: Default model identifier used for LLM calls.
        database_path: Relative path (from project root) to the SQLite
            database used for checkpoints and user profiles.
        max_iterations: Maximum number of iterations the agent loop may
            execute before stopping.
        dataset_name: HuggingFace dataset identifier for the Bitext
            customer-support training dataset.
    """

    nebius_api_key: str
    nebius_base_url: str = "https://api.studio.nebius.com/v1"
    nebius_model: str = "meta-llama/Llama-3.3-70B-Instruct"
    database_path: str = "data/agent.db"
    max_iterations: int = 12
    dataset_name: str = (
        "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
    )

    @property
    def resolved_database_path(self) -> Path:
        """Return the absolute database path resolved relative to the project root."""
        return PROJECT_ROOT / self.database_path

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


@functools.lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton of the application settings.

    Returns:
        Settings: The validated application settings instance.
    """
    return Settings()  # type: ignore[call-arg]


@functools.lru_cache(maxsize=1)
def get_llm() -> ChatOpenAI:
    """Return a cached ``ChatOpenAI`` instance configured for Nebius.

    The instance uses the API key, base URL, and model name defined in
    the application settings.

    Returns:
        ChatOpenAI: A ready-to-use LLM client pointing at Nebius AI Studio.
    """
    settings = get_settings()
    return ChatOpenAI(
        api_key=settings.nebius_api_key,
        base_url=settings.nebius_base_url,
        model=settings.nebius_model,
        temperature=0,
    )
