"""Application settings.

Every value has a safe default and can be overridden with an environment
variable (or a local ``.env`` file). No secret is stored in the source code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:  # python-dotenv is optional: without it only real environment variables are used
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - depends on the local environment
    load_dotenv = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """All tunable settings of the application."""

    documents_dir: Path
    chroma_dir: Path
    collection_name: str
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    min_similarity: float
    max_context_chars: int
    llm_provider: str  # "ollama" or "openai_compatible"
    temperature: float
    llm_timeout: float
    ollama_url: str
    ollama_model: str
    llm_base_url: str
    llm_model: str
    llm_api_key: str


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}") from exc


def load_settings() -> Settings:
    """Build :class:`Settings` from defaults, ``.env`` and environment variables."""
    if load_dotenv is not None:
        load_dotenv(PROJECT_ROOT / ".env")

    chroma_dir = Path(os.getenv("RAG_CHROMA_DIR", str(PROJECT_ROOT / "data" / "chroma")))
    return Settings(
        documents_dir=PROJECT_ROOT / "documents",
        chroma_dir=chroma_dir,
        collection_name=os.getenv("RAG_COLLECTION", "basic_vector_rag"),
        embedding_model=os.getenv("RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        chunk_size=_env_int("RAG_CHUNK_SIZE", 800),
        chunk_overlap=_env_int("RAG_CHUNK_OVERLAP", 150),
        top_k=_env_int("RAG_TOP_K", 4),
        min_similarity=_env_float("RAG_MIN_SIMILARITY", 0.25),
        max_context_chars=_env_int("RAG_MAX_CONTEXT_CHARS", 6000),
        llm_provider=os.getenv("RAG_LLM_PROVIDER", "ollama"),
        temperature=_env_float("RAG_TEMPERATURE", 0.1),
        llm_timeout=_env_float("RAG_LLM_TIMEOUT", 180.0),
        ollama_url=os.getenv("OLLAMA_URL", "http://localhost:11434"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2"),
        llm_base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
        llm_model=os.getenv("LLM_MODEL", ""),
        llm_api_key=os.getenv("LLM_API_KEY", ""),
    )
