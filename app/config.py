"""Centralized configuration for the RAG student assistant.

This module keeps defaults in one place and allows optional environment
overrides without forcing a .env file.
"""

import os
from dataclasses import dataclass
from pathlib import Path


def _to_int(value: str | None, default: int) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _to_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class AppConfig:
    # LLM / embedding models (Ollama only)
    ollama_chat_model: str = "llama3.2"
    ollama_embedding_model: str = "nomic-embed-text"

    # Retrieval and chunking
    chunk_size: int = 120
    overlap: int = 20
    top_k: int = 3

    # Paths and persistence
    data_dir: Path = Path("data")
    sample_dir: Path = Path("data/samples")
    vector_store_dir: Path = Path("data/vector_store")

    # Behavior switches
    strict_context_mode: bool = True
    use_langchain_chroma: bool = True


def load_config() -> AppConfig:
    """Load config from environment variables with safe fallbacks.

    Supported variables:
    - OLLAMA_CHAT_MODEL
    - OLLAMA_EMBEDDING_MODEL
    - RAG_CHUNK_SIZE
    - RAG_OVERLAP
    - RAG_TOP_K
    - RAG_STRICT_CONTEXT_MODE
    - RAG_USE_LANGCHAIN_CHROMA
    - RAG_VECTOR_STORE_DIR
    """

    chunk_size = _to_int(os.getenv("RAG_CHUNK_SIZE"), 120)
    overlap = _to_int(os.getenv("RAG_OVERLAP"), 20)
    top_k = _to_int(os.getenv("RAG_TOP_K"), 3)

    if chunk_size <= 0:
        chunk_size = 120
    if overlap < 0:
        overlap = 20
    if overlap >= chunk_size:
        overlap = max(0, chunk_size // 5)
    if top_k <= 0:
        top_k = 3

    vector_store_dir = Path(os.getenv("RAG_VECTOR_STORE_DIR", "data/vector_store"))

    return AppConfig(
        ollama_chat_model=os.getenv("OLLAMA_CHAT_MODEL", "llama3.2"),
        ollama_embedding_model=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
        chunk_size=chunk_size,
        overlap=overlap,
        top_k=top_k,
        vector_store_dir=vector_store_dir,
        strict_context_mode=_to_bool(os.getenv("RAG_STRICT_CONTEXT_MODE"), True),
        use_langchain_chroma=_to_bool(os.getenv("RAG_USE_LANGCHAIN_CHROMA"), True),
    )


CONFIG = load_config()
