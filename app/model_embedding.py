"""Sentence embeddings used by the custom (non-Chroma) retriever."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> SentenceTransformer:
    """Load the embedding model.

    The import is local because sentence-transformers pulls in PyTorch, which is
    slow to load and unnecessary when the Chroma retriever is used.
    """
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def embed_text(text: str, model: SentenceTransformer | None = None) -> list[float]:
    """Encode a single text as a normalized vector."""
    active_model = model or load_embedding_model()
    return active_model.encode(text, normalize_embeddings=True).tolist()


def embed_chunks(chunks: list[str], model: SentenceTransformer | None = None) -> list[list[float]]:
    """Encode a list of chunks as normalized vectors."""
    if not chunks:
        return []

    active_model = model or load_embedding_model()
    return active_model.encode(chunks, normalize_embeddings=True).tolist()
