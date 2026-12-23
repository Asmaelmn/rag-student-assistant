"""Embed a question and find the closest chunks."""

from app.model_embedding import embed_chunks, embed_text
from app.vector_store import build_index, search_similar


def create_retrieval_index(chunks: list[str], model=None) -> list[dict]:
    """
    Build a retrieval index from a list of text chunks.
    """
    embeddings = embed_chunks(chunks, model=model)
    return build_index(chunks, embeddings)


def retrieve_top_chunks(
    question: str,
    index: list[dict],
    top_k: int = 3,
    model=None,
) -> list[dict]:
    """
    Return the chunks most relevant to a question.
    """
    if not question.strip():
        return []
    query_embedding = embed_text(question, model=model)
    return search_similar(query_embedding, index, top_k=top_k)
