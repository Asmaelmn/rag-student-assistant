"""Minimal in-memory vector index based on cosine similarity."""

import math


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """
    Compute the cosine similarity of two vectors.
    """
    if len(vec_a) != len(vec_b):
        raise ValueError("Vectors must have the same dimension.")

    norm_a = math.sqrt(sum(x * x for x in vec_a))
    norm_b = math.sqrt(sum(x * x for x in vec_b))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    dot_product = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    return dot_product / (norm_a * norm_b)


def build_index(chunks: list[str], embeddings: list[list[float]]) -> list[dict]:
    """
    Build a simple in-memory index:
    [
      {"id": 0, "chunk": "...", "embedding": [...]},
      ...
    ]
    """
    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings must have the same length.")

    index = []
    for i, (chunk, embedding) in enumerate(zip(chunks, embeddings, strict=True)):
        index.append(
            {
                "id": i,
                "chunk": chunk,
                "embedding": embedding,
            }
        )
    return index


def search_similar(
    query_embedding: list[float],
    index: list[dict],
    top_k: int = 3,
) -> list[dict]:
    """
    Return the top_k chunks closest to query_embedding.
    """
    if top_k <= 0:
        raise ValueError("top_k must be > 0")

    if not index:
        return []

    scored = []
    for item in index:
        score = cosine_similarity(query_embedding, item["embedding"])
        scored.append(
            {
                "id": item["id"],
                "chunk": item["chunk"],
                "score": score,
            }
        )
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]
