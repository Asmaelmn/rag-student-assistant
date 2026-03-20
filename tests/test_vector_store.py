import pytest

from app.vector_store import build_index, cosine_similarity, search_similar


def test_cosine_similarity_identical_vectors() -> None:
    score = cosine_similarity([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert score == pytest.approx(1.0, abs=1e-6)


def test_build_index_length_mismatch_raises() -> None:
    chunks = ["a", "b"]
    embeddings = [[0.1, 0.2, 0.3]]

    with pytest.raises(ValueError):
        build_index(chunks, embeddings)


def test_search_similar_returns_sorted_top_k() -> None:
    chunks = ["chat noir", "chien blanc", "avion rouge"]
    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    index = build_index(chunks, embeddings)

    query = [0.9, 0.1, 0.0]
    results = search_similar(query, index, top_k=2)

    assert len(results) == 2
    assert results[0]["score"] >= results[1]["score"]
    assert results[0]["chunk"] == "chat noir"


def test_search_similar_empty_index_returns_empty() -> None:
    results = search_similar([1.0, 0.0], [], top_k=3)
    assert results == []
