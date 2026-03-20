from app.retriever import create_retrieval_index, retrieve_top_chunks


class FakeVectors:
    def __init__(self, data):
        self.data = data

    def tolist(self):
        return self.data


class FakeModel:
    def encode(self, payload, normalize_embeddings=True):
        if isinstance(payload, str):
            return FakeVectors([1.0, 0.0, 0.0])

        vectors = []
        for i, _ in enumerate(payload):
            if i == 0:
                vectors.append([1.0, 0.0, 0.0])
            elif i == 1:
                vectors.append([0.6, 0.4, 0.0])
            else:
                vectors.append([0.0, 1.0, 0.0])

        return FakeVectors(vectors)


def test_create_retrieval_index_builds_items() -> None:
    model = FakeModel()
    chunks = ["chunk A", "chunk B", "chunk C"]

    index = create_retrieval_index(chunks, model=model)

    assert len(index) == 3
    assert index[0]["id"] == 0
    assert index[0]["chunk"] == "chunk A"
    assert "embedding" in index[0]


def test_retrieve_top_chunks_returns_best_match_first() -> None:
    model = FakeModel()
    chunks = ["chunk A", "chunk B", "chunk C"]
    index = create_retrieval_index(chunks, model=model)

    results = retrieve_top_chunks("ma question", index, top_k=2, model=model)

    assert len(results) == 2
    assert results[0]["chunk"] == "chunk A"
    assert results[0]["score"] >= results[1]["score"]


def test_retrieve_top_chunks_empty_question_returns_empty() -> None:
    model = FakeModel()
    chunks = ["chunk A", "chunk B"]
    index = create_retrieval_index(chunks, model=model)

    results = retrieve_top_chunks("   ", index, top_k=2, model=model)

    assert results == []
