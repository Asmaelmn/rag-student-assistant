from app.model_embedding import embed_chunks, embed_text


class FakeVectors:
    def __init__(self, data):
        self.data = data

    def tolist(self):
        return self.data


class FakeModel:
    def encode(self, payload, normalize_embeddings=True):
        if isinstance(payload, str):
            # vecteur fixe pour test texte unique
            return FakeVectors([0.1, 0.2, 0.3])

        # un vecteur par chunk
        vectors = [[float(i), float(i + 1), float(i + 2)] for i, _ in enumerate(payload)]
        return FakeVectors(vectors)


def test_embed_text_returns_vector() -> None:
    model = FakeModel()
    vec = embed_text("Bonjour", model=model)

    assert isinstance(vec, list)
    assert len(vec) == 3
    assert all(isinstance(x, float) for x in vec)


def test_embed_chunks_returns_one_vector_per_chunk() -> None:
    model = FakeModel()
    chunks = ["chunk un", "chunk deux", "chunk trois"]

    vectors = embed_chunks(chunks, model=model)

    assert isinstance(vectors, list)
    assert len(vectors) == len(chunks)
    assert all(isinstance(v, list) for v in vectors)


def test_embed_chunks_empty_input_returns_empty_list() -> None:
    model = FakeModel()
    vectors = embed_chunks([], model=model)

    assert vectors == []
