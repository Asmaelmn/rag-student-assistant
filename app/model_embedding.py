from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> SentenceTransformer:
    """
    Charge et retourne le modele d'embeddings.
    """
    return SentenceTransformer(model_name)


def embed_text(text: str, model: SentenceTransformer | None = None) -> list[float]:
    """
    Encode un texte unique en vecteur.
    """
    active_model = model or load_embedding_model()
    vector = active_model.encode(text, normalize_embeddings=True)
    return vector.tolist()


def embed_chunks(chunks: list[str], model: SentenceTransformer | None = None) -> list[list[float]]:
    """
    Encode une liste de chunks en liste de vecteurs.
    """
    if not chunks:
        return []

    active_model = model or load_embedding_model()
    vectors = active_model.encode(chunks, normalize_embeddings=True)
    return vectors.tolist()
