def chunk_text_by_words(
    text: str, chunk_size: int = 120, overlap: int = 20
) -> list[str]:
    """
    Decoupe un texte en chunks de mots avec overlap.

    Args:
        text: Texte brut a decouper.
        chunk_size: Nombre maximal de mots par chunk.
        overlap: Nombre de mots partages entre 2 chunks consecutifs.

    Returns:
        Liste de chunks sous forme de chaines.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")

    if overlap < 0:
        raise ValueError("overlap must be >= 0")

    if overlap >= chunk_size:
        raise ValueError("overlap must be < chunk_size")

    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    step = chunk_size - overlap

    for start in range(0, len(words), step):
        end = start + chunk_size
        chunk_words = words[start:end]

        if not chunk_words:
            continue

        chunks.append(" ".join(chunk_words))

        if end >= len(words):
            break

    return chunks
