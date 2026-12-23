"""Split text into overlapping chunks."""


def chunk_text_by_words(text: str, chunk_size: int = 120, overlap: int = 20) -> list[str]:
    """
    Split a text into chunks of words with overlap.

    Args:
        text: Raw text to split.
        chunk_size: Maximum number of words per chunk.
        overlap: Number of words shared by two consecutive chunks.

    Returns:
        The chunks, in reading order.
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
