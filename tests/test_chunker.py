import pytest

from app.chunker import chunk_text_by_words


def test_chunk_text_by_words_returns_chunks() -> None:
    text = " ".join([f"mot{i}" for i in range(1, 51)])

    chunks = chunk_text_by_words(text, chunk_size=10, overlap=2)

    assert isinstance(chunks, list)
    assert len(chunks) > 0
    assert all(isinstance(chunk, str) for chunk in chunks)
    assert len(chunks[0].split()) <= 10


def test_chunk_text_by_words_overlap_is_applied() -> None:
    text = " ".join([f"mot{i}" for i in range(1, 25)])

    chunks = chunk_text_by_words(text, chunk_size=8, overlap=3)

    end_first = chunks[0].split()[-3:]
    start_second = chunks[1].split()[:3]

    assert end_first == start_second


@pytest.mark.parametrize(
    "chunk_size, overlap",
    [
        (0, 0),
        (10, -1),
        (5, 5),
        (5, 8),
    ],
)
def test_chunk_text_by_words_invalid_params(chunk_size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_text_by_words("bonjour le monde", chunk_size=chunk_size, overlap=overlap)


def test_chunk_text_by_words_empty_input() -> None:
    assert chunk_text_by_words("", chunk_size=10, overlap=2) == []
