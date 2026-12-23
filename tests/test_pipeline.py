import pytest

from app import pipeline
from app.pipeline import answer_question_from_pdf, answer_question_from_pdfs_ollama


class FakeMessage:
    def __init__(self, content: str):
        self.content = content


class FakeChoice:
    def __init__(self, content: str):
        self.message = FakeMessage(content)


class FakeResponse:
    def __init__(self, content: str):
        self.choices = [FakeChoice(content)]


class FakeCompletions:
    def create(self, model, messages, temperature):
        return FakeResponse("Reponse pipeline [Source 1]")


class FakeChat:
    def __init__(self):
        self.completions = FakeCompletions()


class FakeClient:
    def __init__(self):
        self.chat = FakeChat()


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
                vectors.append([0.7, 0.3, 0.0])
            else:
                vectors.append([0.0, 1.0, 0.0])
        return FakeVectors(vectors)


def test_answer_question_from_pdf_end_to_end(monkeypatch) -> None:
    fake_client = FakeClient()
    fake_model = FakeModel()

    # Only the PDF extraction is mocked, so no real file is needed
    monkeypatch.setattr(
        "app.pipeline.extract_full_text",
        lambda _pdf_path: "mot1 mot2 mot3 mot4 mot5 mot6 mot7 mot8 mot9 mot10 mot11 mot12",
    )

    result = answer_question_from_pdf(
        pdf_path="dummy.pdf",
        question="Question test",
        llm_client=fake_client,
        embedding_model=fake_model,
        chunk_size=5,
        overlap=1,
        top_k=2,
    )

    assert "answer" in result
    assert "sources" in result
    assert "stats" in result
    assert result["answer"] == "Reponse pipeline [Source 1]"
    assert result["stats"]["chunks"] > 0
    assert result["stats"]["retrieved"] == 2


@pytest.fixture
def two_documents(monkeypatch):
    """Two PDFs with identical text, answered without Ollama."""
    monkeypatch.setattr(pipeline, "extract_full_text", lambda _path: "meme texte")
    monkeypatch.setattr(pipeline, "generate_answer_ollama", lambda **_kwargs: "Reponse")
    return ["a.pdf", "b.pdf"]


def test_sources_keep_their_own_document_when_texts_are_identical(two_documents) -> None:
    result = answer_question_from_pdfs_ollama(
        two_documents,
        "Question",
        "llama3.2",
        embedding_model=FakeModel(),
        top_k=2,
        use_langchain_chroma=False,
    )

    assert [source["document"] for source in result["sources"]] == ["a.pdf", "b.pdf"]
    assert result["stats"] == {"documents": 2, "chunks": 2, "retrieved": 2}


def test_document_filter_limits_the_search(two_documents) -> None:
    result = answer_question_from_pdfs_ollama(
        two_documents,
        "Question",
        "llama3.2",
        document_filter=["b.pdf"],
        embedding_model=FakeModel(),
        use_langchain_chroma=False,
    )

    assert {source["document"] for source in result["sources"]} == {"b.pdf"}


def test_chroma_failure_falls_back_to_cosine_index(two_documents, monkeypatch) -> None:
    def fail(**_kwargs):
        raise ConnectionError("Ollama is not running")

    monkeypatch.setattr(pipeline, "_LANGCHAIN_CHROMA_AVAILABLE", True)
    monkeypatch.setattr(pipeline, "_retrieve_with_chroma", fail)

    result = answer_question_from_pdfs_ollama(
        two_documents, "Question", "llama3.2", embedding_model=FakeModel()
    )

    assert result["stats"]["retrieved"] == 2
