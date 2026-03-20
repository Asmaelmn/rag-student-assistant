from app.pipeline import answer_question_from_pdf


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

    # On mock juste l'extraction PDF pour ne pas dependre d'un fichier reel ici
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
