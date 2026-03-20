from app.llm_handler import build_user_prompt, format_context, generate_answer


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
        assert model == "gpt-4o-mini"
        assert temperature == 0.0
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        return FakeResponse("Reponse test [Source 1]")


class FakeChat:
    def __init__(self):
        self.completions = FakeCompletions()


class FakeClient:
    def __init__(self):
        self.chat = FakeChat()


def test_format_context_with_scores() -> None:
    chunks = [
        {"chunk": "Paris est la capitale de la France.", "score": 0.91},
        {"chunk": "La Seine traverse Paris.", "score": 0.88},
    ]

    formatted = format_context(chunks)

    assert "[Source 1 | score=0.9100]" in formatted
    assert "Paris est la capitale de la France." in formatted


def test_build_user_prompt_contains_question_and_context() -> None:
    chunks = [{"chunk": "Information A", "score": 0.75}]
    prompt = build_user_prompt("Quelle est la reponse ?", chunks)

    assert "Contexte:" in prompt
    assert "Question utilisateur:" in prompt
    assert "Quelle est la reponse ?" in prompt
    assert "Information A" in prompt


def test_generate_answer_returns_model_output() -> None:
    client = FakeClient()
    chunks = [{"chunk": "Info utile", "score": 0.8}]

    answer = generate_answer(
        question="Question test",
        retrieved_chunks=chunks,
        client=client,
        model_name="gpt-4o-mini",
    )

    assert answer == "Reponse test [Source 1]"


def test_generate_answer_empty_question() -> None:
    client = FakeClient()
    answer = generate_answer(
        question="   ",
        retrieved_chunks=[],
        client=client,
    )

    assert answer == "Question vide."
