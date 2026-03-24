from typing import Any

try:
    import ollama
except ImportError:
    ollama = None

SYSTEM_PROMPT = (
    "Tu es un assistant pédagogue spécialisé dans l'explication académique. "
    "Réponds uniquement avec les informations du contexte fourni. "
    "Si l'information n'est pas dans le contexte, dis clairement que tu ne sais pas.\n\n"
    "IMPORTANT - Formatage mathématique:\n"
    "- Pour les équations inline: utilise $...$\n"
    "- Pour les équations en bloc: utilise $$...$$\n"
    "- Exemple: La formule $E = mc^2$ montre que...\n"
    "- Pour les blocs: $$\\int_0^\\infty e^{-x^2} dx = \\frac{\\sqrt{\\pi}}{2}$$\n"
    "Formate correctement tout contenu mathématique."
)


def format_context(retrieved_chunks: list[dict]) -> str:
    """
    Transforme les resultats du retriever en bloc de contexte lisible pour le LLM.
    """
    if not retrieved_chunks:
        return "Aucun contexte disponible."

    lines = []
    for i, item in enumerate(retrieved_chunks, start=1):
        chunk_text = item.get("chunk", "")
        score = item.get("score", None)
        if score is None:
            lines.append(f"[Source {i}] {chunk_text}")
        else:
            lines.append(f"[Source {i} | score={score:.4f}] {chunk_text}")

    return "\n".join(lines)


def build_user_prompt(question: str, retrieved_chunks: list[dict]) -> str:
    """
    Construit le prompt utilisateur final avec contexte + question.
    """
    context = format_context(retrieved_chunks)
    return (
        "Contexte:\n"
        f"{context}\n\n"
        "Question utilisateur:\n"
        f"{question}\n\n"
        "Consignes:\n"
        "- Reponds de maniere concise et factuelle.\n"
        "- Cite les sources [Source X] utilisees.\n"
        "- N'invente pas d'informations absentes du contexte."
    )


def generate_answer(
    question: str,
    retrieved_chunks: list[dict],
    client: Any,
    model_name: str = "gpt-4o-mini",
) -> str:
    """
    Genere une reponse LLM a partir d'une question et des chunks recuperes.
    Le client est injecte pour faciliter les tests.
    """
    if not question.strip():
        return "Question vide."

    user_prompt = build_user_prompt(question, retrieved_chunks)

    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
    )

    return response.choices[0].message.content.strip()


def generate_answer_ollama(
    question: str,
    retrieved_chunks: list[dict],
    model_name: str = "llama3.2",
) -> str:
    """
    Genere une reponse LLM via Ollama (local, gratuit).
    """
    if not ollama:
        return "Erreur: librairie ollama non installee. Fais: pip install ollama"

    if not question.strip():
        return "Question vide."

    # Verifie en amont que le modele existe localement.
    try:
        available_models = ollama.list().models
        available_names = {m.model for m in available_models}
        has_model = model_name in available_names
        has_latest_alias = f"{model_name}:latest" in available_names
        if not has_model and not has_latest_alias:
            return (
                f"Erreur Ollama: modele '{model_name}' "
                "introuvable localement. "
                f"Fais: ollama pull {model_name}"
            )
    except Exception:
        # Si cette verification echoue, chat() gerera l'erreur.
        pass

    user_prompt = build_user_prompt(question, retrieved_chunks)

    try:
        response = ollama.chat(
            model=model_name,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response["message"]["content"].strip()
    except Exception as e:
        return f"Erreur Ollama: {str(e)}. Verifie que Ollama est lance (ollama serve)"
