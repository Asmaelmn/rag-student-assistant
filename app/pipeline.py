from app.chunker import chunk_text_by_words
from app.llm_handler import generate_answer, generate_answer_ollama
from app.pdf_parser import extract_full_text
from app.retriever import create_retrieval_index, retrieve_top_chunks


def answer_question_from_pdf(
    pdf_path: str,
    question: str,
    llm_client,
    embedding_model=None,
    llm_model_name: str = "gpt-4o-mini",
    chunk_size: int = 120,
    overlap: int = 20,
    top_k: int = 3,
) -> dict:
    """
    Pipeline complet:
    PDF -> texte -> chunks -> index -> retrieval -> reponse LLM.
    """
    text = extract_full_text(pdf_path)
    if not text.strip():
        return {
            "answer": "Le document est vide ou illisible.",
            "sources": [],
            "stats": {"chunks": 0, "retrieved": 0},
        }

    chunks = chunk_text_by_words(text, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        return {
            "answer": "Aucun chunk n'a pu etre genere.",
            "sources": [],
            "stats": {"chunks": 0, "retrieved": 0},
        }

    index = create_retrieval_index(chunks, model=embedding_model)
    retrieved = retrieve_top_chunks(
        question,
        index,
        top_k=top_k,
        model=embedding_model,
    )

    answer = generate_answer(
        question=question,
        retrieved_chunks=retrieved,
        client=llm_client,
        model_name=llm_model_name,
    )

    return {
        "answer": answer,
        "sources": retrieved,
        "stats": {"chunks": len(chunks), "retrieved": len(retrieved)},
    }


def answer_question_from_pdf_ollama(
    pdf_path: str,
    question: str,
    model_name: str,
    embedding_model=None,
    chunk_size: int = 120,
    overlap: int = 20,
    top_k: int = 3,
) -> dict:
    """Pipeline complet Ollama-only.

    PDF -> texte -> chunks -> index -> retrieval -> reponse Ollama.
    """
    text = extract_full_text(pdf_path)
    if not text.strip():
        return {
            "answer": "Le document est vide ou illisible.",
            "sources": [],
            "stats": {"chunks": 0, "retrieved": 0},
        }

    chunks = chunk_text_by_words(text, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        return {
            "answer": "Aucun chunk n'a pu etre genere.",
            "sources": [],
            "stats": {"chunks": 0, "retrieved": 0},
        }

    index = create_retrieval_index(chunks, model=embedding_model)
    retrieved = retrieve_top_chunks(
        question,
        index,
        top_k=top_k,
        model=embedding_model,
    )

    answer = generate_answer_ollama(
        question=question,
        retrieved_chunks=retrieved,
        model_name=model_name,
    )

    return {
        "answer": answer,
        "sources": retrieved,
        "stats": {"chunks": len(chunks), "retrieved": len(retrieved)},
    }
