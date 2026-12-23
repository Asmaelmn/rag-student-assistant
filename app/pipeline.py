"""End-to-end RAG pipeline: PDF -> text -> chunks -> retrieval -> answer."""

import logging
from pathlib import Path
from uuid import uuid4

from app.chunker import chunk_text_by_words
from app.config import CONFIG
from app.llm_handler import generate_answer, generate_answer_ollama
from app.pdf_parser import extract_full_text
from app.retriever import create_retrieval_index, retrieve_top_chunks

try:
    from langchain_chroma import Chroma
    from langchain_ollama import OllamaEmbeddings

    _LANGCHAIN_CHROMA_AVAILABLE = True
except ImportError:
    _LANGCHAIN_CHROMA_AVAILABLE = False

logger = logging.getLogger(__name__)

EMPTY_DOCUMENT_MESSAGE = "Le document est vide ou illisible."


def _retrieve_with_chroma(
    question: str,
    chunk_items: list[dict],
    top_k: int,
    embedding_model_name: str,
    vector_store_dir: str,
) -> list[dict]:
    """Retrieve chunks with LangChain, Chroma and Ollama embeddings.

    Each call uses its own temporary collection, deleted once the query is done.
    """
    vector_store = Chroma(
        collection_name=f"rag_{uuid4().hex}",
        persist_directory=vector_store_dir,
        embedding_function=OllamaEmbeddings(model=embedding_model_name),
    )

    try:
        vector_store.add_texts(
            texts=[item["chunk"] for item in chunk_items],
            metadatas=[
                {"source": i, "document": item["document"]}
                for i, item in enumerate(chunk_items, start=1)
            ],
            ids=[f"chunk-{i}" for i in range(len(chunk_items))],
        )
        matches = vector_store.similarity_search_with_relevance_scores(query=question, k=top_k)
    finally:
        try:
            vector_store.delete_collection()
        except Exception:
            logger.warning("Could not delete the temporary Chroma collection", exc_info=True)

    return [
        {
            "chunk": doc.page_content,
            "score": float(score),
            "source": doc.metadata["source"],
            "document": doc.metadata["document"],
        }
        for doc, score in matches
    ]


def _retrieve_with_cosine(
    question: str,
    chunk_items: list[dict],
    top_k: int,
    embedding_model=None,
) -> list[dict]:
    """Retrieve chunks with the in-memory cosine index."""
    index = create_retrieval_index([item["chunk"] for item in chunk_items], model=embedding_model)
    matches = retrieve_top_chunks(question, index, top_k=top_k, model=embedding_model)
    return [{**match, "document": chunk_items[match["id"]]["document"]} for match in matches]


def _retrieve(
    question: str,
    chunk_items: list[dict],
    top_k: int,
    embedding_model,
    use_langchain_chroma: bool,
) -> list[dict]:
    """Use Chroma when requested and available, otherwise the cosine index."""
    if use_langchain_chroma and _LANGCHAIN_CHROMA_AVAILABLE:
        try:
            return _retrieve_with_chroma(
                question=question,
                chunk_items=chunk_items,
                top_k=top_k,
                embedding_model_name=CONFIG.ollama_embedding_model,
                vector_store_dir=str(CONFIG.vector_store_dir),
            )
        except Exception:
            logger.warning("Chroma retrieval failed, using the cosine index", exc_info=True)

    return _retrieve_with_cosine(question, chunk_items, top_k, embedding_model)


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
    """Answer a question about one PDF with an OpenAI-compatible client."""
    text = extract_full_text(pdf_path)
    chunks = chunk_text_by_words(text, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        return {
            "answer": EMPTY_DOCUMENT_MESSAGE,
            "sources": [],
            "stats": {"chunks": 0, "retrieved": 0},
        }

    index = create_retrieval_index(chunks, model=embedding_model)
    retrieved = retrieve_top_chunks(question, index, top_k=top_k, model=embedding_model)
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
    pdf_path: str, question: str, model_name: str, **kwargs
) -> dict:
    """Answer a question about one PDF with a local Ollama model."""
    return answer_question_from_pdfs_ollama([pdf_path], question, model_name, **kwargs)


def answer_question_from_pdfs_ollama(
    pdf_paths: list[str],
    question: str,
    model_name: str,
    document_names: list[str] | None = None,
    document_filter: list[str] | None = None,
    embedding_model=None,
    chunk_size: int = 120,
    overlap: int = 20,
    top_k: int = 3,
    use_langchain_chroma: bool = True,
) -> dict:
    """Answer a question about one or more PDFs with a local Ollama model.

    Args:
        document_names: Display names, in the same order as ``pdf_paths``.
        document_filter: Display names to search; all documents by default.

    Returns:
        A dictionary with the ``answer``, its ``sources`` and some ``stats``.
    """
    if not pdf_paths:
        return {
            "answer": "Aucun document fourni.",
            "sources": [],
            "stats": {"documents": 0, "chunks": 0, "retrieved": 0},
        }

    if not document_names or len(document_names) != len(pdf_paths):
        document_names = [Path(path).name for path in pdf_paths]

    document_count = 0
    chunk_items: list[dict] = []
    for path, name in zip(pdf_paths, document_names, strict=True):
        if document_filter and name not in document_filter:
            continue
        chunks = chunk_text_by_words(extract_full_text(path), chunk_size, overlap)
        if chunks:
            document_count += 1
            chunk_items.extend({"chunk": chunk, "document": name} for chunk in chunks)

    if not chunk_items:
        return {
            "answer": EMPTY_DOCUMENT_MESSAGE,
            "sources": [],
            "stats": {"documents": 0, "chunks": 0, "retrieved": 0},
        }

    retrieved = _retrieve(question, chunk_items, top_k, embedding_model, use_langchain_chroma)
    answer = generate_answer_ollama(
        question=question,
        retrieved_chunks=retrieved,
        model_name=model_name,
    )

    return {
        "answer": answer,
        "sources": retrieved,
        "stats": {
            "documents": document_count,
            "chunks": len(chunk_items),
            "retrieved": len(retrieved),
        },
    }
