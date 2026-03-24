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


def _retrieve_top_chunks_langchain_chroma(
    question: str,
    chunks: list[str],
    top_k: int,
    embedding_model_name: str,
    vector_store_dir: str,
) -> list[dict]:
    """Retrieve chunks using LangChain + Chroma + Ollama embeddings."""
    collection_name = f"rag_{uuid4().hex}"

    embeddings = OllamaEmbeddings(model=embedding_model_name)
    vector_store = Chroma(
        collection_name=collection_name,
        persist_directory=vector_store_dir,
        embedding_function=embeddings,
    )

    ids = [f"chunk-{i}" for i in range(len(chunks))]
    metadatas = [{"source": i + 1} for i in range(len(chunks))]
    vector_store.add_texts(texts=chunks, metadatas=metadatas, ids=ids)

    retrieved: list[dict] = []

    if hasattr(vector_store, "similarity_search_with_relevance_scores"):
        docs_scores = vector_store.similarity_search_with_relevance_scores(
            query=question,
            k=top_k,
        )
        for i, (doc, score) in enumerate(docs_scores, start=1):
            retrieved.append(
                {
                    "chunk": doc.page_content,
                    "score": float(score),
                    "source": doc.metadata.get("source", i),
                }
            )
    else:
        docs_scores = vector_store.similarity_search_with_score(
            query=question,
            k=top_k,
        )
        for i, (doc, distance) in enumerate(docs_scores, start=1):
            score = 1.0 / (1.0 + float(distance))
            retrieved.append(
                {
                    "chunk": doc.page_content,
                    "score": score,
                    "source": doc.metadata.get("source", i),
                }
            )

    try:
        vector_store.delete_collection()
    except Exception:
        pass

    return retrieved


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
    use_langchain_chroma: bool = True,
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

    retrieved: list[dict]

    if use_langchain_chroma and _LANGCHAIN_CHROMA_AVAILABLE:
        try:
            retrieved = _retrieve_top_chunks_langchain_chroma(
                question=question,
                chunks=chunks,
                top_k=top_k,
                embedding_model_name=CONFIG.ollama_embedding_model,
                vector_store_dir=str(CONFIG.vector_store_dir),
            )
        except Exception:
            index = create_retrieval_index(chunks, model=embedding_model)
            retrieved = retrieve_top_chunks(
                question,
                index,
                top_k=top_k,
                model=embedding_model,
            )
    else:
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
