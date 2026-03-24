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


def _retrieve_top_chunks_langchain_chroma(
    question: str,
    chunk_items: list[dict],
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

    texts = [item["chunk"] for item in chunk_items]
    ids = [f"chunk-{i}" for i in range(len(texts))]
    metadatas = [
        {
            "source": i + 1,
            "document": item.get("document", "Document inconnu"),
        }
        for i, item in enumerate(chunk_items)
    ]
    vector_store.add_texts(texts=texts, metadatas=metadatas, ids=ids)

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
                    "document": doc.metadata.get("document", "Document inconnu"),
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
                    "document": doc.metadata.get("document", "Document inconnu"),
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
    """Pipeline complet Ollama-only pour un seul PDF."""
    return answer_question_from_pdfs_ollama(
        pdf_paths=[pdf_path],
        question=question,
        model_name=model_name,
        embedding_model=embedding_model,
        chunk_size=chunk_size,
        overlap=overlap,
        top_k=top_k,
        use_langchain_chroma=use_langchain_chroma,
    )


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
    """Pipeline complet Ollama-only pour un ou plusieurs PDF."""
    if not pdf_paths:
        return {
            "answer": "Aucun document fourni.",
            "sources": [],
            "stats": {"documents": 0, "chunks": 0, "retrieved": 0},
        }

    name_map: dict[str, str] = {}
    if document_names and len(document_names) == len(pdf_paths):
        for idx, pdf_path in enumerate(pdf_paths):
            name_map[pdf_path] = document_names[idx]

    selected_docs = set(document_filter) if document_filter else None

    documents: list[dict] = []
    for pdf_path in pdf_paths:
        display_name = name_map.get(pdf_path, Path(pdf_path).name)
        if selected_docs is not None and display_name not in selected_docs:
            continue

        text = extract_full_text(pdf_path)
        if not text.strip():
            continue
        documents.append(
            {
                "document": display_name,
                "text": text,
            }
        )

    if not documents:
        return {
            "answer": "Le document est vide ou illisible.",
            "sources": [],
            "stats": {"documents": 0, "chunks": 0, "retrieved": 0},
        }

    chunk_items: list[dict] = []
    for doc in documents:
        chunks = chunk_text_by_words(
            doc["text"],
            chunk_size=chunk_size,
            overlap=overlap,
        )
        for chunk in chunks:
            chunk_items.append(
                {
                    "chunk": chunk,
                    "document": doc["document"],
                }
            )

    if not chunk_items:
        return {
            "answer": "Aucun chunk n'a pu etre genere.",
            "sources": [],
            "stats": {
                "documents": len(documents),
                "chunks": 0,
                "retrieved": 0,
            },
        }

    retrieved: list[dict]

    if use_langchain_chroma and _LANGCHAIN_CHROMA_AVAILABLE:
        try:
            retrieved = _retrieve_top_chunks_langchain_chroma(
                question=question,
                chunk_items=chunk_items,
                top_k=top_k,
                embedding_model_name=CONFIG.ollama_embedding_model,
                vector_store_dir=str(CONFIG.vector_store_dir),
            )
        except Exception:
            raw_chunks = [item["chunk"] for item in chunk_items]
            index = create_retrieval_index(raw_chunks, model=embedding_model)
            retrieved = retrieve_top_chunks(
                question,
                index,
                top_k=top_k,
                model=embedding_model,
            )
    else:
        raw_chunks = [item["chunk"] for item in chunk_items]
        index = create_retrieval_index(raw_chunks, model=embedding_model)
        retrieved = retrieve_top_chunks(
            question,
            index,
            top_k=top_k,
            model=embedding_model,
        )

    # Ajoute l'information document quand le retriever custom est utilise.
    if retrieved and "document" not in retrieved[0]:
        chunk_to_doc: dict[str, str] = {}
        for item in chunk_items:
            if item["chunk"] not in chunk_to_doc:
                chunk_to_doc[item["chunk"]] = item["document"]

        for item in retrieved:
            chunk = item.get("chunk", "")
            item["document"] = chunk_to_doc.get(chunk, "Document inconnu")

    answer = generate_answer_ollama(
        question=question,
        retrieved_chunks=retrieved,
        model_name=model_name,
    )

    return {
        "answer": answer,
        "sources": retrieved,
        "stats": {
            "documents": len(documents),
            "chunks": len(chunk_items),
            "retrieved": len(retrieved),
        },
    }
