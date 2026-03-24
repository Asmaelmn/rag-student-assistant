from argparse import ArgumentParser, Namespace
from pathlib import Path

from dotenv import load_dotenv

from app.chunker import chunk_text_by_words
from app.llm_handler import generate_answer_ollama
from app.pdf_parser import extract_full_text
from app.retriever import create_retrieval_index, retrieve_top_chunks


def parse_args() -> Namespace:
    parser = ArgumentParser(description="RAG Student Assistant CLI")
    parser.add_argument("--pdf", required=True, help="Chemin vers le fichier PDF")
    parser.add_argument("--question", required=True, help="Question utilisateur")
    parser.add_argument("--top-k", type=int, default=3, help="Nombre de sources a recuperer")
    parser.add_argument("--model", default="llama3.2", help="Modele Ollama a utiliser")
    return parser.parse_args()


def run_cli() -> None:
    load_dotenv()
    args = parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        print(f"Erreur: fichier introuvable -> {pdf_path}")
        return

    if args.top_k <= 0:
        print("Erreur: --top-k doit etre > 0")
        return

    text = extract_full_text(str(pdf_path))
    if not text.strip():
        print("Erreur: le document est vide ou illisible")
        return

    chunks = chunk_text_by_words(text, chunk_size=120, overlap=20)
    index = create_retrieval_index(chunks)
    retrieved = retrieve_top_chunks(args.question, index, top_k=args.top_k)

    answer = generate_answer_ollama(
        question=args.question,
        retrieved_chunks=retrieved,
        model_name=args.model,
    )

    result = {
        "answer": answer,
        "sources": retrieved,
        "stats": {"chunks": len(chunks), "retrieved": len(retrieved)},
    }

    print("\n=== Reponse ===")
    print(result.get("answer", ""))

    print("\n=== Sources ===")
    for i, source in enumerate(result.get("sources", []), start=1):
        score = source.get("score", 0.0)
        chunk = source.get("chunk", "")
        print(f"{i}. score={score:.4f} | {chunk[:200]}")

    print("\n=== Stats ===")
    print(result.get("stats", {}))


if __name__ == "__main__":
    run_cli()
