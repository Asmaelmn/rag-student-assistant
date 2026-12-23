"""Command-line interface: ask one question about one PDF."""

from argparse import ArgumentParser, Namespace
from pathlib import Path

from dotenv import load_dotenv

from app.config import CONFIG
from app.pipeline import answer_question_from_pdf_ollama


def parse_args() -> Namespace:
    parser = ArgumentParser(description="RAG Student Assistant CLI")
    parser.add_argument(
        "--pdf",
        required=True,
        help="Chemin vers le fichier PDF",
    )
    parser.add_argument(
        "--question",
        required=True,
        help="Question utilisateur",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=CONFIG.top_k,
        help="Nombre de sources a recuperer",
    )
    parser.add_argument(
        "--model",
        default=CONFIG.ollama_chat_model,
        help="Modele Ollama a utiliser",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=CONFIG.chunk_size,
        help="Taille des chunks",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=CONFIG.overlap,
        help="Overlap entre chunks",
    )
    parser.add_argument(
        "--retrieval-mode",
        choices=["langchain-chroma", "custom"],
        default=("langchain-chroma" if CONFIG.use_langchain_chroma else "custom"),
        help="Choix du retriever",
    )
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

    if args.chunk_size <= 0:
        print("Erreur: --chunk-size doit etre > 0")
        return

    if args.overlap < 0 or args.overlap >= args.chunk_size:
        print("Erreur: --overlap doit etre >= 0 et strictement < --chunk-size")
        return

    result = answer_question_from_pdf_ollama(
        pdf_path=str(pdf_path),
        question=args.question,
        model_name=args.model,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        top_k=args.top_k,
        use_langchain_chroma=(args.retrieval_mode == "langchain-chroma"),
    )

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
