from pypdf import PdfReader


def extract_pdf_pages(pdf_path: str) -> list[dict]:
    """
    Extrait le texte d'un PDF page par page.

    Retourne une liste de dictionnaires:
    [
        {"page": 1, "text": "..."},
        {"page": 2, "text": "..."},
    ]
    """
    reader = PdfReader(pdf_path)
    pages = []

    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        clean_text = " ".join(text.split())
        pages.append({"page": i, "text": clean_text})

    return pages


def extract_full_text(pdf_path: str) -> str:
    """
    Concatène le texte de toutes les pages en une seule chaîne.
    """
    pages = extract_pdf_pages(pdf_path)
    return "\n".join(p["text"] for p in pages if p["text"])
