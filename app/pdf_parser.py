"""Extract text from PDF files."""

from pypdf import PdfReader


def extract_pdf_pages(pdf_path: str) -> list[dict]:
    """
    Extract the text of a PDF, page by page.

    Returns a list of dictionaries:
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
    Join the text of all pages into a single string.
    """
    pages = extract_pdf_pages(pdf_path)
    return "\n".join(p["text"] for p in pages if p["text"])
