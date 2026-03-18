from pathlib import Path

from app.pdf_parser import extract_full_text, extract_pdf_pages

SAMPLE_PDF = Path("data/samples/Rapport___Transformers.pdf")


def test_extract_pdf_pages_returns_expected_shape() -> None:
    assert SAMPLE_PDF.exists(), f"Sample PDF not found: {SAMPLE_PDF}"

    pages = extract_pdf_pages(str(SAMPLE_PDF))

    assert isinstance(pages, list)
    assert len(pages) > 0
    assert all("page" in item and "text" in item for item in pages)
    assert isinstance(pages[0]["page"], int)
    assert isinstance(pages[0]["text"], str)


def test_extract_full_text_returns_non_empty_string() -> None:
    assert SAMPLE_PDF.exists(), f"Sample PDF not found: {SAMPLE_PDF}"

    full_text = extract_full_text(str(SAMPLE_PDF))

    assert isinstance(full_text, str)
    assert len(full_text.strip()) > 0


if __name__ == "__main__":
    pages = extract_pdf_pages(str(SAMPLE_PDF))
    full_text = extract_full_text(str(SAMPLE_PDF))

    print(f"Pages extraites: {len(pages)}")
    print(f"Longueur texte total: {len(full_text)} caracteres")
    if pages:
        print("Apercu premiere page:")
        print(pages[0]["text"][:300])
