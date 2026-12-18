"""Pull text out of research-paper PDFs, one string per page."""

from pathlib import Path

import fitz  # pymupdf


def extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Return (page_number, text) pairs. Page numbers are PDF indexes, from 1."""
    with fitz.open(pdf_path) as doc:
        return [(number, page.get_text()) for number, page in enumerate(doc, start=1)]


def paper_id(pdf_path: Path) -> str:
    """'2601.00183v2_cms-....pdf' -> '2601.00183' (the arXiv id without version)."""
    return pdf_path.name.split("_")[0].split("v")[0]
