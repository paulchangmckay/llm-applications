"""Pull text out of research-paper PDFs, one string per page."""

import re
from pathlib import Path

import fitz  # pymupdf


def extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Return (page_number, text) pairs. Page numbers are PDF indexes, from 1."""
    with fitz.open(pdf_path) as doc:
        return [(number, page.get_text()) for number, page in enumerate(doc, start=1)]


def paper_id(pdf_path: Path) -> str:
    """'2401.01234v2.pdf' or '2401.01234v2_title.pdf' -> '2401.01234' (arXiv id, no version)."""
    return re.sub(r"v\d+$", "", pdf_path.stem.split("_")[0])
