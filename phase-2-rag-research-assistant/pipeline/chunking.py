"""Split page text into small overlapping pieces that can be embedded."""

CHUNK_SIZE = 1000  # characters
OVERLAP = 200  # characters shared between neighbouring chunks


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = " ".join(text.split())
    if not text:
        return []
    step = size - overlap
    chunks = []
    for start in range(0, len(text), step):
        chunks.append(text[start : start + size])
        if start + size >= len(text):
            break
    return chunks


def chunk_pages(
    paper: str,
    pages: list[tuple[int, str]],
    size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
) -> list[dict]:
    """Chunk each page on its own, so every chunk has one exact page number."""
    return [
        {"paper": paper, "page": page, "text": piece}
        for page, text in pages
        for piece in chunk_text(text, size, overlap)
    ]
