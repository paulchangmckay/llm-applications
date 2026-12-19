"""Build the search index: extract -> chunk -> embed -> save."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from pipeline.chunking import CHUNK_SIZE, OVERLAP, chunk_pages
from pipeline.embed import MODEL_NAME, embed_texts
from pipeline.extract import extract_pages, paper_id
from answering.retrieve import INDEX_DIR

PAPERS_DIR = Path(__file__).parent.parent / "library" / "papers"


def build_meta(size: int, overlap: int, n_chunks: int, embedding_model: str) -> dict:
    """Settings this index was built with, so later runs can record them."""
    return {
        "chunk_size": size,
        "overlap": overlap,
        "n_chunks": n_chunks,
        "embedding_model": embedding_model,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def build_index(papers_dir: Path = PAPERS_DIR, index_dir: Path = INDEX_DIR,
                size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> dict:
    """Extract, chunk, embed and save every PDF in papers_dir. Returns a summary."""
    pdfs = sorted(papers_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDFs found in {papers_dir}")
    chunks: list[dict] = []
    per_paper: dict[str, int] = {}
    for pdf in pdfs:
        paper_chunks = chunk_pages(paper_id(pdf), extract_pages(pdf), size, overlap)
        per_paper[paper_id(pdf)] = len(paper_chunks)
        chunks.extend(paper_chunks)
    if not chunks:
        raise ValueError("The PDFs contain no extractable text (scanned images?)")
    vectors = embed_texts([c["text"] for c in chunks])
    index_dir.mkdir(parents=True, exist_ok=True)
    np.save(index_dir / "vectors.npy", vectors)
    (index_dir / "chunks.json").write_text(json.dumps(chunks))
    meta = build_meta(size, overlap, len(chunks), MODEL_NAME)
    (index_dir / "meta.json").write_text(json.dumps(meta))
    return {"papers": per_paper, "n_chunks": len(chunks)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the search index from library/papers/.")
    parser.add_argument("--size", type=int, default=CHUNK_SIZE, help="chunk size in characters")
    parser.add_argument("--overlap", type=int, default=OVERLAP, help="overlap in characters")
    args = parser.parse_args(argv)
    try:
        summary = build_index(size=args.size, overlap=args.overlap)
    except (FileNotFoundError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    print(f"Saved {summary['n_chunks']} chunks from {len(summary['papers'])} papers.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
