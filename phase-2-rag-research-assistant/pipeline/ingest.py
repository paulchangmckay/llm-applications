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

PAPERS_DIR = Path(__file__).parent.parent / "papers"


def build_meta(size: int, overlap: int, n_chunks: int, embedding_model: str) -> dict:
    """Settings this index was built with, so later runs can record them."""
    return {
        "chunk_size": size,
        "overlap": overlap,
        "n_chunks": n_chunks,
        "embedding_model": embedding_model,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the search index from papers/.")
    parser.add_argument("--size", type=int, default=CHUNK_SIZE, help="chunk size in characters")
    parser.add_argument("--overlap", type=int, default=OVERLAP, help="overlap in characters")
    args = parser.parse_args(argv)

    pdfs = sorted(PAPERS_DIR.glob("*.pdf"))
    if not pdfs:
        print("No PDFs found in papers/. Add your papers and run again.", file=sys.stderr)
        return 1

    chunks: list[dict] = []
    for pdf in pdfs:
        paper_chunks = chunk_pages(paper_id(pdf), extract_pages(pdf), args.size, args.overlap)
        print(f"{paper_id(pdf)}: {len(paper_chunks)} chunks")
        chunks.extend(paper_chunks)

    vectors = embed_texts([c["text"] for c in chunks])

    INDEX_DIR.mkdir(exist_ok=True)
    np.save(INDEX_DIR / "vectors.npy", vectors)
    (INDEX_DIR / "chunks.json").write_text(json.dumps(chunks))
    meta = build_meta(args.size, args.overlap, len(chunks), MODEL_NAME)
    (INDEX_DIR / "meta.json").write_text(json.dumps(meta))
    print(f"Saved {len(chunks)} chunks, vectors {vectors.shape}, to index/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
