"""Find the chunks closest in meaning to a question."""

import json
from pathlib import Path

import numpy as np

INDEX_DIR = Path(__file__).parent.parent / "library" / "index"


def cosine_scores(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity: the angle between vectors, ignoring their length."""
    query = query_vec / np.linalg.norm(query_vec)
    rows = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    return rows @ query


def top_k(query_vec: np.ndarray, matrix: np.ndarray, chunks: list[dict], k: int) -> list[dict]:
    scores = cosine_scores(query_vec, matrix)
    best = np.argsort(-scores)[:k]
    return [{**chunks[i], "score": float(scores[i])} for i in best]


def load_index(index_dir: Path = INDEX_DIR) -> tuple[np.ndarray, list[dict]]:
    vectors_file = index_dir / "vectors.npy"
    chunks_file = index_dir / "chunks.json"
    if not vectors_file.exists() or not chunks_file.exists():
        raise FileNotFoundError(f"No index in {index_dir}")
    return np.load(vectors_file), json.loads(chunks_file.read_text())


def load_meta(index_dir: Path = INDEX_DIR) -> dict:
    """Settings the index was built with. Empty if the index predates meta.json."""
    meta_file = index_dir / "meta.json"
    return json.loads(meta_file.read_text()) if meta_file.exists() else {}
