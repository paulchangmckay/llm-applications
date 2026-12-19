"""Turn text into vectors (embeddings) with a local sentence-transformers model.

The model runs on this computer: no API key, no quota. It reads at most 256 tokens,
so very long chunks are cut off at the end.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DIMENSIONS = 384

_model = None


def _load_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_texts(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, DIMENSIONS), dtype=np.float32)
    vectors = _load_model().encode(texts, batch_size=64, show_progress_bar=False)
    return np.asarray(vectors, dtype=np.float32)
