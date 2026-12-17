"""Turn text into vectors (embeddings) with the Gemini embedding API."""

import numpy as np
from google.genai import types

EMBED_MODEL = "gemini-embedding-001"
BATCH_SIZE = 100  # the API accepts at most 100 texts per call


def embed_texts(client, texts: list[str], task_type: str) -> np.ndarray:
    """task_type: 'RETRIEVAL_DOCUMENT' for chunks, 'RETRIEVAL_QUERY' for questions."""
    vectors = []
    for start in range(0, len(texts), BATCH_SIZE):
        response = client.models.embed_content(
            model=EMBED_MODEL,
            contents=texts[start : start + BATCH_SIZE],
            config=types.EmbedContentConfig(task_type=task_type),
        )
        vectors.extend(item.values for item in response.embeddings)
    return np.array(vectors, dtype=np.float32)
