"""Turn text into vectors (embeddings) with the Gemini embedding API."""

import time

import numpy as np
from google.genai import errors, types

EMBED_MODEL = "gemini-embedding-001"
BATCH_SIZE = 100  # the API accepts at most 100 texts per call
PAUSE_SECONDS = 61  # free tier allows 100 texts per minute, counted per text
RETRY_WAIT_SECONDS = 65
MAX_RETRIES = 3
# The free tier has two quotas per minute: 100 texts and 30,000 tokens.
# Stay under the token quota with a conservative estimate of len(text) / 3.
MAX_BATCH_TOKENS = 24000


def make_batches(texts: list[str]) -> list[list[str]]:
    """Group texts in order, up to BATCH_SIZE texts and MAX_BATCH_TOKENS estimated tokens."""
    batches: list[list[str]] = []
    current: list[str] = []
    tokens = 0.0
    for text in texts:
        cost = len(text) / 3
        if current and (len(current) >= BATCH_SIZE or tokens + cost > MAX_BATCH_TOKENS):
            batches.append(current)
            current, tokens = [], 0.0
        current.append(text)
        tokens += cost
    if current:
        batches.append(current)
    return batches


def _embed_batch(client, batch: list[str], task_type: str, sleep) -> list[list[float]]:
    for attempt in range(MAX_RETRIES + 1):
        try:
            response = client.models.embed_content(
                model=EMBED_MODEL,
                contents=batch,
                config=types.EmbedContentConfig(task_type=task_type),
            )
            return [item.values for item in response.embeddings]
        except errors.APIError as error:
            if error.code != 429 or attempt == MAX_RETRIES:
                raise
            sleep(RETRY_WAIT_SECONDS)


def embed_texts(client, texts: list[str], task_type: str, sleep=time.sleep) -> np.ndarray:
    """task_type: 'RETRIEVAL_DOCUMENT' for chunks, 'RETRIEVAL_QUERY' for questions."""
    vectors = []
    for number, batch in enumerate(make_batches(texts)):
        if number > 0:
            sleep(PAUSE_SECONDS)
        vectors.extend(_embed_batch(client, batch, task_type, sleep))
    return np.array(vectors, dtype=np.float32)
