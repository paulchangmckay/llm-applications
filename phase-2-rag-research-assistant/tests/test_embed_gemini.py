"""Tests for embed.embed_texts: batching, pacing and retry on rate limits."""

from types import SimpleNamespace

import numpy as np
import pytest
from google.genai import errors

import pipeline.embed_gemini as embed

DIM = 4


def api_error(code):
    return errors.ClientError(code, {"error": {"message": "quota"}})


class FakeModels:
    def __init__(self, failures=()):
        self.failures = list(failures)  # errors raised on the first calls, in order
        self.calls = []

    def embed_content(self, model, contents, config):
        self.calls.append(list(contents))
        if self.failures:
            raise self.failures.pop(0)
        embeddings = [SimpleNamespace(values=[0.5] * DIM) for _ in contents]
        return SimpleNamespace(embeddings=embeddings)


def make_client(failures=()):
    return SimpleNamespace(models=FakeModels(failures))


def test_batches_of_100_with_pause_between_batches():
    client, sleeps = make_client(), []
    result = embed.embed_texts(client, ["t"] * 250, "RETRIEVAL_DOCUMENT", sleep=sleeps.append)
    assert [len(c) for c in client.models.calls] == [100, 100, 50]
    assert sleeps == [embed.PAUSE_SECONDS, embed.PAUSE_SECONDS]
    assert result.shape == (250, DIM)
    assert result.dtype == np.float32


def test_single_batch_does_not_sleep():
    client, sleeps = make_client(), []
    embed.embed_texts(client, ["t"] * 50, "RETRIEVAL_QUERY", sleep=sleeps.append)
    assert len(client.models.calls) == 1
    assert sleeps == []


def test_429_is_retried_after_waiting():
    client, sleeps = make_client([api_error(429)]), []
    result = embed.embed_texts(client, ["t"] * 5, "RETRIEVAL_QUERY", sleep=sleeps.append)
    assert sleeps == [embed.RETRY_WAIT_SECONDS]
    assert len(client.models.calls) == 2
    assert result.shape == (5, DIM)


def test_other_api_error_is_raised_immediately():
    client, sleeps = make_client([api_error(400)]), []
    with pytest.raises(errors.APIError):
        embed.embed_texts(client, ["t"], "RETRIEVAL_QUERY", sleep=sleeps.append)
    assert sleeps == []
    assert len(client.models.calls) == 1


def test_persistent_429_raises_after_max_retries():
    client = make_client([api_error(429)] * (embed.MAX_RETRIES + 5))
    sleeps = []
    with pytest.raises(errors.APIError):
        embed.embed_texts(client, ["t"], "RETRIEVAL_QUERY", sleep=sleeps.append)
    assert sleeps == [embed.RETRY_WAIT_SECONDS] * embed.MAX_RETRIES
    assert len(client.models.calls) == embed.MAX_RETRIES + 1


def test_make_batches_splits_by_count():
    batches = embed.make_batches(["t"] * 250)
    assert [len(b) for b in batches] == [100, 100, 50]


def test_make_batches_splits_by_token_budget():
    batches = embed.make_batches(["x" * 9000] * 10)  # 3000 estimated tokens each
    assert [len(b) for b in batches] == [8, 2]


def test_make_batches_puts_oversized_text_alone():
    big = "x" * (embed.MAX_BATCH_TOKENS * 3 + 30)
    batches = embed.make_batches(["a", big, "b"])
    assert batches == [["a"], [big], ["b"]]


def test_make_batches_preserves_order():
    texts = [f"{i}" + "x" * 9000 for i in range(10)]
    assert [t for b in embed.make_batches(texts) for t in b] == texts


def test_embed_texts_sleeps_once_between_token_limited_batches():
    client, sleeps = make_client(), []
    embed.embed_texts(client, ["x" * 9000] * 10, "RETRIEVAL_DOCUMENT", sleep=sleeps.append)
    assert [len(c) for c in client.models.calls] == [8, 2]
    assert sleeps == [embed.PAUSE_SECONDS]
