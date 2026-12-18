import numpy as np
import pytest

from answering.retrieve import cosine_scores, load_index, top_k


def test_cosine_scores_ignores_vector_length():
    matrix = np.array([[2.0, 0.0], [0.0, 5.0], [1.0, 1.0]])
    scores = cosine_scores(np.array([10.0, 0.0]), matrix)
    assert scores[0] == pytest.approx(1.0)
    assert scores[1] == pytest.approx(0.0)
    assert scores[2] == pytest.approx(0.7071, abs=1e-3)


def test_top_k_returns_best_first_with_scores():
    matrix = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    chunks = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    hits = top_k(np.array([1.0, 0.1]), matrix, chunks, k=2)
    assert [h["id"] for h in hits] == ["b", "c"]
    assert hits[0]["score"] > hits[1]["score"]
    assert "score" not in chunks[0]


def test_top_k_larger_than_index_returns_everything():
    matrix = np.array([[1.0, 0.0]])
    assert len(top_k(np.array([1.0, 0.0]), matrix, [{"id": "a"}], k=5)) == 1


def test_load_index_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_index(tmp_path / "nope")
