import numpy as np

from pipeline.embed import MODEL_NAME, embed_texts


def test_embed_texts_returns_one_384_vector_per_text():
    vectors = embed_texts(["higgs boson decay", "liquid argon detector"])
    assert vectors.shape == (2, 384)
    assert vectors.dtype == np.float32


def test_similar_meaning_scores_higher_than_unrelated_text():
    query, close, far = embed_texts(
        ["particle collisions at the LHC", "proton-proton collision data", "baking sourdough bread"]
    )
    cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    assert cos(query, close) > cos(query, far)


def test_empty_input_gives_empty_matrix():
    assert embed_texts([]).shape == (0, 384)


def test_model_name_is_the_local_minilm():
    assert MODEL_NAME == "sentence-transformers/all-MiniLM-L6-v2"
