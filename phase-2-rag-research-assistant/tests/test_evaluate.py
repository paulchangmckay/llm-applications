from pathlib import Path

import pytest

from evaluation.evaluate import (
    QUESTIONS_FILE,
    first_hit_rank,
    is_scored,
    mrr,
    parse_questions,
    recall_at_k,
)

SAMPLE = """# Title
## CMS
**cms-01** (factual, PDF page 1)
Q: What is searched?
A: H to AA.
**cms-05** (conceptual, PDF page 7, 8)
Q: Why a GNN?
A: It won.
**cms-13** (unanswerable)
Q: Limit at 30 GeV?
A: Not answerable.
## Cross-document
**x-01** (cross-document)
Q: Which use ML?
A: CMS and MPD.
"""


def test_parse_questions_reads_ids_types_pages_and_paper():
    qs = parse_questions(SAMPLE)
    assert [q["id"] for q in qs] == ["cms-01", "cms-05", "cms-13", "x-01"]
    assert qs[0]["type"] == "factual" and qs[0]["pages"] == [1]
    assert qs[0]["paper"] == "2601.00183"
    assert qs[1]["pages"] == [7, 8]
    assert qs[0]["question"] == "What is searched?" and qs[0]["answer"] == "H to AA."
    assert qs[2]["pages"] == [] and qs[3]["paper"] is None


def test_is_scored_needs_pages_and_a_paper():
    qs = parse_questions(SAMPLE)
    assert [is_scored(q) for q in qs] == [True, True, False, False]


def test_first_hit_rank_matches_paper_and_any_listed_page():
    hits = [
        {"paper": "2601.00597", "page": 7},
        {"paper": "2601.00183", "page": 3},
        {"paper": "2601.00183", "page": 8},
    ]
    assert first_hit_rank(hits, "2601.00183", [7, 8]) == 3
    assert first_hit_rank(hits, "2601.00183", [1]) is None


def test_recall_at_k_and_mrr():
    ranks = [1, 3, None, 6]
    assert recall_at_k(ranks, 1) == 0.25
    assert recall_at_k(ranks, 5) == 0.5
    assert mrr(ranks) == pytest.approx((1 + 1 / 3 + 0 + 1 / 6) / 4)


def test_metrics_on_empty_list_are_zero():
    assert recall_at_k([], 5) == 0.0 and mrr([]) == 0.0


def test_real_question_file_parses_to_56_questions_46_scored():
    qs = parse_questions(Path(QUESTIONS_FILE).read_text())
    assert len(qs) == 56
    assert sum(is_scored(q) for q in qs) == 46


from evaluation.evaluate import build_eval_log


def test_build_eval_log_summarizes_ranks_and_settings():
    scored = [
        {"id": "cms-01", "type": "factual"},
        {"id": "cms-02", "type": "conceptual"},
        {"id": "ds-01", "type": "numeric"},
        {"id": "ds-02", "type": "numeric"},
    ]
    ranks = [1, 4, None, 12]
    meta = {"embedding_model": "m", "chunk_size": 1000, "overlap": 200, "built_at": "t"}
    summary, results = build_eval_log(scored, ranks, meta)
    assert summary["n_questions"] == 4
    assert summary["recall_at_1"] == 0.25 and summary["recall_at_5"] == 0.5
    assert summary["recall_at_10"] == 0.5
    assert summary["chunk_size"] == 1000 and summary["index_built_at"] == "t"
    assert results[1] == {"question_id": "cms-02", "question_type": "conceptual", "rank": 4}
    assert results[2]["rank"] is None
