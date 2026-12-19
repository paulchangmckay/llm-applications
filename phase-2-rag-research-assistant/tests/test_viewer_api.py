import sqlite3

import pytest

from audit.db import connect
from viewer import api


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "audit.db"
    conn = connect(path)
    conn.execute(
        "INSERT INTO runs (run_id, created_at, status, question, total_ms, prompt_tokens, output_tokens)"
        " VALUES ('r1', '2026-12-18T10:00:00Z', 'ok', 'What is DarkSide?', 1000, 50, 20)"
    )
    conn.execute(
        "INSERT INTO runs (run_id, created_at, status, question, total_ms)"
        " VALUES ('r2', '2026-12-18T11:00:00Z', 'api_error', 'Capital of France?', 3000)"
    )
    conn.execute(
        "INSERT INTO retrieved_chunks VALUES ('r1', 1, '2601.00597', 2, 0.71, 'abc', 1)"
    )
    conn.execute(
        "INSERT INTO eval_runs (eval_id, created_at, n_questions, recall_at_5, mrr)"
        " VALUES ('e1', '2026-12-18T12:00:00Z', 46, 0.59, 0.44)"
    )
    conn.execute("INSERT INTO eval_results VALUES ('e1', 'ds-01', 'factual', 2)")
    conn.commit()
    conn.close()
    return path


def test_runs_newest_first_and_filters(db):
    status, body = api.route(db, "/api/runs")
    assert status == 200 and [r["run_id"] for r in body] == ["r2", "r1"]
    _, body = api.route(db, "/api/runs?status=ok")
    assert [r["run_id"] for r in body] == ["r1"]
    _, body = api.route(db, "/api/runs?q=darkside")
    assert [r["run_id"] for r in body] == ["r1"]


def test_run_detail_has_chunks(db):
    status, body = api.route(db, "/api/runs/r1")
    assert status == 200 and body["chunks"][0]["page"] == 2


def test_unknown_run_is_404(db):
    assert api.route(db, "/api/runs/nope")[0] == 404
    assert api.route(db, "/api/other")[0] == 404


def test_evals(db):
    assert api.route(db, "/api/evals")[1][0]["eval_id"] == "e1"
    assert api.route(db, "/api/evals/e1")[1]["results"][0]["question_id"] == "ds-01"


def test_summary(db):
    _, body = api.route(db, "/api/summary")
    assert body["runs"] == 2 and body["by_status"]["api_error"] == 1
    assert body["avg_total_ms"] == 2000 and body["total_tokens"] == 70


def test_missing_db_is_503(tmp_path):
    assert api.route(tmp_path / "none.db", "/api/runs")[0] == 503


def test_connection_is_read_only(db):
    conn = api.open_readonly(db)
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("DELETE FROM runs")
