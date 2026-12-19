import sqlite3

import pytest

from audit.db import SCHEMA_VERSION, connect

TABLES = {"runs", "retrieved_chunks", "eval_runs", "eval_results"}


def test_connect_creates_tables_pragmas_and_version(tmp_path):
    conn = connect(tmp_path / "t.db")
    names = {r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert TABLES <= names
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_connect_twice_keeps_data(tmp_path):
    path = tmp_path / "t.db"
    conn = connect(path)
    conn.execute(
        "INSERT INTO runs (run_id, created_at, status, question) VALUES (?, ?, ?, ?)",
        ("r1", "2026-12-17T00:00:00+00:00", "ok", "q"),
    )
    conn.commit()
    conn.close()
    assert connect(path).execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1


def test_status_must_be_a_known_value(tmp_path):
    conn = connect(tmp_path / "t.db")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO runs (run_id, created_at, status, question) VALUES (?, ?, ?, ?)",
            ("r1", "2026-12-17T00:00:00+00:00", "weird", "q"),
        )


def test_foreign_key_blocks_chunk_without_run(tmp_path):
    conn = connect(tmp_path / "t.db")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO retrieved_chunks (run_id, rank, paper, page, score, chunk_hash) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("missing", 1, "2601.00183", 1, 0.5, "abc"),
        )


def test_tables_are_append_only(tmp_path):
    conn = connect(tmp_path / "t.db")
    conn.execute(
        "INSERT INTO runs (run_id, created_at, status, question) VALUES (?, ?, ?, ?)",
        ("r1", "2026-12-17T00:00:00+00:00", "ok", "q"),
    )
    conn.commit()
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        conn.execute("UPDATE runs SET question = 'changed' WHERE run_id = 'r1'")
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        conn.execute("DELETE FROM runs WHERE run_id = 'r1'")


import json
from audit.db import connect
from audit.record import log_eval, log_eval_safely, log_run, log_run_safely, snapshot

HITS = [
    {"paper": "2601.00183", "page": 6, "score": 0.33, "text": "chunk one"},
    {"paper": "2601.00183", "page": 1, "score": 0.30, "text": "chunk two"},
    {"paper": "2601.01503", "page": 4, "score": 0.20, "text": "chunk three"},
]


def _run(**overrides):
    run = {
        "question": "What is semi-merged?",
        "status": "ok",
        "prompt": "the prompt",
        "raw_response": "{}",
        "answer_json": "{}",
        "finish_reason": "STOP",
        "answerable": True,
        "used_excerpts": [1, 3, 9],
        "retrieval_ms": 12,
        "generation_ms": 900,
        "total_ms": 950,
        "prompt_tokens": 1000,
        "output_tokens": 300,
        "thinking_tokens": None,
        "generation_model": "gemini-3.5-flash-lite",
        "top_k": 3,
        "prompt_version": "2026-12-17-v1",
    }
    run.update(overrides)
    return run


def test_snapshot_reads_index_meta_and_tolerates_missing_keys():
    meta = {"embedding_model": "m", "chunk_size": 1000, "overlap": 200, "built_at": "t"}
    assert snapshot(meta) == {
        "embedding_model": "m", "chunk_size": 1000, "overlap": 200, "index_built_at": "t",
    }
    assert snapshot({}) == {
        "embedding_model": None, "chunk_size": None, "overlap": None, "index_built_at": None,
    }


def test_log_run_writes_run_and_chunks_with_cited_flags(tmp_path):
    path = tmp_path / "t.db"
    run_id = log_run(_run(), HITS, path=path)
    conn = connect(path)
    row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    assert row["status"] == "ok" and row["answerable"] == 1
    assert json.loads(row["used_excerpts"]) == [1, 3, 9]
    assert row["thinking_tokens"] is None and row["created_at"].endswith("+00:00")
    chunks = conn.execute(
        "SELECT rank, paper, page, cited, length(chunk_hash) AS n FROM retrieved_chunks "
        "WHERE run_id = ? ORDER BY rank", (run_id,)
    ).fetchall()
    assert [(c["rank"], c["cited"]) for c in chunks] == [(1, 1), (2, 0), (3, 1)]
    assert all(c["n"] == 16 for c in chunks)


def test_log_run_records_failures_without_chunks(tmp_path):
    path = tmp_path / "t.db"
    run_id = log_run(
        {"question": "q", "status": "api_error", "error_message": "429 quota"}, [], path=path
    )
    conn = connect(path)
    row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    assert row["status"] == "api_error" and row["error_message"] == "429 quota"
    assert row["answerable"] is None and row["used_excerpts"] is None
    assert conn.execute("SELECT COUNT(*) FROM retrieved_chunks").fetchone()[0] == 0


def test_log_eval_writes_summary_and_results(tmp_path):
    path = tmp_path / "t.db"
    summary = {
        "embedding_model": "m", "chunk_size": 1000, "overlap": 200, "index_built_at": "t",
        "n_questions": 2, "recall_at_1": 0.5, "recall_at_3": 0.5, "recall_at_5": 1.0,
        "recall_at_10": 1.0, "mrr": 0.75,
    }
    results = [
        {"question_id": "cms-01", "question_type": "factual", "rank": 1},
        {"question_id": "cms-02", "question_type": "conceptual", "rank": None},
    ]
    eval_id = log_eval(summary, results, path=path)
    conn = connect(path)
    assert conn.execute("SELECT mrr FROM eval_runs WHERE eval_id = ?", (eval_id,)).fetchone()[0] == 0.75
    ranks = {r["question_id"]: r["rank"] for r in conn.execute("SELECT * FROM eval_results")}
    assert ranks == {"cms-01": 1, "cms-02": None}


def test_safe_wrappers_return_none_and_warn_on_failure(tmp_path, capsys):
    bad_path = tmp_path / "no_such_folder" / "t.db"
    assert log_run_safely(_run(), HITS, path=bad_path) is None
    assert log_eval_safely({"n_questions": 1}, [], path=bad_path) is None
    err = capsys.readouterr().err
    assert err.count("audit: not logged") == 2


def test_safe_wrapper_returns_the_id_on_success(tmp_path):
    assert len(log_run_safely(_run(), HITS, path=tmp_path / "t.db")) == 36


from audit.report import QUERIES_DIR, main as report_main, run_report


def _seed(path):
    log_run(_run(answerable=True, used_excerpts=[1]), HITS, path=path)
    log_run(_run(answerable=False, used_excerpts=[]), HITS, path=path)
    log_run({"question": "q", "status": "api_error", "error_message": "boom"}, [], path=path)
    summary = {"embedding_model": "m", "chunk_size": 1000, "overlap": 200, "index_built_at": "t",
               "n_questions": 2, "recall_at_1": 0.5, "recall_at_3": 0.5, "recall_at_5": 0.5,
               "recall_at_10": 1.0, "mrr": 0.5}
    log_eval(summary, [{"question_id": "a", "question_type": "x", "rank": 1}], path=path)


def test_every_query_file_runs_on_an_empty_database(tmp_path):
    path = tmp_path / "t.db"
    connect(path).close()
    text = run_report(path)
    lowered = text.lower()
    assert len(list(QUERIES_DIR.glob("*.sql"))) == 6
    for title in ("runs by status", "not answerable rate", "latency and tokens",
                  "top chunk cited", "recent evaluations", "recall by settings"):
        assert title in lowered


def test_report_numbers_on_seeded_database(tmp_path):
    path = tmp_path / "t.db"
    _seed(path)
    text = run_report(path)
    assert "api_error" in text and "50.0" in text  # 1 of 2 ok runs not answerable
    assert "1000" in text and "0.5" in text


def test_report_main_without_database_prints_message_and_exits_1(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("audit.report.DEFAULT_PATH", tmp_path / "missing.db")
    assert report_main() == 1
    assert "No audit log yet" in capsys.readouterr().err


def test_old_v1_database_is_migrated_without_losing_rows(tmp_path):
    import sqlite3

    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE runs (run_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, status TEXT NOT NULL, question TEXT NOT NULL)")
    old.execute("INSERT INTO runs VALUES ('r1', 't', 'ok', 'old question')")
    old.execute("PRAGMA user_version=1")
    old.commit()
    old.close()

    conn = connect(path)
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(runs)")}
    assert {"session_id", "rewritten_query"} <= cols
    assert conn.execute("SELECT question FROM runs").fetchone()[0] == "old question"
    assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
