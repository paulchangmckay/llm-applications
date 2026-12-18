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
