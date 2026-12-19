"""Open the audit database and make sure its tables exist."""

import sqlite3
from pathlib import Path

DEFAULT_PATH = Path(__file__).parent.parent / "audit.db"
SCHEMA_VERSION = 3

# Columns added after version 1. Old databases get them through ALTER TABLE.
RUN_ADDED_COLUMNS = (("session_id", "TEXT"), ("rewritten_query", "TEXT"))

TABLES = ("runs", "retrieved_chunks", "eval_runs", "eval_results", "tool_calls")

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('ok', 'no_answer', 'api_error')),
    error_message TEXT,
    question TEXT NOT NULL,
    prompt TEXT,
    raw_response TEXT,
    answer_json TEXT,
    finish_reason TEXT,
    answerable INTEGER,
    used_excerpts TEXT,
    retrieval_ms INTEGER,
    generation_ms INTEGER,
    total_ms INTEGER,
    prompt_tokens INTEGER,
    output_tokens INTEGER,
    thinking_tokens INTEGER,
    generation_model TEXT,
    embedding_model TEXT,
    chunk_size INTEGER,
    overlap INTEGER,
    top_k INTEGER,
    index_built_at TEXT,
    prompt_version TEXT,
    session_id TEXT,
    rewritten_query TEXT
);

CREATE TABLE IF NOT EXISTS retrieved_chunks (
    run_id TEXT NOT NULL REFERENCES runs (run_id),
    rank INTEGER NOT NULL,
    paper TEXT NOT NULL,
    page INTEGER NOT NULL,
    score REAL NOT NULL,
    chunk_hash TEXT NOT NULL,
    cited INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (run_id, rank)
);

CREATE TABLE IF NOT EXISTS tool_calls (
    run_id TEXT NOT NULL REFERENCES runs (run_id),
    step INTEGER NOT NULL,
    seq INTEGER NOT NULL,
    tool TEXT NOT NULL,
    arguments TEXT,
    status TEXT NOT NULL CHECK (status IN ('ok', 'error', 'denied', 'blocked')),
    result_preview TEXT,
    duration_ms INTEGER,
    PRIMARY KEY (run_id, step, seq)
);

CREATE TABLE IF NOT EXISTS eval_runs (
    eval_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    embedding_model TEXT,
    chunk_size INTEGER,
    overlap INTEGER,
    index_built_at TEXT,
    n_questions INTEGER NOT NULL,
    recall_at_1 REAL,
    recall_at_3 REAL,
    recall_at_5 REAL,
    recall_at_10 REAL,
    mrr REAL
);

CREATE TABLE IF NOT EXISTS eval_results (
    eval_id TEXT NOT NULL REFERENCES eval_runs (eval_id),
    question_id TEXT NOT NULL,
    question_type TEXT NOT NULL,
    rank INTEGER,
    PRIMARY KEY (eval_id, question_id)
);
"""


def _append_only_triggers() -> str:
    """Abort any UPDATE or DELETE, so the log can only grow."""
    statements = []
    for table in TABLES:
        for action in ("UPDATE", "DELETE"):
            statements.append(
                f"CREATE TRIGGER IF NOT EXISTS {table}_no_{action.lower()} "
                f"BEFORE {action} ON {table} "
                "BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;"
            )
    return "\n".join(statements)


def connect(path: Path | str = DEFAULT_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA + _append_only_triggers())
    _migrate(conn)
    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    """Bring an older database up to SCHEMA_VERSION without losing rows."""
    have = {row["name"] for row in conn.execute("PRAGMA table_info(runs)")}
    for name, kind in RUN_ADDED_COLUMNS:
        if name not in have:
            conn.execute(f"ALTER TABLE runs ADD COLUMN {name} {kind}")
    if conn.execute("PRAGMA user_version").fetchone()[0] < SCHEMA_VERSION:
        conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
