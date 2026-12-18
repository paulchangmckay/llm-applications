# Phase 2 Audit Log Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Record the non-user-facing details of every `ask` run and every retrieval evaluation in a local SQLite database, and add a report command to read it.

**Architecture:** A new `audit/` package owns the database (tables, pragmas, inserts, report queries). `ask.py` and `evaluate.py` each make one call into it, wrapped so that a logging failure never changes the user's result. `ingest.py` writes `index/meta.json` so a run knows its chunk settings.

**Tech Stack:** Python 3.14, standard-library `sqlite3`, `pytest`. No new dependencies.

Spec: `docs/superpowers/specs/2026-12-17-phase-2-audit-log-design.md`

## Global Constraints

- Tier 0 (prototype): security floor only. No keys, no absolute user paths in tracked files. The audit package never reads `.env`.
- All paths are relative to the repo root `~/Desktop/LLM_Applications`. Work only in `phase-2-rag-research-assistant/` (plus `.gitignore` at the root). Do not touch `phase-1-research-assistant/`.
- Run everything from `phase-2-rag-research-assistant/` with `.venv/bin/python`. Use `python -m` for package modules.
- SQLite via `sqlite3` only. Every statement with values uses `?` placeholders. Column names come from constants in code, never from user input.
- Tables are append-only. Triggers abort any UPDATE or DELETE.
- Timestamps are UTC ISO-8601 text, for example `2026-12-17T14:03:09+00:00`.
- `audit.db` sits in the Phase 2 folder, anchored to the package location (`Path(__file__).parent.parent / "audit.db"`). Tests pass a temporary path and never touch the real file.
- Logging failures print one warning line to stderr and never change the answer, the evaluation output or the exit code.
- `PROMPT_VERSION = "2026-12-17-v1"` is a constant in `answering/ask.py`.
- `thinking_tokens`, `finish_reason` and other fields can be empty (NULL). `finish_reason` is stored as the enum name, for example `STOP`.
- `cited` is 1 for a retrieved chunk whose rank is in `used_excerpts`. Numbers outside 1 to the number of chunks are ignored for `cited`.
- New tests need no network and no Gemini key. Existing behavior and the retrieval baseline (R@5 0.59) must not change.
- `*.db`, `*.db-wal`, `*.db-shm` are gitignored.

## File Structure

| File | Responsibility |
|---|---|
| `audit/__init__.py` | Public names: `log_run`, `log_eval`, `log_run_safely`, `log_eval_safely`, `snapshot` |
| `audit/db.py` | `connect()`, table creation, pragmas, append-only triggers, schema version |
| `audit/record.py` | Insert functions and the safe wrappers |
| `audit/report.py` | `python -m audit.report` |
| `audit/queries/*.sql` | One report summary per file |
| `audit/README.md` | Tables, how to use, how to query |
| `answering/schema.py` | Adds `answerable`, `used_excerpts` |
| `answering/retrieve.py` | Adds `load_meta()` |
| `answering/ask.py` | Timing, logging, run-id line |
| `pipeline/ingest.py` | Writes `index/meta.json` |
| `evaluation/evaluate.py` | Logs each evaluation |
| `tests/test_audit.py`, `tests/test_ask.py`, additions to `tests/test_retrieve.py` | Tests |

---

### Task 1: Database module

**Files:**
- Create: `phase-2-rag-research-assistant/audit/__init__.py` (empty for now), `phase-2-rag-research-assistant/audit/db.py`
- Test: `phase-2-rag-research-assistant/tests/test_audit.py`
- Modify: `.gitignore` (repo root)

**Interfaces:**
- Produces: `audit.db.DEFAULT_PATH: Path`, `audit.db.SCHEMA_VERSION = 1`, `audit.db.connect(path: Path | str = DEFAULT_PATH) -> sqlite3.Connection` (rows are `sqlite3.Row`; WAL on; foreign keys on; four tables exist; `user_version` is 1; UPDATE and DELETE abort).

- [ ] **Step 1: Add ignore rules**

Append to the repo-root `.gitignore`:

```
*.db
*.db-wal
*.db-shm
```

- [ ] **Step 2: Write the failing tests** (`tests/test_audit.py`)

```python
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
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `cd phase-2-rag-research-assistant && .venv/bin/python -m pytest tests/test_audit.py -q`
Expected: collection ERROR, `ModuleNotFoundError: No module named 'audit'`.

- [ ] **Step 4: Create the package and write `audit/db.py`**

Create an empty `audit/__init__.py`. Then `audit/db.py`:

```python
"""Open the audit database and make sure its tables exist."""

import sqlite3
from pathlib import Path

DEFAULT_PATH = Path(__file__).parent.parent / "audit.db"
SCHEMA_VERSION = 1

TABLES = ("runs", "retrieved_chunks", "eval_runs", "eval_results")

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
    prompt_version TEXT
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
    if conn.execute("PRAGMA user_version").fetchone()[0] == 0:
        conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
    return conn
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_audit.py -q`
Expected: `5 passed`.

- [ ] **Step 6: Confirm `.db` files are ignored**

Run: `cd .. && touch phase-2-rag-research-assistant/audit.db && git status --short -uall | grep -c "audit.db"; rm phase-2-rag-research-assistant/audit.db`
Expected: `0`.

- [ ] **Step 7: Commit**

```bash
git add .gitignore phase-2-rag-research-assistant/audit/__init__.py phase-2-rag-research-assistant/audit/db.py phase-2-rag-research-assistant/tests/test_audit.py
git commit -m "feat: add audit database module with append-only tables"
```

---

### Task 2: Recording functions

**Files:**
- Create: `phase-2-rag-research-assistant/audit/record.py`
- Modify: `phase-2-rag-research-assistant/audit/__init__.py`, `phase-2-rag-research-assistant/tests/test_audit.py` (append tests)

**Interfaces:**
- Consumes: `audit.db.connect`, `audit.db.DEFAULT_PATH`.
- Produces:
  - `record.snapshot(meta: dict) -> dict` returns `{"embedding_model", "chunk_size", "overlap", "index_built_at"}` taken from the index metadata (`embedding_model`, `chunk_size`, `overlap`, `built_at`), each `None` if absent.
  - `record.log_run(run: dict, hits: list[dict], path=DEFAULT_PATH) -> str`: inserts one `runs` row from `run` (keys are column names; `run_id` and `created_at` are generated; missing keys become NULL; `answerable` is stored as 0 or 1; `used_excerpts` is a list stored as JSON text) and one `retrieved_chunks` row per hit (hit keys: `paper`, `page`, `score`, `text`; rank is the 1-based position; `chunk_hash` is the first 16 hex characters of the SHA-256 of `text`; `cited` per the Global Constraints). Returns the full `run_id`.
  - `record.log_eval(summary: dict, results: list[dict], path=DEFAULT_PATH) -> str`: inserts one `eval_runs` row from `summary` (keys: `embedding_model`, `chunk_size`, `overlap`, `index_built_at`, `n_questions`, `recall_at_1`, `recall_at_3`, `recall_at_5`, `recall_at_10`, `mrr`) and one `eval_results` row per result (keys `question_id`, `question_type`, `rank`). Returns the full `eval_id`.
  - `record.log_run_safely(run, hits, path=DEFAULT_PATH) -> str | None` and `record.log_eval_safely(summary, results, path=DEFAULT_PATH) -> str | None`: call the function above, return its id, and on any exception print `audit: not logged (<error>)` to stderr and return `None`.
  - `audit/__init__.py` exports all five names.

- [ ] **Step 1: Append the failing tests** to `tests/test_audit.py`

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_audit.py -q`
Expected: collection ERROR, `No module named 'audit.record'`.

- [ ] **Step 3: Write `audit/record.py`**

```python
"""Write runs and evaluations to the audit database."""

import hashlib
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from audit.db import DEFAULT_PATH, connect

RUN_COLUMNS = (
    "status", "error_message", "question", "prompt", "raw_response", "answer_json",
    "finish_reason", "answerable", "used_excerpts", "retrieval_ms", "generation_ms",
    "total_ms", "prompt_tokens", "output_tokens", "thinking_tokens", "generation_model",
    "embedding_model", "chunk_size", "overlap", "top_k", "index_built_at", "prompt_version",
)
EVAL_COLUMNS = (
    "embedding_model", "chunk_size", "overlap", "index_built_at", "n_questions",
    "recall_at_1", "recall_at_3", "recall_at_5", "recall_at_10", "mrr",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def snapshot(meta: dict) -> dict:
    """The index settings a run or evaluation should record."""
    return {
        "embedding_model": meta.get("embedding_model"),
        "chunk_size": meta.get("chunk_size"),
        "overlap": meta.get("overlap"),
        "index_built_at": meta.get("built_at"),
    }


def log_run(run: dict, hits: list[dict], path: Path | str = DEFAULT_PATH) -> str:
    run_id = str(uuid.uuid4())
    values = {column: run.get(column) for column in RUN_COLUMNS}
    used = run.get("used_excerpts")
    values["used_excerpts"] = None if used is None else json.dumps(used)
    if run.get("answerable") is not None:
        values["answerable"] = int(bool(run["answerable"]))
    cited_ranks = {n for n in (used or []) if isinstance(n, int)}

    columns = ["run_id", "created_at", *RUN_COLUMNS]
    row = [run_id, _now(), *(values[c] for c in RUN_COLUMNS)]
    conn = connect(path)
    try:
        with conn:
            conn.execute(
                f"INSERT INTO runs ({', '.join(columns)}) "
                f"VALUES ({', '.join('?' for _ in columns)})",
                row,
            )
            for rank, hit in enumerate(hits, start=1):
                conn.execute(
                    "INSERT INTO retrieved_chunks "
                    "(run_id, rank, paper, page, score, chunk_hash, cited) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        run_id, rank, hit["paper"], hit["page"], hit["score"],
                        hashlib.sha256(hit["text"].encode()).hexdigest()[:16],
                        int(rank in cited_ranks),
                    ),
                )
    finally:
        conn.close()
    return run_id


def log_eval(summary: dict, results: list[dict], path: Path | str = DEFAULT_PATH) -> str:
    eval_id = str(uuid.uuid4())
    columns = ["eval_id", "created_at", *EVAL_COLUMNS]
    row = [eval_id, _now(), *(summary.get(c) for c in EVAL_COLUMNS)]
    conn = connect(path)
    try:
        with conn:
            conn.execute(
                f"INSERT INTO eval_runs ({', '.join(columns)}) "
                f"VALUES ({', '.join('?' for _ in columns)})",
                row,
            )
            for result in results:
                conn.execute(
                    "INSERT INTO eval_results (eval_id, question_id, question_type, rank) "
                    "VALUES (?, ?, ?, ?)",
                    (eval_id, result["question_id"], result["question_type"], result["rank"]),
                )
    finally:
        conn.close()
    return eval_id


def log_run_safely(run: dict, hits: list[dict], path: Path | str = DEFAULT_PATH) -> str | None:
    """Log a run. A logging failure warns on stderr and never raises."""
    try:
        return log_run(run, hits, path=path)
    except Exception as error:
        print(f"audit: not logged ({error})", file=sys.stderr)
        return None


def log_eval_safely(summary: dict, results: list[dict], path: Path | str = DEFAULT_PATH) -> str | None:
    try:
        return log_eval(summary, results, path=path)
    except Exception as error:
        print(f"audit: not logged ({error})", file=sys.stderr)
        return None
```

- [ ] **Step 4: Write `audit/__init__.py`**

```python
from audit.record import log_eval, log_eval_safely, log_run, log_run_safely, snapshot

__all__ = ["log_eval", "log_eval_safely", "log_run", "log_run_safely", "snapshot"]
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_audit.py -q`
Expected: `11 passed`.

- [ ] **Step 6: Commit**

```bash
git add audit/record.py audit/__init__.py tests/test_audit.py
git commit -m "feat: add audit recording functions with safe wrappers"
```

---

### Task 3: Hidden schema fields and index metadata

**Files:**
- Modify: `phase-2-rag-research-assistant/answering/schema.py`, `phase-2-rag-research-assistant/answering/retrieve.py`, `phase-2-rag-research-assistant/pipeline/ingest.py`
- Test: `phase-2-rag-research-assistant/tests/test_retrieve.py` (append), `phase-2-rag-research-assistant/tests/test_ingest.py` (create)

**Interfaces:**
- Produces: `ResearchAnswer.answerable: bool`, `ResearchAnswer.used_excerpts: list[int]`.
- Produces: `answering.retrieve.load_meta(index_dir: Path = INDEX_DIR) -> dict` (empty dict if `meta.json` is missing).
- Produces: `pipeline.ingest.build_meta(size: int, overlap: int, n_chunks: int, embedding_model: str) -> dict` with keys `chunk_size`, `overlap`, `n_chunks`, `embedding_model`, `built_at` (UTC ISO text). `ingest.main` writes it to `index/meta.json`.

- [ ] **Step 1: Write the failing tests**

Append this code to `tests/test_retrieve.py`:

```python
import json

from answering.retrieve import load_meta


def test_load_meta_reads_meta_json(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"chunk_size": 1000}))
    assert load_meta(tmp_path) == {"chunk_size": 1000}


def test_load_meta_missing_returns_empty_dict(tmp_path):
    assert load_meta(tmp_path) == {}
```

Create `tests/test_ingest.py`:

```python
from pipeline.ingest import build_meta


def test_build_meta_records_settings_and_utc_time():
    meta = build_meta(size=1000, overlap=200, n_chunks=358, embedding_model="m")
    assert meta["chunk_size"] == 1000 and meta["overlap"] == 200
    assert meta["n_chunks"] == 358 and meta["embedding_model"] == "m"
    assert meta["built_at"].endswith("+00:00")
```

Note: the existing tests import from the old flat names (`from retrieve import ...`). The user reorganized the code into packages, so first run `.venv/bin/python -m pytest -q`; if existing tests already import from `answering.retrieve`, `pipeline.chunking` and so on, follow that style. Use whichever import style the existing `tests/test_retrieve.py` uses for `load_meta` too.

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_retrieve.py tests/test_ingest.py -q`
Expected: FAIL with an ImportError for `load_meta` and `build_meta`.

- [ ] **Step 3: Add `load_meta` to `answering/retrieve.py`**

Append:

```python
def load_meta(index_dir: Path = INDEX_DIR) -> dict:
    """Settings the index was built with. Empty if the index predates meta.json."""
    meta_file = index_dir / "meta.json"
    return json.loads(meta_file.read_text()) if meta_file.exists() else {}
```

- [ ] **Step 4: Update `pipeline/ingest.py`**

Add imports and a function, and write the file after the other index files:

```python
from datetime import datetime, timezone
```
Change `from pipeline.embed import embed_texts` to `from pipeline.embed import MODEL_NAME, embed_texts`. Add above `main`:

```python
def build_meta(size: int, overlap: int, n_chunks: int, embedding_model: str) -> dict:
    """Settings this index was built with, so later runs can record them."""
    return {
        "chunk_size": size,
        "overlap": overlap,
        "n_chunks": n_chunks,
        "embedding_model": embedding_model,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
```
In `main`, directly after the `(INDEX_DIR / "chunks.json").write_text(...)` line, add:

```python
    meta = build_meta(args.size, args.overlap, len(chunks), MODEL_NAME)
    (INDEX_DIR / "meta.json").write_text(json.dumps(meta))
```

- [ ] **Step 5: Add the hidden fields to `answering/schema.py`**

Append these two fields at the end of `ResearchAnswer` (after `sources`):

```python
    answerable: bool = Field(
        description="True if the excerpts contain enough information to answer the question."
    )
    used_excerpts: list[int] = Field(
        description=(
            "The numbers (1 to 5) of the excerpts the answer relied on. "
            "Empty list if the excerpts do not contain the answer."
        )
    )
```

- [ ] **Step 6: Run the full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: all tests pass.

- [ ] **Step 7: Rebuild the index so it has `meta.json`**

Run: `.venv/bin/python -m pipeline.ingest; echo "exit=$?"; cat index/meta.json`
Expected: four per-paper lines, `Saved 358 chunks, vectors (358, 384), to index/`, `exit=0`, then a JSON line with `chunk_size` 1000, `overlap` 200, `n_chunks` 358, the embedding model name and a `built_at` ending `+00:00`.

- [ ] **Step 8: Commit**

```bash
git add answering/schema.py answering/retrieve.py pipeline/ingest.py tests/test_retrieve.py tests/test_ingest.py
git commit -m "feat: add hidden answer fields and index metadata"
```

---

### Task 4: Log every ask run

**Files:**
- Modify (replace contents): `phase-2-rag-research-assistant/answering/ask.py`
- Test: `phase-2-rag-research-assistant/tests/test_ask.py`

**Interfaces:**
- Consumes: `audit.log_run_safely`, `audit.snapshot`, `answering.retrieve.load_meta`, `pipeline.embed.MODEL_NAME`.
- Produces: `ask.PROMPT_VERSION`, `ask.usage_counts(response) -> dict` (`prompt_tokens`, `output_tokens`, `thinking_tokens`, each `None` when absent), `ask.finish_reason_name(response) -> str | None`, `ask.raw_text(response) -> str | None`, and the existing `build_prompt`, `format_answer`, `no_answer_reason`, `main`. `format_answer` must NOT print `answerable` or `used_excerpts`.

- [ ] **Step 1: Write the failing tests** (`tests/test_ask.py`)

```python
from types import SimpleNamespace

from answering.ask import (
    PROMPT_VERSION,
    build_prompt,
    finish_reason_name,
    format_answer,
    raw_text,
    usage_counts,
)
from answering.schema import ResearchAnswer


def _answer():
    return ResearchAnswer(
        definition="DEF TEXT",
        concrete_example="EXAMPLE TEXT",
        limitations=["lim one"],
        follow_up_questions=["a?", "b?", "c?"],
        sources=["2601.00183 p.6"],
        answerable=True,
        used_excerpts=[1, 2],
    )


def test_format_answer_shows_five_sections_and_hides_audit_fields():
    text = format_answer(_answer())
    for heading in ("DEFINITION", "CONCRETE EXAMPLE", "LIMITATIONS", "SUGGESTED FOLLOW-UP QUESTIONS", "SOURCES"):
        assert heading in text
    assert "answerable" not in text.lower() and "used_excerpts" not in text
    assert "2601.00183 p.6" in text


def test_build_prompt_numbers_and_labels_each_excerpt():
    prompt = build_prompt("Q?", [{"paper": "2601.00183", "page": 6, "text": "AAA"},
                                 {"paper": "2601.01503", "page": 4, "text": "BBB"}])
    assert "Question: Q?" in prompt
    assert "[1] (paper 2601.00183, page 6)\nAAA" in prompt
    assert "[2] (paper 2601.01503, page 4)\nBBB" in prompt


def test_usage_counts_tolerates_missing_values():
    usage = SimpleNamespace(prompt_token_count=10, candidates_token_count=5, thoughts_token_count=None)
    assert usage_counts(SimpleNamespace(usage_metadata=usage)) == {
        "prompt_tokens": 10, "output_tokens": 5, "thinking_tokens": None,
    }
    assert usage_counts(SimpleNamespace(usage_metadata=None)) == {
        "prompt_tokens": None, "output_tokens": None, "thinking_tokens": None,
    }


def test_finish_reason_name_returns_the_enum_name():
    reason = SimpleNamespace(name="STOP")
    assert finish_reason_name(SimpleNamespace(candidates=[SimpleNamespace(finish_reason=reason)])) == "STOP"
    assert finish_reason_name(SimpleNamespace(candidates=[])) is None


def test_raw_text_returns_none_when_text_is_unavailable():
    class Broken:
        @property
        def text(self):
            raise ValueError("no text")

    assert raw_text(Broken()) is None
    assert raw_text(SimpleNamespace(text="{}")) == "{}"


def test_prompt_version_is_set():
    assert PROMPT_VERSION == "2026-12-17-v1"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_ask.py -q`
Expected: FAIL with an ImportError for `PROMPT_VERSION` (or the other new names).

- [ ] **Step 3: Replace `answering/ask.py`**

```python
"""Ask a question about the research papers. Retrieval first, then a structured answer."""

import sys
import time

from google.genai import errors, types

from answering.client import make_client
from answering.retrieve import load_index, load_meta, top_k
from answering.schema import ResearchAnswer
from audit import log_run_safely, snapshot
from pipeline.embed import embed_texts

MODEL = "gemini-3.5-flash-lite"
TOP_K = 5
PROMPT_VERSION = "2026-12-17-v1"  # bump when SYSTEM_INSTRUCTION or build_prompt changes

SYSTEM_INSTRUCTION = (
    "You are a research assistant answering questions about physics papers. "
    "Answer only from the numbered excerpts you are given. "
    "If the excerpts do not contain the answer, say so and leave sources empty. "
    "Cite every excerpt you rely on as 'paper-id p.page'. Be accurate."
)

USAGE = 'Usage: python -m answering.ask "your question"'


def build_prompt(question: str, hits: list[dict]) -> str:
    excerpts = "\n\n".join(
        f"[{i}] (paper {h['paper']}, page {h['page']})\n{h['text']}"
        for i, h in enumerate(hits, start=1)
    )
    return f"Question: {question}\n\nExcerpts:\n\n{excerpts}"


def format_answer(answer: ResearchAnswer) -> str:
    """What the user sees. The audit fields (answerable, used_excerpts) stay hidden."""
    limitations = "\n".join(f"  - {item}" for item in answer.limitations)
    follow_ups = "\n".join(
        f"  {i}. {q}" for i, q in enumerate(answer.follow_up_questions, start=1)
    )
    sources = "\n".join(f"  - {item}" for item in answer.sources) or "  (none)"
    return (
        f"DEFINITION\n{answer.definition}\n\n"
        f"CONCRETE EXAMPLE\n{answer.concrete_example}\n\n"
        f"LIMITATIONS\n{limitations}\n\n"
        f"SUGGESTED FOLLOW-UP QUESTIONS\n{follow_ups}\n\n"
        f"SOURCES\n{sources}"
    )


def no_answer_reason(response) -> str:
    if response.candidates and response.candidates[0].finish_reason:
        return f"finish reason: {response.candidates[0].finish_reason}"
    feedback = response.prompt_feedback
    if feedback and feedback.block_reason:
        return f"blocked: {feedback.block_reason}"
    return "reason unknown"


def elapsed_ms(since: float) -> int:
    return round((time.perf_counter() - since) * 1000)


def usage_counts(response) -> dict:
    usage = response.usage_metadata
    return {
        "prompt_tokens": getattr(usage, "prompt_token_count", None),
        "output_tokens": getattr(usage, "candidates_token_count", None),
        "thinking_tokens": getattr(usage, "thoughts_token_count", None),
    }


def finish_reason_name(response) -> str | None:
    if response.candidates and response.candidates[0].finish_reason:
        return response.candidates[0].finish_reason.name
    return None


def raw_text(response) -> str | None:
    try:
        return response.text
    except Exception:
        return None


def record(run: dict, hits: list[dict]) -> None:
    """Log the run, then print its short id on stderr. Never changes the result."""
    run_id = log_run_safely(run, hits)
    if run_id:
        print(f"audit: run {run_id[:8]}", file=sys.stderr)


def main() -> int:
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        print(USAGE, file=sys.stderr)
        return 1

    try:
        matrix, chunks = load_index()
    except FileNotFoundError:
        print("Index not found. Run ingest.py first.", file=sys.stderr)
        return 1

    client = make_client()
    started = time.perf_counter()
    run = {
        "question": question,
        "generation_model": MODEL,
        "top_k": TOP_K,
        "prompt_version": PROMPT_VERSION,
        **snapshot(load_meta()),
    }
    hits: list[dict] = []
    try:
        step = time.perf_counter()
        query_vector = embed_texts([question])[0]
        hits = top_k(query_vector, matrix, chunks, TOP_K)
        run["retrieval_ms"] = elapsed_ms(step)

        run["prompt"] = build_prompt(question, hits)
        step = time.perf_counter()
        response = client.models.generate_content(
            model=MODEL,
            contents=run["prompt"],
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=ResearchAnswer,
            ),
        )
        run["generation_ms"] = elapsed_ms(step)
    except errors.APIError as error:
        print(f"API error: {error}", file=sys.stderr)
        run.update(status="api_error", error_message=str(error), total_ms=elapsed_ms(started))
        record(run, hits)
        return 1

    run.update(
        raw_response=raw_text(response),
        finish_reason=finish_reason_name(response),
        **usage_counts(response),
    )
    answer = response.parsed
    if answer is None:
        reason = no_answer_reason(response)
        print(f"No usable answer ({reason}).", file=sys.stderr)
        run.update(status="no_answer", error_message=reason, total_ms=elapsed_ms(started))
        record(run, hits)
        return 1

    run.update(
        status="ok",
        answer_json=answer.model_dump_json(),
        answerable=answer.answerable,
        used_excerpts=answer.used_excerpts,
        total_ms=elapsed_ms(started),
    )
    print(format_answer(answer))
    record(run, hits)
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Run the full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: all tests pass.

- [ ] **Step 5: Live check: an answerable question**

Run: `.venv/bin/python -m answering.ask 'What makes an event "semi-merged"?' 2>audit_err.txt; echo "exit=$?"; grep "audit:" audit_err.txt; rm audit_err.txt`
Expected: five printed sections with no `answerable` or `used_excerpts` text, `exit=0`, and one line `audit: run xxxxxxxx`.

- [ ] **Step 6: Check the row**

Run:
```bash
.venv/bin/python - <<'EOF'
import sqlite3
c = sqlite3.connect("audit.db"); c.row_factory = sqlite3.Row
r = c.execute("SELECT status, answerable, used_excerpts, finish_reason, total_ms, prompt_tokens, chunk_size, overlap, prompt_version FROM runs").fetchone()
print(dict(r))
print([tuple(x) for x in c.execute("SELECT rank, paper, page, cited FROM retrieved_chunks ORDER BY rank")])
EOF
```
Expected: status `ok`, `answerable` 1, a non-empty `used_excerpts`, `finish_reason` `STOP`, chunk size 1000, overlap 200, `prompt_version` `2026-12-17-v1`, and 5 chunk rows whose `cited` flags match `used_excerpts`.

- [ ] **Step 7: Live check: an unanswerable question and an error path**

Run: `.venv/bin/python -m answering.ask "What observed limit does this analysis set for an A mass of 30 GeV?" 2>/dev/null | head -3`
Expected: the definition says the answer was not found.

Run: `GEMINI_API_KEY=bad .venv/bin/python -m answering.ask "x" 2>&1 | grep -E "API error|audit"; echo "exit=${PIPESTATUS[0]}"`
Expected: an `API error:` line and an `audit: run` line, `exit=1`. (If `PIPESTATUS` is not available in zsh, use `${pipestatus[1]}`.) The key on the command line overrides `.env`, because `load_dotenv` does not override existing environment variables.

- [ ] **Step 8: Remove the test database, then commit**

Run: `rm -f audit.db audit.db-wal audit.db-shm`

```bash
git add answering/ask.py tests/test_ask.py
git commit -m "feat: log every ask run to the audit database"
```

---

### Task 5: Log every evaluation

**Files:**
- Modify: `phase-2-rag-research-assistant/evaluation/evaluate.py`
- Test: `phase-2-rag-research-assistant/tests/test_evaluate.py` (append)

**Interfaces:**
- Consumes: `audit.log_eval_safely`, `audit.snapshot`, `answering.retrieve.load_meta`, `recall_at_k`, `mrr`.
- Produces: `evaluate.build_eval_log(scored: list[dict], ranks: list[int | None], meta: dict) -> tuple[dict, list[dict]]` returning `(summary, results)` in the shapes `log_eval` expects.

- [ ] **Step 1: Append the failing test** to `tests/test_evaluate.py`

```python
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
```

If the existing test file imports from `evaluate` instead of `evaluation.evaluate`, use the existing style.

- [ ] **Step 2: Run the test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_evaluate.py -q`
Expected: FAIL with an ImportError for `build_eval_log`.

- [ ] **Step 3: Edit `evaluation/evaluate.py`**

Add imports near the existing ones:

```python
from answering.retrieve import load_index, load_meta, top_k
from audit import log_eval_safely, snapshot
```
(replace the existing `from answering.retrieve import load_index, top_k` line). Add above `main`:

```python
def build_eval_log(scored: list[dict], ranks: list[int | None], meta: dict) -> tuple[dict, list[dict]]:
    """Shape one evaluation for the audit log."""
    summary = {
        **snapshot(meta),
        "n_questions": len(scored),
        "recall_at_1": recall_at_k(ranks, 1),
        "recall_at_3": recall_at_k(ranks, 3),
        "recall_at_5": recall_at_k(ranks, 5),
        "recall_at_10": recall_at_k(ranks, 10),
        "mrr": mrr(ranks),
    }
    results = [
        {"question_id": q["id"], "question_type": q["type"], "rank": r}
        for q, r in zip(scored, ranks)
    ]
    return summary, results
```
At the end of `main`, replace the last two lines (`print("\n".join(misses) or "  none")` and `return 0`) with:

```python
    print("\n".join(misses) or "  none")

    summary, results = build_eval_log(scored, all_ranks, load_meta())
    eval_id = log_eval_safely(summary, results)
    if eval_id:
        print(f"audit: eval {eval_id[:8]}", file=sys.stderr)
    return 0
```

- [ ] **Step 4: Run the full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: all tests pass.

- [ ] **Step 5: Run the real evaluation and check the log**

Run: `.venv/bin/python -m evaluation.evaluate 2>audit_err.txt | sed -n 1,5p; grep "audit:" audit_err.txt; rm audit_err.txt`
Expected: the same table as before (`ALL 46 0.33 0.52 0.59 0.70 0.44`) and one `audit: eval xxxxxxxx` line.

Run: `.venv/bin/python -c "import sqlite3; c = sqlite3.connect('audit.db'); print(c.execute('SELECT n_questions, chunk_size, overlap, recall_at_5, mrr FROM eval_runs').fetchall(), c.execute('SELECT COUNT(*) FROM eval_results').fetchone())"`
Expected: `[(46, 1000, 200, 0.59..., 0.44...)] (46,)`.

- [ ] **Step 6: Remove the test database, then commit**

Run: `rm -f audit.db audit.db-wal audit.db-shm`

```bash
git add evaluation/evaluate.py tests/test_evaluate.py
git commit -m "feat: log every retrieval evaluation to the audit database"
```

---

### Task 6: Report command

**Files:**
- Create: `phase-2-rag-research-assistant/audit/report.py`, `phase-2-rag-research-assistant/audit/queries/1_runs_by_status.sql`, `2_not_answerable_rate.sql`, `3_latency_and_tokens.sql`, `4_top_chunk_cited.sql`, `5_recent_evaluations.sql`, `6_recall_by_settings.sql`
- Test: `phase-2-rag-research-assistant/tests/test_audit.py` (append)

**Interfaces:**
- Consumes: `audit.db.connect`, `audit.db.DEFAULT_PATH`.
- Produces: `report.QUERIES_DIR: Path`, `report.run_report(path=DEFAULT_PATH) -> str` (one titled block per query file, in file-name order; the title is the file name without the number prefix and extension, underscores replaced by spaces), `report.main() -> int` (prints the report; if the database file does not exist prints `No audit log yet. Run python -m answering.ask first.` to stderr and returns 1).

- [ ] **Step 1: Write the query files**

`audit/queries/1_runs_by_status.sql`:
```sql
SELECT status, COUNT(*) AS runs
FROM runs
GROUP BY status
ORDER BY runs DESC;
```

`audit/queries/2_not_answerable_rate.sql`:
```sql
SELECT COUNT(*) AS ok_runs,
       SUM(CASE WHEN answerable = 0 THEN 1 ELSE 0 END) AS not_answerable,
       ROUND(100.0 * SUM(CASE WHEN answerable = 0 THEN 1 ELSE 0 END) / COUNT(*), 1) AS pct_not_answerable
FROM runs
WHERE status = 'ok';
```

`audit/queries/3_latency_and_tokens.sql`:
```sql
SELECT ROUND(AVG(total_ms)) AS avg_total_ms,
       ROUND(AVG(retrieval_ms)) AS avg_retrieval_ms,
       ROUND(AVG(generation_ms)) AS avg_generation_ms,
       ROUND(AVG(prompt_tokens)) AS avg_prompt_tokens,
       ROUND(AVG(output_tokens)) AS avg_output_tokens
FROM runs
WHERE status = 'ok';
```

`audit/queries/4_top_chunk_cited.sql`:
```sql
SELECT COUNT(*) AS answerable_runs,
       SUM(c.cited) AS rank1_cited,
       ROUND(100.0 * SUM(c.cited) / COUNT(*), 1) AS pct_rank1_cited
FROM retrieved_chunks AS c
JOIN runs AS r ON r.run_id = c.run_id
WHERE c.rank = 1 AND r.status = 'ok' AND r.answerable = 1;
```

`audit/queries/5_recent_evaluations.sql`:
```sql
SELECT substr(created_at, 1, 16) AS when_utc,
       chunk_size, overlap, n_questions,
       ROUND(recall_at_1, 2) AS r1, ROUND(recall_at_3, 2) AS r3,
       ROUND(recall_at_5, 2) AS r5, ROUND(recall_at_10, 2) AS r10,
       ROUND(mrr, 2) AS mrr
FROM eval_runs
ORDER BY created_at DESC
LIMIT 10;
```

`audit/queries/6_recall_by_settings.sql`:
```sql
SELECT chunk_size, overlap, COUNT(*) AS evaluations,
       ROUND(AVG(recall_at_5), 2) AS avg_recall_at_5,
       ROUND(AVG(mrr), 2) AS avg_mrr
FROM eval_runs
GROUP BY chunk_size, overlap
ORDER BY chunk_size, overlap;
```

- [ ] **Step 2: Append the failing tests** to `tests/test_audit.py`

```python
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
    assert len(list(QUERIES_DIR.glob("*.sql"))) == 6
    for title in ("runs by status", "not answerable rate", "latency and tokens",
                  "top chunk cited", "recent evaluations", "recall by settings"):
        assert title in text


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
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_audit.py -q`
Expected: collection ERROR, `No module named 'audit.report'`.

- [ ] **Step 4: Write `audit/report.py`**

```python
"""Print ready-made summaries of the audit log: python -m audit.report"""

import sqlite3
import sys
from pathlib import Path

from audit.db import DEFAULT_PATH, connect

QUERIES_DIR = Path(__file__).parent / "queries"


def _title(query_file: Path) -> str:
    return query_file.stem.split("_", 1)[1].replace("_", " ")


def _format_table(cursor: sqlite3.Cursor) -> str:
    headers = [d[0] for d in cursor.description]
    rows = [["" if v is None else str(v) for v in row] for row in cursor.fetchall()]
    if not rows:
        return "  (no rows)"
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    lines = ["  " + "  ".join(h.ljust(w) for h, w in zip(headers, widths))]
    lines += ["  " + "  ".join(c.ljust(w) for c, w in zip(row, widths)) for row in rows]
    return "\n".join(lines)


def run_report(path: Path | str = DEFAULT_PATH) -> str:
    conn = connect(path)
    try:
        blocks = []
        for query_file in sorted(QUERIES_DIR.glob("*.sql")):
            cursor = conn.execute(query_file.read_text())
            blocks.append(f"{_title(query_file).upper()}\n{_format_table(cursor)}")
    finally:
        conn.close()
    return "\n\n".join(blocks)


def main() -> int:
    if not Path(DEFAULT_PATH).exists():
        print("No audit log yet. Run python -m answering.ask first.", file=sys.stderr)
        return 1
    print(run_report(DEFAULT_PATH))
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 5: Run the full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: all tests pass.

- [ ] **Step 6: Try the real command**

Run: `.venv/bin/python -m audit.report; echo "exit=$?"`
Expected: with no `audit.db` yet, `No audit log yet. Run python -m answering.ask first.` and `exit=1`. Then run `.venv/bin/python -m evaluation.evaluate >/dev/null 2>&1`, then `.venv/bin/python -m audit.report`: six titled blocks, the recent-evaluations block showing one row with chunk size 1000, overlap 200 and r5 0.59. Remove `audit.db*` afterwards.

- [ ] **Step 7: Commit**

```bash
git add audit/report.py audit/queries tests/test_audit.py
git commit -m "feat: add audit report command with ready-made queries"
```

---

### Task 7: Docs and final check

**Files:**
- Create: `phase-2-rag-research-assistant/audit/README.md`
- Modify: `phase-2-rag-research-assistant/README.md` (layout and commands), `phase-2-rag-research-assistant/tests/README.md` (new test files)

- [ ] **Step 1: Write `audit/README.md`**

```markdown
# audit/

A local SQLite log of what happened on every `ask` run and every retrieval evaluation. It answers: "what exactly happened on that run, and why?"

The database is `audit.db` in the Phase 2 folder. Git ignores it, because it holds your questions and the full prompts.

## Use it

From the Phase 2 folder:

    python -m answering.ask "your question"    # prints the answer, then: audit: run 3f2a91c0
    python -m evaluation.evaluate              # prints the table, then: audit: eval 7b10c4de
    python -m audit.report                     # ready-made summaries

For your own questions, open `audit.db` in a SQLite viewer (the VS Code extension "SQLite Viewer", or DB Browser for SQLite). The report's SQL is in `audit/queries/`, one file per summary. Copy one and change it.

## Tables

| Table | One row per | Holds |
|---|---|---|
| `runs` | `ask` run | Question, full prompt, raw response, parsed answer, status, finish reason, timings, token counts, hidden fields (`answerable`, `used_excerpts`), and a snapshot of the settings in force |
| `retrieved_chunks` | chunk shown to the model | Rank, paper, page, similarity score, a hash of the chunk text, and `cited` (the model used it) |
| `eval_runs` | evaluation | Settings snapshot, number of questions, recall at 1, 3, 5 and 10, MRR |
| `eval_results` | question in an evaluation | Question id, type, and the rank of the first right chunk (empty on a miss) |

`status` is `ok`, `no_answer` (the API returned nothing usable) or `api_error`.

## Rules the log follows

- **Append-only.** Triggers block UPDATE and DELETE, so the log only grows. To start over, delete `audit.db`.
- **Settings snapshot on every row.** Models, chunk size, overlap, `top_k` and `PROMPT_VERSION` are stored with each run, so old rows stay interpretable. Bump `PROMPT_VERSION` in `answering/ask.py` whenever you change the prompt.
- **Logging never breaks the answer.** If a write fails, you see `audit: not logged (...)` and the answer still prints.
- **Parameterized SQL.** Values always go through `?` placeholders.
- **No secrets.** The API key is never stored.

## Files

| File | Job |
|---|---|
| `db.py` | Opens the database, creates tables, turns on WAL and foreign keys, sets the schema version, adds the append-only triggers |
| `record.py` | `log_run`, `log_eval`, the `_safely` wrappers, and `snapshot` |
| `report.py` | `python -m audit.report` |
| `queries/` | The report's SQL |
```

- [ ] **Step 2: Update the Phase 2 `README.md`**

In the "Layout" block add the line `    audit/        db.py, record.py, report.py, queries/ (the SQLite audit log)` after the `evaluation/` line. After the `python -m evaluation.evaluate` line in "Run it", add `    python -m audit.report                  # summaries of past runs`. Add a sentence under the Layout block: `Every ask and evaluate run is logged to audit.db (git ignores it). See audit/README.md.`

- [ ] **Step 3: Update `tests/README.md`**

Add three rows to its files table: `test_audit.py` (database setup, append-only triggers, foreign keys, recording functions, safe wrappers, report queries; uses a temporary database), `test_ask.py` (prompt building, hidden audit fields not printed, usage and finish-reason helpers), `test_ingest.py` (index metadata). Update the "All N should pass" count to the real number from `python -m pytest -q`.

- [ ] **Step 4: Checks**

Run: `grep -rnE "TBD|TODO|implement later" audit/README.md README.md tests/README.md; echo "grep-exit=$?"`
Expected: no matches, `grep-exit=1`.

Run (from the repo root): `git ls-files | grep -E "\.db$|\.db-wal$|\.env$|\.pdf$"; git grep -nE "AQ\.[A-Za-z0-9]{20,}"; echo "done"`
Expected: no output before `done`.

Run: `cd phase-2-rag-research-assistant && .venv/bin/python -m pytest -q`
Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add audit/README.md README.md tests/README.md
git commit -m "docs: add audit README and update Phase 2 docs"
```

- [ ] **Step 6: Push (ask the user first)**

The repo is public. Ask for an explicit yes, then run: `git push origin main`
Expected: all local commits appear on `origin/main`.
