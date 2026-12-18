# Phase 2 Audit Log — Design

Date: 2026-12-17
Tier: 0 (prototype). No real customer data, one developer. Security floor only: no secrets in code, no injection, nothing sensitive committed.

## Goal

Add an audit log to the Phase 2 RAG research assistant. A local SQLite database records the non-user-facing details of every `ask` run and every retrieval evaluation. It answers: "what exactly happened on that run, and why?"

**Concepts taught:** observability for LLM apps, what to log and why, append-only audit trails, settings snapshots for reproducibility, and tracking evaluation experiments over time.

## Decisions

| Topic | Decision |
|---|---|
| Location | New package `phase-2-rag-research-assistant/audit/`, called from `ask.py` and `evaluate.py` through one function each |
| Database | SQLite through the standard-library `sqlite3`. File: `audit.db` in the Phase 2 folder. Gitignored (`*.db`, `*.db-wal`, `*.db-shm`). |
| First version scope | Adds two hidden schema fields (`answerable`, `used_excerpts`) and logs them |
| Evaluation logging | Yes: `eval_runs` and `eval_results` tables |
| Viewing | `python -m audit.report` prints ready-made summaries from `.sql` files. A SQLite viewer is the tool for free-form queries. |
| Stored text | Full prompt and raw response are stored. Local and gitignored. |
| Existing code | Phase 1 is untouched. Phase 2 retrieval, chunking and embedding logic are unchanged. |

## Layout

```
phase-2-rag-research-assistant/
├── audit/
│   ├── __init__.py
│   ├── db.py          # connect(), create tables, pragmas, schema version
│   ├── record.py      # log_run(...), log_eval(...)
│   ├── report.py      # python -m audit.report
│   ├── queries/       # one .sql file per report summary
│   └── README.md
├── audit.db           # generated, gitignored
└── tests/test_audit.py
```

## Tables

All rows are append-only. Timestamps are UTC ISO-8601 text. All SQL uses `?` placeholders.

**`runs`** (one row per `ask` run):
- `run_id` (UUID text, primary key), `created_at`
- `status`: `ok`, `no_answer`, or `api_error`
- `error_message`
- `question`, `prompt`, `raw_response`, `answer_json` (the parsed answer with all fields, so `sources` stays recoverable)
- `finish_reason` (the enum name, for example `STOP`)
- `answerable` (0 or 1, empty on failure), `used_excerpts` (JSON list of excerpt numbers)
- `retrieval_ms`, `generation_ms`, `total_ms`
- `prompt_tokens`, `output_tokens`, `thinking_tokens` (any of these can be empty: the model returns no thinking-token count)
- settings snapshot: `generation_model`, `embedding_model`, `chunk_size`, `overlap`, `top_k`, `index_built_at`, `prompt_version`

**`retrieved_chunks`** (one row per chunk shown to the model): `run_id` (foreign key), `rank` (1 to `top_k`), `paper`, `page`, `score`, `chunk_hash` (hash of the chunk text), `cited` (0 or 1). Primary key `(run_id, rank)`.

**`eval_runs`** (one row per `evaluate` run): `eval_id` (UUID), `created_at`, `embedding_model`, `chunk_size`, `overlap`, `index_built_at`, `n_questions`, `recall_at_1`, `recall_at_3`, `recall_at_5`, `recall_at_10`, `mrr`.

**`eval_results`** (one row per question per evaluation): `eval_id` (foreign key), `question_id`, `question_type`, `rank` (empty on a miss). Primary key `(eval_id, question_id)`.

## Database setup (`db.py`)

- `connect(path=DEFAULT_PATH)` opens the database, runs `PRAGMA journal_mode=WAL` and `PRAGMA foreign_keys=ON`, and creates any missing tables.
- Schema version is stored with `PRAGMA user_version` (starts at 1).
- Default path is `audit.db` in the Phase 2 folder, anchored to the package location, so every command writes to the same file whichever directory it runs from. Tests pass a temporary path.

## Flow in `ask.py`

1. Embed the question and retrieve the top 5 chunks. Time this as `retrieval_ms`.
2. Build the prompt and call Gemini. Time this as `generation_ms`.
3. Read the parsed answer, the finish reason and `usage_metadata`.
4. Call `audit.log_run(...)` with everything above, inside a `try/except`. On any logging error, print one warning line to stderr. Never change the answer or the exit code because of logging.
5. Print the answer as before. The hidden fields are not printed.
6. Print one line to stderr after the answer: `audit: run <first 8 characters of run_id>`. If logging failed, print the warning instead.

Failures also create a row: an API error gives status `api_error` with the error text, and a response with no usable answer gives status `no_answer`.

`PROMPT_VERSION` is a constant in `ask.py`. Bump it whenever the system instruction or prompt text changes.

## Schema change (`answering/schema.py`)

Two fields are added at the end of `ResearchAnswer`:
- `answerable: bool`: true if the excerpts contain enough to answer.
- `used_excerpts: list[int]`: the numbers (1 to 5) of the excerpts the answer relied on. Empty if none.

`format_answer` does not print them. `cited` in `retrieved_chunks` is 1 when the chunk's rank is in `used_excerpts`. Numbers outside 1 to `top_k` are ignored for `cited`; the raw list is still stored in `runs.used_excerpts`.

## Index metadata (`pipeline/ingest.py`)

After saving the index, ingest writes `index/meta.json`: chunk size, overlap, embedding model name, build time (UTC) and chunk count. `ask.py` and `evaluate.py` read it for the settings snapshot. If it is missing (an older index), the snapshot fields are empty and a warning is not required.

## Flow in `evaluate.py`

After scoring, call `audit.log_eval(...)` with the settings snapshot, the recall and MRR values, and the per-question ranks. Same rule: a logging error prints a warning and never changes the evaluation output.

## Report (`audit/report.py`)

`python -m audit.report` prints, from `audit/queries/*.sql`:
1. Runs by status.
2. The share of runs where `answerable` is 0.
3. Average latency and tokens.
4. How often the rank-1 chunk is cited.
5. The last 10 evaluation runs.
6. Recall at 5 grouped by chunk size and overlap.

If the database does not exist, it prints "No audit log yet. Run python -m answering.ask first." and exits 1.

## Errors

- Logging failures: one-line warning to stderr, no change to the user's result.
- Report with no database: message above, exit 1.

## Tests (`tests/test_audit.py`)

Uses a temporary database file. No network, no model.
- Connecting creates all four tables, sets WAL, foreign keys and `user_version`.
- `log_run` writes one `runs` row and the right number of `retrieved_chunks` rows, with correct `cited` flags.
- A failed run (API error) writes a row with status and error message.
- `log_eval` writes one `eval_runs` row and one `eval_results` row per question.
- Rows cannot reference a missing run (foreign key check).
- Each report query runs against a seeded database and returns the expected numbers.

## Repo hygiene (public repo)

- `*.db`, `*.db-wal` and `*.db-shm` are gitignored. Questions and full prompts live only on this machine.
- No API key is logged. `.env` is never read by the audit package.
- No absolute user paths in tracked files.

## Side effect

Adding two schema fields changes the model's answers slightly. The retrieval baseline (R@5 0.59) does not change, because evaluation uses no generation.

## Verified during grilling

- SQLite 3.53.4 on this machine: `journal_mode=WAL`, `foreign_keys=ON` and `user_version` all work.
- Live check: a schema with `answerable` and `used_excerpts` returns sensible values. An answerable question gave `True` and `[1, 2]`; the unanswerable 30 GeV question gave `False` and `[]`.
- `usage_metadata.thoughts_token_count` is empty for this model; `finish_reason` is an enum.

## Out of scope

Deleting or archiving old rows, dashboards, exports, logging from `ingest.py` runs (only `meta.json`), logging from Phase 1, concurrent writers.
