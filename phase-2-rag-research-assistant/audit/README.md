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
