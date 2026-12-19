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
    "session_id", "rewritten_query",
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


def log_run(run: dict, hits: list[dict], path: Path | str = DEFAULT_PATH,
            tool_calls: list[dict] | None = None) -> str:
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
            for call in tool_calls or []:
                conn.execute(
                    "INSERT INTO tool_calls "
                    "(run_id, step, seq, tool, arguments, status, result_preview, duration_ms) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (run_id, call["step"], call["seq"], call["tool"], call["arguments"],
                     call["status"], call["result_preview"], call["duration_ms"]),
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


def log_run_safely(run: dict, hits: list[dict], path: Path | str = DEFAULT_PATH,
                   tool_calls: list[dict] | None = None) -> str | None:
    """Log a run. A logging failure warns on stderr and never raises."""
    try:
        return log_run(run, hits, path=path, tool_calls=tool_calls)
    except Exception as error:
        print(f"audit: not logged ({error})", file=sys.stderr)
        return None


def log_eval_safely(summary: dict, results: list[dict], path: Path | str = DEFAULT_PATH) -> str | None:
    try:
        return log_eval(summary, results, path=path)
    except Exception as error:
        print(f"audit: not logged ({error})", file=sys.stderr)
        return None
