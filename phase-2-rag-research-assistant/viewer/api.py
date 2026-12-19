"""Read-only JSON API over audit.db, for the React viewer.

Run from the Phase 2 folder:  python -m viewer.api
It listens on 127.0.0.1 only, because the database holds your prompts.
"""

import json
import sqlite3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from audit.db import DEFAULT_PATH

HOST, PORT = "127.0.0.1", 8000
RUN_LIST_COLUMNS = (
    "run_id, created_at, status, question, answerable, total_ms, "
    "prompt_tokens, output_tokens, generation_model"
)


def open_readonly(path: Path | str) -> sqlite3.Connection:
    """Open the database so that no write is possible."""
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def rows(conn, sql, params=()):
    return [dict(r) for r in conn.execute(sql, params)]


def list_runs(conn, status=None, q=None):
    sql = f"SELECT {RUN_LIST_COLUMNS} FROM runs WHERE 1=1"
    params = []
    if status:
        sql += " AND status = ?"
        params.append(status)
    if q:
        sql += " AND question LIKE ?"
        params.append(f"%{q}%")
    return rows(conn, sql + " ORDER BY created_at DESC LIMIT 500", params)


def get_run(conn, run_id):
    run = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    if run is None:
        return None
    run = dict(run)
    run["chunks"] = rows(
        conn, "SELECT * FROM retrieved_chunks WHERE run_id = ? ORDER BY rank", (run_id,)
    )
    return run


def list_evals(conn):
    return rows(conn, "SELECT * FROM eval_runs ORDER BY created_at DESC")


def get_eval(conn, eval_id):
    ev = conn.execute("SELECT * FROM eval_runs WHERE eval_id = ?", (eval_id,)).fetchone()
    if ev is None:
        return None
    ev = dict(ev)
    ev["results"] = rows(
        conn,
        "SELECT * FROM eval_results WHERE eval_id = ? ORDER BY question_id",
        (eval_id,),
    )
    return ev


def summary(conn):
    by_status = {
        r["status"]: r["n"]
        for r in conn.execute("SELECT status, COUNT(*) AS n FROM runs GROUP BY status")
    }
    avg_ms, = conn.execute("SELECT AVG(total_ms) FROM runs").fetchone()
    tokens, = conn.execute(
        "SELECT COALESCE(SUM(prompt_tokens), 0) + COALESCE(SUM(output_tokens), 0) FROM runs"
    ).fetchone()
    return {
        "runs": sum(by_status.values()),
        "by_status": by_status,
        "avg_total_ms": None if avg_ms is None else round(avg_ms),
        "total_tokens": tokens,
    }


def route(db_path, url):
    """Return (http_status, json_body) for a GET url."""
    if not Path(db_path).exists():
        return 503, {"error": "No audit log yet. Run python -m answering.ask first."}
    parsed = urlparse(url)
    parts = [p for p in parsed.path.split("/") if p]
    query = {k: v[0] for k, v in parse_qs(parsed.query).items()}
    if parts[:1] != ["api"]:
        return 404, {"error": "not found"}
    conn = open_readonly(db_path)
    try:
        if parts == ["api", "summary"]:
            return 200, summary(conn)
        if parts == ["api", "runs"]:
            return 200, list_runs(conn, query.get("status"), query.get("q"))
        if parts == ["api", "evals"]:
            return 200, list_evals(conn)
        if len(parts) == 3 and parts[1] == "runs":
            body = get_run(conn, parts[2])
        elif len(parts) == 3 and parts[1] == "evals":
            body = get_eval(conn, parts[2])
        else:
            return 404, {"error": "not found"}
        return (404, {"error": "not found"}) if body is None else (200, body)
    finally:
        conn.close()


class Handler(BaseHTTPRequestHandler):
    db_path = DEFAULT_PATH

    def do_GET(self):
        status, body = route(self.db_path, self.path)
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def main():
    print(f"Audit API on http://{HOST}:{PORT}  (read-only, Ctrl+C to stop)")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
