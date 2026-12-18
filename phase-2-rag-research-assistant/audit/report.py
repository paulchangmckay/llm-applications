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
