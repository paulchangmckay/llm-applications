"""Long-term memory: user preferences in memory.db.

Unlike audit.db, this table is mutable. A preference can change or be deleted.
"""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_PATH = Path(__file__).parent.parent / "memory.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS preferences (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    source TEXT NOT NULL CHECK (source IN ('inferred', 'user_said')),
    updated_at TEXT NOT NULL
);
"""


def connect(path: Path | str = DEFAULT_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def _clean(text: str) -> str:
    return " ".join(text.split()).lower() if text else ""


def set_pref(key: str, value: str, source: str = "inferred", path: Path | str = DEFAULT_PATH) -> None:
    """Save a preference. Setting the same key again replaces its value."""
    key, value = _clean(key), " ".join(value.split())
    if not key or not value:
        raise ValueError("a preference needs a key and a value")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    conn = connect(path)
    try:
        with conn:
            conn.execute(
                "INSERT INTO preferences (key, value, source, updated_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, "
                "source=excluded.source, updated_at=excluded.updated_at",
                (key, value, source, now),
            )
    finally:
        conn.close()


def delete_pref(key: str, path: Path | str = DEFAULT_PATH) -> bool:
    """Remove a preference. Returns False if it was not there."""
    conn = connect(path)
    try:
        with conn:
            cursor = conn.execute("DELETE FROM preferences WHERE key = ?", (_clean(key),))
        return cursor.rowcount > 0
    finally:
        conn.close()


def all_prefs(path: Path | str = DEFAULT_PATH) -> dict[str, str]:
    conn = connect(path)
    try:
        rows = conn.execute("SELECT key, value FROM preferences ORDER BY key").fetchall()
        return {row["key"]: row["value"] for row in rows}
    finally:
        conn.close()
