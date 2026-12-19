from pathlib import Path

import pytest

from audit.db import connect
from audit.record import log_run
from pipeline.extract import paper_id


def test_paper_id_handles_library_file_names():
    assert paper_id(Path("2401.01234.pdf")) == "2401.01234"
    assert paper_id(Path("2401.01234v3.pdf")) == "2401.01234"
    assert paper_id(Path("2601.00183v2_cms-higgs.pdf")) == "2601.00183"


def call(step, seq, tool, status="ok"):
    return {"step": step, "seq": seq, "tool": tool, "arguments": "{}", "status": status,
            "result_preview": "r", "duration_ms": 5}


def test_tool_calls_are_stored_with_their_run(tmp_path):
    db = tmp_path / "a.db"
    run_id = log_run({"question": "q", "status": "ok"}, [], path=db,
                     tool_calls=[call(1, 0, "hf_fs"), call(2, 0, "download_paper", "denied")])
    conn = connect(db)
    rows = conn.execute("SELECT tool, status FROM tool_calls WHERE run_id=? ORDER BY step", (run_id,)).fetchall()
    assert [tuple(r) for r in rows] == [("hf_fs", "ok"), ("download_paper", "denied")]


def test_tool_calls_are_append_only(tmp_path):
    db = tmp_path / "a.db"
    log_run({"question": "q", "status": "ok"}, [], path=db, tool_calls=[call(1, 0, "hf_fs")])
    conn = connect(db)
    with pytest.raises(Exception, match="append-only"):
        conn.execute("DELETE FROM tool_calls")


def test_a_bad_status_is_rejected(tmp_path):
    with pytest.raises(Exception):
        log_run({"question": "q", "status": "ok"}, [], path=tmp_path / "a.db",
                tool_calls=[call(1, 0, "x", status="weird")])
