import json

import numpy as np
import pytest

from agent import tools
from agent.limits import Budget, LimitError
from agent.tools import Context


def make_ctx(tmp_path, fetch=lambda url: b"%PDF-fake", max_downloads=3):
    return Context(papers_dir=tmp_path / "papers", index_dir=tmp_path / "index",
                   budget=Budget(max_downloads), fetch=fetch)


def test_download_saves_the_pdf_and_counts_against_the_budget(tmp_path):
    ctx = make_ctx(tmp_path)
    msg = tools.download_paper(ctx, "2401.01234")
    assert (ctx.papers_dir / "2401.01234.pdf").read_bytes() == b"%PDF-fake"
    assert "Downloaded" in msg and ctx.budget.downloads == 1


def test_downloading_the_same_paper_twice_costs_nothing(tmp_path):
    ctx = make_ctx(tmp_path)
    tools.download_paper(ctx, "2401.01234")
    assert "already" in tools.download_paper(ctx, "2401.01234")
    assert ctx.budget.downloads == 1


def test_bad_id_never_reaches_the_network(tmp_path):
    calls = []
    ctx = make_ctx(tmp_path, fetch=lambda url: calls.append(url) or b"%PDF")
    with pytest.raises(LimitError):
        tools.download_paper(ctx, "../../etc/passwd")
    assert calls == []


def test_download_limit_is_enforced(tmp_path):
    ctx = make_ctx(tmp_path, max_downloads=1)
    tools.download_paper(ctx, "2401.00001")
    with pytest.raises(LimitError):
        tools.download_paper(ctx, "2401.00002")


def test_search_without_an_index_explains_what_to_do(tmp_path):
    assert "index_library" in tools.search_library(make_ctx(tmp_path), "anything")


def test_search_returns_numbered_excerpts_with_paper_and_page(tmp_path, monkeypatch):
    ctx = make_ctx(tmp_path)
    ctx.index_dir.mkdir()
    np.save(ctx.index_dir / "vectors.npy", np.array([[1.0, 0.0], [0.0, 1.0]]))
    (ctx.index_dir / "chunks.json").write_text(json.dumps([
        {"paper": "2401.00001", "page": 3, "text": "alpha text"},
        {"paper": "2401.00002", "page": 5, "text": "beta text"},
    ]))
    monkeypatch.setattr(tools, "embed_texts", lambda texts: np.array([[1.0, 0.0]]))
    out = tools.search_library(ctx, "q")
    assert out.startswith("[1] (paper 2401.00001, page 3") and "alpha text" in out


def test_list_library(tmp_path):
    ctx = make_ctx(tmp_path)
    assert json.loads(tools.list_library(ctx)) == {"papers": [], "index_built": False}
    tools.download_paper(ctx, "2401.01234")
    assert json.loads(tools.list_library(ctx))["papers"] == ["2401.01234"]


def test_downloads_and_indexing_are_gated_but_search_is_not():
    gated = {name for name, spec in tools.LOCAL_TOOLS.items() if spec.gated}
    assert gated == {"download_paper", "index_library"}
