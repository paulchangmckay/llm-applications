"""The local tools the model can call, with the schema Gemini sees for each."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from agent.limits import Budget, fetch_pdf, pdf_url, validate_arxiv_id
from answering.retrieve import INDEX_DIR, load_index, top_k
from pipeline.embed import embed_texts
from pipeline.ingest import PAPERS_DIR, build_index

SEARCH_K = 5


@dataclass
class Context:
    """What the tools share during one run."""

    papers_dir: Path = PAPERS_DIR
    index_dir: Path = INDEX_DIR
    budget: Budget = field(default_factory=Budget)
    fetch: Callable[[str], bytes] = fetch_pdf


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict
    func: Callable
    gated: bool = False  # asks the user first unless --auto


def download_paper(ctx: Context, arxiv_id: str) -> str:
    arxiv_id = validate_arxiv_id(arxiv_id)
    target = ctx.papers_dir / f"{arxiv_id}.pdf"
    if target.exists():
        return f"{arxiv_id} is already in the library."
    ctx.budget.use_download()
    data = ctx.fetch(pdf_url(arxiv_id))
    ctx.papers_dir.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return f"Downloaded {arxiv_id} ({len(data) // 1024} KB). Call index_library to make it searchable."


def index_library(ctx: Context) -> str:
    summary = build_index(ctx.papers_dir, ctx.index_dir)
    counts = ", ".join(f"{paper}: {n} chunks" for paper, n in summary["papers"].items())
    return f"Indexed {summary['n_chunks']} chunks. {counts}"


def search_library(ctx: Context, query: str) -> str:
    try:
        matrix, chunks = load_index(ctx.index_dir)
    except FileNotFoundError:
        return "The library has no index yet. Download papers, then call index_library."
    hits = top_k(embed_texts([query])[0], matrix, chunks, SEARCH_K)
    return "\n\n".join(
        f"[{i}] (paper {h['paper']}, page {h['page']}, score {h['score']:.2f})\n{h['text']}"
        for i, h in enumerate(hits, start=1)
    )


def list_library(ctx: Context) -> str:
    papers = sorted(p.stem for p in ctx.papers_dir.glob("*.pdf")) if ctx.papers_dir.exists() else []
    indexed = (ctx.index_dir / "chunks.json").exists()
    return json.dumps({"papers": papers, "index_built": indexed})


def _schema(**properties) -> dict:
    return {
        "type": "object",
        "properties": {k: {"type": "string", "description": v} for k, v in properties.items()},
        "required": list(properties),
    }


LOCAL_TOOLS: dict[str, ToolSpec] = {
    spec.name: spec
    for spec in [
        ToolSpec(
            "download_paper",
            "Download one arXiv paper's PDF into the local library. Use an id from a paper search.",
            _schema(arxiv_id="The arXiv id, like 2401.01234"),
            download_paper, gated=True,
        ),
        ToolSpec(
            "index_library",
            "Extract, chunk and embed every PDF in the library so search_library can find them. "
            "Run it after downloading new papers.",
            {"type": "object", "properties": {}},
            index_library, gated=True,
        ),
        ToolSpec(
            "search_library",
            "Semantic search over the indexed library. Returns the 5 best excerpts with paper id and page.",
            _schema(query="A standalone question or topic to search for"),
            search_library,
        ),
        ToolSpec(
            "list_library",
            "List the papers downloaded so far and whether the index is built.",
            {"type": "object", "properties": {}},
            list_library,
        ),
    ]
}
