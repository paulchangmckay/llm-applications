# Phase 2 RAG Research Assistant Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend the Phase 1 research assistant so it answers from 4 research-paper PDFs: extract, chunk, embed, retrieve, generate. Measure retrieval with recall@k and MRR.

**Architecture:** An ingest script builds a local index (NumPy vectors plus JSON chunk metadata). `ask.py` embeds the question, ranks chunks by hand-written cosine similarity, and passes the top chunks to Gemini with the structured schema. `evaluate.py` scores retrieval over the user's question set.

**Tech Stack:** Python 3.14, `google-genai` (generation only), `sentence-transformers` (local embeddings), `pydantic`, `python-dotenv`, `pymupdf`, `numpy`, `pytest`.

Spec: `docs/superpowers/specs/2026-12-16-phase-2-rag-research-assistant-design.md`

## Global Constraints

- Tier 0 (prototype): security floor only. No keys, no absolute user paths in tracked files.
- Work only in `phase-2-rag-research-assistant/` (all paths below are relative to the repo root `~/Desktop/LLM_Applications`). Do not modify `phase-1-research-assistant/`.
- Raw `google-genai` SDK. No frameworks, no vector database.
- Generation model: `gemini-3.5-flash-lite` (Gemini API). Embedding model: `sentence-transformers/all-MiniLM-L6-v2`, run locally (384-dim, 256-token input limit, already in the Hugging Face cache). Reason: the Gemini free tier allows only 1,000 embedded texts per day per model, 100 per minute and 30,000 tokens per minute (verified: it blocked ingest). The Gemini embedding code stays as `embed_gemini.py` for a later comparison.
- PDF library: `pymupdf` (imported as `fitz`).
- Chunk defaults: 1,000 characters, 200 overlap. Each page is chunked separately. No cleaning of reference lists.
- Page numbers are PDF page indexes, counting from 1.
- Similarity: cosine, written by hand in NumPy.
- Module names `chunking.py` and `evaluate.py` replace the spec's `chunk.py` and `eval.py`. Reason: `chunk` is a removed stdlib module name, and `eval` is a Python builtin.
- `papers/`, `index/`, `.env`, `.venv/` and `*.pdf` stay gitignored. `rag_eval_questions.md` is tracked.
- Errors exit 1 with a one-line message: missing index ("run ingest.py first"), no PDFs, missing key, empty question, API error, no usable answer.
- Out of scope: conversation memory, reranking, hybrid search, Chroma, UI, LLM-judge.

## File Structure

| File | Responsibility |
|---|---|
| `client.py` | `make_client()`: load `.env`, return a Gemini client |
| `extract.py` | PDF to `(page, text)` list; paper id from file name |
| `chunking.py` | Text to overlapping chunks; pages to chunk dicts |
| `embed.py` | Texts to a NumPy matrix, local sentence-transformers model |
| `embed_gemini.py` | Same job through the Gemini API, batched and paced for the free tier (kept for comparison) |
| `retrieve.py` | Load the index; cosine scores; top-k |
| `ingest.py` | Build `index/` from `papers/` |
| `schema.py` | `ResearchAnswer` (Phase 1 fields plus `sources`) |
| `ask.py` | Question to retrieval to structured answer |
| `evaluate.py` | Parse the question set; recall@k and MRR |
| `tests/` | Tests for the pure functions |
| `README.md`, `NOTES.md` | Concepts and learning log |

---

### Task 1: Scaffold

**Files:**
- Create: `phase-2-rag-research-assistant/requirements.txt`, `phase-2-rag-research-assistant/tests/__init__.py`
- Copy: `phase-1-research-assistant/ask.py`, `phase-1-research-assistant/schema.py` to `phase-2-rag-research-assistant/`
- Copy (do not read or print): `phase-1-research-assistant/.env` to `phase-2-rag-research-assistant/.env`
- Modify: `.gitignore`
- Track: `phase-2-rag-research-assistant/rag_eval_questions.md` (already exists)

**Interfaces:**
- Produces: a venv at `phase-2-rag-research-assistant/.venv` with all dependencies; the copied `ask.py` and `schema.py` as the starting point.

- [ ] **Step 1: Write `requirements.txt`**

```
google-genai>=3.11
pydantic>=2.14
python-dotenv>=1.2
pymupdf>=1.24
numpy>=2.0
pytest>=8.0
sentence-transformers>=3.0
```

- [ ] **Step 2: Add ignore rules**

Append to `.gitignore`:

```
phase-2-rag-research-assistant/index/
phase-2-rag-research-assistant/papers/
```

- [ ] **Step 3: Copy files and create the venv**

Run:
```bash
cd phase-2-rag-research-assistant
cp ../phase-1-research-assistant/ask.py ../phase-1-research-assistant/schema.py .
cp ../phase-1-research-assistant/.env .env
mkdir -p tests && touch tests/__init__.py
python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt
.venv/bin/pip list 2>/dev/null | grep -iE "google-genai|pydantic|dotenv|pymupdf|numpy|pytest"
```
Expected: six lines, one per package.

- [ ] **Step 4: Confirm what git will see**

Run: `cd .. && git status --short`
Expected: `.gitignore` modified; `phase-2-rag-research-assistant/` shown as untracked. Run `git status --short -uall` and confirm it lists `requirements.txt`, `ask.py`, `schema.py`, `rag_eval_questions.md`, `tests/__init__.py` and does NOT list `.env`, `.venv/`, `papers/` or any `.pdf`.

- [ ] **Step 5: Commit**

```bash
git add .gitignore phase-2-rag-research-assistant/requirements.txt phase-2-rag-research-assistant/ask.py phase-2-rag-research-assistant/schema.py phase-2-rag-research-assistant/rag_eval_questions.md phase-2-rag-research-assistant/tests/__init__.py
git commit -m "chore: scaffold Phase 2 from Phase 1 copy, add eval questions"
```

---

### Task 2: Extraction and chunking

**Files:**
- Create: `phase-2-rag-research-assistant/extract.py`, `phase-2-rag-research-assistant/chunking.py`
- Test: `phase-2-rag-research-assistant/tests/test_chunking.py`

**Interfaces:**
- Produces: `extract.extract_pages(pdf_path: Path) -> list[tuple[int, str]]` (1-based page, text); `extract.paper_id(pdf_path: Path) -> str` (for `2601.00183v2_cms-....pdf` returns `"2601.00183"`).
- Produces: `chunking.CHUNK_SIZE = 1000`, `chunking.OVERLAP = 200`, `chunking.chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]`, `chunking.chunk_pages(paper: str, pages: list[tuple[int, str]], size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[dict]` where each dict is `{"paper": str, "page": int, "text": str}`.

- [ ] **Step 1: Write the failing tests** (`tests/test_chunking.py`)

```python
from pathlib import Path

import pytest

from chunking import chunk_pages, chunk_text
from extract import paper_id


def test_chunk_text_overlaps_and_covers_whole_text():
    text = "a" * 2500
    chunks = chunk_text(text, size=1000, overlap=200)
    assert [len(c) for c in chunks] == [1000, 1000, 900]


def test_chunk_text_short_text_is_one_chunk():
    assert chunk_text("hello world", size=1000, overlap=200) == ["hello world"]


def test_chunk_text_empty_or_whitespace_gives_no_chunks():
    assert chunk_text("", 1000, 200) == []
    assert chunk_text("  \n\t ", 1000, 200) == []


def test_chunk_text_collapses_whitespace():
    assert chunk_text("a  b\n\nc", 1000, 200) == ["a b c"]


def test_chunk_text_rejects_overlap_not_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_text("abc", size=100, overlap=100)


def test_chunk_pages_keeps_paper_and_page_and_never_crosses_pages():
    pages = [(1, "a" * 1500), (2, "b" * 300)]
    chunks = chunk_pages("2601.00183", pages, size=1000, overlap=200)
    assert [(c["paper"], c["page"]) for c in chunks] == [
        ("2601.00183", 1),
        ("2601.00183", 1),
        ("2601.00183", 2),
    ]
    assert set(chunks[2]["text"]) == {"b"}


def test_paper_id_drops_version_and_title():
    path = Path("papers/2601.00183v2_cms-exotic-higgs-to-AA-diphoton.pdf")
    assert paper_id(path) == "2601.00183"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd phase-2-rag-research-assistant && .venv/bin/python -m pytest tests/test_chunking.py -q`
Expected: collection ERROR, `ModuleNotFoundError: No module named 'chunking'`.

- [ ] **Step 3: Write `extract.py`**

```python
"""Pull text out of research-paper PDFs, one string per page."""

from pathlib import Path

import fitz  # pymupdf


def extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Return (page_number, text) pairs. Page numbers are PDF indexes, from 1."""
    with fitz.open(pdf_path) as doc:
        return [(number, page.get_text()) for number, page in enumerate(doc, start=1)]


def paper_id(pdf_path: Path) -> str:
    """'2601.00183v2_cms-....pdf' -> '2601.00183' (the arXiv id without version)."""
    return pdf_path.name.split("_")[0].split("v")[0]
```

- [ ] **Step 4: Write `chunking.py`**

```python
"""Split page text into small overlapping pieces that can be embedded."""

CHUNK_SIZE = 1000  # characters
OVERLAP = 200  # characters shared between neighbouring chunks


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = " ".join(text.split())
    if not text:
        return []
    step = size - overlap
    chunks = []
    for start in range(0, len(text), step):
        chunks.append(text[start : start + size])
        if start + size >= len(text):
            break
    return chunks


def chunk_pages(
    paper: str,
    pages: list[tuple[int, str]],
    size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
) -> list[dict]:
    """Chunk each page on its own, so every chunk has one exact page number."""
    return [
        {"paper": paper, "page": page, "text": piece}
        for page, text in pages
        for piece in chunk_text(text, size, overlap)
    ]
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_chunking.py -q`
Expected: `7 passed`.

- [ ] **Step 6: Check on a real paper**

Run:
```bash
.venv/bin/python -c "
from pathlib import Path
from extract import extract_pages, paper_id
from chunking import chunk_pages
for pdf in sorted(Path('papers').glob('*.pdf')):
    pages = extract_pages(pdf)
    chunks = chunk_pages(paper_id(pdf), pages)
    print(paper_id(pdf), len(pages), 'pages', len(chunks), 'chunks')
"
```
Expected: four lines. Page counts 47, 6, 9, 50 for ids 2601.00183, 2601.00597, 2601.01284, 2601.01503. Chunk counts are roughly 150 to 160, 20, 20, 130 to 140.

- [ ] **Step 7: Commit**

```bash
git add extract.py chunking.py tests/test_chunking.py
git commit -m "feat: add PDF extraction and per-page chunking"
```

---

### Task 3: Embeddings and retrieval

**Files:**
- Create: `phase-2-rag-research-assistant/client.py`, `phase-2-rag-research-assistant/embed.py`, `phase-2-rag-research-assistant/retrieve.py`
- Test: `phase-2-rag-research-assistant/tests/test_retrieve.py`

**Interfaces:**
- Produces: `client.make_client() -> genai.Client` (exits with a one-line message if the key is missing).
- Produces: `embed.EMBED_MODEL = "gemini-embedding-001"`, `embed.BATCH_SIZE = 100`, `embed.embed_texts(client, texts: list[str], task_type: str) -> np.ndarray` (shape `(len(texts), dim)`, float32). `task_type` is `"RETRIEVAL_DOCUMENT"` for chunks and `"RETRIEVAL_QUERY"` for questions.
- Produces: `retrieve.INDEX_DIR: Path`, `retrieve.cosine_scores(query_vec, matrix) -> np.ndarray`, `retrieve.top_k(query_vec, matrix, chunks: list[dict], k: int) -> list[dict]` (each chunk dict plus `"score": float`, best first), `retrieve.load_index(index_dir: Path = INDEX_DIR) -> tuple[np.ndarray, list[dict]]` (raises `FileNotFoundError` if missing).

- [ ] **Step 1: Write the failing tests** (`tests/test_retrieve.py`)

```python
import numpy as np
import pytest

from retrieve import cosine_scores, load_index, top_k


def test_cosine_scores_ignores_vector_length():
    matrix = np.array([[2.0, 0.0], [0.0, 5.0], [1.0, 1.0]])
    scores = cosine_scores(np.array([10.0, 0.0]), matrix)
    assert scores[0] == pytest.approx(1.0)
    assert scores[1] == pytest.approx(0.0)
    assert scores[2] == pytest.approx(0.7071, abs=1e-3)


def test_top_k_returns_best_first_with_scores():
    matrix = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    chunks = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    hits = top_k(np.array([1.0, 0.1]), matrix, chunks, k=2)
    assert [h["id"] for h in hits] == ["b", "c"]
    assert hits[0]["score"] > hits[1]["score"]
    assert "score" not in chunks[0]


def test_top_k_larger_than_index_returns_everything():
    matrix = np.array([[1.0, 0.0]])
    assert len(top_k(np.array([1.0, 0.0]), matrix, [{"id": "a"}], k=5)) == 1


def test_load_index_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_index(tmp_path / "nope")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_retrieve.py -q`
Expected: collection ERROR, `ModuleNotFoundError: No module named 'retrieve'`.

- [ ] **Step 3: Write `client.py`**

```python
"""Create the Gemini client from the key in .env."""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai


def make_client() -> genai.Client:
    load_dotenv(Path(__file__).parent / ".env")
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        sys.exit("GEMINI_API_KEY is missing. Copy .env.example to .env and add your key.")
    return genai.Client(api_key=api_key)
```

- [ ] **Step 4: Write `embed.py`**

```python
"""Turn text into vectors (embeddings) with the Gemini embedding API."""

import numpy as np
from google.genai import types

EMBED_MODEL = "gemini-embedding-001"
BATCH_SIZE = 100  # the API accepts at most 100 texts per call


def embed_texts(client, texts: list[str], task_type: str) -> np.ndarray:
    """task_type: 'RETRIEVAL_DOCUMENT' for chunks, 'RETRIEVAL_QUERY' for questions."""
    vectors = []
    for start in range(0, len(texts), BATCH_SIZE):
        response = client.models.embed_content(
            model=EMBED_MODEL,
            contents=texts[start : start + BATCH_SIZE],
            config=types.EmbedContentConfig(task_type=task_type),
        )
        vectors.extend(item.values for item in response.embeddings)
    return np.array(vectors, dtype=np.float32)
```

- [ ] **Step 5: Write `retrieve.py`**

```python
"""Find the chunks closest in meaning to a question."""

import json
from pathlib import Path

import numpy as np

INDEX_DIR = Path(__file__).parent / "index"


def cosine_scores(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity: the angle between vectors, ignoring their length."""
    query = query_vec / np.linalg.norm(query_vec)
    rows = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    return rows @ query


def top_k(query_vec: np.ndarray, matrix: np.ndarray, chunks: list[dict], k: int) -> list[dict]:
    scores = cosine_scores(query_vec, matrix)
    best = np.argsort(-scores)[:k]
    return [{**chunks[i], "score": float(scores[i])} for i in best]


def load_index(index_dir: Path = INDEX_DIR) -> tuple[np.ndarray, list[dict]]:
    vectors_file = index_dir / "vectors.npy"
    chunks_file = index_dir / "chunks.json"
    if not vectors_file.exists() or not chunks_file.exists():
        raise FileNotFoundError(f"No index in {index_dir}")
    return np.load(vectors_file), json.loads(chunks_file.read_text())
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_retrieve.py -q`
Expected: `4 passed`.

- [ ] **Step 7: Live embedding check** (one small API call; never print the key)

Run:
```bash
.venv/bin/python -c "
from client import make_client
from embed import embed_texts
v = embed_texts(make_client(), ['higgs boson', 'liquid argon', 'cooking pasta'], 'RETRIEVAL_QUERY')
print(v.shape, v.dtype)
"
```
Expected: `(3, 3072) float32`.

- [ ] **Step 8: Commit**

```bash
git add client.py embed.py retrieve.py tests/test_retrieve.py
git commit -m "feat: add embeddings and cosine-similarity retrieval"
```

---

### Task 3b: Local embedding backend (replaces Task 3's `embed.py`)

Added after the Gemini free tier blocked ingest (1,000 texts per day per model). Task 3's Gemini code moves to `embed_gemini.py`; `embed.py` becomes the local model.

**Files:**
- Rename: `embed.py` to `embed_gemini.py` (use the paced, token-batched version currently uncommitted in the working tree)
- Rename: `tests/test_embed.py` to `tests/test_embed_gemini.py` (update its import to `embed_gemini`)
- Create: `embed.py`, `tests/test_embed.py`
- Modify: `requirements.txt` (add `sentence-transformers>=3.0`; already installed in the venv)

**Interfaces:**
- Produces: `embed.MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"`, `embed.embed_texts(texts: list[str]) -> np.ndarray` (float32, shape `(len(texts), 384)`; empty list gives shape `(0, 384)`). No client, no task type.
- `embed_gemini.embed_texts(client, texts, task_type, sleep=time.sleep)` keeps its Task-3 signature.

- [ ] **Step 1: Move the Gemini files**

Run: `git mv embed.py embed_gemini.py 2>/dev/null || mv embed.py embed_gemini.py; mv tests/test_embed.py tests/test_embed_gemini.py; sed -i '' 's/from embed import/from embed_gemini import/; s/import embed$/import embed_gemini as embed/' tests/test_embed_gemini.py`
Then run `.venv/bin/python -m pytest tests/test_embed_gemini.py -q`. Expected: all pass (fix imports if not).

- [ ] **Step 2: Write the failing test** (`tests/test_embed.py`)

```python
import numpy as np

from embed import MODEL_NAME, embed_texts


def test_embed_texts_returns_one_384_vector_per_text():
    vectors = embed_texts(["higgs boson decay", "liquid argon detector"])
    assert vectors.shape == (2, 384)
    assert vectors.dtype == np.float32


def test_similar_meaning_scores_higher_than_unrelated_text():
    query, close, far = embed_texts(
        ["particle collisions at the LHC", "proton-proton collision data", "baking sourdough bread"]
    )
    cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    assert cos(query, close) > cos(query, far)


def test_empty_input_gives_empty_matrix():
    assert embed_texts([]).shape == (0, 384)


def test_model_name_is_the_local_minilm():
    assert MODEL_NAME == "sentence-transformers/all-MiniLM-L6-v2"
```

Run: `.venv/bin/python -m pytest tests/test_embed.py -q`. Expected: FAIL (`embed_texts` / `MODEL_NAME` import error).

- [ ] **Step 3: Write `embed.py`**

```python
"""Turn text into vectors (embeddings) with a local sentence-transformers model.

The model runs on this computer: no API key, no quota. It reads at most 256 tokens,
so very long chunks are cut off at the end.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DIMENSIONS = 384

_model = None


def _load_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_texts(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, DIMENSIONS), dtype=np.float32)
    vectors = _load_model().encode(texts, batch_size=64, show_progress_bar=False)
    return np.asarray(vectors, dtype=np.float32)
```

- [ ] **Step 4: Run all tests**

Run: `.venv/bin/python -m pytest -q`
Expected: all pass (7 chunking + 4 retrieve + the Gemini embed tests + 4 local embed tests).

- [ ] **Step 5: Commit**

```bash
git add embed.py embed_gemini.py tests/test_embed.py tests/test_embed_gemini.py requirements.txt
git commit -m "feat: embed locally with sentence-transformers, keep Gemini embeddings for comparison"
```

---

### Task 4: Ingest

**Files:**
- Create: `phase-2-rag-research-assistant/ingest.py`

**Interfaces:**
- Consumes: `extract.extract_pages`, `extract.paper_id`, `chunking.chunk_pages`, `chunking.CHUNK_SIZE`, `chunking.OVERLAP`, `embed.embed_texts(texts) -> np.ndarray`, `retrieve.INDEX_DIR`.
- Produces: `ingest.main(argv: list[str] | None = None) -> int`. Writes `index/vectors.npy` (float32, rows match chunks) and `index/chunks.json` (list of `{"paper","page","text"}`). CLI: `python ingest.py [--size N] [--overlap N]`.

- [ ] **Step 1: Write `ingest.py`**

```python
"""Build the search index: extract -> chunk -> embed -> save."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from chunking import CHUNK_SIZE, OVERLAP, chunk_pages
from embed import embed_texts
from extract import extract_pages, paper_id
from retrieve import INDEX_DIR

PAPERS_DIR = Path(__file__).parent / "papers"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the search index from papers/.")
    parser.add_argument("--size", type=int, default=CHUNK_SIZE, help="chunk size in characters")
    parser.add_argument("--overlap", type=int, default=OVERLAP, help="overlap in characters")
    args = parser.parse_args(argv)

    pdfs = sorted(PAPERS_DIR.glob("*.pdf"))
    if not pdfs:
        print("No PDFs found in papers/. Add your papers and run again.", file=sys.stderr)
        return 1

    chunks: list[dict] = []
    for pdf in pdfs:
        paper_chunks = chunk_pages(paper_id(pdf), extract_pages(pdf), args.size, args.overlap)
        print(f"{paper_id(pdf)}: {len(paper_chunks)} chunks")
        chunks.extend(paper_chunks)

    vectors = embed_texts([c["text"] for c in chunks])

    INDEX_DIR.mkdir(exist_ok=True)
    np.save(INDEX_DIR / "vectors.npy", vectors)
    (INDEX_DIR / "chunks.json").write_text(json.dumps(chunks))
    print(f"Saved {len(chunks)} chunks, vectors {vectors.shape}, to index/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Run it**

Run: `cd phase-2-rag-research-assistant && .venv/bin/python ingest.py; echo "exit=$?"`
Expected: four per-paper chunk counts (matching Task 2), then `Saved N chunks, vectors (N, 384), to index/` with N = 358, `exit=0`. It takes a few seconds, since the model runs locally.

- [ ] **Step 3: Check the index is consistent and ignored**

Run:
```bash
.venv/bin/python -c "
from retrieve import load_index
m, c = load_index()
assert m.shape[0] == len(c), (m.shape, len(c))
print('rows match chunks:', m.shape[0])
"
cd .. && git status --short -uall | grep -E "index/|\.pdf" ; echo "grep-exit=$?"
```
Expected: `rows match chunks: N`, then no git output and `grep-exit=1`.

- [ ] **Step 4: Check the no-PDF error path**

Run: `mv papers papers_off && .venv/bin/python ingest.py; echo "exit=$?"; mv papers_off papers`
Expected: `No PDFs found in papers/. ...`, `exit=1`. (Run from `phase-2-rag-research-assistant`; the papers folder is restored.)

- [ ] **Step 5: Commit**

```bash
git add ingest.py
git commit -m "feat: add ingest script that builds the vector index"
```

---

### Task 5: Retrieval-augmented ask

**Files:**
- Modify (replace contents): `phase-2-rag-research-assistant/schema.py`, `phase-2-rag-research-assistant/ask.py`

**Interfaces:**
- Consumes: `client.make_client` (generation only), `embed.embed_texts(texts: list[str]) -> np.ndarray`, `retrieve.load_index`, `retrieve.top_k`.
- Produces: `schema.ResearchAnswer` with the Phase 1 fields plus `sources: list[str]`; `ask.TOP_K = 5`, `ask.build_prompt(question: str, hits: list[dict]) -> str`, `ask.format_answer(answer) -> str`, `ask.main() -> int`.

- [ ] **Step 1: Replace `schema.py`**

```python
from pydantic import BaseModel, Field


class ResearchAnswer(BaseModel):
    """The structured answer the model must return.

    The descriptions below are sent to the model with the schema.
    They work as instructions for each field.
    """

    definition: str = Field(
        description=(
            "A clear, accurate definition in two to four sentences, based only on the "
            "retrieved excerpts. If the excerpts do not contain the answer, say "
            "'Not found in the provided papers.'"
        )
    )
    concrete_example: str = Field(
        description="One concrete example taken from the excerpts. Empty text if none applies."
    )
    limitations: list[str] = Field(
        description="Caveats, limits or gaps in what the excerpts say. Two to four short items."
    )
    follow_up_questions: list[str] = Field(
        min_length=3,
        max_length=3,
        description="Exactly three questions a curious learner should ask next.",
    )
    sources: list[str] = Field(
        description=(
            "The excerpts the answer relied on, written like '2601.00183 p.4'. "
            "Empty list if the excerpts do not contain the answer."
        )
    )
```

- [ ] **Step 2: Replace `ask.py`**

```python
"""Ask a question about the research papers. Retrieval first, then a structured answer."""

import sys

from google.genai import errors, types

from client import make_client
from embed import embed_texts
from retrieve import load_index, top_k
from schema import ResearchAnswer

MODEL = "gemini-3.5-flash-lite"
TOP_K = 5

SYSTEM_INSTRUCTION = (
    "You are a research assistant answering questions about physics papers. "
    "Answer only from the numbered excerpts you are given. "
    "If the excerpts do not contain the answer, say so and leave sources empty. "
    "Cite every excerpt you rely on as 'paper-id p.page'. Be accurate."
)

USAGE = 'Usage: python ask.py "your question"'


def build_prompt(question: str, hits: list[dict]) -> str:
    excerpts = "\n\n".join(
        f"[{i}] (paper {h['paper']}, page {h['page']})\n{h['text']}"
        for i, h in enumerate(hits, start=1)
    )
    return f"Question: {question}\n\nExcerpts:\n\n{excerpts}"


def format_answer(answer: ResearchAnswer) -> str:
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
    try:
        query_vector = embed_texts([question])[0]
        hits = top_k(query_vector, matrix, chunks, TOP_K)
        response = client.models.generate_content(
            model=MODEL,
            contents=build_prompt(question, hits),
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=ResearchAnswer,
            ),
        )
    except errors.APIError as error:
        print(f"API error: {error}", file=sys.stderr)
        return 1

    answer = response.parsed
    if answer is None:
        print(f"No usable answer ({no_answer_reason(response)}).", file=sys.stderr)
        return 1

    print(format_answer(answer))
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 3: Answerable question (cms-02)**

Run: `cd phase-2-rag-research-assistant && .venv/bin/python ask.py 'What makes an event "semi-merged"?'; echo "exit=$?"`
Expected: five labeled sections; the definition mentions photons being reconstructed as one merged object; SOURCES lists `2601.00183 p.N`; exactly 3 follow-ups; `exit=0`.

- [ ] **Step 4: Unanswerable question (cms-13)**

Run: `.venv/bin/python ask.py "What observed limit does this analysis set for an A mass of 30 GeV?"; echo "exit=$?"`
Expected: the definition says the answer was not found (or that the analysis covers 1 to 15 GeV only); SOURCES is `(none)` or lists only on-topic excerpts. Record in the report whether the model refused or guessed. `exit=0`.

- [ ] **Step 5: Error paths**

Run: `.venv/bin/python ask.py; echo "exit=$?"`
Expected: `Usage: python ask.py "your question"`, `exit=1`.

Run: `mv index index_off && .venv/bin/python ask.py "x"; echo "exit=$?"; mv index_off index`
Expected: `Index not found. Run ingest.py first.`, `exit=1`.

Run: `GEMINI_API_KEY= .venv/bin/python ask.py "x"; echo "exit=$?"`
Expected: `GEMINI_API_KEY is missing. ...`, `exit=1`.

- [ ] **Step 6: Commit**

```bash
git add schema.py ask.py
git commit -m "feat: answer from retrieved chunks with cited sources"
```

---

### Task 6: Retrieval evaluation

**Files:**
- Create: `phase-2-rag-research-assistant/evaluate.py`
- Test: `phase-2-rag-research-assistant/tests/test_evaluate.py`

**Interfaces:**
- Consumes: `embed.embed_texts(texts: list[str]) -> np.ndarray`, `retrieve.load_index`, `retrieve.top_k`.
- Produces: `evaluate.parse_questions(text: str) -> list[dict]` (each `{"id","type","pages": list[int],"paper": str|None,"question","answer"}`); `evaluate.is_scored(q: dict) -> bool`; `evaluate.first_hit_rank(hits: list[dict], paper: str, pages: list[int]) -> int | None`; `evaluate.recall_at_k(ranks: list[int | None], k: int) -> float`; `evaluate.mrr(ranks: list[int | None]) -> float`; `evaluate.main() -> int`.

- [ ] **Step 1: Write the failing tests** (`tests/test_evaluate.py`)

```python
from pathlib import Path

import pytest

from evaluate import (
    QUESTIONS_FILE,
    first_hit_rank,
    is_scored,
    mrr,
    parse_questions,
    recall_at_k,
)

SAMPLE = """# Title
## CMS
**cms-01** (factual, PDF page 1)
Q: What is searched?
A: H to AA.
**cms-05** (conceptual, PDF page 7, 8)
Q: Why a GNN?
A: It won.
**cms-13** (unanswerable)
Q: Limit at 30 GeV?
A: Not answerable.
## Cross-document
**x-01** (cross-document)
Q: Which use ML?
A: CMS and MPD.
"""


def test_parse_questions_reads_ids_types_pages_and_paper():
    qs = parse_questions(SAMPLE)
    assert [q["id"] for q in qs] == ["cms-01", "cms-05", "cms-13", "x-01"]
    assert qs[0]["type"] == "factual" and qs[0]["pages"] == [1]
    assert qs[0]["paper"] == "2601.00183"
    assert qs[1]["pages"] == [7, 8]
    assert qs[0]["question"] == "What is searched?" and qs[0]["answer"] == "H to AA."
    assert qs[2]["pages"] == [] and qs[3]["paper"] is None


def test_is_scored_needs_pages_and_a_paper():
    qs = parse_questions(SAMPLE)
    assert [is_scored(q) for q in qs] == [True, True, False, False]


def test_first_hit_rank_matches_paper_and_any_listed_page():
    hits = [
        {"paper": "2601.00597", "page": 7},
        {"paper": "2601.00183", "page": 3},
        {"paper": "2601.00183", "page": 8},
    ]
    assert first_hit_rank(hits, "2601.00183", [7, 8]) == 3
    assert first_hit_rank(hits, "2601.00183", [1]) is None


def test_recall_at_k_and_mrr():
    ranks = [1, 3, None, 6]
    assert recall_at_k(ranks, 1) == 0.25
    assert recall_at_k(ranks, 5) == 0.5
    assert mrr(ranks) == pytest.approx((1 + 1 / 3 + 0 + 1 / 6) / 4)


def test_metrics_on_empty_list_are_zero():
    assert recall_at_k([], 5) == 0.0 and mrr([]) == 0.0


def test_real_question_file_parses_to_56_questions_46_scored():
    qs = parse_questions(Path(QUESTIONS_FILE).read_text())
    assert len(qs) == 56
    assert sum(is_scored(q) for q in qs) == 46
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd phase-2-rag-research-assistant && .venv/bin/python -m pytest tests/test_evaluate.py -q`
Expected: collection ERROR, `ModuleNotFoundError: No module named 'evaluate'`.

- [ ] **Step 3: Write `evaluate.py`**

```python
"""Score retrieval: for each question, did the right paper and page come back?"""

import re
import sys
from collections import defaultdict
from pathlib import Path

from embed import embed_texts
from retrieve import load_index, top_k

QUESTIONS_FILE = Path(__file__).parent / "rag_eval_questions.md"
PAPER_BY_PREFIX = {
    "cms": "2601.00183",
    "ds": "2601.00597",
    "mpd": "2601.01284",
    "bes": "2601.01503",
}
KS = (1, 3, 5, 10)
HEADER = re.compile(r"^\*\*([a-z]+-\d+)\*\* \((.+)\)\s*$")


def parse_questions(text: str) -> list[dict]:
    questions: list[dict] = []
    current = None
    for line in text.splitlines():
        match = HEADER.match(line)
        if match:
            question_id, meta = match.groups()
            parts = [p.strip() for p in meta.split(",")]
            current = {
                "id": question_id,
                "type": parts[0],
                "pages": [int(n) for n in re.findall(r"\d+", ",".join(parts[1:]))],
                "paper": PAPER_BY_PREFIX.get(question_id.split("-")[0]),
                "question": "",
                "answer": "",
            }
            questions.append(current)
        elif current is not None and line.startswith("Q: "):
            current["question"] = line[3:].strip()
        elif current is not None and line.startswith("A: "):
            current["answer"] = line[3:].strip()
    return questions


def is_scored(question: dict) -> bool:
    """Only questions with a gold paper and gold pages can be scored for retrieval."""
    return bool(question["pages"]) and question["paper"] is not None


def first_hit_rank(hits: list[dict], paper: str, pages: list[int]) -> int | None:
    for rank, hit in enumerate(hits, start=1):
        if hit["paper"] == paper and hit["page"] in pages:
            return rank
    return None


def recall_at_k(ranks: list[int | None], k: int) -> float:
    if not ranks:
        return 0.0
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mrr(ranks: list[int | None]) -> float:
    if not ranks:
        return 0.0
    return sum(1 / r for r in ranks if r) / len(ranks)


def report_row(label: str, ranks: list[int | None]) -> str:
    recalls = "".join(f"{recall_at_k(ranks, k):7.2f}" for k in KS)
    return f"{label:<16}{len(ranks):4d}{recalls}{mrr(ranks):8.2f}"


def main() -> int:
    questions = parse_questions(QUESTIONS_FILE.read_text())
    scored = [q for q in questions if is_scored(q)]

    try:
        matrix, chunks = load_index()
    except FileNotFoundError:
        print("Index not found. Run ingest.py first.", file=sys.stderr)
        return 1

    present = {(c["paper"], c["page"]) for c in chunks}
    for q in scored:
        for page in q["pages"]:
            if (q["paper"], page) not in present:
                print(f"WARN {q['id']}: gold page {page} has no chunks in the index")

    vectors = embed_texts([q["question"] for q in scored])

    ranks_by_type: dict[str, list[int | None]] = defaultdict(list)
    all_ranks: list[int | None] = []
    misses = []
    for q, vector in zip(scored, vectors):
        hits = top_k(vector, matrix, chunks, max(KS))
        rank = first_hit_rank(hits, q["paper"], q["pages"])
        all_ranks.append(rank)
        ranks_by_type[q["type"]].append(rank)
        if rank is None or rank > 5:
            top = ", ".join(f"{h['paper']} p.{h['page']}" for h in hits[:3])
            misses.append(f"  {q['id']}: wanted {q['paper']} p.{q['pages']}; got {top}")

    print(f"{len(chunks)} chunks in index; {len(scored)} questions scored\n")
    print(f"{'type':<16}{'n':>4}" + "".join(f"{'R@' + str(k):>7}" for k in KS) + f"{'MRR':>8}")
    print(report_row("ALL", all_ranks))
    for kind in sorted(ranks_by_type):
        print(report_row(kind, ranks_by_type[kind]))
    print(f"\nNot in top 5 ({len(misses)}):")
    print("\n".join(misses) or "  none")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest -q`
Expected: all tests in the folder pass (`17 passed`: 7 chunking, 4 retrieve, 6 evaluate).

- [ ] **Step 5: Run the baseline evaluation**

Run: `.venv/bin/python evaluate.py; echo "exit=$?"`
Expected: a header line (`N chunks in index; 46 questions scored`), a table with rows ALL plus one row per question type, R@1/R@3/R@5/R@10 values between 0 and 1 that never decrease left to right, an MRR, and a "Not in top 5" list. Any `WARN ... gold page ... no chunks` line means a page number in the question file is wrong or the page has no text: record each in the report. `exit=0`.

- [ ] **Step 6: Commit**

```bash
git add evaluate.py tests/test_evaluate.py
git commit -m "feat: add retrieval evaluation (recall@k and MRR)"
```

---

### Task 7: Docs and final check

**Files:**
- Create: `phase-2-rag-research-assistant/README.md`, `phase-2-rag-research-assistant/NOTES.md`
- Modify: `README.md` (root roadmap row for Phase 2), `docs/superpowers/specs/2026-12-16-phase-2-rag-research-assistant-design.md` (module names)

- [ ] **Step 1: Write `phase-2-rag-research-assistant/README.md`**

```markdown
# Phase 2: RAG Research Assistant

Ask a question about four research papers. The assistant finds the most relevant passages first, then answers from them and cites the paper and page.

## Run it

Setup is the same as Phase 1, plus your PDFs in `papers/`.

    cd phase-2-rag-research-assistant
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    cp ../.env.example .env        # then add your key
    python ingest.py               # build the index (once)
    python ask.py "What makes an event semi-merged?"
    python evaluate.py             # score retrieval

## The problem

Phase 1's model knows only its training data. It can't read your papers, and it can't tell you where an answer came from.

## The concepts

- **Extraction:** pull text out of the PDFs (`extract.py`). PDFs store layout, not sentences, so the text is messy.
- **Chunking:** split each page into 1,000-character pieces that overlap by 200 (`chunking.py`). Chunk size is the main trade-off: small chunks match precisely but lack context, large chunks carry context but blur the match.
- **Embeddings:** turn each chunk into a list of 384 numbers where similar meaning means nearby numbers (`embed.py`, the local `all-MiniLM-L6-v2` model). It reads at most 256 tokens, so the ends of 1,000-character chunks are cut off. `embed_gemini.py` is the same job through the Gemini API, which has free-tier quotas (1,000 texts per day).
- **Vector similarity:** cosine similarity measures the angle between two vectors (`retrieve.py`). It is a few lines of NumPy.
- **Semantic search:** embed the question, then rank chunks by similarity. It finds meaning, not just matching words.
- **Retrieval and RAG:** give the top 5 chunks to the model with the question, and tell it to answer only from them (`ask.py`).
- **Evaluation:** `evaluate.py` scores whether the right paper and page appear in the top k. Recall@k is the share of questions that did. MRR rewards ranking the right chunk higher.

## What it can't do yet

- It forgets every run (no conversation memory).
- Retrieval can miss: wrong chunks in, wrong or missing answer out.
- Reference lists and tables add noise to the index.
- The eval measures retrieval only. It does not yet check whether answers are true or grounded.

## Experiments to try

1. Change chunk size and overlap: `python ingest.py --size 500 --overlap 100`, then `python evaluate.py`. Compare recall.
2. Swap in another embedding model (`embed_gemini.py`, or another sentence-transformers model), re-ingest, re-evaluate.
3. Strip the reference sections before chunking. Does recall rise?
4. Change `TOP_K` in `ask.py` and watch answer quality on the cross-document questions.
5. Replace the NumPy search with a vector database such as Chroma. What does it hide?
```

- [ ] **Step 2: Write `phase-2-rag-research-assistant/NOTES.md`**

```markdown
# Phase 2 Notes

My learning log. Write in your own words.

## Baseline results

Chunk size / overlap: 1000 / 200. Embedding model: all-MiniLM-L6-v2 (local). Paste the `evaluate.py` table here.

## What surprised me?

## What broke?

## Which questions did retrieval miss, and why?

## What would I change?

## Questions I still have
```

- [ ] **Step 3: Update the root roadmap row**

In `README.md`, replace the Phase 2 row (`| 2 | to be defined | | |`) with:

```
| 2 | `phase-2-rag-research-assistant/` | Embeddings, chunking, retrieval, RAG evaluation | In progress |
```

- [ ] **Step 4: Update module names in the spec**

Run: `sed -i '' 's/chunk\.py/chunking.py/g; s/eval\.py/evaluate.py/g' docs/superpowers/specs/2026-12-16-phase-2-rag-research-assistant-design.md`
Run: `grep -nE "chunk\.py|eval\.py" docs/superpowers/specs/2026-12-16-phase-2-rag-research-assistant-design.md; echo "grep-exit=$?"`
Expected: no matches, `grep-exit=1`.

- [ ] **Step 5: Placeholder and secret checks**

Run: `grep -rnE "TBD|TODO|implement later" README.md phase-2-rag-research-assistant/README.md phase-2-rag-research-assistant/NOTES.md; echo "grep-exit=$?"`
Expected: no matches, `grep-exit=1`.

Run: `git ls-files | grep -E "(^|/)\.env$|\.pdf$|/index/"; git grep -nE "AQ\.[A-Za-z0-9]{20,}"; echo "done"`
Expected: no output before `done`.

- [ ] **Step 6: Full test run and clean state**

Run: `cd phase-2-rag-research-assistant && .venv/bin/python -m pytest -q; cd .. && git status --short`
Expected: all tests pass; the only changes listed are the files from this task.

- [ ] **Step 7: Commit**

```bash
git add README.md phase-2-rag-research-assistant/README.md phase-2-rag-research-assistant/NOTES.md docs/superpowers/specs/2026-12-16-phase-2-rag-research-assistant-design.md
git commit -m "docs: add Phase 2 README, notes template and roadmap row"
```

- [ ] **Step 8: Push (ask the user first)**

The repo is public. Ask for an explicit yes, then run: `git push origin main`
Expected: all local commits appear on `origin/main`.
