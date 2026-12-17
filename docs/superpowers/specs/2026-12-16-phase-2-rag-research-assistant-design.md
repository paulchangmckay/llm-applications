# Phase 2: RAG Research Assistant — Design

Date: 2026-12-16
Tier: 0 (prototype). No real data, one developer. Security floor only: no secrets in code or in the public repo.

## Goal

Extend the Phase 1 research assistant so it answers from research papers, not only from the model's training data.

**Concepts taught:** embeddings, semantic search, chunking, vector similarity, retrieval, and RAG evaluation.

## Relationship to Phase 1

New folder `phase-2-rag-research-assistant/`. `ask.py` and `schema.py` are copied from `phase-1-research-assistant/` as the starting point. Phase 2 has its own venv and `.env`. Phase 1 stays frozen as a finished lesson. Phase 2 does not import from Phase 1.

## Decisions

| Topic | Decision |
|---|---|
| Papers | 4 local PDFs in `papers/` (already copied there). Gitignored. |
| Paper set | CMS exotic Higgs, DarkSide argon ionization, MPD/NICA electron ID, BESIII Λc branching fractions. High-energy physics, 6 to 50 pages. |
| Embeddings | Gemini embedding API (one provider, one key). `gemini-embedding-001`. |
| Vector storage | NumPy arrays saved to disk. Chunk text and metadata in JSON. |
| Similarity | Cosine similarity written by hand in NumPy. |
| Chroma | Later comparison exercise, not in this build. |
| Evaluation | Retrieval metrics (recall@k, MRR) on a hand-built question set. LLM-judge for answers is a later experiment. |
| Embedding model | Local `sentence-transformers/all-MiniLM-L6-v2` (384-dim, 256-token input limit). Changed from the Gemini embedding API after the free tier blocked ingest (1,000 texts per day per model, verified). Gemini embeddings stay in `embed_gemini.py` for a later comparison. |
| Gemini embedding limits (verified) | 100 texts per call, 100 texts per minute, 30,000 tokens per minute, 1,000 texts per day per model. Only relevant to `embed_gemini.py`. |
| PDF library | `pymupdf` (verified on all 4 papers: faster and cleaner than `pypdf`). |
| Chunking defaults | 1,000 characters, 200 overlap. Each page chunked separately, so every chunk has one exact page. |
| Cleaning | None in the baseline. Reference lists stay in. Stripping them is a later experiment. |
| Page numbers | PDF page index, counting from 1. Not the number printed on the page. |
| Eval question set | `rag_eval_questions.md`, 56 questions already written by the user (see Evaluation). |
| PDF text extraction | A Python PDF library, `pymupdf`. |

## Layout

```
phase-2-rag-research-assistant/
├── papers/             # PDFs (gitignored)
├── index/              # generated vectors + chunk text (gitignored)
├── extract.py          # PDF -> text per page
├── chunking.py            # text -> overlapping chunks with paper + page
├── embed.py            # texts -> vectors
├── retrieve.py         # question vector vs chunk vectors -> top-k
├── ingest.py           # extract -> chunk -> embed -> save index/
├── ask.py              # copied from Phase 1; retrieves, then generates
├── schema.py           # copied from Phase 1; adds `sources`
├── evaluate.py             # recall@k and MRR
├── rag_eval_questions.md  # 56 questions (exists)
├── requirements.txt
├── README.md
└── NOTES.md
```

## Flows

**Ingest (run once, and after any chunking change):**
1. Extract text per page from each PDF.
2. Split into overlapping chunks. Each chunk keeps `paper` and `page`.
3. Embed each chunk.
4. Save vectors (NumPy) and chunk text plus metadata (JSON) to `index/`.

**Ask (every question):**
1. Embed the question.
2. Rank chunks by cosine similarity. Take the top k.
3. Put the chunks in the prompt with their paper and page labels.
4. Call Gemini with the structured schema. Print the answer.

## Components

| Unit | Does | Depends on |
|---|---|---|
| `extract.py` | Returns a list of `(paper, page, text)` for a PDF | PDF library |
| `chunking.py` | Returns chunks with `paper`, `page`, `text`. Size and overlap are parameters. | none |
| `embed.py` | Returns a NumPy array of vectors for a list of texts | Gemini API |
| `retrieve.py` | Returns the top-k chunks with scores for a question vector | NumPy, saved index |
| `ingest.py` | Runs the ingest flow and writes `index/` | the four above |
| `ask.py` | Runs the ask flow | `embed`, `retrieve`, `schema`, Gemini API |
| `evaluate.py` | Scores retrieval over `rag_eval_questions.md` | `embed`, `retrieve` |

## Schema (`schema.py`)

The four Phase 1 fields stay: `definition`, `concrete_example`, `limitations`, `follow_up_questions` (exactly 3). One field is added:

- `sources`: list of strings, each naming a paper and page the answer relied on.

## Prompt

System instruction: answer only from the retrieved chunks. If the chunks do not contain the answer, say so. Cite sources.

## Chunking

Fixed size with overlap. Size and overlap are settings at the top of `chunking.py`, so the user can change them and re-run ingest and eval.

## Evaluation

- The question set is `rag_eval_questions.md`, 56 questions, in the format `**id** (type, PDF page N[, M])`, then `Q:` and `A:` lines. IDs: `cms-`, `ds-`, `mpd-`, `bes-` (one per paper) and `x-` (cross-document). The paper comes from the ID prefix: `cms` = 2601.00183, `ds` = 2601.00597, `mpd` = 2601.01284, `bes` = 2601.01503.
- Types: conceptual 13, factual 11, numeric 10, cross-document 6, table 5, comparison 4, unanswerable 4, multi-hop 3.
- `evaluate.py` parses the markdown file directly. No JSON copy.
- **Scored for retrieval (46 questions):** every question with listed PDF pages. A hit means any top-k chunk is from the right paper on any listed page. `evaluate.py` reports recall@k and MRR, overall and per question type.
- **Not scored for retrieval (10 questions):** the 4 unanswerable and 6 cross-document questions have no gold page. They are used by `ask.py` for answer checks: unanswerable questions should get "not found", and cross-document questions need chunks from several papers.
- **Gold-page sanity check:** a one-time step confirms every listed page exists in its PDF. A bad page number would silently lower the score.

## Errors

- Missing `index/`: print "run ingest.py first", exit 1.
- No PDFs in `papers/`: print a clear message, exit 1.
- Missing key, empty question, API error, no usable answer: same handling as Phase 1.

## Out of scope for Phase 2

Conversation memory, reranking, hybrid keyword search, Chroma (comparison later), UI, LLM-judge evaluation.

## Repo hygiene (public repo)

- `papers/`, `index/` and `.env` are gitignored. `*.pdf` is already ignored at the repo root.
- No API keys in code, docs or commit messages.
- No absolute user paths in tracked files.
