# Phase 2: RAG Research Assistant

Ask a question about four research papers. The assistant finds the most relevant passages first, then answers from them and cites the paper and page.

## Run it

Setup is the same as Phase 1, plus your PDFs in `papers/`.

    cd phase-2-rag-research-assistant
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    cp ../.env.example .env        # then add your key
    python -m pipeline.ingest               # build the index (once)
    python -m answering.ask "What makes an event semi-merged?"
    python -m evaluation.evaluate             # score retrieval
    python -m audit.report                  # summaries of past runs
    python -m answering.chat                # chat with session and long-term memory

## Layout

    pipeline/     extract.py, chunking.py, embed.py, embed_gemini.py, ingest.py
    answering/    retrieve.py, client.py, schema.py, ask.py
    evaluation/   evaluate.py, rag_eval_questions.md
    audit/        db.py, record.py, report.py, queries/ (the SQLite audit log)
    memory/       store.py, session.py (preferences in memory.db, session in RAM)
    viewer/       api.py, web/ (React page for audit.db)
    tests/        pytest files (run: python -m pytest)
    papers/ index/ .env    your PDFs, the built index, your key (not in git)

Every ask and evaluate run is logged to audit.db (git ignores it). See audit/README.md.

Run every command from this folder with `python -m`, for example `python -m pipeline.ingest`.

## The problem

Phase 1's model knows only its training data. It can't read your papers, and it can't tell you where an answer came from.

## The concepts

- **Extraction:** pull text out of the PDFs (`pipeline/extract.py`). PDFs store layout, not sentences, so the text is messy.
- **Chunking:** split each page into 1,000-character pieces that overlap by 200 (`pipeline/chunking.py`). Chunk size is the main trade-off: small chunks match precisely but lack context, large chunks carry context but blur the match.
- **Embeddings:** turn each chunk into a list of 384 numbers where similar meaning means nearby numbers (`pipeline/embed.py`, the local `all-MiniLM-L6-v2` model). It reads at most 256 tokens, so the ends of 1,000-character chunks are cut off. `pipeline/embed_gemini.py` is the same job through the Gemini API, which has free-tier quotas (1,000 texts per day).
- **Vector similarity:** cosine similarity measures the angle between two vectors (`answering/retrieve.py`). It is a few lines of NumPy.
- **Semantic search:** embed the question, then rank chunks by similarity. It finds meaning, not just matching words.
- **Retrieval and RAG:** give the top 5 chunks to the model with the question, and tell it to answer only from them (`answering/ask.py`).
- **Evaluation:** `evaluation/evaluate.py` scores whether the right paper and page appear in the top k. Recall@k is the share of questions that did. MRR rewards ranking the right chunk higher.

## What it can't do yet

- `ask` forgets every run. `answering.chat` remembers the session and your saved preferences (see memory/README.md).
- Retrieval can miss: wrong chunks in, wrong or missing answer out.
- Reference lists and tables add noise to the index.
- The eval measures retrieval only. It does not yet check whether answers are true or grounded.
- The free Gemini embedding tier allows 1,000 texts per day per model, which is why embeddings run locally. A rate limit has several dimensions (texts per day, texts per minute, tokens per minute), and retrying a request that is too big or over quota only wastes the quota.

## Experiments to try

1. Change chunk size and overlap: `python -m pipeline.ingest --size 500 --overlap 100`, then `python -m evaluation.evaluate`. Compare recall.
2. Swap in another embedding model (`pipeline/embed_gemini.py`, or another sentence-transformers model), re-ingest, re-evaluate.
3. Strip the reference sections before chunking. Does recall rise?
4. Change `TOP_K` in `answering/ask.py` and watch answer quality on the cross-document questions.
5. Replace the NumPy search with a vector database such as Chroma. What does it hide?
