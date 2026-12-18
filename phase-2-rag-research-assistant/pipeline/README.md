# pipeline/

Turns your PDFs into a searchable index. Run it once, and again whenever you change chunking or the embedding model.

## Run it

From the Phase 2 folder:

    python -m pipeline.ingest
    python -m pipeline.ingest --size 500 --overlap 100    # try other chunk settings

Output: `index/vectors.npy` and `index/chunks.json`.

## The steps, in order

1. `extract.py` reads each PDF in `papers/` and returns the text of each page. `paper_id()` turns a file name like `2601.00183v2_cms-....pdf` into the ID `2601.00183`.
2. `chunking.py` cuts each page into overlapping pieces. Defaults: 1,000 characters with 200 overlap. Each page is chunked on its own, so every chunk has one exact page number.
3. `embed.py` turns each chunk into 384 numbers with the local `all-MiniLM-L6-v2` model. Similar meaning gives nearby numbers.
4. `ingest.py` runs steps 1 to 3 and saves the result.

## Files

| File | Job | Key detail |
|---|---|---|
| `extract.py` | PDF to text, one string per page | Page numbers are the file position, counting from 1. They can differ from the numbers printed on the page. |
| `chunking.py` | Text to overlapping chunks | `CHUNK_SIZE` and `OVERLAP` are plain constants. Whitespace is collapsed. |
| `embed.py` | Text to vectors, locally | The model reads at most 256 tokens, so the end of a long chunk is cut off. No API key or quota. |
| `embed_gemini.py` | The same job through the Gemini API | Not used by default. Kept for comparison. The free tier allows 1,000 texts per day, so it batches and pauses. |
| `ingest.py` | Runs the whole pipeline | Needs PDFs in `papers/`. Exits with a clear message if there are none. |
