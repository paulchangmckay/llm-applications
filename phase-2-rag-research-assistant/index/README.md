# index/

The search index. It is generated, so git ignores everything here except this README.

## Contents

| File | What it holds |
|---|---|
| `vectors.npy` | One row of numbers per chunk. With the current setup the shape is (358, 384): 358 chunks, 384 numbers each. |
| `chunks.json` | The matching chunk text, paper ID and page number. Row N of `vectors.npy` belongs to chunk N here. |

## Build or rebuild it

From the Phase 2 folder:

    python -m pipeline.ingest

It is safe to delete this folder's files at any time. Ingest rebuilds them in seconds.

## Rebuild when

- You add, remove or change a PDF in `papers/`.
- You change chunk size or overlap.
- You change the embedding model. Vectors from different models are not comparable, so never mix them.

`python -m answering.ask` and `python -m evaluation.evaluate` stop with "Index not found. Run ingest.py first." if these files are missing.
