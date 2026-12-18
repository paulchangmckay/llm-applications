# Phase 2 Notes

My learning log. Write in your own words.

## Baseline results

Chunk size / overlap: 1000 / 200. Embedding model: all-MiniLM-L6-v2 (local). Output of `python -m evaluation.evaluate`:

    358 chunks in index; 46 questions scored

    type               n    R@1    R@3    R@5   R@10     MRR
    ALL               46   0.33   0.52   0.59   0.70    0.44
    comparison         4   0.50   0.50   0.75   0.75    0.56
    conceptual        13   0.23   0.38   0.38   0.62    0.33
    factual           11   0.27   0.45   0.45   0.55    0.38
    multi-hop          3   0.00   0.67   1.00   1.00    0.31
    numeric           10   0.40   0.60   0.70   0.80    0.51
    table              5   0.60   0.80   0.80   0.80    0.67

    19 of the 46 questions had no right page in the top 5.

## How the pipeline flows

I learned that the sequential process flows very logically.

Preparing the index:

1. It takes the source material and prepares it.
2. It chunks it based on provided criteria.
3. It takes those chunks and turns them into vectors, based on semantic similarities.
4. It stores all the chunks and vectors in an index, so that it can find the right answers.

Answering a question:

1. The user's question is turned into a vector.
2. The vectors are matched.
3. `retrieve.py` finds the chunk using the index.

## Scoring and ranking chunks

I also learned how chunks get scored and ranked, so that the answers are not always limited to a single chunk.

The search ranks the chunks, but the model ultimately decides which to use based on the question.

## Chunk overlap and duplication

I also learned that the overlap configuration can cause overlapping chunks to be scored too close together. That makes the knowledge pool less diverse. It can create "duplication" of knowledge in what is returned.

## What surprised me?

## What broke?

## Which questions did retrieval miss, and why?

## What would I change?

## Questions I still have
