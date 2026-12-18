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

## What surprised me?

## What broke?

## Which questions did retrieval miss, and why?

## What would I change?

## Questions I still have
