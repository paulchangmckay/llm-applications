SELECT chunk_size, overlap, COUNT(*) AS evaluations,
       ROUND(AVG(recall_at_5), 2) AS avg_recall_at_5,
       ROUND(AVG(mrr), 2) AS avg_mrr
FROM eval_runs
GROUP BY chunk_size, overlap
ORDER BY chunk_size, overlap;
