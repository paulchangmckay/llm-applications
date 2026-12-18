SELECT substr(created_at, 1, 16) AS when_utc,
       chunk_size, overlap, n_questions,
       ROUND(recall_at_1, 2) AS r1, ROUND(recall_at_3, 2) AS r3,
       ROUND(recall_at_5, 2) AS r5, ROUND(recall_at_10, 2) AS r10,
       ROUND(mrr, 2) AS mrr
FROM eval_runs
ORDER BY created_at DESC
LIMIT 10;
