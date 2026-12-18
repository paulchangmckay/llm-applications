SELECT COUNT(*) AS answerable_runs,
       SUM(c.cited) AS rank1_cited,
       ROUND(100.0 * SUM(c.cited) / COUNT(*), 1) AS pct_rank1_cited
FROM retrieved_chunks AS c
JOIN runs AS r ON r.run_id = c.run_id
WHERE c.rank = 1 AND r.status = 'ok' AND r.answerable = 1;
