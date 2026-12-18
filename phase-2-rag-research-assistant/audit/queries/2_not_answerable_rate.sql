SELECT COUNT(*) AS ok_runs,
       SUM(CASE WHEN answerable = 0 THEN 1 ELSE 0 END) AS not_answerable,
       ROUND(100.0 * SUM(CASE WHEN answerable = 0 THEN 1 ELSE 0 END) / COUNT(*), 1) AS pct_not_answerable
FROM runs
WHERE status = 'ok';
