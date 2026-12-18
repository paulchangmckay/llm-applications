SELECT status, COUNT(*) AS runs
FROM runs
GROUP BY status
ORDER BY runs DESC;
