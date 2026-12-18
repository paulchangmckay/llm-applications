SELECT ROUND(AVG(total_ms)) AS avg_total_ms,
       ROUND(AVG(retrieval_ms)) AS avg_retrieval_ms,
       ROUND(AVG(generation_ms)) AS avg_generation_ms,
       ROUND(AVG(prompt_tokens)) AS avg_prompt_tokens,
       ROUND(AVG(output_tokens)) AS avg_output_tokens
FROM runs
WHERE status = 'ok';
