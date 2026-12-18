# tests/

Automatic checks for the parts that must be exactly right. A wrong chunk boundary or a wrong metric would quietly mislead you.

## Run them

From the Phase 2 folder:

    python -m pytest -q

All 55 should pass in about 10 seconds.

## Files

| File | Checks |
|---|---|
| `test_chunking.py` | Chunk sizes and overlap, one chunk for short text, no chunks for empty text, chunks never cross pages, `paper_id` drops the version and title |
| `test_retrieve.py` | Cosine similarity ignores vector length, `top_k` ranks best first, a missing index raises an error |
| `test_embed.py` | The local model returns 384 numbers per text, and similar meaning scores higher than unrelated text. The model loads from your Hugging Face cache. |
| `test_embed_gemini.py` | The Gemini embedding backend batches by count and token budget, pauses between batches, and retries only on a 429. Uses a fake client, so no network and no API key. |
| `test_audit.py` | Database setup, append-only triggers, foreign keys, recording functions, safe wrappers, report queries. Uses a temporary database. |
| `test_ask.py` | Prompt building, hidden audit fields not printed, usage and finish-reason helpers |
| `test_ingest.py` | Index metadata |
| `test_evaluate.py` | Question-file parsing, hit ranking, recall@k and MRR, and that your real file parses to 56 questions with 46 scored |

## Notes

- None of the tests call the Gemini API.
- If you edit `rag_eval_questions.md` and change its question count, `test_real_question_file_parses_to_56_questions_46_scored` will fail. Update its numbers on purpose.
