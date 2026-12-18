# answering/

Answers a question from the retrieved chunks. This is the "ask" half of the system.

## Run it

From the Phase 2 folder:

    python -m answering.ask "What makes an event semi-merged?"

You get five sections: Definition, Concrete Example, Limitations, Suggested Follow-up Questions, and Sources.

## What happens on each question

1. `ask.py` loads the index. If it is missing, it tells you to run `python -m pipeline.ingest`.
2. It embeds your question with `pipeline/embed.py`.
3. `retrieve.py` ranks every chunk by cosine similarity to the question and returns the top 5.
4. `ask.py` builds a prompt: your question plus the 5 excerpts, each labeled with paper and page.
5. It sends the prompt to Gemini with the answer schema. Gemini must reply in that shape.
6. It prints the answer.

## Files

| File | Job | Key detail |
|---|---|---|
| `ask.py` | The command-line program | `TOP_K = 5` and `MODEL` are constants at the top. The system instruction tells the model to answer only from the excerpts, cite them, and say "not found" if they don't contain the answer. |
| `retrieve.py` | Search | `cosine_scores` measures the angle between vectors. `top_k` returns the best matches with scores. `load_index` reads `index/`. |
| `schema.py` | The answer's shape | `ResearchAnswer` has `definition`, `concrete_example`, `limitations`, `follow_up_questions` (exactly 3) and `sources`. Field descriptions are sent to the model as instructions. |
| `client.py` | Creates the Gemini client | Reads `GEMINI_API_KEY` from `.env`. Only generation uses it. Embeddings run locally. |

## Errors

Each prints one line and exits with code 1: no question, missing index, missing key, API error, or no usable answer.

## Known limits

- Sources show the PDF file position (`p.2`), which can differ from the printed page number.
- The model sometimes says "not found" even when the excerpts contain the answer. Retrieval and generation are separate steps that can each fail.
