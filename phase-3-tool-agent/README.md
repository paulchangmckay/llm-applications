# Phase 3: a research agent with tools

Phase 2 retrieved from four fixed papers. In Phase 3 the model decides what to do. It searches Hugging Face for papers, downloads the ones it picks, indexes them with the Phase 2 pipeline, searches the new index, and answers with citations.

The concept: **tool use**. The model never runs anything. It asks for a tool call, your code decides whether to run it, and the result goes back to the model. The loop repeats until the model answers.

## Run it

From this folder:

    source .venv/bin/activate
    python -m agent.run "Find the original retrieval-augmented generation paper and explain what RAG is"
    python -m agent.run --auto "..."        # no approval prompts; hard limits still apply

First time: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`, then copy `.env.example` to `.env` and add your Gemini key.

Stderr shows each step: `[step 2] download_paper {...} -> ok`. The last line is `audit: run 4635abb8`.

## The tools

| Tool | Runs | Asks you first? |
|---|---|---|
| `hf_fs` | Hugging Face MCP server. Searches papers, models, datasets, docs. Read-only. | No |
| `download_paper(arxiv_id)` | Local. Saves the PDF to `library/papers/`. | **Yes** |
| `index_library()` | Local. Extract, chunk, embed, save to `library/index/`. | **Yes** |
| `search_library(query)` | Local. Top 5 excerpts with paper id and page. | No |
| `list_library()` | Local. What is downloaded and indexed. | No |

The HF server offers more tools. `ALLOWED_MCP_TOOLS` in `agent/mcp_client.py` lists the only one the model may see.

## Hard limits (also in `--auto`)

| Limit | Value |
|---|---|
| Steps per run | 10 |
| Downloads per run | 3 |
| PDF size | 20 MB |
| Download host | `arxiv.org` only, id must match `1234.56789` |
| Tool result size | 8,000 characters, then truncated |

## Files

| File | Job |
|---|---|
| `agent/run.py` | Command line. Connects to HF, runs the loop, logs the run. |
| `agent/loop.py` | The loop. `execute_call` is where every rule applies. |
| `agent/tools.py` | The local tools and the schema Gemini sees for each. |
| `agent/mcp_client.py` | Connects to `https://huggingface.co/mcp`, applies the allowlist. |
| `agent/limits.py` | The hard limits. |
| `pipeline/`, `answering/retrieve.py`, `audit/` | Copied from Phase 2. `audit` gains a `tool_calls` table. |

## Replay a run

    sqlite3 audit.db "select step, tool, status, substr(arguments,1,60) from tool_calls order by rowid"

Statuses: `ok`, `error` (the tool failed), `denied` (you said no), `blocked` (a limit or the allowlist refused).

## Things to try

1. Answer `n` to a download. Watch what the model does next.
2. Ask for something no paper covers. Does it still search the library?
3. Ask for 5 papers. The download limit stops it at 3. How does it react?
4. Compare a `--auto` run with an approved run.
5. Try `cat hf://papers/ID/paper.md` instead of downloading a PDF. What do you lose? (Page numbers.)
