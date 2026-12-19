# LLM Applications

Learn AI engineering fundamentals by building five LLM applications, one per phase.
Each phase starts from scratch in its own folder.

The goal is concepts, not tools. Models change, frameworks come and go, and terms keep appearing.
The problems stay the same. Each phase asks: what problem does this solve, and how?

## Phases

| Phase | Folder | Concept | Status |
|---|---|---|---|
| 1 | `phase-1-research-assistant/` | Structured output | In progress |
| 2 | `phase-2-rag-research-assistant/` | Embeddings, chunking, retrieval, RAG evaluation, memory | Done |
| 3 | `phase-3-tool-agent/` | Tool use, MCP, the agent loop, guardrails | In progress |
| 4 | to be defined | | |
| 5 | to be defined | | |

Each phase folder holds the code, a concepts `README.md`, and a `NOTES.md` learning log.

## Setup

1. Get a Gemini API key from Google AI Studio.
2. `cd phase-1-research-assistant`
3. `cp ../.env.example .env`, then put your key in `.env`.
4. `python3 -m venv .venv && source .venv/bin/activate`
5. `pip install -r requirements.txt`
6. `python ask.py "What is an embedding?"`
