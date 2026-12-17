# Phase 1: Research Assistant — Design

Date: 2026-12-16
Tier: 0 (prototype). No real data, one developer. Security floor only: no secrets in code or in the public repo.

## Project context

`LLM_Applications` is a learning project with 5 phases. Each phase is a separate application, started from scratch in its own folder. The goal is to learn AI-engineering concepts (the problems and how they are solved), not tools. Models, frameworks and terms change. The problems stay.

Each phase folder holds code, a concepts `README.md`, and a `NOTES.md` learning log.

## Phase 1 goal

A command-line research assistant. You ask a technical question. It answers in four fixed sections:

1. Definition
2. Concrete Example
3. Limitations
4. Suggested Follow-up Questions

**Concept taught:** reliable structured output. The program gets a typed object from the model, not free text it has to parse.

## Decisions

| Topic | Decision |
|---|---|
| Language | Python |
| LLM | Gemini, through the raw `google-genai` SDK. No frameworks. |
| Interface | CLI, one question per run: `python ask.py "What is an embedding?"` |
| Structured output | Schema-enforced: Pydantic model passed as `response_schema` |
| Scope this session | Repo scaffold and Phase 1 code. No tests yet. |
| Default model | `gemini-3.5-flash-lite` (`gemini-2.5-flash` returns 404 for new users, verified 2026-12-16), set as a constant at the top of `ask.py` |

## Layout

```
LLM_Applications/
├── README.md                # 5-phase roadmap, how to run
├── .gitignore
├── .env.example
├── docs/superpowers/specs/  # design docs
└── phase-1-research-assistant/
    ├── ask.py
    ├── schema.py
    ├── requirements.txt
    ├── README.md
    └── NOTES.md
```

## Flow

1. `ask.py` reads the question from the command line.
2. It loads `GEMINI_API_KEY` from `.env`.
3. It calls `client.models.generate_content` with `response_mime_type="application/json"` and `response_schema=ResearchAnswer`.
4. The SDK returns a parsed `ResearchAnswer`.
5. `ask.py` prints four labeled sections.

## Schema (`schema.py`)

`ResearchAnswer` has four fields:

- `definition`: string
- `concrete_example`: string
- `limitations`: list of strings
- `follow_up_questions`: list of exactly 3 strings

Each field has a `description`. The descriptions act as instructions to the model. The README explains this.

## Prompt

System instruction: "You are a research assistant explaining technical concepts to a motivated learner. Be accurate. Say so when unsure." The question is the user message.

## Errors

- Missing key: one-line message that points to `.env.example`.
- Empty question: print usage and exit 1.
- API error: print the message and exit 1. No retries in Phase 1.
- No usable answer (`response.parsed` is `None`, for example a safety block or cut-off output): print a one-line message with the finish or block reason and exit 1. No raw-text fallback.

## Out of scope for Phase 1

No memory, tools, documents, streaming or tests.

## Deferred experiment: `--naive` flag

Add later, after the schema version works. About 15 lines.

- `--naive` sends a prompt-only request: "reply in JSON with these four keys".
- It parses the text by hand.
- Run it many times and log the failures (markdown fences, missing keys, extra text).
- Compare against the schema version.
- Record the findings in `NOTES.md`.

The Phase 1 README lists this as a suggested exercise.

## Repo hygiene (public repo)

- `.env` is gitignored. Only `.env.example` is committed.
- No absolute user paths in tracked files.
- No API keys in code, docs or commit messages.

## Docs content

**Phase 1 `README.md`:**
- The problem: free text is unreliable for programs.
- The concept: structured output.
- How the code shows it.
- Limits: the model knows only its training data. It cannot cite sources or check facts. This leads to Phase 2.
- Suggested exercise: the `--naive` flag.

**`NOTES.md`:** a blank template with prompts such as "What surprised me?", "What broke?", "What would I change?".

## Roadmap (root README)

Phase 1 is defined here. Phases 2 to 5 are listed as "to be defined". Each is designed when you reach it.
