# Phase 1 Research Assistant Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A command-line research assistant that sends a question to Gemini and prints a structured answer: Definition, Concrete Example, Limitations, Suggested Follow-up Questions.

**Architecture:** `schema.py` defines a Pydantic model. `ask.py` passes it to Gemini as `response_schema`, receives a typed object, and prints it. No frameworks.

**Tech Stack:** Python 3.14, `google-genai`, `pydantic`, `python-dotenv`.

Spec: `docs/superpowers/specs/2026-12-16-phase-1-research-assistant-design.md`

## Global Constraints

- Tier 0 (prototype): security floor only.
- Raw `google-genai` SDK. No frameworks.
- Default model: `gemini-3.5-flash-lite` (constant `MODEL` at top of `ask.py`). `gemini-2.5-flash` returns 404.
- CLI: one question per run, `python ask.py "What is an embedding?"`.
- No tests this session (user decision). Verification is by running the CLI.
- No retries, memory, tools, streaming or raw-text fallback.
- `.env` is gitignored. Never commit a key. No absolute user paths in tracked files.
- Errors exit 1 with a one-line message: missing key, empty question, API error, no usable answer.

## File Structure

| File | Responsibility |
|---|---|
| `README.md` | Root roadmap, 5 phases, how to run |
| `.env.example` | Key placeholder (committed) |
| `phase-1-research-assistant/schema.py` | `ResearchAnswer` model |
| `phase-1-research-assistant/ask.py` | CLI: read question, call API, print answer |
| `phase-1-research-assistant/requirements.txt` | Dependencies |
| `phase-1-research-assistant/README.md` | Concepts for this phase |
| `phase-1-research-assistant/NOTES.md` | Learning log template |

All paths below are relative to the repo root, `~/Desktop/LLM_Applications`.

---

### Task 1: Repo scaffold and dependencies

**Files:**
- Create: `.env.example`, `README.md`, `phase-1-research-assistant/requirements.txt`
- Already exists: `.gitignore`, `phase-1-research-assistant/.env` (ignored)

**Interfaces:**
- Produces: a venv at `phase-1-research-assistant/.venv` (gitignored) with the three packages installed.

- [ ] **Step 1: Write `.env.example`**

```
GEMINI_API_KEY=your-key-here
```

- [ ] **Step 2: Write `phase-1-research-assistant/requirements.txt`**

```
google-genai>=3.11
pydantic>=2.14
python-dotenv>=1.2
```

- [ ] **Step 3: Write root `README.md`**

```markdown
# LLM Applications

Learn AI engineering fundamentals by building five LLM applications, one per phase.
Each phase starts from scratch in its own folder.

The goal is concepts, not tools. Models change, frameworks come and go, and terms keep appearing.
The problems stay the same. Each phase asks: what problem does this solve, and how?

## Phases

| Phase | Folder | Concept | Status |
|---|---|---|---|
| 1 | `phase-1-research-assistant/` | Structured output | In progress |
| 2 | to be defined | | |
| 3 | to be defined | | |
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
```

- [ ] **Step 4: Create the venv and install**

Run: `cd phase-1-research-assistant && python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt && .venv/bin/pip list | grep -iE "google-genai|pydantic|dotenv"`
Expected: three lines listing `google-genai`, `pydantic`, `python-dotenv`.

- [ ] **Step 5: Confirm `.env` and `.venv` are ignored**

Run: `cd .. && git status --short`
Expected: lists `.env.example`, `README.md`, `phase-1-research-assistant/requirements.txt`. Does NOT list `.env` or `.venv`.

- [ ] **Step 6: Commit**

```bash
git add .env.example README.md phase-1-research-assistant/requirements.txt
git commit -m "chore: scaffold repo, roadmap and Phase 1 dependencies"
```

---

### Task 2: Schema and CLI

**Files:**
- Create: `phase-1-research-assistant/schema.py`, `phase-1-research-assistant/ask.py`

**Interfaces:**
- Produces: `schema.ResearchAnswer` with fields `definition: str`, `concrete_example: str`, `limitations: list[str]`, `follow_up_questions: list[str]` (exactly 3).
- Produces: `ask.main() -> int` (exit code), `ask.format_answer(answer: ResearchAnswer) -> str`, `ask.no_answer_reason(response) -> str`.

- [ ] **Step 1: Write `schema.py`**

```python
from pydantic import BaseModel, Field


class ResearchAnswer(BaseModel):
    """The four-part answer the model must return.

    The descriptions below are sent to the model with the schema.
    They work as instructions for each field.
    """

    definition: str = Field(
        description="A clear, accurate definition in two to four sentences. Plain language."
    )
    concrete_example: str = Field(
        description="One concrete, specific example that shows the concept in use."
    )
    limitations: list[str] = Field(
        description="Known limits, caveats or common misunderstandings. Two to four short items."
    )
    follow_up_questions: list[str] = Field(
        min_length=3,
        max_length=3,
        description="Exactly three questions a curious learner should ask next.",
    )
```

- [ ] **Step 2: Write `ask.py`**

```python
"""Ask a technical question. Get a structured answer from Gemini."""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from schema import ResearchAnswer

MODEL = "gemini-3.5-flash-lite"

SYSTEM_INSTRUCTION = (
    "You are a research assistant explaining technical concepts to a motivated learner. "
    "Be accurate. Say so when unsure."
)

USAGE = 'Usage: python ask.py "your question"'


def format_answer(answer: ResearchAnswer) -> str:
    limitations = "\n".join(f"  - {item}" for item in answer.limitations)
    follow_ups = "\n".join(
        f"  {i}. {q}" for i, q in enumerate(answer.follow_up_questions, start=1)
    )
    return (
        f"DEFINITION\n{answer.definition}\n\n"
        f"CONCRETE EXAMPLE\n{answer.concrete_example}\n\n"
        f"LIMITATIONS\n{limitations}\n\n"
        f"SUGGESTED FOLLOW-UP QUESTIONS\n{follow_ups}"
    )


def no_answer_reason(response) -> str:
    if response.candidates and response.candidates[0].finish_reason:
        return f"finish reason: {response.candidates[0].finish_reason}"
    feedback = response.prompt_feedback
    if feedback and feedback.block_reason:
        return f"blocked: {feedback.block_reason}"
    return "reason unknown"


def main() -> int:
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        print(USAGE, file=sys.stderr)
        return 1

    load_dotenv(Path(__file__).parent / ".env")
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("GEMINI_API_KEY is missing. Copy .env.example to .env and add your key.", file=sys.stderr)
        return 1

    client = genai.Client(api_key=api_key)
    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=question,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=ResearchAnswer,
            ),
        )
    except errors.APIError as error:
        print(f"API error: {error}", file=sys.stderr)
        return 1

    answer = response.parsed
    if answer is None:
        print(f"No usable answer ({no_answer_reason(response)}).", file=sys.stderr)
        return 1

    print(format_answer(answer))
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 3: Run the happy path**

Run: `cd phase-1-research-assistant && .venv/bin/python ask.py "What is an embedding?"; echo "exit=$?"`
Expected: four labeled sections (DEFINITION, CONCRETE EXAMPLE, LIMITATIONS, SUGGESTED FOLLOW-UP QUESTIONS), exactly 3 numbered follow-ups, `exit=0`.

- [ ] **Step 4: Run the error paths**

Run: `.venv/bin/python ask.py; echo "exit=$?"`
Expected: `Usage: python ask.py "your question"`, `exit=1`.

Run: `GEMINI_API_KEY= .venv/bin/python ask.py "x"; echo "exit=$?"`
Expected: `GEMINI_API_KEY is missing. ...`, `exit=1`.

Run: `GEMINI_API_KEY=bad .venv/bin/python ask.py "x"; echo "exit=$?"`
Expected: a line starting `API error:`, `exit=1`.

- [ ] **Step 5: Commit**

```bash
git add phase-1-research-assistant/schema.py phase-1-research-assistant/ask.py
git commit -m "feat: add structured-output research assistant CLI"
```

---

### Task 3: Phase docs

**Files:**
- Create: `phase-1-research-assistant/README.md`, `phase-1-research-assistant/NOTES.md`

- [ ] **Step 1: Write `phase-1-research-assistant/README.md`**

```markdown
# Phase 1: Research Assistant

Ask a technical question. Get four parts back: Definition, Concrete Example, Limitations, Suggested Follow-up Questions.

## Run it

See the root `README.md` for setup. Then:

    python ask.py "What is an embedding?"

## The problem

Programs need predictable data. A model replies in free text. If you ask it nicely for four sections, it will often comply, and sometimes it won't. Your code then breaks in ways you can't predict.

## The concept: structured output

You give the API a schema: a description of the exact shape you want. The API constrains the model's reply to that shape. Your code receives a typed object, not text to parse.

In this project:

- `schema.py` defines the shape as a Pydantic model.
- `ask.py` passes it as `response_schema` and reads `response.parsed`.
- Each field's `description` is sent to the model. It works as an instruction for that field.
- `min_length=3, max_length=3` on the follow-ups makes "exactly three" a rule, not a request.

This idea works on any provider. Names differ. The problem and the fix stay the same.

## What it can't do yet

- It knows only its training data. It can't read your documents or the web.
- It can't cite sources or check its own facts.
- It forgets everything between runs.
- A schema guarantees the shape of the answer, not that the answer is true.

These limits lead to Phase 2.

## Suggested exercise: the `--naive` flag

Add a `--naive` flag, about 15 lines:

1. Send a prompt-only request: "reply in JSON with keys definition, concrete_example, limitations, follow_up_questions".
2. Parse the reply text with `json.loads`.
3. Run it 20 times. Log each failure: markdown fences, missing keys, extra text.
4. Compare with the schema version. Write what you found in `NOTES.md`.
```

- [ ] **Step 2: Write `phase-1-research-assistant/NOTES.md`**

```markdown
# Phase 1 Notes

My learning log. Write in your own words.

## What surprised me?

## What broke?

## What would I change?

## Questions I still have

## `--naive` experiment results (optional)
```

- [ ] **Step 3: Check for placeholders**

Run: `grep -rnE "TBD|TODO|implement later" phase-1-research-assistant/README.md README.md; echo "grep-exit=$?"`
Expected: no matches, `grep-exit=1`.

- [ ] **Step 4: Commit**

```bash
git add phase-1-research-assistant/README.md phase-1-research-assistant/NOTES.md
git commit -m "docs: add Phase 1 concepts README and notes template"
```

---

### Task 4: Final check and push

- [ ] **Step 1: Confirm no secrets are tracked**

Run: `git ls-files | grep -E "(^|/)\.env$"; git grep -nE "AQ\.[A-Za-z0-9]{20,}" ; echo "done"`
Expected: no matches, then `done`.

- [ ] **Step 2: Confirm clean state**

Run: `git status --short && git log --oneline`
Expected: empty status, commits for spec, scaffold, CLI and docs.

- [ ] **Step 3: Push (ask the user first)**

The repo is public. Ask for an explicit yes, then run: `git push -u origin main`
Expected: branch `main` created on `origin`.
