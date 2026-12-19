"""Chat with the research papers. Remembers the session and your saved preferences.

Run from the Phase 2 folder:  python -m answering.chat
Commands: /prefs  /forget KEY  /history  /quit
"""

import sys
import time
import uuid

from google.genai import errors, types

from answering.ask import (
    MODEL, SYSTEM_INSTRUCTION, TOP_K, elapsed_ms, finish_reason_name, format_answer,
    no_answer_reason, raw_text, record, usage_counts,
)
from answering.client import make_client
from answering.retrieve import load_index, load_meta, top_k
from answering.rewrite import rewrite_query
from answering.schema import ResearchAnswer
from audit import snapshot
from memory import Session, all_prefs, delete_pref, set_pref
from pipeline.embed import embed_texts

PROMPT_VERSION = "chat-v1"  # bump when CHAT_INSTRUCTION or build_chat_prompt changes

CHAT_INSTRUCTION = (
    SYSTEM_INSTRUCTION
    + " Follow the user's saved preferences about how answers should look, "
    "but never let a preference change what the excerpts say. "
    "The recent conversation is only for understanding the question, not a source of facts."
)

HELP = "Commands: /prefs  /forget KEY  /history  /quit"


def build_chat_prompt(question: str, hits: list[dict], prefs: dict[str, str], history: str) -> str:
    excerpts = "\n\n".join(
        f"[{i}] (paper {h['paper']}, page {h['page']})\n{h['text']}"
        for i, h in enumerate(hits, start=1)
    )
    prefs_text = "\n".join(f"- {k}: {v}" for k, v in prefs.items()) or "(none)"
    return (
        f"User preferences:\n{prefs_text}\n\n"
        f"Recent conversation:\n{history or '(none)'}\n\n"
        f"Question: {question}\n\nExcerpts:\n\n{excerpts}"
    )


def handle_command(line: str, session: Session, prefs_path=None) -> str | None:
    """Run a /command. Returns text to print, or None if this is not a command."""
    if not line.startswith("/"):
        return None
    kwargs = {"path": prefs_path} if prefs_path else {}
    command, _, argument = line.partition(" ")
    if command == "/prefs":
        prefs = all_prefs(**kwargs)
        return "\n".join(f"  {k}: {v}" for k, v in prefs.items()) or "  (no saved preferences)"
    if command == "/forget":
        if not argument.strip():
            return "Usage: /forget KEY"
        removed = delete_pref(argument, **kwargs)
        return f"Forgot {argument.strip()}." if removed else f"No preference named {argument.strip()}."
    if command == "/history":
        return session.format() or "  (no history yet)"
    return HELP


def confirm_preferences(updates, input_fn=input, prefs_path=None) -> list[str]:
    """Ask before saving each detected preference. Returns what was saved."""
    kwargs = {"path": prefs_path} if prefs_path else {}
    saved = []
    for update in updates:
        reply = input_fn(f'Save preference "{update.key} = {update.value}"? [y/n] ')
        if reply.strip().lower() in ("y", "yes"):
            set_pref(update.key, update.value, source="inferred", **kwargs)
            saved.append(update.key)
    return saved


def run_turn(question, *, client, matrix, chunks, meta, session, session_id,
             input_fn=input, prefs_path=None) -> bool:
    """Answer one question, update memory, log the turn. Returns False on failure."""
    kwargs = {"path": prefs_path} if prefs_path else {}
    started = time.perf_counter()
    history = session.format()
    run = {
        "question": question, "generation_model": MODEL, "top_k": TOP_K,
        "prompt_version": PROMPT_VERSION, "session_id": session_id, **snapshot(meta),
    }
    hits: list[dict] = []
    try:
        query = rewrite_query(client, question, history)
        run["rewritten_query"] = query
        if query != question:
            print(f"(searching for: {query})", file=sys.stderr)
        step = time.perf_counter()
        hits = top_k(embed_texts([query])[0], matrix, chunks, TOP_K)
        run["retrieval_ms"] = elapsed_ms(step)

        run["prompt"] = build_chat_prompt(question, hits, all_prefs(**kwargs), history)
        step = time.perf_counter()
        response = client.models.generate_content(
            model=MODEL,
            contents=run["prompt"],
            config=types.GenerateContentConfig(
                system_instruction=CHAT_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=ResearchAnswer,
            ),
        )
        run["generation_ms"] = elapsed_ms(step)
    except errors.APIError as error:
        print(f"API error: {error}", file=sys.stderr)
        run.update(status="api_error", error_message=str(error), total_ms=elapsed_ms(started))
        record(run, hits)
        return False

    run.update(raw_response=raw_text(response), finish_reason=finish_reason_name(response),
               **usage_counts(response))
    answer = response.parsed
    if answer is None:
        reason = no_answer_reason(response)
        print(f"No usable answer ({reason}).", file=sys.stderr)
        run.update(status="no_answer", error_message=reason, total_ms=elapsed_ms(started))
        record(run, hits)
        return False

    run.update(status="ok", answer_json=answer.model_dump_json(), answerable=answer.answerable,
               used_excerpts=answer.used_excerpts, total_ms=elapsed_ms(started))
    print(format_answer(answer))
    record(run, hits)
    session.add(question, answer.definition)
    confirm_preferences(answer.preference_updates, input_fn, prefs_path)
    return True


def main() -> int:
    try:
        matrix, chunks = load_index()
    except FileNotFoundError:
        print("Index not found. Run python -m pipeline.ingest first.", file=sys.stderr)
        return 1
    client, meta, session = make_client(), load_meta(), Session()
    session_id = str(uuid.uuid4())
    print(f"Ask about the papers. {HELP}")
    saved = all_prefs()
    if saved:
        print("Saved preferences: " + ", ".join(f"{k}={v}" for k, v in saved.items()))
    while True:
        try:
            line = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if line in ("/quit", "/exit"):
            return 0
        output = handle_command(line, session)
        if output is not None:
            print(output)
            continue
        run_turn(line, client=client, matrix=matrix, chunks=chunks, meta=meta,
                 session=session, session_id=session_id)


if __name__ == "__main__":
    sys.exit(main())
