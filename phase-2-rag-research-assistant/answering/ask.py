"""Ask a question about the research papers. Retrieval first, then a structured answer."""

import sys
import time

from google.genai import errors, types

from answering.client import make_client
from answering.retrieve import load_index, load_meta, top_k
from answering.schema import ResearchAnswer
from audit import log_run_safely, snapshot
from pipeline.embed import embed_texts

MODEL = "gemini-3.5-flash-lite"
TOP_K = 5
PROMPT_VERSION = "2026-12-17-v1"  # bump when SYSTEM_INSTRUCTION or build_prompt changes

SYSTEM_INSTRUCTION = (
    "You are a research assistant answering questions about physics papers. "
    "Answer only from the numbered excerpts you are given. "
    "If the excerpts do not contain the answer, say so and leave sources empty. "
    "Cite every excerpt you rely on as 'paper-id p.page'. Be accurate."
)

USAGE = 'Usage: python -m answering.ask "your question"'


def build_prompt(question: str, hits: list[dict]) -> str:
    excerpts = "\n\n".join(
        f"[{i}] (paper {h['paper']}, page {h['page']})\n{h['text']}"
        for i, h in enumerate(hits, start=1)
    )
    return f"Question: {question}\n\nExcerpts:\n\n{excerpts}"


def format_answer(answer: ResearchAnswer) -> str:
    """What the user sees. The audit fields (answerable, used_excerpts) stay hidden."""
    limitations = "\n".join(f"  - {item}" for item in answer.limitations)
    follow_ups = "\n".join(
        f"  {i}. {q}" for i, q in enumerate(answer.follow_up_questions, start=1)
    )
    sources = "\n".join(f"  - {item}" for item in answer.sources) or "  (none)"
    return (
        f"DEFINITION\n{answer.definition}\n\n"
        f"CONCRETE EXAMPLE\n{answer.concrete_example}\n\n"
        f"LIMITATIONS\n{limitations}\n\n"
        f"SUGGESTED FOLLOW-UP QUESTIONS\n{follow_ups}\n\n"
        f"SOURCES\n{sources}"
    )


def no_answer_reason(response) -> str:
    if response.candidates and response.candidates[0].finish_reason:
        return f"finish reason: {response.candidates[0].finish_reason}"
    feedback = response.prompt_feedback
    if feedback and feedback.block_reason:
        return f"blocked: {feedback.block_reason}"
    return "reason unknown"


def elapsed_ms(since: float) -> int:
    return round((time.perf_counter() - since) * 1000)


def usage_counts(response) -> dict:
    usage = response.usage_metadata
    return {
        "prompt_tokens": getattr(usage, "prompt_token_count", None),
        "output_tokens": getattr(usage, "candidates_token_count", None),
        "thinking_tokens": getattr(usage, "thoughts_token_count", None),
    }


def finish_reason_name(response) -> str | None:
    if response.candidates and response.candidates[0].finish_reason:
        return response.candidates[0].finish_reason.name
    return None


def raw_text(response) -> str | None:
    try:
        return response.text
    except Exception:
        return None


def record(run: dict, hits: list[dict]) -> None:
    """Log the run, then print its short id on stderr. Never changes the result."""
    run_id = log_run_safely(run, hits)
    if run_id:
        print(f"audit: run {run_id[:8]}", file=sys.stderr)


def main() -> int:
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        print(USAGE, file=sys.stderr)
        return 1

    try:
        matrix, chunks = load_index()
    except FileNotFoundError:
        print("Index not found. Run ingest.py first.", file=sys.stderr)
        return 1

    client = make_client()
    started = time.perf_counter()
    run = {
        "question": question,
        "generation_model": MODEL,
        "top_k": TOP_K,
        "prompt_version": PROMPT_VERSION,
        **snapshot(load_meta()),
    }
    hits: list[dict] = []
    try:
        step = time.perf_counter()
        query_vector = embed_texts([question])[0]
        hits = top_k(query_vector, matrix, chunks, TOP_K)
        run["retrieval_ms"] = elapsed_ms(step)

        run["prompt"] = build_prompt(question, hits)
        step = time.perf_counter()
        response = client.models.generate_content(
            model=MODEL,
            contents=run["prompt"],
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=ResearchAnswer,
            ),
        )
        run["generation_ms"] = elapsed_ms(step)
    except errors.APIError as error:
        print(f"API error: {error}", file=sys.stderr)
        run.update(status="api_error", error_message=str(error), total_ms=elapsed_ms(started))
        record(run, hits)
        return 1

    run.update(
        raw_response=raw_text(response),
        finish_reason=finish_reason_name(response),
        **usage_counts(response),
    )
    answer = response.parsed
    if answer is None:
        reason = no_answer_reason(response)
        print(f"No usable answer ({reason}).", file=sys.stderr)
        run.update(status="no_answer", error_message=reason, total_ms=elapsed_ms(started))
        record(run, hits)
        return 1

    run.update(
        status="ok",
        answer_json=answer.model_dump_json(),
        answerable=answer.answerable,
        used_excerpts=answer.used_excerpts,
        total_ms=elapsed_ms(started),
    )
    print(format_answer(answer))
    record(run, hits)
    return 0


if __name__ == "__main__":
    sys.exit(main())
