"""Ask a question about the research papers. Retrieval first, then a structured answer."""

import sys

from google.genai import errors, types

from answering.client import make_client
from pipeline.embed import embed_texts
from answering.retrieve import load_index, top_k
from answering.schema import ResearchAnswer

MODEL = "gemini-3.5-flash-lite"
TOP_K = 5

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
    try:
        query_vector = embed_texts([question])[0]
        hits = top_k(query_vector, matrix, chunks, TOP_K)
        response = client.models.generate_content(
            model=MODEL,
            contents=build_prompt(question, hits),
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
