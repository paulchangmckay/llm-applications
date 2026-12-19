"""Run the research agent on one task.

From the Phase 3 folder:
    python -m agent.run "Find papers on retrieval-augmented generation and summarize the main idea"
    python -m agent.run --auto "..."     # no approval prompts; hard limits still apply
"""

import argparse
import asyncio
import json
import sys
import time

from agent.limits import MAX_DOWNLOADS, MAX_PDF_BYTES, MAX_STEPS
from agent.loop import run_agent
from agent.mcp_client import open_hf
from agent.tools import LOCAL_TOOLS, Context
from answering.client import make_client
from audit import log_run_safely

MODEL = "gemini-3.5-flash-lite"
PROMPT_VERSION = "agent-v1"  # bump when SYSTEM_INSTRUCTION changes

SYSTEM_INSTRUCTION = (
    "You are a research agent. To answer a question about the research literature: "
    "1) search for papers with hf_fs (for example cmd 'search' with args ['hf://papers', 'your query', '--limit', '5']); "
    "2) pick only the most relevant papers, since downloads are limited; "
    "3) call download_paper with each arXiv id, then index_library once; "
    "4) call search_library, more than once if needed, and answer ONLY from the excerpts it returns. "
    "Cite every claim as 'arxiv-id p.page'. If a tool is denied or blocked, adapt and say what you could not do. "
    f"Limits: {MAX_STEPS} steps, {MAX_DOWNLOADS} downloads, {MAX_PDF_BYTES // (1024 * 1024)} MB per PDF."
)


def ask_user(name: str, args: dict) -> bool:
    reply = input(f"\nAgent wants to run {name} {json.dumps(args)}. Allow? [y/n] ")
    return reply.strip().lower() in ("y", "yes")


async def main_async(task: str, auto: bool) -> int:
    client = make_client()
    started = time.perf_counter()
    ctx = Context()
    approve = (lambda name, args: True) if auto else ask_user
    async with open_hf() as (mcp_decls, mcp_call):
        result = await run_agent(
            task, client=client, model=MODEL, system_instruction=SYSTEM_INSTRUCTION,
            local=LOCAL_TOOLS, mcp=mcp_decls, ctx=ctx, mcp_call=mcp_call, approve=approve,
            on_event=lambda text: print(text, file=sys.stderr),
        )
    run = {
        "question": task, "status": result.status, "error_message": result.error,
        "raw_response": result.final_text, "generation_model": MODEL,
        "prompt_version": PROMPT_VERSION, "prompt": SYSTEM_INSTRUCTION,
        "prompt_tokens": result.prompt_tokens, "output_tokens": result.output_tokens,
        "total_ms": round((time.perf_counter() - started) * 1000),
    }
    run_id = log_run_safely(run, [], tool_calls=result.tool_calls)
    if run_id:
        print(f"audit: run {run_id[:8]} ({result.steps} steps, {len(result.tool_calls)} tool calls)", file=sys.stderr)
    if result.final_text:
        print(result.final_text)
        return 0
    print(f"No answer: {result.error}", file=sys.stderr)
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Research agent with tool access.")
    parser.add_argument("task", nargs="+", help="what you want the agent to find out")
    parser.add_argument("--auto", action="store_true", help="skip approval prompts (hard limits still apply)")
    args = parser.parse_args()
    return asyncio.run(main_async(" ".join(args.task), args.auto))


if __name__ == "__main__":
    sys.exit(main())
