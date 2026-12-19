"""The agent loop: ask the model, run the tools it requests, send results back, repeat.

Gemini's automatic function calling is switched off, so this code is the loop.
Every tool call passes through execute_call, which is where the rules live:
the allowlist, the approval gate, the hard limits, and error handling.
"""

import json
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from google.genai import errors, types

from agent.limits import MAX_STEPS, LimitError, truncate
from agent.tools import Context, ToolSpec

PREVIEW_CHARS = 500


@dataclass
class AgentResult:
    status: str  # ok | no_answer | api_error
    final_text: str | None = None
    error: str | None = None
    steps: int = 0
    tool_calls: list[dict] = field(default_factory=list)
    prompt_tokens: int = 0
    output_tokens: int = 0


def declarations(local: dict[str, ToolSpec], mcp: dict[str, tuple[str, dict]]) -> list[types.FunctionDeclaration]:
    found = [
        types.FunctionDeclaration(name=s.name, description=s.description, parameters_json_schema=s.parameters)
        for s in local.values()
    ]
    found += [
        types.FunctionDeclaration(name=name, description=desc, parameters_json_schema=schema)
        for name, (desc, schema) in mcp.items()
    ]
    return found


async def execute_call(name: str, args: dict, *, local: dict[str, ToolSpec], mcp: dict,
                       ctx: Context, mcp_call: Callable[[str, dict], Awaitable[str]],
                       approve: Callable[[str, dict], bool]) -> tuple[str, str]:
    """Run one requested tool. Returns (status, text). Never raises."""
    if name not in local and name not in mcp:
        return "blocked", f"Unknown tool '{name}'. Available: {sorted([*local, *mcp])}"
    try:
        if name in local:
            spec = local[name]
            if spec.gated and not approve(name, args):
                return "denied", "The user denied this action. Choose another approach or explain what you need."
            return "ok", truncate(spec.func(ctx, **args))
        return "ok", truncate(await mcp_call(name, args))
    except LimitError as error:
        return "blocked", f"Blocked by a limit: {error}"
    except Exception as error:  # a tool failure goes back to the model, not up the stack
        return "error", f"{type(error).__name__}: {error}"


async def run_agent(task: str, *, client, model: str, system_instruction: str,
                    local: dict[str, ToolSpec], mcp: dict, ctx: Context,
                    mcp_call: Callable[[str, dict], Awaitable[str]],
                    approve: Callable[[str, dict], bool], max_steps: int = MAX_STEPS,
                    on_event: Callable[[str], None] = lambda text: None) -> AgentResult:
    result = AgentResult(status="no_answer")
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        tools=[types.Tool(function_declarations=declarations(local, mcp))],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    contents = [types.Content(role="user", parts=[types.Part(text=task)])]

    for step in range(1, max_steps + 1):
        result.steps = step
        try:
            response = client.models.generate_content(model=model, contents=contents, config=config)
        except errors.APIError as error:
            result.status, result.error = "api_error", str(error)
            return result
        usage = response.usage_metadata
        result.prompt_tokens += getattr(usage, "prompt_token_count", 0) or 0
        result.output_tokens += getattr(usage, "candidates_token_count", 0) or 0

        if not response.candidates or not response.candidates[0].content:
            result.error = "the model returned no content"
            return result
        content = response.candidates[0].content
        calls = [p.function_call for p in (content.parts or []) if p.function_call]
        if not calls:
            result.final_text, result.status = response.text, "ok"
            return result

        contents.append(content)  # keeps the model's own call (and any thought signature) intact
        replies = []
        for seq, call in enumerate(calls):
            args = dict(call.args or {})
            started = time.perf_counter()
            status, text = await execute_call(call.name, args, local=local, mcp=mcp, ctx=ctx,
                                              mcp_call=mcp_call, approve=approve)
            result.tool_calls.append({
                "step": step, "seq": seq, "tool": call.name, "arguments": json.dumps(args),
                "status": status, "result_preview": text[:PREVIEW_CHARS],
                "duration_ms": round((time.perf_counter() - started) * 1000),
            })
            on_event(f"[step {step}] {call.name} {json.dumps(args)[:120]} -> {status}")
            replies.append(types.Part.from_function_response(name=call.name, response={"result": text}))
        contents.append(types.Content(role="user", parts=replies))

    result.error = f"stopped after {max_steps} steps without a final answer"
    return result
