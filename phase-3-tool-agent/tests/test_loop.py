import asyncio
from types import SimpleNamespace

from google.genai import types

from agent.loop import execute_call, run_agent
from agent.tools import LOCAL_TOOLS, Context, ToolSpec


def call_response(name, args):
    content = types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(name=name, args=args))])
    return SimpleNamespace(candidates=[SimpleNamespace(content=content)], usage_metadata=None, text=None)


def text_response(text):
    content = types.Content(role="model", parts=[types.Part(text=text)])
    return SimpleNamespace(candidates=[SimpleNamespace(content=content)], usage_metadata=None, text=text)


class FakeClient:
    def __init__(self, *responses):
        self.queue, self.contents = list(responses), []
        self.models = self

    def generate_content(self, model, contents, config):
        self.contents.append(list(contents))
        return self.queue.pop(0)


def echo_tool(gated=False, func=None):
    return {"echo": ToolSpec("echo", "echo", {"type": "object", "properties": {}}, func or (lambda ctx, **a: f"echoed {a}"), gated)}


async def no_mcp(name, args):
    return f"mcp:{name}"


def run(task, client, local, mcp=None, approve=lambda n, a: True, max_steps=10):
    return asyncio.run(run_agent(task, client=client, model="m", system_instruction="s", local=local,
                                 mcp=mcp or {}, ctx=Context(), mcp_call=no_mcp, approve=approve, max_steps=max_steps))


def test_loop_runs_a_tool_then_returns_the_final_answer():
    client = FakeClient(call_response("echo", {"x": "1"}), text_response("done"))
    result = run("task", client, echo_tool())
    assert result.status == "ok" and result.final_text == "done" and result.steps == 2
    assert result.tool_calls[0]["tool"] == "echo" and result.tool_calls[0]["status"] == "ok"
    sent = client.contents[1][-1].parts[0].function_response
    assert sent.name == "echo" and "echoed" in sent.response["result"]


def test_loop_stops_at_the_step_cap():
    client = FakeClient(*[call_response("echo", {}) for _ in range(5)])
    result = run("task", client, echo_tool(), max_steps=3)
    assert result.status == "no_answer" and result.steps == 3 and "3 steps" in result.error
    assert len(result.tool_calls) == 3


def test_a_tool_error_goes_back_to_the_model_and_the_loop_continues():
    def boom(ctx, **a):
        raise ValueError("kaput")
    client = FakeClient(call_response("echo", {}), text_response("recovered"))
    result = run("task", client, echo_tool(func=boom))
    assert result.status == "ok" and result.tool_calls[0]["status"] == "error"
    assert "kaput" in client.contents[1][-1].parts[0].function_response.response["result"]


def test_denied_gated_tool_does_not_run_and_model_is_told():
    ran = []
    client = FakeClient(call_response("echo", {}), text_response("ok without it"))
    result = run("task", client, echo_tool(gated=True, func=lambda ctx, **a: ran.append(1) or "x"),
                 approve=lambda n, a: False)
    assert ran == [] and result.tool_calls[0]["status"] == "denied"
    assert "denied" in client.contents[1][-1].parts[0].function_response.response["result"].lower()


def test_unknown_tool_is_blocked():
    status, text = asyncio.run(execute_call("rm_rf", {}, local=echo_tool(), mcp={}, ctx=Context(),
                                            mcp_call=no_mcp, approve=lambda n, a: True))
    assert status == "blocked" and "Unknown tool" in text


def test_mcp_tool_not_in_the_allowlist_is_never_called():
    called = []

    async def spy(name, args):
        called.append(name)
        return "x"
    status, _ = asyncio.run(execute_call("hf_whoami", {}, local={}, mcp={"hf_fs": ("d", {})}, ctx=Context(),
                                         mcp_call=spy, approve=lambda n, a: True))
    assert status == "blocked" and called == []


def test_mcp_tool_in_the_allowlist_is_called_and_truncated():
    async def big(name, args):
        return "y" * 20000
    status, text = asyncio.run(execute_call("hf_fs", {}, local={}, mcp={"hf_fs": ("d", {})}, ctx=Context(),
                                            mcp_call=big, approve=lambda n, a: True))
    assert status == "ok" and "truncated" in text and len(text) < 9000


def test_limit_error_becomes_a_blocked_result():
    from agent.limits import LimitError

    def refuse(ctx, **a):
        raise LimitError("download limit reached")
    status, text = asyncio.run(execute_call("echo", {}, local=echo_tool(func=refuse), mcp={}, ctx=Context(),
                                            mcp_call=no_mcp, approve=lambda n, a: True))
    assert status == "blocked" and "limit" in text


def test_real_local_tools_all_declare_a_schema():
    for spec in LOCAL_TOOLS.values():
        assert spec.parameters["type"] == "object"
