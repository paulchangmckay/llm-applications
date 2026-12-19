from types import SimpleNamespace

import pytest

from agent.mcp_client import ALLOWED_MCP_TOOLS, McpToolError, result_text


def block(text):
    return SimpleNamespace(type="text", text=text)


def test_text_blocks_are_joined():
    assert result_text(SimpleNamespace(content=[block("a"), block("b")], is_error=False)) == "a\nb"


def test_server_errors_raise_so_the_call_is_logged_as_an_error():
    with pytest.raises(McpToolError, match="bad arguments"):
        result_text(SimpleNamespace(content=[block("bad arguments")], is_error=True))


def test_only_read_only_discovery_is_allowed():
    assert ALLOWED_MCP_TOOLS == {"hf_fs"}
