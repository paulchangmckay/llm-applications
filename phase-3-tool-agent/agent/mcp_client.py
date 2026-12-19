"""Connect to the Hugging Face MCP server and expose only the tools we allow."""

from contextlib import asynccontextmanager

from mcp import Client

HF_MCP_URL = "https://huggingface.co/mcp"

# Read-only discovery. The server also offers other tools (whoami, repo details,
# and, with a token, jobs and sandboxes). The model never sees anything not listed here.
ALLOWED_MCP_TOOLS = {"hf_fs"}


class McpToolError(Exception):
    """The MCP server reported that a tool call failed."""


def result_text(result) -> str:
    """Flatten an MCP tool result into plain text. Raises if the server flagged an error,
    so the loop logs the call as 'error' and still shows the model the message."""
    text = "\n".join(
        block.text for block in result.content if getattr(block, "type", "") == "text"
    )
    if result.is_error:
        raise McpToolError(text)
    return text


@asynccontextmanager
async def open_hf(url: str = HF_MCP_URL):
    """Yield (declarations, call). declarations: name -> (description, json_schema)."""
    async with Client(url) as client:
        listed = await client.list_tools()
        declarations = {
            tool.name: (tool.description or "", tool.input_schema)
            for tool in listed.tools
            if tool.name in ALLOWED_MCP_TOOLS
        }

        async def call(name: str, arguments: dict) -> str:
            return result_text(await client.call_tool(name, arguments))

        yield declarations, call
