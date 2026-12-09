"""MCP client side of the demo: connect to the shop server over stdio and use it.

``MCPClient`` is a thin async wrapper around the official SDK's ``mcp.Client``.
Everything the agent knows about the server (tools, resources, prompts, which
tools are sensitive) is discovered through it at runtime.

``BackgroundSession`` keeps one ``MCPClient`` alive on a private event-loop
thread so synchronous code (the Streamlit app) can use the same session across
reruns.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from collections.abc import Coroutine
from concurrent.futures import Future, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO, TypeVar

from mcp import Client, MCPError, StdioServerParameters, stdio_client
from mcp.types import TextContent, TextResourceContents, Tool

from agent.llm import ToolSpec

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SENSITIVE_TOOLS_URI = "config://sensitive-tools"

T = TypeVar("T")


def default_server_params() -> StdioServerParameters:
    """Parameters that launch the project's own server: ``python -m server.main``.

    The SDK starts the server with a minimal environment, so the server's
    optional ``SHOP_DB_PATH`` setting is passed on explicitly when it is set.
    """
    db_path = os.environ.get("SHOP_DB_PATH")
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "server.main"],
        cwd=PROJECT_ROOT,
        env={"SHOP_DB_PATH": db_path} if db_path else None,
    )


@dataclass(frozen=True)
class ToolResult:
    """Outcome of one tool call: structured data on success, a message on error."""

    is_error: bool
    data: Any = None
    error: str = ""

    def as_observation(self) -> dict[str, Any]:
        """The form handed back to the model: ``{"result": ...}`` or ``{"error": "..."}``."""
        return {"error": self.error} if self.is_error else {"result": self.data}


@dataclass(frozen=True)
class ResourceInfo:
    """A resource listed by the server."""

    uri: str
    name: str
    description: str
    mime_type: str


@dataclass(frozen=True)
class PromptInfo:
    """A prompt template listed by the server, with its argument names."""

    name: str
    description: str
    required_arguments: tuple[str, ...]
    optional_arguments: tuple[str, ...]


class MCPClient:
    """One MCP session with a stdio server. Use as ``async with MCPClient() as mcp``."""

    def __init__(self, params: StdioServerParameters | None = None, errlog: TextIO | None = None) -> None:
        self._params = params or default_server_params()
        self._errlog = errlog
        self._client: Client | None = None

    async def __aenter__(self) -> MCPClient:
        if self._errlog is None:
            client = Client(self._params)
        else:
            client = Client(stdio_client(self._params, errlog=self._errlog))
        self._client = await client.__aenter__()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        client, self._client = self._session, None
        await client.__aexit__(exc_type, exc, tb)

    @property
    def _session(self) -> Client:
        if self._client is None:
            raise RuntimeError("MCPClient is not connected; use it inside 'async with'.")
        return self._client

    @property
    def server_name(self) -> str:
        """Name the server reported during the handshake."""
        info = self._session.server_info
        return info.name if info else "unknown"

    @property
    def protocol_version(self) -> str:
        """MCP protocol version negotiated with the server."""
        return self._session.protocol_version

    @property
    def instructions(self) -> str:
        """Usage instructions the server sent during the handshake, if any."""
        return self._session.instructions or ""

    async def _list_raw_tools(self) -> list[Tool]:
        tools: list[Tool] = []
        cursor: str | None = None
        while True:
            page = await self._session.list_tools(cursor=cursor)
            tools.extend(page.tools)
            cursor = page.next_cursor
            if not cursor:
                return tools

    async def list_tools(self) -> list[ToolSpec]:
        """Ask the server which tools it offers right now."""
        return [
            ToolSpec(name=tool.name, description=tool.description or "", input_schema=tool.input_schema)
            for tool in await self._list_raw_tools()
        ]

    async def sensitive_tools(self) -> set[str]:
        """Names of tools that need human approval, according to the server.

        Combines the server's ``config://sensitive-tools`` resource with the tool
        metadata (``destructiveHint`` annotation or ``_meta.sensitive``); any one
        signal is enough.
        """
        names = {
            tool.name
            for tool in await self._list_raw_tools()
            if (tool.annotations is not None and tool.annotations.destructive_hint)
            or (tool.meta or {}).get("sensitive")
        }
        if any(resource.uri == SENSITIVE_TOOLS_URI for resource in await self.list_resources()):
            listed = json.loads(await self.read_resource(SENSITIVE_TOOLS_URI))
            names.update(str(name) for name in listed)
        return names

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Call a tool. Tool and protocol errors come back as an error result, not an exception."""
        try:
            result = await self._session.call_tool(name, arguments)
        except MCPError as exc:
            return ToolResult(is_error=True, error=str(exc))
        text = "\n".join(block.text for block in result.content if isinstance(block, TextContent))
        if result.is_error:
            return ToolResult(is_error=True, error=text or "The tool reported an error.")
        if result.structured_content is not None:
            return ToolResult(is_error=False, data=result.structured_content)
        return ToolResult(is_error=False, data=text)

    async def list_resources(self) -> list[ResourceInfo]:
        """List the resources the server exposes."""
        result = await self._session.list_resources()
        return [
            ResourceInfo(
                uri=str(resource.uri),
                name=resource.name,
                description=resource.description or "",
                mime_type=resource.mime_type or "",
            )
            for resource in result.resources
        ]

    async def read_resource(self, uri: str) -> str:
        """Read a resource and return its text content."""
        result = await self._session.read_resource(uri)
        return "\n".join(item.text for item in result.contents if isinstance(item, TextResourceContents))

    async def list_prompts(self) -> list[PromptInfo]:
        """List the prompt templates the server exposes."""
        result = await self._session.list_prompts()
        return [
            PromptInfo(
                name=prompt.name,
                description=prompt.description or "",
                required_arguments=tuple(arg.name for arg in prompt.arguments or [] if arg.required),
                optional_arguments=tuple(arg.name for arg in prompt.arguments or [] if not arg.required),
            )
            for prompt in result.prompts
        ]

    async def get_prompt(self, name: str, arguments: dict[str, str]) -> str:
        """Render a prompt template on the server and return its text."""
        result = await self._session.get_prompt(name, arguments)
        return "\n\n".join(
            message.content.text for message in result.messages if isinstance(message.content, TextContent)
        )


class BackgroundSession:
    """One ``MCPClient`` kept open on a dedicated event-loop thread.

    The SDK's client must be entered and exited by the same asyncio task, and
    Streamlit re-runs the script on a fresh thread for every interaction. So a
    single long-lived task on a private loop owns the connection, and callers
    hand it coroutines with ``run()`` from any thread.
    """

    def __init__(self, params: StdioServerParameters | None = None) -> None:
        self._params = params
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="mcp-session", daemon=True)
        self._connected: Future[MCPClient] = Future()
        self._owner: Future[None] | None = None
        self._stop: asyncio.Event | None = None

    def start(self, timeout: float = 30.0) -> MCPClient:
        """Start the thread, launch the server and return the connected client."""
        self._thread.start()
        self._owner = asyncio.run_coroutine_threadsafe(self._own_connection(), self._loop)
        return self._connected.result(timeout=timeout)

    @property
    def client(self) -> MCPClient:
        """The connected client (available after ``start()``)."""
        return self._connected.result(timeout=0)

    async def _own_connection(self) -> None:
        self._stop = asyncio.Event()
        try:
            async with MCPClient(self._params) as client:
                self._connected.set_result(client)
                await self._stop.wait()
        except BaseException as exc:
            if not self._connected.done():
                self._connected.set_exception(exc)
            raise

    def run(self, coroutine: Coroutine[Any, Any, T]) -> T:
        """Run a coroutine on the session's loop and wait for its result.

        Raises RuntimeError when the session is not running (never started, or closed),
        instead of waiting forever on a loop that will not run the coroutine.
        """
        if not self._thread.is_alive() or self._loop.is_closed():
            coroutine.close()
            raise RuntimeError("The MCP session is not running.")
        return asyncio.run_coroutine_threadsafe(coroutine, self._loop).result()

    def close(self, timeout: float = 10.0) -> None:
        """Close the MCP session (stopping the server), stop the thread and close its loop."""
        if self._owner is None or not self._thread.is_alive():
            return
        if self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
        try:
            self._owner.result(timeout=timeout)
        except TimeoutError:
            # The session did not shut down in time: cancel its task so the client's
            # cleanup (which stops the server process) still runs before the loop stops.
            self._owner.cancel()
            wait([self._owner], timeout=timeout)
        except Exception:
            # The connection already failed (for example the server died); it is closed either way.
            pass
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=timeout)
            if not self._thread.is_alive():
                self._loop.close()
