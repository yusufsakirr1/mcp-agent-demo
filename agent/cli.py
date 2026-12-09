"""Terminal front end for the agent.

    python -m agent.cli             chat with Gemini (needs GEMINI_API_KEY)
    python -m agent.cli --offline   run the scripted demo scenario, no API key or network

Inside the chat: /tools, /resources, /prompts, /prompt NAME key=value ..., /quit.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import threading

from dotenv import load_dotenv
from mcp import MCPError

from agent.llm import OFFLINE_DEMO_REQUEST, GeminiLLM, LLMError, ToolCall, offline_demo_llm
from agent.loop import DEFAULT_MAX_STEPS, Agent, AgentState, TraceEvent
from agent.mcp_client import MCPClient, PromptInfo


async def ask(prompt: str) -> str:
    """Read a line from the terminal without blocking the event loop.

    The read runs on a daemon thread, so Ctrl-C ends the program at once instead
    of waiting for a line that never comes. Raises EOFError when input has ended.
    """
    loop = asyncio.get_running_loop()
    answer: asyncio.Future[str] = loop.create_future()

    def deliver(line: str | None, error: Exception | None) -> None:
        if answer.done():
            return
        if error is not None:
            answer.set_exception(error)
        else:
            answer.set_result(line or "")

    def read() -> None:
        try:
            line, error = input(prompt), None
        except Exception as exc:
            line, error = None, exc
        try:
            loop.call_soon_threadsafe(deliver, line, error)
        except RuntimeError:
            pass  # the program was interrupted and its event loop is already closed

    threading.Thread(target=read, name="terminal-input", daemon=True).start()
    return (await answer).strip()


async def approve_in_terminal(call: ToolCall) -> bool:
    """Ask the person at the terminal whether a sensitive tool call may run.

    Only ``y`` or ``yes`` approves. End of input (Ctrl-D, or stdin is not a terminal)
    counts as a rejection.
    """
    print(f"\n  ! APPROVAL NEEDED: {call.name} {json.dumps(call.arguments)}")
    try:
        return (await ask("  Approve this action? [y/N] ")).lower() in ("y", "yes")
    except EOFError:
        print("\n  No input available; treating this as a rejection.")
        return False


def print_event(event: TraceEvent) -> None:
    """Print one trace event as it happens."""
    if event.kind == "tool_call":
        if event.text:
            print(f"  [step {event.step}] {event.text}")
        print(f"  [step {event.step}] call {event.tool} {json.dumps(event.arguments)}")
    elif event.kind == "tool_result":
        label = "error" if event.is_error else "result"
        print(f"  [step {event.step}] {label}: {json.dumps(event.result)}")
    elif event.kind in ("approved", "rejected"):
        print(f"  [step {event.step}] {event.kind} by human: {event.tool}")
    elif event.kind in ("final_answer", "step_limit"):
        print(f"\nAgent: {event.text}\n")


async def describe_server(mcp: MCPClient) -> None:
    """Print what the server offers, as discovered over MCP."""
    tools = await mcp.list_tools()
    sensitive = await mcp.sensitive_tools()
    print(f"Connected to MCP server '{mcp.server_name}' (protocol {mcp.protocol_version}).")
    print("Tools:")
    for tool in tools:
        marker = "  (needs approval)" if tool.name in sensitive else ""
        print(f"  - {tool.name}{marker}")
    print("Resources: " + ", ".join(resource.uri for resource in await mcp.list_resources()))
    print("Prompts:   " + ", ".join(prompt.name for prompt in await mcp.list_prompts()))
    print()


def prompt_usage(prompt: PromptInfo) -> str:
    """One-line usage for a server prompt, e.g. ``/prompt support_reply order_id=... [tone=...]``."""
    required = "".join(f" {name}=..." for name in prompt.required_arguments)
    optional = "".join(f" [{name}=...]" for name in prompt.optional_arguments)
    return f"/prompt {prompt.name}{required}{optional}"


async def fetch_prompt(mcp: MCPClient, arguments: list[str]) -> str | None:
    """Handle ``/prompt NAME key=value ...``: return the rendered prompt, or print usage and return None.

    The name and the required arguments are checked against the server's prompt
    list first, because the server answers a bad prompt request with an unhelpful error.
    """
    prompts = {prompt.name: prompt for prompt in await mcp.list_prompts()}
    prompt = prompts.get(arguments[0]) if arguments else None
    if prompt is None:
        print("  Usage: " + "\n         ".join(prompt_usage(item) for item in prompts.values()))
        return None
    values = dict(item.split("=", 1) for item in arguments[1:] if "=" in item)
    missing = [name for name in prompt.required_arguments if not values.get(name)]
    if missing:
        print(f"  Missing {', '.join(missing)}. Usage: {prompt_usage(prompt)}")
        return None
    text = await mcp.get_prompt(prompt.name, values)
    print(f"  (prompt from server)\n{text}\n")
    return text


async def run_command(mcp: MCPClient, line: str) -> str | None:
    """Handle a slash command. Returns text to send to the agent, or None."""
    command, *arguments = line.split()
    if command == "/tools":
        for tool in await mcp.list_tools():
            print(f"  {tool.name}: {tool.description}")
    elif command == "/resources":
        for resource in await mcp.list_resources():
            print(f"--- {resource.uri} ---\n{await mcp.read_resource(resource.uri)}")
    elif command == "/prompts":
        for prompt in await mcp.list_prompts():
            print(f"  {prompt_usage(prompt)}   {prompt.description}")
    elif command == "/prompt":
        return await fetch_prompt(mcp, arguments)
    else:
        print("  Commands: /tools, /resources, /prompts, /prompt NAME key=value ..., /quit")
    return None


async def chat(mcp: MCPClient, agent: Agent) -> None:
    """Interactive chat loop."""
    state = AgentState()
    print("Type a request, a /command, or /quit.\n")
    while True:
        try:
            line = await ask("You: ")
        except EOFError:
            return
        if line in ("/quit", "/exit"):
            return
        if not line:
            continue
        try:
            if line.startswith("/"):
                line = await run_command(mcp, line) or ""
                if not line:
                    continue
            state = await agent.run(line, approve=approve_in_terminal, state=state)
        except LLMError as exc:
            print(f"  Model error: {exc}\n")
        except MCPError as exc:
            print(f"  MCP error: {exc}\n")


async def main_async(offline: bool, max_steps: int, show_server_log: bool) -> int:
    """Connect to the server and run either the scripted demo or the chat."""
    if not offline and not os.environ.get("GEMINI_API_KEY"):
        print("GEMINI_API_KEY is not set. Put it in .env, or run the scripted demo: python -m agent.cli --offline")
        return 2

    with open(os.devnull, "w") as devnull:
        async with MCPClient(errlog=sys.stderr if show_server_log else devnull) as mcp:
            await describe_server(mcp)
            if offline:
                print("OFFLINE MODE: a scripted model replays one fixed scenario. No LLM is called.\n")
                print(f"You: {OFFLINE_DEMO_REQUEST}")
                agent = Agent(offline_demo_llm(), mcp, max_steps=max_steps, on_event=print_event)
                await agent.run(OFFLINE_DEMO_REQUEST, approve=approve_in_terminal)
            else:
                llm = GeminiLLM()
                print(f"Model: {llm.model}")
                await chat(mcp, Agent(llm, mcp, max_steps=max_steps, on_event=print_event))
    return 0


def positive_int(text: str) -> int:
    """argparse type for an integer of at least 1."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def main() -> None:
    """Entry point for ``python -m agent.cli``."""
    parser = argparse.ArgumentParser(
        prog="python -m agent.cli", description="Support-desk agent that uses the shop MCP server."
    )
    parser.add_argument("--offline", action="store_true", help="run the scripted demo scenario (no API key)")
    parser.add_argument(
        "--max-steps", type=positive_int, default=DEFAULT_MAX_STEPS, help="maximum model calls per request (at least 1)"
    )
    parser.add_argument("--server-log", action="store_true", help="show the MCP server's log output")
    args = parser.parse_args()
    load_dotenv()
    try:
        code = asyncio.run(main_async(args.offline, args.max_steps, args.server_log))
    except KeyboardInterrupt:
        code = 130
    sys.exit(code)


if __name__ == "__main__":
    main()
