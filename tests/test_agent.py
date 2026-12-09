"""Agent loop tests: a ScriptedLLM drives the real MCP server over stdio.

No API key and no network are needed. Each test starts its own server
subprocess with a temporary database (the ``server_params`` fixture).
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import streamlit as st
from google import genai
from google.genai import types as genai_types
from mcp import MCPError, StdioServerParameters
from streamlit.testing.v1 import AppTest

from agent import cli
from agent.llm import (
    OFFLINE_DEMO_ORDER_ID,
    OFFLINE_DEMO_REQUEST,
    GeminiLLM,
    LLMError,
    LLMResponse,
    Message,
    ScriptedLLM,
    ToolCall,
    ToolSpec,
    offline_demo_llm,
    to_gemini_schema,
)
from agent.loop import READ_RESOURCE_TOOL, REJECTED_MESSAGE, Agent, AgentState
from agent.mcp_client import BackgroundSession, MCPClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SERVER_TOOLS = {"search_orders", "get_order", "check_refund_eligibility", "create_refund"}


def call(name: str, call_id: str = "c1", **arguments: Any) -> LLMResponse:
    """A scripted model step that requests one tool call."""
    return LLMResponse(tool_calls=[ToolCall(id=call_id, name=name, arguments=arguments)])


def kinds(state: AgentState) -> list[str]:
    return [event.kind for event in state.trace]


def tool_results(state: AgentState) -> list[dict[str, Any]]:
    return [event.result for event in state.trace if event.kind == "tool_result" and event.result is not None]


class RecordingLLM(ScriptedLLM):
    """A ScriptedLLM that remembers which tools it was offered."""

    def __init__(self, steps: list[Any]) -> None:
        super().__init__(steps)
        self.offered: list[ToolSpec] = []

    async def complete(self, messages: Any, tools: Any, system: str) -> LLMResponse:
        self.offered = list(tools)
        return await super().complete(messages, tools, system)


@pytest.mark.asyncio
async def test_client_discovers_tools_resources_and_prompts(server_params: StdioServerParameters) -> None:
    async with MCPClient(server_params) as mcp:
        tools = await mcp.list_tools()
        resources = await mcp.list_resources()
        prompts = await mcp.list_prompts()
        sensitive = await mcp.sensitive_tools()
        prompt_text = await mcp.get_prompt("support_reply", {"order_id": "ORD-1001", "tone": "formal"})

    assert {tool.name for tool in tools} == SERVER_TOOLS
    assert all(tool.input_schema["type"] == "object" for tool in tools)
    assert {resource.uri for resource in resources} == {"policy://refunds", "config://sensitive-tools"}
    assert [prompt.name for prompt in prompts] == ["support_reply"]
    assert prompts[0].required_arguments == ("order_id",)
    assert sensitive == {"create_refund"}
    assert "ORD-1001" in prompt_text and "formal" in prompt_text


@pytest.mark.asyncio
async def test_tool_schemas_come_from_the_server_at_runtime(server_params: StdioServerParameters) -> None:
    llm = RecordingLLM([LLMResponse(text="Hello.")])
    async with MCPClient(server_params) as mcp:
        state = await Agent(llm, mcp).run("hi")

    offered = {tool.name: tool for tool in llm.offered}
    assert set(offered) == SERVER_TOOLS | {READ_RESOURCE_TOOL}
    assert set(offered["create_refund"].input_schema["required"]) == {"order_id", "amount", "reason"}
    assert "policy://refunds" in offered[READ_RESOURCE_TOOL].input_schema["properties"]["uri"]["enum"]
    assert state.status == "done" and state.final_text == "Hello."
    assert kinds(state) == ["user_message", "final_answer"]


@pytest.mark.asyncio
async def test_multi_step_run_records_a_trace(server_params: StdioServerParameters) -> None:
    llm = ScriptedLLM(
        [
            call("search_orders", "c1", customer_email="ada@example.com"),
            call("get_order", "c2", order_id="ORD-1002"),
            call(READ_RESOURCE_TOOL, "c3", uri="policy://refunds"),
            call("check_refund_eligibility", "c4", order_id="ORD-1002"),
            LLMResponse(text="ORD-1002 is outside the refund window."),
        ]
    )
    async with MCPClient(server_params) as mcp:
        state = await Agent(llm, mcp).run("Can Ada get a refund for her cable?")

    assert state.status == "done"
    assert state.steps == 5
    assert kinds(state) == ["user_message"] + ["tool_call", "tool_result"] * 4 + ["final_answer"]
    assert [event.step for event in state.trace] == [0, 1, 1, 2, 2, 3, 3, 4, 4, 5]
    search, order, policy, eligibility = (result["result"] for result in tool_results(state))
    assert search["count"] == 2
    assert order["item"] == "USB-C charging cable"
    assert "Refund policy" in policy["text"]
    assert eligibility["eligible"] is False
    assert [message.role for message in state.messages] == ["user"] + ["assistant", "tool"] * 4 + ["assistant"]


@pytest.mark.asyncio
async def test_sensitive_tool_waits_for_approval_then_runs(server_params: StdioServerParameters) -> None:
    llm = ScriptedLLM(
        [
            call("create_refund", "c1", order_id="ORD-1001", amount=129.90, reason="Defective item"),
            call("get_order", "c2", order_id="ORD-1001"),
            LLMResponse(text="Refund issued."),
        ]
    )
    async with MCPClient(server_params) as mcp:
        agent = Agent(llm, mcp)
        state = await agent.start("Refund ORD-1001")

        assert state.status == "awaiting_approval"
        assert state.pending is not None and state.pending.name == "create_refund"
        assert kinds(state) == ["user_message", "tool_call", "approval_required"]
        untouched = await mcp.call_tool("get_order", {"order_id": "ORD-1001"})
        assert untouched.data["status"] == "delivered"

        state = await agent.resume(state, approved=True)

    assert state.status == "done" and state.pending is None
    assert kinds(state)[3:] == ["approved", "tool_result", "tool_call", "tool_result", "final_answer"]
    refund, order = (result["result"] for result in tool_results(state))
    assert refund["amount"] == 129.90
    assert order["status"] == "refunded"


@pytest.mark.asyncio
async def test_rejected_sensitive_tool_is_never_executed(server_params: StdioServerParameters) -> None:
    asked: list[ToolCall] = []

    def reject(tool_call: ToolCall) -> bool:
        asked.append(tool_call)
        return False

    llm = ScriptedLLM(
        [
            call("create_refund", "c1", order_id="ORD-1001", amount=50.0, reason="Goodwill gesture"),
            LLMResponse(text="The refund was not approved."),
        ]
    )
    async with MCPClient(server_params) as mcp:
        state = await Agent(llm, mcp).run("Refund ORD-1001", approve=reject)
        order = await mcp.call_tool("get_order", {"order_id": "ORD-1001"})

    assert [tool_call.name for tool_call in asked] == ["create_refund"]
    assert kinds(state) == ["user_message", "tool_call", "approval_required", "rejected", "tool_result", "final_answer"]
    assert tool_results(state) == [{"error": REJECTED_MESSAGE}]
    assert state.messages[-2].result == {"error": REJECTED_MESSAGE}
    assert order.data["status"] == "delivered"


@pytest.mark.asyncio
async def test_sensitive_tool_is_rejected_without_an_approval_callback(server_params: StdioServerParameters) -> None:
    llm = ScriptedLLM(
        [
            call("create_refund", "c1", order_id="ORD-1004", amount=42.0, reason="Changed mind"),
            LLMResponse(text="Not refunded."),
        ]
    )
    async with MCPClient(server_params) as mcp:
        state = await Agent(llm, mcp).run("Refund ORD-1004")
        order = await mcp.call_tool("get_order", {"order_id": "ORD-1004"})

    assert "rejected" in kinds(state) and "approved" not in kinds(state)
    assert order.data["status"] == "processing"


@pytest.mark.asyncio
async def test_approval_callback_may_be_async(server_params: StdioServerParameters) -> None:
    async def approve(tool_call: ToolCall) -> bool:
        return tool_call.arguments["amount"] <= 50

    llm = ScriptedLLM(
        [
            call("create_refund", "c1", order_id="ORD-1004", amount=42.0, reason="Order cancelled by customer"),
            LLMResponse(text="Refunded."),
        ]
    )
    async with MCPClient(server_params) as mcp:
        state = await Agent(llm, mcp).run("Refund ORD-1004", approve=approve)

    assert "approved" in kinds(state)
    assert tool_results(state)[0]["result"]["order_status"] == "refunded"


@pytest.mark.asyncio
async def test_tool_errors_are_returned_to_the_model(server_params: StdioServerParameters) -> None:
    seen: list[dict[str, Any]] = []

    def final(messages: Any) -> LLMResponse:
        seen.extend(message.result for message in messages if message.role == "tool")
        return LLMResponse(text="I could not complete that.")

    llm = ScriptedLLM(
        [
            call("get_order", "c1", order_id="ORD-9999"),
            call("search_orders", "c2", limit=500),
            call("create_refund", "c3", order_id="ORD-1001", amount=9999.0, reason="Too much"),
            final,
        ]
    )
    async with MCPClient(server_params) as mcp:
        state = await Agent(llm, mcp).run("Do three impossible things", approve=lambda _: True)

    assert state.status == "done"
    errors = [event for event in state.trace if event.kind == "tool_result"]
    assert [event.is_error for event in errors] == [True, True, True]
    assert "not found" in errors[0].result["error"]
    assert "limit" in errors[1].result["error"]
    assert "exceeds the order total" in errors[2].result["error"]
    assert seen == [event.result for event in errors]


@pytest.mark.asyncio
async def test_step_limit_stops_the_loop(server_params: StdioServerParameters) -> None:
    llm = ScriptedLLM([call("get_order", f"c{i}", order_id="ORD-1003") for i in range(10)])
    async with MCPClient(server_params) as mcp:
        state = await Agent(llm, mcp, max_steps=3).run("Loop forever")

    assert state.status == "step_limit"
    assert state.steps == 3 and llm.remaining == 7
    assert kinds(state).count("tool_result") == 3
    assert kinds(state)[-1] == "step_limit"
    assert "3 steps" in state.final_text


@pytest.mark.asyncio
async def test_offline_demo_scenario_end_to_end(server_params: StdioServerParameters) -> None:
    async with MCPClient(server_params) as mcp:
        approved = await Agent(offline_demo_llm(), mcp).run(OFFLINE_DEMO_REQUEST, approve=lambda _: True)
        again = await Agent(offline_demo_llm(), mcp).run(OFFLINE_DEMO_REQUEST, approve=lambda _: True)

    assert approved.status == "done" and approved.steps == 4
    assert [event.tool for event in approved.trace if event.kind == "tool_call"] == [
        "get_order",
        "check_refund_eligibility",
        "create_refund",
    ]
    assert "Refund #1 of 129.90" in approved.final_text
    assert again.steps == 3 and "already been refunded" in again.final_text
    assert OFFLINE_DEMO_ORDER_ID in again.final_text


@pytest.mark.asyncio
async def test_offline_demo_scenario_when_rejected(server_params: StdioServerParameters) -> None:
    async with MCPClient(server_params) as mcp:
        state = await Agent(offline_demo_llm(), mcp).run(OFFLINE_DEMO_REQUEST, approve=lambda _: False)

    assert state.status == "done"
    assert "was not issued" in state.final_text and "rejected" in state.final_text


@pytest.mark.asyncio
async def test_conversation_continues_across_turns(server_params: StdioServerParameters) -> None:
    llm = ScriptedLLM(
        [call("get_order", "c1", order_id="ORD-1003"), LLMResponse(text="Shipped."), LLMResponse(text="Bye.")]
    )
    async with MCPClient(server_params) as mcp:
        agent = Agent(llm, mcp)
        state = await agent.run("Where is ORD-1003?")
        state = await agent.run("Thanks", state=state)

    roles = [message.role for message in state.messages]
    assert roles == ["user", "assistant", "tool", "assistant", "user", "assistant"]
    assert state.final_text == "Bye." and state.steps == 1


@pytest.mark.asyncio
async def test_scripted_llm_rejects_unknown_tools_and_runs_out(server_params: StdioServerParameters) -> None:
    async with MCPClient(server_params) as mcp:
        with pytest.raises(LLMError, match="does not offer"):
            await Agent(ScriptedLLM([call("delete_everything")]), mcp).run("hi")
        with pytest.raises(LLMError, match="no steps left"):
            await Agent(ScriptedLLM([]), mcp).run("hi")


def test_background_session_serves_synchronous_callers(server_params: StdioServerParameters) -> None:
    """The Streamlit path: one session on a background loop, used from plain sync code."""
    session = BackgroundSession(server_params)
    mcp = session.start()
    try:
        agent = Agent(offline_demo_llm(), mcp)
        state = session.run(agent.start(OFFLINE_DEMO_REQUEST))
        assert state.status == "awaiting_approval"
        state = session.run(agent.resume(state, approved=True))
        assert state.status == "done" and "Refund #1" in state.final_text
        assert session.run(mcp.call_tool("get_order", {"order_id": OFFLINE_DEMO_ORDER_ID})).data["status"] == "refunded"
    finally:
        session.close()


def test_streamlit_app_pauses_for_approval_and_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Drive app.py headlessly in offline mode: run the scenario, see the approval gate, approve."""
    monkeypatch.setenv("SHOP_DB_PATH", str(tmp_path / "shop.db"))
    monkeypatch.setenv("GEMINI_API_KEY", "")  # an empty value keeps the app in offline mode, .env or not

    def click(app: AppTest, label: str) -> AppTest:
        return next(button for button in app.button if button.label == label).click().run()

    try:
        app = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=60).run()
        assert not app.exception
        assert "create_refund - needs approval" in [expander.label for expander in app.expander]

        app = click(app, "Run the scripted scenario")
        labels = [expander.label for expander in app.expander]
        assert "Tool call: get_order - ok" in labels
        assert "Tool call: create_refund - waiting for approval" in labels
        assert {"Approve", "Reject"} <= {button.label for button in app.button}

        app = click(app, "Approve")
        assert not app.exception
        assert "Tool call: create_refund - ok (approved)" in [expander.label for expander in app.expander]
        assert "Refund #1 of 129.90" in app.chat_message[-1].markdown[0].value
    finally:
        st.cache_resource.clear()  # closes the app's MCP session and stops its server


def test_mcp_schemas_convert_to_gemini_function_declarations() -> None:
    """Offline check of the Gemini request building; no API call is made."""
    schema = {
        "type": "object",
        "title": "search_ordersArguments",
        "properties": {
            "customer_email": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
                "description": "Exact customer email to filter by.",
                "title": "Customer Email",
            },
            "amount": {"type": "number", "exclusiveMinimum": 0, "description": "Refund amount."},
            "limit": {"type": "integer", "default": 10, "minimum": 1, "maximum": 50},
        },
        "required": ["amount"],
    }
    supported = frozenset({"type", "properties", "required", "description", "minimum", "maximum", "anyOf", "enum"})
    assert to_gemini_schema(schema, supported) == {
        "type": "object",
        "properties": {
            "customer_email": {"type": "string", "description": "Exact customer email to filter by."},
            "amount": {"type": "number", "description": "Refund amount."},
            "limit": {"type": "integer", "minimum": 1, "maximum": 50},
        },
        "required": ["amount"],
    }

    llm = GeminiLLM(model="test-model", api_key="not-a-real-key")
    (declaration,) = llm.function_declarations([ToolSpec("search_orders", "Search orders.", schema)])
    assert declaration.name == "search_orders"
    assert set(declaration.parameters.properties) == {"customer_email", "amount", "limit"}
    assert declaration.parameters.required == ["amount"]

    contents = llm.contents(
        [
            Message(role="user", text="Where is ORD-1003?"),
            Message(role="assistant", tool_calls=[ToolCall("local-1-0", "get_order", {"order_id": "ORD-1003"})]),
            Message(
                role="tool", tool_call_id="local-1-0", tool_name="get_order", result={"result": {"status": "shipped"}}
            ),
        ]
    )
    assert [content.role for content in contents] == ["user", "model", "user"]
    assert contents[1].parts[0].function_call.name == "get_order"
    response = contents[2].parts[0].function_response
    assert response.name == "get_order" and response.id is None
    assert response.response == {"result": {"status": "shipped"}}


@pytest.mark.asyncio
async def test_paused_state_resumed_by_a_new_agent_still_gates_the_next_sensitive_call(
    server_params: StdioServerParameters,
) -> None:
    """The gate must not fail open for an Agent that has not loaded the sensitive-tool set yet."""
    two_refunds = LLMResponse(
        tool_calls=[
            ToolCall(id="a", name="create_refund", arguments={"order_id": "ORD-1001", "amount": 10.0, "reason": "One"}),
            ToolCall(id="b", name="create_refund", arguments={"order_id": "ORD-1004", "amount": 10.0, "reason": "Two"}),
        ]
    )
    llm = ScriptedLLM([two_refunds, LLMResponse(text="Done.")])
    async with MCPClient(server_params) as mcp:
        state = await Agent(llm, mcp).start("Refund both")
        assert state.pending is not None and state.pending.id == "a"

        state = await Agent(llm, mcp).resume(state, approved=True)

        assert state.status == "awaiting_approval"
        assert state.pending is not None and state.pending.id == "b"
        second = await mcp.call_tool("get_order", {"order_id": "ORD-1004"})
        assert second.data["status"] == "processing"

        state = await Agent(llm, mcp).resume(state, approved=False)

    assert state.status == "done"
    assert kinds(state)[2:] == [
        "tool_call",
        "approval_required",
        "approved",
        "tool_result",
        "approval_required",
        "rejected",
        "tool_result",
        "final_answer",
    ]


@pytest.mark.asyncio
async def test_resource_protocol_error_is_returned_to_the_model(
    server_params: StdioServerParameters, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = ScriptedLLM([call(READ_RESOURCE_TOOL, "c1", uri="policy://refunds"), LLMResponse(text="Could not read it.")])
    async with MCPClient(server_params) as mcp:
        read_resource = mcp.read_resource

        async def broken_read(uri: str) -> str:
            if uri == "policy://refunds":
                raise MCPError(-32603, f"cannot read {uri}")
            return await read_resource(uri)

        monkeypatch.setattr(mcp, "read_resource", broken_read)
        state = await Agent(llm, mcp).run("Read the policy")

    assert state.status == "done"
    assert tool_results(state) == [{"error": "cannot read policy://refunds"}]


@pytest.mark.asyncio
async def test_step_limit_message_names_actions_from_the_last_step(server_params: StdioServerParameters) -> None:
    llm = ScriptedLLM([call("create_refund", "c1", order_id="ORD-1001", amount=129.90, reason="Defective item")])
    async with MCPClient(server_params) as mcp:
        state = await Agent(llm, mcp, max_steps=1).run("Refund ORD-1001", approve=lambda _: True)

    assert state.status == "step_limit"
    assert tool_results(state)[0]["result"]["order_status"] == "refunded"
    assert state.final_text == (
        "Stopped after 1 steps without a final answer. Tool calls from the last step: create_refund (executed)."
    )


@pytest.mark.asyncio
async def test_gemini_transport_failure_becomes_llm_error() -> None:
    """No network: the client is pointed at a closed local port, so the request cannot connect."""
    llm = GeminiLLM(model="test-model", api_key="not-a-real-key")
    llm._client = genai.Client(
        api_key="not-a-real-key", http_options=genai_types.HttpOptions(base_url="http://127.0.0.1:9", timeout=5000)
    )
    with pytest.raises(LLMError, match="Could not reach the Gemini API"):
        await llm.complete([Message(role="user", text="hi")], [], "system")


def test_background_session_close_releases_the_loop_and_fails_fast_afterwards(
    server_params: StdioServerParameters,
) -> None:
    session = BackgroundSession(server_params)
    mcp = session.start()
    assert session.run(mcp.list_prompts())[0].name == "support_reply"
    session.close()

    assert session._loop.is_closed() and not session._thread.is_alive()
    with pytest.raises(RuntimeError, match="not running"):
        session.run(mcp.list_tools())
    session.close()  # closing twice is harmless


@pytest.mark.asyncio
async def test_terminal_approval_treats_end_of_input_as_rejection(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def no_input(prompt: str) -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", no_input)
    refund = ToolCall(id="c1", name="create_refund", arguments={"order_id": "ORD-1001"})
    assert await cli.approve_in_terminal(refund) is False
    assert "treating this as a rejection" in capsys.readouterr().out

    monkeypatch.setattr("builtins.input", lambda prompt: " YES ")
    assert await cli.approve_in_terminal(refund) is True
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    assert await cli.approve_in_terminal(refund) is False


def run_cli(tmp_path: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    """Run ``python -m agent.cli`` with closed stdin and a temporary database."""
    return subprocess.run(
        [sys.executable, "-m", "agent.cli", *arguments],
        cwd=PROJECT_ROOT,
        env={**os.environ, "SHOP_DB_PATH": str(tmp_path / "shop.db")},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_offline_cli_without_input_ends_cleanly_and_issues_no_refund(tmp_path: Path) -> None:
    result = run_cli(tmp_path, "--offline")

    assert result.returncode == 0, result.stderr
    assert "Traceback" not in result.stderr
    assert "rejected by human: create_refund" in result.stdout
    assert "was not issued" in result.stdout
    with sqlite3.connect(tmp_path / "shop.db") as conn:
        assert conn.execute("SELECT count(*) FROM refunds").fetchone() == (0,)


def test_cli_rejects_a_step_limit_below_one(tmp_path: Path) -> None:
    result = run_cli(tmp_path, "--offline", "--max-steps", "0")

    assert result.returncode == 2
    assert "usage: python -m agent.cli" in result.stderr
    assert "must be at least 1" in result.stderr and "Traceback" not in result.stderr


@pytest.mark.asyncio
async def test_cli_prompt_command_checks_name_and_arguments(
    server_params: StdioServerParameters, capsys: pytest.CaptureFixture[str]
) -> None:
    async with MCPClient(server_params) as mcp:
        assert await cli.run_command(mcp, "/prompt nope") is None
        assert "Usage: /prompt support_reply order_id=... [tone=...]" in capsys.readouterr().out
        assert await cli.run_command(mcp, "/prompt support_reply tone=formal") is None
        assert "Missing order_id. Usage: /prompt support_reply" in capsys.readouterr().out
        text = await cli.run_command(mcp, "/prompt support_reply order_id=ord-1003 tone=formal")

    assert text is not None and "ORD-1003" in text and "formal" in text
