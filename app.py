"""Streamlit chat UI for the support-desk agent.

    streamlit run app.py

Shows the conversation, every tool call with its arguments and result, and an
Approve / Reject control when the agent wants to run a sensitive tool. Uses
Gemini when GEMINI_API_KEY is set; otherwise only the offline scripted demo is
available.

Streamlit re-runs this script on every interaction, so nothing here blocks on
user input: the agent loop pauses with ``status == "awaiting_approval"``, its
state is kept in ``st.session_state``, and a button click resumes it. The MCP
session lives on a background event-loop thread (see ``BackgroundSession``) and
is shared by all reruns through ``st.cache_resource``.
"""

from __future__ import annotations

import os
from collections.abc import Coroutine
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from agent.llm import OFFLINE_DEMO_REQUEST, GeminiLLM, LLMError, offline_demo_llm
from agent.loop import Agent, AgentState, TraceEvent
from agent.mcp_client import BackgroundSession, MCPClient

GEMINI_MODE = "Gemini (live model)"
OFFLINE_MODE = "Offline scripted demo"


@st.cache_resource(on_release=BackgroundSession.close)
def get_session() -> BackgroundSession:
    """Start the MCP server once per Streamlit process and keep the session open.

    Clearing this cache closes the session, which stops the server process.
    """
    session = BackgroundSession()
    session.start()
    return session


@st.cache_resource
def get_gemini() -> GeminiLLM:
    """Create the Gemini client once per Streamlit process."""
    return GeminiLLM()


def reset_conversation() -> None:
    """Forget the current conversation and any pending approval."""
    st.session_state.state = AgentState()
    st.session_state.agent = None


def restart_server() -> None:
    """Stop the MCP server and start a fresh one on the next rerun."""
    get_session.clear()
    reset_conversation()


def run_step(session: BackgroundSession, coroutine: Coroutine[Any, Any, AgentState]) -> None:
    """Run one agent step on the MCP session's loop, then redraw the page."""
    try:
        with st.spinner("Working..."):
            st.session_state.state = session.run(coroutine)
    except LLMError as exc:
        st.session_state.notice = f"Model error: {exc}"
    except Exception as exc:  # e.g. the server process died; show it instead of a traceback
        st.session_state.notice = f"{type(exc).__name__}: {exc}"
    st.rerun()


def render_sidebar(session: BackgroundSession, mcp: MCPClient, has_key: bool) -> str:
    """Draw the sidebar and return the selected mode."""
    with st.sidebar:
        st.header("Mode")
        if has_key:
            mode = st.radio("Model", [GEMINI_MODE, OFFLINE_MODE], on_change=reset_conversation, key="mode")
        else:
            mode = OFFLINE_MODE
            st.info(
                "GEMINI_API_KEY is not set, so only the offline scripted demo is available. "
                "It replays one fixed scenario with a scripted model; the MCP server and its tools are real."
            )
        st.button("New conversation", on_click=reset_conversation)

        st.header("MCP server")
        st.caption(f"{mcp.server_name} - stdio - protocol {mcp.protocol_version}")
        sensitive = session.run(mcp.sensitive_tools())
        st.subheader("Tools")
        for tool in session.run(mcp.list_tools()):
            marker = " - needs approval" if tool.name in sensitive else ""
            with st.expander(f"{tool.name}{marker}"):
                st.write(tool.description)
                st.json(tool.input_schema, expanded=False)
        st.subheader("Resources")
        for resource in session.run(mcp.list_resources()):
            with st.expander(resource.uri):
                st.code(session.run(mcp.read_resource(resource.uri)), language=None, wrap_lines=True)
        st.subheader("Prompts")
        for prompt in session.run(mcp.list_prompts()):
            arguments = ", ".join(prompt.required_arguments + prompt.optional_arguments)
            st.markdown(f"`{prompt.name}({arguments})`  \n{prompt.description}")
        st.button("Restart MCP server", on_click=restart_server)
    return mode


def render_tool_call(event: TraceEvent, outcome: TraceEvent | None, decision: str | None, waiting: bool) -> None:
    """Draw one tool call with its arguments and, once known, its result."""
    if outcome is None:
        label = f"Tool call: {event.tool} - " + ("waiting for approval" if waiting else "queued")
    elif decision == "rejected":
        label = f"Tool call: {event.tool} - rejected, not executed"
    elif outcome.is_error:
        label = f"Tool call: {event.tool} - error"
    else:
        label = f"Tool call: {event.tool} - ok" + (" (approved)" if decision == "approved" else "")
    with st.expander(label, expanded=outcome is None):
        st.caption(f"Step {event.step} - arguments")
        st.json(event.arguments or {})
        if outcome is not None:
            st.caption("Result")
            st.json(outcome.result or {})


def render_trace(trace: list[TraceEvent], pending_id: str | None) -> None:
    """Draw the conversation from the agent's trace."""
    outcomes = {event.tool_call_id: event for event in trace if event.kind == "tool_result"}
    decisions = {event.tool_call_id: event.kind for event in trace if event.kind in ("approved", "rejected")}
    for event in trace:
        if event.kind == "user_message":
            st.chat_message("user").write(event.text)
        elif event.kind == "tool_call":
            with st.chat_message("assistant"):
                if event.text:
                    st.write(event.text)
                render_tool_call(
                    event,
                    outcomes.get(event.tool_call_id),
                    decisions.get(event.tool_call_id),
                    waiting=event.tool_call_id == pending_id,
                )
        elif event.kind == "final_answer":
            st.chat_message("assistant").write(event.text)
        elif event.kind == "step_limit":
            st.chat_message("assistant").warning(event.text)


def main() -> None:
    """Render the page and react to the latest interaction."""
    load_dotenv()
    st.set_page_config(page_title="Support desk agent (MCP demo)", layout="wide")
    st.title("Support desk agent")
    st.caption("An LLM agent that works only through tools it discovers on an MCP server.")

    if "state" not in st.session_state:
        reset_conversation()
    if notice := st.session_state.pop("notice", None):
        st.error(notice)

    try:
        session = get_session()
        mcp = session.client
        has_key = bool(os.environ.get("GEMINI_API_KEY"))
        mode = render_sidebar(session, mcp, has_key)
    except Exception as exc:  # the server failed to start or died; offer a restart instead of a traceback
        get_session.clear()
        reset_conversation()
        st.error(f"Could not talk to the MCP server: {exc}")
        st.button("Try again")
        return

    if st.session_state.agent is None:
        llm = get_gemini() if mode == GEMINI_MODE else offline_demo_llm()
        st.session_state.agent = Agent(llm, mcp)
    agent: Agent = st.session_state.agent
    state: AgentState = st.session_state.state

    if mode == GEMINI_MODE:
        st.caption(f"Live mode - model: {get_gemini().model}")
    else:
        st.warning(
            "Offline scripted demo: no LLM is called. A scripted model replays one fixed refund scenario "
            "against the real MCP server; only your Approve / Reject decision changes the outcome."
        )

    pending = state.pending
    render_trace(state.trace, pending.id if pending else None)

    if pending is not None:
        with st.container(border=True):
            st.subheader("Approval needed")
            st.write(f"The agent wants to run the sensitive tool `{pending.name}` with these arguments:")
            st.json(pending.arguments)
            approve_column, reject_column, _ = st.columns([1, 1, 4])
            if approve_column.button("Approve", type="primary"):
                run_step(session, agent.resume(state, approved=True))
            if reject_column.button("Reject"):
                run_step(session, agent.resume(state, approved=False))
        return

    if mode == GEMINI_MODE:
        if text := st.chat_input("Ask about an order, e.g. 'Can ORD-1007 still be refunded?'"):
            run_step(session, agent.start(text, state))
    else:
        st.caption(f"Scripted request: {OFFLINE_DEMO_REQUEST}")
        if st.button("Run the scripted scenario", type="primary"):
            reset_conversation()
            st.session_state.agent = Agent(offline_demo_llm(), mcp)
            run_step(session, st.session_state.agent.start(OFFLINE_DEMO_REQUEST, st.session_state.state))


main()
