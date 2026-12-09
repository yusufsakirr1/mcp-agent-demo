"""The agent loop: plan -> tool call -> observe -> next step.

The loop is a resumable state machine. ``Agent.start`` runs until the model
gives a final answer, the step limit is hit, or a sensitive tool call needs a
human decision; in that last case the state is returned with
``status == "awaiting_approval"`` and ``Agent.resume`` continues it. ``Agent.run``
wraps both around an approval callback for callers that can answer inline.

Nothing about the server is hardcoded here: the tool schemas, the set of
sensitive tools and the readable resources are fetched from the MCP server at
the start of every turn.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from mcp import MCPError

from agent.llm import LLM, Message, ToolCall, ToolSpec
from agent.mcp_client import MCPClient, ToolResult

DEFAULT_MAX_STEPS = 8
READ_RESOURCE_TOOL = "read_resource"
REJECTED_MESSAGE = "A human reviewer rejected this action, so it was not executed."

BASE_SYSTEM_PROMPT = (
    "You are a support-desk assistant for a small online shop. Use the available tools to look up "
    "facts before you answer; never invent order details. If a tool returns an error, read it and "
    "either correct the call or explain the problem to the user. Some tools change data: call them "
    "only when the request and the policy justify it. The application pauses such calls and asks a "
    "human to approve or reject them, so do not ask the user for confirmation yourself. If a call is "
    "rejected, do not retry it. Finish with a short, factual answer."
)

Status = Literal["running", "awaiting_approval", "done", "step_limit"]
TraceKind = Literal[
    "user_message",
    "tool_call",
    "approval_required",
    "approved",
    "rejected",
    "tool_result",
    "final_answer",
    "step_limit",
]
ApprovalCallback = Callable[[ToolCall], bool | Awaitable[bool]]


@dataclass(frozen=True)
class TraceEvent:
    """One recorded step of a run. ``step`` is the number of the model call it belongs to."""

    step: int
    kind: TraceKind
    text: str = ""
    tool: str = ""
    tool_call_id: str = ""
    arguments: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    is_error: bool = False


@dataclass
class AgentState:
    """Everything needed to continue a conversation, including a paused one."""

    messages: list[Message] = field(default_factory=list)
    trace: list[TraceEvent] = field(default_factory=list)
    status: Status = "done"
    steps: int = 0
    queue: list[ToolCall] = field(default_factory=list)
    final_text: str = ""

    @property
    def pending(self) -> ToolCall | None:
        """The sensitive tool call waiting for a human decision, if any."""
        return self.queue[0] if self.status == "awaiting_approval" and self.queue else None


class Agent:
    """Drives one LLM against one MCP server."""

    def __init__(
        self,
        llm: LLM,
        mcp: MCPClient,
        max_steps: int = DEFAULT_MAX_STEPS,
        system_prompt: str = BASE_SYSTEM_PROMPT,
        on_event: Callable[[TraceEvent], None] | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        self.llm = llm
        self.mcp = mcp
        self.max_steps = max_steps
        self.system_prompt = system_prompt
        self.on_event = on_event
        self.tools: list[ToolSpec] = []
        self.sensitive: set[str] = set()
        self._has_resource_tool = False
        self._refreshed = False

    async def refresh(self) -> None:
        """Fetch the current tools, sensitive-tool set and resources from the server."""
        tools = await self.mcp.list_tools()
        self.sensitive = await self.mcp.sensitive_tools()
        resources = await self.mcp.list_resources()
        self._has_resource_tool = bool(resources) and all(tool.name != READ_RESOURCE_TOOL for tool in tools)
        if self._has_resource_tool:
            listing = "; ".join(f"{r.uri} ({r.description or r.name})" for r in resources)
            tools.append(
                ToolSpec(
                    name=READ_RESOURCE_TOOL,
                    description=f"Read one of the server's read-only resources. Available: {listing}",
                    input_schema={
                        "type": "object",
                        "properties": {"uri": {"type": "string", "enum": [r.uri for r in resources]}},
                        "required": ["uri"],
                    },
                )
            )
        self.tools = tools
        self._refreshed = True

    def _system(self) -> str:
        instructions = self.mcp.instructions
        return f"{self.system_prompt}\n\nServer instructions: {instructions}" if instructions else self.system_prompt

    async def start(self, user_text: str, state: AgentState | None = None) -> AgentState:
        """Begin a new turn with ``user_text`` and advance until it finishes or pauses."""
        state = state or AgentState()
        if state.status == "awaiting_approval":
            raise RuntimeError("A sensitive action is awaiting approval; call resume() first.")
        await self.refresh()
        state.status = "running"
        state.steps = 0
        state.queue = []
        state.final_text = ""
        state.messages.append(Message(role="user", text=user_text))
        self._emit(state, TraceEvent(step=0, kind="user_message", text=user_text))
        return await self._advance(state)

    async def resume(self, state: AgentState, approved: bool) -> AgentState:
        """Apply the human decision to the pending sensitive call and keep going."""
        call = state.pending
        if call is None:
            raise RuntimeError("There is no action awaiting approval.")
        if not self._refreshed:
            # A paused state may be resumed by a new Agent. Load the sensitive-tool set first,
            # so the remaining queued calls are gated instead of running unchecked.
            await self.refresh()
        state.queue.pop(0)
        state.status = "running"
        if approved:
            self._record(state, "approved", call)
            await self._execute(state, call)
        else:
            self._record(state, "rejected", call)
            self._observe(state, call, ToolResult(is_error=True, error=REJECTED_MESSAGE))
        return await self._advance(state)

    async def run(
        self, user_text: str, approve: ApprovalCallback | None = None, state: AgentState | None = None
    ) -> AgentState:
        """Run a whole turn, asking ``approve`` about each sensitive call.

        Without a callback every sensitive call is rejected.
        """
        state = await self.start(user_text, state)
        while (call := state.pending) is not None:
            decision = approve(call) if approve is not None else False
            if inspect.isawaitable(decision):
                decision = await decision
            state = await self.resume(state, decision is True)
        return state

    async def _advance(self, state: AgentState) -> AgentState:
        """Run queued tool calls and model calls until the turn finishes or pauses."""
        while True:
            while state.queue:
                call = state.queue[0]
                if call.name in self.sensitive:
                    state.status = "awaiting_approval"
                    self._record(state, "approval_required", call)
                    return state
                state.queue.pop(0)
                await self._execute(state, call)

            if state.steps >= self.max_steps:
                state.status = "step_limit"
                state.final_text = self._step_limit_text(state)
                self._emit(state, TraceEvent(step=state.steps, kind="step_limit", text=state.final_text))
                return state

            response = await self.llm.complete(state.messages, self.tools, self._system())
            state.steps += 1
            state.messages.append(
                Message(
                    role="assistant",
                    text=response.text,
                    tool_calls=list(response.tool_calls),
                    provider_data=response.provider_data,
                )
            )
            if not response.tool_calls:
                state.status = "done"
                state.final_text = response.text
                self._emit(state, TraceEvent(step=state.steps, kind="final_answer", text=response.text))
                return state
            for index, call in enumerate(response.tool_calls):
                self._record(state, "tool_call", call, text=response.text if index == 0 else "")
            state.queue = list(response.tool_calls)

    async def _execute(self, state: AgentState, call: ToolCall) -> None:
        """Run one tool call and record the observation."""
        if call.name == READ_RESOURCE_TOOL and self._has_resource_tool:
            result = await self._read_resource(call.arguments)
        else:
            result = await self.mcp.call_tool(call.name, call.arguments)
        self._observe(state, call, result)

    async def _read_resource(self, arguments: dict[str, Any]) -> ToolResult:
        """Serve the agent's own read_resource tool. Protocol errors come back as an error result."""
        uri = arguments.get("uri")
        try:
            known = {resource.uri for resource in await self.mcp.list_resources()}
            if uri not in known:
                return ToolResult(is_error=True, error=f"Unknown resource '{uri}'. Available: {sorted(known)}")
            return ToolResult(is_error=False, data={"uri": uri, "text": await self.mcp.read_resource(uri)})
        except MCPError as exc:
            return ToolResult(is_error=True, error=str(exc))

    def _step_limit_text(self, state: AgentState) -> str:
        """Say that the turn stopped, and name the tool calls the model never got to report on.

        The calls requested by the last permitted model call are still carried out
        (after approval, for sensitive ones), so the message lists them with their outcome.
        """
        text = f"Stopped after {self.max_steps} steps without a final answer."
        rejected = {event.tool_call_id for event in state.trace if event.kind == "rejected"}
        outcomes: list[str] = []
        for event in reversed(state.trace):
            if event.kind == "user_message" or event.step != state.steps:
                break
            if event.kind == "tool_result":
                if event.tool_call_id in rejected:
                    outcome = "rejected, not executed"
                else:
                    outcome = "failed" if event.is_error else "executed"
                outcomes.append(f"{event.tool} ({outcome})")
        if outcomes:
            text += " Tool calls from the last step: " + ", ".join(reversed(outcomes)) + "."
        return text

    def _observe(self, state: AgentState, call: ToolCall, result: ToolResult) -> None:
        """Hand a tool result (or error) back to the model as an observation."""
        observation = result.as_observation()
        state.messages.append(Message(role="tool", tool_call_id=call.id, tool_name=call.name, result=observation))
        self._emit(
            state,
            TraceEvent(
                step=state.steps,
                kind="tool_result",
                tool=call.name,
                tool_call_id=call.id,
                arguments=call.arguments,
                result=observation,
                is_error=result.is_error,
            ),
        )

    def _record(self, state: AgentState, kind: TraceKind, call: ToolCall, text: str = "") -> None:
        event = TraceEvent(
            step=state.steps, kind=kind, text=text, tool=call.name, tool_call_id=call.id, arguments=call.arguments
        )
        self._emit(state, event)

    def _emit(self, state: AgentState, event: TraceEvent) -> None:
        """Append an event to the trace and notify the listener, if any."""
        state.trace.append(event)
        if self.on_event is not None:
            self.on_event(event)
