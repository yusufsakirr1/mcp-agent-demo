"""LLM abstraction used by the agent loop.

The loop only knows the ``LLM`` protocol: give it the conversation and the tool
schemas, get back either text or tool calls. Two implementations live here:

* ``GeminiLLM``   - Google Gemini through the ``google-genai`` SDK (function calling).
* ``ScriptedLLM`` - deterministic, no network; used by the tests and the offline demo.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from google import genai
from google.genai import errors, types

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
LOCAL_CALL_ID_PREFIX = "local-"


class LLMError(RuntimeError):
    """The model could not produce a usable answer (API error, empty reply, script ran out)."""


@dataclass(frozen=True)
class ToolSpec:
    """A tool the model may call: name, description and JSON Schema of its arguments."""

    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    """One tool invocation requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Message:
    """One conversation entry.

    ``user`` and ``assistant`` messages carry ``text``; an assistant message may
    also carry ``tool_calls``. A ``tool`` message is the observation for one tool
    call: ``result`` is ``{"result": ...}`` on success or ``{"error": "..."}``.
    ``provider_data`` is an opaque payload the LLM implementation may attach to its
    own assistant messages and read back on the next request.
    """

    role: Literal["user", "assistant", "tool"]
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    tool_name: str | None = None
    result: dict[str, Any] | None = None
    provider_data: Any = None


@dataclass
class LLMResponse:
    """The model's reply: tool calls to run, or (when there are none) the final text."""

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    provider_data: Any = None


class LLM(Protocol):
    """Anything that can continue a conversation, optionally by calling tools."""

    async def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec], system: str) -> LLMResponse:
        """Return the next assistant reply for ``messages`` given the available ``tools``."""
        ...


ScriptedStep = LLMResponse | Callable[[Sequence[Message]], LLMResponse]


class ScriptedLLM:
    """Replays a fixed list of steps in order, without any network access.

    A step is either a ready ``LLMResponse`` or a function that builds one from
    the conversation so far (so a step can react to the previous tool result).
    Tool calls are checked against the tools offered at runtime.
    """

    def __init__(self, steps: Sequence[ScriptedStep]) -> None:
        self._steps = list(steps)
        self._position = 0

    @property
    def remaining(self) -> int:
        """Number of scripted steps not yet returned."""
        return len(self._steps) - self._position

    async def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec], system: str) -> LLMResponse:
        """Return the next scripted step."""
        if self._position >= len(self._steps):
            raise LLMError("The scripted model has no steps left.")
        step = self._steps[self._position]
        self._position += 1
        response = step(messages) if callable(step) else step
        offered = {tool.name for tool in tools}
        for call in response.tool_calls:
            if call.name not in offered:
                raise LLMError(f"Scripted step calls '{call.name}', which the server does not offer.")
        return response


def last_tool_message(messages: Sequence[Message]) -> Message | None:
    """Return the most recent tool observation in the conversation, if any."""
    for message in reversed(messages):
        if message.role == "tool":
            return message
    return None


OFFLINE_DEMO_ORDER_ID = "ORD-1001"
OFFLINE_DEMO_REQUEST = (
    f"The customer says the item in order {OFFLINE_DEMO_ORDER_ID} arrived defective. "
    "Check the order and refund it if the policy allows."
)
_OFFLINE_REFUND_REASON = "Customer reported the item arrived defective"


def _offline_propose_refund(messages: Sequence[Message]) -> LLMResponse:
    """Scripted step 3: propose the refund if the eligibility check allowed it."""
    observation = last_tool_message(messages)
    result = (observation.result or {}) if observation else {}
    if "error" in result:
        return LLMResponse(text=f"I could not check the refund eligibility: {result['error']}")
    eligibility = result.get("result", {})
    if not eligibility.get("eligible"):
        return LLMResponse(
            text=f"Order {OFFLINE_DEMO_ORDER_ID} cannot be refunded. {eligibility.get('reason', '')}".strip()
        )
    arguments = {
        "order_id": OFFLINE_DEMO_ORDER_ID,
        "amount": eligibility["max_refund_amount"],
        "reason": _OFFLINE_REFUND_REASON,
    }
    return LLMResponse(
        text="The order is eligible, so I am proposing a full refund.",
        tool_calls=[ToolCall(id="offline-3", name="create_refund", arguments=arguments)],
    )


def _offline_final_answer(messages: Sequence[Message]) -> LLMResponse:
    """Scripted step 4: report what happened to the proposed refund."""
    observation = last_tool_message(messages)
    result = (observation.result or {}) if observation else {}
    if "error" in result:
        return LLMResponse(text=f"The refund for order {OFFLINE_DEMO_ORDER_ID} was not issued: {result['error']}")
    refund = result.get("result", {})
    return LLMResponse(
        text=(
            f"Refund #{refund.get('refund_id')} of {refund.get('amount'):.2f} was issued for order "
            f"{OFFLINE_DEMO_ORDER_ID}. The order status is now '{refund.get('order_status')}'."
        )
    )


def offline_demo_llm() -> ScriptedLLM:
    """Build the scripted model for the offline demo scenario (answers ``OFFLINE_DEMO_REQUEST``).

    Steps: look up the order -> check refund eligibility -> propose the refund
    (sensitive, needs approval) -> final answer based on what actually happened.
    """
    order = {"order_id": OFFLINE_DEMO_ORDER_ID}
    return ScriptedLLM(
        [
            LLMResponse(
                text="First I will look up the order.",
                tool_calls=[ToolCall(id="offline-1", name="get_order", arguments=order)],
            ),
            LLMResponse(
                text="Now I will check the order against the refund policy.",
                tool_calls=[ToolCall(id="offline-2", name="check_refund_eligibility", arguments=order)],
            ),
            _offline_propose_refund,
            _offline_final_answer,
        ]
    )


def to_gemini_schema(schema: dict[str, Any], supported_keys: frozenset[str]) -> dict[str, Any]:
    """Reduce an MCP tool's JSON Schema to what Gemini function declarations accept.

    ``Optional[X]`` (``anyOf: [X, null]``) is collapsed to ``X``, keys outside
    ``supported_keys`` are dropped, and ``title`` / ``default`` are removed
    because they add nothing for the model.
    """
    schema = dict(schema)
    options = schema.get("anyOf")
    if isinstance(options, list):
        non_null = [option for option in options if option.get("type") != "null"]
        if len(non_null) == 1:
            del schema["anyOf"]
            schema = {**non_null[0], **schema}

    cleaned: dict[str, Any] = {}
    for key, value in schema.items():
        if key not in supported_keys or key in ("title", "default"):
            continue
        if key == "properties":
            cleaned[key] = {name: to_gemini_schema(sub, supported_keys) for name, sub in value.items()}
        elif key == "items" and isinstance(value, dict):
            cleaned[key] = to_gemini_schema(value, supported_keys)
        elif key in ("anyOf", "oneOf"):
            cleaned[key] = [to_gemini_schema(sub, supported_keys) for sub in value]
        else:
            cleaned[key] = value
    return cleaned


class GeminiLLM:
    """Gemini through the google-genai SDK, with manual (not automatic) function calling.

    The API key is read from ``GEMINI_API_KEY`` and the model name from
    ``GEMINI_MODEL``. Tool schemas are converted to function declarations on
    every request, so the model always sees what the MCP server currently offers.
    """

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise LLMError("GEMINI_API_KEY is not set.")
        self.model = model or os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        self._client = genai.Client(api_key=key)
        self._schema_keys = frozenset(
            info.alias or name for name, info in types.JSONSchema.model_fields.items()
        )

    def function_declarations(self, tools: Sequence[ToolSpec]) -> list[types.FunctionDeclaration]:
        """Convert MCP tool specs into Gemini ``FunctionDeclaration`` objects."""
        declarations = []
        for tool in tools:
            json_schema = types.JSONSchema(**to_gemini_schema(tool.input_schema, self._schema_keys))
            declarations.append(
                types.FunctionDeclaration(
                    name=tool.name,
                    description=tool.description,
                    parameters=types.Schema.from_json_schema(json_schema=json_schema),
                )
            )
        return declarations

    def contents(self, messages: Sequence[Message]) -> list[types.Content]:
        """Convert the conversation into Gemini ``Content`` objects.

        Assistant turns produced by Gemini are replayed exactly as received (this
        keeps thought signatures intact). Consecutive tool observations are sent
        back together as function responses in a single user turn.
        """
        contents: list[types.Content] = []
        responses: list[types.Part] = []

        def flush_responses() -> None:
            if responses:
                contents.append(types.Content(role="user", parts=list(responses)))
                responses.clear()

        for message in messages:
            if message.role == "tool":
                call_id = message.tool_call_id or ""
                responses.append(
                    types.Part.from_function_response(
                        name=message.tool_name or "",
                        response=message.result or {},
                        id=None if call_id.startswith(LOCAL_CALL_ID_PREFIX) else call_id,
                    )
                )
                continue
            flush_responses()
            if message.role == "user":
                contents.append(types.Content(role="user", parts=[types.Part.from_text(text=message.text)]))
            elif isinstance(message.provider_data, types.Content):
                contents.append(message.provider_data)
            else:
                parts = [types.Part.from_text(text=message.text)] if message.text else []
                parts += [types.Part.from_function_call(name=c.name, args=c.arguments) for c in message.tool_calls]
                contents.append(types.Content(role="model", parts=parts))
        flush_responses()
        return contents

    async def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec], system: str) -> LLMResponse:
        """Send the conversation to Gemini and return its text or function calls."""
        declarations = self.function_declarations(tools)
        config = types.GenerateContentConfig(
            system_instruction=system,
            tools=[types.Tool(function_declarations=declarations)] if declarations else None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0,
        )
        try:
            response = await self._client.aio.models.generate_content(
                model=self.model, contents=self.contents(messages), config=config
            )
        except errors.APIError as exc:
            raise LLMError(f"Gemini API error: {exc}") from exc
        except Exception as exc:
            # Anything else from this one call is a failed request: no network, DNS, timeout, TLS.
            # The SDK lets its HTTP library's own exception types through for those.
            raise LLMError(f"Could not reach the Gemini API: {type(exc).__name__}: {exc}") from exc

        candidate = response.candidates[0] if response.candidates else None
        if candidate is None or candidate.content is None or not candidate.content.parts:
            reason = candidate.finish_reason if candidate else response.prompt_feedback
            raise LLMError(f"Gemini returned no content (reason: {reason}).")

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for part in candidate.content.parts:
            if part.function_call is not None:
                call = part.function_call
                tool_calls.append(
                    ToolCall(
                        id=call.id or f"{LOCAL_CALL_ID_PREFIX}{len(messages)}-{len(tool_calls)}",
                        name=call.name or "",
                        arguments=dict(call.args or {}),
                    )
                )
            elif part.text and not part.thought:
                text_parts.append(part.text)
        return LLMResponse(text="".join(text_parts).strip(), tool_calls=tool_calls, provider_data=candidate.content)
