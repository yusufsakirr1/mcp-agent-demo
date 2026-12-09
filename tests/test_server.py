"""Integration tests: the SDK's MCP client talks to the real server over stdio.

No API key and no network are needed. Each test starts its own server
subprocess with a temporary database, so tests never share state.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from mcp import Client, StdioServerParameters
from mcp.types import CallToolResult, TextContent, TextResourceContents

pytestmark = pytest.mark.asyncio

TOOL_NAMES = {"search_orders", "get_order", "check_refund_eligibility", "create_refund"}


def error_text(result: CallToolResult) -> str:
    """Return the message of a tool error result."""
    assert result.is_error is True
    assert result.structured_content is None
    block = result.content[0]
    assert isinstance(block, TextContent)
    return block.text


async def call(client: Client, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Call a tool that is expected to succeed and return its structured result."""
    result = await client.call_tool(name, arguments)
    assert result.is_error is False, result.content
    return result.structured_content


async def test_lists_tools_with_typed_schemas(server_params: StdioServerParameters) -> None:
    async with Client(server_params) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}

    assert set(tools) == TOOL_NAMES
    schema = tools["create_refund"].input_schema
    assert set(schema["required"]) == {"order_id", "amount", "reason"}
    assert schema["properties"]["amount"]["type"] == "number"
    assert tools["search_orders"].input_schema["properties"]["limit"]["default"] == 10
    assert tools["get_order"].output_schema is not None


async def test_create_refund_is_marked_sensitive(server_params: StdioServerParameters) -> None:
    async with Client(server_params) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        listed = await client.read_resource("config://sensitive-tools")

    refund = tools["create_refund"]
    assert refund.annotations is not None
    assert refund.annotations.destructive_hint is True
    assert refund.annotations.read_only_hint is False
    assert refund.description is not None and refund.description.startswith("[SENSITIVE")
    assert refund.meta == {"sensitive": True}

    content = listed.contents[0]
    assert isinstance(content, TextResourceContents)
    assert json.loads(content.text) == ["create_refund"]

    for name in TOOL_NAMES - {"create_refund"}:
        annotations = tools[name].annotations
        assert annotations is not None and annotations.read_only_hint is True
        assert "SENSITIVE" not in (tools[name].description or "")


async def test_search_orders(server_params: StdioServerParameters) -> None:
    async with Client(server_params) as client:
        everything = await call(client, "search_orders", {})
        by_email = await call(client, "search_orders", {"customer_email": "ada@example.com"})
        by_status = await call(client, "search_orders", {"status": "delivered", "limit": 2})
        both = await call(client, "search_orders", {"customer_email": "ben@example.com", "status": "shipped"})
        nobody = await call(client, "search_orders", {"customer_email": "nobody@example.com"})
        bad_status = await client.call_tool("search_orders", {"status": "lost"})

    assert everything["count"] == 8
    assert all(order["customer_email"].endswith("@example.com") for order in everything["orders"])
    assert {order["order_id"] for order in by_email["orders"]} == {"ORD-1001", "ORD-1002"}
    assert by_status["count"] == 2
    assert all(order["status"] == "delivered" for order in by_status["orders"])
    assert [order["order_id"] for order in both["orders"]] == ["ORD-1003"]
    assert nobody == {"count": 0, "orders": []}
    assert "status" in error_text(bad_status)


async def test_get_order(server_params: StdioServerParameters) -> None:
    async with Client(server_params) as client:
        order = await call(client, "get_order", {"order_id": "ORD-1001"})
        missing = await client.call_tool("get_order", {"order_id": "ORD-9999"})

    assert order["customer_email"] == "ada@example.com"
    assert order["total"] == 129.90
    assert order["status"] == "delivered"
    assert "ORD-9999 not found" in error_text(missing)


@pytest.mark.parametrize(
    ("order_id", "eligible", "reason_part"),
    [
        ("ORD-1001", True, "within the 30-day refund window"),
        ("ORD-1002", False, "outside the 30-day refund window"),
        ("ORD-1003", False, "in transit"),
        ("ORD-1004", True, "not shipped yet"),
        ("ORD-1005", False, "final sale"),
        ("ORD-1006", False, "cancelled"),
    ],
)
async def test_check_refund_eligibility(
    server_params: StdioServerParameters, order_id: str, eligible: bool, reason_part: str
) -> None:
    async with Client(server_params) as client:
        verdict = await call(client, "check_refund_eligibility", {"order_id": order_id})

    assert verdict["order_id"] == order_id
    assert verdict["eligible"] is eligible
    assert reason_part in verdict["reason"]
    assert (verdict["max_refund_amount"] > 0) is eligible


async def test_resources(server_params: StdioServerParameters) -> None:
    async with Client(server_params) as client:
        uris = {str(resource.uri) for resource in (await client.list_resources()).resources}
        policy = (await client.read_resource("policy://refunds")).contents[0]
        sensitive = (await client.read_resource("config://sensitive-tools")).contents[0]

    assert uris == {"policy://refunds", "config://sensitive-tools"}
    assert isinstance(policy, TextResourceContents)
    assert policy.mime_type == "text/markdown"
    assert policy.text.startswith("# Refund policy")
    assert "30 days" in policy.text
    assert isinstance(sensitive, TextResourceContents)
    assert sensitive.mime_type == "application/json"
    assert json.loads(sensitive.text) == ["create_refund"]


async def test_support_reply_prompt(server_params: StdioServerParameters) -> None:
    async with Client(server_params) as client:
        prompts = (await client.list_prompts()).prompts
        result = await client.get_prompt("support_reply", {"order_id": "ORD-1003", "tone": "apologetic"})

    assert [prompt.name for prompt in prompts] == ["support_reply"]
    assert {argument.name for argument in prompts[0].arguments or []} == {"order_id", "tone"}
    message = result.messages[0]
    assert message.role == "user"
    assert isinstance(message.content, TextContent)
    assert "ORD-1003" in message.content.text
    assert "apologetic tone" in message.content.text


async def test_create_refund_rejects_invalid_requests(server_params: StdioServerParameters) -> None:
    async with Client(server_params) as client:
        too_much = await client.call_tool(
            "create_refund", {"order_id": "ORD-1001", "amount": 500.0, "reason": "Arrived damaged"}
        )
        unknown = await client.call_tool(
            "create_refund", {"order_id": "ORD-9999", "amount": 10.0, "reason": "Arrived damaged"}
        )
        negative = await client.call_tool(
            "create_refund", {"order_id": "ORD-1001", "amount": -5.0, "reason": "Arrived damaged"}
        )
        cancelled = await client.call_tool(
            "create_refund", {"order_id": "ORD-1006", "amount": 10.0, "reason": "Customer asked"}
        )
        untouched = await call(client, "get_order", {"order_id": "ORD-1001"})

    assert "exceeds the order total 129.90" in error_text(too_much)
    assert "ORD-9999 not found" in error_text(unknown)
    assert "amount" in error_text(negative)
    assert "nothing to refund" in error_text(cancelled)
    assert untouched["status"] == "delivered"


async def test_create_refund_validates_the_values_it_would_store(server_params: StdioServerParameters) -> None:
    """A sub-cent amount rounds to 0.00 and a blank reason strips to nothing; neither may be recorded."""
    async with Client(server_params) as client:
        sub_cent = await client.call_tool("create_refund", {"order_id": "ORD-1008", "amount": 0.004, "reason": "test"})
        blank = await client.call_tool("create_refund", {"order_id": "ORD-1008", "amount": 10.0, "reason": "    "})
        untouched = await call(client, "get_order", {"order_id": "ORD-1008"})
        one_cent = await call(client, "create_refund", {"order_id": "ORD-1008", "amount": 0.006, "reason": " ok! "})

    assert "at least 0.01" in error_text(sub_cent)
    assert "reason must be at least 3 characters" in error_text(blank)
    assert untouched["status"] == "delivered"
    assert one_cent["amount"] == 0.01 and one_cent["reason"] == "ok!"


async def test_create_refund_succeeds_once(server_params: StdioServerParameters) -> None:
    arguments = {"order_id": "ORD-1001", "amount": 129.90, "reason": "Arrived damaged"}
    async with Client(server_params) as client:
        refund = await call(client, "create_refund", arguments)
        order = await call(client, "get_order", {"order_id": "ORD-1001"})
        verdict = await call(client, "check_refund_eligibility", {"order_id": "ORD-1001"})
        second = await client.call_tool("create_refund", arguments)

    assert refund["order_id"] == "ORD-1001"
    assert refund["amount"] == 129.90
    assert refund["order_status"] == "refunded"
    assert order["status"] == "refunded"
    assert verdict["eligible"] is False
    assert "already been refunded" in error_text(second)


async def test_refund_is_persisted_across_server_restarts(server_params: StdioServerParameters) -> None:
    async with Client(server_params) as client:
        await call(client, "create_refund", {"order_id": "ORD-1004", "amount": 20.0, "reason": "Partial goodwill"})

    async with Client(server_params) as client:
        order = await call(client, "get_order", {"order_id": "ORD-1004"})

    assert order["status"] == "refunded"
