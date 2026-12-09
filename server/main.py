"""Support-desk MCP server: order lookup, refund policy and a refund tool marked as sensitive.

Run over stdio with:  python -m server.main
"""

from __future__ import annotations

import json
from typing import Annotated, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from server import db

REFUND_WINDOW_DAYS = 30
SENSITIVE_TOOLS = ["create_refund"]
SENSITIVE_MARKER = "[SENSITIVE: requires human approval]"

REFUND_POLICY = f"""# Refund policy

1. **Delivered orders** can be refunded within {REFUND_WINDOW_DAYS} days of the delivery date.
2. **Processing orders** (not shipped yet) can be refunded in full at any time.
3. **Shipped orders** that are still in transit cannot be refunded until they are delivered.
4. **Final-sale items** (for example digital gift cards) cannot be refunded.
5. **Cancelled orders** were never charged, so there is nothing to refund.
6. An order can be refunded **once**, and the amount can never exceed the order total.
7. Every refund must be approved by a human support agent before it is issued.
"""

OrderStatus = Literal["processing", "shipped", "delivered", "cancelled", "refunded"]
READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)


class Order(BaseModel):
    """One shop order."""

    order_id: str
    customer_name: str
    customer_email: str
    item: str
    total: float
    status: OrderStatus
    final_sale: bool
    ordered_at: str
    delivered_at: str | None


class OrderSearchResult(BaseModel):
    """Orders matching a search, newest first."""

    count: int
    orders: list[Order]


class RefundEligibility(BaseModel):
    """Whether an order may be refunded under policy://refunds, and why."""

    order_id: str
    eligible: bool
    reason: str
    max_refund_amount: float


class Refund(BaseModel):
    """A refund that has been issued."""

    refund_id: int
    order_id: str
    amount: float
    reason: str
    created_at: str
    order_status: OrderStatus


mcp = MCPServer(
    name="shop-support-desk",
    version="0.1.0",
    instructions=(
        "Support desk for a small online shop. Read policy://refunds before deciding on refunds. "
        "Tools listed in config://sensitive-tools change data; clients are expected to put them behind human approval."
    ),
)


def _load_order(order_id: str) -> Order:
    row = db.get_order(order_id)
    if row is None:
        raise ToolError(f"Order {order_id.strip().upper()} not found.")
    return Order(**row)


@mcp.tool(annotations=READ_ONLY)
def search_orders(
    customer_email: Annotated[str | None, Field(description="Exact customer email to filter by.")] = None,
    status: Annotated[OrderStatus | None, Field(description="Order status to filter by.")] = None,
    limit: Annotated[int, Field(ge=1, le=50, description="Maximum number of orders to return.")] = 10,
) -> OrderSearchResult:
    """Search orders by customer email and/or status. With no filters, returns the newest orders."""
    orders = [Order(**row) for row in db.search_orders(customer_email, status, limit)]
    return OrderSearchResult(count=len(orders), orders=orders)


@mcp.tool(annotations=READ_ONLY)
def get_order(order_id: Annotated[str, Field(min_length=1, description="Order id, for example ORD-1001.")]) -> Order:
    """Get the full details of one order by its id."""
    return _load_order(order_id)


@mcp.tool(annotations=READ_ONLY)
def check_refund_eligibility(
    order_id: Annotated[str, Field(min_length=1, description="Order id, for example ORD-1001.")],
) -> RefundEligibility:
    """Check an order against the refund policy (policy://refunds). Returns eligible plus the reason."""
    order = _load_order(order_id)
    eligible, reason = _evaluate_policy(order)
    return RefundEligibility(
        order_id=order.order_id,
        eligible=eligible,
        reason=reason,
        max_refund_amount=order.total if eligible else 0.0,
    )


def _evaluate_policy(order: Order) -> tuple[bool, str]:
    """Apply the rules of REFUND_POLICY to one order."""
    if order.status == "refunded":
        return False, "The order has already been refunded."
    if order.status == "cancelled":
        return False, "The order was cancelled before payment was captured, so there is nothing to refund."
    if order.final_sale:
        return False, "The item is final sale and cannot be refunded."
    if order.status == "processing":
        return True, "The order has not shipped yet and can be refunded in full."
    if order.status == "shipped" or order.delivered_at is None:
        return False, "The order is still in transit; it can be refunded once it has been delivered."
    days = db.days_since(order.delivered_at)
    if days > REFUND_WINDOW_DAYS:
        return False, f"Delivered {days} days ago, outside the {REFUND_WINDOW_DAYS}-day refund window."
    return True, f"Delivered {days} days ago, within the {REFUND_WINDOW_DAYS}-day refund window."


@mcp.tool(
    description=(
        f"{SENSITIVE_MARKER} Issue a refund for an order. This writes to the shop database and cannot be undone. "
        "The amount must be at least 0.01 and no more than the order total, and an order can be refunded once. "
        "Call check_refund_eligibility first. "
        "The client is expected to obtain human approval before executing this tool."
    ),
    annotations=ToolAnnotations(
        read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=False
    ),
    meta={"sensitive": True},
)
def create_refund(
    order_id: Annotated[str, Field(min_length=1, description="Order id, for example ORD-1001.")],
    amount: Annotated[float, Field(gt=0, description="Refund amount; at most the order total.")],
    reason: Annotated[str, Field(min_length=db.MIN_REASON_LENGTH, description="Why the refund is being issued.")],
) -> Refund:
    """Issue a refund for an order (sensitive write action)."""
    try:
        return Refund(**db.create_refund(order_id, amount, reason))
    except db.RefundRejected as exc:
        raise ToolError(str(exc)) from exc


@mcp.resource(
    "policy://refunds",
    name="refund_policy",
    description="The shop's refund policy.",
    mime_type="text/markdown",
)
def refund_policy() -> str:
    """Return the refund policy as markdown."""
    return REFUND_POLICY


@mcp.resource(
    "config://sensitive-tools",
    name="sensitive_tools",
    description="JSON list of tool names that need human approval before they are called.",
    mime_type="application/json",
)
def sensitive_tools() -> str:
    """Return the names of tools that need human approval, as a JSON array."""
    return json.dumps(SENSITIVE_TOOLS)


@mcp.prompt(description="Draft a reply to the customer about one of their orders.")
def support_reply(
    order_id: Annotated[str, Field(description="Order id the customer is asking about.")],
    tone: Annotated[str, Field(description="Tone of voice, for example friendly, formal or apologetic.")] = "friendly",
) -> str:
    """Build a prompt for drafting a customer reply about an order."""
    return (
        f"You are a support agent for an online shop. Draft a reply to the customer about order "
        f"{order_id.strip().upper()}.\n\n"
        f"Before writing, call get_order and check_refund_eligibility for that order, and read "
        f"policy://refunds if a refund is involved.\n\n"
        f"Write in a {tone} tone. Use only facts returned by the tools, state the order status and what "
        f"happens next, do not promise a refund that has not been approved, and keep it under 120 words."
    )


def main() -> None:
    """Run the server on the stdio transport."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
