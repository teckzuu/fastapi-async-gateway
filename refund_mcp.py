"""Local stdio server. No approval capability is exposed to the agent."""
from mcp.server.fastmcp import FastMCP
from refund_store import ORDERS, transition

server = FastMCP("Order desk")


@server.tool()
def lookup_order(order_id: str) -> dict:
    """Read a sample order and its MYR amount."""
    if order_id not in ORDERS:
        raise ValueError("Unknown order")
    return ORDERS[order_id]


@server.tool()
def request_refund(order_id: str) -> str:
    """Queue a full simulated refund for human review. Never move funds."""
    return transition(order_id, "pending")


if __name__ == "__main__":
    server.run(transport="stdio")
