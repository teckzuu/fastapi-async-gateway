import asyncio
import os
import sys
from time import monotonic
from contextvars import ContextVar
from refund_store import trace

operator = ContextVar("operator", default="agent")
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def queue_refund(order_id):
    start = monotonic()

    def mark(step):
        trace(order_id, operator.get(), step, round((monotonic() - start)*1000))

    mark("MCP · connect")
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(Path(__file__).with_name("refund_mcp.py"))],
        env={"REFUND_DB": os.getenv("REFUND_DB", "")},
    )
    async with asyncio.timeout(30):
        async with stdio_client(params) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                tools = {tool.name for tool in (await session.list_tools()).tools}
                mark("MCP · tools discovered")
                if not {"lookup_order", "request_refund"} <= tools:
                    raise RuntimeError("Required order tools unavailable")
                for name in ("lookup_order", "request_refund"):
                    result = await session.call_tool(name, {"order_id": order_id})
                    if result.isError:
                        raise RuntimeError("Order tool failed")
                    mark(name + " · completed")
                return result.content[0].text
