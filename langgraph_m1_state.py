"""Milestone 1 - LangGraph StateGraph + MemorySaver.

Business scenario: an e-commerce support agent that checks an order and
submits a refund. Design constraints carried over from the audit:

  * business tools only (no get_weather demo)
  * refund tool carries an idempotency key = f"{thread_id}:{tool_call_id}"
    so a LangGraph HITL resume in M3 cannot double-refund
  * every tool call is wrapped in asyncio.wait_for and errors are returned
    as a ToolMessage (never a 500 or a hung stream)
  * MemorySaver is per-process -> run uvicorn with --workers 1

Run offline acceptance (no LLM key required):
    uv run python langgraph_m1_state.py
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from typing import Annotated, Any, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from openai import AsyncOpenAI

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("agent.m1")

# ---------------------------------------------------------------------------
# Business data (in-memory stand-ins for the order / refund services)
# ---------------------------------------------------------------------------
ORDERS: dict[str, dict[str, Any]] = {
    "SO-12345": {"status": "shipped", "amount": 259.00},
    "SO-67890": {"status": "delivered", "amount": 89.90},
}
REFUNDS: dict[str, dict[str, Any]] = {}  # idempotency_key -> refund record

LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_BASE_URL = os.getenv("LLM_BASE_URL")
MODEL_NAME = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
TOOL_TIMEOUT = float(os.getenv("TOOL_TIMEOUT", "10"))
USE_MOCK = not LLM_API_KEY  # lets the whole graph be verified offline

client = (
    AsyncOpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
    if not USE_MOCK
    else None
)

SYSTEM_PROMPT = """You are a Malaysian e-commerce support agent.
- Use check_order_status when the user asks about an order.
- Use submit_refund_request when the user asks for a refund.
- If the user asks for a refund in English, Chinese or Malay (e.g. "refund", "退款", "pulangkan duit", "bayar balik") without an order number, reuse the order number from earlier in the conversation.
- Never invent order data. If a tool reports an error, tell the user plainly.
"""


# ---------------------------------------------------------------------------
# Business tools
# ---------------------------------------------------------------------------
async def check_order_status(order_id: str) -> str:
    order = ORDERS.get(order_id.strip().upper())
    if not order:
        return f"Order {order_id} not found."
    return f"Order {order_id}: status={order['status']}, amount=RM{order['amount']:.2f}"


async def submit_refund_request(order_id: str, idempotency_key: str) -> str:
    # The UNIQUE constraint in a real DB is the authoritative guard; this dict
    # mirrors it so the demo shows the same behaviour.
    if idempotency_key in REFUNDS:
        return f"Refund already submitted (idempotent hit): {REFUNDS[idempotency_key]}"
    order = ORDERS.get(order_id.strip().upper())
    if not order:
        return f"Cannot refund: order {order_id} not found."
    record = {
        "order_id": order_id.strip().upper(),
        "amount": order["amount"],
        "idempotency_key": idempotency_key,
    }
    REFUNDS[idempotency_key] = record
    return f"Refund submitted: {json.dumps(record)}"


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "check_order_status",
            "description": "Look up the status and amount of a customer order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Order number, e.g. SO-12345"}
                },
                "required": ["order_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_refund_request",
            "description": "Submit a refund request for an existing order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Order number, e.g. SO-12345"},
                    "idempotency_key": {"type": "string", "description": "Unique key preventing double refunds"},
                },
                "required": ["order_id", "idempotency_key"],
                "additionalProperties": False,
            },
        },
    },
]

TOOL_FUNCS = {
    "check_order_status": lambda args: check_order_status(args["order_id"]),
    "submit_refund_request": lambda args: submit_refund_request(
        args["order_id"], args["idempotency_key"]
    ),
}


# ---------------------------------------------------------------------------
# State and nodes
# ---------------------------------------------------------------------------
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    last_order_id: str | None
    refund_status: str | None
    # Must be part of the state: the idempotency key is thread_id:tool_call_id.
    # If it were read only from config, every refund would collapse to "default:...".
    thread_id: str | None


def _openai_messages(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        if isinstance(m, HumanMessage):
            out.append({"role": "user", "content": m.content})
        elif isinstance(m, ToolMessage):
            out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
        elif isinstance(m, AIMessage):
            item: dict[str, Any] = {"role": "assistant", "content": m.content or ""}
            if m.tool_calls:
                item["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc["args"]),
                        },
                    }
                    for tc in m.tool_calls
                ]
            out.append(item)
    return out


def _mock_agent(state: AgentState) -> AIMessage:
    """Deterministic offline stand-in so M1 can be verified without an API key."""
    text = " ".join(
        str(m.content) for m in state["messages"] if isinstance(m, HumanMessage)
    )
    # Only the LAST message being a ToolMessage means "tool just ran, give final answer".
    # Scanning the whole history would skip tool calls on every later turn.
    has_tool_result = bool(state["messages"]) and isinstance(state["messages"][-1], ToolMessage)
    order_match = re.search(r"SO-\d+", text, re.IGNORECASE)
    order_id = order_match.group(0).upper() if order_match else state.get("last_order_id")

    if not has_tool_result and order_id:
        refund_words = ("退款", "refund", "pulangkan", "bayar balik", "wang balik")
        wants_refund = any(w in text.lower() for w in refund_words)
        if wants_refund:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "submit_refund_request",
                        "args": {"order_id": order_id},
                        "id": f"call-refund-{len(state['messages'])}",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "check_order_status",
                    "args": {"order_id": order_id},
                    "id": f"call-order-{len(state['messages'])}",
                    "type": "tool_call",
                }
            ],
        )

    return AIMessage(
        content=f"Done. Last order in this conversation: {state.get('last_order_id') or 'none'}."
    )


async def agent_node(state: AgentState) -> dict[str, Any]:
    if USE_MOCK:
        return {"messages": [_mock_agent(state)]}

    assert client is not None
    response = await client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0.0,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}] + _openai_messages(state["messages"]),
        tools=TOOLS,
        tool_choice="auto",
    )
    msg = response.choices[0].message
    ai = AIMessage(content=msg.content or "")
    if msg.tool_calls:
        ai.tool_calls = [
            {
                "name": tc.function.name,
                "args": json.loads(tc.function.arguments),
                "id": tc.id,
                "type": "tool_call",
            }
            for tc in msg.tool_calls
        ]
    return {"messages": [ai]}


async def tools_node(state: AgentState) -> dict[str, Any]:
    last = state["messages"][-1]
    results: list[ToolMessage] = []
    updates: dict[str, Any] = {}

    for tc in last.tool_calls:
        name, args = tc["name"], dict(tc["args"])
        if "order_id" in args:
            updates["last_order_id"] = args["order_id"].upper()

        # The idempotency key is derived from thread_id + tool_call_id. In M3,
        # interrupt()/resume replays this node; the key makes the replay safe.
        if name == "submit_refund_request":
            args["idempotency_key"] = f"{state.get('thread_id', 'default')}:{tc['id']}"
            updates["refund_status"] = "submitted"

        try:
            content = await asyncio.wait_for(TOOL_FUNCS[name](args), timeout=TOOL_TIMEOUT)
        except asyncio.TimeoutError:
            content = f"Tool '{name}' timed out after {TOOL_TIMEOUT}s. Tell the user; do not retry automatically."
        except Exception as exc:  # tool failures become model-visible context
            content = f"Tool '{name}' failed: {type(exc).__name__}: {exc}"
        content = str(content)
        logger.info("tool=%s args=%s -> %s", name, args, content[:120])
        results.append(ToolMessage(content=content, tool_call_id=tc["id"]))

    return {**updates, "messages": results}


def should_continue(state: AgentState) -> str:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return END


def build_graph() -> Any:
    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tools_node)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent", should_continue, {"tools": "tools", END: END}
    )
    builder.add_edge("tools", "agent")
    # MemorySaver is deliberately in-memory: README documents that state resets
    # on restart. Do NOT run with --workers > 1 (each worker gets its own copy).
    return builder.compile(checkpointer=MemorySaver())


# ---------------------------------------------------------------------------
# Agent 编排模块的验收题（6 条）
# ---------------------------------------------------------------------------
async def run_acceptance() -> None:
    graph = build_graph()
    passed: list[str] = []

    # G1：确认没留下演示用的天气工具
    tool_names = {t["function"]["name"] for t in TOOLS}
    assert "get_weather" not in tool_names
    assert tool_names == {"check_order_status", "submit_refund_request"}
    passed.append("G1 业务工具已替换掉天气工具")

    # G2：同一个 thread 在后续轮次还记得订单号
    cfg_a = {"configurable": {"thread_id": "customer-A"}}
    await graph.ainvoke(
        {
            "messages": [HumanMessage(content="Check order SO-12345")],
            "last_order_id": None,
            "refund_status": None,
            "thread_id": "customer-A",
        },
        cfg_a,
    )
    turn2 = await graph.ainvoke(
        {"messages": [HumanMessage(content="Please refund it")], "thread_id": "customer-A"},
        cfg_a,
    )
    assert turn2["last_order_id"] == "SO-12345", turn2.get("last_order_id")
    assert any("Refund submitted" in str(m.content) for m in turn2["messages"] if isinstance(m, ToolMessage))
    passed.append("G2 同一 thread 继承订单号并完成退款")

    # G3：不同 thread 之间要隔离
    cfg_b = {"configurable": {"thread_id": "customer-B"}}
    turn_b = await graph.ainvoke(
        {
            "messages": [HumanMessage(content="Hello, any update?")],
            "last_order_id": None,
            "refund_status": None,
            "thread_id": "customer-B",
        },
        cfg_b,
    )
    assert turn_b.get("last_order_id") is None
    passed.append("G3 跨 thread 隔离")

    # G4：幂等键阻止重复退款
    before = len(REFUNDS)
    key = "customer-A:call-refund-G4"
    r1 = await submit_refund_request("SO-12345", key)
    r2 = await submit_refund_request("SO-12345", key)
    assert len(REFUNDS) == before + 1
    assert "idempotent hit" in r2
    passed.append("G4 幂等键阻止重复退款")

    # G5：超时要返回 ToolMessage，而不是抛异常。
    # 临时把全局超时缩到 0.2 秒，让这道题 0.2 秒跑完，而不是等 10 秒。
    global TOOL_TIMEOUT
    original_timeout = TOOL_TIMEOUT
    TOOL_TIMEOUT = 0.2
    original = TOOL_FUNCS["check_order_status"]
    TOOL_FUNCS["check_order_status"] = lambda args: asyncio.sleep(5)
    slow_cfg = {"configurable": {"thread_id": "slow-test"}}
    slow = await graph.ainvoke(
        {
            "messages": [HumanMessage(content="Check order SO-67890")],
            "last_order_id": None,
            "refund_status": None,
            "thread_id": "slow-test",
        },
        slow_cfg,
    )
    assert any("timed out" in str(m.content) for m in slow["messages"] if isinstance(m, ToolMessage))
    TOOL_FUNCS["check_order_status"] = original
    TOOL_TIMEOUT = original_timeout
    passed.append("G5 工具超时返回 ToolMessage")

    # G6：幂等键里真的是 thread_id，而不是 "default"
    assert any(k.startswith("customer-A:") for k in REFUNDS), list(REFUNDS)
    passed.append("G6 幂等键使用真实 thread_id")

    # G7：马来文退款请求也能识别（真实模型调用）
    cfg_bm = {"configurable": {"thread_id": "customer-BM"}}
    await graph.ainvoke(
        {
            "messages": [HumanMessage(content="Check order SO-12345")],
            "last_order_id": None,
            "refund_status": None,
            "thread_id": "customer-BM",
        },
        cfg_bm,
    )
    bm = await graph.ainvoke(
        {"messages": [HumanMessage(content="Tolong pulangkan duit saya")], "thread_id": "customer-BM"},
        cfg_bm,
    )
    assert any("Refund submitted" in str(m.content) for m in bm["messages"] if isinstance(m, ToolMessage))
    passed.append("G7 马来文退款被正确识别")

    print("\n".join(f"PASS  {p}" for p in passed))
    print(f"\n全部 {len(passed)} 条验收通过（mode={'mock' if USE_MOCK else 'live'}）。")


if __name__ == "__main__":
    asyncio.run(run_acceptance())
