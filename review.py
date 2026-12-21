"""Standalone offline demo with separate requester and reviewer credentials."""
import os
import secrets
import identity
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from refund_client import operator, queue_refund
from refund_store import ORDERS, snapshot, transition, trace

from learn_mcp import router as learn_router

app = FastAPI(title="Order desk")
app.include_router(learn_router)


app.post("/api/login")(identity.login)


def authorize(key, role, authorization):
    if os.getenv("JWT_SECRET"):
        name, actual = identity.user(authorization)
        if role is not None and actual != identity.ROLES[role]:
            raise HTTPException(403, "Action not permitted")
        return name
    if role is None:
        role = int(key == os.getenv("REVIEW_KEY"))
    keys = [os.getenv(name, "") for name in ("REQUEST_KEY", "REVIEW_KEY")]
    if not all(keys) or keys[0] == keys[1]:
        raise HTTPException(503, "Configure distinct REQUEST_KEY and REVIEW_KEY")
    if not secrets.compare_digest(key.encode(), keys[role].encode()):
        raise HTTPException(403, "Invalid credential for this action")
    return identity.ROLES[role]


@app.get("/")
def index():
    return FileResponse(Path(__file__).with_name("review.html"))


@app.get("/orders")
def orders(x_key: str = Header(""), authorization: str = Header("")):
    authorize(x_key, None, authorization)
    return snapshot()


@app.post("/orders/{order_id}/{action}")
async def update(order_id: str, action: Literal["request", "approved", "rejected"],
                 x_key: str = Header(""), authorization: str = Header("")):
    name = authorize(x_key, int(action != "request"), authorization)
    if order_id not in ORDERS:
        raise HTTPException(404, "Unknown order")
    if action == "request":
        token = operator.set(name)
        try:
            if os.getenv("REFUND_MODE") == "mcp":
                from langgraph_m1_state import build_graph, HumanMessage
                trace(order_id, name, "LangGraph · refund requested")
                thread = secrets.token_hex(12)
                result = await build_graph(offline=True).ainvoke(
                    {"messages": [HumanMessage(content="Refund " + order_id)], "thread_id": thread},
                    {"configurable": {"thread_id": thread}},
                )
                state = result.get("refund_status")
                if state not in {"pending", "approved", "rejected"}:
                    raise RuntimeError("Unconfirmed tool response")
                trace(order_id, name, "LangGraph · " + state)
                return {"state": state}
            return {"state": await queue_refund(order_id)}
        except Exception as exc:
            trace(order_id, name, "Request unconfirmed")
            raise HTTPException(502, "MCP unavailable. Refresh before retrying.") from exc
        finally:
            operator.reset(token)
    try:
        return {"state": transition(order_id, action, name)}
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
