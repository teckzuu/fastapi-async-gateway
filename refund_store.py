"""One full mock refund per order. Events and state commit together."""
from identity import db
from contextlib import contextmanager


ORDERS = {
    "SO-12345": {"status": "shipped", "amount": 259.00},
    "SO-67890": {"status": "delivered", "amount": 89.90},
}


@contextmanager
def transaction():
    with db() as run:
        run("""CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY, order_id TEXT NOT NULL,
            state TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(order_id, state))""")
        run("""CREATE TABLE IF NOT EXISTS traces (
            id INTEGER PRIMARY KEY, order_id TEXT, actor TEXT, step TEXT,
            elapsed INTEGER, created TEXT DEFAULT CURRENT_TIMESTAMP)""")
        yield run


def trace(order_id, actor, step, elapsed=0):
    with transaction() as run:
        run("INSERT INTO traces(order_id,actor,step,elapsed) VALUES (?,?,?,?)",
            (order_id, actor, step, elapsed))


def history(db, order_id):
    return [dict(row) for row in db(
        "SELECT state, created FROM events WHERE order_id=? ORDER BY id", (order_id,)
    )]


def transition(order_id, state, actor="MCP"):
    if order_id not in ORDERS:
        raise KeyError(order_id)
    if state not in ("pending", "approved", "rejected"):
        raise ValueError("Invalid state")
    with transaction() as db:
        events = history(db, order_id)
        current = events[-1]["state"] if events else None
        if (state == "pending" and current) or state == current:
            return current
        if (current, state) not in {(None, "pending"), ("pending", "approved"), ("pending", "rejected")}:
            raise ValueError("Decision requires a pending request")
        db("INSERT INTO events(order_id,state) VALUES (?,?)", (order_id, state))
        db("INSERT INTO traces(order_id,actor,step,elapsed) VALUES (?,?,?,?)",
           (order_id, actor, state, 0))
        return state


def snapshot():
    with transaction() as db:
        return [{"id": key, **value, "events": history(db, key),
                 "trace": [dict(r) for r in db(
                     "SELECT actor,step,elapsed,created FROM traces WHERE order_id=? ORDER BY id DESC LIMIT 25",
                     (key,)).fetchall()][::-1]} for key, value in ORDERS.items()]
