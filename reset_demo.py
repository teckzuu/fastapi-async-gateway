"""Reset only the local Order desk SQLite demonstration."""
import socket
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

DB = Path(__file__).resolve().with_name("demo.sqlite3")


def reset():
    if not DB.is_file() or DB.is_symlink() or DB.stat().st_nlink != 1:
        raise SystemExit("No standalone demo.sqlite3 here. Nothing changed.")
    print("Stop Start demo.cmd first. This resets refund events and traces only.")
    print(DB)
    if input("Type RESET to back up and reset both demo orders: ").strip() != "RESET":
        print("Cancelled. Nothing changed.")
        return

    with socket.socket() as guard:
        if guard.connect_ex(("127.0.0.1", 8001)) == 0:
            raise SystemExit("Port 8001 is active. Stop the demo first.")
    uri = DB.as_uri()
    with closing(sqlite3.connect(uri + "?mode=rw", uri=True, timeout=2)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if tables != {"accounts", "events", "traces"} or db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='trigger'").fetchone():
            raise SystemExit("Unexpected demo schema. Nothing changed.")
        accounts = db.execute("SELECT service, username, role FROM accounts").fetchall()
        if set(accounts) != {("orders", "demo-"+r, r) for r in ("requester", "reviewer")}:
            raise SystemExit("Unexpected accounts. Nothing changed.")
        for table in ("events", "traces"):
            if db.execute(f"SELECT 1 FROM {table} WHERE order_id IS NULL OR order_id NOT IN (?,?)",
                          ("SO-12345", "SO-67890")).fetchone():
                raise SystemExit("Unexpected order. Nothing changed.")

        backup = DB.with_name(datetime.now().strftime("before-reset-%Y%m%d-%H%M%S-%f.sqlite3"))
        backup.touch(exist_ok=False)
        with closing(sqlite3.connect(uri + "?mode=ro", uri=True)) as source, closing(sqlite3.connect(backup)) as target:
            source.backup(target)
            if target.execute("PRAGMA integrity_check").fetchone() != ("ok",) or list(target.iterdump()) != list(db.iterdump()):
                raise SystemExit("Backup verification failed. Nothing changed.")
        print("Verified backup:", backup.name)
        traces = db.execute("DELETE FROM traces").rowcount
        events = db.execute("DELETE FROM events").rowcount
    print(f"Ready. Removed {events} refund events and {traces} execution traces. Accounts preserved.")


if __name__ == "__main__":
    reset()
