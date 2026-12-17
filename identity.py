"""Per-service accounts, JWT sessions and portable transactional storage."""
import getpass
import hashlib
import os
import secrets
import sqlite3
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import jwt
from fastapi import HTTPException, Response
from pydantic import BaseModel, Field

BASE = Path(__file__).resolve().parent
BANK = (BASE / "policy.html").exists()
SERVICE = "policy" if BANK else "orders"
ROLES = ("customer", "vip_staff") if BANK else ("requester", "reviewer")


def location():
    return os.getenv("POLICY_DB" if BANK else "REFUND_DB") or str(BASE / (SERVICE + ".sqlite3" if BANK else "refunds.sqlite3"))


@contextmanager
def db():
    path = location()
    pg = path.startswith(("postgres://", "postgresql://"))
    if pg:
        import psycopg
        from psycopg.rows import dict_row
        conn = psycopg.connect(path, row_factory=dict_row, connect_timeout=5)
    else:
        conn = sqlite3.connect(path, timeout=8)
        conn.row_factory = sqlite3.Row

    def run(sql, params=()):
        if pg:
            sql = sql.replace("?", "%s").replace("INTEGER PRIMARY KEY", "BIGSERIAL PRIMARY KEY")
        return conn.execute(sql, params)

    try:
        with conn:
            if pg:
                run("SELECT pg_advisory_xact_lock(?)", (1311 if BANK else 1312,))
                run("SET LOCAL TIME ZONE 'UTC'")
            else:
                run("BEGIN IMMEDIATE")
            run("""CREATE TABLE IF NOT EXISTS accounts (
                service TEXT, username TEXT, role TEXT NOT NULL, salt TEXT, digest TEXT,
                PRIMARY KEY(service,username))""")
            yield run
    finally:
        conn.close()


def digest(password, salt):
    return hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt),
                          n=2**15, r=8, p=3, maxmem=67108864).hex()


class Credentials(BaseModel):
    username: str = Field(pattern=r"^[a-zA-Z0-9_.-]{2,48}$")
    password: str = Field(min_length=12, max_length=128)


def create(name, role, password):
    creds = Credentials(username=name, password=password)
    if role not in ROLES:
        raise ValueError("Invalid role")
    salt = secrets.token_hex(16)
    value = digest(creds.password, salt)
    with db() as run:
        run("INSERT INTO accounts VALUES (?,?,?,?,?)", (SERVICE, name, role, salt, value))


def account(name):
    with db() as run:
        return run("SELECT * FROM accounts WHERE service=? AND username=?", (SERVICE, name)).fetchone()


def secret():
    key = os.getenv("JWT_SECRET", "")
    if len(key) < 32:
        raise HTTPException(503, "Set JWT_SECRET to a random secret of at least 32 characters")
    return key


def login(credentials: Credentials, response: Response):
    key = secret()
    row = account(credentials.username)
    value = digest(credentials.password, row["salt"] if row else "00"*16)
    if not row or not secrets.compare_digest(value, row["digest"]):
        raise HTTPException(401, "Login failed")
    now = int(time.time())
    token = jwt.encode({"sub": row["username"], "aud": SERVICE, "iat": now,
                        "exp": now + 1800}, key, algorithm="HS256")
    response.headers["Cache-Control"] = "no-store"
    return {"token": token, "role": row["role"], "username": row["username"]}


def user(header):
    if not header.startswith("Bearer "):
        raise HTTPException(401, "Sign in required")
    try:
        claims = jwt.decode(header[7:], secret(), algorithms=["HS256"], audience=SERVICE,
                            options={"require": ["iat", "exp", "sub", "aud"]})
    except jwt.InvalidTokenError:
        raise HTTPException(401, "Session invalid or expired") from None
    row = account(claims["sub"])
    if not row:
        raise HTTPException(401, "Unknown account")
    return row["username"], row["role"]


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[2] not in ROLES:
        raise SystemExit("Usage: python identity.py USER " + "|".join(ROLES))
    password = getpass.getpass("New password (12-128 characters): ")
    if not 12 <= len(password) <= 128 or password != getpass.getpass("Confirm password: "):
        raise SystemExit("Invalid length or passwords differ")
    create(sys.argv[1], sys.argv[2], password)
    print("Account created")
