# Tool-Calling AI Agent Service

## Run the local portfolio demo

On Windows, double-click **Start demo.cmd** with uv and Python 3.14 installed. The first launch downloads packages. The local server opens http://127.0.0.1:8001. Read both generated credentials in the terminal. Stop with Ctrl+C. Each launch rotates the two demo passwords and signing secret while retaining demo.sqlite3. Keep the terminal private.

Sign in as demo-requester and request a simulated refund. Sign out and sign in as demo-reviewer. Review the timeline and approve or reject. Each order permits one full request and one final decision. The demo has two fixed orders. For another rehearsal use a separate demo database by copying the project without demo.sqlite3. Never reuse a production database.

The local launcher sets REFUND_MODE=mcp. The review API invokes a deterministic LangGraph node and the MCP stdio client discovers lookup_order and request_refund. The server cannot approve payments. The timeline shows actual events and cumulative milliseconds since MCP connection began. Approval happens in a separate API transaction. The graph does not suspend or resume. Its checkpoint is in memory. Decisions and audit events persist. No money moves. The original gateway /chat/stream remains separate.

## Account and deployment guide

Install requirements-review.txt in an isolated Python 3.14 environment. For the account workflow configure a random JWT_SECRET of at least 32 characters and set REFUND_DB to a writable SQLite filename or PostgreSQL URL. Provision accounts with python identity.py USER ROLE. Choose requester or reviewer. Set POLICY_OFFLINE=1, REFUND_MODE=mcp, TOOL_TIMEOUT=40 and PYTHON_DOTENV_DISABLED=1. Start python -m uvicorn review:app --port 8001. The login endpoint issues a 30-minute JWT held in page memory. Logout clears the browser session. Tokens remain valid until expiry. Legacy API keys are disabled when JWT_SECRET is set.

For Docker Compose, inject a long random JWT_SECRET and a URL-safe DB_PASSWORD from a secret manager, then run docker compose -f compose.demo.yml up --build -d. Create accounts with docker compose -f compose.demo.yml exec web python identity.py USER ROLE. The demo image is limited to offline dependencies and the port is bound to loopback. For a managed container use Dockerfile.demo, the same port and a dedicated PostgreSQL URL with TLS. Configure HTTPS, login throttling, resource limits, backups and retention before considering public traffic. This is a portfolio demo.

Run python -m unittest discover -v with demo environment variables unset for SQLite checks. Use TEST_POSTGRES only with a new disposable database for python -m unittest test_accounts. CI defines separate database and container checks.

## Original project overview

An asynchronous AI Agent backend built with **FastAPI**, **OpenAI SDK**, **Pydantic v2**, and **Docker Compose**. Features multi-turn tool calling, real-time SSE streaming, API Key authentication, OWASP prompt-injection guardrails, Malaysia PDPA anonymization, and non-root containerization.

## Security & PDPA Compliance Eval (`eval_guardrails.py`)

- **OWASP LLM01 Prompt Injection Block Rate**: `100.0% (2/2)` across EN/BM/ZH attack patterns
- **Benign Request False Positive Rate**: `0.0% (0/3)`
- **Malaysia PDPA Anonymization**: Automatically redacts MyKad/NRIC (`[MYKAD_REDACTED]`), MY phone numbers (`+60`/`01x`), and emails prior to cross-border LLM API calls.

## Endpoints

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/health` | No | Service health and version |
| POST | `/fetch` | `X-API-Key` | Async HTTPX fetch from JSONPlaceholder |
| POST | `/chat/stream` | `X-API-Key` | Tool-calling agent with SSE streaming |

## Quick Start

```bash
cp .env.example .env   # fill in LLM_API_KEY, LLM_BASE_URL, API_KEY
uv sync
uv run uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1
```

> `--workers 1` is required: in-memory state (and later LangGraph's `MemorySaver`) is per-process.
