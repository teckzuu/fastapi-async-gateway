# Tool-Calling AI Agent Service

## Run the local portfolio demo

On Windows, double-click **Start demo.cmd** with uv and Python 3.14 installed. The first launch downloads packages. The local server opens http://127.0.0.1:8001. Read both generated credentials in the terminal. Stop with Ctrl+C. Each launch rotates the two demo passwords and signing secret while retaining demo.sqlite3. Keep the terminal private.

Sign in as demo-requester and request a simulated refund. Sign out and sign in as demo-reviewer. Review the timeline and approve or reject. Each order permits one full request and one final decision. The demo has two fixed orders. For another rehearsal, stop the SQLite server with Ctrl+C and double-click **Reset demo.cmd** with Python 3.14 on PATH. Type **RESET** to confirm. The script verifies a timestamped SQLite backup before clearing only the two demo orders’ events and traces. It keeps accounts, ignores PostgreSQL and refuses unfamiliar data. Keep all database files and backups private. Never reuse a production database.

The local launcher sets REFUND_MODE=mcp. The review API invokes a deterministic LangGraph node and the MCP stdio client discovers lookup_order and request_refund. The server cannot approve payments. The timeline shows actual events and cumulative milliseconds since MCP connection began. Approval happens in a separate API transaction. The graph does not suspend or resume. Its checkpoint is in memory. Decisions and audit events persist. No money moves. The original gateway /chat/stream remains separate.

## Technical Documentation Assistant

Open the Order desk and scroll to Technical Documentation Assistant. Choose **Azure Functions** and **Python quickstart**, check the public search preview and select **Search Microsoft Learn**. Follow the Microsoft Learn source links and inspect the elapsed times below the results. The trace is returned after each search.

The existing MCP Python SDK creates a new Streamable HTTP session at https://learn.microsoft.com/api/mcp per live search. It initializes, lists the tools and invokes only **microsoft_docs_search**. The server builds a public query from 12 approved topics and 8 focus options. This deliberately excludes arbitrary prompts, URLs, order data and credentials. The documentation route is independent of the local stdio refund server. No additional model or API key is required.

Choose **Offline bookmarks** to avoid the remote request. Set LEARN_OFFLINE=1 before startup to force this behavior. If the remote search fails or exceeds its 18-second budget, a labeled local overview link replaces the results. Opening a link still requires internet. Run **python -m unittest -v test_learn** in the review environment for network-free tests.

## Selecting local storage

The Windows launcher always uses its own demo.sqlite3. For PostgreSQL, use the manual account workflow below with a dedicated local database and set **REFUND_DB** in the server process before provisioning accounts. Restart with the same database to recover stored records. Switch back by stopping the server and using **Start demo.cmd**. No data moves between the two stores. The machine-specific PostgreSQL runtime, credentials and data directory stay outside this repository.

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
