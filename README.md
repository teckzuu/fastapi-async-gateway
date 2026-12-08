# Tool-Calling AI Agent Service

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
